"""Hybrid search: keyword (BM25) and vector results merged with Reciprocal Rank Fusion.

Uses only numpy and onnxruntime, so it fits in a 512 MB server.
"""
import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import snowballstemmer

DATA = Path(__file__).resolve().parent / "data"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=50_000)
def _stem(stemmer, word):
    return stemmer.stemWord(word)


def words(text, stop, stemmer):
    """Word stems plus two-word phrases, e.g. 'client money' -> client, money, client_money."""
    stems = [_stem(stemmer, w) for w in re.findall(r"\b\w+\b", text.lower()) if w not in stop]
    return stems + [f"{a}_{b}" for a, b in zip(stems, stems[1:])]


class Search:
    def __init__(self, data=DATA):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.passages = json.loads((data / "passages.json").read_text(encoding="utf-8"))
        self.stop = set((data / "stop_words.txt").read_text(encoding="utf-8").split("\n"))
        self.stemmer = snowballstemmer.stemmer("english")
        vocabulary = (data / "bm25_words.txt").read_text(encoding="utf-8").split("\n")
        self.vocabulary = {w: i for i, w in enumerate(vocabulary)}
        with np.load(data / "bm25.npz") as index:
            self.rows, self.weights, self.starts = index["rows"], index["weights"], index["starts"]

        self.vectors = np.load(data / "model" / "vectors.npy").astype(np.float32)
        if len(self.vectors) != len(self.passages):
            raise RuntimeError("vectors.npy does not match passages.json. Run the Part 5 notebook again.")
        settings = json.loads((data / "model" / "tokenizer.json").read_text(encoding="utf-8"))
        settings["padding"] = settings["truncation"] = None  # questions are short, so neither is needed
        self.tokenizer = Tokenizer.from_str(json.dumps(settings))
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        self.model = ort.InferenceSession(str(data / "model" / "model.onnx"), options,
                                          providers=["CPUExecutionProvider"])

    def keyword(self, question, k=100):
        scores = np.zeros(len(self.passages), dtype=np.float32)
        for word, count in Counter(words(question, self.stop, self.stemmer)).items():
            i = self.vocabulary.get(word)
            if i is not None:
                span = slice(self.starts[i], self.starts[i + 1])
                scores[self.rows[span]] += count * self.weights[span]
        return np.argsort(-scores, kind="stable")[:k]

    def embed(self, question):
        ids = self.tokenizer.encode(QUERY_PREFIX + question).ids
        batch = np.array([ids], dtype=np.int64)
        return self.model.run(None, {"input_ids": batch, "attention_mask": np.ones_like(batch)})[0][0]

    def vector(self, question, k=100):
        return np.argsort(-(self.vectors @ self.embed(question)), kind="stable")[:k]

    def hybrid(self, question, n=8, k=60):
        scores = Counter()
        for ranking in (self.keyword(question), self.vector(question)):
            for rank, i in enumerate(ranking):
                scores[int(i)] += 1 / (k + rank + 1)
        return [i for i, _ in scores.most_common(n)]
