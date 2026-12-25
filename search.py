"""Hybrid search: keyword (BM25) and vector results merged with Reciprocal Rank Fusion,
plus the clauses that the best results refer to, or that refer to them.

Uses only numpy and onnxruntime, so it fits in a 512 MB server.
"""
import json
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import snowballstemmer

DATA = Path(__file__).resolve().parent / "data"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# How the rulebooks name each other, and their numbers in documents.json
RULEBOOKS = {"AML": "1", "CIB": "2", "COBS": "3", "FEES": "4", "FPR": "5", "FUNDS": "6", "GEN": "7",
             "IFR": "9", "MIR": "10", "MKT": "11", "PIN": "12", "PRU": "13"}
FSMR = "17"
REGULATIONS = {"14", "15", "16", "17"}  # these call their own clauses "section 5"
NUMBER = r"[A-Z]?\d+[A-Z]?(?:\.\d+[A-Z]?)*(?:\(\w+\))*"  # 4.12.19 or A4.6.14 or 70(1)
REFERENCE = re.compile(rf"(?:\b([A-Z]{{3,5}}) )?\b(Rule|[Ss]ection)s? ({NUMBER}(?:(?:, and |, or |, | and | or ){NUMBER})*)"
                       r"( of (?:the )?(?:FSMR|Financial Services and Markets|[A-Z]))?")


@lru_cache(maxsize=50_000)
def _stem(stemmer, word):
    return stemmer.stemWord(word)


def words(text, stop, stemmer):
    """Word stems plus two-word phrases, e.g. 'client money' -> client, money, client_money."""
    stems = [_stem(stemmer, w) for w in re.findall(r"\b\w+\b", text.lower()) if w not in stop]
    return stems + [f"{a}_{b}" for a, b in zip(stems, stems[1:])]


def find_links(passages):
    """For each clause, the clauses it refers to and the clauses that refer to it."""
    at = defaultdict(list)
    for i, (doc, clause, _) in enumerate(passages):
        # 'PART 5.12.3.10' -> '12.3.10', 'Part 6.Chapter 1.70.(1)' -> '70(1)'
        name = re.sub(r"^(?:(?:PART |Part |Chapter |Schedule |APP)\w+\.)+", "", clause).rstrip(".").replace(".(", "(")
        if "Guidance" not in name:
            parts = name.split("(")
            for n in range(1, len(parts) + 1):  # 70(1) is also found by a reference to 70
                at[doc, "(".join(parts[:n])].append(i)

    links = [set() for _ in passages]
    for i, (doc, _, text) in enumerate(passages):
        for book, kind, numbers, law in REFERENCE.findall(text.replace("\u200e", "")):
            if kind == "Rule":
                target = RULEBOOKS.get(book) if book else doc
            elif law:
                target = FSMR if "FSMR" in law or "Financial" in law else None  # None: a law we don't have
            else:
                target = doc if doc in REGULATIONS or "." in numbers else FSMR
            for number in re.findall(NUMBER, numbers) if target else ():
                while (target, number) not in at and "(" in number:  # no clause 5.2.1(3), so use 5.2.1
                    number = number[:number.rindex("(")]
                for j in at.get((target, number), ()):
                    if i != j:
                        links[i].add(j)
                        links[j].add(i)
    return links


class Search:
    def __init__(self, data=DATA, base=None):
        """`base` is a search that is already loaded. A second rulebook uses its model, to save memory."""
        self.passages = json.loads((data / "passages.json").read_text(encoding="utf-8"))
        # find_links only knows how the ADGM rulebooks refer to each other
        self.links = [set() for _ in self.passages] if base else find_links(self.passages)
        vocabulary = (data / "bm25_words.txt").read_text(encoding="utf-8").split("\n")
        self.vocabulary = {w: i for i, w in enumerate(vocabulary)}
        with np.load(data / "bm25.npz") as index:
            self.rows, self.weights, self.starts = index["rows"], index["weights"], index["starts"]

        self.vectors = np.load((data if base else data / "model") / "vectors.npy").astype(np.float32)
        if len(self.vectors) != len(self.passages):
            raise RuntimeError("vectors.npy does not match passages.json. Run the Part 5 notebook again.")
        if base:
            self.stop, self.stemmer, self.tokenizer, self.model = base.stop, base.stemmer, base.tokenizer, base.model
        else:
            self.load_model(data)

    def load_model(self, data):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.stop = set((data / "stop_words.txt").read_text(encoding="utf-8").split("\n"))
        self.stemmer = snowballstemmer.stemmer("english")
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

    def hybrid(self, question, n=8, k=60, linked=0):
        """The best n clauses, then up to `linked` more that are tied to them by a reference."""
        similarity = self.vectors @ self.embed(question)
        scores = Counter()
        for ranking in (self.keyword(question), np.argsort(-similarity, kind="stable")[:100]):
            for rank, i in enumerate(ranking):
                scores[int(i)] += 1 / (k + rank + 1)
        best = [i for i, _ in scores.most_common(n)]
        tied = set().union(*(self.links[i] for i in best)) - set(best)
        return best + sorted(tied, key=lambda i: (-similarity[i], i))[:linked]
