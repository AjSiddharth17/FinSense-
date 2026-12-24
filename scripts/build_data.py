"""Turns the ObliQA documents into the small files the app loads.

    git clone --depth 1 https://github.com/RegNLP/ObliQADataset
    pip install scikit-learn snowballstemmer
    python scripts/build_data.py ObliQADataset
"""
import json
import sys
from pathlib import Path

import numpy as np
import snowballstemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from search import words  # noqa: E402

K1, B = 0.9, 0.5


def main(source):
    passages = {}
    files = sorted((Path(source) / "StructuredRegulatoryDocuments").glob("*.json"), key=lambda p: int(p.stem))
    for path in files:
        for p in json.loads(path.read_text(encoding="utf-8")):
            text = (p["Passage"] or "").strip()
            key = (str(p["DocumentID"]), p["PassageID"].strip())
            if text:
                passages[key] = passages[key] + "\n" + text if key in passages else text
    texts = list(passages.values())

    stop, stemmer = sorted(ENGLISH_STOP_WORDS), snowballstemmer.stemmer("english")
    vectorizer = CountVectorizer(analyzer=lambda t: words(t, set(stop), stemmer))
    tf = vectorizer.fit_transform(texts).tocoo()
    lengths = np.bincount(tf.row, weights=tf.data, minlength=tf.shape[0])
    df = np.bincount(tf.col, minlength=tf.shape[1])
    idf = np.log(1 + (tf.shape[0] - df + 0.5) / (df + 0.5))
    norm = K1 * (1 - B + B * lengths[tf.row] / lengths.mean())
    weights = idf[tf.col] * tf.data * (K1 + 1) / (tf.data + norm)

    order = np.lexsort((tf.row, tf.col))
    starts = np.concatenate([[0], np.cumsum(df)])
    data = ROOT / "data"
    np.savez_compressed(data / "bm25.npz", rows=tf.row[order].astype(np.uint16),
                        weights=weights[order].astype(np.float32), starts=starts.astype(np.uint32))
    (data / "bm25_words.txt").write_text("\n".join(vectorizer.get_feature_names_out()), encoding="utf-8")
    (data / "stop_words.txt").write_text("\n".join(stop), encoding="utf-8")
    (data / "passages.json").write_text(json.dumps([[d, c, t] for (d, c), t in passages.items()],
                                                   ensure_ascii=False), encoding="utf-8")
    print(len(texts), "passages,", len(vectorizer.vocabulary_), "search terms")


if __name__ == "__main__":
    main(sys.argv[1])
