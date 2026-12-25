"""How often search finds the right RBI clause for 70 hand-checked questions.   python evals/score_rbi.py

Each question was written from one randomly chosen clause, and only that clause counts as right, so these numbers are
strict. The questions were also used to pick settings: treat them as a development set, not a final test.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from search import DATA, Search  # noqa: E402


def main():
    search = Search(DATA / "rbi", Search())
    number = {(doc, clause): i for i, (doc, clause, _) in enumerate(search.passages)}
    rows = json.loads((ROOT / "evals" / "rbi_questions.json").read_text(encoding="utf-8"))
    ways = {
        "Keyword": lambda q: list(search.keyword(q)),
        "Vector": lambda q: list(np.argsort(-(search.vectors @ search.embed(q)), kind="stable")[:100]),
        "Hybrid (used in the app)": lambda q: search.hybrid(q, 100),
    }
    print("| Search | Top 1 | Top 5 | Top 12 | Top 20 |\n|---|---|---|---|---|")
    for name, find in ways.items():
        ranks = []
        for row in rows:
            found, gold = find(row["question"]), number[row["document"], row["clause"]]
            ranks.append(found.index(gold) + 1 if gold in found else 999)
        print(f"| {name} | " + " | ".join(f"{np.mean(np.array(ranks) <= k):.0%}" for k in (1, 5, 12, 20)) + " |")


if __name__ == "__main__":
    main()
