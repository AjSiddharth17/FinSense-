# FinSense

Ask a question about Abu Dhabi Global Market (ADGM) financial regulations or Reserve Bank of India (RBI) directions, get an answer, and read the exact clause behind each statement. If the clauses don't cover the question, it says so.

**Live demo:** https://rulebook-qa-2ckx.onrender.com/ (the first load can take about 30 seconds)

## How it works

1. **Keyword search** (BM25 with word stems and two-word phrases) and **vector search** (a fine-tuned `bge-small-en-v1.5`) each rank 12,988 clauses from 40 documents.
2. The two rankings are merged with Reciprocal Rank Fusion, and the top 8 clauses are kept. Up to 4 more are added when a reference such as "Rule 4.12.19" ties them to those 8. All of them go to Gemini.
3. Gemini is told to answer only from those clauses, cite them by number, and mark the answer as full, partial or not covered.
4. The page shows each cited clause next to the answer.

The embedding model runs as 8-bit ONNX without PyTorch, so the app fits on a free 512 MB server.

## Search results

Validation set: 2,741 questions from 6 documents that were never used in training.

| Method | Recall@1 | Recall@10 | MRR@10 |
|---|---|---|---|
| BM25 baseline | 55.0% | 80.3% | 69.4% |
| Vector, before fine-tuning | 47.6% | 75.4% | 61.7% |
| Vector, after fine-tuning | 53.9% | 82.1% | 69.1% |
| Hybrid, before fine-tuning | 55.4% | 81.3% | 70.1% |
| Hybrid, after fine-tuning | 58.8% | 83.8% | 73.5% |
| BM25 with stems and phrases | 58.9% | 82.2% | 73.0% |
| **Hybrid used in the app** (last row + compressed vectors) | 61.3% | 84.9% | 75.8% |

The held-out test set is saved for one final run.

**Questions that need two linked clauses:** on 497 [ObliQA-XRef](https://huggingface.co/datasets/RegNLP/ObliQA-XRef) dev questions, following references raised the share with both clauses found from 72% to 91%. Sending 12 clauses without following references reached 78%. These questions were built from clauses that refer to each other, so the gain on everyday questions will be smaller.

**RBI rulebook:** 69 directions (7,529 clauses) on commercial banks, payments, currency and money markets, collected on 25 December 2026. The search model has not been trained on RBI text yet. On 70 questions, each with one clause counted as right:

| Method | Top 1 | Top 5 | Top 12 |
|---|---|---|---|
| Keyword | 26% | 59% | 69% |
| Vector | 36% | 66% | 74% |
| **Hybrid used in the app** | 39% | 63% | 79% |

Claude wrote these questions while looking at the clauses, and they were also used to choose settings, so this is a development check and not a final test. Run it with `python evals/score_rbi.py`.

**Why the split matters:** in the dataset's original split, about 90% of validation and test questions have an answer clause that also appears in training. These results use a split by whole document instead.

## Limits

- The dataset's questions were written by an LLM, so real questions may be harder.
- Answer quality has only been checked on a small sample, mainly by whether the right clause was cited.
- Most documents date from 2023 or earlier. This is not legal advice and is not connected to ADGM or RBI.
- The RBI rulebook leaves out rules for small finance banks, co-operative banks and NBFCs, and directions that start in April 2027. It doesn't follow references between clauses, and RBI may have changed its rules since they were collected.

## Run it locally

```
pip install -r requirements.txt
export GEMINI_API_KEY=your-key      # Windows PowerShell: $env:GEMINI_API_KEY="your-key"
uvicorn app:app --reload
```

`data/model` must hold `model.onnx`, `tokenizer.json` and `vectors.npy`, made by the Part 5 notebook. To run the tests: `pip install pytest httpx`, then `python -m pytest`. They don't need a key.

`python scripts/build_rbi.py pages` downloads the RBI directions and rebuilds `data/rbi`.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | none | Required. Set it in the host's settings, never in the code |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Which Gemini model writes the answers |
| `DAILY_LIMIT` | 200 | Questions a day for everyone together |
| `VISITOR_LIMIT` | 10 | Questions an hour for each visitor |

## Credits

Documents and questions: [ObliQA dataset](https://github.com/RegNLP/ObliQADataset), Gokhan et al., 2024 ([paper](https://arxiv.org/abs/2409.05677)).

RBI directions: [Reserve Bank of India](https://rbi.org.in/Scripts/BS_ViewMasterDirections.aspx), reproduced from its website.
