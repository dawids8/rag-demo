# RAG

Uses ficitonal handbook and practice dataset.

## Setup

```bash
uv sync
echo "ANTHROPIC_API_KEY=" > .env      # add your key; .env is git-ignored
```

```bash
uv run contextualize.py                        # once: writes data/contexts.json (skips if it exists)
uv run evaluate.py                             # recall@k table for cosine, bm25, hybrid, rerank
uv run main.py "Do hybrid employees get the internet stipend?"
```

## Results

**recall@k** = the average share of a question's expected chunks that appear in the top k results.
"singles@1" counts only questions with one expected chunk. For questions that need two chunks, only
one fits at k = 1, so **recall@1 (all) can't reach 1.00**: with 12 single and 3 two-chunk
questions, the maximum is 0.90.

### Final comparison (same 15 questions, contextual chunks, stemming)

| Method              | singles@1 | @1       | @3       | @5       |
| ------------------- | --------- | -------- | -------- | -------- |
| Cosine              | 1.00      | 0.90     | 0.97     | 1.00     |
| BM25                | 0.83      | 0.77     | 0.93     | 1.00     |
| Hybrid (RRF)        | 0.92      | 0.83     | 1.00     | 1.00     |
| **Hybrid → rerank** | **1.00**  | **0.90** | **1.00** | **1.00** |

The reranker reaches the maximum on every metric: every single-chunk question has its chunk at #1,
and every expected chunk is in the top 3. At this point the eval set is **saturated** and can no
longer tell improvements apart (see Next steps).

### How we got there

The eval set grew from 13 to 15 questions along the way, so rows measured on different sets are
only roughly comparable.

| Step                                     | Qs  | singles@1 | @1   | @3   | @5   |
| ---------------------------------------- | --- | --------- | ---- | ---- | ---- |
| Baseline: heading chunks + cosine        | 13  | 0.90      | 0.73 | 0.96 | 1.00 |
| + skip empty chunks, tables → sentences  | 15  | 0.92      | 0.80 | 0.90 | 1.00 |
| BM25 alone                               | 15  | 0.75      | 0.70 | 0.90 | 0.93 |
| Hybrid (cosine + BM25, RRF)              | 15  | 0.92      | 0.83 | 0.90 | 1.00 |
| + contextual chunks: cosine              | 15  | 0.92      | 0.83 | 0.90 | 1.00 |
| + contextual chunks: hybrid              | 15  | 0.75      | 0.70 | 0.93 | 1.00 |
| + stemming: hybrid                       | 15  | 0.83      | 0.77 | 0.93 | 1.00 |
| + reranker                               | 15  | 0.92      | 0.83 | 1.00 | 1.00 |
| + ambiguous question rephrased: reranker | 15  | 1.00      | 0.90 | 1.00 | 1.00 |

A 16th question was added later to test answer generation. Re-run `evaluate.py` for current numbers.
