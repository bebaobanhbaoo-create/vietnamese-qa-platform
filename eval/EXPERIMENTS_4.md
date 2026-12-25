# Final retrieval evaluation (159 re-judged queries)

Measured on 2026-12-25 on the March 2026 corpus (1,209 chunks), the corpus the labels were made on. This replaces the numbers in [2B](EXPERIMENTS_2B.md), [2C](EXPERIMENTS_2C.md) and [BASELINE](BASELINE.md), which used 50 queries with incomplete labels.

## Labels

Relevance was judged with LLM-as-judge in two passes. Candidates were pooled from four systems (3,724 query-passage pairs).

1. Pass 1 read every pair, blind to system ranks and earlier labels.
2. Pass 2, a different model, judged 1,621 pairs again without seeing pass 1: everything pass 1 chose or hesitated on, every old label, and random others.
3. The 82 disagreements were settled one by one against the full passage (28 accepted).

| | |
|---|---|
| Agreement between the passes | 94.9%, Cohen's κ 0.90 |
| Random pairs nobody had chosen, accepted by pass 2 | 1 of 626 |
| Final relevant pairs | 729; 146 queries with an answer, 13 without |
| Original labels accepted by both passes | 98 of 129 (26 rejected by both) |

κ is inflated by easy negatives, and two models of one family can share a mistake. A human check of a sample is still worth doing.

## Results

The configuration was chosen on dev (68 queries with an answer) and scored once on test (78).

| Hybrid (BM25 + dense, RRF) | dev nDCG@10 | test nDCG@10 | test R@10 | test Hit@10 | test MRR@10 |
|---|---|---|---|---|---|
| Shipped: original chunks, whitespace BM25, MiniLM | 0.566 | 0.545 | 0.611 | 0.859 | 0.640 |
| **Chosen: structure-aware chunks with context, pyvi BM25, bge-m3** | **0.763** | **0.754** | **0.832** | **0.987** | **0.842** |
| Gain, 95% paired bootstrap interval | +0.197 [0.116, 0.279] | +0.209 [0.143, 0.277] | | | |

Not re-measured: the reranker and the other configurations of 2B. BM25 alone scores 0.600 on test with the original setup, above its own hybrid: MiniLM (0.379) hurts more than it helps.

The public chat uses neither. Its BM25 on unaccented words and word pairs, measured on the same corpus without the intake-year filter:

| | nDCG@10 | MRR@10 | Hit@5 | Hit@10 |
|---|---|---|---|---|
| dev | 0.627 | 0.708 | 0.868 | 0.926 |
| test | 0.647 | 0.752 | 0.859 | 0.923 |

Typing without tone marks gives the same numbers. The design was fixed before these labels existed, but some test queries were looked at while building it (the old 50).

`eval/results/baseline.json` is the regression reference for the weekly refresh: shipped setup, current corpus, all 146 queries, nDCG@10 0.539. New notices are unjudged and count as misses, so this number drifts down as the corpus grows.

## Faithfulness of the Qwen answers

20 baseline answers were checked against the full text they cite, also with an LLM judge: **15 of 20 faithful**. All five failures carry valid-looking citations: a number absent from the source (q024), an answer about withdrawing instead of pausing studies (q031), a list of what a regulation must cover presented as rules (q011), and two that apply conditions to the wrong group (q044, q050). Reasons are in [the sheet](results/answers_dev_baseline.faithfulness.csv). The Gemini chat was not scored this way.
