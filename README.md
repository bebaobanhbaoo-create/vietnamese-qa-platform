# HUFLIT Regulation QA

[![CI](https://github.com/bebaobanhbaoo-create/vietnamese-qa-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/bebaobanhbaoo-create/vietnamese-qa-platform/actions/workflows/ci.yml)

Ask a question in Vietnamese about the academic regulations and announcements of HUFLIT (Ho Chi Minh City University of Foreign Languages – Information Technology); get an answer that cites the regulation articles it comes from, or an explicit "not found" when the sources do not say.

The [live Cloudflare demo](https://huflit-regulation-qa.bebaobanhbaoo.workers.dev/) is a chat for students: it understands follow-ups and unaccented typing, applies the rules of the student's intake year, and says which document is missing instead of guessing. See [how it works and how to deploy it](docs/DEMO.md).

![Asking for the credit limit per semester: sources appear first, then a streamed answer citing Điều 9 of the 2021 regulation](docs/demo.gif)

- **Data:** 619 portal pages and their attachments (PDF, scans), crawled, cleaned and split into 1,342 article-level passages; regulation versions dated from their headers.
- **Retrieval:** BM25 + multilingual embeddings fused with Reciprocal Rank Fusion, optional cross-encoder reranking, metadata filters (document type, issuing office, year, newest version) applied inside the vector search, vectors in Qdrant (embedded, or a server in Docker Compose) updated incrementally.
- **Answers:** Gemini (Google AI Studio) answering only from numbered sources, with `[n]` citations checked automatically.
- **Evaluation:** pooled relevance labels, chunking-independent scoring, paired bootstrap confidence intervals, answer-level grounding and refusal metrics.
- **Data pipeline:** weekly Airflow DAG with incremental crawling, attachment download, a data-quality gate, evaluation regression check, automatic rollback and soft deletes ([docs/PIPELINE.md](docs/PIPELINE.md)).
- **Engineering:** typed package and CLI, FastAPI with streaming and Prometheus metrics, Docker, CI with unit, integration and container tests.

## Architecture

```mermaid
flowchart LR
    portal[(portal.huflit.edu.vn)] -->|scrape| raw[pages + attachments]
    raw -->|process| records[632 flat records]
    records -->|"chunk by Chương / Điều / Khoản"| chunks[chunks + metadata]
    chunks --> bm25[BM25]
    chunks --> dense["Qdrant<br/>(only new or changed chunks embedded)"]
    q([question]) --> bm25 & dense
    bm25 & dense -->|RRF| fused[top-k]
    fused -->|optional| rerank[cross-encoder]
    rerank --> prompt[numbered sources]
    fused --> prompt
    prompt --> llm[Gemini Developer API]
    llm --> check{citation check}
    check --> answer([answer + sources])
```

| Step | Command | Code |
|---|---|---|
| Scrape announcements, regulations and attachment links | `huflit-qa scrape` | `ingest/` |
| Extract PDF text, build one record per page or attachment | `huflit-qa extract-pdf`, `huflit-qa process` | `ingest/`, `processing/` |
| Chunk, build BM25 + dense index and its manifest | `huflit-qa index` | `processing/`, `indexing/` |
| Search, answer | `huflit-qa query`, `huflit-qa ask` | `retrieval/`, `generation/` |
| Evaluate retrieval, answers | `huflit-qa eval`, `huflit-qa eval-answers` | `evaluation/` |
| Serve API + chat page | `huflit-qa serve` | `api/` |

## Results so far

Retrieval, 159 queries judged on pooled candidates; configuration chosen on dev, scored once on test (78 answerable queries, [details](eval/EXPERIMENTS_4.md)):

| Hybrid configuration | nDCG@10 | R@10 | Hit@10 | MRR@10 |
|---|---|---|---|---|
| Baseline: original chunks, MiniLM | 0.545 | 0.611 | 0.859 | 0.640 |
| Structure-aware chunks, pyvi BM25, bge-m3 | **0.754** | **0.832** | **0.987** | **0.842** |

The gain is +0.21 nDCG@10, 95% interval [0.14, 0.28]. Labels come from two independent LLM passes (κ 0.90), not from people.

The shipped index still uses the baseline embedding so that it runs without a 2.3 GB model; the public chat uses its own BM25 (nDCG@10 0.647 on the same test split). A cited answer can still be wrong: of 20 Qwen answers checked against their sources, 15 were faithful, and all 5 failures had valid citations. That is why the chat checks numbers and dates as well.

## Design decisions

| Decision | Why |
|---|---|
| Qdrant as the only vector store | Not for speed: at ~10³ vectors exact FAISS search took 0.08 ms against Qdrant's ~3 ms, both far below query encoding. Qdrant filters inside the search and lets the weekly crawl embed only new or changed chunks. Switching kept every score identical on all 159 test queries; only the order of exact ties (the same passage in two versions of a regulation) can differ, and those now prefer the newest version ([details](eval/EXPERIMENTS_2C.md#qdrant-as-the-only-store)) |
| Structure-aware chunks with a word budget | The original chunker produced chunks of up to 19,440 characters, mostly truncated by a 128-token encoder |
| Index manifest | The retriever searches with the tokenizer, model and casing the index was built with, so a model swap cannot silently corrupt results |
| Labels on frozen units, projected onto any chunking | Re-chunking would otherwise invalidate every label; all configurations are scored against the same relevant set |
| Pooled annotation from several systems | Labelling only what one system returns biases the test set towards it |
| Paired bootstrap on per-query nDCG | 30 dev queries are too few to read differences of a few points without an interval |
| Public chat: BM25 in the Worker, no embeddings | Search in the browser needed a 118 MB model that Hugging Face stopped serving to the site. Unaccented words plus word pairs find the same passages with or without tone marks and need no model ([numbers](docs/DEMO.md#search-quality)) |
| Intake-year table for regulations | "Newest version" is the wrong filter: the 2025 decision does not replace the 2023 certificate table. Each regulation states which intake years it covers, in one reviewed file |
| Gemini API, fixed refusal sentence, citation check | The server holds the API key; refusals and citation errors are detectable without a judge model |

## Quickstart

```bash
python -m venv .venv
.venv/Scripts/activate        # Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"

huflit-qa query "điều kiện xét tốt nghiệp" -k 5
huflit-qa query "chuẩn đầu ra ngoại ngữ" --doc-type quy_che --newest-only --rerank BAAI/bge-reranker-v2-m3
huflit-qa eval
```

The repository ships with a prebuilt index; run `huflit-qa index` to rebuild it. Settings are documented in [.env.example](.env.example).

## Answering questions (RAG)

```bash
# Set GEMINI_API_KEY in .env or the environment first.
huflit-qa ask "Mỗi học kỳ được đăng ký tối đa bao nhiêu tín chỉ?" --newest-only
huflit-qa eval-answers --split dev --output eval/results/answers_dev.json
```

The Gemini integration has not been benchmarked against the historical Qwen results. The model must answer only from the numbered sources, cite them, prefer the newest version of a regulation and say a fixed sentence when the sources do not contain the answer. `eval-answers` scores grounding, citation precision against the relevance labels, and refusals (see [docs/EVALUATION.md](docs/EVALUATION.md)).

## API and chat page

```bash
huflit-qa serve --port 8080          # chat page at http://127.0.0.1:8080/, OpenAPI docs at /docs
```

| Endpoint | |
|---|---|
| `GET /health`, `GET /ready` | Liveness; readiness reports the loaded index, the mode (`rag` or `search`) and whether the LLM is reachable |
| `POST /v1/search` | Hybrid search with metadata filters (`doc_type`, `issuer_unit`, `year_from`, `newest_only`) |
| `POST /v1/ask` | Answer with numbered sources and a citation check (`grounded`, `refused`, invalid citations) |
| `POST /v1/ask/stream` | The same as server-sent events: `sources`, then `token`s, then `done` |
| `GET /metrics` | Prometheus request counts and latency histograms |

`HUFLIT_GENERATION__ENABLED=false` runs search only. Every response carries an `x-request-id`; logs include it with the route, status and duration.

## Docker

```bash
docker compose up -d   # FastAPI + Qdrant; GEMINI_API_KEY is read from .env
```

The API image is CPU-only (PyTorch CPU wheels), runs as a non-root user, ships the prebuilt index and the embedding model so it starts offline, and has a health check. Tagging `v*` publishes it to GitHub Container Registry. Cloudflare Workers serves the public web app and calls Gemini; `scripts/deploy_space.py` can deploy the Docker image to a Hugging Face Space (needs a PRO plan).

## Data

1,342 chunks from 626 documents (729 regulation, 613 announcement), posted between 07/2020 and 12/2026; see the [data card](docs/DATA_CARD.md). The documents belong to HUFLIT; they are public on the portal and used here for research. The full corpus is kept in a private Hugging Face dataset (`huflit-qa download-data`).

## Development

```bash
make check                 # ruff lint + format check, mypy, unit tests
pytest tests/integration   # end to end on a tiny corpus with the real embedding model
make format                # auto-fix lint and formatting
```

## License

MIT — see [LICENSE](LICENSE).
