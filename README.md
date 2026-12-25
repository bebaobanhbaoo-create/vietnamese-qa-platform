# HUFLIT Regulation Chatbot

[![CI](https://github.com/bebaobanhbaoo-create/vietnamese-qa-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/bebaobanhbaoo-create/vietnamese-qa-platform/actions/workflows/ci.yml)

A Vietnamese chatbot that answers students' questions about the regulations and announcements of HUFLIT (Ho Chi Minh City University of Foreign Languages – Information Technology). Every answer cites the document it comes from; when the documents do not say, so does the bot.

**[Try it](https://huflit-regulation-qa.bebaobanhbaoo.workers.dev/)** · [How the chat works](docs/DEMO.md) · [Evaluation](eval/EXPERIMENTS_4.md) · [Data pipeline](docs/PIPELINE.md)

![A student asks, without tone marks, which TOEIC score IT needs, then follows up with "còn ngành ngôn ngữ anh?". Both answers cite the rule for the 2023 intake](docs/chat.jpg)

*Designed and built by [Mai Dong Anh](https://github.com/bebaobanhbaoo-create). A personal project, not an official university service.*

## What it does

- **Understands how students type:** no tone marks, abbreviations ("k29", "cntt"), and follow-ups such as "còn ngành ngôn ngữ anh?".
- **Applies the right rule:** requirements differ by intake year, so the bot asks for the year when it matters and never answers from another year's rule.
- **Checks itself:** citations, numbers that appear in no source, and deadlines that have already passed are flagged under the answer.
- **Stays useful when it cannot answer:** it shows the closest documents and the office to contact.

## Results

Retrieval on 78 held-out test queries. The configuration was chosen on a separate dev split and scored once on test ([method](eval/EXPERIMENTS_4.md)).

| System | nDCG@10 | Hit@10 | MRR@10 |
|---|---|---|---|
| Baseline hybrid: original chunks, MiniLM | 0.545 | 0.859 | 0.640 |
| **Best hybrid: structure-aware chunks, Vietnamese word segmentation, bge-m3** | **0.754** | **0.987** | **0.842** |
| Public chat: BM25 on unaccented words, no embedding model | 0.647 | 0.923 | 0.752 |

- The best hybrid gains 0.21 nDCG@10 over the baseline (95% bootstrap interval 0.14 to 0.28). The public chat gives up part of that to run without a 2.3 GB model.
- The benchmark has 159 queries. Candidates were pooled from four retrieval systems and judged in two independent passes (Cohen's κ 0.90); disagreements were settled against the full text ([labelling method](eval/EXPERIMENTS_4.md#labels)).
- The public chat passes a regression suite of [47 conversations](eval/chat_cases.jsonl): rules per intake year, unaccented typing, follow-ups, expired deadlines, off-topic questions and prompt injection.

## Architecture

The repository holds two applications that share the same corpus.

```mermaid
flowchart LR
    portal[(HUFLIT portal)] -->|weekly crawl| gate{quality gate}
    gate --> corpus[(1,342 passages<br/>626 documents)]

    corpus --> worker
    subgraph worker [Public chat: Cloudflare Worker]
        direction TB
        rewrite[rewrite follow-up] --> year[filter by intake year] --> bm25[BM25] --> gemini[Gemini, streamed] --> checks[check citations,<br/>numbers, dates]
    end

    corpus --> api
    subgraph api [Python package: CLI and FastAPI]
        direction TB
        hybrid["BM25 + Qdrant vectors, RRF"] --> rerank[optional reranker] --> llm[Gemini] --> cite[citation check]
    end
```

| Folder | |
|---|---|
| [`deploy/cloudflare`](deploy/cloudflare), [`deploy/static`](deploy/static) | Public chat: Worker and page |
| [`src/huflit_qa`](src/huflit_qa) | Crawling, chunking, indexing, hybrid search, API, evaluation |
| [`data/doc_status.json`](data/doc_status.json) | Which intake years each regulation covers, and what amends it |
| [`eval`](eval) | Test set, experiments and results |
| [`deploy/airflow`](deploy/airflow), [`.github/workflows`](.github/workflows) | Weekly refresh, CI, release |

## Run the chat

Needs Node 22 or later and a [Google AI Studio](https://aistudio.google.com/) key.

```bash
cp .env.example .env   # then fill in GEMINI_API_KEY
npm ci
npm run dev        # http://localhost:8787
npm test
```

[docs/DEMO.md](docs/DEMO.md) covers deployment, limits, privacy and the endpoint.

## Run the Python package

Needs Python 3.11. The repository ships with a prebuilt index, so there is nothing to build; the first search downloads the embedding model. `ask` and answers in the API need the Gemini key in `.env`.

```bash
python -m venv .venv
.venv/Scripts/activate        # Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"

huflit-qa query "điều kiện xét tốt nghiệp" -k 5
huflit-qa ask "Mỗi học kỳ được đăng ký tối đa bao nhiêu tín chỉ?"
huflit-qa serve --port 8080   # chat page at /, API docs at /docs
huflit-qa eval --split dev
```

`docker compose up -d` starts the API with a Qdrant server. Settings are listed in [.env.example](.env.example).

## Data

619 portal pages plus their attachments, posted between July 2020 and December 2026. Every Monday a GitHub Actions job fetches new pages, runs quality and retrieval-regression checks, and proposes the changes for review; the same steps exist as an Airflow DAG ([pipeline](docs/PIPELINE.md), [data card](docs/DATA_CARD.md)). Student codes in notices are masked. The documents belong to HUFLIT.

## Decisions worth explaining

| Decision | Why |
|---|---|
| Intake-year table instead of "newest version" | A 2025 decision does not replace the 2023 certificate table; filtering by date hid rules still in force |
| No embeddings in the public chat | The first version downloaded a 118 MB model to the browser, and it stopped loading when Hugging Face blocked the site. Unaccented BM25 needs no download and scores the same with or without tone marks |
| Qdrant rather than FAISS | Not for speed (3 ms against 0.08 ms), but for filters inside the search and incremental updates, with identical scores ([details](eval/EXPERIMENTS_2C.md#qdrant-as-the-only-store)) |
| Labels tied to frozen text units | Re-chunking would otherwise invalidate every label |
| Checks beyond citations | Of 20 answers from an earlier local model, 5 were not supported by the source they cited, although every citation pointed to a real document |

## Limits and next steps

- The public chat is refreshed by a manual deploy after a data update is reviewed.
- Scanned PDFs need manual transcription; one older regulation (3208_1) is a condensed copy, and the bot is told so.
- The free Gemini tier accepted about 15 requests a minute during testing, shared by all users.
- Next: collect real student questions and measure answer correctness on them.

## Development

```bash
make check                 # lint, format check, types, all Python tests
npm test                   # Worker and search tests
```

CI also runs an integration test with the real embedding model, builds the Docker image and validates the Airflow DAG.

## License

[MIT](LICENSE)
