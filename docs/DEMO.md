# Cloudflare deployment

The [public app](https://huflit-regulation-qa.bebaobanhbaoo.workers.dev/) serves the browser retriever and a same-origin answer endpoint from one Cloudflare Worker. Searching uses the local browser index. Selecting **Trả lời bằng Gemini** sends the question and up to five ranked passage IDs to the Worker. It resolves the IDs against its own copy of the corpus and calls Google AI Studio with the numbered passages. The Python CLI and FastAPI use the same model and Vietnamese instructions.

## Build and deploy

Run from the repository root with Python 3.11 and Node 22 or later:

```sh
python -m pip install numpy==2.3.5 qdrant-client==1.19.1
python scripts/build_static_demo.py
npx wrangler@4 login
npx wrangler@4 secret put GEMINI_API_KEY
npx wrangler@4 deploy
```

Use a Google AI Studio key for the secret. On first use, Wrangler may offer to create the Worker. Its deployment output gives the public URL. To use Cloudflare Workers Builds for subsequent pushes, connect this repository to the same Worker, select branch `main`, use the first two Python commands joined by `&&` as the build command and `npx wrangler@4 deploy` as the deploy command. The API key belongs in the Worker's runtime secrets.

For local web development, set `GEMINI_API_KEY` in `.dev.vars` and run `npx wrangler@4 dev` after the build. For Python CLI, FastAPI or Docker Compose, set the key in `.env`. Override the model with Worker variable `GEMINI_MODEL` or Python setting `HUFLIT_GENERATION__MODEL`. The public answer endpoint limits each IP to six requests per minute per Cloudflare location. Search also works while generation is unavailable.

## Browser retrieval

| Part | Python (`huflit-qa`) | Browser ([deploy/static](../deploy/static)) |
|---|---|---|
| Chunks, metadata | `data/index/chunks.json` | exported by `scripts/build_static_demo.py` |
| BM25 | `rank_bm25.BM25Okapi`, lowercase + whitespace tokens | JavaScript port of the same formula (k1 1.5, b 0.75, ε 0.25), stable sort |
| Passage vectors | Qdrant (`data/index/qdrant`) | the same float32 vectors, read back from Qdrant |
| Query vector | `paraphrase-multilingual-MiniLM-L12-v2`, PyTorch | `Xenova/paraphrase-multilingual-MiniLM-L12-v2`, ONNX 8-bit, transformers.js 3.8.0 |
| Fusion | RRF, k = 60, top 20 per retriever | same |

## Parity with the Python retriever (159 test queries, top 10)

| | Same order | Mean overlap | Same top-1 |
|---|---|---|---|
| BM25 | 159 / 159 | 1.000 | 159 / 159 |
| Dense, ONNX 8-bit | 4 / 159 | 0.906 | 139 / 159 |
| Dense, ONNX fp32 (first 60 queries) | 50 / 60 | 0.998 | 58 / 60 |
| Hybrid, ONNX 8-bit | 21 / 159 | 0.933 | 150 / 159 |

The fp32 run shows the dense differences come from 8-bit quantisation of the query encoder, not from the port. Effect on quality, 50 labelled queries:

| | nDCG@10 | Hit@10 |
|---|---|---|
| Python | 0.621 | 0.840 |
| Browser, 8-bit | 0.607 | 0.840 |

These numbers were measured while the Python side used FAISS. With Qdrant the Python side scores 0.618 nDCG@10: every score is the same, only the order of exact ties changed ([details](../eval/EXPERIMENTS_2C.md#qdrant-as-the-only-store)).

The page uses the 8-bit model (118 MB, cached after the first visit) rather than fp32 (470 MB). Until it has loaded, the page searches with BM25 alone and says so.
