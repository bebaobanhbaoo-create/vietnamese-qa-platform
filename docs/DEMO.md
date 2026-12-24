# Public chat on Cloudflare

The [public chat](https://huflit-regulation-qa.bebaobanhbaoo.workers.dev/) is one Cloudflare Worker: a static page plus `POST /api/chat`. Everything after the student presses **Hỏi** happens in the Worker, so a phone downloads no model.

```
message -> fixed replies (greeting, personal data, crisis)
        -> follow-up rewritten into a full question (Gemini, only when there is history)
        -> intake year known? exit requirements are never answered without it
        -> BM25 on unaccented words, limited to the rules of that intake year
        -> Gemini, streamed -> citation, number and date checks
```

| File | |
|---|---|
| [`data/doc_status.json`](../data/doc_status.json) | Which intake years each regulation covers, what amends it, which documents are missing. Edit this when the university publishes a rule |
| [`scripts/build_worker_data.mjs`](../scripts/build_worker_data.mjs) | Builds passages and index from `data/index/chunks.json`. Fails on a regulation without a status entry; leaves out notices that name a student |
| [`deploy/cloudflare/`](../deploy/cloudflare) | `worker` (endpoint), `router` (fixed replies, offices), `retrieval`, `gemini` (prompts), `check` |
| [`deploy/static/`](../deploy/static) | The page |

## Run, test, deploy

Needs Node 22 or later. No Python.

```sh
npm ci
npm test
npm run dev                               # http://localhost:8787, reads GEMINI_API_KEY from .env
npx wrangler login
npx wrangler secret put GEMINI_API_KEY    # once
npm run deploy
```

For Workers Builds use `npm ci && npm run build` and `npx wrangler deploy`. `GEMINI_MODEL` overrides the model.

## Endpoint

`POST /api/chat` takes `{message, cohort, history, session}` and answers with server-sent events: `meta`, `sources`, `token`…, `done` or `error {code}`. `done.outcome` is `answered`, `refused`, `need_cohort`, `missing_document`, `chat`, `personal` or `support`.

- **Limits** per minute and Cloudflare location: 6 per browser, 40 per IP (a campus shares one), 60 in total. There is no daily cap in the Worker; set one on the key in Google AI Studio. The free Gemini tier refused requests above roughly 15 a minute during testing, and a follow-up uses two.
- **Privacy:** e-mail addresses, phone numbers and student codes are masked before anything reaches Google. Logs hold outcome, duration and turn count, never the question. On the free Gemini tier Google may use submitted text to improve its products; the page asks people not to enter personal data.
- **Failure:** an attempt without text after 8 seconds, or refused for quota, is repeated once on `gemini-3.5-flash-lite`; after that the page shows the closest passages.

## Search quality

nDCG@10 0.647, Hit@5 0.859 and Hit@10 0.923 on the 78 answerable test queries, the same with and without tone marks ([method](../eval/EXPERIMENTS_4.md)). The Worker does not use embeddings; the hybrid scores in the README belong to the Python package.

## Answer check

[`eval/chat_cases.jsonl`](../eval/chat_cases.jsonl) holds 47 messages with expected outcomes: rules per intake year, unaccented typing, follow-ups, expired deadlines, missing documents, off-topic and prompt-injection attempts. They were written alongside the bot, so they are a regression check, not a benchmark.

```sh
node scripts/run_chat_eval.mjs --out eval/results/chat_cases.json   # about 4 minutes, calls Gemini
```

Last run, 25/12/2026, on the public site: 47 of 47 as expected; median 3.0 s to a full answer, 5.9 s at most ([replies](../eval/results/chat_cases.json)). Earlier runs that day failed on follow-ups, a missed deadline and lateness wording, and those cases were fixed rather than removed.
