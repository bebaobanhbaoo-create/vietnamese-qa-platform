// The public chat: static page + POST /api/chat, answered as server-sent events.
//   meta -> sources -> token* -> done, or error at any point.
import chunks from "./data/chunks.json" with { type: "json" };
import index from "./data/index.json" with { type: "json" };
import meta from "./data/meta.json" with { type: "json" };
import { checkAnswer, datesPassed } from "./check.mjs";
import { chatPayload, GeminiError, rewrite, stream } from "./gemini.mjs";
import { applies, asksMinistry, cohortIn, createRetriever, excerpt, spellCohort } from "./retrieval.mjs";
import { asksExitRequirement, cannedReply, missingExitDocument, officeFor } from "./router.mjs";

export { GeminiRelay } from "./gemini.mjs";

const MAX_BYTES = 16384, MAX_SOURCES = 12, MAX_WORDS = 6000, MAX_WORDS_EACH = 400, MAX_WORDS_TOP = 900, TOP = 4;
const { search } = createRetriever(chunks, index);
const json = (body, status = 200) => Response.json(body, { status, headers: { "Cache-Control": "no-store" } });

async function readBody(request) {
  const reader = request.body?.getReader();
  if (!reader) return null;
  const decoder = new TextDecoder();
  let bytes = 0, text = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    bytes += value.byteLength;
    if (bytes > MAX_BYTES) { await reader.cancel(); return null; }
    text += decoder.decode(value, { stream: true });
  }
  try { return JSON.parse(text + decoder.decode()); } catch { return null; }
}

// Contact details and student codes are not needed to find a rule, so Google never receives them.
export const maskPersonal = (text) => text
  .replace(/[\w.+-]+@[\w-]+(?:\.[\w-]+)+/g, "[email]")
  .replace(/\b(\d{2})DH\d{4,}\b/gi, "khóa 20$1")
  .replace(/(?:\+84|\b0)(?:[ .-]?\d){9}\b/g, "[số điện thoại]");

function parse(input) {
  const message = typeof input?.message === "string" ? input.message.trim() : "";
  if (message.length < 2 || message.length > 500) return null;
  const cohort = Number.isInteger(input.cohort) && input.cohort >= 2010 && input.cohort <= 2035 ? input.cohort : null;
  const history = (Array.isArray(input.history) ? input.history : [])
    .filter((h) => (h?.role === "user" || h?.role === "assistant") && typeof h.text === "string" && h.text.trim())
    .slice(-6).map((h) => ({ role: h.role, text: maskPersonal(h.text.trim().slice(0, 800)) }));
  const session = /^[\w-]{8,64}$/.test(input.session) ? input.session : "none";
  return { message: spellCohort(maskPersonal(message)), raw: message, cohort, history, session };
}

export function selectSources(query, cohort, today) {
  const ministry = asksMinistry(query);
  let left = MAX_WORDS;
  const picked = [];
  for (const chunk of search(query, { filter: (c) => applies(c, { cohort, ministry }), limit: MAX_SOURCES })) {
    if (left < 40) break;
    const text = excerpt(chunk.text, query, Math.min(picked.length < TOP ? MAX_WORDS_TOP : MAX_WORDS_EACH, left));
    left -= text.split(/\s+/).length;
    picked.push({ ...chunk, excerpt: text, past: chunk.type === "thong_bao" && datesPassed(chunk.text, today) });
  }
  return picked;
}

const publicSource = (s) => ({ title: s.title, section: s.section, type: s.type, url: s.url, posted: s.posted,
  issued: s.issued, unit: s.unit, from: s.from, to: s.to, note: s.note, text: s.excerpt });

async function allowed(env, ip, session) {
  const limits = [[env.ASK_LIMIT, `${ip}:${session}`], [env.IP_LIMIT, ip], [env.TOTAL_LIMIT, "all"]];
  for (const [limiter, key] of limits) if (limiter && !(await limiter.limit({ key })).success) return false;
  return true;
}

async function answer({ message, raw, cohort: saved, history, session }, { env, ip, signal, send }) {
  const canned = cannedReply(raw, meta);
  if (canned) {
    send("token", canned.text);
    return send("done", { outcome: canned.outcome, cited: [], warnings: [] });
  }
  if (!(await allowed(env, ip, session))) return send("error", { code: "rate" });

  const query = history.length && env.GEMINI_API_KEY ? await rewrite(env, message, history, signal) : message;
  // The most recent mention of an intake year wins; the choice saved on the page comes last.
  const mentioned = history.filter((h) => h.role === "user").map((h) => cohortIn(h.text)).filter(Boolean).at(-1);
  const cohort = cohortIn(raw) || cohortIn(query) || mentioned || saved;
  send("meta", { query: query === message ? null : query, cohort });

  if (asksExitRequirement(query)) {
    if (!cohort) return send("done", { outcome: "need_cohort", cited: [], warnings: [] });
    const gap = missingExitDocument(query, cohort, meta.missing_exit);
    if (gap) {
      send("token", `Chuẩn đầu ra của khóa ${cohort} nằm trong “${gap.title}”, và mình chưa có văn bản này. Mình không lấy mức của khóa khác để trả lời vì có thể sai với bạn.`);
      return send("done", { outcome: "missing_document", cited: [], warnings: [], office: officeFor(query) });
    }
  }
  // The day in Viet Nam, so that a deadline counts as passed at the right moment.
  const today = new Date(Date.now() + 7 * 3600000).toISOString().slice(0, 10);
  const sources = selectSources(query, cohort, today);
  send("sources", sources.map(publicSource));
  if (!sources.length) {
    send("token", "Mình không tìm thấy văn bản nào khớp với câu hỏi này. Bạn thử diễn đạt cụ thể hơn nhé.");
    return send("done", { outcome: "refused", cited: [], warnings: [], office: officeFor(query) });
  }
  if (!env.GEMINI_API_KEY) return send("error", { code: "unconfigured" });

  const pieces = stream(env, chatPayload({ query, sources, cohort, history, today, newest: meta.newest }), signal);
  let text = "", step;
  while (!(step = await pieces.next()).done) { text += step.value; send("token", step.value); }
  if (!text.trim()) throw new GeminiError("unavailable");
  const { unknown, ...result } = checkAnswer(text, sources, `${query} ${today.replaceAll("-", " ")} ${cohort || ""}`, step.value);
  const past = result.cited.some((n) => sources[n - 1].type === "thong_bao") && datesPassed(text, today);
  send("done", { ...result, unknown, past, office: result.outcome === "refused" ? officeFor(query) : undefined });
}

function chat(input, env, ip) {
  const abort = new AbortController();
  const signal = AbortSignal.any([abort.signal, AbortSignal.timeout(60000)]);
  const started = Date.now();
  const encoder = new TextEncoder();
  const body = new ReadableStream({
    async start(controller) {
      let outcome = "aborted";
      const send = (event, data) => {
        if (event === "done") outcome = data.outcome;
        if (event === "error") outcome = data.code;
        if (!abort.signal.aborted) controller.enqueue(encoder.encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`));
      };
      try {
        await answer(input, { env, ip, signal, send });
      } catch (error) {
        if (!(error instanceof GeminiError)) console.error(error);
        send("error", { code: error instanceof GeminiError ? error.code : "internal" });
      }
      // No question text, IP or session in the logs.
      console.log(JSON.stringify({ event: "chat", outcome, ms: Date.now() - started, turns: input.history.length }));
      if (!abort.signal.aborted) controller.close();
    },
    cancel() { abort.abort(); },
  });
  return new Response(body, { headers: { "Content-Type": "text/event-stream; charset=utf-8", "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff" } });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname === "/api/info") return json({ newest: meta.newest, passages: meta.passages, documents: meta.documents });
    if (url.pathname !== "/api/chat") {
      return url.pathname.startsWith("/api/") ? json({ code: "not_found" }, 404) : env.ASSETS.fetch(request);
    }
    if (request.method !== "POST") return json({ code: "method" }, 405);
    const origin = request.headers.get("origin");
    if (origin && origin !== url.origin) return json({ code: "origin" }, 403);
    if (!request.headers.get("content-type")?.startsWith("application/json")) return json({ code: "content_type" }, 415);
    const input = parse(await readBody(request));
    if (!input) return json({ code: "invalid" }, 400);
    return chat(input, env, request.headers.get("CF-Connecting-IP") || "local");
  },
};
