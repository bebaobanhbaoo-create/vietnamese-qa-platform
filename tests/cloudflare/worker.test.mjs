import assert from "node:assert/strict";
import test from "node:test";
import worker from "../../deploy/cloudflare/worker.mjs";
import chunks from "../../deploy/static/data/chunks.json" with { type: "json" };

const chunk = chunks[0];
const env = { GEMINI_API_KEY: "test-key", ASK_LIMIT: { limit: async () => ({ success: true }) } };
function ask(chunk_ids = [chunk.chunk_id], bindings = env) {
  return worker.fetch(new Request("https://example.test/api/answer", {
    method: "POST", headers: { "content-type": "application/json" },
    body: JSON.stringify({ query: "Điều kiện tốt nghiệp?", chunk_ids }),
  }), bindings);
}

test("only the Worker supplies the key, prompt and corpus text", async (t) => {
  t.mock.method(globalThis, "fetch", async (url, options) => {
    assert.match(url, /^https:\/\/generativelanguage\.googleapis\.com\//);
    assert.equal(options.headers["x-goog-api-key"], "test-key");
    const payload = JSON.parse(options.body);
    assert.ok(payload.contents[0].parts[0].text.includes(chunk.doc_title));
    assert.ok(payload.systemInstruction.parts[0].text.includes("[1]"));
    return Response.json({ candidates: [{ content: { parts: [{ text: "Theo quy chế [1]." }] }, finishReason: "STOP" }] });
  });
  const response = await ask();
  assert.equal(response.status, 200);
  assert.deepEqual(await response.json(), { answer: "Theo quy chế [1]." });
});

test("invalid IDs, absent credentials and rate limits do not call Google", async (t) => {
  const fetch = t.mock.method(globalThis, "fetch", () => { throw Error("unexpected request"); });
  assert.equal((await ask(["unknown"])).status, 400);
  assert.equal((await ask([], {})).status, 200);
  assert.equal((await ask([chunk.chunk_id], {})).status, 503);
  assert.equal((await ask([chunk.chunk_id], { ...env, ASK_LIMIT: { limit: async () => ({ success: false }) } })).status, 429);
  assert.equal(fetch.mock.callCount(), 0);
});

test("out-of-range citations are not displayed as answers", async (t) => {
  t.mock.method(globalThis, "fetch", async () => Response.json({
    candidates: [{ content: { parts: [{ text: "Xem [1, 3]." }] }, finishReason: "STOP" }],
  }));
  assert.equal((await ask()).status, 502);
});
