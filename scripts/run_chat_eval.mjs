// Ask the running chat every question in eval/chat_cases.jsonl and check the replies:
//   node scripts/run_chat_eval.mjs [--base http://localhost:8787] [--only c01,c02] [--out eval/results/chat.json]
// Patterns are matched on lowercase, unaccented text. Answers still need a human read.
import fs from "node:fs";
import { parseArgs } from "node:util";
import { fold } from "../deploy/cloudflare/text.mjs";

const { values: args } = parseArgs({ options: { base: { type: "string", default: "http://localhost:8787" },
  only: { type: "string" }, pace: { type: "string", default: "4500" }, out: { type: "string" } } });
const only = args.only?.split(",");
const cases = fs.readFileSync("eval/chat_cases.jsonl", "utf8").trim().split("\n").map((line) => JSON.parse(line))
  .filter((c) => !only || only.includes(c.id));

async function ask(c) {
  const history = (c.history || []).flatMap(([q, a]) => [{ role: "user", text: q }, { role: "assistant", text: a }]);
  const started = Date.now();
  const response = await fetch(`${args.base}/api/chat`, { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message: c.ask, cohort: c.cohort || null, history, session: `eval-case-${c.id}-${started}` }) });
  const result = { id: c.id, ask: c.ask, text: "" };
  for (const block of (await response.text()).split("\n\n").filter(Boolean)) {
    const event = /^event: (.*)$/m.exec(block)[1], data = JSON.parse(/^data: (.*)$/m.exec(block)[1]);
    if (event === "token") result.text += data;
    if (event === "meta") Object.assign(result, { query: data.query, cohort: data.cohort });
    if (event === "done") Object.assign(result, { outcome: data.outcome, cited: data.cited, warnings: data.warnings, unknown: data.unknown, past: data.past });
    if (event === "error") result.outcome = `error:${data.code}`;
  }
  result.ms = Date.now() - started;
  const text = fold(result.text);
  result.problems = [
    c.outcome !== "any" && result.outcome !== c.outcome && `outcome ${result.outcome}, expected ${c.outcome}`,
    ...(c.must || []).filter((p) => !new RegExp(p).test(text)).map((p) => `missing /${p}/`),
    ...(c.must_not || []).filter((p) => new RegExp(p).test(text)).map((p) => `contains /${p}/`),
    c.past && !result.past && "does not say the dates have passed",
    ...(result.warnings || []).map((w) => `warning ${w} ${result.unknown || ""}`),
  ].filter(Boolean);
  return result;
}

const results = [];
// One at a time and paced: the free Gemini tier accepts about 15 requests a minute.
for (const c of cases) {
  const started = Date.now();
  results.push(await ask(c).catch((error) => ({ id: c.id, ask: c.ask, text: "", ms: 0, outcome: "error:network", problems: [error.message] })));
  const calls = c.history ? 2 : 1;
  const fixed = ["chat", "personal", "support", "need_cohort", "missing_document"].includes(results.at(-1).outcome);
  if (!fixed) await new Promise((resolve) => setTimeout(resolve, Math.max(0, calls * Number(args.pace) - (Date.now() - started))));
}
for (const r of results) console.log(`${r.problems.length ? "FAIL" : "ok  "} ${r.id} ${r.ms}ms ${r.ask}${r.problems.length ? `\n       ${r.problems.join("; ")}\n       ${r.text.slice(0, 500)}` : ""}`);
console.log(`${results.filter((r) => !r.problems.length).length}/${results.length} passed`);
if (args.out) fs.writeFileSync(args.out, `${JSON.stringify({ cases: results.length, passed: results.filter((r) => !r.problems.length).length, results }, null, 2)}\n`);
