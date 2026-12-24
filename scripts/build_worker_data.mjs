// Build the corpus and search index bundled into the Cloudflare Worker:
//   node scripts/build_worker_data.mjs
// Reads data/index/chunks.json + data/doc_status.json, writes deploy/cloudflare/data/ (git-ignored)
// and copies the stylesheet and UI helpers shared with the API's chat page.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { tokens } from "../deploy/cloudflare/text.mjs";

const ROOT = path.join(path.dirname(fileURLToPath(import.meta.url)), "..");
const read = (file) => JSON.parse(fs.readFileSync(path.join(ROOT, file), "utf8"));
const STUDENT_ID = /MSSV\s*:?\s*(\d{2}[A-Z]{2}\d+|\[đã ẩn\])/i; // notices naming one student are not published

const docKey = (chunk) => chunk.chunk_id.replace(/_d\d+$/, "").replace(/_p\d+$/, "");

export function buildChunks(source, status) {
  const out = [];
  const seen = new Set();
  const used = new Set();
  const dropped = [];
  for (const chunk of source) {
    if (seen.has(chunk.chunk_id)) throw new Error(`Duplicate chunk ${chunk.chunk_id}`);
    seen.add(chunk.chunk_id);
    if (STUDENT_ID.test(chunk.text)) { dropped.push(chunk.chunk_id); continue; }
    const key = docKey(chunk);
    const doc = status.documents[key];
    if (chunk.doc_type === "quy_che" && !doc) throw new Error(`data/doc_status.json has no entry for ${key}`);
    if (doc) used.add(key);
    const base = {
      id: chunk.chunk_id, doc: key, title: doc?.title || chunk.doc_title, section: chunk.chunk_title || "",
      type: chunk.doc_type, url: chunk.source_url, posted: chunk.date_posted, issued: chunk.issued_date,
      unit: chunk.issuer_unit, text: chunk.text.trim(),
      from: doc?.cohort_from, to: doc?.cohort_to, topic: doc?.topic, note: doc?.note,
      national: doc?.status === "national_reference" || undefined, amended: doc?.amended_by,
    };
    const table = status.tables[chunk.chunk_id];
    if (table?.kind === "penalty") out.push(...splitPenalties(base));
    else if (table) out.push(...splitTable(base, table));
    else out.push(base);
  }
  for (const extra of status.extra_passages || []) {
    const text = fs.readFileSync(path.join(ROOT, extra.file), "utf8").trim();
    out.push({ id: extra.id, doc: extra.id, title: extra.title, section: "", type: "quy_che", url: extra.url,
      posted: extra.posted, text });
  }
  const unused = Object.keys(status.documents).filter((key) => !used.has(key));
  if (unused.length) throw new Error(`data/doc_status.json lists documents not in the index: ${unused}`);
  return { chunks: out, dropped };
}

// One passage per major, so a question about one major is not answered from the whole table.
function splitTable(base, table) {
  const rows = base.text.split("\n").filter((line) => line.startsWith("|")).slice(2);
  return rows.flatMap((row, i) => {
    const [no, major, language, it] = row.split("|").slice(1).map((c) => c.replace(/\s*<br>\s*hoặc\s*<br>\s*/g, " hoặc ").replace(/\s*<br>\s*/g, "; ").trim());
    if (table.skip?.[no]) return [];
    let { cohort_from: from, cohort_to: to } = table;
    const since = /từ khóa (\d{4}) trở về sau/.exec(major);
    const until = /từ khóa (\d{4}) trở về trước/.exec(major);
    if (since) from = Number(since[1]);
    if (until) { from = undefined; to = Number(until[1]); }
    const range = until ? `khóa ${to} trở về trước` : `từ khóa ${from}`;
    return [{ ...base, id: `${base.id}_r${i + 1}`, section: `Chuẩn đầu ra ngành ${major}`, from, to, amended: table.amended?.[no],
      text: `Chuẩn đầu ra ngoại ngữ, tin học để tốt nghiệp ngành ${major}, áp dụng ${range}.\n` +
        `Ngoại ngữ (đạt một trong các chứng chỉ sau hoặc tương đương): ${language}.\nTin học: ${it}.` }];
  });
}

// "Thi hộ | | | Lần 1 | Lần 2" means nothing without the header, so each offence becomes a sentence.
function splitPenalties(base) {
  const lines = base.text.split("\n");
  const rows = lines.filter((line) => /^\| \d+\. \|/.test(line));
  if (!rows.length) throw new Error(`${base.id} no longer holds the penalty table`);
  const levels = ["khiển trách", "cảnh cáo", "đình chỉ học tập có thời hạn", "buộc thôi học"];
  return [{ ...base, text: lines.filter((line) => !line.startsWith("|")).join("\n").trim() }, ...rows.map((row, i) => {
    const [, offence, ...cells] = row.split("|").slice(1, -1).map((c) => c.trim());
    const steps = levels.map((level, k) => cells[k] && `${cells[k].toLowerCase()}: ${level}`).filter(Boolean);
    return { ...base, id: `${base.id}_r${i + 1}`, section: "Khung xử lý kỷ luật sinh viên",
      text: [`Hành vi vi phạm: ${offence}`, steps.length && `Hình thức xử lý (số lần tính trong cả khóa học): ${steps.join("; ")}.`,
        cells[4] && `Ghi chú: ${cells[4]}`].filter(Boolean).join("\n") };
  })];
}

// term -> "chunk:count,chunk:count"; kept as strings and parsed per query to keep Worker start-up cheap.
export function buildIndex(chunks) {
  const postings = new Map();
  const lengths = chunks.map((chunk, i) => {
    const list = tokens([chunk.title, chunk.section, chunk.text].join(" "));
    const counts = new Map();
    for (const t of list) counts.set(t, (counts.get(t) || 0) + 1);
    for (const [t, n] of counts) {
      if (!postings.has(t)) postings.set(t, []);
      postings.get(t).push(`${i}:${n}`);
    }
    return list.length;
  });
  // Words found in over half of the passages barely affect the ranking but cost the most to score.
  const useful = [...postings].filter(([, list]) => list.length <= chunks.length / 2);
  return { lengths, postings: Object.fromEntries(useful.map(([t, list]) => [t, list.join(",")])) };
}

function main() {
  const status = read("data/doc_status.json");
  const { chunks, dropped } = buildChunks(read("data/index/chunks.json"), status);
  const newest = chunks.map((c) => c.posted).filter(Boolean).sort().at(-1);
  const out = path.join(ROOT, "deploy/cloudflare/data");
  fs.mkdirSync(out, { recursive: true });
  const write = (name, value) => fs.writeFileSync(path.join(out, name), JSON.stringify(value));
  write("chunks.json", chunks);
  write("index.json", buildIndex(chunks));
  write("meta.json", { newest, passages: chunks.length, documents: new Set(chunks.map((c) => c.doc)).size,
    missing_exit: status.missing_exit });
  for (const name of ["app.css", "ui.js"]) {
    fs.copyFileSync(path.join(ROOT, "src/huflit_qa/api/static", name), path.join(ROOT, "deploy/static", name));
  }
  console.log(`${chunks.length} passages, newest ${newest}, left out (names a student): ${dropped.join(", ") || "none"}`);
}

if (process.argv[1] === fileURLToPath(import.meta.url)) main();
