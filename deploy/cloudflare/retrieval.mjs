// BM25 over unaccented words, inside the Worker. No model download for the student's phone.
import { fold, tokens } from "./text.mjs";

const K1 = 1.5, B = 0.75;
const NEXT_FOR = 4;
const AGE_DECAY = 0.85; // a notice loses 15% per year behind the newest one; regulations do not age

// What students type -> what the regulations say. Matched on unaccented text.
const SYNONYMS = [
  [/\b(rot|truot|no) (mon|hoc phan)\b/, "không đạt học phần học lại"],
  [/\btien hoc\b/, "học phí"],
  [/\bthi (ho|thay)\b/, "thi thay nhờ thi hộ"],
  [/\bra truong\b/, "tốt nghiệp chuẩn đầu ra"],
  [/\b(toeic|ielts|toefl|hsk|topik|jlpt)\b/, "chuẩn đầu ra ngoại ngữ"],
  // "muon" alone is ambiguous: muộn (late) or muốn (want).
  [/\b(tre|den muon|muon \d+ phut) .*\b(thi|phong thi)\b|\bthi .*\b(tre|muon \d+ phut)\b|\bphong thi muon$/, "đến chậm quá phút không được dự thi"],
  [/\bgpa\b/, "điểm trung bình"],
  [/\bduoi hoc\b/, "buộc thôi học"],
  [/\bdrl\b/, "điểm rèn luyện"],
  [/\b(hoc bong|hb)\b/, "học bổng"],
  [/\bcntt\b/, "công nghệ thông tin"],
  [/\bbhyt\b/, "bảo hiểm y tế"],
  [/\bktx\b/, "ký túc xá"],
];

export const expand = (query) => {
  const plain = fold(query);
  return [query, ...SYNONYMS.filter(([re]) => re.test(plain)).map(([, extra]) => extra)].join(" ");
};

// "khóa 2023", "K2023", "k29" (K30 = 2024) or a student code such as 23DH...
export function cohortIn(text) {
  const plain = fold(text);
  const year = /\b(?:khoa|k)\s*(20[12]\d)\b/.exec(plain) || /\bnhap hoc (?:nam )?(20[12]\d)\b/.exec(plain);
  if (year) return Number(year[1]);
  const number = /\b(?:khoa|k)\s*(2\d|3\d)\b/.exec(plain);
  if (number) return 1994 + Number(number[1]);
  const code = /\b(\d{2})dh\d*\b/.exec(plain);
  return code ? 2000 + Number(code[1]) : null;
}

// Models do not know that K29 means the 2023 intake.
export const spellCohort = (text) =>
  text.replace(/(?<![\p{L}\d])(?:kh[oó]a|kho[aá]|k)\s*(2\d|3\d)(?!\d)/giu, (_, n) => `khóa ${1994 + Number(n)}`);

export const asksMinistry = (query) => /\b(bo giao duc|bo gd|cua bo|thong tu)\b/.test(fold(query));

export const DEFAULT_COHORT = 2021; // the current training regulation starts here

export function applies(chunk, { cohort, ministry }) {
  if (chunk.national) return Boolean(ministry);
  const year = cohort || (chunk.topic === "exit" ? null : DEFAULT_COHORT);
  if (!year) return true;
  return !(chunk.from && year < chunk.from) && !(chunk.to && year > chunk.to);
}

export function createRetriever(chunks, index) {
  const average = index.lengths.reduce((a, b) => a + b, 0) / index.lengths.length;
  const newest = Math.max(...chunks.map((c) => Date.parse(c.posted) || 0));
  const age = chunks.map((c) => (c.type === "thong_bao" && c.posted ? (newest - Date.parse(c.posted)) / 31557600000 : 0));

  const position = new Map(chunks.map((c, i) => [c, i]));

  function search(query, { filter = () => true, limit = 12, decay = AGE_DECAY } = {}) {
    const scores = new Map();
    for (const term of new Set(tokens(expand(query)))) {
      if (!Object.hasOwn(index.postings, term)) continue;
      const list = index.postings[term].split(",");
      const idf = Math.log(1 + (chunks.length - list.length + 0.5) / (list.length + 0.5));
      for (const entry of list) {
        const [i, tf] = entry.split(":").map(Number);
        const norm = tf + K1 * (1 - B + (B * index.lengths[i]) / average);
        scores.set(i, (scores.get(i) || 0) + (idf * tf * (K1 + 1)) / norm);
      }
    }
    const ranked = [...scores].map(([i, score]) => [i, score * decay ** age[i]])
      .filter(([i]) => filter(chunks[i])).sort((a, b) => b[1] - a[1] || a[0] - b[0])
      .slice(0, limit).map(([i]) => chunks[i]);
    return withNext(withAmendments(ranked, limit), filter);
  }

  // Regulations were split clause by clause, so the clause after a good match often holds the
  // number the question asks for. Add it for the best matches.
  function withNext(ranked, filter) {
    const extra = [];
    for (const chunk of ranked.slice(0, NEXT_FOR)) {
      const next = chunks[position.get(chunk) + 1];
      if (chunk.type === "quy_che" && next?.doc === chunk.doc && !ranked.includes(next) && !extra.includes(next) && filter(next)) extra.push(next);
    }
    return ranked.concat(extra);
  }

  // A changed regulation is never shown without the document that changed it.
  function withAmendments(ranked, limit) {
    const wanted = new Set(ranked.map((c) => c.amended).filter(Boolean));
    const extra = chunks.filter((c) => wanted.has(c.doc) && !ranked.includes(c));
    return [...ranked.slice(0, Math.max(0, limit - extra.length)), ...extra];
  }
  return { search };
}

// A long passage is cut to its opening, where notices state their dates, plus the part that matches
// the question best.
export function excerpt(text, query, maxWords) {
  const all = text.split(/(?<=\s)/);
  if (all.length <= maxWords) return text;
  const opening = Math.floor(maxWords / 2);
  return `${all.slice(0, opening).join("").trim()}\n${bestWindow(all.slice(opening), query, maxWords - opening)}`;
}

function bestWindow(words, query, maxWords) {
  const wanted = new Set(tokens(expand(query)));
  const hits = words.map((w, i) => {
    const [a] = tokens(w), [b] = tokens(words[i + 1] || "");
    return (wanted.has(a) ? 1 : 0) + (a && b && wanted.has(`${a}_${b}`) ? 3 : 0);
  });
  let sum = hits.slice(0, maxWords).reduce((a, b) => a + b, 0), best = sum, start = 0;
  for (let i = maxWords; i < words.length; i++) {
    sum += hits[i] - hits[i - maxWords];
    if (sum > best) { best = sum; start = i - maxWords + 1; }
  }
  const body = words.slice(start, start + maxWords).join("").trim();
  return `${start ? "[…] " : ""}${body}${start + maxWords < words.length ? " […]" : ""}`;
}
