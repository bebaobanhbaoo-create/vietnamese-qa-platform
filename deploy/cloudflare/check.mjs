// Checks run on every finished answer, without another model call.
import { REFUSAL } from "./gemini.mjs";

const GROUP = /\[(\d+(?:\s*[,;–-]\s*\d+)*)\]/g;

export function citedNumbers(answer) {
  const cited = new Set();
  for (const [, group] of answer.matchAll(GROUP)) {
    for (const part of group.split(/[,;]/)) {
      const [first, last = first] = part.match(/\d+/g).map(Number);
      for (let n = first; n <= Math.min(last, first + 20); n++) cited.add(n);
    }
  }
  return [...cited].sort((a, b) => a - b);
}

// Every dd/mm/yyyy in the text is before today (ISO date); false when there is none.
export function datesPassed(text, today) {
  const dates = [...text.matchAll(/\b(\d{1,2})[/.-](\d{1,2})[/.-](20\d{2})\b/g)]
    .map(([, d, m, y]) => `${y}-${m.padStart(2, "0")}-${d.padStart(2, "0")}`);
  return dates.length > 0 && dates.every((date) => date < today);
}

const numbers = (text) => (text.match(/\d+(?:[.,]\d+)*/g) || [])
  .map((n) => n.replace(/,/g, ".").replace(/^0+(?=\d)/, "").replace(/^(\d+)\.0$/, "$1"));

export function checkAnswer(answer, sources, question, finish) {
  if (answer.trim().startsWith(REFUSAL)) return { outcome: "refused", cited: [], warnings: [] };
  const cited = citedNumbers(answer);
  const warnings = [];
  if (!cited.length) warnings.push("no_citation");
  if (cited.some((n) => n < 1 || n > sources.length)) warnings.push("bad_citation");
  if (finish !== "STOP") warnings.push("incomplete");
  // Numbers up to 10 are often spelled out in the source, so only larger ones and decimals are checked.
  const known = new Set(numbers([question, ...sources.map((s) => [s.title, s.section, s.issued, s.posted, s.from, s.to, s.excerpt].join(" "))].join(" ")
    .replace(/(\d{4})-(\d{2})-(\d{2})/g, "$1 $2 $3")));
  const unknown = [...new Set(numbers(answer.replace(GROUP, "")))].filter((n) => (Number(n) > 10 || n.includes(".")) && !known.has(n));
  if (unknown.length) warnings.push("unknown_number");
  return { outcome: "answered", cited: cited.filter((n) => n >= 1 && n <= sources.length), warnings, unknown };
}
