import { $, ICONS, esc, highlight, initTheme, pill, slashToFocus } from "./ui.js";

const STARTERS = [
  ["Đăng ký môn", "Mỗi học kỳ được đăng ký tối đa bao nhiêu tín chỉ?"],
  ["Học bổng", "Điều kiện xét học bổng Sinh viên HUFLIT Tài năng là gì?"],
  ["Chuẩn đầu ra", "Cần chứng chỉ tiếng Anh bao nhiêu điểm để tốt nghiệp?"],
  ["Thi cử", "Đi thi trễ bao lâu thì không được vào phòng thi?"],
  ["Học vụ", "Điểm trung bình bao nhiêu thì bị cảnh báo học vụ?"],
  ["Điểm rèn luyện", "Điểm rèn luyện được xếp loại như thế nào?"],
];
const ERRORS = {
  rate: "Bạn hỏi hơi nhanh. Đợi khoảng một phút rồi thử lại nhé.",
  quota: "Bot đã dùng hết lượt trả lời của hôm nay hoặc đang quá tải. Bạn vẫn xem được các văn bản liên quan bên dưới.",
  overloaded: "Máy chủ trả lời đang quá tải. Bạn thử lại sau ít phút, hoặc xem các văn bản liên quan bên dưới.",
  offline: "Không kết nối được. Kiểm tra mạng rồi thử lại nhé.",
  invalid: "Câu hỏi cần từ 2 đến 500 ký tự.",
};
const WARNINGS = {
  no_citation: "Câu trả lời này không dẫn nguồn. Hãy kiểm tra trong văn bản bên dưới.",
  bad_citation: "Có trích dẫn không khớp nguồn. Hãy kiểm tra trong văn bản bên dưới.",
  incomplete: "Câu trả lời có thể chưa đầy đủ.",
};
const COHORTS = [[2018, "Khóa 2018 trở về trước"], ...Array.from({ length: 8 }, (_, i) => [2019 + i, `Khóa ${2019 + i}`])];

const store = (area, key) => ({
  get() { try { return JSON.parse(area().getItem(key)); } catch { return null; } },
  set(value) { try { area().setItem(key, JSON.stringify(value)); } catch { /* storage unavailable */ } },
});
const savedCohort = store(() => localStorage, "cohort");
const savedTurns = store(() => sessionStorage, "turns");
const session = crypto.randomUUID();

let turns = savedTurns.get() || [];
let controller = null;

const plus = ICONS.moon.replace(/<path.*\/>/, '<path d="M12 5v14M5 12h14"/>');
$("brand-icon").innerHTML = ICONS.book;
$("new-chat").innerHTML = plus;
initTheme($("theme"));
slashToFocus($("q"));

$("cohort").innerHTML = '<option value="">Chọn khóa</option>' + COHORTS.map(([y, label]) => `<option value="${y}">${label}</option>`).join("");
$("cohort").value = savedCohort.get() || "";
$("cohort").onchange = () => savedCohort.set(Number($("cohort").value) || null);
const setCohort = (year) => {
  $("cohort").value = String(Math.max(2018, year));
  savedCohort.set(Number($("cohort").value) || null);
};

const fmtDate = (iso) => (iso ? iso.split("-").reverse().join("/") : "");
fetch("/api/info").then((r) => r.json()).then(({ newest }) => { $("fresh").textContent = `Dữ liệu đến ${fmtDate(newest)}`; }).catch(() => {});

$("starters").innerHTML = STARTERS.map(([topic, q]) => `<button type="button" class="starter" data-ask="${esc(q)}"><b>${esc(topic)}</b>${esc(q)}</button>`).join("");

// --- rendering ---------------------------------------------------------------

const inline = (text, t, count) => esc(text)
  .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
  .replace(/https:\/\/[^\s<]+[^\s<.,)]/g, (url) => `<a href="${url}" target="_blank" rel="noopener">${url.replace("https://", "")}</a>`)
  .replace(/\[(\d+(?:\s*[,;–-]\s*\d+)*)\]/g, (whole, group) => group.split(/\s*[,;]\s*/).map((part) => {
    const n = parseInt(part, 10);
    return n >= 1 && n <= count ? `<button type="button" class="cite" data-turn="${t}" data-source="${n - 1}" aria-label="Xem nguồn ${n}">${part.trim()}</button>` : "";
  }).join(""));

// Escaped text with bold, bullet lists and citation buttons; nothing else from the model becomes HTML.
function renderText(text, t, count) {
  const blocks = [];
  for (const line of text.split("\n")) {
    const item = /^\s*[-*•]\s+(.*)$/.exec(line);
    const last = blocks.at(-1);
    if (item) last?.list ? last.list.push(item[1]) : blocks.push({ list: [item[1]] });
    else if (line.trim()) blocks.push({ p: line });
  }
  return blocks.map((b) => (b.list ? `<ul>${b.list.map((i) => `<li>${inline(i, t, count)}</li>`).join("")}</ul>` : `<p>${inline(b.p, t, count)}</p>`)).join("");
}

const range = (s) => (s.from && s.to ? `Khóa ${s.from}–${s.to}` : s.from ? `Từ khóa ${s.from}` : s.to ? `Khóa ${s.to} trở về trước` : "");

function sourceRow(s, i, t) {
  const facts = [range(s), s.issued ? `ban hành ${fmtDate(s.issued)}` : s.posted && `đăng ${fmtDate(s.posted)}`].filter(Boolean).join(" · ");
  return `<li><button type="button" class="source-row" data-turn="${t}" data-source="${i}"><span class="num">${i + 1}</span>
    <span><b>${esc(s.section || s.title)}</b><small>${esc([s.section && s.title, facts].filter(Boolean).join(" · "))}</small></span></button></li>`;
}

function sourcesBlock(turn, t) {
  const { sources = [], done, error } = turn;
  if (!sources.length || (!done && !error)) return "";
  const cited = (done?.cited || []).map((n) => n - 1);
  if (done?.outcome === "answered" && cited.length) {
    return `<details class="turn-sources"><summary>${cited.length} văn bản được dẫn</summary><ol>${cited.map((i) => sourceRow(sources[i], i, t)).join("")}</ol></details>`;
  }
  const near = sources.slice(0, 3);
  return `<div class="turn-sources"><p>Văn bản gần nhất với câu hỏi:</p><ol>${near.map((s, i) => sourceRow(s, i, t)).join("")}</ol></div>`;
}

const officeBlock = (o) => (o ? `<p class="office">Bạn có thể hỏi <b>${esc(o.name)}</b> (${esc(o.about)}): <a href="mailto:${esc(o.email)}">${esc(o.email)}</a>${o.phone ? `, ${esc(o.phone)}` : ""}</p>` : "");

function noteBlock({ done, error }) {
  if (error) return `<div class="alert err">${esc(ERRORS[error] || "Bot tạm thời không trả lời được. Bạn thử lại sau nhé.")}</div>`;
  const past = done?.past ? [`Các mốc ngày ở trên đã qua. ${$("fresh").textContent}, nên hãy xem portal để biết lịch mới nhất.`] : [];
  const notes = past.concat((done?.warnings || []).map((w) => (w === "unknown_number"
    ? `Kiểm tra lại số ${(done.unknown || []).join(", ")}: mình không thấy số này trong văn bản đã dẫn.` : WARNINGS[w])).filter(Boolean));
  return notes.map((n) => `<p class="warn-note">${esc(n)}</p>`).join("");
}

function answerHtml(turn, t) {
  const { done, error, stopped } = turn;
  if (done?.outcome === "need_cohort") {
    return `<p>Mức chuẩn đầu ra khác nhau theo khóa. Bạn thuộc khóa nào?</p><div class="choices">${COHORTS.map(([y, label]) => `<button type="button" class="example" data-cohort="${y}" data-turn="${t}">${label}</button>`).join("")}</div>`;
  }
  const finished = done || error || stopped;
  const tools = finished ? `<div class="turn-tools">${stopped ? pill("Đã dừng") : ""}
    ${turn.text && !error ? `<button type="button" class="linkbtn" data-copy="${t}">Sao chép</button>` : ""}
    ${error || stopped ? `<button type="button" class="linkbtn" data-retry="${t}">Thử lại</button>` : ""}</div>` : "";
  const waiting = !finished && !turn.text ? `<p class="waiting">${turn.query ? `Đang tìm: ${esc(turn.query)}` : "Đang tìm trong văn bản…"}</p>` : "";
  return `${waiting}<div class="text ${finished || !turn.text ? "" : "cursor"}">${renderText(turn.text || "", t, turn.sources?.length || 0)}</div>
    ${noteBlock(turn)}${officeBlock(done?.office)}${sourcesBlock(turn, t)}
    ${finished && turn.query ? `<p class="understood">Đã hiểu là: ${esc(turn.query)}</p>` : ""}${tools}`;
}

function paint(t) {
  const el = $(`answer-${t}`);
  const open = el.querySelector("details")?.open;
  el.innerHTML = answerHtml(turns[t], t);
  if (open) el.querySelector("details")?.setAttribute("open", "");
}

function paintAll() {
  $("intro").hidden = turns.length > 0;
  $("new-chat").hidden = !turns.length;
  $("thread").innerHTML = turns.map((turn, t) => `<div class="msg-q">${esc(turn.question)}</div><article class="msg-a" id="answer-${t}"></article>`).join("");
  turns.forEach((_, t) => paint(t));
}

const nearBottom = () => document.documentElement.scrollHeight - innerHeight - scrollY < 140;
const toBottom = () => scrollTo({ top: document.documentElement.scrollHeight });

// --- conversation ------------------------------------------------------------

function setBusy(busy) {
  $("send-icon").innerHTML = busy ? ICONS.stop : ICONS.send;
  $("send-label").textContent = busy ? "Dừng" : "Hỏi";
  $("send").classList.toggle("secondary", busy);
}

const history = (before) => turns.slice(0, before).filter((x) => x.text && !x.error && x.done?.outcome !== "support").slice(-3)
  .flatMap((x) => [{ role: "user", text: (x.query || x.question).slice(0, 500) }, { role: "assistant", text: x.text.slice(0, 800) }]);

async function* events(response) {
  const reader = response.body.getReader(), decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    buffer += decoder.decode(value, { stream: true });
    let end;
    while ((end = buffer.indexOf("\n\n")) >= 0) {
      const block = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      yield [/^event: (.*)$/m.exec(block)[1], JSON.parse(/^data: (.*)$/m.exec(block)[1])];
    }
  }
}

async function run(t) {
  const turn = turns[t] = { question: turns[t].question, text: "" };
  controller = new AbortController();
  setBusy(true);
  paint(t);
  $("status").textContent = "Đang tìm câu trả lời";
  toBottom();
  try {
    const response = await fetch("/api/chat", {
      method: "POST", headers: { "Content-Type": "application/json" }, signal: controller.signal,
      body: JSON.stringify({ message: turn.question, cohort: Number($("cohort").value) || null, history: history(t), session }),
    });
    if (!response.ok) turn.error = (await response.json().catch(() => ({}))).code || "internal";
    else for await (const [event, data] of events(response)) {
      const follow = nearBottom();
      if (event === "meta") {
        turn.query = data.query;
        if (data.cohort && !$("cohort").value) setCohort(data.cohort);
      } else if (event === "sources") turn.sources = data;
      else if (event === "token") turn.text += data;
      else if (event === "done") turn.done = data;
      else if (event === "error") turn.error = data.code;
      paint(t);
      if (follow) toBottom();
    }
    if (!turn.done && !turn.error) turn.error = "offline";
  } catch (error) {
    if (error.name === "AbortError") turn.stopped = true;
    else turn.error = "offline";
  }
  controller = null;
  setBusy(false);
  const follow = nearBottom();
  paint(t);
  if (follow) toBottom();
  $("status").textContent = turn.error ? "Chưa trả lời được" : `Đã trả lời. ${turn.text}`;
  savedTurns.set(turns.slice(-20));
}

function ask(question) {
  if (controller || question.length < 2) return;
  turns.push({ question });
  $("q").value = "";
  grow();
  paintAll();
  run(turns.length - 1);
}

function grow() {
  const box = $("q");
  box.style.height = "auto";
  box.style.height = `${Math.min(box.scrollHeight, 140)}px`;
}

// --- events ------------------------------------------------------------------

$("form").onsubmit = (e) => { e.preventDefault(); controller ? controller.abort() : ask($("q").value.trim()); };
$("q").oninput = grow;
$("q").onkeydown = (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!controller) ask($("q").value.trim()); }
};
$("new-chat").onclick = () => { controller?.abort(); turns = []; savedTurns.set(turns); paintAll(); $("q").focus(); };

function showSource(t, i) {
  const s = turns[t].sources[i];
  $("viewer-body").innerHTML = `<div class="viewer-head"><span class="num">${i + 1}</span><h2 id="viewer-title">${esc(s.section || s.title)}</h2>
      <button type="button" class="btn secondary" data-close>Đóng</button></div>
    ${s.section ? `<p class="doc">${esc(s.title)}</p>` : ""}
    <p class="facts">${[range(s), s.issued && `Ban hành ${fmtDate(s.issued)}`, s.posted && `Đăng ${fmtDate(s.posted)}`].filter(Boolean).map((f) => pill(f)).join(" ")}</p>
    ${s.note ? `<p class="alert info">${esc(s.note)}</p>` : ""}
    <div class="viewer-text">${highlight(s.text, turns[t].query || turns[t].question)}</div>
    <p><a href="${esc(s.url)}" target="_blank" rel="noopener">Mở trên portal của trường ↗</a></p>`;
  $("viewer").showModal();
  $("viewer").scrollTop = 0;
}

document.addEventListener("click", async (e) => {
  if (e.target === $("viewer") || e.target.closest("[data-close]")) return $("viewer").close();
  const el = e.target.closest("[data-ask], [data-source], [data-cohort], [data-retry], [data-copy]");
  if (!el) return;
  const d = el.dataset;
  if (d.ask) ask(d.ask);
  else if (d.source) showSource(Number(d.turn), Number(d.source));
  else if (d.copy) {
    await navigator.clipboard.writeText(turns[d.copy].text.replace(/\*\*/g, "").replace(/ ?\[[\d,;\s–-]+\]/g, ""));
    el.textContent = "Đã chép";
  } else if (!controller) {
    if (d.cohort) setCohort(Number(d.cohort));
    const t = Number(d.cohort ? d.turn : d.retry);
    turns.length = t + 1; // answers after a repeated question no longer follow from it
    paintAll();
    run(t);
  }
});

setBusy(false);
paintAll();
if (turns.length) toBottom();
