import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import chunks from "../../deploy/cloudflare/data/chunks.json" with { type: "json" };
import index from "../../deploy/cloudflare/data/index.json" with { type: "json" };
import { applies, cohortIn, createRetriever, excerpt, spellCohort } from "../../deploy/cloudflare/retrieval.mjs";
import { fold } from "../../deploy/cloudflare/text.mjs";
import { buildChunks } from "../../scripts/build_worker_data.mjs";

const { search } = createRetriever(chunks, index);
const find = (query, cohort = cohortIn(query)) => search(query, { filter: (c) => applies(c, { cohort }) }).map((c) => c.id);

test("labelled questions keep their hit rate, with and without tone marks", () => {
  const cases = fs.readFileSync("eval/testset.jsonl", "utf8").trim().split("\n").map((l) => JSON.parse(l)).filter((c) => c.relevant_chunk_ids.length);
  for (const typed of [(q) => q, fold]) {
    const hits = cases.filter((c) => search(typed(c.query)).some((s) => c.relevant_chunk_ids.includes(s.id.replace(/_r\d+$/, ""))));
    assert.ok(hits.length / cases.length >= 0.85, `hit@12 = ${hits.length}/${cases.length}`);
  }
});

test("a cohort only sees the rules that apply to it", () => {
  assert.equal(find("khóa 2023 công nghệ thông tin cần toeic bao nhiêu để ra trường")[0], "3209_6_d9_r1");
  assert.equal(find("khóa 2024 trí tuệ nhân tạo cần toeic bao nhiêu")[0], "3209_7_d9_r2");
  assert.ok(find("số tín chỉ tối đa mỗi học kỳ", 2022).includes("3208_4_d26"));
  assert.ok(find("số tín chỉ tối đa mỗi học kỳ", 2022).every((id) => !/^3208_[123]_/.test(id)));
  assert.ok(find("số tín chỉ tối đa mỗi học kỳ", 2018).every((id) => !id.startsWith("3208_4_")));
  assert.equal(find("khóa 2020 quản trị kinh doanh cần toeic bao nhiêu để ra trường")[0], "3209_5_d6_r3");
  assert.equal(find("khóa 2025 ngành luật cần toeic bao nhiêu để ra trường")[0], "3209_10_d6_r14");
  assert.ok(find("khóa 2020 hàn quốc học cần topik mấy để ra trường").some((id) => id.startsWith("3209_8_")));
  // N2 in the 2023 table was replaced by N3 in October 2024.
  assert.ok(!chunks.some((c) => c.id.startsWith("3209_6_d9") && c.section.includes("Nhật Bản học")));
});

test("an amended regulation always comes with its amendment", () => {
  assert.ok(find("quỹ học bổng chính sách dành cho sinh viên").includes("3780_d0"));
});

test("penalties are one passage per offence", () => {
  const text = chunks.find((c) => c.id === find("thi hộ bị xử lý kỷ luật thế nào").find((id) => id.startsWith("3278_d91_r"))).text;
  assert.match(text, /lần 1: đình chỉ học tập có thời hạn; lần 2: buộc thôi học/);
});

test("late for an exam is understood, wanting to retake one is not confused with it", () => {
  assert.equal(find("đi thi trễ 15 phút có được vào không")[0], "3561_1_d1");
  assert.notEqual(find("muốn thi lại môn tiếng anh")[0], "3561_1_d1");
});

test("nonsense finds nothing", () => assert.deepEqual(find("asdfqwer zxcv"), []));

test("cohorts are read from years, course numbers and student codes", () => {
  assert.deepEqual(["khóa 2023", "k2023", "em K29", "23DH", "năm học 2025-2026", "k5"].map(cohortIn), [2023, 2023, 2023, 2023, null, null]);
  assert.equal(spellCohort("em k29 học khóa 2023, tuần 25"), "em khóa 2023 học khóa 2023, tuần 25");
});

test("a long passage is cut around the match", () => {
  const cut = excerpt(`${"mở đầu ".repeat(500)}hạn nộp học phí là thứ sáu ${"kết thúc ".repeat(500)}`, "hạn nộp học phí", 50);
  assert.match(cut, /hạn nộp học phí/);
  assert.match(cut, /^mở đầu/);
  assert.ok(cut.split(/\s+/).length <= 54);
});

test("the build refuses regulations without a status entry and leaves out named students", () => {
  const row = { chunk_id: "9999_d0", doc_type: "quy_che", text: "x", doc_title: "t" };
  assert.throws(() => buildChunks([row], { documents: {}, tables: {} }), /9999/);
  assert.ok(!chunks.some((c) => /MSSV\s*:?\s*\d/.test(c.text)));
});
