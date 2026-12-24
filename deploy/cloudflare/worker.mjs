import defaults from "../../src/huflit_qa/generation/gemini.json" with { type: "json" };
import chunks from "../static/data/chunks.json" with { type: "json" };

const documents = new Map(chunks.map((chunk) => [chunk.chunk_id, chunk]));
const reply = (body, status = 200) => Response.json(body, { status, headers: { "Cache-Control": "no-store" } });

async function readQuestion(request) {
  const reader = request.body?.getReader();
  if (!reader) return null;
  const decoder = new TextDecoder();
  let bytes = 0;
  let json = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    bytes += value.byteLength;
    if (bytes > 8192) {
      await reader.cancel();
      return null;
    }
    json += decoder.decode(value, { stream: true });
  }
  try {
    return JSON.parse(json + decoder.decode());
  } catch {
    return null;
  }
}

function hasValidCitations(answer, count) {
  if (answer === defaults.refusal) return true;
  const groups = [...answer.matchAll(/\[(\d+(?:\s*[,;–-]\s*\d+)*)\]/g)];
  return groups.length > 0 && groups.every(([_, group]) =>
    group.match(/\d+/g).every((number) => Number(number) >= 1 && Number(number) <= count));
}

export default {
  async fetch(request, env) {
    if (new URL(request.url).pathname !== "/api/answer") return env.ASSETS.fetch(request);
    if (request.method !== "POST") return reply({ detail: "Yêu cầu POST." }, 405);
    if (!request.headers.get("content-type")?.startsWith("application/json")) {
      return reply({ detail: "Yêu cầu dữ liệu JSON." }, 415);
    }
    const input = await readQuestion(request);
    const query = typeof input?.query === "string" ? input.query.trim() : "";
    const ids = input?.chunk_ids;
    if (query.length < 2 || query.length > 500 || !Array.isArray(ids) || ids.length > 5 ||
        new Set(ids).size !== ids.length || ids.some((id) => !documents.has(id))) {
      return reply({ detail: "Câu hỏi hoặc mã nguồn không hợp lệ. Hãy tìm kiếm lại." }, 400);
    }
    if (!ids.length) return reply({ answer: defaults.refusal });
    if (!env.GEMINI_API_KEY) return reply({ detail: "Chưa cấu hình Gemini cho bản triển khai này." }, 503);
    const { success } = await env.ASK_LIMIT.limit({ key: request.headers.get("CF-Connecting-IP") || "local" });
    if (!success) return reply({ detail: "Đã đạt giới hạn câu hỏi. Vui lòng thử lại sau một phút." }, 429);

    // Resolve only known corpus IDs. The browser supplies the ranking, never the source text.
    let remaining = 1500;
    const sources = [];
    for (const id of ids) {
      const doc = documents.get(id);
      const words = doc.text.trim().split(/\s+/);
      if (remaining <= 0) break;
      const excerpt = words.slice(0, remaining).join(" ");
      remaining -= words.length;
      const title = [doc.doc_title, doc.chunk_title, doc.issued_date && "ban hành " + doc.issued_date,
        doc.date_posted && "đăng " + doc.date_posted, doc.issuer_unit,
        doc.on_portal === false && "đã gỡ khỏi portal"].filter(Boolean).join(" — ");
      sources.push(`[${sources.length + 1}] ${title}\n${excerpt}`);
    }
    const model = env.GEMINI_MODEL || defaults.model;
    const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent`;
    try {
      const response = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json", "x-goog-api-key": env.GEMINI_API_KEY },
        signal: AbortSignal.timeout(60000),
        body: JSON.stringify({
          systemInstruction: { parts: [{ text: defaults.system.replace("{refusal}", defaults.refusal) }] },
          contents: [{ role: "user", parts: [{ text: `Tài liệu:\n\n${sources.join("\n\n")}\n\nCâu hỏi: ${query}` }] }],
          generationConfig: { temperature: 0.1, maxOutputTokens: 2048 },
        }),
      });
      if (response.status === 429) return reply({ detail: "Gemini đã đạt giới hạn sử dụng. Vui lòng thử lại sau." }, 429);
      if (!response.ok) return reply({ detail: "Gemini tạm thời không khả dụng." }, 503);
      const data = await response.json();
      const candidate = data.candidates?.[0];
      const answer = candidate?.content?.parts?.filter((p) => !p.thought).map((p) => p.text || "").join("").trim();
      if (!answer || candidate.finishReason !== "STOP" || !hasValidCitations(answer, sources.length)) {
        return reply({ detail: "Gemini chưa trả về câu trả lời đầy đủ có trích dẫn hợp lệ. Hãy xem các nguồn bên dưới." }, 502);
      }
      return reply({ answer });
    } catch {
      return reply({ detail: "Không thể kết nối Gemini. Vui lòng thử lại sau." }, 503);
    }
  },
};
