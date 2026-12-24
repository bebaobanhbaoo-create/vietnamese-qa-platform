"""Prompt for grounded, cited answers in Vietnamese."""

from huflit_qa.config import GEMINI_DEFAULTS
from huflit_qa.generation.llm import Message

REFUSAL = GEMINI_DEFAULTS["refusal"]
SYSTEM_PROMPT = GEMINI_DEFAULTS["system"].format(refusal=REFUSAL)


def format_source(index: int, chunk: dict) -> str:
    title = " — ".join(p for p in (chunk["doc_title"], chunk.get("chunk_title")) if p)
    meta = []
    if chunk.get("issued_date"):
        meta.append(f"ban hành {chunk['issued_date']}")
    if chunk.get("date_posted"):
        meta.append(f"đăng {chunk['date_posted']}")
    if chunk.get("issuer_unit"):
        meta.append(chunk["issuer_unit"])
    if chunk.get("on_portal") is False:
        meta.append("đã gỡ khỏi portal")
    header = f"[{index}] {title}" + (f" ({'; '.join(meta)})" if meta else "")
    return f"{header}\n{chunk['text'].strip()}"


def build_messages(question: str, chunks: list[dict]) -> list[Message]:
    """System prompt + one user message holding the numbered sources and the question."""
    sources = "\n\n".join(format_source(i, c) for i, c in enumerate(chunks, 1))
    user = f"Tài liệu:\n\n{sources}\n\nCâu hỏi: {question.strip()}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
