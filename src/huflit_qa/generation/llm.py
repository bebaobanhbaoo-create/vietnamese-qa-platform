"""Chat LLM clients. Gemini for production and FakeLLM for tests."""

import json
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Protocol

import httpx
from pydantic import SecretStr

from huflit_qa.config import GenerationSettings

Message = dict[str, str]  # {"role": "system" | "user" | "assistant", "content": ...}


@dataclass
class Completion:
    text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    duration_ms: float | None = None


class LLM(Protocol):
    model: str

    def available(self) -> tuple[bool, str | None]: ...

    def complete(self, messages: list[Message]) -> Completion: ...

    def stream(self, messages: list[Message]) -> Iterator[str]: ...


class LLMUnavailableError(RuntimeError):
    pass


class GeminiLLM:
    def __init__(self, cfg: GenerationSettings, key: SecretStr | None):
        self.model = cfg.model
        self.url = f"https://generativelanguage.googleapis.com/v1beta/models/{cfg.model}"
        self.key = key
        self.generation_config = {"temperature": cfg.temperature, "maxOutputTokens": cfg.max_tokens}
        self.timeout = httpx.Timeout(cfg.timeout_s, connect=5.0)

    def _headers(self) -> dict[str, str]:
        if not self.key or not self.key.get_secret_value().strip():
            raise LLMUnavailableError("Set GEMINI_API_KEY with a Google AI Studio key.")
        return {"x-goog-api-key": self.key.get_secret_value()}

    def _payload(self, messages: list[Message]) -> dict:
        contents = [
            {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
            for m in messages
            if m["role"] != "system"
        ]
        system = [{"text": m["content"]} for m in messages if m["role"] == "system"]
        payload = {"contents": contents, "generationConfig": self.generation_config}
        if system:
            payload["systemInstruction"] = {"parts": system}
        return payload

    def available(self) -> tuple[bool, str | None]:
        try:
            response = httpx.get(self.url, headers=self._headers(), timeout=5.0)
            response.raise_for_status()
        except (httpx.HTTPError, LLMUnavailableError) as exc:
            return False, str(exc)
        return True, None

    @staticmethod
    def _text(data: dict) -> str:
        candidate: dict = next(iter(data.get("candidates", [])), {})
        if data.get("promptFeedback", {}).get("blockReason") or candidate.get("finishReason") not in (
            None,
            "STOP",
            "MAX_TOKENS",
        ):
            raise LLMUnavailableError("Gemini could not return this answer.")
        return "".join(
            p.get("text", "") for p in candidate.get("content", {}).get("parts", []) if not p.get("thought")
        )

    def complete(self, messages: list[Message]) -> Completion:
        start = time.perf_counter()
        try:
            resp = httpx.post(
                f"{self.url}:generateContent",
                headers=self._headers(),
                json=self._payload(messages),
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise LLMUnavailableError(f"Gemini request failed: {exc}") from exc
        text = self._text(data)
        if not text.strip():
            raise LLMUnavailableError("Gemini returned no answer.")
        usage = data.get("usageMetadata", {})
        return Completion(
            text,
            usage.get("promptTokenCount"),
            usage.get("candidatesTokenCount"),
            (time.perf_counter() - start) * 1000,
        )

    def stream(self, messages: list[Message]) -> Iterator[str]:
        received = finished = False
        try:
            with httpx.stream(
                "POST",
                f"{self.url}:streamGenerateContent",
                params={"alt": "sse"},
                headers=self._headers(),
                json=self._payload(messages),
                timeout=self.timeout,
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if line.startswith("data:"):
                        event = json.loads(line[5:])
                        if "error" in event:
                            raise LLMUnavailableError("Gemini stream failed.")
                        token = self._text(event)
                        if token:
                            received = True
                            yield token
                        finished |= any(
                            c.get("finishReason") is not None for c in event.get("candidates", [])
                        )
        except (httpx.HTTPError, ValueError) as exc:
            raise LLMUnavailableError(f"Gemini stream failed: {exc}") from exc
        if not received or not finished:
            raise LLMUnavailableError("Gemini stream ended without a complete answer.")


@dataclass
class DisabledLLM:
    """Stand-in when generation is switched off: the API answers search requests only."""

    model: str = "disabled"
    reason: str = "Answer generation is disabled on this deployment (search only)."

    def available(self) -> tuple[bool, str | None]:
        return False, self.reason

    def complete(self, messages: list[Message]) -> Completion:
        raise LLMUnavailableError(self.reason)

    def stream(self, messages: list[Message]) -> Iterator[str]:
        raise LLMUnavailableError(self.reason)


@dataclass
class FakeLLM:
    """Returns canned answers; records the prompts it was given."""

    answer: str = "Theo quy định [1]."
    model: str = "fake"
    calls: list[list[Message]] = field(default_factory=list)

    def available(self) -> tuple[bool, str | None]:
        return True, None

    def complete(self, messages: list[Message]) -> Completion:
        self.calls.append(messages)
        return Completion(text=self.answer, prompt_tokens=0, completion_tokens=0, duration_ms=0.0)

    def stream(self, messages: list[Message]) -> Iterator[str]:
        self.calls.append(messages)
        words = self.answer.split(" ")
        for i, word in enumerate(words):
            yield word if i == len(words) - 1 else word + " "
