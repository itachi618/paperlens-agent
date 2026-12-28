"""LLM providers.

Two modes, same interface (``generate_claims``):

* ``ExtractiveLLM`` -- the offline default. It composes an answer purely
  from sentences lifted out of retrieved chunks, so every claim is
  grounded by construction and the demo/benchmark need no API key. It is
  clearly labeled as mock/extractive mode in outputs.
* ``OpenAICompatibleLLM`` -- talks to any OpenAI-compatible chat endpoint
  configured via environment variables (never hardcode keys). It is
  prompted to return structured JSON claims with chunk IDs, which then go
  through the same citation verifier as extractive claims.
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Protocol, runtime_checkable

from .models import Chunk, Claim, SearchResult
from .tokenize import content_tokens, split_sentences


@runtime_checkable
class LLMProvider(Protocol):
    name: str

    def generate_claims(
        self, query: str, results: list[SearchResult], *, max_claims: int = 5
    ) -> list[Claim]: ...


class ExtractiveLLM:
    """Offline extractive answer composer (mock LLM for demo/eval)."""

    name = "offline-extractive"

    def generate_claims(
        self, query: str, results: list[SearchResult], *, max_claims: int = 5
    ) -> list[Claim]:
        query_tokens = content_tokens(query)
        scored: list[tuple[float, str, Chunk]] = []
        for rank, result in enumerate(results):
            for sentence in split_sentences(result.chunk.text):
                if "sample note" in sentence.lower():
                    continue  # corpus disclaimer, not evidence
                sent_tokens = content_tokens(sentence)
                if not sent_tokens:
                    continue
                overlap = len(query_tokens & sent_tokens) / max(len(query_tokens), 1)
                # Prefer query-relevant sentences from higher-ranked chunks,
                # but keep a floor so evidence is still surfaced.
                score = overlap + 0.05 / (rank + 1)
                scored.append((score, sentence, result.chunk))
        scored.sort(key=lambda item: item[0], reverse=True)

        claims: list[Claim] = []
        seen: set[str] = set()
        for _, sentence, chunk in scored:
            key = sentence.lower()[:80]
            if key in seen:
                continue
            seen.add(key)
            claims.append(
                Claim(text=sentence, chunk_ids=[chunk.chunk_id], quote=sentence)
            )
            if len(claims) >= max_claims:
                break
        return claims


class OpenAICompatibleLLM:
    """OpenAI-compatible chat provider configured from the environment.

    Env vars: PAPERLENS_LLM_BASE_URL (default https://api.openai.com/v1),
    PAPERLENS_LLM_API_KEY, PAPERLENS_LLM_MODEL.
    """

    name = "openai-compatible"

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float = 60.0,
    ):
        self.base_url = (
            base_url or os.environ.get("PAPERLENS_LLM_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self.api_key = api_key or os.environ.get("PAPERLENS_LLM_API_KEY", "")
        self.model = model or os.environ.get("PAPERLENS_LLM_MODEL", "")
        self.timeout = timeout
        if not self.api_key or not self.model:
            raise RuntimeError(
                "Set PAPERLENS_LLM_API_KEY and PAPERLENS_LLM_MODEL to use the "
                "OpenAI-compatible provider, or run in offline extractive mode."
            )

    def generate_claims(
        self, query: str, results: list[SearchResult], *, max_claims: int = 5
    ) -> list[Claim]:
        evidence = "\n\n".join(
            f"[{r.chunk.chunk_id}] ({r.chunk.title} / {r.chunk.section})\n{r.chunk.text}"
            for r in results
        )
        prompt = (
            "Answer the question using ONLY the evidence chunks below. "
            f"Return JSON: {{\"claims\": [{{\"text\": str, \"chunk_ids\": [str]}}]}} "
            f"with at most {max_claims} claims. Every claim must cite the chunk "
            "IDs that support it. If the evidence is insufficient, return "
            '{"claims": []}.\n\n'
            f"Question: {query}\n\nEvidence:\n{evidence}"
        )
        payload = json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "response_format": {"type": "json_object"},
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        valid_ids = {r.chunk.chunk_id for r in results}
        claims = []
        for item in parsed.get("claims", [])[:max_claims]:
            chunk_ids = [cid for cid in item.get("chunk_ids", []) if cid in valid_ids]
            if item.get("text") and chunk_ids:
                claims.append(Claim(text=str(item["text"]), chunk_ids=chunk_ids))
        return claims


def provider_from_env() -> LLMProvider:
    """Use the OpenAI-compatible provider when configured, else offline."""
    if os.environ.get("PAPERLENS_LLM_API_KEY") and os.environ.get("PAPERLENS_LLM_MODEL"):
        return OpenAICompatibleLLM()
    return ExtractiveLLM()
