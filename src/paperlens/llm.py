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
import re
import time
import urllib.error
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



def build_claims_prompt(query: str, results: list[SearchResult], max_claims: int) -> str:
    evidence = "\n\n".join(
        f"[{r.chunk.chunk_id}] ({r.chunk.title} / {r.chunk.section})\n{r.chunk.text}"
        for r in results
    )
    return (
        "Answer the question using ONLY the evidence chunks below. "
        f'Return JSON: {{"claims": [{{"text": str, "chunk_ids": [str], '
        f'"quote": str}}]}} with at most {max_claims} claims. Every claim '
        "must cite the chunk IDs that support it, and quote must be a "
        "verbatim span copied from a cited chunk. If the evidence is "
        'insufficient, return {"claims": []}.\n\n'
        f"Question: {query}\n\nEvidence:\n{evidence}"
    )


def parse_claims(content: str, valid_ids: set[str], max_claims: int) -> list[Claim]:
    """Parse structured claims from an LLM reply, tolerantly.

    Real models wrap JSON in code fences, add prose around it, return a
    bare list, or cite with a single string instead of a list. Anything
    unparseable yields no claims (the agent then abstains) rather than
    raising into the request path.
    """
    if not content:
        return []
    text = re.sub(r"```(?:json)?", "", content).strip()
    parsed = None
    for candidate in (text,):
        try:
            parsed = json.loads(candidate)
            break
        except (json.JSONDecodeError, ValueError):
            pass
    if parsed is None:
        match = re.search(r"\{.*\}|\[.*\]", text, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
            except (json.JSONDecodeError, ValueError):
                parsed = None
    if parsed is None:
        # Salvage complete claim objects from truncated output (small
        # local models often hit the token cap mid-JSON): scan for
        # balanced {...} spans that parse and look like claims.
        items = []
        stack: list[int] = []
        in_string = False
        escaped = False
        for i, ch in enumerate(text):
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                stack.append(i)
            elif ch == "}" and stack:
                start = stack.pop()
                try:
                    obj = json.loads(text[start : i + 1])
                except (json.JSONDecodeError, ValueError):
                    continue
                if isinstance(obj, dict) and obj.get("text") and (
                    obj.get("chunk_ids") or obj.get("chunk_id")
                ):
                    items.append(obj)
        parsed = {"claims": items}
    if isinstance(parsed, dict):
        items = parsed.get("claims", [])
    elif isinstance(parsed, list):
        items = parsed
    else:
        return []
    claims: list[Claim] = []
    seen_texts: set[str] = set()
    for item in items:
        if len(claims) >= max_claims:
            break
        if isinstance(item, str):
            continue  # uncited free text is not a claim we can verify
        if not isinstance(item, dict) or not item.get("text"):
            continue
        raw_ids = item.get("chunk_ids") or item.get("chunk_id") or []
        if isinstance(raw_ids, str):
            raw_ids = [raw_ids]
        chunk_ids = [cid for cid in raw_ids if cid in valid_ids]
        if not chunk_ids:
            continue
        normalized = " ".join(str(item["text"]).lower().split())
        if normalized in seen_texts:
            continue  # small models repeat claims verbatim
        seen_texts.add(normalized)
        quote = item.get("quote")
        claims.append(
            Claim(
                text=str(item["text"]).strip(),
                chunk_ids=chunk_ids,
                quote=str(quote).strip() if quote else None,
            )
        )
    return claims


class OpenAICompatibleLLM:
    """OpenAI-compatible chat provider configured from the environment.

    Env vars: PAPERLENS_LLM_BASE_URL (default https://api.openai.com/v1),
    PAPERLENS_LLM_API_KEY (optional for local servers),
    PAPERLENS_LLM_MODEL. Retries transient failures (429/5xx/timeout)
    with backoff; captures token usage and latency on ``last_usage``.
    Verified against a mock server in tests; a live commercial API was
    not available in the development environment.
    """

    name = "openai-compatible"

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
    ):
        self.base_url = (
            base_url or os.environ.get("PAPERLENS_LLM_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self.api_key = api_key or os.environ.get("PAPERLENS_LLM_API_KEY", "")
        self.model = model or os.environ.get("PAPERLENS_LLM_MODEL", "")
        self.timeout = timeout
        self.max_retries = max_retries
        self.last_usage: dict | None = None
        if not self.model:
            raise RuntimeError(
                "Set PAPERLENS_LLM_MODEL to use the OpenAI-compatible "
                "provider, or run in offline extractive mode."
            )

    def generate_claims(
        self, query: str, results: list[SearchResult], *, max_claims: int = 5
    ) -> list[Claim]:
        prompt = build_claims_prompt(query, results, max_claims)
        payload = json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "response_format": {"type": "json_object"},
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        started = time.perf_counter()
        body = None
        for attempt in range(self.max_retries + 1):
            request = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=payload,
                headers=headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    body = json.loads(response.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                if exc.code not in (429, 500, 502, 503, 504) or attempt == self.max_retries:
                    raise RuntimeError(
                        f"LLM endpoint returned HTTP {exc.code} "
                        f"({self.base_url}/chat/completions, model={self.model})"
                    ) from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                if attempt == self.max_retries:
                    raise RuntimeError(
                        f"LLM endpoint unreachable ({self.base_url}): {exc}"
                    ) from exc
            time.sleep(min(2**attempt, 8))
        usage = (body or {}).get("usage") or {}
        self.last_usage = {
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "model": self.model,
        }
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Unexpected LLM response shape: {str(body)[:200]}") from exc
        return parse_claims(content, {r.chunk.chunk_id for r in results}, max_claims)


class LocalLlamaLLM:
    """In-process local LLM via llama-cpp-python (optional ``local-llm``
    extra) and a GGUF model file, e.g. Qwen2.5-1.5B-Instruct Q4_K_M.

    Same structured-claims contract as the API provider, so the same
    citation verifier judges it. Evidence chunks are truncated to fit
    a small context window; that truncation is part of what the
    Phase 3 LLM evaluation measures, and is documented there.
    """

    name = "local-llama"

    def __init__(
        self,
        model_path: str | None = None,
        *,
        n_ctx: int = 4096,
        n_threads: int | None = None,
        max_evidence_chars: int = 900,
        max_tokens: int = 768,
    ):
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise RuntimeError(
                "llama-cpp-python is not installed. Run: pip install "
                "'paperlens-agent[local-llm]'."
            ) from exc
        self.model_path = model_path or os.environ.get("PAPERLENS_LOCAL_LLM_PATH", "")
        if not self.model_path:
            raise RuntimeError(
                "Set PAPERLENS_LOCAL_LLM_PATH to a GGUF model file to use "
                "the local LLM provider."
            )
        self.max_evidence_chars = max_evidence_chars
        self.max_tokens = max_tokens
        self.last_usage: dict | None = None
        self._llm = Llama(
            model_path=self.model_path,
            n_ctx=n_ctx,
            n_threads=n_threads or os.cpu_count() or 4,
            verbose=False,
        )

    def generate_claims(
        self, query: str, results: list[SearchResult], *, max_claims: int = 5
    ) -> list[Claim]:
        trimmed = [
            SearchResult(
                chunk=Chunk(
                    chunk_id=r.chunk.chunk_id,
                    doc_id=r.chunk.doc_id,
                    title=r.chunk.title,
                    section=r.chunk.section,
                    text=r.chunk.text[: self.max_evidence_chars],
                ),
                score=r.score,
            )
            for r in results
        ]
        prompt = build_claims_prompt(query, trimmed, max_claims)
        started = time.perf_counter()
        response = self._llm.create_chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": "You answer research questions strictly from "
                    "provided evidence and return only JSON.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            max_tokens=self.max_tokens,
        )
        usage = response.get("usage") or {}
        self.last_usage = {
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "model": os.path.basename(self.model_path),
        }
        content = response["choices"][0]["message"]["content"] or ""
        return parse_claims(content, {r.chunk.chunk_id for r in results}, max_claims)


def provider_from_env() -> LLMProvider:
    """Provider selection from the environment.

    PAPERLENS_LLM_PROVIDER=local -> LocalLlamaLLM (GGUF path env var);
    =openai or a configured PAPERLENS_LLM_MODEL -> OpenAI-compatible;
    otherwise the offline extractive default.
    """
    choice = os.environ.get("PAPERLENS_LLM_PROVIDER", "").lower()
    if choice == "local":
        return LocalLlamaLLM()
    if choice in ("openai", "openai-compatible") or os.environ.get(
        "PAPERLENS_LLM_MODEL"
    ):
        return OpenAICompatibleLLM()
    return ExtractiveLLM()
