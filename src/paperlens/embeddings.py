"""Real dense-embedding providers (Phase 3).

Two backends behind the ``EmbeddingProvider`` protocol in ``index.py``:

* ``FastEmbedProvider`` -- local ONNX inference via the optional
  ``fastembed`` extra. Default model is a multilingual MiniLM because
  the eval set contains Chinese queries against English papers; a
  monolingual English model would not test cross-lingual retrieval.
  Embeddings are cached on disk keyed by model + text hash so corpus
  re-indexing is free after the first build.
* ``OpenAICompatibleEmbeddingProvider`` -- any OpenAI-compatible
  ``/embeddings`` endpoint, configured from the environment, stdlib
  ``urllib`` only. Covered by mock-server unit tests; not yet verified
  against a live commercial API (no key in this environment).

The core package stays zero-dependency: importing this module is safe
without extras, the heavy import happens inside ``FastEmbedProvider``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_DENSE_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_CACHE_DIR = ".paperlens/embeddings"


def normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class _DiskCache:
    """Append-only vector cache: index.json maps text-hash -> row offset
    in vectors.bin (little-endian float32 rows). Keyed by model slug in
    the directory name, so switching models never mixes vectors."""

    def __init__(self, cache_dir: str | Path, model_name: str):
        slug = hashlib.sha256(model_name.encode()).hexdigest()[:16]
        self.dir = Path(cache_dir) / slug
        self.dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self.dir / "index.json"
        self._vectors_path = self.dir / "vectors.bin"
        self._index: dict[str, int] = {}
        self.dim: int | None = None
        if self._index_path.is_file():
            data = json.loads(self._index_path.read_text(encoding="utf-8"))
            self._index = data.get("rows", {})
            self.dim = data.get("dim")

    @staticmethod
    def key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def get(self, text: str) -> list[float] | None:
        row = self._index.get(self.key(text))
        if row is None or self.dim is None or not self._vectors_path.is_file():
            return None
        with self._vectors_path.open("rb") as fh:
            fh.seek(row * self.dim * 4)
            raw = fh.read(self.dim * 4)
        if len(raw) != self.dim * 4:
            return None
        return list(struct.unpack(f"<{self.dim}f", raw))

    def put_many(self, texts: list[str], vectors: list[list[float]]) -> None:
        if not texts:
            return
        if self.dim is None:
            self.dim = len(vectors[0])
        with self._vectors_path.open("ab") as fh:
            for text, vec in zip(texts, vectors, strict=True):
                key = self.key(text)
                if key in self._index:
                    continue
                self._index[key] = len(self._index)
                fh.write(struct.pack(f"<{self.dim}f", *vec))
        self._index_path.write_text(
            json.dumps({"dim": self.dim, "rows": self._index}), encoding="utf-8"
        )


class FastEmbedProvider:
    """Local dense embeddings via fastembed (ONNX, CPU).

    ``pip install 'paperlens-agent[dense]'``. First use downloads the
    model (~240 MB for the multilingual MiniLM) into the fastembed
    cache; chunk embeddings are then cached under ``cache_dir``.
    """

    name = "fastembed"

    def __init__(
        self,
        model_name: str | None = None,
        *,
        cache_dir: str | Path | None = None,
        batch_size: int = 32,
        threads: int | None = None,
    ):
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise RuntimeError(
                "fastembed is not installed. Run: pip install "
                "'paperlens-agent[dense]' -- or use "
                "PAPERLENS_EMBED_PROVIDER=openai / hashing."
            ) from exc
        self.model_name = model_name or os.environ.get(
            "PAPERLENS_EMBED_MODEL", DEFAULT_DENSE_MODEL
        )
        cache_root = Path(
            cache_dir or os.environ.get("PAPERLENS_EMBED_CACHE", DEFAULT_CACHE_DIR)
        )
        self._cache = _DiskCache(cache_root, self.model_name)
        self.batch_size = batch_size
        self._mem: dict[str, list[float]] = {}
        kwargs: dict = {"cache_dir": str(cache_root / "models")}
        if threads:
            kwargs["threads"] = threads
        self._model = TextEmbedding(model_name=self.model_name, **kwargs)
        self.dim: int | None = self._cache.dim
        self.last_build_seconds: float | None = None

    def embed(self, texts: list[str]) -> list[list[float]]:
        started = time.perf_counter()
        results: list[list[float] | None] = [None] * len(texts)
        missing_idx: list[int] = []
        missing_texts: list[str] = []
        for i, text in enumerate(texts):
            vec = self._mem.get(text)
            if vec is None:
                vec = self._cache.get(text)
            if vec is None:
                missing_idx.append(i)
                missing_texts.append(text)
            else:
                results[i] = vec
                self._mem[text] = vec
        if missing_texts:
            fresh: list[list[float]] = []
            for start in range(0, len(missing_texts), self.batch_size):
                batch = missing_texts[start : start + self.batch_size]
                for vec in self._model.embed(batch, batch_size=self.batch_size):
                    fresh.append(normalize([float(v) for v in vec]))
            self._cache.put_many(missing_texts, fresh)
            for i, text, vec in zip(missing_idx, missing_texts, fresh, strict=True):
                results[i] = vec
                self._mem[text] = vec
            self.dim = len(fresh[0])
            self.last_build_seconds = time.perf_counter() - started
        return [vec for vec in results if vec is not None]


class OpenAICompatibleEmbeddingProvider:
    """OpenAI-compatible /embeddings endpoint (env-configured).

    Env vars: PAPERLENS_EMBED_BASE_URL (default https://api.openai.com/v1),
    PAPERLENS_EMBED_API_KEY, PAPERLENS_EMBED_MODEL. The API key may be
    empty for local servers that do not require one.
    """

    name = "openai-compatible-embeddings"

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
        batch_size: int = 64,
    ):
        self.base_url = (
            base_url
            or os.environ.get("PAPERLENS_EMBED_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self.api_key = api_key or os.environ.get("PAPERLENS_EMBED_API_KEY", "")
        self.model_name = model or os.environ.get("PAPERLENS_EMBED_MODEL", "")
        if not self.model_name:
            raise RuntimeError(
                "Set PAPERLENS_EMBED_MODEL to use the OpenAI-compatible "
                "embeddings provider."
            )
        self.timeout = timeout
        self.max_retries = max_retries
        self.batch_size = batch_size
        self.dim: int | None = None

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        payload = json.dumps({"model": self.model_name, "input": batch}).encode()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            request = urllib.request.Request(
                f"{self.base_url}/embeddings",
                data=payload,
                headers=headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                rows = sorted(body["data"], key=lambda row: row["index"])
                return [normalize([float(v) for v in row["embedding"]]) for row in rows]
            except urllib.error.HTTPError as exc:
                last_error = exc
                if exc.code not in (429, 500, 502, 503, 504) or attempt == self.max_retries:
                    raise RuntimeError(
                        f"Embeddings endpoint returned HTTP {exc.code} "
                        f"({self.base_url}/embeddings, model={self.model_name})"
                    ) from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                last_error = exc
                if attempt == self.max_retries:
                    raise RuntimeError(
                        f"Embeddings endpoint unreachable "
                        f"({self.base_url}/embeddings): {exc}"
                    ) from exc
            time.sleep(min(2**attempt, 8))
        raise RuntimeError(f"Embeddings request failed: {last_error}")

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            vectors.extend(self._embed_batch(texts[start : start + self.batch_size]))
        if vectors:
            self.dim = len(vectors[0])
        return vectors


def embedding_provider_from_env(provider: str | None = None, model: str | None = None):
    """Build an embedding provider from PAPERLENS_EMBED_PROVIDER.

    Values: ``fastembed`` (default for dense modes), ``openai``,
    ``hashing`` (non-semantic test stand-in). Returns None for ``none``.
    """
    choice = (provider or os.environ.get("PAPERLENS_EMBED_PROVIDER", "fastembed")).lower()
    if choice in ("none", "off", ""):
        return None
    if choice == "fastembed":
        return FastEmbedProvider(model_name=model)
    if choice in ("openai", "openai-compatible"):
        return OpenAICompatibleEmbeddingProvider(model=model)
    if choice == "hashing":
        from .index import HashingEmbeddingProvider

        return HashingEmbeddingProvider()
    raise RuntimeError(
        f"Unknown PAPERLENS_EMBED_PROVIDER {choice!r}; "
        "choose fastembed, openai, hashing, or none."
    )
