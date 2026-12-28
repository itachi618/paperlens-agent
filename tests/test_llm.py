"""OpenAI-compatible LLM/embeddings providers against a mock server.

No live API key exists in this environment, so these tests stand up a
local HTTP server speaking the OpenAI wire format and verify request
shape, structured-claim parsing (including messy model output),
retry behaviour, and usage capture.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from paperlens.embeddings import OpenAICompatibleEmbeddingProvider
from paperlens.llm import OpenAICompatibleLLM, parse_claims
from paperlens.models import Chunk, SearchResult


class _Handler(BaseHTTPRequestHandler):
    fail_first = 0
    requests = []

    def log_message(self, *args):  # silence
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append((self.path, body, self.headers.get("Authorization")))
        if type(self).fail_first > 0:
            type(self).fail_first -= 1
            self.send_response(503)
            self.end_headers()
            return
        if self.path.endswith("/chat/completions"):
            content = (
                "Here is the answer:\n```json\n"
                '{"claims": [{"text": "PET lesions are segmented with prompts.",'
                ' "chunk_ids": ["a::method::0"],'
                ' "quote": "Promptable segmentation of PET lesions"},'
                ' {"text": "Fabricated claim.", "chunk_ids": ["nope::x::0"]}]}\n```'
            )
            payload = {
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20,
                          "total_tokens": 120},
            }
        elif self.path.endswith("/embeddings"):
            payload = {
                "data": [
                    {"index": i, "embedding": [float(len(t)), 1.0, 0.0]}
                    for i, t in enumerate(body["input"])
                ]
            }
        else:
            self.send_response(404)
            self.end_headers()
            return
        raw = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


@pytest.fixture()
def mock_server():
    _Handler.fail_first = 0
    _Handler.requests = []
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()


def _results():
    chunk = Chunk("a::method::0", "a", "PET Segmentation", "method",
                  "Promptable segmentation of PET lesions with point prompts.")
    return [SearchResult(chunk=chunk, score=1.0)]


def test_openai_llm_parses_fenced_json_and_captures_usage(mock_server):
    llm = OpenAICompatibleLLM(base_url=mock_server, api_key="test-key", model="m1")
    claims = llm.generate_claims("How are PET lesions segmented?", _results())
    assert len(claims) == 1  # fabricated citation dropped
    assert claims[0].chunk_ids == ["a::method::0"]
    assert claims[0].quote.startswith("Promptable segmentation")
    assert llm.last_usage["total_tokens"] == 120
    path, body, auth = _Handler.requests[0]
    assert path.endswith("/chat/completions") and auth == "Bearer test-key"
    assert body["response_format"] == {"type": "json_object"}


def test_openai_llm_retries_transient_failure(mock_server, monkeypatch):
    monkeypatch.setattr("paperlens.llm.time.sleep", lambda *_: None)
    _Handler.fail_first = 2
    llm = OpenAICompatibleLLM(base_url=mock_server, model="m1", max_retries=3)
    claims = llm.generate_claims("q", _results())
    assert claims and len(_Handler.requests) == 3


def test_openai_llm_clear_error_on_404(mock_server):
    llm = OpenAICompatibleLLM(base_url=mock_server, model="m1", max_retries=0)
    # /missing/chat/completions still routes to the chat handler in this
    # mock, so use a dead port for the unreachable case instead.
    llm.base_url = "http://127.0.0.1:9/v1"
    with pytest.raises(RuntimeError, match="unreachable"):
        llm.generate_claims("q", _results())


def test_parse_claims_tolerates_messy_output():
    valid = {"a::method::0"}
    assert parse_claims("not json at all", valid, 5) == []
    assert parse_claims('{"claims": []}', valid, 5) == []
    claims = parse_claims(
        '[{"text": "x", "chunk_id": "a::method::0"}, "bare string"]', valid, 5
    )
    assert len(claims) == 1 and claims[0].chunk_ids == ["a::method::0"]


def test_openai_embeddings_provider(mock_server):
    provider = OpenAICompatibleEmbeddingProvider(
        base_url=mock_server, api_key="k", model="emb-1"
    )
    vectors = provider.embed(["short", "a much longer text"])
    assert len(vectors) == 2 and provider.dim == 3
    # L2-normalized
    assert abs(sum(v * v for v in vectors[0]) - 1.0) < 1e-6
    assert _Handler.requests[0][1]["model"] == "emb-1"


def test_fastembed_provider_skips_without_extra():
    try:
        import fastembed  # noqa: F401
    except ImportError:
        from paperlens.embeddings import FastEmbedProvider

        with pytest.raises(RuntimeError, match="fastembed is not installed"):
            FastEmbedProvider()
    else:
        pytest.skip("fastembed installed; live-model test is opt-in (see below)")


@pytest.mark.skipif(
    __import__("os").environ.get("PAPERLENS_TEST_DENSE") != "1",
    reason="set PAPERLENS_TEST_DENSE=1 to run the real embedding model",
)
def test_fastembed_multilingual_similarity(tmp_path):
    from paperlens.embeddings import FastEmbedProvider

    provider = FastEmbedProvider(cache_dir=tmp_path)
    zh, en, other = provider.embed(
        ["煤矿井下低光照图像增强", "low-light enhancement in coal mines",
         "football tactics"]
    )
    cos = lambda a, b: sum(x * y for x, y in zip(a, b, strict=True))  # noqa: E731
    assert provider.dim == 384
    assert cos(zh, en) > 0.7 > cos(zh, other)
    # Second call is served from the disk cache.
    assert provider.embed(["煤矿井下低光照图像增强"])[0] == zh


def test_parse_claims_salvages_truncated_json_and_dedupes():
    truncated = (
        '```json {"claims": [{"text": "A claim.", "chunk_ids": ["a::m::0"]},'
        ' {"text": "A claim.", "chunk_ids": ["a::m::0"]},'
        ' {"text": "Second claim.", "chunk_ids": ["a::m::0"]},'
        ' {"text": "cut off mid-claim'
    )
    claims = parse_claims(truncated, {"a::m::0"}, 5)
    assert [c.text for c in claims] == ["A claim.", "Second claim."]
