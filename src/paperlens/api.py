"""FastAPI app + minimal static web UI (optional ``[api]`` extra).

Import-guarded: importing this module never requires FastAPI; calling
``create_app`` without the extra raises a clear install hint.
"""

from __future__ import annotations

from .agent import PaperAgent
from .llm import provider_from_env
from .models import Chunk
from .reading import build_card, compare_papers, list_documents

try:  # request models must live at module level for FastAPI to resolve them
    from pydantic import BaseModel

    class AskRequest(BaseModel):
        query: str
        top_k: int = 6

    class CompareRequest(BaseModel):
        doc_ids: list[str]

except ImportError:  # pragma: no cover - exercised only without [api] extra
    AskRequest = CompareRequest = None  # type: ignore[assignment,misc]

UI_HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>PaperLens Agent</title>
<style>
body{font-family:system-ui,sans-serif;max-width:820px;margin:2rem auto;padding:0 1rem}
textarea{width:100%;height:5rem}button{padding:.5rem 1.2rem;margin-top:.5rem}
pre{white-space:pre-wrap;background:#f4f4f5;padding:1rem;border-radius:8px}
.meta{color:#555;font-size:.9rem}
</style></head><body>
<h1>PaperLens Agent</h1>
<p class="meta">Evidence-grounded paper Q&amp;A with citation verification.
Offline extractive mode unless an LLM provider is configured.</p>
<textarea id="q" placeholder="Ask about the indexed papers..."></textarea>
<button onclick="ask()">Ask</button>
<pre id="out">Answers appear here, with [chunk-id] citations.</pre>
<script>
async function ask(){
  const out=document.getElementById('out'); out.textContent='Thinking...';
  const res=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({query:document.getElementById('q').value})});
  const data=await res.json();
  out.textContent=data.text+'\\n\\nIntent: '+data.intent+' | mode: '+data.mode+
    (data.verification?' | citation coverage: '+data.verification.citation_coverage:'');
}
</script></body></html>"""


def create_app(chunks: list[Chunk]):
    try:
        from fastapi import FastAPI
        from fastapi.responses import HTMLResponse
    except ImportError as exc:
        raise RuntimeError(
            "FastAPI extras not installed. Run: pip install 'paperlens-agent[api]'"
        ) from exc

    agent = PaperAgent(chunks, llm=provider_from_env())
    app = FastAPI(title="PaperLens Agent", version="0.1.0")

    @app.get("/", response_class=HTMLResponse)
    def ui() -> str:
        return UI_HTML

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "chunks": len(chunks), "mode": agent.llm.name}

    @app.get("/papers")
    def papers() -> list[dict]:
        return list_documents(chunks)

    @app.get("/papers/{doc_id}/card")
    def card(doc_id: str) -> dict:
        return build_card(doc_id, chunks).to_dict()

    @app.post("/ask")
    def ask(request: AskRequest) -> dict:
        return agent.ask(request.query, top_k=request.top_k).to_dict()

    @app.post("/compare")
    def compare(request: CompareRequest) -> dict:
        return {"markdown": compare_papers(request.doc_ids, chunks)}

    return app
