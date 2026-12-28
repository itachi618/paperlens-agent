"""PaperLens Agent -- evidence-grounded research paper assistant."""

from .agent import PaperAgent, classify_intent, decompose
from .index import HashingEmbeddingProvider, HybridRetriever, LexicalReranker
from .ingest import ingest_corpus, ingest_file, ingest_text
from .models import Answer, Chunk, Claim
from .reading import build_card, compare_papers
from .verify import verify_claims

__version__ = "0.1.0"

__all__ = [
    "Answer",
    "Chunk",
    "Claim",
    "HashingEmbeddingProvider",
    "HybridRetriever",
    "LexicalReranker",
    "PaperAgent",
    "build_card",
    "classify_intent",
    "compare_papers",
    "decompose",
    "ingest_corpus",
    "ingest_file",
    "ingest_text",
    "verify_claims",
]
