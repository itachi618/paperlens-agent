from pathlib import Path

import pytest

from paperlens.agent import PaperAgent
from paperlens.ingest import ingest_corpus

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def sample_chunks():
    return ingest_corpus(ROOT / "data" / "sample")


@pytest.fixture(scope="session")
def agent(sample_chunks):
    return PaperAgent(sample_chunks)
