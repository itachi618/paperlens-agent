import pytest

pytest.importorskip("fastapi", reason="API extra not installed")

from fastapi.testclient import TestClient  # noqa: E402

from paperlens.api import create_app  # noqa: E402


@pytest.fixture(scope="module")
def client(sample_chunks):
    return TestClient(create_app(sample_chunks))


def test_health_and_papers(client):
    assert client.get("/health").json()["status"] == "ok"
    assert len(client.get("/papers").json()) == 4


def test_ask_endpoint(client):
    payload = client.post(
        "/ask", json={"query": "How does PET lesion segmentation use prompts?"}
    ).json()
    assert not payload["abstained"]
    assert payload["claims"]
    assert payload["verification"]["citation_coverage"] == 1.0


def test_compare_endpoint(client):
    payload = client.post(
        "/compare",
        json={"doc_ids": ["interactive-3d-medical-segmentation",
                          "pet-lesion-segmentation"]},
    ).json()
    assert "| method |" in payload["markdown"]
