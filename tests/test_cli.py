import json

from paperlens.cli import main


def test_cli_ask_json(capsys, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no saved index here; --corpus is explicit
    from pathlib import Path

    corpus = Path(__file__).resolve().parents[1] / "data" / "sample"
    code = main(["ask", "How does self-attention work?", "--corpus", str(corpus), "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["claims"]
    assert payload["mode"] == "offline-extractive"


def test_cli_ingest_and_papers(capsys, tmp_path):
    from pathlib import Path

    corpus = Path(__file__).resolve().parents[1] / "data" / "sample"
    index = tmp_path / "index.json"
    assert main(["ingest", "--corpus", str(corpus), "--index", str(index)]) == 0
    assert index.is_file()
    assert main(["papers", "--index", str(index)]) == 0
    out = capsys.readouterr().out
    assert "pet-lesion-segmentation" in out


def test_cli_eval_retriever_flag(capsys, monkeypatch, tmp_path):
    from pathlib import Path

    monkeypatch.chdir(tmp_path)
    root = Path(__file__).resolve().parents[1]
    code = main([
        "eval", "--corpus", str(root / "data" / "sample"),
        "--queries", str(root / "data" / "eval_queries.json"),
        "--retriever", "bm25",
    ])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["retriever_mode"] == "bm25"
    assert "recall_at_10" in payload["metrics"]
