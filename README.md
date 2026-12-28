# PaperLens Agent

**Evidence-grounded research paper assistant with citation verification.**

[![CI](https://github.com/itachi618/paperlens-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/itachi618/paperlens-agent/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Most RAG demos answer fluently and cite decoratively. PaperLens is built
around the opposite priority: **every claim must be traceable to a chunk
of a paper, and when the evidence is not there, the agent abstains
instead of hallucinating.**

It runs fully offline with **zero runtime dependencies** (extractive
mode), and upgrades to any OpenAI-compatible LLM via environment
variables — the same citation verifier checks both modes.

> 中文简介：PaperLens 是一个带引用核验的论文阅读助手。章节感知切分 +
> BM25/TF-IDF 混合检索（RRF 融合）+ Agent 问题分解与二次检索 +
> 声明级引用核验与证据不足拒答。核心零依赖、离线可跑，配置环境变量后
> 可接入任意 OpenAI 兼容大模型。自带样例语料为原创转述笔记（非论文原文），
> 评测数字如实标注了数据规模局限，详见 `docs/benchmark.md`。

## Quickstart

```bash
git clone https://github.com/itachi618/paperlens-agent.git
cd paperlens-agent
pip install -e .            # core has no runtime dependencies

paperlens ingest --corpus data/sample
paperlens ask "How do point clicks correct 3D segmentation mistakes?"
paperlens ask "煤矿井下低光照图像增强如何帮助缺陷检测？"
paperlens ask "What is the best recipe for sourdough bread?"   # -> abstains
paperlens compare interactive-3d-medical-segmentation pet-lesion-segmentation
paperlens eval --corpus data/sample --queries data/eval_queries.json
```

No install at all also works: `PYTHONPATH=src python3 -m paperlens.cli ask "..."`.

Optional extras:

```bash
pip install -e ".[api]"     # FastAPI service + web UI
paperlens serve --corpus data/sample        # http://127.0.0.1:8000
pip install -e ".[pdf]"     # PDF ingestion (pypdf)
```

Use a real LLM (any OpenAI-compatible endpoint):

```bash
export PAPERLENS_LLM_BASE_URL=https://api.openai.com/v1
export PAPERLENS_LLM_API_KEY=...        # never commit keys
export PAPERLENS_LLM_MODEL=...
paperlens ask "Compare the limitations of the two segmentation papers"
```

## What it does

| Capability | Implementation |
| --- | --- |
| Section-aware ingestion | Detects abstract/introduction/method/experiments/limitations/conclusion (English + Chinese headings); chunks keep section, source, and PDF page metadata (`ingest.py`) |
| Hybrid retrieval | BM25 + TF-IDF cosine fused by Reciprocal Rank Fusion; pluggable dense-embedding provider; optional rerank stage (`index.py`) |
| Agent planning | Intent classification (explain/compare/find-evidence/summarize), sub-question decomposition, iterative retrieval with synonym + cross-lingual query expansion (`agent.py`) |
| Citation verification | Answers are structured claims mapped to chunk IDs; quoted-span and lexical-support checks; unsupported claims are dropped and reported (`verify.py`) |
| Abstention | Evidence-strength gate: weak coverage after two retrieval rounds → refuse rather than hallucinate |
| Structured reading | Contribution/method/experiments/limitations cards per paper; multi-paper Markdown comparison tables (`reading.py`) |
| Evaluation harness | Labeled queries; Recall@k, MRR, nDCG, citation coverage/precision, abstention accuracy, latency (`evaluate.py`) |
| Interfaces | CLI (`ingest/ask/papers/card/compare/eval/serve`), FastAPI + static web UI, Docker |

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        A[Papers<br/>Markdown / text / PDF] --> B[Section-aware<br/>chunking]
        B --> C[(Chunks with<br/>section + page metadata)]
    end
    subgraph Retrieval
        C --> D[BM25]
        C --> E[TF-IDF cosine]
        C --> F[Dense embeddings<br/>pluggable provider]
        D & E & F --> G[RRF fusion<br/>+ rerank]
    end
    subgraph Agent
        Q[Question] --> P[Intent + decomposition]
        P --> G
        G --> H{Evidence<br/>strong enough?}
        H -- no --> X[Query expansion<br/>2nd retrieval round]
        X --> H
        H -- still weak --> R[Abstain]
        H -- yes --> L[Claim generation<br/>extractive or LLM]
        L --> V[Citation verifier]
        V --> Ans[Answer with<br/>[chunk-id] citations]
    end
```

## Benchmark (real-paper corpus + ablation)

63 real arXiv papers (medical segmentation foundation models, LLM
agents/RAG, coal-mine & low-light industrial vision; manifest in
[`data/corpus_manifest.json`](data/corpus_manifest.json), full texts
fetched locally and never committed), 5,418 chunks (3,526 searchable
after excluding references), 103 labeled queries (16 Chinese, 14
comparison, 12 should-abstain), offline extractive mode. Full report
with labeling methodology, failure analysis, and caveats:
[`docs/benchmark.md`](docs/benchmark.md); raw results:
[`results/ablation.json`](results/ablation.json).

| Retriever | Recall@5 | MRR | nDCG@5 | Abstention acc. | Latency mean |
| --- | --- | --- | --- | --- | --- |
| BM25 only | 1.0000 | 0.9579 | 0.9680 | 0.9417 | 39 ms |
| TF-IDF only | 1.0000 | 0.9652 | 0.9729 | 0.9223 | 43 ms |
| Hybrid (RRF) | 1.0000 | 0.9579 | 0.9685 | 0.9320 | 89 ms |
| Hybrid + rerank | 1.0000 | **0.9780** | **0.9815** | 0.9320 | 88 ms |

Read these honestly: recall is at ceiling at this scale and does not
discriminate arms — hybrid fusion buys nothing over a single lexical
retriever here, rerank measurably helps ranking (especially Chinese
queries, MRR 0.8333 → 0.9062), and abstention is the weakest part
(only 5/12 off-topic queries refused; incidental vocabulary in example
dialogues fools term-coverage evidence). Labels are single-annotator,
document-level, and non-exhaustive. The real-corpus run also exposed
and fixed three bugs (rerank boost scale, unweighted evidence
coverage, references-section pollution) — before/after numbers in
`docs/benchmark.md`.

Reproduce the real benchmark:

```bash
pip install -e ".[pdf]"
python scripts/fetch_corpus.py     # downloads 63 PDFs locally (gitignored)
python scripts/run_ablation.py     # writes results/ablation.json
```

The bundled 4-note sample corpus remains a zero-download smoke test
(Recall@5 1.0000, MRR 1.0000 on 18 queries — harness validation, not a
performance claim).

## Design decisions & trade-offs

- **Stdlib-only core.** No framework lock-in, trivially testable, runs
  anywhere. Models/frameworks plug in through `Protocol` interfaces
  (`EmbeddingProvider`, `LLMProvider`, `Reranker`).
- **RRF over weighted score fusion.** Retriever scores are on
  incomparable scales; rank fusion needs no per-corpus calibration.
- **Lexical citation verification.** Deterministic and offline, but a
  proxy for entailment — an NLI model is the production upgrade, behind
  the same `verify_claims` interface.
- **Extractive offline mode.** Guarantees grounded demo answers without
  an API key; clearly labeled `offline-extractive` in every output.
- **Hand-built cross-lingual synonyms** （煤矿→coal mine) instead of a
  multilingual embedding model: transparent and testable at this scale.

## Limitations

- Real-corpus benchmark is 63 papers with single-annotator,
  document-level labels; recall is at ceiling and abstention still
  fails on incidental vocabulary (see `docs/benchmark.md`).
- Heading detection is heuristic; scanned/malformed PDFs may mislabel
  sections. Tables and figures are not extracted yet.
- The hashing embedding provider is a code-path stand-in, **not** a
  semantic model — plug in a real provider for production search.
- In-memory indexes suit hundreds–thousands of papers, not 100k+.

## Roadmap

- [x] Ingest 50–200 real papers; label 100+ queries (63 papers,
      103 queries — done, see benchmark above)
- [x] Retriever ablations: BM25 vs TF-IDF vs hybrid vs hybrid+rerank
- [ ] Harder eval: section-level relevance, unnamed/adversarial
      queries, 500+ papers, second annotator
- [ ] Real dense embeddings + cross-encoder rerank ablation arms
- [ ] Semantic abstention gate (embedding/NLI relevance)
- [ ] NLI-based citation verification, evaluated against human labels
- [ ] Table/figure extraction and citation to figures
- [ ] Hosted demo + user feedback from lab literature-reading sessions

## Development

```bash
pip install -e ".[dev]"
pytest -q            # 33 tests (36 with [api] extra)
ruff check src tests
make demo            # ingest -> ask -> abstain -> compare -> eval
```

Docs: [`docs/benchmark.md`](docs/benchmark.md) ·
[`docs/interview-guide.md`](docs/interview-guide.md) ·
[`docs/resume-bullets.md`](docs/resume-bullets.md)

## License

MIT
