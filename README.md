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

## Benchmark (sample corpus — read the caveats)

4 sample notes (original paraphrases, not real papers), 28 chunks,
18 labeled queries (incl. Chinese and comparison questions), offline
extractive mode. Full report: [`docs/benchmark.md`](docs/benchmark.md),
raw results: [`results/benchmark.json`](results/benchmark.json).

| Metric | Value |
| --- | --- |
| Recall@5 | 0.9643 |
| MRR | 1.0000 |
| nDCG@5 | 0.9724 |
| Citation coverage | 1.0000 (by construction in extractive mode) |
| Abstention accuracy | 1.0000 |
| Latency p95 | ~1.6 ms |

These numbers validate the evaluation harness on a tiny corpus; they are
**not** a claim about real-world performance. Scaling the labeled set to
real papers and LLM mode is the top roadmap item.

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

- Sample corpus is small and synthetic; benchmark numbers do not
  generalize (see caveats above).
- Heading detection is heuristic; scanned/malformed PDFs may mislabel
  sections. Tables and figures are not extracted yet.
- The hashing embedding provider is a code-path stand-in, **not** a
  semantic model — plug in a real provider for production search.
- In-memory indexes suit hundreds–thousands of papers, not 100k+.

## Roadmap

- [ ] Ingest 50–200 real papers (CVPR/ICCV medical & industrial imaging);
      label 100+ queries with section-level relevance
- [ ] Retriever ablations: BM25 vs hybrid vs real embeddings vs
      cross-encoder rerank
- [ ] NLI-based citation verification, evaluated against human labels
- [ ] Table/figure extraction and citation to figures
- [ ] Hosted demo + user feedback from lab literature-reading sessions

## Development

```bash
pip install -e ".[dev]"
pytest -q            # 28 tests (31 with [api] extra)
ruff check src tests
make demo            # ingest -> ask -> abstain -> compare -> eval
```

Docs: [`docs/benchmark.md`](docs/benchmark.md) ·
[`docs/interview-guide.md`](docs/interview-guide.md) ·
[`docs/resume-bullets.md`](docs/resume-bullets.md)

## License

MIT
