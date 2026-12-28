# Resume Bullets

> Rule: only put numbers on your resume that you actually measured and can
> reproduce from this repo (`docs/benchmark.md` has the full report and
> caveats). The real-corpus numbers below are measured; be ready to
> explain that labels are single-annotator and document-level, recall is
> at ceiling at 63 papers, and abstention is the known weak point —
> interviewers respect that more than a suspicious 100%.

## English version

**PaperLens Agent — Evidence-Grounded Research Paper Assistant** (Python, FastAPI)
- Built an LLM Agent + RAG system for research papers with section-aware
  ingestion (abstract/method/experiments/limitations) and hybrid
  BM25 + TF-IDF + multilingual dense embeddings (fastembed MiniLM,
  disk-cached) fused by Reciprocal Rank Fusion plus reranking; core
  runs fully offline with zero runtime dependencies, dense/local-LLM
  are optional extras.
- Implemented claim-level citation verification (quoted-span + lexical-support
  checks) and evidence-based abstention with IDF-weighted evidence
  coverage: the agent decomposes questions, retries retrieval with query
  expansion when evidence is weak, and refuses to answer instead of
  hallucinating.
- Built a real-paper benchmark: 63 arXiv papers (medical segmentation
  foundation models, LLM agents/RAG, coal-mine & low-light industrial
  vision; 5,418 chunks) with 103 hand-labeled queries (incl. 16 Chinese,
  14 comparison, 12 should-abstain), and ran a retriever ablation
  (7 arms: BM25 / TF-IDF / hybrid / +rerank / dense / BM25+dense /
  +rerank): Recall@5 1.00 across arms, BM25+dense best MRR 0.989 /
  nDCG@5 0.990, Chinese-query MRR 0.833 lexical -> 0.969 hybrid-dense.
  Semantic abstention gate tuned on a 42-query dev split only:
  held-out test abstention accuracy 0.967-0.984 by rule (Phase 2
  lexical gate 0.951 on the same split), with honest small-sample
  caveats. Evaluated a real local LLM (Qwen2.5-1.5B Q4, CPU) on a
  24-query stratified subset vs the extractive baseline: citation
  coverage 0.43 vs 1.00, 12/20 vs 20/20 answerable queries answered —
  documented why small-model generation + strict quote verification
  is the bottleneck.
- Shipped CLI + FastAPI service + web UI, 44 unit tests, GitHub Actions CI
  (pytest + ruff across Python 3.10–3.12), and Docker packaging.
  Copyright-hygienic corpus pipeline: only a metadata manifest is
  committed; PDFs/full texts are fetched locally into gitignored dirs.

## 中文版

**PaperLens Agent —— 带引用核验的论文阅读助手**（Python / FastAPI）
- 设计并实现 LLM Agent + RAG 论文问答系统：章节感知切分（摘要/方法/实验/
  局限）、BM25 + TF-IDF + 多语言 dense 向量（fastembed MiniLM、磁盘缓存）
  混合检索与 RRF 融合 + 重排，核心零依赖、可离线运行，dense/本地 LLM
  为可选扩展。
- 实现声明级引用核验（原文片段校验 + 词面支持度）与基于 IDF 加权证据
  覆盖率的主动拒答：Agent 先分解问题，证据弱时扩展查询二次检索，
  仍不足则拒答而非幻觉。
- 搭建真实论文评测集：63 篇 arXiv 论文（医学分割基础模型、LLM Agent/RAG、
  煤矿与低光工业视觉；5,418 个 chunk）、103 条手工标注查询（含 16 条中文、
  14 条对比、12 条应拒答），完成 7 臂检索器消融（词面/混合/重排/dense/
  BM25+dense）：各臂 Recall@5 均为 1.00，BM25+dense MRR 0.989、
  nDCG@5 0.990 最优，中文查询 MRR 由词面 0.833 提升至 0.969。
  语义拒答门仅用 42 条 dev 集调阈值，61 条 held-out test 拒答准确率
  0.967–0.984（Phase 2 词面门同集 0.951），并如实标注小样本局限。
  在 24 条分层子集上评测真实本地 LLM（Qwen2.5-1.5B Q4、CPU）与抽取式
  基线：引用覆盖率 0.43 vs 1.00、可答问题答出 12/20 vs 20/20，
  分析小模型生成 + 严格引用核验的瓶颈。
- 提供 CLI、FastAPI 服务与 Web UI，44 个单元测试，GitHub Actions CI
  （多 Python 版本 pytest + ruff），支持 Docker 部署；语料管线只提交
  元数据清单，PDF/全文本地抓取且不入库（版权合规）。

## Placeholders to fill in after further scaling

- [ ] Harder eval: **[N]** papers, section-level labels, second annotator;
      Recall@5 **[X]** under adversarial/unnamed queries.
- [ ] Cross-encoder rerank changed MRR from **[A]** to **[B]**.
- [ ] Frontier-API LLM mode (**[model name]**): citation coverage
      **[Z%]**, abstention accuracy **[W%]** on **[M]** queries
      (local 1.5B baseline: 0.43 coverage on 24 queries).
- [ ] Demo deployed at **[URL]** / used by **[lab / classmates]** for
      literature reading.
