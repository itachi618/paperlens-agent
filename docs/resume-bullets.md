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
  ingestion (abstract/method/experiments/limitations), hybrid BM25 + TF-IDF
  retrieval fused by Reciprocal Rank Fusion plus a rerank stage, and a
  pluggable dense-embedding provider interface; core runs fully offline
  with zero runtime dependencies.
- Implemented claim-level citation verification (quoted-span + lexical-support
  checks) and evidence-based abstention with IDF-weighted evidence
  coverage: the agent decomposes questions, retries retrieval with query
  expansion when evidence is weak, and refuses to answer instead of
  hallucinating.
- Built a real-paper benchmark: 63 arXiv papers (medical segmentation
  foundation models, LLM agents/RAG, coal-mine & low-light industrial
  vision; 5,418 chunks) with 103 hand-labeled queries (incl. 16 Chinese,
  14 comparison, 12 should-abstain), and ran a retriever ablation
  (BM25 / TF-IDF / hybrid / hybrid+rerank): Recall@5 1.00 across arms,
  rerank best MRR 0.978 / nDCG@5 0.982, abstention accuracy 0.932 —
  with documented failure analysis (hybrid fusion does not beat a single
  lexical retriever at this scale; abstention fails on incidental
  vocabulary). The benchmark exposed and fixed three bugs: rerank boost
  scale, unweighted evidence coverage, references-section pollution.
- Shipped CLI + FastAPI service + web UI, 36 unit tests, GitHub Actions CI
  (pytest + ruff across Python 3.10–3.12), and Docker packaging.
  Copyright-hygienic corpus pipeline: only a metadata manifest is
  committed; PDFs/full texts are fetched locally into gitignored dirs.

## 中文版

**PaperLens Agent —— 带引用核验的论文阅读助手**（Python / FastAPI）
- 设计并实现 LLM Agent + RAG 论文问答系统：章节感知切分（摘要/方法/实验/
  局限）、BM25 + TF-IDF 混合检索与 RRF 融合 + 重排、可插拔向量检索接口，
  核心零依赖、可离线运行。
- 实现声明级引用核验（原文片段校验 + 词面支持度）与基于 IDF 加权证据
  覆盖率的主动拒答：Agent 先分解问题，证据弱时扩展查询二次检索，
  仍不足则拒答而非幻觉。
- 搭建真实论文评测集：63 篇 arXiv 论文（医学分割基础模型、LLM Agent/RAG、
  煤矿与低光工业视觉；5,418 个 chunk）、103 条手工标注查询（含 16 条中文、
  14 条对比、12 条应拒答），完成检索器消融（BM25 / TF-IDF / 混合 /
  混合+重排）：各臂 Recall@5 均为 1.00，重排 MRR 0.978、nDCG@5 0.982
  最优，拒答准确率 0.932；并如实分析失败模式（该规模下混合检索未胜过
  单一词面检索、拒答会被偶然词汇误导）。评测过程暴露并修复三个 bug：
  重排权重尺度、证据覆盖未加权、参考文献章节污染检索。
- 提供 CLI、FastAPI 服务与 Web UI，36 个单元测试，GitHub Actions CI
  （多 Python 版本 pytest + ruff），支持 Docker 部署；语料管线只提交
  元数据清单，PDF/全文本地抓取且不入库（版权合规）。

## Placeholders to fill in after further scaling

- [ ] Harder eval: **[N]** papers, section-level labels, second annotator;
      Recall@5 **[X]** under adversarial/unnamed queries.
- [ ] Adding **[embedding model]** / cross-encoder rerank changed MRR
      from **[A]** to **[B]** in ablation.
- [ ] In LLM mode (**[model name]**), citation coverage **[Z%]**,
      abstention accuracy **[W%]** on **[M]** queries.
- [ ] Demo deployed at **[URL]** / used by **[lab / classmates]** for
      literature reading.
