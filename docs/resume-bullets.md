# Resume Bullets (templates — fill in after scaling)

> Rule: only put numbers on your resume that you actually measured and can
> reproduce from this repo. The sample-corpus numbers below are real but
> come from a tiny demo corpus; say so if asked, and replace them once you
> run the benchmark on a real paper collection.

## English version

**PaperLens Agent — Evidence-Grounded Research Paper Assistant** (Python, FastAPI)
- Built an LLM Agent + RAG system for research papers with section-aware
  ingestion (abstract/method/experiments/limitations), hybrid BM25 + TF-IDF
  retrieval fused by Reciprocal Rank Fusion, and a pluggable dense-embedding
  provider interface; core runs fully offline with zero runtime dependencies.
- Implemented claim-level citation verification (quoted-span + lexical-support
  checks) and evidence-based abstention: the agent decomposes questions,
  retries retrieval with query expansion when evidence is weak, and refuses
  to answer instead of hallucinating.
- Built a labeled evaluation harness (Recall@k, MRR, nDCG, citation
  coverage/precision, abstention accuracy, latency); on the bundled sample
  benchmark (4 notes, 18 queries) it reaches Recall@5 0.96 and 100%
  abstention accuracy, with documented caveats.
- Shipped CLI + FastAPI service + web UI, 28 unit tests, GitHub Actions CI
  (pytest + ruff across Python 3.10–3.12), and Docker packaging.

## 中文版

**PaperLens Agent —— 带引用核验的论文阅读助手**（Python / FastAPI）
- 设计并实现 LLM Agent + RAG 论文问答系统：章节感知切分（摘要/方法/实验/
  局限）、BM25 + TF-IDF 混合检索与 RRF 融合、可插拔向量检索接口，
  核心零依赖、可离线运行。
- 实现声明级引用核验（原文片段校验 + 词面支持度）与证据不足时主动拒答：
  Agent 先分解问题，证据弱时扩展查询二次检索，仍不足则拒答而非幻觉。
- 搭建带标注的评测体系（Recall@k、MRR、nDCG、引用覆盖率、拒答准确率、
  延迟）；在自带样例基准（4 篇笔记、18 个问题）上 Recall@5 达 0.96、
  拒答准确率 100%，并在文档中如实标注数据规模局限。
- 提供 CLI、FastAPI 服务与 Web UI，28 个单元测试，GitHub Actions CI
  （多 Python 版本 pytest + ruff），支持 Docker 部署。

## Placeholders to fill in after you scale it

- [ ] Ingested **[N]** real papers (PDF) from **[venues, e.g. CVPR/ICCV]**;
      labeled **[M]** evaluation queries.
- [ ] Hybrid retrieval improved Recall@5 from **[BM25-only]** to **[hybrid]**
      (**[+X%]**) in ablation; adding **[embedding model]** gave **[Y]**.
- [ ] In LLM mode (**[model name]**), citation coverage **[Z%]**,
      abstention accuracy **[W%]** on **[M]** queries.
- [ ] Demo deployed at **[URL]** / used by **[lab / classmates]** for
      literature reading.
