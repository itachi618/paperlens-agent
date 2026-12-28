# Benchmark Report

Two benchmarks: a **real-paper corpus** with a retriever ablation (the
headline result), and the original tiny **sample corpus** smoke test.
Raw results: [`results/ablation.json`](../results/ablation.json),
[`results/benchmark.json`](../results/benchmark.json).

## Real-paper corpus + retriever ablation

### Corpus

63 real arXiv papers selected via the arXiv API
([`data/corpus_manifest.json`](../data/corpus_manifest.json) — metadata
only; PDFs/full texts are fetched locally into gitignored directories by
`scripts/fetch_corpus.py` and never committed):

| Topic | Papers |
| --- | --- |
| Medical image segmentation / foundation models (SAM, MedSAM, VISTA3D, SegAnyPET, TotalSegmentator, nnU-Net, …) | 26 |
| LLM agents / RAG / citation & hallucination (RAG, ReAct, Self-RAG, CRAG, GraphRAG, ALCE, …) | 20 |
| Coal-mine / underground / low-light / industrial vision | 17 |

The third bucket is deliberately broader than "coal mine": coal-specific
arXiv literature is sparse (we found a handful of directly relevant
papers — coal/rock identification, coal-mine IoVT enhancement, DIS-Mine,
underground miner detection), so it also covers mining safety monitoring,
tunnel/belt defect detection, and low-light enhancement/detection, which
share the same imaging problems. Years: mostly 2022–2025, plus a few
older classics as reference points (nnU-Net 2019; RAG, ColBERT, Zero-DCE
2020). VISTA3D (arXiv:2406.05285) and SegAnyPET (arXiv:2502.14351) were
verified present on arXiv and included.

Fetch/extraction run: **63/63 PDFs downloaded and full-text extracted**
(pypdf), 0 abstract-only fallbacks, 0 failures. Ingestion produced
**5,418 chunks** (median 75/paper); references sections (1,892 chunks,
35%) are excluded from the search index, leaving **3,526 searchable
chunks** (see "Bugs the real corpus exposed" below).

### Labeled queries

103 queries ([`data/eval_queries_real.json`](../data/eval_queries_real.json)):
91 answerable (72 explain, 15 find-evidence, 14 compare with two relevant
papers, 2 summarize; intents overlap), 16 Chinese queries (15.5%, mixed
with English technical terms as a Chinese researcher would ask) against
English full texts, and 12 should-abstain queries (11.7%) on topics absent
from the corpus.

**Labeling methodology and limits.** Single annotator; queries written
from titles/abstracts fetched via the arXiv API, targeting specific
technical content (dataset sizes, named modules, mechanisms) rather than
title paraphrase, mixing named-model questions with unnamed paraphrases
and abbreviation/synonym variation. Relevance is **document-level and
non-exhaustive**: unjudged papers may also answer a query, so Recall@k is
a lower bound and *differences between ablation arms* are more meaningful
than absolute values. No inter-annotator agreement was measured. The
evidence threshold and other hyperparameters were **not** tuned on this
set; the three fixes below are principled changes whose before/after
effect is reported, which is a mild form of test-set adaptation and is
disclosed as such.

### Ablation results (actual run, offline extractive mode)

Same agent, same queries, only the retriever arm changes
(`paperlens eval --retriever bm25|tfidf|hybrid|hybrid-rerank`, or
`python scripts/run_ablation.py`):

| Retriever | Recall@5 | Recall@10 | MRR | nDCG@5 | Abstention acc. | Citation cov. | Latency mean / p95 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BM25 only | 1.0000 | 1.0000 | 0.9579 | 0.9680 | 0.9417 | 1.0000 | 39 ms / 61 ms |
| TF-IDF only | 1.0000 | 1.0000 | 0.9652 | 0.9729 | 0.9223 | 1.0000 | 43 ms / 105 ms |
| Hybrid (RRF) | 1.0000 | 1.0000 | 0.9579 | 0.9685 | 0.9320 | 1.0000 | 89 ms / 143 ms |
| Hybrid + rerank | 1.0000 | 1.0000 | **0.9780** | **0.9815** | 0.9320 | 1.0000 | 88 ms / 141 ms |

Subsets (hybrid+rerank): Chinese queries Recall@5 1.0000, MRR 0.9062
(vs 0.8333 without rerank — title-term boosting helps when the query
mixes Chinese with English model names); comparison queries Recall@5
1.0000, MRR 0.9643.

Reproduce:

```bash
pip install -e ".[pdf]"
python scripts/fetch_corpus.py            # ~63 PDFs, polite rate limit, cached
python scripts/run_ablation.py            # writes results/ablation.json
paperlens eval --corpus data/corpus_text \
  --queries data/eval_queries_real.json --retriever bm25
```

### Honest analysis

- **Recall is at ceiling and does not discriminate arms.** With 63
  papers, full texts, and document-level relevance, specific technical
  queries are easy for any lexical retriever. Hybrid fusion buys nothing
  over BM25/TF-IDF alone here (MRR 0.9579 vs 0.9579/0.9652) while
  doubling latency (~89 ms vs ~40 ms; both retrievers scan all chunks in
  pure Python). The rerank stage is the only arm that measurably helps
  ranking quality (MRR 0.9579 → 0.9780, nDCG@5 0.9685 → 0.9815), mostly
  via Chinese and comparison queries. A harder benchmark — section-level
  relevance, unnamed/adversarial queries, near-duplicate papers,
  500+ papers — is needed before claiming hybrid retrieval helps; that
  is the top roadmap item, not a result we already have.
- **Abstention is the weakest part.** Accuracy 0.9320 hides the split:
  all 91 answerable queries are answered, but only 5 of 12
  should-abstain queries are refused. The 7 false answers (football,
  stock prices, Whisper/LibriSpeech, recommender systems, mangrove
  carbon, quantum error correction, LLVM) share incidental vocabulary
  with the corpus — agent papers' example dialogues mention recipes,
  metformin, movies, etc. — so term-coverage evidence looks sufficient.
  Fixing this needs a semantic relevance check (embedding similarity or
  an NLI/LLM judge), not a higher threshold: answerable and abstain
  evidence-strength distributions overlap substantially, and we did not
  tune the threshold on the test set.
- **Citation coverage 1.0 is by construction** in extractive mode
  (claims are sentences lifted from cited chunks). It becomes a real
  metric only in LLM mode; the verifier itself is unit-tested with
  fabricated claims/quotes.
- **Latency** is pure-Python scanning; an inverted index would cut it
  by an order of magnitude. It is reported as measured, not optimized.

### Bugs the real corpus exposed (fixed, with before/after)

1. **Rerank boosts dwarfed RRF scores.** Title/phrase boosts of
   0.01/0.02 vs RRF adjacent-rank gaps of ~0.0005 meant title matches
   overrode the fused ranking: hybrid+rerank MRR was 0.9137, *worse*
   than hybrid. Rescaling boosts to RRF magnitude (0.0003/0.001) made
   rerank the best arm (0.9780).
2. **Unweighted evidence coverage broke abstention at scale.** Generic
   query words occur somewhere in 5k chunks, so 9/12 off-topic queries
   were answered. IDF-weighted coverage (absent terms weigh most)
   reduced false answers to 7/12 and raised abstention accuracy from
   0.9029 to 0.9320 (hybrid arm).
3. **References sections polluted retrieval.** Bibliographies were 35%
   of chunks; one comparison query's entire top-30 pool came from a
   single paper (Reflexion discussing ReAct), so the second paper never
   surfaced (Recall@5 0.9945). Excluding references from the index,
   widening the candidate pool, and capping chunks per document fixed
   that query and cut latency ~35%.

## Sample-corpus smoke test

4 sample notes (original paraphrases, **not** real papers), 28 chunks,
18 labeled queries (14 answerable, 4 should-abstain; 2 Chinese,
2 comparison), offline extractive mode, hybrid+rerank:

| Metric | Value |
| --- | --- |
| Recall@5 / Recall@10 | 1.0000 / 1.0000 |
| MRR | 1.0000 |
| nDCG@5 | 0.9943 |
| Citation coverage / precision (lexical proxy) | 1.0000 / 1.0000 |
| Abstention accuracy | 1.0000 |
| Latency mean / p95 | ~1 ms / ~2 ms |

This validates the harness end-to-end with zero downloads; it is **not**
a performance claim. (Earlier runs scored Recall@5 0.9643; the deeper
retrieval pool and per-document cap from the real-corpus fixes also
fixed the one sample comparison miss.)

```bash
python -m paperlens.cli eval --corpus data/sample \
  --queries data/eval_queries.json --out results/benchmark.json
```

## What to do next

1. Harder eval: section-level relevance, unnamed/adversarial queries,
   500+ papers, second annotator for agreement.
2. Real dense embeddings + cross-encoder rerank arms in the ablation.
3. LLM-mode run: citation coverage and abstention where they are not
   trivially 1.0; NLI-based verifier evaluated against human labels.
4. Semantic abstention gate (embedding/NLI relevance) for the
   incidental-vocabulary false answers.
