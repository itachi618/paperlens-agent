# Benchmark Report

Two benchmarks: a **real-paper corpus** with a retriever ablation (the
headline result), and the original tiny **sample corpus** smoke test.
Raw results: [`results/ablation.json`](../results/ablation.json),
[`results/ablation_ce_rerank.json`](../results/ablation_ce_rerank.json),
[`results/gate_eval.json`](../results/gate_eval.json),
[`results/llm_eval.json`](../results/llm_eval.json),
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

## Phase 3: dense embeddings, semantic gate, real local LLM

### Dense retrieval

Model: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
via fastembed (ONNX, CPU), 384-dim, ~241 MB download, chosen over a
stronger English-only model (e.g. bge-small-en) because 16/103 queries
are Chinese against English papers — cross-lingual ranking was the
known gap. Sanity check: cosine（煤矿井下低光照图像增强， "low-light
enhancement in coal mines") = 0.90 vs -0.01 for an unrelated phrase.
Chunk embeddings are disk-cached keyed by model + text hash
(gitignored); warm-cache index build is ~0.2 s, cold encoding of the
3,526 searchable chunks took 171 s on 4 CPU cores. An
OpenAI-compatible `/embeddings` provider is implemented and
mock-server tested, but **not** verified against a live commercial API
(no key in this environment).

New arms in the same ablation (same agent/queries, lexical gate):

| Retriever | Recall@5 | MRR | nDCG@5 | Abstention acc. | Latency mean / p95 | Chinese MRR | Compare MRR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Hybrid + rerank (Phase 2 best) | 1.0000 | 0.9780 | 0.9815 | 0.9320 | 71 / 119 ms | 0.9062 | 0.9643 |
| Dense only | 1.0000 | 0.9762 | 0.9783 | 0.9612 | 217 / 280 ms | 0.9583 | 0.9643 |
| BM25 + dense (RRF) | 1.0000 | **0.9890** | **0.9899** | 0.9515 | 254 / 341 ms | **0.9688** | 0.9643 |
| BM25 + dense + rerank | 1.0000 | **0.9890** | **0.9899** | 0.9612 | 258 / 344 ms | **0.9688** | 0.9643 |

Reading: dense alone roughly matches the best lexical arm overall and
is far better on Chinese queries; BM25+dense fusion is the first
combination that beats every single retriever (exact terminology from
BM25, paraphrase/cross-lingual matching from dense). Lexical rerank
adds nothing once dense is in the fusion. Cost is latency: ~3.6x the
lexical arm, from per-sub-question query embedding plus a pure-Python
cosine scan over 3,526x384 vectors — a vector index and query-embedding
cache are the obvious optimizations, not yet done. Recall@5 remains
1.0 everywhere, so ranking metrics (MRR/nDCG) carry the signal.

### Semantic abstention gate (dev/test)

Methodology: the 103 queries were split stratified by
should-abstain / Chinese / compare into dev 42 / test 61 (seed 42,
IDs in `results/gate_eval.json`). Gate thresholds were tuned on dev
only; test and full-set numbers are reported, full-set only for
Phase 2 comparability. Signals per query: IDF-weighted lexical
evidence strength and dense top-1 cosine similarity. Their separation
is the story: answerable queries have top-1 similarity min 0.612 /
median 0.781; off-topic median 0.426 / max 0.631 (Whisper/LibriSpeech,
which genuinely resembles ASR-adjacent agent papers).

| Gate rule (dev-tuned) | Dev acc. | Test acc. | Test refusal | Test answerable | Full acc. |
| --- | --- | --- | --- | --- | --- |
| Lexical 0.30 (Phase 2 threshold, dense retrieval) | 0.9762 | 0.9508 | 0.5714 | 1.0000 | 0.9612 |
| Lexical, threshold tuned (0.387) | 1.0000 | 0.9672 | 1.0000 | 0.9630 | 0.9806 |
| Semantic only (sim >= 0.621) | 1.0000 | 0.9508 | 0.8571 | 0.9630 | 0.9709 |
| Lexical AND semantic (0.621) | 1.0000 | 0.9672 | 1.0000 | 0.9630 | 0.9806 |
| Combined score 0.25*strength + 0.75*sim >= 0.50 | 1.0000 | **0.9836** | 0.8571 | 1.0000 | **0.9903** |
| Lexical OR semantic (0.499) | 0.9762 | 0.9180 | 0.2857 | 1.0000 | 0.9417 |

Honest caveats: only 12 off-topic queries exist (5 dev / 7 test), so
test refusal moves in ~14-point steps and several rules tie on dev;
differences of 1-2 test queries are not statistically meaningful.
What is robust: (1) dense retrieval alone already improved the old
lexical gate (full 0.9320 -> 0.9612, refusal 5/12 -> 8/12) because
better evidence chunks raise coverage for answerable queries;
(2) adding the semantic signal pushes full-set refusal to 11-12/12
with at most 2/91 answerable queries lost. The deployed default in
the LLM eval is the AND rule (conservative, both signals must pass);
choosing the combined rule *because* it won on test would be peeking,
so it is reported but not selected on that basis.

### Real local LLM generation (24-query subset)

Qwen2.5-1.5B-Instruct Q4_K_M GGUF via llama-cpp-python, in-process,
4 threads, evidence chunks truncated to 900 chars, structured JSON
claims with verbatim quotes, same hybrid-dense-rerank retrieval and
AND gate as above. Stratified subset of 24 queries (4 should-abstain,
4 Chinese, 4 compare, 4 find-evidence/summarize, 8 explain; seed 7).
Extractive baseline on the identical subset for comparison.

| Generator | Answered | Abstention acc. | Citation coverage | Unsupported-claim rate | Claims/answer | Latency mean / p95 | Tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Offline extractive | 20/20 answerable | 1.0000 | 1.0000 | 0.0000 | 5.0 | 0.27 s / 0.36 s | — |
| Qwen2.5-1.5B Q4 (local CPU) | 12/20 answerable | 0.6667 | 0.4283 | 0.5714 | 1.75 | 49.2 s / 84.0 s | 32,648 total |

The gate refused all 4 off-topic queries for both generators (no LLM
call made). The local model's failures are generation-side: 8/20
answerable queries ended in abstention because every generated claim
failed citation verification, and 57% of generated claims were
unsupported. Inspecting the dropped claims, many *read* as true
paraphrases — they fail because the accompanying quote is not
verbatim in the cited chunk (hard-fail by design) or the citation
points at the wrong chunk. That is partly a 1.5B model being sloppy
with quotes/citations, and partly the lexical verifier being a strict
proxy: an NLI verifier would likely credit some of these. Either way,
at this model size extractive answers are more trustworthy and ~180x
faster; the LLM path needs a stronger model (frontier API, untested
here for lack of a key) and/or quote-free claim verification before
it beats the baseline. Chinese subset: 2/4 answered, coverage
0.0-0.5 — the weakest slice, consistent with a small model writing
English claims about Chinese questions.

Engineering notes from the run: small models repeat claims verbatim,
write over-long quotes, and truncate JSON at the token cap;
`parse_claims` now salvages complete claim objects from truncated
output and de-duplicates, and the prompt caps claim/quote length.
The OpenAI-compatible provider (retry/backoff, usage capture,
tolerant parsing) is mock-server tested; live-API behaviour is
explicitly unverified.


## Phase 4: cross-encoder rerank

The lexical reranker only nudges the fused ranking with phrase/title
boosts. Phase 4 adds a real cross-encoder second stage behind the
same `Reranker` protocol (`src/paperlens/rerank.py`, optional
`[dense]` extra, core stays zero-dependency): fastembed
`TextCrossEncoder` with `BAAI/bge-reranker-v2-m3-int8` — multilingual
(BGE-M3 based, so Chinese queries are scored cross-lingually against
English chunks, same rationale as the dense model), Apache-2.0, INT8
ONNX ~0.57 GB download. The English-only ms-marco MiniLMs fastembed
also offers are far smaller/faster but cannot score the Chinese
queries that are this project's weak slice. Enable with
`--reranker cross-encoder` (or `PAPERLENS_RERANK_PROVIDER=cross-encoder`;
model/pool/cache via `PAPERLENS_RERANK_MODEL` / `_POOL` / `_CACHE`,
per-doc cap via `PAPERLENS_RERANK_DOC_CAP`). No-rerank and lexical
arms are byte-for-byte unchanged, which the unit tests pin down with
a fake scorer (no model download in CI).

The first CE arm reranked 30 candidates **per sub-question** (the
agent fans out to ~2.3 sub-questions per query, 4 for comparisons):
MRR 1.0000 and Chinese MRR 1.0000, but comparison Recall@5 fell
1.0000 -> 0.9286 and mean latency was 37.8 s/query. Two fixes, both
measured below on the same corpus / 103 queries / agent
(`results/ablation_ce_rerank.json`, one full run per arm):

1. **Comparison recall:** a per-document cap of 2 chunks in the
   reranked head (excess deferred, not dropped). A cross-encoder
   scores each chunk against the whole comparison query in
   isolation, so the paper mentioning both sides wins repeatedly;
   the fused ranking's cap was calibrated for the deep pool and did
   not bind inside the top 5.
2. **Latency:** rerank the merged sub-question candidates **once per
   query**, against the original query, instead of once per
   sub-question; smaller candidate pools; batch size 4 (measured
   ~15% faster than 32 on CPU, less padding). A smaller multilingual
   model (`BAAI/bge-reranker-base`, fp32 ~1.04 GB) was also measured.

| Retriever | Recall@5 | Recall@10 | MRR | nDCG@5 | Abstention acc. | Latency mean / p95 | Chinese MRR | Compare Recall@5 / MRR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BM25 + dense (RRF) | 1.0000 | 1.0000 | 0.9890 | 0.9899 | 0.9515 | 533 / 907 ms | 0.9688 | 1.0000 / 0.9643 |
| BM25 + dense + lexical rerank | 1.0000 | 1.0000 | 0.9890 | 0.9899 | 0.9612 | 255 / 358 ms | 0.9688 | 1.0000 / 0.9643 |
| + CE legacy (per-sub-question, pool 30, no cap) | 0.9890 | 0.9890 | **1.0000** | 0.9906 | 0.9612 | 37,793 / 57,209 ms | **1.0000** | 0.9286 / **1.0000** |
| **+ CE merged-once, pool 10, cap 2 (default CE config)** | **1.0000** | **1.0000** | 0.9945 | **0.9944** | **0.9806** | 5,712 / 9,972 ms | **1.0000** | **1.0000** / 0.9643 |
| + CE merged-once, pool 15, cap 2 | 1.0000 | 1.0000 | 0.9890 | 0.9912 | 0.9612 | 8,057 / 13,880 ms | 0.9688 | 1.0000 / 0.9643 |
| + CE merged-once, pool 30, cap 2 | 1.0000 | 1.0000 | 0.9890 | 0.9899 | 0.9515 | 15,619 / 26,528 ms | 0.9375 | 1.0000 / 0.9643 |
| + CE merged-once, bge-reranker-base, pool 15, cap 2 | 1.0000 | 1.0000 | 0.9890 | 0.9912 | 0.9417 | 5,721 / 10,608 ms | 0.9688 | 1.0000 / 0.9643 |

Reading, honestly:

- **Comparison recall is fixed.** Every merged-once + cap-2 arm
  restores compare Recall@5 to 1.0000 (legacy: 0.9286) and overall
  Recall@5 to 1.0000, at every pool size and both models.
- **Latency drops ~6.6x at the recommended config** (37.8 s ->
  5.7 s mean, p95 57.2 s -> 10.0 s): merged-once removes the
  sub-question multiplier, pool 30 -> 10 cuts candidates 3x. It is
  still ~22x the lexical arm's 255 ms — usable for an opt-in
  "best ranking" mode on this CPU, not an interactive default.
- **Pool 10 measured best, and that is probably partly luck.** MRR
  0.9945 / Chinese MRR 1.0000 / nDCG@5 0.9944 / abstention 0.9806
  at pool 10 vs MRR 0.9890 at pools 15 and 30 is one query
  (SegAnyPET comparison) sitting at rank 2 in every merged arm and
  the Chinese hallucination-survey query flipping with pool size
  through the evidence/retry path. On 91 answerable queries these
  are 1-2 query movements, not a pool-size law; pool 10 is the
  default because it is fastest *and* measured no worse, not
  because smaller pools are better in general.
- **The smaller model is not a free win.** bge-reranker-base at
  pool 15 matches m3-int8 pool 10 on latency (5.7 s) but not on
  MRR (0.9890), Chinese MRR (0.9688) or abstention (0.9417), and
  downloads ~1.04 GB fp32 vs 0.57 GB INT8. Kept available via
  `PAPERLENS_RERANK_MODEL`, not the default.
- **Verdict:** the cross-encoder stays opt-in
  (`--reranker cross-encoder`, now pool 10 / cap 2 / merged-once by
  default); the default remains hybrid-dense + lexical rerank.
  What changed is that the opt-in arm no longer trades comparison
  recall for its MRR gain, and its latency is seconds, not tens of
  seconds. A GPU or an INT8 smaller multilingual reranker would be
  the next latency step; neither is measured here.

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
   500+ papers, second annotator for agreement. (Dense embeddings,
   semantic gate, and a real local LLM run are done — see Phase 3.)
2. Vector index to cut dense latency; cross-encoder latency is down
   to ~5.7 s/query (merged-once, pool 10) — GPU or INT8 smaller
   multilingual reranker would be the next step (Phase 4).
3. Frontier-API LLM run when a key exists; NLI-based verifier
   evaluated against human labels, especially quote-free claims.
4. More should-abstain queries (the gate test set has only 7).
