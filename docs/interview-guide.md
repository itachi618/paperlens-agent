# Interview Guide — PaperLens Agent

Likely questions, with answer outlines tied to the actual code. Read the
referenced files before the interview; do not claim anything the code
does not do.

## 1. Why not just use LangChain / LlamaIndex?

- I wanted to understand and control the failure modes that matter for
  papers: section structure, citation grounding, abstention. Frameworks
  hide exactly those parts.
- The core is stdlib-only (`src/paperlens/`), so it runs offline, is easy
  to test, and every design decision is inspectable. Provider interfaces
  (`EmbeddingProvider`, `LLMProvider`, `Reranker` protocols) are where a
  framework or model would plug in.

## 2. Why hybrid retrieval? Why RRF instead of score weighting?

- Paper questions mix exact terms (model/dataset/metric names → BM25) and
  paraphrases (→ TF-IDF/dense). See `index.py`.
- BM25 scores, cosine similarities, and dense scores live on incomparable
  scales; weighted sums need calibration per corpus. RRF fuses *ranks*
  (`1/(k+rank)`), so adding a retriever does not require re-tuning
  weights. Trade-off: RRF discards score magnitude information.

## 3. How does citation verification work? Is lexical overlap enough?

- Answers are structured claims, each citing chunk IDs (`models.Claim`).
  The verifier (`verify.py`) checks quoted spans verbatim and lexical
  support (content-token overlap ≥ 0.35); unsupported claims are dropped
  and reported, never silently kept.
- Honest limitation: lexical overlap is a proxy, not entailment. A claim
  can share vocabulary yet invert meaning. Production upgrade: an NLI
  model or LLM-as-judge, evaluated against human labels. The interface
  (`verify_claims`) is where that swaps in.

## 4. How do you prevent hallucination?

Three layers (`agent.py`): (1) evidence-strength gate — query-term
coverage in top chunks must clear a threshold; (2) iterative retrieval —
weak evidence triggers synonym/cross-lingual query expansion and a second
round; (3) abstention + post-generation citation verification. The agent
would rather say "not in the indexed papers" than guess.

## 5. Why section-aware chunking instead of fixed-size windows?

- Paper questions are section-scoped ("what are the limitations?"), and
  citations should point at *where* in the paper evidence lives.
  `ingest.py` detects English/Chinese section headings, packs paragraphs
  within sections, and preserves section/page metadata on every chunk.
- Trade-off: heading detection is heuristic; malformed PDFs can mislabel
  sections. Mitigation: fall back to `body`, keep provenance anyway.

## 6. How did you evaluate it? Can I trust the numbers?

- Labeled queries with relevant doc IDs + should-abstain labels;
  Recall@k/MRR/nDCG for retrieval, citation coverage/precision for
  grounding, abstention accuracy, latency (`evaluate.py`,
  `docs/benchmark.md`).
- Real benchmark: 63 arXiv papers, 103 hand-labeled queries (16 Chinese,
  14 comparison, 12 should-abstain), retriever ablation in
  `docs/benchmark.md`. Be upfront about limits: single-annotator,
  document-level, non-exhaustive labels; recall at ceiling (1.00 all
  arms) so MRR/nDCG/abstention are the discriminating metrics; hybrid
  fusion did not beat a single lexical retriever at this scale, rerank
  did (MRR 0.958 -> 0.978); abstention accuracy 0.932 with false answers
  from incidental vocabulary. Citation coverage is 1.0 by construction
  in extractive mode.
- Good story: the real corpus exposed three bugs (rerank boost scale,
  unweighted evidence coverage, references-section pollution) — know
  the before/after numbers in `docs/benchmark.md`.

## 7. What happens with Chinese questions over English papers?

- Tokenizer emits CJK characters + bigrams (`tokenize.py`); second-round
  expansion maps domain terms （煤矿→coal mine, 分割→segmentation) so
  retrieval and the evidence gate work cross-lingually. Limitation: the
  synonym map is hand-built; a multilingual embedding model is the
  scalable answer, via the `EmbeddingProvider` interface.

## 8. How would you scale this to 100k papers?

- Replace in-memory indexes with a vector DB / search engine behind the
  same retriever interface; batch embedding; incremental ingestion;
  cache query embeddings; move verification to an NLI model with
  sampling. The agent loop and eval harness stay unchanged — that is the
  point of the interfaces.

## 9. What was the hardest bug / design decision?

Good honest candidates from this codebase:
- Comparison questions: one paper crowding out the other in top-k →
  per-document diversification cap (`_diversify_by_doc`).
- Chinese queries always abstaining because CJK tokens never appear in
  English chunks → score expansion synonyms separately in the evidence
  gate.
- FastAPI request models defined inside the factory function were not
  resolved → moved to module level (covered by `tests/test_api.py`).

## 10. What would you do next?

Real PDF corpus + larger labeled set; retriever ablations (BM25 vs
hybrid vs embeddings vs cross-encoder rerank); NLI-based verification;
table/figure extraction; user study with lab mates reading papers.
