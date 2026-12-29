"""Command-line interface: ingest / ask / compare / papers / eval / serve."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .agent import PaperAgent
from .evaluate import load_queries, run_benchmark
from .index import DENSE_MODES, RETRIEVER_MODES
from .ingest import ingest_corpus, load_index, save_index
from .llm import provider_from_env
from .reading import build_card, compare_papers, list_documents

DEFAULT_CORPUS = "data/sample"
DEFAULT_INDEX = ".paperlens/index.json"
DEFAULT_QUERIES = "data/eval_queries.json"


def _load_chunks(args: argparse.Namespace):
    index_path = Path(getattr(args, "index", DEFAULT_INDEX))
    if getattr(args, "corpus", None):
        return ingest_corpus(args.corpus)
    if index_path.is_file():
        return load_index(index_path)
    return ingest_corpus(DEFAULT_CORPUS)


def _agent(args: argparse.Namespace) -> PaperAgent:
    mode = getattr(args, "retriever", "hybrid-rerank")
    embedding_provider = None
    if mode in DENSE_MODES:
        from .embeddings import embedding_provider_from_env

        embedding_provider = embedding_provider_from_env(
            getattr(args, "embed_provider", None),
            getattr(args, "embed_model", None),
        )
    from .rerank import reranker_from_env

    return PaperAgent(
        _load_chunks(args),
        llm=provider_from_env(),
        retriever_mode=mode,
        embedding_provider=embedding_provider,
        reranker=reranker_from_env(
            getattr(args, "reranker", None), getattr(args, "rerank_model", None)
        ),
        semantic_threshold=getattr(args, "semantic_threshold", None),
        gate_rule=getattr(args, "gate_rule", "lexical"),
    )


def cmd_ingest(args: argparse.Namespace) -> int:
    chunks = ingest_corpus(args.corpus)
    save_index(chunks, args.index)
    docs = list_documents(chunks)
    print(f"Indexed {len(chunks)} chunks from {len(docs)} document(s) -> {args.index}")
    for doc in docs:
        print(f"  {doc['doc_id']}: {doc['title']} ({doc['chunks']} chunks, "
              f"sections: {', '.join(doc['sections'])})")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    answer = _agent(args).ask(args.query, top_k=args.top_k)
    if args.json:
        print(answer.to_json(indent=2))
        return 0
    print(f"Intent: {answer.intent} | mode: {answer.mode} | "
          f"retrieval rounds: {answer.retrieval_rounds} | {answer.latency_ms:.1f} ms")
    print(answer.text)
    if answer.verification:
        report = answer.verification
        print(f"\nCitation coverage: {report.citation_coverage:.2f} "
              f"({report.supported_claims}/{report.total_claims} claims supported)")
        for claim in report.unsupported:
            print(f"  unsupported (dropped): {claim}")
    return 0


def cmd_papers(args: argparse.Namespace) -> int:
    chunks = _load_chunks(args)
    for doc in list_documents(chunks):
        print(f"{doc['doc_id']}\t{doc['title']}\t{doc['chunks']} chunks")
    return 0


def cmd_card(args: argparse.Namespace) -> int:
    card = build_card(args.doc_id, _load_chunks(args))
    print(json.dumps(card.to_dict(), ensure_ascii=False, indent=2))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    print(compare_papers(args.doc_ids, _load_chunks(args)))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    agent = _agent(args)
    results = run_benchmark(agent, load_queries(args.queries), k=args.k)
    print(json.dumps({k: v for k, v in results.items() if k != "per_query"},
                     ensure_ascii=False, indent=2))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Wrote {out}", file=sys.stderr)
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn

        from .api import create_app
    except ImportError:
        print("API extras not installed. Run: pip install 'paperlens-agent[api]'",
              file=sys.stderr)
        return 1
    uvicorn.run(create_app(_load_chunks(args)), host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="paperlens",
        description="PaperLens Agent -- evidence-grounded research paper assistant",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def corpus_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--corpus", default=None,
                       help=f"Corpus directory (default: saved index or {DEFAULT_CORPUS})")
        p.add_argument("--index", default=DEFAULT_INDEX, help="Saved index JSON path")

    p = sub.add_parser("ingest", help="Ingest a corpus directory into an index file")
    p.add_argument("--corpus", default=DEFAULT_CORPUS)
    p.add_argument("--index", default=DEFAULT_INDEX)
    p.set_defaults(func=cmd_ingest)

    def retriever_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--retriever", choices=RETRIEVER_MODES, default="hybrid-rerank",
                       help="Retriever ablation arm (default: hybrid-rerank)")
        p.add_argument("--embed-provider", default=None,
                       choices=["fastembed", "openai", "hashing"],
                       help="Dense embedding backend (default: env or fastembed)")
        p.add_argument("--embed-model", default=None,
                       help="Embedding model name (default: multilingual MiniLM)")
        p.add_argument("--reranker", default=None,
                       choices=["lexical", "cross-encoder"],
                       help="Rerank backend (default: env or lexical for "
                            "*-rerank modes; cross-encoder needs [dense] extra)")
        p.add_argument("--rerank-model", default=None,
                       help="Cross-encoder model name "
                            "(default: BAAI/bge-reranker-v2-m3-int8)")
        p.add_argument("--gate-rule", default="lexical",
                       choices=["lexical", "semantic", "and", "or", "combined"],
                       help="Abstention gate rule (default: lexical)")
        p.add_argument("--semantic-threshold", type=float, default=None,
                       help="Dense top-1 similarity threshold for the gate")

    p = sub.add_parser("ask", help="Ask a question about the indexed papers")
    p.add_argument("query")
    p.add_argument("--top-k", type=int, default=6)
    p.add_argument("--json", action="store_true", help="Print the full structured answer")
    retriever_args(p)
    corpus_args(p)
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("papers", help="List indexed documents")
    corpus_args(p)
    p.set_defaults(func=cmd_papers)

    p = sub.add_parser("card", help="Structured reading card for one paper")
    p.add_argument("doc_id")
    corpus_args(p)
    p.set_defaults(func=cmd_card)

    p = sub.add_parser("compare", help="Markdown comparison table for 2+ papers")
    p.add_argument("doc_ids", nargs="+")
    corpus_args(p)
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("eval", help="Run the labeled evaluation benchmark")
    p.add_argument("--queries", default=DEFAULT_QUERIES)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--out", default=None, help="Write full results JSON here")
    retriever_args(p)
    corpus_args(p)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("serve", help="Serve the FastAPI app + web UI (needs [api] extra)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    corpus_args(p)
    p.set_defaults(func=cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
