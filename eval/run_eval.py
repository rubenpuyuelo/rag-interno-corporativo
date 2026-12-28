import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import requests
from langchain_chroma import Chroma

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.retrieval import (
    CHROMA_COLLECTION_METADATA,
    COLLECTION_NAME,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_MIN_TOP1_SCORE,
    DEFAULT_RELATIVE_DELTA,
    DEFAULT_RELEVANCE_THRESHOLD,
    DEFAULT_RETRIEVAL_CANDIDATES,
    DEFAULT_RRF_K,
    FusedCandidate,
    HybridRetriever,
    build_embeddings,
    normalize_text,
)

CHROMA_DIR = Path("chroma_db")

SYSTEM_PROMPT = """Eres un asistente interno de una empresa.
Responde SOLO usando el CONTEXTO proporcionado.

Reglas:
- Si la respuesta no está explícitamente en el contexto, responde exactamente: NO ENCONTRADO
- No uses conocimiento externo.
- Sé breve y claro.
- No inventes números, plazos o políticas.
"""


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1 - frac) + ordered[hi] * frac


def call_ollama_chat(
    model: str,
    ollama_url: str,
    question: str,
    candidates: list[FusedCandidate],
    temperature: float = 0.0,
) -> str:
    blocks = []
    for idx, cand in enumerate(candidates, start=1):
        src = cand.doc.metadata.get("source", "unknown")
        page = cand.doc.metadata.get("page", None)
        page_str = f"p.{page + 1}" if isinstance(page, int) else "p.?"
        text = " ".join(cand.doc.page_content.strip().split())
        blocks.append(f"[{idx}] ({src} {page_str}) {text}")
    context = "\n\n".join(blocks)
    user_message = f"PREGUNTA:\n{question}\n\nCONTEXTO:\n{context}\n\nRespuesta:"
    resp = requests.post(
        f"{ollama_url.rstrip('/')}/api/chat",
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            "stream": False,
            "options": {"temperature": temperature},
        },
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()
    message = data.get("message")
    if isinstance(message, dict):
        return str(message.get("content", "")).strip()
    return str(data.get("response", "")).strip()


def evaluate(
    dataset_path: Path,
    output_path: Path,
    with_llm: bool,
    embedding_model: str,
    top_k: int,
    min_top1_score: float,
    relevance_threshold: float,
    relative_delta: float,
    retrieval_candidates: int,
    rrf_k: int,
) -> dict:
    ollama_model = os.getenv("OLLAMA_MODEL", "phi3:mini")
    ollama_url = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
    ollama_temp = float(os.getenv("OLLAMA_TEMPERATURE", "0.0"))

    if not CHROMA_DIR.exists() or not (CHROMA_DIR / "chroma.sqlite3").exists():
        raise SystemExit("No existe chroma_db indexado. Ejecuta: python src/build_index.py")

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))

    embeddings = build_embeddings(embedding_model)
    db = Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
        collection_metadata=CHROMA_COLLECTION_METADATA,
    )
    retriever = HybridRetriever(
        db=db,
        rrf_k=rrf_k,
        retrieval_candidates=retrieval_candidates,
    )
    total_chunks = len(db.get().get("ids", []))

    case_results = []
    latencies_ms: list[float] = []

    for item in dataset:
        q = item["question"]
        expected_sources = item["expected_sources"]
        expected_keywords = item["expected_keywords"]
        should_abstain = item["should_abstain"]

        t0 = time.perf_counter()
        result = retriever.retrieve(
            query=q,
            top_k=top_k,
            min_top1_score=min_top1_score,
            relevance_threshold=relevance_threshold,
            relative_delta=relative_delta,
        )

        abstained = result.abstained
        good = result.chunks
        llm_answer = None

        if with_llm:
            if abstained:
                llm_answer = "NO ENCONTRADO"
            else:
                llm_answer = call_ollama_chat(
                    ollama_model,
                    ollama_url,
                    q,
                    good,
                    temperature=ollama_temp,
                )
                if llm_answer.startswith("NO ENCONTRADO"):
                    abstained = True
                    good = []

        latency_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(latency_ms)

        raw_sources = [c.doc.metadata.get("source", "unknown") for c in result.raw_fused[:top_k]]
        final_sources = [c.doc.metadata.get("source", "unknown") for c in good]
        top1_score_val = float(result.max_dense_score)

        recall_raw = None
        recall_final = None
        rr_final = None
        keyword_hit_rate = None
        multi_doc_full_raw = None
        multi_doc_full_final = None

        if not should_abstain and expected_sources:
            exp_set = set(expected_sources)
            recall_raw = len(exp_set.intersection(raw_sources)) / len(exp_set)
            recall_final = len(exp_set.intersection(final_sources)) / len(exp_set)

            rr_final = 0.0
            for rank, src in enumerate(final_sources, start=1):
                if src in exp_set:
                    rr_final = 1.0 / rank
                    break

            joined_ctx = normalize_text(" ".join(c.doc.page_content for c in good))
            if expected_keywords:
                hits = sum(1 for kw in expected_keywords if normalize_text(kw) in joined_ctx)
                keyword_hit_rate = hits / len(expected_keywords)
            else:
                keyword_hit_rate = 1.0

            if item["category"] == "multi_doc":
                multi_doc_full_raw = exp_set.issubset(set(raw_sources))
                multi_doc_full_final = exp_set.issubset(set(final_sources))

        case_results.append(
            {
                "id": item["id"],
                "category": item["category"],
                "question": q,
                "should_abstain": should_abstain,
                "abstained": abstained,
                "top1_score": round(top1_score_val, 4),
                "expected_sources": expected_sources,
                "raw_sources": raw_sources,
                "final_sources": final_sources,
                "recall_raw_at_k": recall_raw,
                "recall_final_at_k": recall_final,
                "rr_final": rr_final,
                "keyword_hit_rate": keyword_hit_rate,
                "multi_doc_full_raw": multi_doc_full_raw,
                "multi_doc_full_final": multi_doc_full_final,
                "latency_ms": round(latency_ms, 2),
                "llm_answer": llm_answer,
            }
        )

    in_domain = [c for c in case_results if not c["should_abstain"]]
    ood = [c for c in case_results if c["should_abstain"]]
    multi = [c for c in case_results if c["category"] == "multi_doc"]

    def avg(vals: list[float]) -> float:
        return round(statistics.mean(vals), 4) if vals else 0.0

    in_domain_scores = [c["top1_score"] for c in in_domain]
    ood_scores = [c["top1_score"] for c in ood]

    summary = {
        "config": {
            "pipeline": "hybrid_e5_bm25_rrf",
            "embedding_model": embedding_model,
            "space": "cosine",
            "top_k": top_k,
            "retrieval_candidates": retrieval_candidates,
            "rrf_k": rrf_k,
            "min_top1_score": min_top1_score,
            "relevance_threshold": relevance_threshold,
            "relative_delta": relative_delta,
            "with_llm": with_llm,
            "total_chunks_indexed": total_chunks,
            "total_cases": len(case_results),
        },
        "metrics": {
            "recall_at_k_raw": avg([c["recall_raw_at_k"] for c in in_domain]),
            "recall_at_k_final": avg([c["recall_final_at_k"] for c in in_domain]),
            "mrr_final": avg([c["rr_final"] for c in in_domain]),
            "keyword_hit_rate": avg([c["keyword_hit_rate"] for c in in_domain]),
            "ood_abstention_precision": avg([1.0 if c["abstained"] else 0.0 for c in ood]),
            "in_domain_false_abstention_rate": avg([1.0 if c["abstained"] else 0.0 for c in in_domain]),
            "multi_doc_coverage_raw": avg([1.0 if c["multi_doc_full_raw"] else 0.0 for c in multi]),
            "multi_doc_coverage_final": avg([1.0 if c["multi_doc_full_final"] else 0.0 for c in multi]),
            "in_domain_top1_min": round(min(in_domain_scores), 4) if in_domain_scores else 0.0,
            "in_domain_top1_avg": avg(in_domain_scores),
            "ood_top1_max": round(max(ood_scores), 4) if ood_scores else 0.0,
            "ood_top1_avg": avg(ood_scores),
            "score_margin_avg": round(avg(in_domain_scores) - avg(ood_scores), 4),
            "latency_p50_ms": round(percentile(latencies_ms, 50), 2),
            "latency_p95_ms": round(percentile(latencies_ms, 95), 2),
        },
        "by_category": {},
        "cases": case_results,
    }

    categories = ["direct_es", "acronym_exact", "multi_doc", "out_of_domain"]
    for cat in categories:
        subset = [c for c in case_results if c["category"] == cat]
        if not subset:
            continue
        if cat == "out_of_domain":
            summary["by_category"][cat] = {
                "count": len(subset),
                "abstention_accuracy": avg([1.0 if c["abstained"] else 0.0 for c in subset]),
                "avg_top1_score": avg([c["top1_score"] for c in subset]),
            }
        else:
            summary["by_category"][cat] = {
                "count": len(subset),
                "recall_at_k_raw": avg([c["recall_raw_at_k"] for c in subset]),
                "recall_at_k_final": avg([c["recall_final_at_k"] for c in subset]),
                "mrr_final": avg([c["rr_final"] for c in subset]),
                "keyword_hit_rate": avg([c["keyword_hit_rate"] for c in subset]),
                "false_abstention_rate": avg([1.0 if c["abstained"] else 0.0 for c in subset]),
                "avg_top1_score": avg([c["top1_score"] for c in subset]),
            }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def print_markdown_report(summary: dict) -> None:
    cfg = summary["config"]
    m = summary["metrics"]
    print(
        f"\n### Evaluación RAG v2 — Híbrido ({cfg['embedding_model']} + BM25 + RRF, "
        f"chunks={cfg['total_chunks_indexed']}, top_k={cfg['top_k']})\n"
    )
    print("| Métrica | Valor |")
    print("| :--- | ---: |")
    print(f"| Recall@{cfg['top_k']} (final post-guardrails) | {m['recall_at_k_final'] * 100:.1f}% |")
    print(f"| Recall@{cfg['top_k']} (raw Top-{cfg['top_k']} RRF) | {m['recall_at_k_raw'] * 100:.1f}% |")
    print(f"| MRR (final) | {m['mrr_final']:.3f} |")
    print(f"| Keyword Hit Rate (contexto final) | {m['keyword_hit_rate'] * 100:.1f}% |")
    print(f"| Precisión abstención (`out_of_domain`) | {m['ood_abstention_precision'] * 100:.1f}% |")
    print(f"| Falsas abstenciones (`in_domain`) | {m['in_domain_false_abstention_rate'] * 100:.1f}% |")
    print(f"| Cobertura `multi_doc` (final post-guardrails) | {m['multi_doc_coverage_final'] * 100:.1f}% |")
    print(f"| Cobertura `multi_doc` (raw Top-{cfg['top_k']} RRF) | {m['multi_doc_coverage_raw'] * 100:.1f}% |")
    print(
        f"| Separación scores (in_domain avg vs ood avg) | "
        f"{m['in_domain_top1_avg']:.3f} vs {m['ood_top1_avg']:.3f} (Δ=+{m['score_margin_avg']:.3f}) |"
    )
    print(f"| Latencia p50 / p95 | {m['latency_p50_ms']:.1f} ms / {m['latency_p95_ms']:.1f} ms |")

    print("\n#### Desglose por categoría\n")
    print("| Categoría | Casos | Recall@K final | Recall@K raw | MRR | Kw Hit | Abstención | Top1 medio |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for cat, stats in summary["by_category"].items():
        if cat == "out_of_domain":
            print(
                f"| `{cat}` | {stats['count']} | - | - | - | - | "
                f"{stats['abstention_accuracy'] * 100:.1f}% (ok) | {stats['avg_top1_score']:.3f} |"
            )
        else:
            print(
                f"| `{cat}` | {stats['count']} | {stats['recall_at_k_final'] * 100:.1f}% | "
                f"{stats['recall_at_k_raw'] * 100:.1f}% | {stats['mrr_final']:.3f} | "
                f"{stats['keyword_hit_rate'] * 100:.1f}% | {stats['false_abstention_rate'] * 100:.1f}% (falsa) | "
                f"{stats['avg_top1_score']:.3f} |"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluación offline del pipeline RAG híbrido.")
    parser.add_argument("--dataset", type=Path, default=Path("eval/golden_dataset.json"))
    parser.add_argument("--output", type=Path, default=Path("eval/results_v2.json"))
    parser.add_argument("--with-llm", action="store_true", help="Evalúa también generación con Ollama.")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--min-top1-score", type=float, default=DEFAULT_MIN_TOP1_SCORE)
    parser.add_argument("--relevance-threshold", type=float, default=DEFAULT_RELEVANCE_THRESHOLD)
    parser.add_argument("--relative-delta", type=float, default=DEFAULT_RELATIVE_DELTA)
    parser.add_argument("--retrieval-candidates", type=int, default=DEFAULT_RETRIEVAL_CANDIDATES)
    parser.add_argument("--rrf-k", type=int, default=DEFAULT_RRF_K)
    args = parser.parse_args()

    summary = evaluate(
        dataset_path=args.dataset,
        output_path=args.output,
        with_llm=args.with_llm,
        embedding_model=args.embedding_model,
        top_k=args.top_k,
        min_top1_score=args.min_top1_score,
        relevance_threshold=args.relevance_threshold,
        relative_delta=args.relative_delta,
        retrieval_candidates=args.retrieval_candidates,
        rrf_k=args.rrf_k,
    )
    print_markdown_report(summary)
    print(f"\nGuardado en: {args.output}")


if __name__ == "__main__":
    main()
