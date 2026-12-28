import re
import unicodedata
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi

DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
COLLECTION_NAME = "novaworks_docs"
CHROMA_COLLECTION_METADATA = {"hnsw:space": "cosine"}

DEFAULT_RRF_K = 60
DEFAULT_RETRIEVAL_CANDIDATES = 12
DEFAULT_MIN_TOP1_SCORE = 0.85
DEFAULT_RELEVANCE_THRESHOLD = 0.82
DEFAULT_RELATIVE_DELTA = 0.05

# Stopwords breves en español para evitar ruido en BM25 sin perder códigos ni números
_SPANISH_STOPWORDS = frozenset(
    {
        "a",
        "al",
        "algo",
        "ante",
        "como",
        "con",
        "cual",
        "cuando",
        "cuanto",
        "cuantos",
        "cuantas",
        "de",
        "del",
        "desde",
        "donde",
        "el",
        "ella",
        "en",
        "entre",
        "es",
        "esa",
        "ese",
        "eso",
        "esta",
        "este",
        "esto",
        "hay",
        "la",
        "las",
        "le",
        "les",
        "lo",
        "los",
        "me",
        "mi",
        "mis",
        "mas",
        "o",
        "para",
        "pero",
        "por",
        "que",
        "quien",
        "se",
        "si",
        "sin",
        "sobre",
        "su",
        "sus",
        "te",
        "un",
        "una",
        "unas",
        "uno",
        "unos",
        "y",
    }
)

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def normalize_text(text: str) -> str:
    """Normaliza a minúsculas y elimina acentos/diacríticos."""
    nfkd = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def tokenize_for_bm25(text: str) -> list[str]:
    """
    Tokenizador para español y códigos corporativos.
    Normaliza minúsculas/acentos y preserva códigos con guiones y números
    (ej. SLA-P1 -> sla-p1, PRL-04 -> prl-04, ISO-27001 -> iso-27001).
    """
    normalized = normalize_text(text)
    tokens = _TOKEN_PATTERN.findall(normalized)
    return [tok for tok in tokens if tok not in _SPANISH_STOPWORDS and (len(tok) > 1 or tok.isdigit())]


class E5Embeddings(Embeddings):
    """
    Wrapper ligero sobre HuggingFaceEmbeddings que antepone 'passage: ' en
    embed_documents y 'query: ' en embed_query sin mutar el page_content en Chroma.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        base_embeddings: Embeddings | None = None,
    ) -> None:
        self.model_name = model_name
        self._base = base_embeddings or HuggingFaceEmbeddings(
            model_name=model_name,
            encode_kwargs={"normalize_embeddings": True},
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prefixed = [t if t.startswith("passage: ") else f"passage: {t}" for t in texts]
        return self._base.embed_documents(prefixed)

    def embed_query(self, text: str) -> list[float]:
        prefixed = text if text.startswith("query: ") else f"query: {text}"
        return self._base.embed_query(prefixed)


def build_embeddings(model_name: str = DEFAULT_EMBEDDING_MODEL) -> Embeddings:
    """Devuelve E5Embeddings para modelos familia E5 o HuggingFaceEmbeddings estándar."""
    if "e5" in model_name.lower():
        return E5Embeddings(model_name=model_name)
    return HuggingFaceEmbeddings(
        model_name=model_name,
        encode_kwargs={"normalize_embeddings": True},
    )


def doc_key(doc: Document) -> tuple[str, int | None, str]:
    """Clave estable para cruzar resultados densos de Chroma con el índice BM25."""
    return (
        str(doc.metadata.get("source", "unknown")),
        doc.metadata.get("page", None),
        doc.page_content,
    )


@dataclass
class FusedCandidate:
    doc: Document
    rrf_score: float
    dense_score: float | None
    bm25_score: float


@dataclass
class RetrievalResult:
    chunks: list[FusedCandidate]
    raw_fused: list[FusedCandidate]
    max_dense_score: float
    abstained: bool


def reciprocal_rank_fusion(
    dense_results: list[tuple[Document, float]],
    bm25_results: list[tuple[Document, float]],
    rrf_k: int = DEFAULT_RRF_K,
) -> list[FusedCandidate]:
    """Fusiona rankings denso y BM25 mediante Reciprocal Rank Fusion (k=60)."""
    fused: dict[tuple[str, int | None, str], FusedCandidate] = {}

    for rank, (doc, score) in enumerate(dense_results, start=1):
        key = doc_key(doc)
        dense_val = float(score) if score is not None else 0.0
        entry = fused.get(key)
        if entry is None:
            fused[key] = FusedCandidate(
                doc=doc,
                rrf_score=1.0 / (rrf_k + rank),
                dense_score=dense_val,
                bm25_score=0.0,
            )
        else:
            entry.rrf_score += 1.0 / (rrf_k + rank)
            entry.dense_score = max(entry.dense_score or dense_val, dense_val)

    for rank, (doc, score) in enumerate(bm25_results, start=1):
        if score <= 0:
            continue
        key = doc_key(doc)
        bm25_val = float(score)
        entry = fused.get(key)
        if entry is None:
            fused[key] = FusedCandidate(
                doc=doc,
                rrf_score=1.0 / (rrf_k + rank),
                dense_score=None,
                bm25_score=bm25_val,
            )
        else:
            entry.rrf_score += 1.0 / (rrf_k + rank)
            entry.bm25_score = max(entry.bm25_score, bm25_val)

    return sorted(
        fused.values(),
        key=lambda c: (c.rrf_score, c.dense_score or 0.0, c.bm25_score),
        reverse=True,
    )


def filter_multidoc_candidates(
    fused: list[FusedCandidate],
    max_dense_score: float,
    top_k: int = 4,
    relevance_threshold: float = DEFAULT_RELEVANCE_THRESHOLD,
    relative_delta: float = DEFAULT_RELATIVE_DELTA,
) -> list[FusedCandidate]:
    """
    Filtra candidatos fusionados permitiendo múltiples documentos fuente (soporte multi_doc).
    Mantiene hasta top_k chunks relevantes por similitud densa y/o coincidencia léxica BM25.
    """
    if not fused:
        return []

    rel_floor = max_dense_score - relative_delta
    selected: list[FusedCandidate] = []

    for cand in fused:
        dense_ok = (
            cand.dense_score is not None
            and cand.dense_score >= relevance_threshold
            and cand.dense_score >= rel_floor
        )
        bm25_ok = cand.bm25_score > 0 and (
            cand.dense_score is None or cand.dense_score >= relevance_threshold
        )
        if dense_ok or bm25_ok:
            selected.append(cand)
        if len(selected) >= top_k:
            break

    if not selected:
        selected = [fused[0]]

    return selected


class HybridRetriever:
    """Retriever híbrido: Chroma (coseno denso) + BM25Okapi en memoria + RRF (k=60)."""

    def __init__(
        self,
        db,
        rrf_k: int = DEFAULT_RRF_K,
        retrieval_candidates: int = DEFAULT_RETRIEVAL_CANDIDATES,
    ) -> None:
        self._db = db
        self.rrf_k = rrf_k
        self.retrieval_candidates = retrieval_candidates
        self._docs: list[Document] = []
        self._bm25: BM25Okapi | None = None
        self.refresh_bm25()

    def refresh_bm25(self) -> int:
        """Construye el índice BM25Okapi en memoria a partir de los chunks ya en Chroma."""
        stored = self._db.get(include=["documents", "metadatas"])
        raw_docs = stored.get("documents") or []
        raw_metas = stored.get("metadatas") or [{} for _ in raw_docs]

        self._docs = [
            Document(page_content=text, metadata=meta or {})
            for text, meta in zip(raw_docs, raw_metas, strict=False)
            if isinstance(text, str) and text.strip()
        ]
        if self._docs:
            tokenized_corpus = [tokenize_for_bm25(doc.page_content) for doc in self._docs]
            self._bm25 = BM25Okapi(tokenized_corpus)
        else:
            self._bm25 = None
        return len(self._docs)

    def _bm25_search(self, query: str, k: int) -> list[tuple[Document, float]]:
        if self._bm25 is None or not self._docs:
            return []
        q_tokens = tokenize_for_bm25(query)
        if not q_tokens:
            return []
        scores = self._bm25.get_scores(q_tokens)
        scored = [
            (self._docs[idx], float(score))
            for idx, score in enumerate(scores)
            if score > 0
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:k]

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        min_top1_score: float = DEFAULT_MIN_TOP1_SCORE,
        relevance_threshold: float = DEFAULT_RELEVANCE_THRESHOLD,
        relative_delta: float = DEFAULT_RELATIVE_DELTA,
    ) -> RetrievalResult:
        dense_results = self._db.similarity_search_with_relevance_scores(
            query,
            k=self.retrieval_candidates,
        )
        if not dense_results:
            return RetrievalResult(chunks=[], raw_fused=[], max_dense_score=0.0, abstained=True)

        max_dense_score = max(
            (float(score) for _, score in dense_results if score is not None),
            default=0.0,
        )

        bm25_results = self._bm25_search(query, k=self.retrieval_candidates)
        raw_fused = reciprocal_rank_fusion(dense_results, bm25_results, rrf_k=self.rrf_k)

        # Guardrail de abstención: siempre sobre el score coseno denso máximo (nunca RRF crudo)
        if max_dense_score < min_top1_score:
            return RetrievalResult(
                chunks=[],
                raw_fused=raw_fused,
                max_dense_score=max_dense_score,
                abstained=True,
            )

        selected = filter_multidoc_candidates(
            fused=raw_fused,
            max_dense_score=max_dense_score,
            top_k=top_k,
            relevance_threshold=relevance_threshold,
            relative_delta=relative_delta,
        )
        return RetrievalResult(
            chunks=selected,
            raw_fused=raw_fused,
            max_dense_score=max_dense_score,
            abstained=len(selected) == 0,
        )
