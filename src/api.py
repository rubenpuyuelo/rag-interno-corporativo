import logging
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import requests
from chromadb.errors import ChromaError
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from langchain_chroma import Chroma
from pydantic import BaseModel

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
)

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("rag.api")

CHROMA_DIR = Path("chroma_db")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)

SYSTEM_PROMPT = """Eres un asistente interno de una empresa.
Responde SOLO usando el CONTEXTO proporcionado.

Reglas:
- Si la respuesta no está explícitamente en el contexto, responde exactamente: NO ENCONTRADO
- No uses conocimiento externo.
- Sé breve y claro.
- No inventes números, plazos o políticas.
"""


# ---------- Modelos de entrada/salida (Pydantic) ----------
class AskRequest(BaseModel):
    question: str


class Citation(BaseModel):
    id: int
    source: str
    page: str
    score: float


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]


# ---------- Utilidades ----------
def pretty(doc) -> tuple[str, str, str]:
    src = doc.metadata.get("source", "unknown")
    page = doc.metadata.get("page", None)
    page_str = f"p.{page + 1}" if isinstance(page, int) else "p.?"
    text = " ".join(doc.page_content.strip().split())
    return src, page_str, text


def build_context(candidates: list[FusedCandidate]) -> tuple[str, list[Citation]]:
    blocks = []
    cites = []
    for idx, cand in enumerate(candidates, start=1):
        src, page_str, text = pretty(cand.doc)
        score_val = cand.dense_score if cand.dense_score is not None else cand.rrf_score
        blocks.append(f"[{idx}] ({src} {page_str}) {text}")
        cites.append(Citation(id=idx, source=src, page=page_str, score=float(score_val)))
    return "\n\n".join(blocks), cites


def extractive_answer_from_doc(doc) -> str:
    """Respuesta extractiva sin LLM: devuelve el texto limpio del fragmento principal."""
    _, _, text = pretty(doc)
    return text.strip()


def get_ollama_url() -> str:
    return os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")


def ollama_chat(
    model: str,
    user_message: str,
    system_prompt: str = SYSTEM_PROMPT,
    temperature: float | None = None,
) -> str:
    """Llama a Ollama vía POST /api/chat con roles system/user y temperatura determinista."""
    url = f"{get_ollama_url()}/api/chat"
    temp = (
        float(os.getenv("OLLAMA_TEMPERATURE", "0.0"))
        if temperature is None
        else float(temperature)
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        "stream": False,
        "options": {"temperature": temp},
    }
    try:
        resp = requests.post(url, json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()
    except requests.Timeout as exc:
        logger.error("Timeout consultando Ollama (%s): %s", url, exc)
        raise HTTPException(
            status_code=504,
            detail="Tiempo de espera agotado al consultar el servicio LLM.",
        ) from exc
    except requests.RequestException as exc:
        logger.error("Error HTTP consultando Ollama (%s): %s", url, exc)
        raise HTTPException(
            status_code=502,
            detail="Error de comunicación con el servicio LLM.",
        ) from exc
    except ValueError as exc:
        logger.error("Respuesta JSON inválida desde Ollama: %s", exc)
        raise HTTPException(
            status_code=502,
            detail="Respuesta inválida del servicio LLM.",
        ) from exc

    message = data.get("message")
    if isinstance(message, dict):
        return str(message.get("content", "")).strip()
    return str(data.get("response", "")).strip()


def is_chroma_empty(chroma_dir: Path) -> bool:
    """Verifica si el directorio del índice no existe o está vacío."""
    if not chroma_dir.exists():
        return True
    return not any(chroma_dir.iterdir()) or not (chroma_dir / "chroma.sqlite3").exists()


def check_ollama_model_ready(model: str) -> tuple[bool, str]:
    """Comprueba vía GET /api/tags que Ollama responde y tiene el modelo descargado."""
    url = f"{get_ollama_url()}/api/tags"
    try:
        resp = requests.get(url, timeout=5)
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as exc:
        logger.warning("Ollama no disponible en /api/tags: %s", exc)
        return False, "ollama_unreachable"
    except ValueError as exc:
        logger.warning("Respuesta JSON inválida en /api/tags: %s", exc)
        return False, "ollama_invalid_response"

    models = {
        m.get("name", "")
        for m in data.get("models", [])
        if isinstance(m, dict)
    }
    normalized = model if ":" in model else f"{model}:latest"
    if model in models or normalized in models:
        return True, "ok"

    logger.warning("Modelo '%s' no encontrado en Ollama. Disponibles: %s", model, sorted(models))
    return False, f"model_not_found:{model}"


# ---------- Inicialización (se hace 1 vez al arrancar) ----------
USE_LLM = os.getenv("USE_LLM", "true").lower() in ("1", "true", "yes", "y")
ABS_THRESH = float(os.getenv("RELEVANCE_THRESHOLD", str(DEFAULT_RELEVANCE_THRESHOLD)))
TOP_K = int(os.getenv("TOP_K", "4"))
REL_DELTA = float(os.getenv("RELATIVE_DELTA", str(DEFAULT_RELATIVE_DELTA)))
RETRIEVAL_CANDIDATES = int(os.getenv("RETRIEVAL_CANDIDATES", str(DEFAULT_RETRIEVAL_CANDIDATES)))
RRF_K = int(os.getenv("RRF_K", str(DEFAULT_RRF_K)))
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "phi3:mini")

if is_chroma_empty(CHROMA_DIR):
    logger.info("Índice Chroma vacío o inexistente en %s. Ejecutando auto-indexación...", CHROMA_DIR)
    subprocess.check_call([sys.executable, "src/build_index.py"])

_embeddings = build_embeddings(EMBEDDING_MODEL)
_db = Chroma(
    persist_directory=str(CHROMA_DIR),
    embedding_function=_embeddings,
    collection_name=COLLECTION_NAME,
    collection_metadata=CHROMA_COLLECTION_METADATA,
)
_retriever = HybridRetriever(
    db=_db,
    rrf_k=RRF_K,
    retrieval_candidates=RETRIEVAL_CANDIDATES,
)
logger.info(
    "API inicializada (USE_LLM=%s, EMBEDDING_MODEL=%s, OLLAMA_MODEL=%s, TOP_K=%d)",
    USE_LLM,
    EMBEDDING_MODEL,
    OLLAMA_MODEL,
    TOP_K,
)

# ---------- FastAPI ----------
app = FastAPI(title="RAG Interno Corporativo", version="0.2.0")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    # 1) Validar ChromaDB y que existan documentos indexados (sin ejecutar inferencia)
    try:
        sample = _db.get(limit=1)
        if not sample.get("ids"):
            return {"ready": False, "reason": "chroma_empty"}
    except (ChromaError, sqlite3.Error, OSError, RuntimeError, ValueError) as exc:
        logger.error("Fallo validando ChromaDB en /ready: %s", exc)
        return {"ready": False, "reason": "chroma_unavailable"}

    # 2) Validar disponibilidad de Ollama y del modelo vía /api/tags (sin inferencia)
    if USE_LLM:
        ok, reason = check_ollama_model_ready(OLLAMA_MODEL)
        if not ok:
            return {"ready": False, "reason": reason}

    return {"ready": True}


@app.post("/preguntar", response_model=AskResponse)
def preguntar(payload: AskRequest):
    q = payload.question.strip()
    if not q:
        return AskResponse(answer="NO ENCONTRADO", citations=[])

    min_top1 = float(os.getenv("MIN_TOP1_SCORE", str(DEFAULT_MIN_TOP1_SCORE)))
    retrieval = _retriever.retrieve(
        query=q,
        top_k=TOP_K,
        min_top1_score=min_top1,
        relevance_threshold=ABS_THRESH,
        relative_delta=REL_DELTA,
    )

    if retrieval.abstained or not retrieval.chunks:
        logger.info(
            "Pregunta descartada por score denso insuficiente (max_dense=%.3f < %.3f)",
            retrieval.max_dense_score,
            min_top1,
        )
        return AskResponse(answer="NO ENCONTRADO", citations=[])

    context, cites = build_context(retrieval.chunks)

    # Modo extractivo (Cloud ligero / sin LLM)
    if not USE_LLM:
        answer = extractive_answer_from_doc(retrieval.chunks[0].doc)
        return AskResponse(answer=answer, citations=cites)

    # Modo generativo local con Ollama (/api/chat)
    user_message = f"PREGUNTA:\n{q}\n\nCONTEXTO:\n{context}\n\nRespuesta:"
    answer = ollama_chat(OLLAMA_MODEL, user_message=user_message, system_prompt=SYSTEM_PROMPT).strip()

    if answer.startswith("NO ENCONTRADO"):
        return AskResponse(answer="NO ENCONTRADO", citations=[])

    return AskResponse(answer=answer, citations=cites)
