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
from langchain_huggingface import HuggingFaceEmbeddings
from pydantic import BaseModel

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("rag.api")

CHROMA_DIR = Path("chroma_db")
COLLECTION_NAME = "novaworks_docs"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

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


def filter_same_source_as_top1(results, abs_thresh: float, rel_delta: float) -> list:
    if not results:
        return []
    top_doc, top_score = results[0]
    if top_score is None or top_score < abs_thresh:
        return []
    top_source = top_doc.metadata.get("source", "unknown")
    rel_thresh = top_score - rel_delta

    good = []
    for doc, score in results:
        if score is None:
            continue
        if (
            score >= abs_thresh
            and score >= rel_thresh
            and doc.metadata.get("source", "unknown") == top_source
        ):
            good.append((doc, score))
    if not good:
        good = [(top_doc, top_score)]
    return good


def build_context(good) -> tuple[str, list[Citation]]:
    blocks = []
    cites = []
    for idx, (doc, score) in enumerate(good, start=1):
        src, page_str, text = pretty(doc)
        blocks.append(f"[{idx}] ({src} {page_str}) {text}")
        cites.append(Citation(id=idx, source=src, page=page_str, score=float(score)))
    return "\n\n".join(blocks), cites


def extractive_answer_from_doc(doc) -> str:
    """Respuesta extractiva sin LLM: devuelve el texto limpio del fragmento principal."""
    _, _, text = pretty(doc)
    return text.strip()


def get_ollama_url() -> str:
    return os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")


def ollama_chat(model: str, prompt: str) -> str:
    """Llama a Ollama por HTTP con manejo controlado de errores."""
    url = f"{get_ollama_url()}/api/generate"
    payload = {"model": model, "prompt": prompt, "stream": False}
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

    return data.get("response", "").strip()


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
ABS_THRESH = float(os.getenv("RELEVANCE_THRESHOLD", "0.24"))
TOP_K = int(os.getenv("TOP_K", "4"))
REL_DELTA = float(os.getenv("RELATIVE_DELTA", "0.02"))
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "phi3:mini")

if is_chroma_empty(CHROMA_DIR):
    logger.info("Índice Chroma vacío o inexistente en %s. Ejecutando auto-indexación...", CHROMA_DIR)
    subprocess.check_call([sys.executable, "src/build_index.py"])

_embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
_db = Chroma(
    persist_directory=str(CHROMA_DIR),
    embedding_function=_embeddings,
    collection_name=COLLECTION_NAME,
)
logger.info("API inicializada (USE_LLM=%s, OLLAMA_MODEL=%s, TOP_K=%d)", USE_LLM, OLLAMA_MODEL, TOP_K)

# ---------- FastAPI ----------
app = FastAPI(title="RAG Interno Corporativo", version="0.1.0")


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

    results = _db.similarity_search_with_relevance_scores(q, k=TOP_K)
    if not results:
        return AskResponse(answer="NO ENCONTRADO", citations=[])

    # Guardrail 1: score mínimo del TOP1 (evita llamar al LLM con evidencias débiles)
    min_top1 = float(os.getenv("MIN_TOP1_SCORE", "0.26"))
    _, top1_score = results[0]
    if top1_score is None or top1_score < min_top1:
        logger.info("Pregunta descartada por score insuficiente (top1=%.3f < %.3f)", top1_score or 0.0, min_top1)
        return AskResponse(answer="NO ENCONTRADO", citations=[])

    # Guardrail 2: consolidación por documento fuente
    good = filter_same_source_as_top1(results, abs_thresh=ABS_THRESH, rel_delta=REL_DELTA)
    if not good:
        return AskResponse(answer="NO ENCONTRADO", citations=[])

    context, cites = build_context(good)

    # Modo extractivo (Cloud ligero / sin LLM)
    if not USE_LLM:
        best_doc, _ = good[0]
        answer = extractive_answer_from_doc(best_doc)
        return AskResponse(answer=answer, citations=cites)

    # Modo generativo local con Ollama
    prompt = f"""{SYSTEM_PROMPT}

PREGUNTA:
{q}

CONTEXTO:
{context}

Respuesta:
"""
    answer = ollama_chat(OLLAMA_MODEL, prompt).strip()

    if answer.startswith("NO ENCONTRADO"):
        return AskResponse(answer="NO ENCONTRADO", citations=[])

    return AskResponse(answer=answer, citations=cites)
