import logging
import os
import shutil
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.retrieval import (
    CHROMA_COLLECTION_METADATA,
    COLLECTION_NAME,
    DEFAULT_EMBEDDING_MODEL,
    build_embeddings,
)

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("rag.indexer")

PDF_DIR = Path("data/pdfs")
CHROMA_DIR = Path("chroma_db")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)


def load_pdfs() -> list:
    docs = []
    for pdf in sorted(PDF_DIR.glob("*.pdf")):
        loader = PyPDFLoader(str(pdf))
        pages = loader.load()
        for page in pages:
            page.metadata["source"] = pdf.name
        docs.extend(pages)
    return docs


def clear_chroma_dir(chroma_dir: Path) -> None:
    """Limpia el contenido del directorio de Chroma sin borrar el punto de montaje."""
    if not chroma_dir.exists():
        chroma_dir.mkdir(parents=True, exist_ok=True)
        return

    for item in chroma_dir.iterdir():
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()


def main() -> None:
    if not PDF_DIR.exists():
        raise SystemExit("No existe data/pdfs")

    docs = load_pdfs()
    if not docs:
        raise SystemExit("No hay PDFs para indexar")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=80,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    logger.info("Limpiando índice previo en %s...", CHROMA_DIR)
    clear_chroma_dir(CHROMA_DIR)

    logger.info("Generando embeddings con %s (espacio=cosine)...", EMBEDDING_MODEL)
    embeddings = build_embeddings(EMBEDDING_MODEL)

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR),
        collection_name=COLLECTION_NAME,
        collection_metadata=CHROMA_COLLECTION_METADATA,
    )

    logger.info("Índice creado en %s (Docs: %d | Chunks: %d)", CHROMA_DIR.resolve(), len(docs), len(chunks))


if __name__ == "__main__":
    main()
