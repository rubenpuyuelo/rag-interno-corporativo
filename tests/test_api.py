import importlib
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def _ensure_stub_modules() -> None:
    """Permite importar src.api y src.retrieval en CI ligero sin PyTorch/Chroma."""
    if "chromadb" not in sys.modules:
        try:
            importlib.import_module("chromadb.errors")
        except ImportError:
            chromadb_mod = types.ModuleType("chromadb")
            chromadb_errors = types.ModuleType("chromadb.errors")

            class ChromaError(Exception):
                pass

            chromadb_errors.ChromaError = ChromaError
            chromadb_mod.errors = chromadb_errors
            sys.modules["chromadb"] = chromadb_mod
            sys.modules["chromadb.errors"] = chromadb_errors

    if "langchain_chroma" not in sys.modules:
        try:
            importlib.import_module("langchain_chroma")
        except ImportError:
            lc_chroma = types.ModuleType("langchain_chroma")
            lc_chroma.Chroma = MagicMock()
            sys.modules["langchain_chroma"] = lc_chroma

    if "langchain_huggingface" not in sys.modules:
        try:
            importlib.import_module("langchain_huggingface")
        except ImportError:
            lc_hf = types.ModuleType("langchain_huggingface")
            lc_hf.HuggingFaceEmbeddings = MagicMock()
            sys.modules["langchain_huggingface"] = lc_hf


@pytest.fixture(scope="module")
def retrieval_module():
    _ensure_stub_modules()
    return importlib.import_module("src.retrieval")


@pytest.fixture(scope="module")
def api_module(retrieval_module):
    """Importa src.api con Chroma, Embeddings y auto-indexado mockeados."""
    sys.modules.pop("src.api", None)

    fake_db = MagicMock()
    fake_db.get.return_value = {"documents": [], "metadatas": []}
    with (
        patch("subprocess.check_call") as mock_subproc,
        patch("src.retrieval.HuggingFaceEmbeddings", return_value=MagicMock()),
        patch("langchain_chroma.Chroma", return_value=fake_db),
    ):
        mod = importlib.import_module("src.api")
        mock_subproc.reset_mock()
        mod._db = fake_db
        yield mod


@pytest.fixture()
def client(api_module):
    return TestClient(api_module.app)


# ---------- Tests de E5Embeddings ----------
def test_e5_embeddings_prefixes_passage_and_query(retrieval_module):
    fake_base = MagicMock()
    fake_base.embed_documents.return_value = [[0.1, 0.2], [0.3, 0.4]]
    fake_base.embed_query.return_value = [0.5, 0.6]

    e5 = retrieval_module.E5Embeddings(base_embeddings=fake_base)
    docs_vecs = e5.embed_documents(["Politica de vacaciones", "passage: Ya prefijado"])
    q_vec = e5.embed_query("¿Cuántos días de vacaciones tengo?")

    assert docs_vecs == [[0.1, 0.2], [0.3, 0.4]]
    assert q_vec == [0.5, 0.6]
    fake_base.embed_documents.assert_called_once_with(
        ["passage: Politica de vacaciones", "passage: Ya prefijado"]
    )
    fake_base.embed_query.assert_called_once_with("query: ¿Cuántos días de vacaciones tengo?")


# ---------- Tests de tokenizador español + códigos corporativos ----------
def test_tokenize_for_bm25_preserves_corporate_codes_and_strips_accents(retrieval_module):
    tokens = retrieval_module.tokenize_for_bm25(
        "¿Qué exige el protocolo PRL-04, SLA-P1, VPN-CORP e ISO-27001 en teletrabajo?"
    )
    assert "prl-04" in tokens
    assert "sla-p1" in tokens
    assert "vpn-corp" in tokens
    assert "iso-27001" in tokens
    assert "teletrabajo" in tokens
    assert "el" not in tokens
    assert "en" not in tokens


# ---------- Tests de RRF y retención multi-documento ----------
def test_reciprocal_rank_fusion_combines_dense_and_bm25(retrieval_module):
    d1 = Document(page_content="Regla SLA-P1 respuesta 15 min", metadata={"source": "a.pdf", "page": 0})
    d2 = Document(page_content="Regla vacaciones 23 dias", metadata={"source": "b.pdf", "page": 0})
    d3 = Document(page_content="Regla PRL-04 ergonomia", metadata={"source": "c.pdf", "page": 0})

    dense = [(d2, 0.90), (d1, 0.87)]
    bm25 = [(d1, 8.5), (d3, 4.2), (d2, 0.0)]  # d2 con score 0 debe ignorarse en BM25

    fused = retrieval_module.reciprocal_rank_fusion(dense, bm25, rrf_k=60)

    # d1 aparece en ambos rankings (#2 denso + #1 BM25) -> queda #1 tras RRF
    assert fused[0].doc.metadata["source"] == "a.pdf"
    assert fused[0].rrf_score == pytest.approx((1 / 62) + (1 / 61))
    assert fused[0].dense_score == pytest.approx(0.87)
    assert fused[0].bm25_score == pytest.approx(8.5)


def test_filter_multidoc_retains_multiple_sources(retrieval_module):
    c1 = retrieval_module.FusedCandidate(
        doc=Document(page_content="Teletrabajo 20 dias EEE", metadata={"source": "teletrabajo.pdf", "page": 0}),
        rrf_score=0.032,
        dense_score=0.90,
        bm25_score=5.0,
    )
    c2 = retrieval_module.FusedCandidate(
        doc=Document(page_content="Autorizacion CISO VPN-CORP", metadata={"source": "seguridad.pdf", "page": 1}),
        rrf_score=0.030,
        dense_score=0.88,
        bm25_score=4.5,
    )
    c3 = retrieval_module.FusedCandidate(
        doc=Document(page_content="Ruido lejano", metadata={"source": "otro.pdf", "page": 0}),
        rrf_score=0.015,
        dense_score=0.72,
        bm25_score=0.0,
    )

    selected = retrieval_module.filter_multidoc_candidates(
        [c1, c2, c3],
        max_dense_score=0.90,
        top_k=4,
        relevance_threshold=0.82,
        relative_delta=0.05,
    )
    sources = [c.doc.metadata["source"] for c in selected]
    assert sources == ["teletrabajo.pdf", "seguridad.pdf"]


# ---------- Tests de is_chroma_empty ----------
def test_is_chroma_empty_missing_dir(api_module, tmp_path):
    assert api_module.is_chroma_empty(tmp_path / "no_existe") is True


def test_is_chroma_empty_empty_dir(api_module, tmp_path):
    chroma_dir = tmp_path / "chroma_db"
    chroma_dir.mkdir()
    assert api_module.is_chroma_empty(chroma_dir) is True


def test_is_chroma_empty_without_sqlite(api_module, tmp_path):
    chroma_dir = tmp_path / "chroma_db"
    chroma_dir.mkdir()
    (chroma_dir / "other.bin").write_bytes(b"123")
    assert api_module.is_chroma_empty(chroma_dir) is True


def test_is_chroma_empty_with_sqlite(api_module, tmp_path):
    chroma_dir = tmp_path / "chroma_db"
    chroma_dir.mkdir()
    (chroma_dir / "chroma.sqlite3").write_bytes(b"sqlite")
    assert api_module.is_chroma_empty(chroma_dir) is False


# ---------- Tests de ollama_chat (/api/chat + temperature=0) ----------
def test_ollama_chat_uses_api_chat_with_roles_and_zero_temperature(api_module, monkeypatch):
    monkeypatch.setenv("OLLAMA_URL", "http://ollama-test:11434")
    monkeypatch.setenv("OLLAMA_TEMPERATURE", "0.0")

    mock_resp = MagicMock()
    mock_resp.json.return_value = {"message": {"role": "assistant", "content": "23 días laborables."}}
    mock_resp.raise_for_status.return_value = None

    with patch("src.api.requests.post", return_value=mock_resp) as mock_post:
        ans = api_module.ollama_chat("phi3:mini", user_message="PREGUNTA: Vacaciones")

    assert ans == "23 días laborables."
    mock_post.assert_called_once()
    called_url = mock_post.call_args.args[0]
    called_json = mock_post.call_args.kwargs["json"]
    assert called_url == "http://ollama-test:11434/api/chat"
    assert called_json["model"] == "phi3:mini"
    assert called_json["stream"] is False
    assert called_json["options"] == {"temperature": 0.0}
    assert called_json["messages"][0]["role"] == "system"
    assert called_json["messages"][1]["role"] == "user"


# ---------- Tests de POST /preguntar ----------
def test_preguntar_rejects_below_min_top1_score(api_module, retrieval_module, client, monkeypatch):
    monkeypatch.setenv("MIN_TOP1_SCORE", "0.85")
    monkeypatch.setattr(api_module, "USE_LLM", True)

    fake_db = MagicMock()
    fake_db.get.return_value = {
        "documents": ["Politica de gastos y dietas"],
        "metadatas": [{"source": "politica_teletrabajo_gastos.pdf", "page": 0}],
    }
    low_doc = Document(
        page_content="Politica de gastos y dietas",
        metadata={"source": "politica_teletrabajo_gastos.pdf", "page": 0},
    )
    fake_db.similarity_search_with_relevance_scores.return_value = [(low_doc, 0.80)]
    monkeypatch.setattr(api_module, "_retriever", retrieval_module.HybridRetriever(db=fake_db))

    mock_ollama = MagicMock()
    monkeypatch.setattr(api_module, "ollama_chat", mock_ollama)

    resp = client.post("/preguntar", json={"question": "¿Cuál es el menú del comedor?"})

    assert resp.status_code == 200
    assert resp.json() == {"answer": "NO ENCONTRADO", "citations": []}
    mock_ollama.assert_not_called()


def test_preguntar_clears_citations_when_llm_says_no_encontrado(
    api_module, retrieval_module, client, monkeypatch
):
    monkeypatch.setenv("MIN_TOP1_SCORE", "0.85")
    monkeypatch.setattr(api_module, "USE_LLM", True)

    doc = Document(
        page_content="Contenido de politica",
        metadata={"source": "politica_vacaciones.pdf", "page": 0},
    )
    fake_ret = MagicMock()
    fake_ret.retrieve.return_value = retrieval_module.RetrievalResult(
        chunks=[retrieval_module.FusedCandidate(doc=doc, rrf_score=0.03, dense_score=0.89, bm25_score=2.0)],
        raw_fused=[],
        max_dense_score=0.89,
        abstained=False,
    )
    monkeypatch.setattr(api_module, "_retriever", fake_ret)
    monkeypatch.setattr(
        api_module,
        "ollama_chat",
        MagicMock(return_value="NO ENCONTRADO - No aparece en el contexto."),
    )

    resp = client.post("/preguntar", json={"question": "¿Hay parking gratis para bicicletas?"})

    assert resp.status_code == 200
    assert resp.json() == {"answer": "NO ENCONTRADO", "citations": []}


def test_preguntar_extractive_mode_when_use_llm_false(
    api_module, retrieval_module, client, monkeypatch
):
    monkeypatch.setenv("MIN_TOP1_SCORE", "0.85")
    monkeypatch.setattr(api_module, "USE_LLM", False)

    doc = Document(
        page_content="  23 dias   laborables por ano\npara empleados a tiempo completo. ",
        metadata={"source": "politica_vacaciones.pdf", "page": 0},
    )
    fake_ret = MagicMock()
    fake_ret.retrieve.return_value = retrieval_module.RetrievalResult(
        chunks=[retrieval_module.FusedCandidate(doc=doc, rrf_score=0.032, dense_score=0.91, bm25_score=4.0)],
        raw_fused=[],
        max_dense_score=0.91,
        abstained=False,
    )
    monkeypatch.setattr(api_module, "_retriever", fake_ret)
    mock_ollama = MagicMock()
    monkeypatch.setattr(api_module, "ollama_chat", mock_ollama)

    resp = client.post("/preguntar", json={"question": "¿Cuántos días de vacaciones tengo?"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "23 dias laborables por ano para empleados a tiempo completo."
    assert len(body["citations"]) == 1
    assert body["citations"][0]["source"] == "politica_vacaciones.pdf"
    assert body["citations"][0]["page"] == "p.1"
    assert body["citations"][0]["score"] == pytest.approx(0.91)
    mock_ollama.assert_not_called()


def test_preguntar_llm_mode_returns_multidoc_citations(
    api_module, retrieval_module, client, monkeypatch
):
    monkeypatch.setenv("MIN_TOP1_SCORE", "0.85")
    monkeypatch.setattr(api_module, "USE_LLM", True)

    d1 = Document(
        page_content="Hasta 20 dias laborables en el EEE.",
        metadata={"source": "politica_teletrabajo_gastos.pdf", "page": 0},
    )
    d2 = Document(
        page_content="Fuera del EEE requiere autorizacion del CISO y VPN-CORP.",
        metadata={"source": "protocolo_seguridad_it.pdf", "page": 0},
    )
    fake_ret = MagicMock()
    fake_ret.retrieve.return_value = retrieval_module.RetrievalResult(
        chunks=[
            retrieval_module.FusedCandidate(doc=d1, rrf_score=0.033, dense_score=0.90, bm25_score=5.0),
            retrieval_module.FusedCandidate(doc=d2, rrf_score=0.031, dense_score=0.88, bm25_score=4.2),
        ],
        raw_fused=[],
        max_dense_score=0.90,
        abstained=False,
    )
    monkeypatch.setattr(api_module, "_retriever", fake_ret)
    monkeypatch.setattr(
        api_module,
        "ollama_chat",
        MagicMock(return_value="Requiere aprobación de RRHH y del CISO con VPN-CORP."),
    )

    resp = client.post("/preguntar", json={"question": "¿Teletrabajo fuera del EEE?"})

    assert resp.status_code == 200
    body = resp.json()
    assert "CISO" in body["answer"]
    assert [c["source"] for c in body["citations"]] == [
        "politica_teletrabajo_gastos.pdf",
        "protocolo_seguridad_it.pdf",
    ]
