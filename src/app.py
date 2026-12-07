import logging
import os

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("rag.ui")

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
API_TIMEOUT = int(os.getenv("API_TIMEOUT", "125"))

st.set_page_config(page_title="RAG Interno NovaWorks", page_icon="📚")
st.title("📚 Buscador interno (RAG) - NovaWorks")

st.caption("Responde solo con información de los documentos internos. Si no está, dirá: NO ENCONTRADO.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("citations"):
            with st.expander("Ver citas"):
                for c in msg["citations"]:
                    st.write(f"- [{c['id']}] {c['source']} {c['page']} (score={c['score']:.3f})")

user_input = st.chat_input("Escribe tu pregunta...")
if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.markdown(user_input)

    citations = []
    try:
        r = requests.post(
            f"{API_URL}/preguntar",
            json={"question": user_input},
            timeout=API_TIMEOUT,
        )
        r.raise_for_status()
        data = r.json()
        answer = data.get("answer", "NO ENCONTRADO")
        citations = data.get("citations", [])
    except requests.Timeout as exc:
        logger.warning("Timeout esperando respuesta de la API: %s", exc)
        answer = "El servicio tardó demasiado en responder. Por favor, inténtalo de nuevo."
    except requests.ConnectionError as exc:
        logger.error("No se pudo conectar con la API: %s", exc)
        answer = "No es posible conectar con el servicio de consultas en este momento."
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else 500
        logger.error("Error HTTP %s devuelto por la API: %s", status, exc)
        if status in (502, 504):
            answer = "El motor de generación (LLM) no está disponible temporalmente. Inténtalo más tarde."
        else:
            answer = "El servicio no pudo procesar la consulta en este momento."
    except (requests.RequestException, ValueError) as exc:
        logger.error("Error inesperado comunicando con la API: %s", exc)
        answer = "Se produjo un error inesperado al consultar el servicio."

    st.session_state.messages.append({"role": "assistant", "content": answer, "citations": citations})

    with st.chat_message("assistant"):
        st.markdown(answer)
        if citations:
            with st.expander("Ver citas"):
                for c in citations:
                    st.write(f"- [{c['id']}] {c['source']} {c['page']} (score={c['score']:.3f})")
