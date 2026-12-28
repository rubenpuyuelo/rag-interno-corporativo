# RAG Interno Corporativo

[![CI](https://github.com/rubenpuyuelo/rag-interno-corporativo/actions/workflows/ci.yml/badge.svg)](https://github.com/rubenpuyuelo/rag-interno-corporativo/actions/workflows/ci.yml)

Sistema **RAG (Retrieval-Augmented Generation) 100 % local y privado** para consulta de normativa y documentación interna corporativa en PDF, desplegado mediante contenedores Docker sin dependencia de APIs externas ni claves de terceros.

El proyecto implementa un pipeline **RAG v2 híbrido** (**embeddings multilingües E5 + ChromaDB en espacio coseno + BM25Okapi + Reciprocal Rank Fusion + filtrado multi-documento + Ollama `/api/chat` con `temperature: 0`**), contenedores endurecidos sin privilegios de `root`, suite de **evaluación offline reproducible (`eval/`)**, tests unitarios con `pytest` y un pipeline de **CI/CD en GitHub Actions** con lint (Ruff + Hadolint) y pruebas E2E automatizadas.

---

## Características principales y Guardrails Anti-Alucinación

En entornos corporativos es preferible declarar que un dato no consta antes que inventar una política interna. El backend ([`src/api.py`](src/api.py) + [`src/retrieval.py`](src/retrieval.py)) aplica cuatro capas de control:

1. **Embeddings multilingües E5 + espacio coseno (`E5Embeddings`)**: usa `intfloat/multilingual-e5-small` anteponiendo automáticamente `passage: ` en indexación y `query: ` en consulta sin alterar el `page_content` guardado en Chroma (`hnsw:space: cosine`).
2. **Búsqueda híbrida (Densa + BM25Okapi + RRF `k=60`)**: recupera `RETRIEVAL_CANDIDATES=12` candidatos desde ChromaDB y desde un índice léxico `BM25Okapi` en memoria (con tokenizador español que preserva códigos con guiones como `SLA-P1`, `PRL-04`, `VPN-CORP`, `ISO-27001`, `EXP-NW-01`) y fusiona ambos rankings mediante Reciprocal Rank Fusion.
3. **Abstención sobre score coseno denso + filtrado multi-documento**: el corte `NO ENCONTRADO` se evalúa siempre sobre el **score coseno denso máximo** (`MIN_TOP1_SCORE=0.85`, nunca sobre RRF crudo). Si supera el umbral, el filtro conserva hasta `TOP_K=4` fragmentos relevantes de **uno o varios documentos** (`RELEVANCE_THRESHOLD=0.82`, `RELATIVE_DELTA=0.05` y/o match BM25), desbloqueando consultas multi-documento sin introducir ruido.
4. **Generación determinista y trazable (`/api/chat`, `temperature: 0`)**: separa los roles `system` y `user` en Ollama con temperatura determinista (`0.0`), limpia las citas si el modelo responde `NO ENCONTRADO` y adjunta documento, página y score en toda respuesta válida.

Además, el sistema soporta dos modos controlados por `USE_LLM`:
* **Modo Generativo Local (`USE_LLM=true`)**: redacta respuestas breves mediante Ollama (`phi3:mini` por defecto).
* **Modo Extractivo Ligero (`USE_LLM=false`)**: devuelve directamente el fragmento verificado de mayor relevancia sin requerir Ollama (útil para despliegues Cloud de bajos recursos).

---

## Arquitectura (RAG v2)

```mermaid
flowchart LR
    subgraph Offline["Pipeline Offline (Ingesta e Indexación)"]
        PDFs["6 PDFs Corporativos (data/pdfs :ro)"] -->|"PyPDFLoader + Split 500/80"| E5Doc["E5Embeddings (passage:)"]
        E5Doc -->|"hnsw:space = cosine"| Chroma[("ChromaDB (chroma_data)")]
    end

    subgraph Online["Pipeline Online (Retrieval Híbrido + Generación)"]
        User["Usuario / Navegador"] -->|"HTTP :8502"| UI["UI Streamlit (Dockerfile.ui)"]
        UI -->|"POST /preguntar (:8000)"| API["API FastAPI (Dockerfile.api)"]
        API -->|"E5Embeddings (query:) + Top-12"| Chroma
        API -->|"Tokenizador ES + Códigos (Top-12)"| BM25["BM25Okapi en memoria"]
        Chroma --> RRF["Fusión RRF (k=60)"]
        BM25 --> RRF
        RRF --> Guard["Guardrail coseno (>= 0.85) + Filtro Multi-Doc (Top-4)"]
        Guard -->|"< 0.85"| Abstain["NO ENCONTRADO (sin citas)"]
        Guard -->|">= 0.85"| Ollama["Ollama /api/chat (system/user, temp=0.0)"]
        Ollama --> Answer["Respuesta + Citas Verificables"]
    end
```

### Documentos corporativos de ejemplo (`data/pdfs/`)
El repositorio incluye **6 políticas corporativas realistas** de *NovaWorks S.L.* (2 páginas cada una, **48 chunks** tras el split `500/80`, regenerables con `python tools/generate_pdfs.py`):
* `politica_vacaciones.pdf` — 23 días laborables, permisos retribuidos, cierre fiscal y formulario `RRHH-VAC-01`.
* `manual_prl.pdf` — EPIs en almacén, ergonomía, evacuación (parking norte) y protocolo `PRL-04` de teletrabajo.
* `protocolo_seguridad_it.pdf` — `ISO-27001`, contraseñas, `VPN-CORP`, `MFA`, acceso fuera del EEE y notificación al SOC (< 1 hora).
* `codigo_conducta.pdf` — conflictos de interés (`COMP-ETH-02`), límite de regalos (50 EUR) y canal ético 24/7.
* `politica_teletrabajo_gastos.pdf` — modelo híbrido, *Work from Abroad* (20 días EEE), dietas/hoteles y portal `EXP-NW-01`.
* `onboarding_soporte_it.pdf` — checklist de primeros días, `SLA-P1` a `SLA-P4`, escalamiento al SOC y renovación de portátiles (`IT-REQ-03`).

---

## Evaluación empírica (Baseline v1 vs. RAG v2)

La suite offline [`eval/run_eval.py`](eval/run_eval.py) evalúa 20 casos etiquetados en [`eval/golden_dataset.json`](eval/golden_dataset.json) distribuidos en cuatro categorías (`direct_es`, `acronym_exact`, `multi_doc`, `out_of_domain`) sobre el corpus de 48 chunks (`TOP_K=4`).

### Comparativa global

| Métrica | Baseline v1 (`MiniLM` + L2 + `same_source`) | RAG v2 (`E5-small` coseno + BM25 + RRF) | Mejora (Δ) |
| :--- | ---: | ---: | ---: |
| **Recall@4 (final post-guardrails)** | 62.5% | **96.9%** | **+34.4 pp** |
| Recall@4 (raw Top-4) | 90.6% | **96.9%** | +6.3 pp |
| **MRR (final)** | 0.750 | **1.000** | **+0.250** |
| **Keyword Hit Rate (contexto final)** | 53.1% | **100.0%** | **+46.9 pp** |
| **Cobertura `multi_doc` (final)** | 0.0% | **75.0%** | **+75.0 pp** |
| **Precisión abstención `out_of_domain` (retrieval)** | 0.0% | **50.0%** | **+50.0 pp** |
| Falsas abstenciones (`in_domain`) | 0.0% | **0.0%** | 0.0 pp |
| Latencia p50 / p95 | 11.6 ms / 15.7 ms | 34.8 ms / 54.4 ms | +23.2 ms / +38.7 ms |

### Desglose por categoría

| Categoría | Casos | v1 Recall@4 → v2 Recall@4 | v1 MRR → v2 MRR | v1 Kw Hit → v2 Kw Hit |
| :--- | ---: | :---: | :---: | :---: |
| `direct_es` | 7 | 57.1% → **100.0%** | 0.571 → **1.000** | 50.0% → **100.0%** |
| `acronym_exact` | 5 | 80.0% → **100.0%** | 0.800 → **1.000** | 80.0% → **100.0%** |
| `multi_doc` | 4 | 50.0% → **87.5%** | 1.000 → **1.000** | 25.0% → **100.0%** |
| `out_of_domain` | 4 | Abstención retrieval: 0.0% → **50.0%** | — | — |

### Calibración de `MIN_TOP1_SCORE=0.85` y análisis de separación

* Con `intfloat/multilingual-e5-small` en espacio coseno, los scores `in_domain` oscilan entre **`0.8531` y `0.9181`** (media `0.8895`), mientras que `out_of_domain` promedia **`0.8390`** (margen medio **`+0.0505`**).
* Fijar `MIN_TOP1_SCORE=0.85` (valor redondo, sin sobreajustar al dataset) consigue **0 % de falsas abstenciones** y rechaza en retrieval las preguntas claramente fuera de dominio (incluido el test `smoke.sh` *"¿Cuál es el menú del comedor?"* con score `0.8248`).
* Los 2 casos `out_of_domain` que superan ligeramente `0.85` (`0.8513` y `0.8612`) mencionan explícitamente `"NovaWorks"` o `"corporativo"` —presentes en la cabecera repetida de todos los PDFs— y quedan cubiertos por la segunda capa de defensa (`SYSTEM_PROMPT` estricto con `temperature: 0.0` en `/api/chat`). En producción, añadir un **Cross-Encoder Reranker** y **limpiar cabeceras/pies de página repetidos** durante la ingesta ampliaría aún más ese margen de separación.

### Cómo reproducir la evaluación y los tests unitarios

```bash
# Tests unitarios (sin red ni descarga de modelos)
pytest -q

# Evaluación offline del retrieval híbrido (guarda eval/results_v2.json)
python eval/run_eval.py --output eval/results_v2.json

# (Opcional) Evaluación extremo a extremo incluyendo generación con Ollama
python eval/run_eval.py --with-llm --output eval/results_v2_e2e.json
```

---

## Capturas de la interfaz (Streamlit)

![Consulta con citas](docs/screenshot-answer.png)
![Consulta fuera de dominio](docs/screenshot-not-found.png)

---

## Guía de arranque rápido (Docker Compose)

### Requisitos previos
* **Docker Engine** y **Docker Compose v2**.
* ~4 GB de RAM libres para ejecutar `phi3:mini` en CPU (o ~1.5 GB si se usa `USE_LLM=false`).

### 1. Configurar variables de entorno (opcional)
```bash
cp .env.example .env
```

### 2. Construir y levantar los servicios
```bash
docker compose up -d --build ollama
docker compose exec ollama ollama pull phi3:mini
docker compose run --rm api python src/build_index.py
docker compose up -d api ui
```
> **Nota:** El volumen `hf_cache` (`/app/hf_cache`, `HF_HOME`) evita descargar `intfloat/multilingual-e5-small` dos veces entre `build_index.py` y el arranque de `api`. Si el volumen `chroma_data` está vacío, `api` también auto-indexa al arrancar.

### 3. Acceder y verificar
* **Interfaz Web (Streamlit):** http://localhost:8502
* **Documentación interactiva API (Swagger UI):** http://localhost:8000/docs
* **Ejecutar batería de smoke tests:**
  ```bash
  ./scripts/smoke.sh
  ```

---

## Servicios, Puertos y Variables de Entorno

### Servicios en `docker-compose.yml`

| Servicio | Imagen / Dockerfile | Puerto Host → Contenedor | Descripción |
| :--- | :--- | :--- | :--- |
| `ollama` | `ollama/ollama:0.6.5` | Interno (`11434` en red Docker) | Motor de inferencia LLM local con persistencia en `ollama_data`. |
| `api` | `Dockerfile.api` | `8000:8000` | Backend FastAPI + `multilingual-e5-small` (`hf_cache`) + ChromaDB (`chroma_data`) + BM25. |
| `ui` | `Dockerfile.ui` | `8502:8501` | Interfaz de chat en Streamlit conectada internamente a `http://api:8000`. |

### Variables de entorno principales

Plantilla completa en [`.env.example`](.env.example).

| Variable | Valor por defecto | Servicio | Descripción |
| :--- | :--- | :--- | :--- |
| `USE_LLM` | `true` | `api` | `true` usa Ollama (`/api/chat`); `false` activa el modo extractivo sin LLM. |
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-small` | `api` | Modelo de embeddings multilingüe (con prefijos E5 automáticos). |
| `OLLAMA_URL` | `http://ollama:11434` | `api` | Endpoint HTTP interno del servidor Ollama. |
| `OLLAMA_MODEL` | `phi3:mini` | `api` | Modelo utilizado en Ollama para generación y validación en `/ready`. |
| `OLLAMA_TEMPERATURE` | `0.0` | `api` | Temperatura de generación en `/api/chat` (`0.0` = determinista). |
| `TOP_K` | `4` | `api` | Número máximo de fragmentos finales enviados al contexto del LLM. |
| `RETRIEVAL_CANDIDATES` | `12` | `api` | Candidatos solicitados a Chroma y a BM25 antes de fusionar con RRF. |
| `RRF_K` | `60` | `api` | Constante `k` de Reciprocal Rank Fusion. |
| `MIN_TOP1_SCORE` | `0.85` | `api` | Score coseno denso máximo mínimo para aceptar la consulta (abstención). |
| `RELEVANCE_THRESHOLD` | `0.82` | `api` | Umbral mínimo de similitud coseno para incluir fragmentos adicionales. |
| `RELATIVE_DELTA` | `0.05` | `api` | Margen máximo respecto al score denso máximo para selección multi-documento. |
| `HF_HOME` | `/app/hf_cache` | `api` | Directorio de caché persistente de modelos Hugging Face en Docker. |
| `API_URL` | `http://api:8000` | `ui` | URL base de la API consumida por Streamlit. |
| `API_TIMEOUT` | `125` | `ui` | Timeout HTTP (segundos) alineado con el límite de generación de Ollama (`120s`). |
| `LOG_LEVEL` | `INFO` | `api`, `ui` | Nivel de logging estructurado (`DEBUG`, `INFO`, `WARNING`, `ERROR`). |

---

## Ejemplos de uso de la API (`curl`)

### Liveness (`/health`) y Readiness (`/ready`)
```bash
curl -s http://127.0.0.1:8000/health
# {"status":"ok"}

curl -s http://127.0.0.1:8000/ready
# {"ready":true}
```

### Consulta con evidencia en los documentos (`POST /preguntar`)
```bash
curl -s -X POST http://127.0.0.1:8000/preguntar \
  -H "Content-Type: application/json" \
  -d '{"question": "¿Cuántos días de vacaciones tengo?"}'
```
Respuesta:
```json
{
  "answer": "Tienes derecho a 23 días laborables de vacaciones por año natural si eres empleado a tiempo completo.",
  "citations": [
    {
      "id": 1,
      "source": "politica_vacaciones.pdf",
      "page": "p.1",
      "score": 0.900
    }
  ]
}
```

### Consulta fuera de dominio (Guardrail activo)
```bash
curl -s -X POST http://127.0.0.1:8000/preguntar \
  -H "Content-Type: application/json" \
  -d '{"question": "¿Cuál es el menú del comedor?"}'
```
Respuesta:
```json
{
  "answer": "NO ENCONTRADO",
  "citations": []
}
```

---

## Operación, Seguridad y CI/CD

* **Separación Liveness vs Readiness sin sobrecarga:**
  * `GET /health` valida únicamente que el proceso ASGI (`uvicorn`) está vivo.
  * `GET /ready` comprueba en milisegundos que ChromaDB contiene documentos indexados (`_db.get(limit=1)`) y, cuando `USE_LLM=true`, consulta `GET /api/tags` en Ollama para confirmar que el servicio responde y que `OLLAMA_MODEL` está descargado **sin lanzar inferencias de LLM** en cada healthcheck.
* **Optimización y endurecimiento de contenedores:**
  * Dependencias separadas entre `requirements-api.txt` (PyTorch solo CPU + `rank-bm25`) y `requirements-ui.txt` (únicamente `streamlit`, `requests` y `python-dotenv`).
  * Todos los Dockerfiles ejecutan los procesos con usuario sin privilegios (`appuser`, UID `1000`), caché persistente de modelos (`hf_cache`) y exclusión de artefactos locales mediante `.dockerignore`.
  * El servicio `ollama` permanece aislado en la red interna de Docker Compose sin exponer su puerto al host por defecto.
* **Pipeline CI/CD (`.github/workflows/ci.yml`):**
  1. **Job `lint`:** ejecuta **Ruff** sobre todo el código Python, **pytest** sobre los tests unitarios (`tests/test_api.py`, sin red ni descarga de modelos) y **Hadolint** sobre los 3 Dockerfiles.
  2. **Job `docker-smoke`:** construye las imágenes con caché de capas en GitHub Actions (`type=gha`), levanta `ollama` (`phi3:mini`), construye el índice vectorial (cacheando `multilingual-e5-small` en `hf_cache`), despliega `api` y `ui`, ejecuta `scripts/smoke.sh` y verifica `/_stcore/health` en Streamlit.

---

## Estructura del repositorio

```text
.
├── .github/workflows/ci.yml   # Pipeline CI: Ruff + pytest + Hadolint + build cacheado + E2E smoke
├── data/pdfs/                 # 6 PDFs corporativos realistas de NovaWorks S.L. (montados :ro)
├── docs/                      # Capturas de la interfaz Streamlit
├── eval/                      # Golden dataset (20 casos), run_eval.py, baseline_v1.json y results_v2.json
├── scripts/smoke.sh           # Pruebas E2E automatizadas contra la API
├── src/
│   ├── api.py                 # Servicio FastAPI (/health, /ready, /preguntar) + Ollama /api/chat
│   ├── app.py                 # Interfaz web en Streamlit
│   ├── build_index.py         # Indexación idempotente de PDFs en ChromaDB (cosine + E5)
│   └── retrieval.py           # E5Embeddings, tokenizador ES/códigos, BM25Okapi + RRF + guardrails
├── tests/
│   └── test_api.py            # Tests unitarios con TestClient y mocks (sin red)
├── tools/                     # Utilidades CLI locales de generación, inspección y depuración
├── Dockerfile.api             # Imagen de producción del backend (CPU-only, non-root)
├── Dockerfile.ui              # Imagen ligera de la interfaz Streamlit (non-root)
├── Dockerfile                 # Imagen todo-en-uno para despliegue PaaS sin LLM (start.sh)
├── docker-compose.yml         # Orquestación local completa (Ollama + API + UI + hf_cache)
├── requirements-api.txt       # Dependencias del backend RAG
├── requirements-ui.txt        # Dependencias mínimas de la UI
└── .env.example               # Plantilla documentada de variables de entorno
```
