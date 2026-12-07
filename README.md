# RAG Interno Corporativo

[![CI](https://github.com/rubenpuyuelo/rag-interno-corporativo/actions/workflows/ci.yml/badge.svg)](https://github.com/rubenpuyuelo/rag-interno-corporativo/actions/workflows/ci.yml)

Sistema **RAG (Retrieval-Augmented Generation) 100 % local y privado** para consulta de normativa y documentación interna corporativa en PDF, desplegado mediante contenedores Docker sin dependencia de APIs externas ni claves de terceros.

El proyecto incluye una arquitectura desacoplada (**Streamlit UI + FastAPI + ChromaDB + Ollama**), contenedores endurecidos sin privilegios de `root`, optimización de imágenes con binarios PyTorch solo CPU y un pipeline de **CI/CD en GitHub Actions** con análisis estático y pruebas E2E automatizadas.

---

## Características principales y Guardrails Anti-Alucinación

En entornos corporativos es preferible declarar que un dato no consta antes que inventar una política interna. El backend aplica cuatro capas de control antes de entregar una respuesta:

1. **Umbral mínimo de evidencia (`MIN_TOP1_SCORE`)**: si el fragmento más similar en ChromaDB no alcanza la puntuación mínima (`0.26` por defecto), la API descarta la consulta inmediatamente sin invocar al LLM y devuelve `NO ENCONTRADO`.
2. **Consolidación por documento fuente (`RELEVANCE_THRESHOLD` y `RELATIVE_DELTA`)**: solo se inyectan en el contexto fragmentos adicionales que superen el umbral absoluto (`0.24`), estén muy próximos al mejor resultado (`0.02`) y pertenezcan al **mismo PDF** que el fragmento principal, evitando mezclar normativas distintas.
3. **Prompt estricto de solo contexto**: el modelo recibe instrucciones explícitas de responder exclusivamente con la información proporcionada o devolver `NO ENCONTRADO` sin citas adjuntas.
4. **Trazabilidad con citas verificables**: toda respuesta válida incluye documento de origen, número de página y puntuación de similitud.

Además, el sistema soporta dos modos de ejecución controlados por `USE_LLM`:
* **Modo Generativo Local (`USE_LLM=true`)**: redacta respuestas breves mediante Ollama (`phi3:mini` por defecto).
* **Modo Extractivo Ligero (`USE_LLM=false`)**: devuelve directamente el fragmento verificado de mayor relevancia sin requerir Ollama (útil para despliegues Cloud de bajos recursos).

---

## Arquitectura

```mermaid
flowchart LR
    User["Usuario / Navegador"] -->|"HTTP :8502"| UI["UI Streamlit (Dockerfile.ui)"]
    UI -->|"POST /preguntar (:8000)"| API["API FastAPI (Dockerfile.api)"]
    API -->|"Embeddings + Búsqueda Vectorial"| Chroma[("ChromaDB (Volumen chroma_data)")]
    PDFs["PDFs Corporativos (data/pdfs :ro)"] -->|"Auto-indexación / build_index.py"| Chroma
    API -->|"POST /api/generate & GET /api/tags"| Ollama["Ollama LLM (Volumen ollama_data)"]
```

### Documentos corporativos de ejemplo (`data/pdfs/`)
El repositorio incluye cuatro políticas ficticias de *NovaWorks S.L.* listas para probar el sistema (regenerables con `python tools/generate_pdfs.py`):
* `politica_vacaciones.pdf` — días laborables, antelación y periodos restringidos.
* `manual_prl.pdf` — EPIs en almacén, ergonomía y evacuación.
* `protocolo_seguridad_it.pdf` — política de contraseñas, VPN/MFA y notificación al SOC.
* `codigo_conducta.pdf` — conflictos de interés y canal ético.

---

## Guía de arranque rápido (Docker Compose)

### Requisitos previos
* **Docker Engine** y **Docker Compose v2**.
* ~4 GB de RAM libres para ejecutar `phi3:mini` en CPU (o ~1 GB si se usa `USE_LLM=false`).

### 1. Configurar variables de entorno (opcional)
```bash
cp .env.example .env
```

### 2. Construir y levantar los servicios
```bash
docker compose up -d --build ollama
docker compose exec ollama ollama pull phi3:mini
docker compose up -d api ui
```
> **Nota:** En el primer arranque, si el volumen `chroma_data` está vacío, `api` construye automáticamente el índice vectorial a partir de `data/pdfs/`. Para forzar una reindexación limpia tras añadir o modificar PDFs:
> ```bash
> docker compose exec api python src/build_index.py
> ```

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
| `api` | `Dockerfile.api` | `8000:8000` | Backend FastAPI + embeddings (`all-MiniLM-L6-v2`) + ChromaDB (`chroma_data`). |
| `ui` | `Dockerfile.ui` | `8502:8501` | Interfaz de chat en Streamlit conectada internamente a `http://api:8000`. |

### Variables de entorno principales

| Variable | Valor por defecto | Servicio | Descripción |
| :--- | :--- | :--- | :--- |
| `USE_LLM` | `true` | `api` | `true` usa Ollama; `false` activa el modo extractivo sin LLM. |
| `OLLAMA_URL` | `http://ollama:11434` | `api` | Endpoint HTTP interno del servidor Ollama. |
| `OLLAMA_MODEL` | `phi3:mini` | `api` | Modelo utilizado en Ollama para generación y validación en `/ready`. |
| `TOP_K` | `4` | `api` | Número de fragmentos recuperados en la búsqueda semántica. |
| `MIN_TOP1_SCORE` | `0.26` | `api` | Puntuación mínima exigida al mejor resultado para aceptar la consulta. |
| `RELEVANCE_THRESHOLD` | `0.24` | `api` | Umbral mínimo absoluto para cada fragmento candidato. |
| `RELATIVE_DELTA` | `0.02` | `api` | Diferencia máxima respecto al `TOP-1` para agregar fragmentos del mismo PDF. |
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
  "answer": "Tienes derecho a 23 días laborables de vacaciones por año si eres empleado a tiempo completo.",
  "citations": [
    {
      "id": 1,
      "source": "politica_vacaciones.pdf",
      "page": "p.1",
      "score": 0.431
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
  * Dependencias separadas entre `requirements-api.txt` (con `--extra-index-url https://download.pytorch.org/whl/cpu`, ahorrando >2 GB de librerías CUDA innecesarias) y `requirements-ui.txt` (únicamente `streamlit`, `requests` y `python-dotenv`).
  * Todos los Dockerfiles ejecutan los procesos con un usuario sin privilegios (`appuser`, UID `1000`) y excluyen artefactos locales mediante `.dockerignore`.
  * El servicio `ollama` permanece aislado en la red interna de Docker Compose sin exponer su puerto al host por defecto.
  * Modo contenedor único (`Dockerfile` raíz + `start.sh`) disponible para plataformas PaaS gratuitas (ej. Render), preconfigurado con `USE_LLM=false` y arranque supervisado esperando a `/health`.
* **Pipeline CI/CD (`.github/workflows/ci.yml`):**
  1. **Job `lint`:** ejecuta `ruff` sobre todo el código Python y `hadolint` sobre `Dockerfile`, `Dockerfile.api` y `Dockerfile.ui`.
  2. **Job `docker-smoke`:** construye las imágenes con caché de capas en GitHub Actions (`type=gha`), levanta `ollama` (`phi3:mini`), construye el índice vectorial, despliega `api` y `ui`, ejecuta `scripts/smoke.sh` (validando caso positivo y guardrail `NO ENCONTRADO`) y verifica `/_stcore/health` en la interfaz web. En caso de fallo vuelca automáticamente el estado y logs de los contenedores.

---

## Estructura del repositorio

```text
.
├── .github/workflows/ci.yml   # Pipeline CI: lint (Ruff + Hadolint) + build cacheado + E2E smoke
├── data/pdfs/                 # Documentos PDF corporativos de ejemplo (montados :ro)
├── scripts/smoke.sh           # Pruebas E2E automatizadas contra la API
├── src/
│   ├── api.py                 # Servicio FastAPI (/health, /ready, /preguntar)
│   ├── app.py                 # Interfaz web en Streamlit
│   └── build_index.py         # Indexación idempotente de PDFs en ChromaDB
├── tools/                     # Utilidades CLI locales de generación, inspección y depuración
├── Dockerfile.api             # Imagen de producción del backend (CPU-only, non-root)
├── Dockerfile.ui              # Imagen ligera de la interfaz Streamlit (non-root)
├── Dockerfile                 # Imagen todo-en-uno para despliegue PaaS sin LLM (start.sh)
├── docker-compose.yml         # Orquestación local completa (Ollama + API + UI)
├── requirements-api.txt       # Dependencias del backend RAG
├── requirements-ui.txt        # Dependencias mínimas de la UI
└── .env.example               # Plantilla documentada de variables de entorno
```
