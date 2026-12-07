#!/usr/bin/env bash
set -euo pipefail

API_HOST="127.0.0.1"
API_PORT="8000"

echo "Iniciando API interna en ${API_HOST}:${API_PORT}..."
uvicorn src.api:app --host "${API_HOST}" --port "${API_PORT}" &
API_PID=$!

trap 'kill "${API_PID}" 2>/dev/null || true' EXIT INT TERM

echo "Esperando a que la API responda en /health..."
API_READY=0
for _ in $(seq 1 60); do
  if ! kill -0 "${API_PID}" 2>/dev/null; then
    echo "Error: el proceso de la API terminó inesperadamente." >&2
    exit 1
  fi
  if python -c "import urllib.request; urllib.request.urlopen('http://${API_HOST}:${API_PORT}/health', timeout=2)" >/dev/null 2>&1; then
    API_READY=1
    echo "API interna operativa."
    break
  fi
  sleep 2
done

if [ "${API_READY}" -ne 1 ]; then
  echo "Error: tiempo de espera agotado esperando a /health de la API." >&2
  exit 1
fi

echo "Iniciando UI Streamlit en puerto ${PORT:-8501}..."
python -m streamlit run src/app.py \
  --server.address=0.0.0.0 \
  --server.port="${PORT:-8501}" \
  --server.headless=true
