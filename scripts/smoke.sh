#!/usr/bin/env bash
set -euo pipefail

API="${API_URL:-http://127.0.0.1:8000}"

echo "Waiting for API /ready..."
READY=0
for _ in {1..60}; do
  if curl -fsS "$API/ready" 2>/dev/null | python3 -c "import sys, json; d=json.load(sys.stdin); sys.exit(0 if d.get('ready') is True else 1)" >/dev/null 2>&1; then
    READY=1
    echo "API is ready."
    break
  fi
  sleep 2
done

if [ "$READY" -ne 1 ]; then
  echo "ERROR: Timed out waiting for API /ready at $API/ready" >&2
  exit 1
fi

echo "Test 1: vacaciones"
curl -fsS -X POST "$API/preguntar" -H "Content-Type: application/json" \
  -d '{"question":"¿Cuántos días de vacaciones tengo?"}' \
  | python3 -c "import sys, json; d=json.load(sys.stdin); assert '23' in d['answer'], d; assert len(d['citations'])>=1, d; print('OK')"

echo "Test 2: fuera de docs"
curl -fsS -X POST "$API/preguntar" -H "Content-Type: application/json" \
  -d '{"question":"¿Cuál es el menú del comedor?"}' \
  | python3 -c "import sys, json; d=json.load(sys.stdin); assert d['answer']=='NO ENCONTRADO', d; assert d['citations']==[], d; print('OK')"

echo "Smoke tests passed."
