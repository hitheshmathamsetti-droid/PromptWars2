#!/usr/bin/env sh
set -eu

uvicorn app.api.main:app --host 0.0.0.0 --port 8000 &
UVICORN_PID=$!

cleanup() {
  kill "$UVICORN_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

exec streamlit run app/ui/dashboard.py \
  --server.port "${PORT:-8080}" \
  --server.address 0.0.0.0 \
  --server.headless true

