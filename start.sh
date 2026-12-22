#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_PORT="${BACKEND_PORT:-8000}"
FRONTEND_PORT="${FRONTEND_PORT:-5173}"

(cd "$ROOT" && PYTHONPATH=. python3 -m uvicorn backend.app.main:app --host 0.0.0.0 --port "$BACKEND_PORT") &
BACK_PID=$!
trap "kill $BACK_PID 2>/dev/null || true" EXIT

(cd "$ROOT/frontend" && npm run dev -- --port "$FRONTEND_PORT" --host 0.0.0.0)
