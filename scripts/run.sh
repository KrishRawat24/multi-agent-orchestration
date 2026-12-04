#!/usr/bin/env bash
# Starts the API in the background, waits for it, opens the chat,
# and stops the API when you leave the chat.   ./scripts/run.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
[ -x "$PY" ] || { echo "Run ./scripts/setup_mac.sh first."; exit 1; }

API_LOG=api.log
if curl -s -o /dev/null http://127.0.0.1:8000/; then
  echo "API already running on :8000 - using it."
  API_PID=""
else
  "$PY" -m uvicorn app.main:app --host 127.0.0.1 --port 8000 >"$API_LOG" 2>&1 &
  API_PID=$!
  trap '[ -n "$API_PID" ] && kill "$API_PID" 2>/dev/null' EXIT
  for _ in $(seq 1 30); do
    curl -s -o /dev/null http://127.0.0.1:8000/health && break
    kill -0 "$API_PID" 2>/dev/null || { echo "API failed to start:"; tail -20 "$API_LOG"; exit 1; }
    sleep 1
  done
  echo "API started (log: $API_LOG)"
fi

"$PY" chat.py
