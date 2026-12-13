#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

echo "Starting HockeyAnalyzer API (http://127.0.0.1:8000) and Viewer (http://localhost:5173)..."

uv run uvicorn pipeline.server:app --host 127.0.0.1 --port 8000 &
API_PID=$!

(cd viewer && npm run dev) &
WEB_PID=$!

trap 'kill "$API_PID" "$WEB_PID" 2>/dev/null || true' EXIT INT TERM
wait
