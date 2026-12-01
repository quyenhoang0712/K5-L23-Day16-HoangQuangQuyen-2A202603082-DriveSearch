#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

BACKEND_HOST="${BACKEND_HOST:-127.0.0.1}"
BACKEND_PORT="${BACKEND_PORT:-8000}"
FRONTEND_HOST="${FRONTEND_HOST:-127.0.0.1}"
FRONTEND_PORT="${FRONTEND_PORT:-5173}"
BUILD_FIRST=false

for arg in "$@"; do
  case "$arg" in
    --build) BUILD_FIRST=true ;;
  esac
done

if [[ ! -d ".venv" ]]; then
  echo "Error: Python virtualenv not found at $ROOT_DIR/.venv" >&2
  exit 1
fi

if [[ ! -d "frontend/node_modules" ]]; then
  echo "Error: frontend/node_modules not found. Run: npm --prefix frontend install" >&2
  exit 1
fi

if [[ "$BUILD_FIRST" == true || ! -f "frontend/dist/index.html" ]]; then
  echo "Building frontend production bundle..."
  npm --prefix frontend run build
fi

BACKEND_PID=""
FRONTEND_PID=""

cleanup() {
  if [[ -n "$FRONTEND_PID" ]] && kill -0 "$FRONTEND_PID" 2>/dev/null; then
    kill "$FRONTEND_PID" 2>/dev/null || true
    wait "$FRONTEND_PID" 2>/dev/null || true
  fi
  if [[ -n "$BACKEND_PID" ]] && kill -0 "$BACKEND_PID" 2>/dev/null; then
    kill "$BACKEND_PID" 2>/dev/null || true
    wait "$BACKEND_PID" 2>/dev/null || true
  fi
}

trap cleanup EXIT INT TERM

export HF_HUB_OFFLINE=1

echo "Starting FastAPI backend at http://${BACKEND_HOST}:${BACKEND_PORT} ..."
.venv/bin/uvicorn backend.app:app --host "$BACKEND_HOST" --port "$BACKEND_PORT" --log-level warning &
BACKEND_PID=$!

for _ in $(seq 1 40); do
  if curl -fsS "http://${BACKEND_HOST}:${BACKEND_PORT}/api/health" >/dev/null 2>&1; then
    break
  fi
  sleep 0.25
done

echo "Starting Vite frontend at http://${FRONTEND_HOST}:${FRONTEND_PORT} ..."
npm --prefix frontend run dev -- --host "$FRONTEND_HOST" --port "$FRONTEND_PORT" &
FRONTEND_PID=$!

for _ in $(seq 1 40); do
  if curl -fsS "http://${FRONTEND_HOST}:${FRONTEND_PORT}/" >/dev/null 2>&1; then
    break
  fi
  sleep 0.25
done

echo ""
echo "=========================================================="
echo " DriveSearch Web Demo is running (read-only local mode)"
echo " Frontend URL : http://${FRONTEND_HOST}:${FRONTEND_PORT}"
echo " Backend URL  : http://${BACKEND_HOST}:${BACKEND_PORT}"
echo " Press Ctrl+C to stop both services."
echo "=========================================================="
echo ""

wait
