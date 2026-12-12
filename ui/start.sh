#!/usr/bin/env bash
# Start the API (port 8000) and the web UI (port 3000). Ctrl-C stops both.
set -e
cd "$(dirname "$0")/.."
python3 -m pip show fastapi >/dev/null 2>&1 || python3 -m pip install -q fastapi uvicorn
(cd ui/web && [ -d node_modules ] || npm install --silent)
(cd ui/web && [ -d .next ] || npx next build)
python3 -m uvicorn ui.api.app:app --port 8000 & API=$!
(cd ui/web && npx next start -p 3000) & WEB=$!
trap 'kill $API $WEB' INT TERM
wait
