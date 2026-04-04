#!/bin/sh
set -e
cd /app
uv run python -m db.seed || true
exec uv run uvicorn api.main:app --host 0.0.0.0 --port 8000
