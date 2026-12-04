#!/usr/bin/env bash
# One-time setup on macOS (safe to re-run). From the project folder:
#     ./scripts/setup_mac.sh
set -euo pipefail
cd "$(dirname "$0")/.."

say()  { printf "\n\033[1m==> %s\033[0m\n" "$*"; }
have() { command -v "$1" >/dev/null 2>&1; }

if ! have brew; then
  echo "Homebrew is required: https://brew.sh"; exit 1
fi
BREW_PREFIX="$(brew --prefix)"

say "Python 3.12 (the pinned packages don't support 3.14 yet)"
PY=""
for candidate in python3.12 python3.13 "$BREW_PREFIX/opt/python@3.12/bin/python3.12"; do
  if have "$candidate"; then PY="$candidate"; break; fi
done
if [ -z "$PY" ]; then
  brew install python@3.12
  PY="$BREW_PREFIX/opt/python@3.12/bin/python3.12"
fi
echo "using $($PY --version)"

say "PostgreSQL 17 + pgvector"
brew list postgresql@17 >/dev/null 2>&1 || brew install postgresql@17
brew list pgvector      >/dev/null 2>&1 || brew install pgvector
brew services start postgresql@17 >/dev/null 2>&1 || true
PG_BIN="$BREW_PREFIX/opt/postgresql@17/bin"
for _ in $(seq 1 20); do "$PG_BIN/pg_isready" -q -h localhost && break; sleep 1; done
"$PG_BIN/psql" -h localhost -d postgres -tAc "SELECT 1 FROM pg_database WHERE datname='travel'" | grep -q 1 \
  || "$PG_BIN/createdb" -h localhost travel
"$PG_BIN/psql" -h localhost -d postgres -tAc "SELECT 1 FROM pg_database WHERE datname='travel_test'" | grep -q 1 \
  || "$PG_BIN/createdb" -h localhost travel_test
echo "databases: travel, travel_test"

say "Ollama (local embeddings)"
if ! have ollama; then
  brew install --cask ollama || brew install ollama
fi
if ! curl -s -o /dev/null http://127.0.0.1:11434/; then
  open -a Ollama 2>/dev/null || (nohup ollama serve >/tmp/ollama.log 2>&1 &)
  for _ in $(seq 1 30); do curl -s -o /dev/null http://127.0.0.1:11434/ && break; sleep 1; done
fi
ollama pull embeddinggemma

say "Python virtual environment"
[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/python -m pip install -q -r requirements-dev.txt

say ".env"
.venv/bin/python -m app.config init
grep -q '^DATABASE_URL=postgresql://postgres:postgres@' .env && \
  sed -i '' "s#^DATABASE_URL=.*#DATABASE_URL=postgresql://$(whoami)@localhost:5432/travel#" .env || true

say "Database tables + knowledge base"
.venv/bin/python -m app.database
.venv/bin/python -m app.database_pgvector

say "Health check"
.venv/bin/python -m app.doctor || true
echo
echo "Next: ./scripts/run.sh"
