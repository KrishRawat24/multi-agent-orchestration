# POC2 — Multi-Agent Travel Assistant

A runnable proof-of-concept: an **Orchestration Agent** (on Ollama Cloud) routes each
request to specialist agents — **Flight**, **Hotel** and **RAG** (knowledge base on
pgvector) — which call a FastAPI backend over PostgreSQL. Bookings never come from the
model: agents only *propose*, and a deterministic step books after you type `confirm`.

```
you ──► chat.py ──► booking lane ── "confirm"/"cancel" ──► POST /book (deterministic)
                      │ (otherwise)
                      ▼
                   router ──► tool registry ──► Orchestration Agent
                                                 ├─ flight_agent_tool ─► /flights
                                                 ├─ hotel_agent_tool  ─► /hotels
                                                 └─ rag_agent_tool    ─► pgvector
                   semantic cache (knowledge answers only) · conversation memory
```

## What's inside

| File | Role |
|------|------|
| `app/config.py` | All settings in one place; `python -m app.config init/check` |
| `app/main.py` | FastAPI: search, `/flights/{id}`, `/hotels/{id}`, `/book`, `/bookings` (API-key protected) |
| `app/database.py` | Tables (`flights`, `hotels`, `bookings`) + seed data + small migrations |
| `app/database_pgvector.py` | RAG knowledge base (pgvector, HNSW index) |
| `app/agent.py` | `ask()` — one chat turn: booking lane → router → orchestrator → cache |
| `app/booking.py` | Pending bookings per session + explicit confirm/cancel detection |
| `app/router.py` | Whole-word keyword router (flight / hotel / rag), optional LLM fallback |
| `app/tool_registry.py` | Registry of specialist tools by domain |
| `app/agents/` | Orchestration, Flight, Hotel, RAG agents (+ shared `base.py`) |
| `app/api_client.py` | The only HTTP client agents use (API key, timeouts, friendly errors) |
| `app/semantic_cache.py` | Cache for knowledge answers (threshold + key-term guard + TTL) |
| `chat.py` | Interactive CLI |
| `tests/` | Unit + end-to-end tests (scripted fake LLM, real API and Postgres) |

---

## Setup (macOS, VS Code)

### 1. Python environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

### 2. PostgreSQL with pgvector
```bash
brew install postgresql@17 pgvector
brew services start postgresql@17
createdb travel
```

### 3. Local Ollama for embeddings
```bash
brew install ollama          # or the app from https://ollama.com/download
ollama serve                 # if the app isn't already running
ollama pull embeddinggemma
```

### 4. Configure
```bash
python -m app.config init    # creates .env with a random API_KEY
```
Edit `.env`: paste your `OLLAMA_API_KEY` (https://ollama.com/settings/keys) and set
`DATABASE_URL` to your Postgres user/password. Then:
```bash
python -m app.config check   # shows what's set / missing (never prints secrets)
python -m app.test_embed     # checks the embedding server
```

---

## Run

**Terminal 1 — API** (creates/migrates tables and seeds data on startup):
```bash
uvicorn app.main:app --reload
```
Swagger UI: http://127.0.0.1:8000/docs → click **Authorize** and paste your `API_KEY`.

**Terminal 2 — chat:**
```bash
python chat.py
> Find the cheapest flight from Delhi to Goa
> Also the cheapest hotel there for 2 nights
> Book both
> confirm
> What's IndiGo's baggage policy?
> exit
```
In VS Code, use the Run/Debug configs: *Run API*, *Run Chat*, *Run Agent*, *Run Tests*.

Set `AGENT_VERBOSE=true` in `.env` to see each agent's tool calls.

---

## Booking (safe by design)

1. A specialist agent calls `propose_*_booking`, which puts the item in your session's
   **pending** list (price read from the database).
2. The assistant prints exactly what is pending and the total.
3. Only your own message `confirm` / `yes` / `book both` books it, through
   `POST /book`; `cancel` / `no` discards it. Pending items expire after 15 minutes.

The model has no tool that books, so nothing it says (or reads in a tool result) can
create a booking. `/book` itself also enforces: confirmation flag, API key, idempotency
(same key → same booking; reused key for a different item → 409), DB price-lock, input
validation.

---

## Tests
```bash
pytest -q                                  # no database needed for most tests
TEST_DATABASE_URL=postgresql://postgres:<pw>@localhost:5432/travel_test pytest -q   # all tests
```
(`createdb travel_test` first.)

## Notes
- **Model**: default `gpt-oss:120b` on Ollama Cloud (`OLLAMA_MODEL` in `.env`). The free
  tier has session/weekly limits.
- **Existing databases** from POC1/POC2 are upgraded automatically (adds
  `bookings.nights`, rebuilds `rag_documents` with a fixed vector size).
- Personal/report files (`*.pdf`, `*.docx`, `*.pptx`, `report_assets/`) are git-ignored.
