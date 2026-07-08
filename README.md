# POC1 — Single-Agent Travel Assistant

A runnable proof-of-concept: one AI agent (on **Ollama Cloud**, free tier) that searches flights & hotels by calling a FastAPI backend, which pulls from PostgreSQL. The agent can propose a booking; the actual booking is a separate, confirmed, deterministic step.

```
user text → agent (Ollama Cloud) → tool → FastAPI → PostgreSQL
                                                   ↑
                        POST /book (confirmed=true) — separate, safe path
```

This is the `POC1` branch of the `multi agent orchestration` repo — the single-agent baseline before the multi-agent upgrade.

## What's inside

| File | Role |
|------|------|
| `app/database.py` | Postgres tables (`flights`, `hotels`, `bookings`) + seed data |
| `app/main.py` | FastAPI: `/flights`, `/hotels` (search) and `/book`, `/bookings` |
| `app/llm.py` | Ollama Cloud client (uses your free API key) |
| `app/agent.py` | Single agent + tools that wrap the API |
| `.env.example` | copy to `.env` and fill in |
| `.vscode/` | run/debug configs for VS Code |

---

## Setup (VS Code)

### 1. Clone the branch
```bash
git clone -b POC1 <your-repo-url>
cd <repo>
```

### 2. Create a virtual environment
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Get your FREE Ollama Cloud API key
1. Sign up at https://ollama.com (no credit card)
2. Create a key at https://ollama.com/settings/keys

### 5. Configure environment
```bash
cp .env.example .env      # Windows: copy .env.example .env
```
Edit `.env` and paste your `OLLAMA_API_KEY`. Set your `DATABASE_URL` too.

### 6. Set up PostgreSQL
```bash
createdb travel
python -m app.database        # creates tables + seeds sample data
```

---

## Run

**Terminal 1 — the API:**
```bash
uvicorn app.main:app --reload
```
Test it in the browser / Postman:
- http://localhost:8000/docs
- http://localhost:8000/flights?city_from=Delhi&city_to=Goa&max_price=5000
- http://localhost:8000/hotels?city=Goa&cheapest_only=true

**Terminal 2 — the agent:**
```bash
python -m app.agent
# or ask your own:
python -m app.agent "cheap flight Delhi to Goa and a budget hotel in Goa"
```

In VS Code you can also use the Run/Debug panel — two configs are provided: "Run API (uvicorn)" and "Run Agent".

---

## Booking (safe by design)

The agent **never books on its own**. It searches and proposes; you confirm.

```
POST http://localhost:8000/book
{
  "item_type": "flight",
  "item_id": 3,
  "confirmed": true,
  "idempotency_key": "me-2026-07-01-flight3"
}
```

Safeguards on `/book`:
- **Confirmation gate** — `confirmed` must be `true`, else `400`.
- **Idempotency** — same `idempotency_key` returns the existing booking (no double-book).
- **Price-lock** — price is read from the DB, not the request (no hallucinated prices).

---

## Notes

- **Model**: default is `gpt-oss:120b` on Ollama Cloud. Change `OLLAMA_MODEL` in `.env` to any available cloud model.
- **Free tier**: Ollama Cloud's free tier has session/weekly limits that reset periodically — fine for a POC.

---

## POC2 — smart orchestration + interactive CLI

Built on the `POC2` branch, on top of the multi-agent baseline (Flight / Hotel / RAG / Orchestration agents, semantic cache, conversation memory, PGVector). Nothing below changes existing behaviour or APIs — it only makes tool loading smarter and adds a CLI.

| New file | Role |
|------|------|
| `app/router.py` | Lightweight, mostly-rule-based domain router. Inspects a query and returns which domain(s) (`flight`, `hotel`, `rag`) are relevant, before the orchestrator runs. Defaults to "all domains" when nothing matches, so nothing regresses from POC1. |
| `app/tool_registry.py` | Central registry of specialist tools (name, domain, description, callable). The orchestrator asks for tools by domain instead of importing every agent tool directly. Adding a new domain is one `register_tool()` call. |
| `chat.py` | Interactive REPL: `python chat.py`. Reuses `app.agent.ask()` end to end — no duplicated orchestration logic. |

```bash
python chat.py
> Find cheapest flight
> Book hotel
> What's baggage policy?
> Book both
> exit
```

`app/agent.py` now calls the router before building the orchestration executor, so a flight-only question only loads `flight_agent_tool`, a hotel question only loads `hotel_agent_tool`, and so on — instead of always exposing all three tools as in POC1.

---

## Push this branch to GitHub

If you're setting up the repo for the first time:
```bash
git add .
git commit -m "POC1: single-agent travel assistant on Ollama Cloud"
git remote add origin <your-repo-url>   # if not already set
git push -u origin POC1
```

If the repo already exists locally, just:
```bash
git checkout -b POC1
git add .
git commit -m "POC1: single-agent travel assistant on Ollama Cloud"
git push -u origin POC1
```
