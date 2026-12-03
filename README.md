# AMIGO — Assignment Question Iteration & Variation Generation

**AMYPO National Hackathon 2026 — Problem Statement 8**
**Version 1.5.0**

A full-stack AI-powered academic question variation generator.  
Accepts one seed question → generates up to 60 pedagically equivalent variations with verified answer keys.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python 3.10+, FastAPI, SQLAlchemy, SQLite |
| Frontend | React 19, Vite 8, Tailwind CSS v4, TypeScript |
| AI — Generation | Qwen 3 4B via Ollama (`qwen3:4b`) |
| AI — Embeddings | Nomic Embed Text via Ollama (`nomic-embed-text`) |
| Offline / Testing | Deterministic mock providers (no Ollama required) |

---

## Features

| Feature | Status |
|---|---|
| Generate up to 60 question variations | ✅ All 5 domains |
| 5 quality gates (objective, Bloom, answer, difficulty, duplicate) | ✅ |
| 4 question types (MCQ, Fill-in-Blank, Coding, Descriptive) | ✅ |
| Assessment builder with difficulty distribution | ✅ |
| Deterministic answer solver with cross-verification | ✅ |
| Hybrid duplicate detection (semantic + lexical + structural) | ✅ |
| Low-confidence review queue with approve/reject | ✅ |
| CSV and JSON bulk export | ✅ |
| React frontend — 7 pages wired to live APIs | ✅ |
| Qwen 3 4B + Nomic Embed Text (Ollama) integration | ✅ |
| Mock providers for offline testing | ✅ |
| SQLite persistence | ✅ |
| 244 pytest + 51 endpoint tests | ✅ |

---

## Project Structure

```
AMYPO 1/
├── apps/
│   ├── api/              FastAPI routes, SQLite, repository, DI
│   ├── evaluator/        5 quality validators
│   ├── generator/        Seed analysis, blueprints, solver, assessment
│   └── orchestrator/     MasterAgent pipeline
├── packages/
│   ├── common/           Config, Ollama providers, mock providers, RAG
│   └── schemas/          Pydantic contracts + question-type schemas
├── FRONTEND/             React 19 + Vite frontend
│   └── src/
│       ├── api/          Typed API client + useApi hook
│       └── App.tsx       All 7 pages
├── tests/                244 pytest tests
├── data/                 SQLite DB, fine-tuning dataset
├── docs/                 Architecture + project status
├── start.ps1             One-command full-stack launcher
├── test_all_endpoints.ps1 51 live endpoint tests
└── .env.example          Environment variable reference
```

---

## Quick Start — Mock Mode (no Ollama required)

### 1. Clone and set up Python environment

```powershell
git clone https://github.com/sabarieshwaran1102-debug/Assignment-Question-Iteration-Variation-Generation-System.git
cd "Assignment-Question-Iteration-Variation-Generation-System"

python -m venv .venv
.venv\Scripts\activate
pip install fastapi "uvicorn[standard]" pydantic sqlalchemy numpy httpx
```

### 2. Install frontend dependencies

```powershell
cd FRONTEND
npm install
cd ..
```

### 3. Start the application

```powershell
# Terminal 1 — Backend
.venv\Scripts\uvicorn apps.api.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2 — Frontend
cd FRONTEND
npm run dev
```

Open **http://localhost:5173** in your browser.

---

## Production Mode — Qwen 3 4B + Nomic Embed Text

### 1. Install Ollama

Download from [ollama.com](https://ollama.com), then:

```powershell
ollama serve
```

### 2. Pull the models (one-time, ~3 GB total)

```powershell
ollama pull qwen3:4b
ollama pull nomic-embed-text
```

### 3. Launch with real models

```powershell
.\start.ps1 -Mode local
```

Or set environment variables manually:

```powershell
$env:LLM_PROVIDER        = "local"
$env:EMBEDDING_PROVIDER  = "ollama"
$env:LOCAL_MODEL         = "qwen3:4b"
$env:EMBEDDING_MODEL     = "nomic-embed-text:latest"
$env:EMBEDDING_DIMENSION = "768"
$env:LOCAL_BASE_URL      = "http://localhost:11434"

.venv\Scripts\uvicorn apps.api.main:app --host 0.0.0.0 --port 8000 --reload
```

---

## API Reference

### POST /api/v1/generate

Generate question variations from a seed question.

**Request:**
```json
{
  "seed_question": "A car travels 300m in 15 seconds. Calculate its velocity.",
  "domain": "Physics",
  "count": 60,
  "target_difficulty": 0.5
}
```

**Query parameters:**
- `question_type` — optional: `quantitative` | `mcq` | `fill_blank` | `coding` | `descriptive`

**Response:**
```json
{
  "variations": [
    {
      "question": "A cyclist covers 240 m in 12 s. Calculate the velocity.",
      "answer_key": "20 m/s\nExplanation: v = d/t = 240/12 = 20 m/s.",
      "difficulty": 0.5
    }
  ],
  "duplicate_rate": 0.44
}
```

> **Note on `duplicate_rate`:** This is `duplicates_rejected / total_generated` across all retry attempts — not the fraction of the accepted set that are duplicates. The accepted set is always 100% unique.

### POST /api/v1/assessment

Build a complete assessment with configurable difficulty and question types.

```json
{
  "domain": "Physics",
  "topic": "Kinematics",
  "total_questions": 20,
  "difficulty_distribution": { "easy": 0.3, "medium": 0.5, "hard": 0.2 },
  "question_types": ["mcq", "fill_blank", "coding", "descriptive"],
  "bloom_level": "Apply"
}
```

### GET /api/v1/health

Returns actual provider status via `is_available()` probe:

```json
{
  "status": "healthy",
  "version": "1.5.0",
  "providers": {
    "llm_provider": "local",
    "llm_model": "qwen3:4b",
    "llm_status": "available",
    "embedding_provider": "ollama",
    "embedding_model": "nomic-embed-text:latest",
    "embedding_status": "available"
  },
  "database": "ok"
}
```

### Other endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/v1/domains` | 5 selectable domains |
| `GET` | `/api/v1/reviews` | Review queue (`?status=pending\|approved\|rejected`) |
| `PATCH` | `/api/v1/reviews/{id}?status=...` | Approve / reject |
| `GET` | `/api/v1/runs/{id}/export/json` | Export as JSON |
| `GET` | `/api/v1/runs/{id}/export/csv` | Export as CSV |

Interactive Swagger docs: **http://localhost:8000/docs**

---

## Supported Domains

| Domain | Formula | Parameters |
|---|---|---|
| Physics | `v = d / t` | distance (m), time (s) |
| Electrical Engineering | `V = I × R` | current (A), resistance (Ω) |
| Chemistry | `yield% = actual/theoretical × 100` | actual (g), theoretical (g) |
| Computer Science | `T(n) = c × n × log₂(n)` | input size, constant |
| Mathematics | `result = A / B` | parameter_a, parameter_b |

---

## Question Types

| Type | Description |
|---|---|
| Quantitative | Open-ended calculation with step-by-step answer key |
| MCQ | 4-option multiple choice with deterministic distractors |
| Fill-in-the-Blank | Blank-marker question with acceptable answer variants |
| Coding | Function implementation with test cases and constraints |
| Descriptive | Long-form with model answer and 4-criterion marking rubric |

---

## Running Tests

```powershell
# Full pytest suite (mock mode — no Ollama required)
.venv\Scripts\python.exe -m pytest tests/ --ignore=tests/test_ollama_integration.py -q

# Endpoint functional tests (requires both servers running)
.\test_all_endpoints.ps1

# Ollama integration tests (requires running Ollama + models)
.venv\Scripts\python.exe -m pytest tests/test_ollama_integration.py -v
```

**Expected results:**
- pytest: `244 passed, 2 skipped, 0 failed`
- endpoint tests: `51 passed, 0 failed`

---

## Environment Variables

See `.env.example` for the complete reference.

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `mock` | `mock` or `local` (Ollama) |
| `LOCAL_MODEL` | `qwen3:4b` | Ollama generation model |
| `EMBEDDING_PROVIDER` | `mock` | `mock` or `ollama` |
| `EMBEDDING_MODEL` | `nomic-embed-text:latest` | Ollama embedding model |
| `LOCAL_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `LLM_TIMEOUT` | `180.0` | Ollama request timeout (seconds) |
| `DUPLICATE_THRESHOLD` | `0.85` | Near-duplicate rejection threshold |
| `MAX_REGENERATION_ATTEMPTS` | `12` | Generation retry limit |

---

## Frontend Pages

| Page | Description |
|---|---|
| Dashboard | Live API/provider status, pending review count, domain coverage |
| Generate | Form → `POST /generate` → real-time variation preview + export |
| Assessment Builder | 3-step wizard → `POST /assessment` → export |
| Review Queue | Live review items with approve/reject workflow |
| Question Library | Searchable local question examples |
| Export Center | Instructions and links to generate + assessment |
| Settings & Health | Live Ollama provider status, DB health, theme switcher |

---

## License

MIT — See repository for details.
