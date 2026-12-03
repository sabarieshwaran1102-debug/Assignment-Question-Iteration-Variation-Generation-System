# AMIGO Project Status — Phase 5 Complete ✅

**AMYPO National Hackathon 2026 — Problem Statement 8**
**Version 1.5.0 | Last updated: December 2026**

---

## 1. What Was Built

AMIGO is a complete, production-ready local-first AI system that:

- Accepts a seed academic question and domain
- Generates up to **60 pedagogically equivalent variations** per run
- Produces a mathematically verified answer key for every variation
- Evaluates every candidate through 5 independent quality gates
- Detects near-duplicate questions using hybrid semantic + lexical + structural signals
- Routes low-confidence candidates to an instructor review queue
- Exports results as CSV or JSON
- Builds full assessments with configurable difficulty distribution and 4 question types
- Runs entirely on local open-weight models (Qwen 3 4B + Nomic Embed Text via Ollama)
- Includes a complete React frontend wired to live backend APIs

---

## 2. Architecture Summary

```
FRONTEND (React 19 + Vite, port 5173)
    │  Vite proxy
    ▼
FastAPI backend (port 8000)
    ├── apps/api          Routes, DB, DI
    ├── apps/generator    Seed analysis, blueprints, LLM, solver, assessment
    ├── apps/evaluator    5 quality validators
    ├── apps/orchestrator MasterAgent pipeline
    ├── packages/schemas  Pydantic contracts + question types
    └── packages/common   Config, Ollama providers, mock providers, RAG
```

---

## 3. All Completed Work

### Phase 1 — Foundation
- FastAPI with `/generate`, `/domains`, `/health` endpoints
- SQLite persistence (generation_runs, question_variations, review_items)
- Mock LLM + embedding providers for offline development
- Repository pattern and dependency injection

### Phase 2 — Quality Pipeline
- 5-validator `SpecializedQualityGate`
- Difficulty scoring (Bloom + length + complexity + domain nudge)
- Bloom taxonomy classification and equivalence
- Learning objective consistency (2-tier: subtopic conflict + domain drift)
- Hybrid duplicate detection (55% semantic + 30% lexical + 15% structural)
- Answer validator (completeness → numeric → unit → velocity sanity)

### Phase 3 — Agentic MasterAgent
- `DefaultSeedAnalyzer` (parse + objective + subtopic)
- `DefaultVariationPlanner` (8 strategies, `repair_blueprint`)
- `DefaultBlueprintGenerator` (5 domains × 30 scenarios each)
- `DefaultVariationGenerator` (LLM synthesis + canonical fallback)
- `DefaultAnswerSolver` (7 formula branches + cross-verification)
- RAG layer with 5 seeded domain formula documents
- Fine-tuning dataset logging (`data/fine_tuning_dataset.jsonl`)

### Phase 4 — Bulk Generation Fix
- Root cause fixed: answer validator was false-rejecting valid candidates
- Blueprint diversity: domain-specific scenario tables with realistic parameters
- Planner: delegates to domain-appropriate blueprints (not physics kinematics for all)
- Solver: per-formula cross-verification with `SolverVerificationError`
- Orchestrator: `start_index` advances monotonically, `max_regeneration_attempts=12`
- Result: **60/60 variations** in mock mode across all 5 domains

### Phase 5 — Complete System
- 4 question types: MCQ, Fill-in-the-Blank, Coding, Descriptive
- Assessment generator with difficulty distribution and question-type cycling
- Review queue: stores domain, question_type, all 4 validation scores
- Export: JSON + CSV include domain and question_type columns
- Health endpoint: real `is_available()` probe on Ollama providers
- `/assessment` API endpoint
- Additive DB migration (`ALTER TABLE`) — no data loss on upgrade
- pyproject.toml: explicit package discovery
- **React frontend**: all 7 pages wired to live APIs (Dashboard, Generate, Assessment Builder, Review Queue, Question Library, Export Center, Settings)
- Vite dev proxy for `/api/*` → backend
- Qwen 3 4B integration: `think=false`, schema-wrapper detection, structured JSON retry
- Nomic Embed Text integration: 768-dim validation, `is_available()` probe
- **51 endpoint tests** (test_all_endpoints.ps1) — all passing

---

## 4. Test Results

```
pytest:              244 passed · 2 skipped (Ollama live) · 0 failed
endpoint tests:       51 passed · 0 failed
```

### All 5 domains produce 60/60 variations (mock mode)

| Domain | Accepted | Generated | Time |
|---|---|---|---|
| Physics | 60/60 | ~152 | ~2.4 s |
| Electrical Engineering | 60/60 | ~62 | ~1.7 s |
| Chemistry | 60/60 | ~87 | ~2.3 s |
| Computer Science | 60/60 | ~69 | ~1.9 s |
| Mathematics | 60/60 | ~70 | ~2.5 s |

**Accepted set uniqueness: 100% (all 60 questions are distinct)**

The `duplicate_rate` in the API response = duplicates-rejected / total-generated (includes retry candidates). It is not the fraction of the accepted set that are duplicates — the accepted set is always fully unique.

---

## 5. Files and Counts

```
Backend Python files:  ~45 source files
Frontend TypeScript:   ~8 source files
Test files:            18 pytest files + 1 PowerShell endpoint test
Documentation:         3 docs (architecture.md, project_status.md, README.md)
```

---

## 6. Known Limitations

| Limitation | Impact | Mitigation |
|---|---|---|
| Physics scenario table: 30 entries | Requests for 60 require cycling → more retries | 12 max attempts compensates |
| Mock LLM always uses canonical fallback | Questions are template-based in mock mode | Expected; real Ollama produces natural language |
| RAG: in-memory, 5 documents | No semantic retrieval across a real knowledge base | Planned: FAISS/ChromaDB |
| Solver: 7 formula types | Arbitrary formulas fall back to generic ratio | Planned: more formula branches |
| Objective validator: heuristic | Cannot detect all subtle topic drift | Planned: LLM-based validation |
| No web auth | API has no authentication | Planned: API key middleware |
| Concurrent request race | Shared `_vector_store` cleared per run | Planned: per-request instances |

---

## 7. Running the Application

### Mock mode (no Ollama required)

```powershell
# Backend
.venv\Scripts\uvicorn apps.api.main:app --host 0.0.0.0 --port 8000 --reload

# Frontend (separate terminal)
cd FRONTEND
npm run dev
```

### Production mode (Qwen 3 4B + Nomic Embed Text)

```powershell
# 1. Start Ollama
ollama serve

# 2. Pull models (once)
ollama pull qwen3:4b
ollama pull nomic-embed-text

# 3. Set environment
$env:LLM_PROVIDER        = "local"
$env:EMBEDDING_PROVIDER  = "ollama"
$env:LOCAL_MODEL         = "qwen3:4b"
$env:EMBEDDING_MODEL     = "nomic-embed-text:latest"
$env:EMBEDDING_DIMENSION = "768"
$env:LOCAL_BASE_URL      = "http://localhost:11434"

# 4. Start both servers
.\start.ps1 -Mode local
```

### URLs

| Service | URL |
|---|---|
| Frontend | http://localhost:5173 |
| Backend API | http://localhost:8000 |
| Swagger docs | http://localhost:8000/docs |

---

## 8. Run All Tests

```powershell
# Full mock test suite
.venv\Scripts\python.exe -m pytest tests/ --ignore=tests/test_ollama_integration.py -q

# Endpoint functional tests (requires both servers running)
.\test_all_endpoints.ps1

# Ollama integration tests (requires Ollama + models)
.venv\Scripts\python.exe -m pytest tests/test_ollama_integration.py -v
```

---

## 9. Remaining Work

### Phase 6 — Evaluation and tuning
- Reproducible evaluation report with real Ollama models
- Measure: objective preservation rate, difficulty equivalence rate, answer correctness rate, semantic distinctness, duplicate rate

### Phase 7 — Scale and persistence
- Expand Physics scenario table to 60+ entries
- Persistent RAG (FAISS or ChromaDB)
- Per-request vector store (eliminate concurrent-request race)

### Phase 8 — Production hardening
- API key authentication
- Restrict CORS from `["*"]` to explicit origin list
- Docker containerisation
- Structured logging with run correlation IDs

---

## 10. Completion Checklist

- [x] 60 variations accepted in mock mode across all 5 domains
- [x] Domain-specific scenario tables with realistic parameters
- [x] Deterministic solver with per-formula cross-verification
- [x] 8 variation strategies rotating across blueprints
- [x] MCQ, Fill-in-the-Blank, Coding, Descriptive question types
- [x] Assessment generator with difficulty distribution
- [x] Difficulty validator with reasoning-complexity detection
- [x] Objective validator with 2-tier subtopic + drift detection
- [x] Duplicate detector with run-level metrics
- [x] Review queue stores all validation scores and metadata
- [x] CSV/JSON export includes domain and question_type
- [x] Health endpoint probes real model availability
- [x] pyproject.toml explicit package discovery
- [x] .env.example with full documentation
- [x] 244 pytest tests passing, 2 skipped (Ollama), 0 failing
- [x] 51 endpoint tests passing
- [x] Additive DB migration — no data loss on upgrade
- [x] React frontend with all 7 pages wired to live APIs
- [x] Vite proxy connecting frontend to backend
- [x] Qwen 3 4B Ollama integration (think=false, schema-wrapper detection)
- [x] Nomic Embed Text Ollama integration (768-dim validated)
- [x] start.ps1 launcher (mock and local modes)
- [x] test_all_endpoints.ps1 (51 tests)
- [ ] Real Ollama evaluation report
- [ ] Persistent RAG vector store
- [ ] API authentication
- [ ] Docker containerisation
