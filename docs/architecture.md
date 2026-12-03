# AMIGO — Architecture Reference

**Version 1.5.0 — AMYPO National Hackathon 2026, Problem Statement 8**

---

## 1. System Overview

AMIGO is a full-stack AI-powered academic question variation generator.

```
Browser (React 19 + Vite)
        │  HTTP  /api/*
        ▼
  FRONTEND (port 5173)
        │  Vite proxy
        ▼
  FastAPI backend (port 8000)
        │
        ├─ /api/v1/generate    → MasterAgent pipeline
        ├─ /api/v1/assessment  → AssessmentGenerator
        ├─ /api/v1/reviews     → Review queue CRUD
        ├─ /api/v1/domains     → Domain list
        ├─ /api/v1/health      → Live provider status
        └─ /api/v1/runs/{id}/export/{format}
        │
        ├─ SQLite (data/amigo.db)
        ├─ Ollama (qwen3:4b)        — optional, default: mock
        └─ Ollama (nomic-embed-text) — optional, default: mock
```

### Core generation pipeline

```
Seed Question
     │
     ▼
┌─────────────────────────────────────────────────────────────┐
│                        MasterAgent                          │
│                   (apps/orchestrator/agent.py)              │
│                                                             │
│  1. DefaultSeedAnalyzer                                     │
│     parse → objective → subtopic → SeedQuestionAnalysis     │
│                                                             │
│  2. DefaultKnowledgeContextProvider (in-memory RAG)         │
│     top-3 domain formula documents                          │
│                                                             │
│  3. Loop (up to 12 attempts)                                │
│     ├─ DefaultVariationPlanner → VariationBlueprint × N     │
│     ├─ DefaultVariationGenerator                            │
│     │   ├─ LLM prompt → sanitise → canonical fallback       │
│     │   └─ DefaultAnswerSolver (deterministic + cross-check) │
│     └─ SpecializedQualityGate (5 validators)                │
│         ├─ Objective validator  → accept / reject           │
│         ├─ Bloom evaluator      → accept / reject           │
│         ├─ Answer validator     → accept / reject           │
│         ├─ Difficulty validator → accept / route to review  │
│         └─ Duplicate detector  → accept / reject            │
│                                                             │
│  4. Accepted → vector store + SQLite                        │
│     Rejected + borderline → review queue (SQLite)           │
│     Every trajectory → fine_tuning_dataset.jsonl            │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. Project Structure

```
AMYPO 1/
├── apps/
│   ├── api/              HTTP layer, database, DI wiring
│   ├── evaluator/        5 quality validators
│   ├── generator/        Seed analysis, blueprints, LLM generation, solver, assessment
│   └── orchestrator/     MasterAgent + legacy GenerationOrchestrator
├── packages/
│   ├── common/           Config, providers (mock + Ollama), RAG
│   └── schemas/          Pydantic contracts + question-type schemas
├── FRONTEND/             React 19 + Vite + Tailwind CSS frontend
│   └── src/
│       ├── api/          Typed API client + useApi hook
│       └── App.tsx       All 7 pages wired to live APIs
├── tests/                244 passing, 2 skipped (Ollama live)
├── data/                 SQLite DB + fine-tuning dataset
├── docs/                 Architecture + project status
├── start.ps1             One-command full-stack launcher
├── test_all_endpoints.ps1 51-test endpoint validation script
├── .env.example          Environment variable reference
└── pyproject.toml        Package metadata + dependencies
```

---

## 3. Module Responsibilities

### apps/api

| File | Responsibility |
|---|---|
| `main.py` | FastAPI app v1.5.0, CORS middleware, router mounting |
| `routes.py` | All endpoints: generate, domains, health, reviews, export, assessment |
| `database.py` | SQLite engine, session management, additive `ALTER TABLE` migration on startup |
| `models.py` | ORM tables: `generation_runs`, `question_variations`, `review_items` |
| `repository.py` | CRUD — saves validation scores, domain, question_type on review items |
| `dependencies.py` | DI factory — wires `MasterAgent`; reads settings at call time (not import time) |

### apps/generator

| File | Responsibility |
|---|---|
| `parser.py` | Rule-based seed parsing → `ParsedQuestion` |
| `objective.py` | Template-based objective extraction → `LearningObjective` |
| `seed_analyzer.py` | Parser + objective + subtopic heuristics → `SeedQuestionAnalysis` |
| `blueprint.py` | 5 × 30 domain scenario tables; 8-strategy rotation; `_make_blueprint()` |
| `planner.py` | Routes to `_make_blueprint()` per domain; `repair_blueprint()` on failure |
| `variation.py` | LLM synthesis + `_sanitise_question()` + `_build_canonical_question()` fallback |
| `solver.py` | 7 formula branches (velocity, time, distance, Ohm, yield, complexity, ratio) each with cross-verification |
| `answer.py` | Routes to solver (deterministic) or LLM fallback |
| `question_type_generator.py` | Builds MCQ, FillBlank, Coding, Descriptive from blueprint + AnswerKey |
| `assessment.py` | `AssessmentGenerator.build()` — difficulty distribution + question-type cycling |

### apps/evaluator

| File | Responsibility |
|---|---|
| `difficulty.py` | Bloom base + length/param/reasoning-complexity + domain nudge → 0–1 score |
| `bloom.py` | Keyword classification + ±1-level equivalence check |
| `objective_validator.py` | Tier 1: 11 exclusive subtopic pairs. Tier 2: domain-marker drift detection |
| `answer_validator.py` | 4 stages: completeness → numeric presence → unit consistency → velocity sanity |
| `duplicate.py` | 55% semantic + 30% lexical + 15% structural; `reset_metrics()` / `get_metrics()` |
| `evaluator.py` | `DefaultVariationEvaluator` — legacy orchestrator |
| `specialized.py` | `SpecializedQualityGate` — MasterAgent quality gate (5 checks + Bloom) |

### apps/orchestrator

| File | Responsibility |
|---|---|
| `agent.py` | `MasterAgent` — seed analysis, RAG, planning, monotonic `start_index`, fine-tuning log |
| `pipeline.py` | `GenerationOrchestrator` — legacy simpler pipeline (backward compat) |
| `interfaces.py` | `OrchestratorInterface` abstract base |

### packages/schemas

| File | Responsibility |
|---|---|
| `models.py` | `SeedQuestion`, `VariationBlueprint`, `QuestionVariation`, `GenerationRequest/Response`, `ValidationResult`, `ReviewItem`, `GenerationMetrics`, `AnswerKey`, `DomainInfo` |
| `question_types.py` | `MCQQuestion` (distractor + label validation), `FillBlankQuestion` (blank marker), `CodingQuestion` (test cases), `DescriptiveQuestion` (rubric + total_marks) |

### packages/common

| File | Responsibility |
|---|---|
| `config.py` | `Settings` reads env vars; defaults `LOCAL_MODEL=qwen3:4b`, `EMBEDDING_MODEL=nomic-embed-text:latest` |
| `exceptions.py` | `AMIGOError → ProviderError | ValidationError | EvaluationError | OrchestrationError | ResourceNotFoundError` + `SolverVerificationError` |
| `providers/interfaces.py` | `LLMProvider`, `EmbeddingProvider`, `VectorStore` ABCs |
| `providers/local_provider.py` | Ollama HTTP generation; `think=false` for Qwen 3; schema-wrapper detection; `is_available()` |
| `providers/ollama_embedding_provider.py` | Nomic Embed Text; dimension validation; `is_available()` |
| `providers/mock_provider.py` | Deterministic offline generation (60 scenario rotation); trigram-hash embeddings |
| `rag.py` | `InMemoryKnowledgeRetriever` + `DefaultKnowledgeContextProvider` (5 seeded domain documents) |

### FRONTEND/src

| File | Responsibility |
|---|---|
| `api/client.ts` | Typed `fetch` wrapper — `get`, `post`, `patch`, `getBlob`, `ApiError` |
| `api/types.ts` | TypeScript mirror of all backend Pydantic contracts |
| `api/endpoints.ts` | `fetchHealth`, `fetchDomains`, `generate`, `fetchReviews`, `updateReview`, `buildAssessment`, export helpers |
| `api/useApi.ts` | `useApi<T>(fn, deps)` — loading / error / reload state hook |
| `App.tsx` | All 7 pages wired to live APIs: Dashboard, Generate, Assessment Builder, Review Queue, Question Library, Export Center, Settings & Health |

---

## 4. API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET`  | `/api/v1/health` | Provider status (real probe via `is_available()`), DB health, version |
| `GET`  | `/api/v1/domains` | 5 selectable domains with id, name, description |
| `POST` | `/api/v1/generate` | Generate 1–60 variations; optional `question_type` query param |
| `POST` | `/api/v1/assessment` | Build assessment with difficulty distribution + 4 question types |
| `GET`  | `/api/v1/reviews` | Review queue; optional `?status=pending|approved|rejected` filter |
| `PATCH`| `/api/v1/reviews/{id}?status=...` | Approve / reject / restore to pending |
| `GET`  | `/api/v1/runs/{id}/export/json` | Export run as JSON (includes domain, question_type) |
| `GET`  | `/api/v1/runs/{id}/export/csv` | Export run as CSV (includes domain, question_type) |

---

## 5. Data Flow

### POST /api/v1/generate

```
1. routes.py          validates seed + domain, normalises domain name/ID
2. get_orchestrator() reads settings at call time → creates MasterAgent
3. MasterAgent
   a. clears vector store, embeds seed
   b. SeedAnalyzer: parser → objective → SeedQuestionAnalysis (once, before loop)
   c. KnowledgeContextProvider: top-3 RAG docs
   d. Loop (max 12 attempts, start_index advances monotonically):
      i.  Planner → VariationBlueprint × needed
      ii. VariationGenerator → LLM prompt → sanitise → canonical fallback
      iii.AnswerSolver → deterministic solve + cross-verify
      iv. SpecializedQualityGate → 5 checks → accept / reject
      v.  fine-tuning record appended to data/fine_tuning_dataset.jsonl
4. repository.save_run() → SQLite (runs + variations + review_items)
5. returns GenerationResponse {variations, duplicate_rate}
```

### POST /api/v1/assessment

```
1. routes.py         validates domain
2. AssessmentGenerator.build()
   a. _make_blueprint() per slot (domain scenario table)
   b. DefaultAnswerSolver.solve() per blueprint
   c. QuestionTypeGenerator: MCQ / FillBlank / Coding / Descriptive
3. returns {id, domain, topic, total_questions, difficulty_counts, questions[]}
```

---

## 6. Provider Selection

Provider selection is fully environment-driven. Settings are read at request time, not import time.

```
LLM_PROVIDER=mock   → MockLLMProvider    (offline, deterministic)
LLM_PROVIDER=local  → LocalLLMProvider  (Ollama, qwen3:4b)

EMBEDDING_PROVIDER=mock   → MockEmbeddingProvider    (64-dim trigram hash)
EMBEDDING_PROVIDER=ollama → OllamaEmbeddingProvider (768-dim nomic-embed-text:latest)
```

**Constraint:** `LLM_PROVIDER=local` + `EMBEDDING_PROVIDER=mock` raises `ProviderError` immediately — no silent fallback.

**Qwen 3 specific:** `think=false` is sent on every request to suppress `<think>…</think>` reasoning blocks. `format: json` returns clean JSON without think tags. Schema-wrapper detection catches cases where the model returns the JSON schema structure instead of a populated instance.

---

## 7. Quality Gate

`SpecializedQualityGate.evaluate_candidate()` runs 5 independent checks:

| # | Check | Validator | Fail action |
|---|---|---|---|
| 1 | Learning objective preserved | `DefaultLearningObjectiveConsistencyValidator` | reject |
| 2 | Bloom level equivalent (±1) | `DefaultBloomEvaluator` | reject |
| 3 | Answer key valid | `DefaultAnswerValidator` | reject |
| 4 | Difficulty within ±0.25 | `DefaultDifficultyEquivalenceValidator` | reject (route to review if only failure) |
| 5 | No near-duplicate (threshold 0.85) | `DefaultDuplicateDetector` | reject |

All 5 must pass for `is_valid = True`.

---

## 8. Blueprint System

### Domain scenario tables (30 entries × 5 domains)

| Domain | Formula | Parameters |
|---|---|---|
| Physics | `v = d / t` | distance (m), time (s) |
| Electrical Engineering | `V = I × R` | current (A), resistance (Ω) |
| Chemistry | `yield% = actual/theoretical × 100` | actual (g), theoretical (g) |
| Computer Science | `T(n) = c × n × log₂(n)` | input size (elements), constant |
| Mathematics | `result = A / B` | parameter_a, parameter_b |

### 8 variation strategies (rotate by index % 8)

| Strategy | Description |
|---|---|
| `direct_calculation` | Apply formula directly |
| `real_world_scenario` | Novel entity, same formula |
| `reverse_variable` | Solve for a different variable (Physics: `t = d/v`) |
| `comparison` | Compare two entities |
| `unit_conversion` | Parameters in different units |
| `error_analysis` | Find the mistake |
| `word_problem` | Multi-sentence narrative |
| `constraint_scenario` | Boundary condition variant |

`start_index` advances monotonically across retry attempts so each batch uses fresh scenario positions.

---

## 9. Answer Solver Cross-Verification

Every `DefaultAnswerSolver.solve()` call runs an internal `_verify_*` cross-check:

| Formula | Cross-check |
|---|---|
| `v = d/t` | `_verify_velocity(d, t, v_computed)` |
| `t = d/v` | recompute `v * t`, compare to `d` |
| `d = v*t` | recompute `d/v`, compare to `t` |
| `V = I*R` | `_verify_voltage(I, R, V_computed)` |
| `yield%` | `_verify_yield(actual, theoretical, pct_computed)` |
| `T(n)=c·n·log₂n` | `_verify_complexity(n, c, ops_computed)` |
| `result=A/B` | `_verify_ratio(a, b, r_computed)` |

Tolerance: **1 ppm** relative. Mismatch raises `SolverVerificationError` → candidate routed to review queue.

---

## 10. Database Schema

```
generation_runs
  id UUID, seed_question TEXT, domain VARCHAR(100),
  requested_count INT, accepted_count INT, duplicate_count INT,
  duplicate_rate FLOAT, generation_time_seconds FLOAT, created_at DATETIME

question_variations
  id UUID, run_id FK → generation_runs,
  question TEXT, answer_key TEXT, difficulty FLOAT,
  domain VARCHAR(100), question_type VARCHAR(50), created_at DATETIME

review_items
  id UUID, question_text TEXT, answer_key TEXT,
  difficulty FLOAT, domain VARCHAR(100), question_type VARCHAR(50),
  difficulty_score FLOAT, objective_score FLOAT,
  bloom_score FLOAT, duplicate_score FLOAT,
  reason VARCHAR(500), confidence_score FLOAT,
  status VARCHAR(50) DEFAULT 'pending', created_at DATETIME
```

Schema migrations run on startup via `database._run_migrations()`. Columns are added with `ALTER TABLE … ADD COLUMN` — existing data is never touched.

---

## 11. Duplicate Detection

| Signal | Weight | Implementation |
|---|---|---|
| Semantic similarity | 55 % | Cosine similarity on embedding vectors |
| Lexical similarity | 30 % | SequenceMatcher + Jaccard on number-normalised text |
| Structural similarity | 15 % | Shared numbers, units, and operators |

Default threshold: **0.85** (configurable via `DUPLICATE_THRESHOLD`).

`DefaultDuplicateDetector` tracks `total_checked` / `total_duplicates` / `duplicate_rate` per run. The `duplicate_rate` in the API response reflects candidates-rejected-as-duplicates / total-generated — not a property of the accepted set. All accepted variations are unique.

---

## 12. Frontend Architecture

```
FRONTEND/src/
├── api/
│   ├── client.ts      fetch wrapper (ApiError, get/post/patch/getBlob)
│   ├── types.ts       TypeScript mirror of backend contracts
│   ├── endpoints.ts   all API calls
│   ├── useApi.ts      loading/error/reload hook
│   └── index.ts       barrel export
├── App.tsx            complete SPA — 7 pages
└── index.css          Tailwind v4 + custom CSS variables (light/dark themes)
```

### Pages and their data sources

| Page | Live data |
|---|---|
| Dashboard | `GET /health` + `GET /reviews` (pending count) |
| Generate | `GET /domains` + `POST /generate` + client-side CSV/JSON export |
| Assessment Builder | `GET /domains` + `POST /assessment` + client-side export |
| Review Queue | `GET /reviews` + `PATCH /reviews/{id}` |
| Question Library | Local search over static examples |
| Export Center | Instructions + link to Generate |
| Settings & Health | `GET /health` with real `is_available()` probe |

Vite dev server proxies `/api/*` to `http://localhost:8000` to avoid CORS during development.

---

## 13. Test Coverage

```
244 passed · 2 skipped (Ollama live) · 0 failed
+ 51 endpoint tests (test_all_endpoints.ps1) — all pass
```

| Test file | What is covered |
|---|---|
| `test_schemas.py` | Pydantic model validation |
| `test_providers.py` | Mock provider determinism |
| `test_generator.py` | Parser, objective, variation generator |
| `test_evaluator.py` | Difficulty, duplicate, answer validator |
| `test_semantic_preservation.py` | Objective, numerical consistency, near-duplicates |
| `test_orchestrator.py` | 60-variation workflow (GenerationOrchestrator) |
| `test_phase3_agentic.py` | MasterAgent; all 5 domains × 60 variations; export; duplicate rate |
| `test_api.py` | PS8 endpoint contracts |
| `test_live_verification.py` | End-to-end 10-variation uniqueness |
| `test_local_provider.py` | Ollama provider (skipped without Ollama) |
| `test_question_types.py` | All 4 question type schemas + QuestionTypeGenerator × 5 domains |
| `test_assessment.py` | AssessmentGenerator × all domains, difficulty dist, types, export |
| `test_solver_verification.py` | 150 blueprint-solve tests, cross-verification, edge cases |
| `test_validators_improved.py` | Reasoning-complexity, 2-tier objective, Bloom, answer, duplicate metrics |
| `test_provider_errors.py` | URLError, HTTP 404, empty response, dimension mismatch, is_available |
| `test_api_extended.py` | Health providers block, /assessment, question_type param, export columns |
| `test_local_mode_no_mock.py` | Local mode never instantiates MockLLMProvider; Settings defaults; think-block stripping |
| `test_ollama_integration.py` | Real Qwen 3 4B + Nomic (skipped when Ollama unavailable) |
| `test_all_endpoints.ps1` | 51 live endpoint tests (health, domains, generate, assessment, reviews, export, frontend) |
