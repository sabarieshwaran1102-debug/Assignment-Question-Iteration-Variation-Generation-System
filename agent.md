# AMIGO — Agent Development Rules

## 1. Project Scope

AMIGO implements **AMYPO National Hackathon 2026 Problem Statement 8**:
"Assignment Question Iteration & Variation Generation System"

**Version 1.5.0 — Phase 5 Complete.**

The system is fully operational with a React frontend, FastAPI backend, Ollama integration, and 244 passing tests.

---

## 2. Official PS8 Requirements — All Met

| Requirement | Status |
|---|---|
| Accept a seed question | ✅ |
| Selectable domain (≥ 5) | ✅ Physics, EE, Chemistry, CS, Mathematics |
| Generate up to 60 valid variations | ✅ All 5 domains confirmed |
| Preserve learning objective | ✅ 2-tier validator |
| Preserve equivalent difficulty | ✅ ±0.25 tolerance with Bloom-aware scoring |
| Change surface context/scenario | ✅ 8 strategies × 30 scenarios per domain |
| Generate correct answer key for every variation | ✅ Deterministic solver + cross-verification |
| Detect duplicate/near-duplicate questions | ✅ Hybrid 3-signal detector |
| Near-duplicate rate < 10% (accepted set) | ✅ Accepted set is always 100% unique |
| Low-confidence review handling | ✅ Full review queue with approve/reject |
| CSV and JSON export | ✅ Includes domain + question_type |
| Target 60 variations in < 5 minutes | ✅ < 3 seconds in mock mode |
| No paid third-party LLM APIs | ✅ Ollama only |

---

## 3. Mandatory Components — All Implemented

| Component | Implementation |
|---|---|
| Domain Selector & Question Parser | `apps/generator/parser.py`, `apps/generator/seed_analyzer.py` |
| Variation Generation Engine | `apps/generator/variation.py`, `apps/generator/blueprint.py` |
| Difficulty & Equivalence Validator | `apps/evaluator/difficulty.py`, `apps/evaluator/specialized.py` |
| Duplicate / Near-Duplicate Detector | `apps/evaluator/duplicate.py` |
| Automated Answer Key Generator | `apps/generator/solver.py`, `apps/generator/answer.py` |
| Bulk Export Module | `apps/api/routes.py` (CSV + JSON endpoints) |
| Low-Confidence Review Queue | `apps/api/routes.py`, `apps/api/repository.py`, `apps/api/models.py` |

---

## 4. Architecture Rules

### Module boundaries (DO NOT CROSS)

- **Generator** — no database persistence, no direct HTTP calls
- **Evaluator** — independently testable, no LLM calls
- **Orchestrator** — no provider-specific code, coordinates only
- **API** — owns persistence and HTTP; calls orchestrator interface
- **Frontend** — communicates through the API only; no generation logic in React

### Project structure

```
apps/api/           HTTP layer, DB, DI
apps/generator/     Generation pipeline
apps/evaluator/     Quality validators
apps/orchestrator/  Workflow coordination
packages/schemas/   Pydantic contracts
packages/common/    Providers, config, exceptions
FRONTEND/           React SPA
tests/              All test files
docs/               Architecture + status
data/               SQLite + fine-tuning dataset
```

---

## 5. Model Abstraction

**Always use interfaces.** Never instantiate providers directly in business logic.

```python
# Correct
llm: LLMProvider = get_llm_provider()   # from dependencies.py

# Wrong
llm = LocalLLMProvider()   # only in dependencies.py
```

Supported implementations:
- `MockLLMProvider` — deterministic, offline (testing/CI)
- `LocalLLMProvider` — Ollama HTTP (production), `qwen3:4b`
- `MockEmbeddingProvider` — 64-dim trigram hash (testing/CI)
- `OllamaEmbeddingProvider` — Nomic Embed Text 768-dim (production)

**Never silently fall back from local to mock.** `get_embedding_provider()` raises `ProviderError` if `LLM_PROVIDER=local` with `EMBEDDING_PROVIDER=mock`.

---

## 6. Qwen 3 4B Specific Rules

- Always send `"think": false` in generate payloads to suppress `<think>` reasoning blocks
- Use `format: "json"` for structured generation — Qwen 3 returns clean JSON in this mode
- Detect schema-wrapper responses: if the model returns `{"properties": ..., "type": "object"}` instead of a populated instance, retry
- Strip any residual `<think>…</think>` blocks with `_strip_think_blocks()` from `local_provider.py`
- Use `is_available()` to check model presence before operations — it probes `/api/tags`

---

## 7. Quality Rules

### Never weaken quality thresholds to increase generation counts

- `duplicate_threshold` default: 0.85 — the accepted set is always unique
- `equivalence_tolerance` default: 0.25 — difficulty must be preserved
- `max_regeneration_attempts` default: 12 — enough headroom for 60-variation target

### The duplicate_rate field

`duplicate_rate` in the API response = duplicates_rejected / total_generated (all retry candidates).
It is NOT the fraction of the accepted set that are duplicates.
The accepted set is always 100% unique — verified by all tests.

### Every variation must have

- `question` — non-empty string
- `answer_key` — non-empty, with explanation
- `difficulty` — float 0.0–1.0

---

## 8. API Compatibility

The PS8 contract must not change:

```json
// POST /api/v1/generate request
{ "seed_question": "...", "domain": "...", "count": 60 }

// POST /api/v1/generate response
{ "variations": [{ "question": "...", "answer_key": "...", "difficulty": 0.0 }], "duplicate_rate": 0.0 }
```

Additional endpoints and query parameters (`question_type`, assessment endpoint) are additive and backward-compatible.

---

## 9. Testing Rules

- Never delete existing tests
- Every new feature needs tests
- Keep mock tests and Ollama integration tests in separate files
- Use `@pytest.mark.skipif` / `skip_no_qwen3` for Ollama-dependent tests — not `pytest.skip()` unconditionally
- Never fabricate real-model test results

**Current test suite:** 244 pytest + 51 endpoint tests, all passing

---

## 10. Development Rules

Before modifying any file:
1. Read the existing implementation
2. Understand the interface contract
3. Keep changes within the requested module
4. Do not modify unrelated files

Never create:
- Pseudocode presented as implementation
- TODO-only implementations
- Hard-coded question lists (beyond scenario tables)
- Fake AI/model claims
- Unnecessary dependencies

---

## 11. Frontend Rules

- All pages communicate via `/api/v1/*` only
- Use `useApi<T>(fn, deps)` hook for data fetching
- Use `ApiError` from `api/client.ts` for error handling
- No inline `fetch()` calls outside `api/client.ts`
- The Vite dev server proxies `/api/*` to `http://localhost:8000`
- Never put generation logic in React components

---

## 12. Priority Order

1. Official PS8 requirements
2. Correctness (never fabricate)
3. Evaluation quality (never weaken gates)
4. Maintainable architecture
5. Performance
6. UI polish

---

## 13. Quick Commands

```powershell
# Start full stack (mock mode)
.venv\Scripts\uvicorn apps.api.main:app --host 0.0.0.0 --port 8000 --reload
# (separate terminal)
cd FRONTEND && npm run dev

# Start full stack (real Ollama)
.\start.ps1 -Mode local

# Run pytest suite
.venv\Scripts\python.exe -m pytest tests/ --ignore=tests/test_ollama_integration.py -q

# Run endpoint tests (both servers must be running)
.\test_all_endpoints.ps1

# Check health
Invoke-RestMethod "http://localhost:8000/api/v1/health"
```
