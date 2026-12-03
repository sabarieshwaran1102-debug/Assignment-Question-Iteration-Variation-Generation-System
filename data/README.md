# data/

Runtime data files produced and consumed by the AMIGO backend.

| File / Folder | Description |
|---|---|
| `amigo.db` | SQLite database — generation runs, question variations, review items |
| `fine_tuning_dataset.jsonl` | Append-only JSONL log of every generation trajectory (accepted + rejected) for future model fine-tuning |
| `evaluation_report.json` | Last mock evaluation report (domain coverage, acceptance rates, duplicate rates) |
| `golden/seed_questions.json` | Curated seed questions used for reproducible evaluation runs |
| `phase2_results/` | Phase 2 benchmark results (CSV + JSON) |

## Database tables

```
generation_runs         — one row per POST /generate call
question_variations     — one row per accepted variation
review_items            — one row per low-confidence candidate
```

Schema migrations are applied automatically at API startup.  
New columns are added with `ALTER TABLE … ADD COLUMN` — existing data is never deleted.

## fine_tuning_dataset.jsonl

Each line is a JSON object with:
- `seed_question` — original seed
- `blueprint` — variation blueprint (domain, formula, parameters)
- `generated_question` — LLM output
- `accepted` — bool (passed all quality gates)
- `rejection_reasons` — list of reason strings if rejected
- `evaluator_scores` — difficulty, objective, Bloom, duplicate scores
- `answer_correctness` — bool
- `duplicate_score` — similarity to nearest existing variation
- `bloom_level` — classified Bloom taxonomy level
- `timestamp` — Unix timestamp

## Notes

- `amigo.db` is tracked in git for reference but should be excluded from production deployments
- `fine_tuning_dataset.jsonl` grows with every generation run
- Do not manually edit `amigo.db` — use the API or the repository layer
