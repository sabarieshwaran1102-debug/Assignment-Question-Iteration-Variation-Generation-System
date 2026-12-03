"""
Master Agent / Orchestrator implementation for Phase 4.
Coordinates seed analysis, RAG knowledge retrieval, variation planning, local LLM generation,
deterministic answer solving, specialized evaluation, smart targeted regeneration,
low-confidence review queue routing, bulk export, and fine-tuning dataset recording.

Key design decisions
--------------------
* Seed parsing and objective extraction happen ONCE before the generation loop, not
  on every iteration.  The results never change between attempts; re-running them
  just wastes time and produces identical objects.

* start_index advances monotonically across retry attempts so that each batch gets
  fresh scenario indices from the scenario tables.  Without this, every retry batch
  starts at the same 18-scenario cycle position and produces near-identical questions
  that duplicate-detection will reject.

* max_regeneration_attempts defaults to 12 (raised from 5).  At typical >80 %
  acceptance rates, 12 × needed candidates is more than sufficient to reach 60
  accepted variations; at lower rates the extra headroom avoids premature exit.
"""

import csv
import json
import logging
import os
import time
from typing import List, Tuple, Optional
from uuid import uuid4

from packages.schemas.models import (
    SeedQuestion,
    GenerationRequest,
    GenerationResponse,
    VariationOutput,
    QuestionVariation,
    GenerationMetrics,
    ReviewItem,
    SeedQuestionAnalysis,
    RAGKnowledgeContext,
    FineTuningRecord,
    ValidationResult,
)
from packages.common.providers.interfaces import EmbeddingProvider, VectorStore
from packages.common.config import settings
from packages.common.rag import KnowledgeContextProvider
from apps.generator.seed_analyzer import SeedAnalyzer
from apps.generator.planner import VariationPlanner
from apps.generator.interfaces import VariationGenerator, AnswerKeyGenerator
from apps.generator.solver import AnswerSolver
from apps.evaluator.specialized import QualityEvaluator
from apps.evaluator.interfaces import DuplicateDetector
from apps.orchestrator.interfaces import OrchestratorInterface

logger = logging.getLogger("amigo.orchestrator.agent")


class MasterAgent(OrchestratorInterface):
    """
    Agentic Master Orchestrator binding seed analysis, RAG, planning, local LLMs,
    specialized evaluation, smart targeted regeneration, low-confidence review queue
    routing, bulk export, and fine-tuning dataset recording.
    """

    def __init__(
        self,
        seed_analyzer: SeedAnalyzer,
        knowledge_provider: KnowledgeContextProvider,
        planner: VariationPlanner,
        generator: VariationGenerator,
        answer_solver: AnswerSolver,
        answer_generator: AnswerKeyGenerator,
        quality_gate: QualityEvaluator,
        duplicate_detector: DuplicateDetector,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
        dataset_path: str = "data/fine_tuning_dataset.jsonl",
        max_regeneration_attempts: int = 12,  # raised from 5 — gives enough headroom for 60 targets
    ):
        self.seed_analyzer = seed_analyzer
        self.knowledge_provider = knowledge_provider
        self.planner = planner
        self.generator = generator
        self.answer_solver = answer_solver
        self.answer_generator = answer_generator
        self.quality_gate = quality_gate
        self.duplicate_detector = duplicate_detector
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store
        self.dataset_path = dataset_path
        self.max_regeneration_attempts = max_regeneration_attempts

        os.makedirs(os.path.dirname(self.dataset_path), exist_ok=True)

    # ------------------------------------------------------------------
    # Main orchestration entry point
    # ------------------------------------------------------------------

    def orchestrate_generation(
        self, request: GenerationRequest
    ) -> Tuple[GenerationResponse, GenerationMetrics, List[ReviewItem]]:
        start_time = time.time()
        provider_name = settings.llm_provider
        model_name = settings.local_model if provider_name == "local" else "MockLLM"

        logger.info(
            "Master Agent starting run: provider=%s, model=%s, domain=%s, requested_count=%d",
            provider_name, model_name, request.domain, request.count,
        )

        self.vector_store.clear()

        # ----------------------------------------------------------------
        # Step 1: Seed object + embedding
        # ----------------------------------------------------------------
        seed = SeedQuestion(
            text=request.seed_question,
            domain=request.domain,
            difficulty=request.target_difficulty,
            metadata={"id": str(uuid4())},
        )

        seed_vec = self.embedding_provider.embed_text(seed.text)
        self.vector_store.add(seed.metadata["id"], seed_vec, {"text": seed.text, "type": "seed"})

        # ----------------------------------------------------------------
        # Step 2: Seed analysis — once, before the loop
        # ----------------------------------------------------------------
        analysis: SeedQuestionAnalysis = self.seed_analyzer.analyze_seed(seed)

        # Pre-extract parsed seed and learning objective ONCE so the loop
        # does not redundantly re-parse the same immutable seed on every attempt.
        parsed_seed = (
            self.seed_analyzer.parser.parse(seed)
            if hasattr(self.seed_analyzer, "parser")
            else None
        )
        extracted_obj = (
            self.seed_analyzer.objective_analyzer.extract_objective(parsed_seed)
            if (parsed_seed and hasattr(self.seed_analyzer, "objective_analyzer"))
            else None
        )

        # ----------------------------------------------------------------
        # Step 3: RAG knowledge context
        # ----------------------------------------------------------------
        rag_context: RAGKnowledgeContext = self.knowledge_provider.get_context(
            domain=request.domain,
            topic=analysis.topic,
            bloom_level=analysis.bloom_level,
        )

        # ----------------------------------------------------------------
        # Step 4: Iterative generation & targeted regeneration loop
        # ----------------------------------------------------------------
        accepted_variations: List[QuestionVariation] = []
        review_items: List[ReviewItem] = []

        total_generated = 0
        total_duplicates = 0
        total_rejected = 0
        total_low_confidence = 0
        objective_failures = 0
        answer_failures = 0

        target_count = request.count
        current_attempt = 0

        while len(accepted_variations) < target_count and current_attempt < self.max_regeneration_attempts:
            needed = target_count - len(accepted_variations)

            # start_index advances monotonically so each retry batch gets
            # fresh positions in the scenario table rather than cycling from 0.
            batch_start = total_generated

            blueprints = self.planner.plan_variations(
                analysis=analysis,
                count=needed,
                rag_context=rag_context,
                start_index=batch_start,
            )

            raw_candidates = self.generator.generate_variations(
                seed=seed,
                parsed=parsed_seed,          # cached — not re-parsed
                objective=extracted_obj,     # cached — not re-extracted
                count=needed,
                target_domain=request.domain,
                start_index=batch_start,
            )

            total_generated += len(raw_candidates)
            current_attempt += 1

            for offset, candidate in enumerate(raw_candidates):
                val_result: ValidationResult = self.quality_gate.evaluate_candidate(
                    candidate=candidate,
                    seed=seed,
                    existing_variations=accepted_variations,
                    seed_bloom_level=analysis.bloom_level,
                )
                candidate.validation_result = val_result

                if not val_result.objective_valid:
                    objective_failures += 1
                if not val_result.answer_valid:
                    answer_failures += 1
                if candidate.duplicate_result and candidate.duplicate_result.is_duplicate:
                    total_duplicates += 1

                # Fine-tuning trajectory record
                self._record_fine_tuning_data(seed, candidate, val_result, analysis.bloom_level)

                if val_result.is_valid:
                    cand_vec = self.embedding_provider.embed_text(candidate.question)
                    self.vector_store.add(candidate.id, cand_vec, {"text": candidate.question, "type": "variation"})
                    accepted_variations.append(candidate)
                else:
                    total_rejected += 1

                    # Blueprint repair for the matching blueprint when available
                    if hasattr(self.planner, "repair_blueprint") and offset < len(blueprints):
                        try:
                            failed_bp = blueprints[offset]
                            self.planner.repair_blueprint(failed_bp, val_result.reasons)
                            logger.debug(
                                "Repaired blueprint for candidate %s (reasons: %s)",
                                candidate.id, val_result.reasons,
                            )
                        except Exception as exc:
                            logger.debug("Blueprint repair skipped: %s", exc)

                    # Low-confidence queue: non-duplicate candidates that only failed
                    # on difficulty equivalence — worth human review.
                    dup_is = candidate.duplicate_result.is_duplicate if candidate.duplicate_result else False
                    if not dup_is and val_result.answer_valid and not val_result.is_difficulty_equivalent:
                        total_low_confidence += 1
                        review_items.append(ReviewItem(
                            id=str(uuid4()),
                            variation=candidate,
                            reason=f"Difficulty shift flag: {val_result.reasons}",
                            confidence_score=0.75,
                            status="pending",
                        ))

                if len(accepted_variations) >= target_count:
                    break

        # ----------------------------------------------------------------
        # Step 5: Assemble response and metrics
        # ----------------------------------------------------------------
        elapsed_time = round(time.time() - start_time, 3)
        dup_rate = round(total_duplicates / max(1, total_generated), 4)

        logger.info(
            "Master Agent run complete: generated=%d, accepted=%d, rejected=%d, "
            "duplicates=%d, time=%.3fs",
            total_generated, len(accepted_variations), total_rejected,
            total_duplicates, elapsed_time,
        )

        response_variations = [
            VariationOutput(
                question=v.question,
                answer_key=v.answer_key,
                difficulty=v.difficulty,
            )
            for v in accepted_variations[:target_count]
        ]

        response = GenerationResponse(
            variations=response_variations,
            duplicate_rate=dup_rate,
        )

        metrics = GenerationMetrics(
            requested_count=target_count,
            generated_count=total_generated,
            accepted_count=len(response_variations),
            rejected_count=total_rejected,
            duplicate_count=total_duplicates,
            duplicate_rate=dup_rate,
            low_confidence_count=total_low_confidence,
            objective_failure_count=objective_failures,
            answer_failure_count=answer_failures,
            generation_time_seconds=elapsed_time,
        )

        return response, metrics, review_items

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _record_fine_tuning_data(
        self,
        seed: SeedQuestion,
        candidate: QuestionVariation,
        val_result: ValidationResult,
        bloom_level: str,
    ) -> None:
        """Append generation trajectory to fine-tuning dataset log file."""
        try:
            rec = FineTuningRecord(
                seed_question=seed.text,
                blueprint={"context": candidate.context_changes},
                generated_question=candidate.question,
                accepted=val_result.is_valid,
                rejection_reasons=val_result.reasons,
                evaluator_scores={"difficulty": val_result.difficulty_score.score},
                answer_correctness=val_result.answer_valid,
                duplicate_score=(
                    candidate.duplicate_result.similarity_score
                    if candidate.duplicate_result
                    else 0.0
                ),
                difficulty_score=val_result.difficulty_score.score,
                bloom_level=bloom_level,
                timestamp=time.time(),
            )
            with open(self.dataset_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec.model_dump()) + "\n")
        except Exception as exc:
            logger.warning("Failed to write fine-tuning record: %s", exc)

    def export_csv(self, variations: List[VariationOutput], file_path: str) -> None:
        """Bulk-export variations to CSV format."""
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["question", "answer_key", "difficulty"])
            writer.writeheader()
            for v in variations:
                writer.writerow(v.model_dump())

    def export_json(self, variations: List[VariationOutput], file_path: str) -> None:
        """Bulk-export variations to JSON format."""
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump([v.model_dump() for v in variations], f, indent=2)
