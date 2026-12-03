"""
Repository layer — CRUD for generation runs, variations, and review items.
"""

from typing import List, Optional

from sqlalchemy.orm import Session

from packages.schemas.models import (
    GenerationRequest, GenerationResponse, GenerationMetrics, ReviewItem,
)
from apps.api.models import GenerationRunDB, QuestionVariationDB, ReviewItemDB


class GenerationRepository:

    def __init__(self, db: Session):
        self.db = db

    # ---------------------------------------------------------------- runs

    def save_run(
        self,
        request: GenerationRequest,
        response: GenerationResponse,
        metrics: GenerationMetrics,
        reviews: List[ReviewItem],
        question_type: str = "quantitative",
    ) -> GenerationRunDB:
        run = GenerationRunDB(
            seed_question=request.seed_question,
            domain=request.domain,
            requested_count=metrics.requested_count,
            accepted_count=metrics.accepted_count,
            duplicate_count=metrics.duplicate_count,
            duplicate_rate=metrics.duplicate_rate,
            generation_time_seconds=metrics.generation_time_seconds,
        )
        self.db.add(run)
        self.db.flush()

        for v in response.variations:
            var = QuestionVariationDB(
                run_id=run.id,
                question=v.question,
                answer_key=v.answer_key,
                difficulty=v.difficulty,
                domain=request.domain,
                question_type=question_type,
            )
            self.db.add(var)

        for rev in reviews:
            vr = rev.variation
            rev_db = ReviewItemDB(
                question_text=vr.question,
                answer_key=vr.answer_key,
                difficulty=vr.difficulty,
                domain=vr.domain or request.domain,
                question_type=question_type,
                # Validation scores from ValidationResult if present
                difficulty_score=(
                    vr.validation_result.difficulty_score.score
                    if vr.validation_result else None
                ),
                objective_score=(
                    1.0 if (vr.validation_result and vr.validation_result.objective_valid) else 0.0
                    if vr.validation_result else None
                ),
                bloom_score=None,
                duplicate_score=(
                    vr.duplicate_result.similarity_score
                    if vr.duplicate_result else None
                ),
                reason=rev.reason,
                confidence_score=rev.confidence_score,
                status=rev.status,
            )
            self.db.add(rev_db)

        self.db.commit()
        self.db.refresh(run)
        return run

    def get_run(self, run_id: str) -> Optional[GenerationRunDB]:
        return self.db.query(GenerationRunDB).filter(GenerationRunDB.id == run_id).first()

    def list_variations_for_run(self, run_id: str) -> List[QuestionVariationDB]:
        return (
            self.db.query(QuestionVariationDB)
            .filter(QuestionVariationDB.run_id == run_id)
            .all()
        )

    # ---------------------------------------------------------------- reviews

    def list_reviews(self, status: Optional[str] = None) -> List[ReviewItemDB]:
        q = self.db.query(ReviewItemDB)
        if status:
            q = q.filter(ReviewItemDB.status == status)
        return q.order_by(ReviewItemDB.created_at.desc()).all()

    def update_review_status(self, review_id: str, status_value: str) -> Optional[ReviewItemDB]:
        rev = self.db.query(ReviewItemDB).filter(ReviewItemDB.id == review_id).first()
        if rev is None:
            return None
        rev.status = status_value
        self.db.commit()
        self.db.refresh(rev)
        return rev
