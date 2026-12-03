"""
SQLAlchemy ORM models for persistent storage.
Tables: generation_runs, question_variations, review_items.
"""

from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import Column, String, Float, Integer, DateTime, Text, ForeignKey
from sqlalchemy.orm import relationship

from apps.api.database import Base


class GenerationRunDB(Base):
    __tablename__ = "generation_runs"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid4()))
    seed_question = Column(Text, nullable=False)
    domain = Column(String(100), nullable=False)
    requested_count = Column(Integer, nullable=False)
    accepted_count = Column(Integer, nullable=False)
    duplicate_count = Column(Integer, nullable=False)
    duplicate_rate = Column(Float, nullable=False)
    generation_time_seconds = Column(Float, nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    variations = relationship(
        "QuestionVariationDB", back_populates="run", cascade="all, delete-orphan"
    )


class QuestionVariationDB(Base):
    __tablename__ = "question_variations"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid4()))
    run_id = Column(String(36), ForeignKey("generation_runs.id"), nullable=False)
    question = Column(Text, nullable=False)
    answer_key = Column(Text, nullable=False)
    difficulty = Column(Float, nullable=False)
    domain = Column(String(100), nullable=True)
    question_type = Column(String(50), nullable=True, default="quantitative")
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    run = relationship("GenerationRunDB", back_populates="variations")


class ReviewItemDB(Base):
    __tablename__ = "review_items"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid4()))
    question_text = Column(Text, nullable=False)
    answer_key = Column(Text, nullable=False)
    difficulty = Column(Float, nullable=False)
    domain = Column(String(100), nullable=True)
    question_type = Column(String(50), nullable=True, default="quantitative")
    # Validation scores (stored as floats)
    difficulty_score = Column(Float, nullable=True)
    objective_score = Column(Float, nullable=True)
    bloom_score = Column(Float, nullable=True)
    duplicate_score = Column(Float, nullable=True)
    # Review metadata
    reason = Column(String(500), nullable=False)
    confidence_score = Column(Float, nullable=False)
    status = Column(String(50), default="pending")
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
