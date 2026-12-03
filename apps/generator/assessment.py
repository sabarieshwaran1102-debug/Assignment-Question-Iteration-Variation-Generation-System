"""
Assessment Generator.
Builds a complete assessment from a seed question and configuration, mixing
all four question types with configurable difficulty distribution.

Usage:
    gen = AssessmentGenerator(blueprint_generator, solver, qt_generator)
    assessment = gen.build(
        domain="Physics",
        topic="Kinematics",
        total_questions=20,
        difficulty_distribution={"easy": 0.3, "medium": 0.5, "hard": 0.2},
        question_types=["mcq", "fill_blank", "coding", "descriptive"],
    )
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Union
from uuid import uuid4

from packages.schemas.models import VariationBlueprint, SeedQuestionAnalysis
from packages.schemas.question_types import (
    MCQQuestion, FillBlankQuestion, CodingQuestion, DescriptiveQuestion,
)
from apps.generator.blueprint import _make_blueprint
from apps.generator.solver import DefaultAnswerSolver
from apps.generator.question_type_generator import QuestionTypeGenerator

AnyQuestion = Union[MCQQuestion, FillBlankQuestion, CodingQuestion, DescriptiveQuestion]

DIFFICULTY_RANGES = {
    "easy":   (0.0,  0.40),
    "medium": (0.41, 0.70),
    "hard":   (0.71, 1.00),
}

QUESTION_TYPE_LABELS = {"mcq", "fill_blank", "coding", "descriptive"}


@dataclass
class Assessment:
    """A complete assessment with questions, metadata, and configuration."""
    id: str = field(default_factory=lambda: str(uuid4()))
    domain: str = ""
    topic: str = ""
    total_questions: int = 0
    difficulty_distribution: Dict[str, float] = field(default_factory=dict)
    question_types: List[str] = field(default_factory=list)
    questions: List[AnyQuestion] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_export_list(self) -> List[Dict[str, Any]]:
        """Flatten all questions to a list of dicts for CSV/JSON export."""
        rows = []
        for i, q in enumerate(self.questions, 1):
            row = q.to_export_dict()
            row["number"] = i
            row["topic"] = self.topic
            rows.append(row)
        return rows

    @property
    def easy_count(self) -> int:
        return sum(1 for q in self.questions if q.difficulty <= 0.40)

    @property
    def medium_count(self) -> int:
        return sum(1 for q in self.questions if 0.40 < q.difficulty <= 0.70)

    @property
    def hard_count(self) -> int:
        return sum(1 for q in self.questions if q.difficulty > 0.70)


class AssessmentGenerator:
    """Builds assessments by combining blueprints, solvers, and question-type generators."""

    def __init__(
        self,
        solver: Optional[DefaultAnswerSolver] = None,
        qt_generator: Optional[QuestionTypeGenerator] = None,
    ):
        self.solver = solver or DefaultAnswerSolver()
        self.qt_gen = qt_generator or QuestionTypeGenerator()

    def build(
        self,
        domain: str,
        topic: str = "Core Principles",
        total_questions: int = 20,
        difficulty_distribution: Optional[Dict[str, float]] = None,
        question_types: Optional[List[str]] = None,
        learning_objective: Optional[str] = None,
        bloom_level: str = "Apply",
    ) -> Assessment:
        """
        Build a complete assessment.

        Args:
            domain: Subject domain (Physics, CS, etc.)
            topic: Specific subtopic
            total_questions: Total number of questions to generate
            difficulty_distribution: Fraction per level, e.g. {"easy":0.3,"medium":0.5,"hard":0.2}.
                                     Fractions must sum to 1.0 (or close).  Defaults to equal thirds.
            question_types: Subset of ["mcq","fill_blank","coding","descriptive"].
                            Defaults to all four.
            learning_objective: Override learning objective text.
            bloom_level: Default Bloom level for blueprints.

        Returns:
            Assessment object with all generated questions.
        """
        dist = difficulty_distribution or {"easy": 0.34, "medium": 0.33, "hard": 0.33}
        qtypes = [t for t in (question_types or list(QUESTION_TYPE_LABELS)) if t in QUESTION_TYPE_LABELS]
        if not qtypes:
            qtypes = ["mcq"]

        obj_text = learning_objective or f"Apply {domain} principles to solve problems in {topic}."
        questions: List[AnyQuestion] = []
        bp_index = 0

        # Determine per-level counts
        level_counts = {
            level: max(1, round(total_questions * frac))
            for level, frac in dist.items()
        }
        # Adjust for rounding to hit exact total
        total_planned = sum(level_counts.values())
        if total_planned < total_questions:
            level_counts["medium"] += total_questions - total_planned
        elif total_planned > total_questions:
            level_counts["hard"] = max(0, level_counts["hard"] - (total_planned - total_questions))

        qtype_cycle = qtypes.copy()
        qtype_idx = 0

        for level, count in level_counts.items():
            diff_min, diff_max = DIFFICULTY_RANGES[level]
            mid_diff = round((diff_min + diff_max) / 2, 2)

            for _ in range(count):
                bp = _make_blueprint(
                    domain=domain,
                    topic=topic,
                    obj_text=obj_text,
                    index=bp_index,
                    bloom_level=bloom_level,
                )
                bp_index += 1

                try:
                    answer_key = self.solver.solve(bp)
                except Exception:
                    continue  # skip unsolvable blueprints

                qtype = qtype_cycle[qtype_idx % len(qtype_cycle)]
                qtype_idx += 1

                q: Optional[AnyQuestion] = None
                try:
                    if qtype == "mcq":
                        q = self.qt_gen.make_mcq(bp, answer_key, domain=domain, difficulty=mid_diff)
                    elif qtype == "fill_blank":
                        q = self.qt_gen.make_fill_blank(bp, answer_key, domain=domain, difficulty=mid_diff)
                    elif qtype == "coding":
                        q = self.qt_gen.make_coding(bp, answer_key, domain=domain, difficulty=mid_diff)
                    elif qtype == "descriptive":
                        q = self.qt_gen.make_descriptive(bp, answer_key, domain=domain, difficulty=mid_diff)
                except Exception:
                    continue

                if q:
                    questions.append(q)

        return Assessment(
            domain=domain,
            topic=topic,
            total_questions=len(questions),
            difficulty_distribution=dist,
            question_types=qtypes,
            questions=questions,
            metadata={"bloom_level": bloom_level, "learning_objective": obj_text},
        )
