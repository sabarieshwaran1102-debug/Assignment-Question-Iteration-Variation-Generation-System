"""
Question Type Schemas.
Pydantic models for MCQ, Fill-in-the-Blank, Coding, and Descriptive question types.
All schemas export correctly in CSV/JSON and validate on construction.
"""

from typing import Dict, List, Optional, Any
from uuid import uuid4
from pydantic import BaseModel, Field, model_validator


class MCQOption(BaseModel):
    """A single MCQ answer option."""
    label: str = Field(..., description="Option label: A, B, C, or D")
    text: str = Field(..., description="Option text")
    is_correct: bool = Field(default=False, description="Whether this option is the correct answer")


class MCQQuestion(BaseModel):
    """Multiple Choice Question."""
    id: str = Field(default_factory=lambda: str(uuid4()))
    question_type: str = Field(default="mcq")
    question: str = Field(..., description="Question stem text")
    options: List[MCQOption] = Field(..., min_length=2, max_length=6, description="Answer options")
    answer_key: str = Field(..., description="Label(s) of correct option(s), e.g. 'A' or 'A,C'")
    explanation: Optional[str] = Field(default=None)
    domain: Optional[str] = Field(default=None)
    difficulty: float = Field(default=0.5, ge=0.0, le=1.0)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_exactly_one_correct(self) -> "MCQQuestion":
        correct = [o for o in self.options if o.is_correct]
        if len(correct) == 0:
            raise ValueError("MCQ must have at least one correct option.")
        # answer_key must reference a valid label
        labels = {o.label for o in self.options}
        for lbl in self.answer_key.split(","):
            if lbl.strip() not in labels:
                raise ValueError(f"answer_key label '{lbl.strip()}' not found in options.")
        return self

    def to_export_dict(self) -> Dict[str, Any]:
        return {
            "question_type": self.question_type,
            "question": self.question,
            "options": " | ".join(f"{o.label}. {o.text}" for o in self.options),
            "answer_key": self.answer_key,
            "explanation": self.explanation or "",
            "domain": self.domain or "",
            "difficulty": self.difficulty,
        }


class FillBlankQuestion(BaseModel):
    """Fill-in-the-Blank question."""
    id: str = Field(default_factory=lambda: str(uuid4()))
    question_type: str = Field(default="fill_blank")
    question: str = Field(..., description="Question text with ___ indicating blank(s)")
    answer_key: str = Field(..., description="Correct word(s) or phrase(s) for each blank")
    acceptable_answers: List[str] = Field(
        default_factory=list,
        description="Alternative acceptable answer strings",
    )
    explanation: Optional[str] = Field(default=None)
    domain: Optional[str] = Field(default=None)
    difficulty: float = Field(default=0.4, ge=0.0, le=1.0)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_has_blank(self) -> "FillBlankQuestion":
        if "___" not in self.question and "____" not in self.question and "[ ]" not in self.question:
            raise ValueError("Fill-in-the-blank question must contain at least one blank marker (___).")
        if not self.answer_key.strip():
            raise ValueError("Fill-in-the-blank answer_key must not be empty.")
        return self

    def to_export_dict(self) -> Dict[str, Any]:
        return {
            "question_type": self.question_type,
            "question": self.question,
            "answer_key": self.answer_key,
            "acceptable_answers": "; ".join(self.acceptable_answers),
            "explanation": self.explanation or "",
            "domain": self.domain or "",
            "difficulty": self.difficulty,
        }


class TestCase(BaseModel):
    """A single input/output test case for a coding question."""
    input: str = Field(..., description="Input value(s) as string")
    expected_output: str = Field(..., description="Expected output as string")
    is_hidden: bool = Field(default=False, description="Whether this is a hidden test case")


class CodingQuestion(BaseModel):
    """Coding / Programming question with test cases."""
    id: str = Field(default_factory=lambda: str(uuid4()))
    question_type: str = Field(default="coding")
    question: str = Field(..., description="Problem statement")
    language: str = Field(default="Python", description="Target programming language")
    function_signature: Optional[str] = Field(
        default=None,
        description="Expected function signature, e.g. 'def solve(n: int) -> int:'",
    )
    answer_key: str = Field(..., description="Reference solution code")
    test_cases: List[TestCase] = Field(default_factory=list, description="Visible and hidden test cases")
    constraints: List[str] = Field(default_factory=list, description="Input constraints")
    time_complexity: Optional[str] = Field(default=None, description="Expected time complexity, e.g. O(n log n)")
    space_complexity: Optional[str] = Field(default=None, description="Expected space complexity, e.g. O(n)")
    explanation: Optional[str] = Field(default=None)
    domain: Optional[str] = Field(default=None)
    difficulty: float = Field(default=0.6, ge=0.0, le=1.0)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    def to_export_dict(self) -> Dict[str, Any]:
        tc_summary = "; ".join(
            f"in={tc.input} → out={tc.expected_output}"
            for tc in self.test_cases
            if not tc.is_hidden
        )
        return {
            "question_type": self.question_type,
            "question": self.question,
            "language": self.language,
            "function_signature": self.function_signature or "",
            "answer_key": self.answer_key,
            "test_cases": tc_summary,
            "constraints": "; ".join(self.constraints),
            "time_complexity": self.time_complexity or "",
            "domain": self.domain or "",
            "difficulty": self.difficulty,
        }


class RubricCriterion(BaseModel):
    """A single rubric criterion for a descriptive question."""
    criterion: str = Field(..., description="What is being assessed")
    max_marks: int = Field(..., ge=1, description="Maximum marks for this criterion")
    guidance: str = Field(default="", description="Guidance for the marker")


class DescriptiveQuestion(BaseModel):
    """Long-form descriptive / essay question with rubric."""
    id: str = Field(default_factory=lambda: str(uuid4()))
    question_type: str = Field(default="descriptive")
    question: str = Field(..., description="Question prompt")
    answer_key: str = Field(..., description="Model answer or expected-answer guidance")
    rubric: List[RubricCriterion] = Field(default_factory=list, description="Marking rubric")
    word_limit: Optional[int] = Field(default=None, description="Suggested word limit")
    explanation: Optional[str] = Field(default=None)
    domain: Optional[str] = Field(default=None)
    difficulty: float = Field(default=0.65, ge=0.0, le=1.0)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @property
    def total_marks(self) -> int:
        return sum(r.max_marks for r in self.rubric)

    def to_export_dict(self) -> Dict[str, Any]:
        rubric_str = "; ".join(
            f"{r.criterion} ({r.max_marks} marks)" for r in self.rubric
        )
        return {
            "question_type": self.question_type,
            "question": self.question,
            "answer_key": self.answer_key,
            "rubric": rubric_str,
            "total_marks": self.total_marks,
            "word_limit": self.word_limit or "",
            "domain": self.domain or "",
            "difficulty": self.difficulty,
        }
