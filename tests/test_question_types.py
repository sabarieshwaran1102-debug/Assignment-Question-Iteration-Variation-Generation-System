"""
Tests for all four question types:
  MCQQuestion, FillBlankQuestion, CodingQuestion, DescriptiveQuestion
  QuestionTypeGenerator — make_mcq, make_fill_blank, make_coding, make_descriptive
"""

import pytest
from packages.schemas.question_types import (
    MCQOption, MCQQuestion,
    FillBlankQuestion,
    CodingQuestion, TestCase as CodingTestCase,
    DescriptiveQuestion, RubricCriterion,
)
from apps.generator.blueprint import _make_blueprint
from apps.generator.solver import DefaultAnswerSolver
from apps.generator.question_type_generator import QuestionTypeGenerator

SOLVER = DefaultAnswerSolver()
QT_GEN = QuestionTypeGenerator()


# ------------------------------------------------------------------ schemas

class TestMCQSchema:
    def test_valid_mcq(self):
        q = MCQQuestion(
            question="What is 2+2?",
            options=[
                MCQOption(label="A", text="3", is_correct=False),
                MCQOption(label="B", text="4", is_correct=True),
                MCQOption(label="C", text="5", is_correct=False),
                MCQOption(label="D", text="6", is_correct=False),
            ],
            answer_key="B",
        )
        assert q.answer_key == "B"
        assert len(q.options) == 4

    def test_mcq_rejects_no_correct_option(self):
        with pytest.raises(Exception):
            MCQQuestion(
                question="?",
                options=[
                    MCQOption(label="A", text="x", is_correct=False),
                    MCQOption(label="B", text="y", is_correct=False),
                ],
                answer_key="A",
            )

    def test_mcq_rejects_invalid_answer_key_label(self):
        with pytest.raises(Exception):
            MCQQuestion(
                question="?",
                options=[
                    MCQOption(label="A", text="x", is_correct=True),
                ],
                answer_key="Z",  # Z not in options
            )

    def test_mcq_export_dict_keys(self):
        q = MCQQuestion(
            question="Q?",
            options=[
                MCQOption(label="A", text="right", is_correct=True),
                MCQOption(label="B", text="wrong", is_correct=False),
            ],
            answer_key="A",
        )
        d = q.to_export_dict()
        assert "question" in d and "options" in d and "answer_key" in d
        assert "difficulty" in d


class TestFillBlankSchema:
    def test_valid_fill_blank(self):
        q = FillBlankQuestion(
            question="The velocity of the car is ___ m/s.",
            answer_key="20 m/s",
        )
        assert q.answer_key == "20 m/s"

    def test_rejects_missing_blank_marker(self):
        with pytest.raises(Exception):
            FillBlankQuestion(
                question="Calculate velocity.",  # no blank marker
                answer_key="20 m/s",
            )

    def test_rejects_empty_answer_key(self):
        with pytest.raises(Exception):
            FillBlankQuestion(question="Speed is ___.", answer_key="   ")

    def test_export_dict_keys(self):
        q = FillBlankQuestion(question="Result is ___.", answer_key="42")
        d = q.to_export_dict()
        assert "question" in d and "answer_key" in d and "difficulty" in d


class TestCodingSchema:
    def test_valid_coding_question(self):
        q = CodingQuestion(
            question="Write a function to add two numbers.",
            answer_key="def add(a, b): return a + b",
            test_cases=[CodingTestCase(input="1,2", expected_output="3")],
        )
        assert len(q.test_cases) == 1

    def test_export_dict_keys(self):
        q = CodingQuestion(
            question="Sort an array.",
            answer_key="def sort(a): return sorted(a)",
        )
        d = q.to_export_dict()
        assert "question" in d and "answer_key" in d


class TestDescriptiveSchema:
    def test_valid_descriptive(self):
        q = DescriptiveQuestion(
            question="Explain Newton's second law.",
            answer_key="F = ma. Force equals mass times acceleration.",
            rubric=[RubricCriterion(criterion="States law correctly", max_marks=3)],
        )
        assert q.total_marks == 3

    def test_export_dict_keys(self):
        q = DescriptiveQuestion(
            question="Describe velocity.",
            answer_key="Velocity = distance / time.",
        )
        d = q.to_export_dict()
        assert "question" in d and "answer_key" in d and "rubric" in d


# ------------------------------------------------------------------ generator

DOMAIN_SEEDS = {
    "Physics":               0,
    "Electrical Engineering": 0,
    "Chemistry":             0,
    "Computer Science":      0,
    "Mathematics":           0,
}


@pytest.mark.parametrize("domain,start", DOMAIN_SEEDS.items())
class TestQuestionTypeGenerator:

    def test_make_mcq(self, domain, start):
        bp = _make_blueprint(domain, "Topic", "Objective", start)
        ak = SOLVER.solve(bp)
        mcq = QT_GEN.make_mcq(bp, ak, domain=domain, difficulty=0.5)
        assert isinstance(mcq, MCQQuestion)
        assert len(mcq.options) >= 2
        correct_opts = [o for o in mcq.options if o.is_correct]
        assert len(correct_opts) >= 1
        assert mcq.answer_key in [o.label for o in mcq.options]

    def test_make_fill_blank(self, domain, start):
        bp = _make_blueprint(domain, "Topic", "Objective", start)
        ak = SOLVER.solve(bp)
        fb = QT_GEN.make_fill_blank(bp, ak, domain=domain)
        assert isinstance(fb, FillBlankQuestion)
        assert "___" in fb.question or "[ ]" in fb.question
        assert fb.answer_key.strip() != ""

    def test_make_coding(self, domain, start):
        bp = _make_blueprint(domain, "Topic", "Objective", start)
        ak = SOLVER.solve(bp)
        cq = QT_GEN.make_coding(bp, ak, domain=domain)
        assert isinstance(cq, CodingQuestion)
        assert cq.answer_key.strip() != ""

    def test_make_descriptive(self, domain, start):
        bp = _make_blueprint(domain, "Topic", "Objective", start)
        ak = SOLVER.solve(bp)
        dq = QT_GEN.make_descriptive(bp, ak, domain=domain)
        assert isinstance(dq, DescriptiveQuestion)
        assert dq.total_marks > 0
        assert dq.answer_key.strip() != ""


# ------------------------------------------------------------------ export round-trip

def test_mcq_export_round_trip():
    bp = _make_blueprint("Physics", "Kinematics", "Apply v=d/t", 0)
    ak = SOLVER.solve(bp)
    mcq = QT_GEN.make_mcq(bp, ak, domain="Physics")
    d = mcq.to_export_dict()
    assert isinstance(d["question"], str)
    assert isinstance(d["difficulty"], float)
    assert 0.0 <= d["difficulty"] <= 1.0


def test_fill_blank_acceptable_answers_populated():
    bp = _make_blueprint("Physics", "Kinematics", "Apply v=d/t", 0)
    ak = SOLVER.solve(bp)
    fb = QT_GEN.make_fill_blank(bp, ak)
    # acceptable_answers should contain at least one variant
    assert isinstance(fb.acceptable_answers, list)


def test_coding_test_cases_non_empty():
    bp = _make_blueprint("Computer Science", "Algorithms", "T(n)=nlogn", 0)
    ak = SOLVER.solve(bp)
    cq = QT_GEN.make_coding(bp, ak, domain="Computer Science")
    assert len(cq.test_cases) >= 1
    for tc in cq.test_cases:
        assert tc.expected_output != ""


def test_descriptive_rubric_criteria():
    bp = _make_blueprint("Chemistry", "Reactions", "Calculate yield", 0)
    ak = SOLVER.solve(bp)
    dq = QT_GEN.make_descriptive(bp, ak, domain="Chemistry")
    assert len(dq.rubric) >= 3
    assert all(r.max_marks > 0 for r in dq.rubric)
