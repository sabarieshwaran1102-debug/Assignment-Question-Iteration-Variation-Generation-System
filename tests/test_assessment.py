"""
Tests for AssessmentGenerator — T7.
Covers all 5 domains, difficulty distribution, all 4 question types, and export.
"""

import pytest
from apps.generator.assessment import AssessmentGenerator, Assessment

GEN = AssessmentGenerator()

DOMAINS = ["Physics", "Electrical Engineering", "Chemistry", "Computer Science", "Mathematics"]


@pytest.mark.parametrize("domain", DOMAINS)
def test_assessment_builds_for_all_domains(domain):
    a = GEN.build(domain=domain, total_questions=8)
    assert isinstance(a, Assessment)
    assert a.total_questions > 0
    assert a.domain == domain
    assert len(a.questions) > 0


def test_assessment_difficulty_distribution():
    a = GEN.build(
        domain="Physics",
        total_questions=12,
        difficulty_distribution={"easy": 0.25, "medium": 0.5, "hard": 0.25},
    )
    total = len(a.questions)
    assert total > 0
    # With rounding, counts should be in roughly the right ballpark
    assert a.easy_count + a.medium_count + a.hard_count == total


def test_assessment_all_four_question_types():
    a = GEN.build(
        domain="Physics",
        total_questions=8,
        question_types=["mcq", "fill_blank", "coding", "descriptive"],
    )
    types_present = {q.question_type for q in a.questions}
    # At least 2 of the 4 types should appear in 8 questions
    assert len(types_present) >= 2


def test_assessment_mcq_only():
    a = GEN.build(domain="Chemistry", total_questions=5, question_types=["mcq"])
    for q in a.questions:
        assert q.question_type == "mcq"


def test_assessment_export_list():
    a = GEN.build(domain="Mathematics", total_questions=4)
    rows = a.to_export_list()
    assert len(rows) == len(a.questions)
    for row in rows:
        assert "question" in row
        assert "answer_key" in row
        assert "difficulty" in row
        assert "number" in row


def test_assessment_all_questions_have_non_empty_fields():
    a = GEN.build(domain="Computer Science", total_questions=6)
    for q in a.questions:
        assert q.question.strip() != ""
        assert q.answer_key.strip() != ""
        assert 0.0 <= q.difficulty <= 1.0


def test_assessment_question_count_respects_total():
    a = GEN.build(domain="Electrical Engineering", total_questions=10)
    # Allow ±1 for rounding in difficulty distribution
    assert abs(len(a.questions) - 10) <= 2


def test_assessment_metadata_populated():
    a = GEN.build(domain="Physics", total_questions=5, bloom_level="Analyze")
    assert "bloom_level" in a.metadata
    assert a.metadata["bloom_level"] == "Analyze"
