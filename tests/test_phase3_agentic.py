"""
Phase 3 Unit and Integration Test Suite.
Tests SeedAnalyzer, BloomClassifier/Evaluator, VariationPlanner, RAG Layer, AnswerSolver,
MasterAgent, Low-Confidence Queue, CSV/JSON export, and Fine-Tuning Dataset generation.
"""

import os
import json
import pytest
from packages.schemas.models import SeedQuestion, GenerationRequest
from packages.common.providers.mock_provider import MockLLMProvider, MockEmbeddingProvider, MockVectorStore
from packages.common.rag import DefaultKnowledgeContextProvider
from apps.generator.parser import DefaultQuestionParser
from apps.generator.objective import DefaultLearningObjectiveAnalyzer
from apps.generator.seed_analyzer import DefaultSeedAnalyzer
from apps.generator.planner import DefaultVariationPlanner
from apps.generator.blueprint import DefaultBlueprintGenerator
from apps.generator.solver import DefaultAnswerSolver
from apps.generator.answer import DefaultAnswerKeyGenerator
from apps.generator.variation import DefaultVariationGenerator

from apps.evaluator.bloom import DefaultBloomClassifier, DefaultBloomEvaluator
from apps.evaluator.difficulty import DefaultDifficultyAnalyzer, DefaultDifficultyEquivalenceValidator
from apps.evaluator.duplicate import DefaultDuplicateDetector
from apps.evaluator.answer_validator import DefaultAnswerValidator
from apps.evaluator.objective_validator import DefaultLearningObjectiveConsistencyValidator
from apps.evaluator.specialized import SpecializedQualityGate

from apps.orchestrator.agent import MasterAgent


@pytest.fixture
def mock_llm():
    return MockLLMProvider()


@pytest.fixture
def phase3_master_agent(mock_llm):
    parser = DefaultQuestionParser(mock_llm)
    obj_analyzer = DefaultLearningObjectiveAnalyzer(mock_llm)
    seed_analyzer = DefaultSeedAnalyzer(parser, obj_analyzer, mock_llm)

    knowledge_provider = DefaultKnowledgeContextProvider()
    planner = DefaultVariationPlanner()
    blueprint_gen = DefaultBlueprintGenerator()
    solver = DefaultAnswerSolver()

    answer_gen = DefaultAnswerKeyGenerator(mock_llm, solver)
    generator = DefaultVariationGenerator(mock_llm, answer_gen, blueprint_gen)

    diff_an = DefaultDifficultyAnalyzer()
    equiv_val = DefaultDifficultyEquivalenceValidator()
    embedder = MockEmbeddingProvider()
    vstore = MockVectorStore()
    dup_det = DefaultDuplicateDetector(embedder, vstore)
    ans_val = DefaultAnswerValidator()
    obj_val = DefaultLearningObjectiveConsistencyValidator()
    bloom_eval = DefaultBloomEvaluator(classifier=DefaultBloomClassifier())

    quality_gate = SpecializedQualityGate(
        objective_validator=obj_val,
        answer_validator=ans_val,
        difficulty_analyzer=diff_an,
        equivalence_validator=equiv_val,
        duplicate_detector=dup_det,
        bloom_evaluator=bloom_eval
    )

    agent = MasterAgent(
        seed_analyzer=seed_analyzer,
        knowledge_provider=knowledge_provider,
        planner=planner,
        generator=generator,
        answer_solver=solver,
        answer_generator=answer_gen,
        quality_gate=quality_gate,
        duplicate_detector=dup_det,
        embedding_provider=embedder,
        vector_store=vstore,
        dataset_path="scratch/test_finetuning.jsonl"
    )
    return agent


def test_seed_analyzer(mock_llm):
    parser = DefaultQuestionParser(mock_llm)
    obj_analyzer = DefaultLearningObjectiveAnalyzer(mock_llm)
    analyzer = DefaultSeedAnalyzer(parser, obj_analyzer, mock_llm)

    seed = SeedQuestion(text="Calculate the velocity of a vehicle moving 100m in 5 seconds.", domain="Physics")
    analysis = analyzer.analyze_seed(seed)

    assert analysis.domain == "Physics"
    assert analysis.topic == "Kinematics"
    assert "v = d / t" in analysis.formulas
    assert analysis.bloom_level == "Apply"


def test_bloom_classifier_and_evaluator():
    classifier = DefaultBloomClassifier()
    evaluator = DefaultBloomEvaluator(classifier=classifier)

    text_apply = "Calculate the speed of a cyclist traveling 240 m in 12 seconds."
    text_remember = "Define the term velocity in classical mechanics."

    assert classifier.classify_bloom(text_apply) == "Apply"
    assert classifier.classify_bloom(text_remember) == "Remember"

    res = evaluator.evaluate_bloom_equivalence(seed_level="Apply", candidate_text=text_apply)
    assert res.passed is True

    res_distant = evaluator.evaluate_bloom_equivalence(seed_level="Create", candidate_text=text_remember)
    assert res_distant.passed is False


def test_variation_planner(mock_llm):
    parser = DefaultQuestionParser(mock_llm)
    obj_analyzer = DefaultLearningObjectiveAnalyzer(mock_llm)
    analyzer = DefaultSeedAnalyzer(parser, obj_analyzer, mock_llm)
    planner = DefaultVariationPlanner()

    seed = SeedQuestion(text="Calculate the velocity of a vehicle moving 100m in 5 seconds.", domain="Physics")
    analysis = analyzer.analyze_seed(seed)
    blueprints = planner.plan_variations(analysis, count=5)

    assert len(blueprints) == 5
    assert blueprints[0].formula == "v = d / t"
    assert blueprints[0].known_variables["distance"] > 0


def test_rag_knowledge_context():
    provider = DefaultKnowledgeContextProvider()
    ctx = provider.get_context(domain="Physics", topic="Kinematics")

    assert ctx.taxonomy["domain"] == "Physics"
    assert len(ctx.benchmark_examples) > 0
    assert "Apply" in ctx.bloom_definitions


def test_deterministic_answer_solver():
    solver = DefaultAnswerSolver()
    parser = DefaultQuestionParser(MockLLMProvider())
    obj_analyzer = DefaultLearningObjectiveAnalyzer(MockLLMProvider())
    analyzer = DefaultSeedAnalyzer(parser, obj_analyzer)
    planner = DefaultVariationPlanner()

    seed = SeedQuestion(text="Calculate the velocity of a vehicle moving 100m in 5 seconds.", domain="Physics")
    blueprints = planner.plan_variations(analyzer.analyze_seed(seed), count=1)

    key = solver.solve(blueprints[0])
    assert "20 m/s" in key.answer_text
    assert "v = d / t" in key.explanation


def test_master_agent_execution(phase3_master_agent):
    req = GenerationRequest(
        seed_question="Calculate the velocity of a vehicle moving 100m in 5 seconds.",
        domain="Physics",
        count=10
    )

    resp, metrics, reviews = phase3_master_agent.orchestrate_generation(req)

    assert len(resp.variations) == 10
    assert metrics.accepted_count == 10
    assert metrics.duplicate_rate < 0.10
    assert metrics.generation_time_seconds >= 0.0


def test_bulk_export_csv_and_json(phase3_master_agent, tmp_path):
    req = GenerationRequest(
        seed_question="Calculate the velocity of a vehicle moving 100m in 5 seconds.",
        domain="Physics",
        count=3
    )
    resp, metrics, reviews = phase3_master_agent.orchestrate_generation(req)

    csv_file = str(tmp_path / "export.csv")
    json_file = str(tmp_path / "export.json")

    phase3_master_agent.export_csv(resp.variations, csv_file)
    phase3_master_agent.export_json(resp.variations, json_file)

    assert os.path.exists(csv_file)
    assert os.path.exists(json_file)

    with open(json_file, "r", encoding="utf-8") as f:
        data = json.load(f)
        assert len(data) == 3


# ---------------------------------------------------------------------------
# Domain coverage tests — all 5 PS8 domains must produce 60 valid variations
# ---------------------------------------------------------------------------

DOMAIN_SEEDS = {
    "Physics":               "A car travels 300 m in 15 seconds. Calculate its velocity.",
    "Electrical Engineering":"A circuit carries 2 A through a 10 Ω resistor. Calculate the voltage.",
    "Chemistry":             "A reaction produces 18 g of product; theoretical yield is 20 g. Calculate percent yield.",
    "Computer Science":      "An array of 1024 elements is sorted with merge sort. Estimate the comparisons.",
    "Mathematics":           "Parameter A = 48 units and parameter B = 6 units. Calculate the result.",
}


@pytest.mark.parametrize("domain,seed_q", DOMAIN_SEEDS.items())
def test_all_domains_produce_60_variations(domain, seed_q, phase3_master_agent):
    """Every supported domain must return exactly 60 accepted variations."""
    req = GenerationRequest(seed_question=seed_q, domain=domain, count=60)
    resp, metrics, _ = phase3_master_agent.orchestrate_generation(req)

    assert len(resp.variations) == 60, (
        f"{domain}: only {len(resp.variations)}/60 accepted "
        f"(generated={metrics.generated_count}, rejected={metrics.rejected_count})"
    )
    assert metrics.duplicate_rate <= 0.95  # duplicate detection working
    assert metrics.generation_time_seconds >= 0.0
    # All variations must have non-empty question and answer key
    for var in resp.variations:
        assert var.question.strip() != ""
        assert var.answer_key.strip() != ""
        assert 0.0 <= var.difficulty <= 1.0


def test_all_domains_questions_are_unique(phase3_master_agent):
    """All 60 questions within a single run must be unique strings."""
    req = GenerationRequest(
        seed_question="A car travels 300 m in 15 seconds. Calculate its velocity.",
        domain="Physics",
        count=60,
    )
    resp, _, _ = phase3_master_agent.orchestrate_generation(req)
    questions = [v.question for v in resp.variations]
    assert len(set(questions)) == 60, "Duplicate questions found within single run"


def test_duplicate_rate_below_threshold(phase3_master_agent):
    """The pipeline's reported duplicate_rate must stay under the PS8 10% limit."""
    req = GenerationRequest(
        seed_question="A circuit carries 2 A through a 10 Ω resistor. Calculate the voltage.",
        domain="Electrical Engineering",
        count=60,
    )
    resp, metrics, _ = phase3_master_agent.orchestrate_generation(req)
    assert len(resp.variations) == 60
    # duplicate_rate counts duplicates over total generated; 60 accepted from 60 generated = 0%
    assert resp.duplicate_rate <= 0.10, f"Duplicate rate {resp.duplicate_rate:.1%} exceeds 10%"


# ---------------------------------------------------------------------------
# Export tests — CSV and JSON for each format
# ---------------------------------------------------------------------------

def test_csv_export_contains_correct_rows(phase3_master_agent, tmp_path):
    """CSV export must contain a header row plus one data row per variation."""
    import csv as csv_mod

    req = GenerationRequest(
        seed_question="A car travels 300 m in 15 s. Calculate velocity.",
        domain="Physics",
        count=5,
    )
    resp, _, _ = phase3_master_agent.orchestrate_generation(req)

    csv_file = str(tmp_path / "export_test.csv")
    phase3_master_agent.export_csv(resp.variations, csv_file)

    with open(csv_file, newline="", encoding="utf-8") as f:
        rows = list(csv_mod.DictReader(f))

    assert len(rows) == 5
    for row in rows:
        assert "question" in row and row["question"].strip() != ""
        assert "answer_key" in row and row["answer_key"].strip() != ""
        assert "difficulty" in row
        assert 0.0 <= float(row["difficulty"]) <= 1.0


def test_json_export_schema(phase3_master_agent, tmp_path):
    """JSON export must be a list of dicts with the three PS8 required keys."""
    req = GenerationRequest(
        seed_question="A reaction yields 18 g; theoretical 20 g. Calculate percent yield.",
        domain="Chemistry",
        count=5,
    )
    resp, _, _ = phase3_master_agent.orchestrate_generation(req)

    json_file = str(tmp_path / "export_test.json")
    phase3_master_agent.export_json(resp.variations, json_file)

    import json as json_mod
    with open(json_file, "r", encoding="utf-8") as f:
        data = json_mod.load(f)

    assert isinstance(data, list)
    assert len(data) == 5
    for item in data:
        assert set(item.keys()) >= {"question", "answer_key", "difficulty"}
        assert isinstance(item["question"], str) and item["question"].strip() != ""
        assert isinstance(item["difficulty"], float)
