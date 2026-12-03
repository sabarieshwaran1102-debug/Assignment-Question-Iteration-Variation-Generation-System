"""
Real Ollama integration tests.
Requires: Ollama running at localhost:11434, qwen3:4b and nomic-embed-text:latest pulled.

All tests are skipped automatically when Ollama is unavailable, so the
test suite passes cleanly in CI/offline environments.

Run these explicitly with:
    pytest tests/test_ollama_integration.py -v
"""

import json
import math
import os
import urllib.request
import pytest

# ---------------------------------------------------------------------------
# Skip markers — evaluated once at collection time
# ---------------------------------------------------------------------------

def _ollama_running() -> bool:
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=3.0) as r:
            return r.status == 200
    except Exception:
        return False


def _model_available(name: str) -> bool:
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=3.0) as r:
            data = json.loads(r.read())
        models = [m.get("name", "") for m in data.get("models", [])]
        base = name.split(":")[0]
        return any(base in m for m in models)
    except Exception:
        return False


OLLAMA_UP        = _ollama_running()
QWEN3_AVAILABLE  = _model_available("qwen3:4b") if OLLAMA_UP else False
NOMIC_AVAILABLE  = _model_available("nomic-embed-text") if OLLAMA_UP else False

skip_no_ollama = pytest.mark.skipif(not OLLAMA_UP, reason="Ollama not running at localhost:11434")
skip_no_qwen3  = pytest.mark.skipif(not QWEN3_AVAILABLE, reason="qwen3:4b not pulled in Ollama")
skip_no_nomic  = pytest.mark.skipif(not NOMIC_AVAILABLE, reason="nomic-embed-text not pulled in Ollama")
skip_no_both   = pytest.mark.skipif(
    not (QWEN3_AVAILABLE and NOMIC_AVAILABLE),
    reason="qwen3:4b and/or nomic-embed-text not available",
)


# ---------------------------------------------------------------------------
# Provider availability
# ---------------------------------------------------------------------------

class TestOllamaAvailability:

    @skip_no_ollama
    def test_ollama_is_running(self):
        assert _ollama_running()

    @skip_no_ollama
    def test_qwen3_4b_listed(self):
        assert _model_available("qwen3:4b"), "qwen3:4b not found in ollama list"

    @skip_no_ollama
    def test_nomic_embed_listed(self):
        assert _model_available("nomic-embed-text"), "nomic-embed-text not found in ollama list"

    @skip_no_ollama
    def test_local_provider_is_available(self):
        import sys; sys.path.insert(0, ".")
        from packages.common.providers.local_provider import LocalLLMProvider
        p = LocalLLMProvider(model_name="qwen3:4b")
        assert p.is_available() is True

    @skip_no_ollama
    def test_embedding_provider_is_available(self):
        from packages.common.providers.ollama_embedding_provider import OllamaEmbeddingProvider
        p = OllamaEmbeddingProvider(model_name="nomic-embed-text:latest", expected_dimension=768)
        assert p.is_available() is True


# ---------------------------------------------------------------------------
# Text generation — Qwen 3 4B
# ---------------------------------------------------------------------------

class TestQwen3TextGeneration:

    @skip_no_qwen3
    def test_generate_text_returns_non_empty(self):
        from packages.common.providers.local_provider import LocalLLMProvider
        p = LocalLLMProvider(model_name="qwen3:4b", timeout=30.0)
        result = p.generate_text(
            "Say exactly: hello",
            system_prompt="Reply with one word only.",
        )
        assert isinstance(result, str)
        assert len(result.strip()) > 0

    @skip_no_qwen3
    def test_generate_text_no_think_tags_in_output(self):
        from packages.common.providers.local_provider import LocalLLMProvider
        p = LocalLLMProvider(model_name="qwen3:4b", timeout=30.0)
        result = p.generate_text("What is 2+2?", system_prompt="Answer with one number only.")
        assert "<think>" not in result.lower(), f"think tag found in output: {result[:200]}"

    @skip_no_qwen3
    def test_generate_text_returns_string_not_mock(self):
        from packages.common.providers.local_provider import LocalLLMProvider
        from packages.common.providers.mock_provider import MockLLMProvider
        p = LocalLLMProvider(model_name="qwen3:4b", timeout=30.0)
        assert not isinstance(p, MockLLMProvider)
        result = p.generate_text(
            "Reply with one word: yes",
            system_prompt="Reply with exactly one word.",
        )
        assert isinstance(result, str)
        assert len(result.strip()) > 0
        # Mock provider always returns a fixed template containing "[Variation #"
        assert "[Variation #" not in result, "Output looks like mock provider output"

    @skip_no_qwen3
    def test_generate_question_variation(self):
        """Generate a real physics question variation using Qwen 3 4B."""
        from packages.common.providers.local_provider import LocalLLMProvider
        p = LocalLLMProvider(model_name="qwen3:4b", timeout=90.0)
        system = (
            "You are an academic question author. Write a single 1-sentence physics question. "
            "Return ONLY the question sentence. No explanation."
        )
        prompt = (
            "Domain: Physics\nScenario: cyclist\nDistance: 240 m\nTime: 12 s\n"
            "Formula: v = d / t\nTask: calculate velocity\n"
            "Write one question sentence."
        )
        result = p.generate_text(prompt, system_prompt=system)
        assert len(result) > 10
        assert "<think>" not in result.lower()
        lower = result.lower()
        has_physics = any(w in lower for w in ["velocity", "speed", "distance", "time", "calculate", "cyclist", "m/s"])
        assert has_physics, f"Question lacks physics vocabulary: {result}"


# ---------------------------------------------------------------------------
# Structured JSON generation — Qwen 3 4B
# ---------------------------------------------------------------------------

class TestQwen3StructuredGeneration:

    @skip_no_qwen3
    def test_generate_structured_returns_pydantic_object(self):
        from pydantic import BaseModel
        from packages.common.providers.local_provider import LocalLLMProvider

        class SimpleAnswer(BaseModel):
            answer: str
            value: float

        p = LocalLLMProvider(model_name="qwen3:4b")
        result = p.generate_structured(
            prompt='A car travels 200m in 10s. The velocity is 20 m/s. Return JSON.',
            schema=SimpleAnswer,
        )
        assert isinstance(result, SimpleAnswer)
        assert result.answer != ""

    @skip_no_qwen3
    def test_generate_structured_no_think_tags(self):
        from pydantic import BaseModel
        from packages.common.providers.local_provider import LocalLLMProvider

        class ShortAnswer(BaseModel):
            text: str

        p = LocalLLMProvider(model_name="qwen3:4b")
        result = p.generate_structured(
            prompt="Return a JSON object with field 'text' set to 'hello'.",
            schema=ShortAnswer,
        )
        assert isinstance(result, ShortAnswer)
        assert "<think>" not in result.text.lower()

    @skip_no_qwen3
    def test_structured_answer_key_generation(self):
        """Full AnswerKey structured output via Qwen 3 — validates schema compliance."""
        from packages.schemas.models import AnswerKey
        from packages.common.providers.local_provider import LocalLLMProvider
        p = LocalLLMProvider(model_name="qwen3:4b", timeout=60.0)
        result = p.generate_structured(
            prompt=(
                "Fill in this AnswerKey JSON for the following:\n"
                "question_text: 'A cyclist travels 240m in 12s. Calculate velocity.'\n"
                "answer_text: '20 m/s'\n"
                "explanation: 'v = d/t = 240/12 = 20 m/s'\n"
                "rubric_points: ['Applies v=d/t (100%)']"
            ),
            schema=AnswerKey,
        )
        assert isinstance(result, AnswerKey)
        assert result.answer_text.strip() != ""
        assert result.question_text.strip() != ""


# ---------------------------------------------------------------------------
# Embeddings — Nomic Embed Text
# ---------------------------------------------------------------------------

class TestNomicEmbeddings:

    @skip_no_nomic
    def test_embed_text_returns_768_dimensions(self):
        from packages.common.providers.ollama_embedding_provider import OllamaEmbeddingProvider
        p = OllamaEmbeddingProvider(model_name="nomic-embed-text:latest", expected_dimension=768)
        vec = p.embed_text("A cyclist travels 240m in 12 seconds.")
        assert len(vec) == 768

    @skip_no_nomic
    def test_embed_text_values_are_finite_floats(self):
        import math
        from packages.common.providers.ollama_embedding_provider import OllamaEmbeddingProvider
        p = OllamaEmbeddingProvider(model_name="nomic-embed-text:latest", expected_dimension=768)
        vec = p.embed_text("hello world")
        assert all(isinstance(v, float) for v in vec)
        assert all(math.isfinite(v) for v in vec)

    @skip_no_nomic
    def test_different_texts_produce_different_vectors(self):
        from packages.common.providers.ollama_embedding_provider import OllamaEmbeddingProvider
        import numpy as np
        p = OllamaEmbeddingProvider(model_name="nomic-embed-text:latest", expected_dimension=768)
        v1 = p.embed_text("A cyclist travels 240m in 12 seconds.")
        v2 = p.embed_text("The capital of France is Paris.")
        # Real embeddings for different texts should not be identical
        assert v1 != v2

    @skip_no_nomic
    def test_similar_texts_have_high_cosine_similarity(self):
        import numpy as np
        from packages.common.providers.ollama_embedding_provider import OllamaEmbeddingProvider
        p = OllamaEmbeddingProvider(model_name="nomic-embed-text:latest", expected_dimension=768)
        v1 = np.array(p.embed_text("Calculate velocity of a car moving 100m in 5s."))
        v2 = np.array(p.embed_text("Find the speed of a vehicle that travels 100 metres in 5 seconds."))
        v1 /= np.linalg.norm(v1)
        v2 /= np.linalg.norm(v2)
        sim = float(np.dot(v1, v2))
        assert sim > 0.7, f"Similar sentences should have cosine similarity > 0.7, got {sim:.4f}"

    @skip_no_nomic
    def test_embed_batch_returns_correct_count(self):
        from packages.common.providers.ollama_embedding_provider import OllamaEmbeddingProvider
        p = OllamaEmbeddingProvider(model_name="nomic-embed-text:latest", expected_dimension=768)
        texts = ["first sentence", "second sentence", "third sentence"]
        vecs = p.embed_batch(texts)
        assert len(vecs) == 3
        assert all(len(v) == 768 for v in vecs)

    @skip_no_nomic
    def test_duplicate_detector_with_real_embeddings(self):
        """Verify duplicate detection works correctly with real Nomic embeddings."""
        from packages.common.providers.ollama_embedding_provider import OllamaEmbeddingProvider
        from packages.common.providers.mock_provider import MockVectorStore
        from apps.evaluator.duplicate import DefaultDuplicateDetector
        emb = OllamaEmbeddingProvider(model_name="nomic-embed-text:latest", expected_dimension=768)
        store = MockVectorStore()
        det = DefaultDuplicateDetector(embedding_provider=emb, vector_store=store)

        q1 = "A car travels 100m in 5 seconds. Calculate the velocity."
        q2 = "A vehicle moves 100 metres in 5 seconds. Find the speed."      # near-duplicate
        q3 = "Explain the Haber process for ammonia synthesis in chemistry."  # unrelated

        result_dup = det.check_duplicate(q2, [q1], threshold=0.70)
        result_diff = det.check_duplicate(q3, [q1], threshold=0.85)

        assert result_dup.similarity_score > 0.60, \
            f"Similar questions should score > 0.60, got {result_dup.similarity_score:.4f}"
        assert result_diff.is_duplicate is False, \
            f"Unrelated question flagged as duplicate (score={result_diff.similarity_score:.4f})"


# ---------------------------------------------------------------------------
# Full pipeline integration with real Ollama
# ---------------------------------------------------------------------------

class TestFullPipelineOllama:

    @skip_no_both
    def test_pipeline_uses_local_provider_not_mock(self):
        """MasterAgent with local providers must NOT instantiate any MockLLMProvider."""
        import os, sys
        sys.path.insert(0, ".")

        from packages.common.providers.local_provider import LocalLLMProvider
        from packages.common.providers.mock_provider import MockLLMProvider, MockEmbeddingProvider, MockVectorStore
        from packages.common.providers.ollama_embedding_provider import OllamaEmbeddingProvider
        from packages.common.rag import DefaultKnowledgeContextProvider, InMemoryKnowledgeRetriever
        from packages.schemas.models import GenerationRequest
        from apps.generator.parser import DefaultQuestionParser
        from apps.generator.objective import DefaultLearningObjectiveAnalyzer
        from apps.generator.answer import DefaultAnswerKeyGenerator
        from apps.generator.variation import DefaultVariationGenerator
        from apps.generator.seed_analyzer import DefaultSeedAnalyzer
        from apps.generator.planner import DefaultVariationPlanner
        from apps.generator.blueprint import DefaultBlueprintGenerator
        from apps.generator.solver import DefaultAnswerSolver
        from apps.evaluator.difficulty import DefaultDifficultyAnalyzer, DefaultDifficultyEquivalenceValidator
        from apps.evaluator.duplicate import DefaultDuplicateDetector
        from apps.evaluator.answer_validator import DefaultAnswerValidator
        from apps.evaluator.objective_validator import DefaultLearningObjectiveConsistencyValidator
        from apps.evaluator.bloom import DefaultBloomClassifier, DefaultBloomEvaluator
        from apps.evaluator.specialized import SpecializedQualityGate
        from apps.orchestrator.agent import MasterAgent

        llm = LocalLLMProvider(model_name="qwen3:4b", timeout=120.0)
        emb = OllamaEmbeddingProvider(model_name="nomic-embed-text:latest", expected_dimension=768)
        vs  = MockVectorStore()
        ks  = MockVectorStore()

        # Confirm neither is mock
        assert not isinstance(llm, MockLLMProvider), "LLM must not be MockLLMProvider"
        assert not isinstance(emb, MockEmbeddingProvider), "Embedding must not be MockEmbeddingProvider"

        knowledge_retriever = InMemoryKnowledgeRetriever(emb, ks)
        knowledge_retriever.ingest_document("kinematics", "v = d / t", {"domain": "Physics"})
        knowledge_provider = DefaultKnowledgeContextProvider(retriever=knowledge_retriever)

        solver = DefaultAnswerSolver()
        answer_gen = DefaultAnswerKeyGenerator(llm_provider=llm, solver=solver)
        generator = DefaultVariationGenerator(
            llm_provider=llm,
            answer_generator=answer_gen,
            blueprint_generator=DefaultBlueprintGenerator(),
        )
        quality_gate = SpecializedQualityGate(
            objective_validator=DefaultLearningObjectiveConsistencyValidator(),
            answer_validator=DefaultAnswerValidator(),
            difficulty_analyzer=DefaultDifficultyAnalyzer(),
            equivalence_validator=DefaultDifficultyEquivalenceValidator(),
            duplicate_detector=DefaultDuplicateDetector(embedding_provider=emb, vector_store=vs),
            bloom_evaluator=DefaultBloomEvaluator(classifier=DefaultBloomClassifier()),
        )
        agent = MasterAgent(
            seed_analyzer=DefaultSeedAnalyzer(
                DefaultQuestionParser(llm),
                DefaultLearningObjectiveAnalyzer(llm),
                llm,
            ),
            knowledge_provider=knowledge_provider,
            planner=DefaultVariationPlanner(),
            generator=generator,
            answer_solver=solver,
            answer_generator=answer_gen,
            quality_gate=quality_gate,
            duplicate_detector=DefaultDuplicateDetector(embedding_provider=emb, vector_store=vs),
            embedding_provider=emb,
            vector_store=vs,
        )

        req = GenerationRequest(
            seed_question="A car travels 300m in 15 seconds. Calculate its velocity.",
            domain="Physics",
            count=1,
        )
        response, metrics, _ = agent.orchestrate_generation(req)

        assert len(response.variations) == 1, \
            f"Expected 1 variation, got {len(response.variations)}"
        for v in response.variations:
            assert v.question.strip() != ""
            assert v.answer_key.strip() != ""
            assert 0.0 <= v.difficulty <= 1.0
            # Verify question text is not mock-provider template output
            assert "[Variation #" not in v.question, \
                f"Question looks like mock output: {v.question[:100]}"

    @skip_no_both
    def test_pipeline_questions_contain_physics_vocabulary(self):
        """Real Qwen-generated questions should contain recognisable physics terms."""
        import sys; sys.path.insert(0, ".")
        from packages.common.providers.local_provider import LocalLLMProvider
        from packages.common.providers.ollama_embedding_provider import OllamaEmbeddingProvider
        from packages.common.providers.mock_provider import MockVectorStore
        from packages.common.rag import DefaultKnowledgeContextProvider
        from packages.schemas.models import GenerationRequest
        from apps.generator.parser import DefaultQuestionParser
        from apps.generator.objective import DefaultLearningObjectiveAnalyzer
        from apps.generator.answer import DefaultAnswerKeyGenerator
        from apps.generator.variation import DefaultVariationGenerator
        from apps.generator.seed_analyzer import DefaultSeedAnalyzer
        from apps.generator.planner import DefaultVariationPlanner
        from apps.generator.blueprint import DefaultBlueprintGenerator
        from apps.generator.solver import DefaultAnswerSolver
        from apps.evaluator.difficulty import DefaultDifficultyAnalyzer, DefaultDifficultyEquivalenceValidator
        from apps.evaluator.duplicate import DefaultDuplicateDetector
        from apps.evaluator.answer_validator import DefaultAnswerValidator
        from apps.evaluator.objective_validator import DefaultLearningObjectiveConsistencyValidator
        from apps.evaluator.bloom import DefaultBloomClassifier, DefaultBloomEvaluator
        from apps.evaluator.specialized import SpecializedQualityGate
        from apps.orchestrator.agent import MasterAgent

        llm = LocalLLMProvider(model_name="qwen3:4b", timeout=180.0)
        emb = OllamaEmbeddingProvider(model_name="nomic-embed-text:latest", expected_dimension=768)
        vs = MockVectorStore()

        solver = DefaultAnswerSolver()
        answer_gen = DefaultAnswerKeyGenerator(llm_provider=llm, solver=solver)
        generator = DefaultVariationGenerator(
            llm_provider=llm,
            answer_generator=answer_gen,
            blueprint_generator=DefaultBlueprintGenerator(),
        )
        quality_gate = SpecializedQualityGate(
            objective_validator=DefaultLearningObjectiveConsistencyValidator(),
            answer_validator=DefaultAnswerValidator(),
            difficulty_analyzer=DefaultDifficultyAnalyzer(),
            equivalence_validator=DefaultDifficultyEquivalenceValidator(),
            duplicate_detector=DefaultDuplicateDetector(embedding_provider=emb, vector_store=vs),
            bloom_evaluator=DefaultBloomEvaluator(classifier=DefaultBloomClassifier()),
        )
        agent = MasterAgent(
            seed_analyzer=DefaultSeedAnalyzer(
                DefaultQuestionParser(llm), DefaultLearningObjectiveAnalyzer(llm), llm
            ),
            knowledge_provider=DefaultKnowledgeContextProvider(),
            planner=DefaultVariationPlanner(),
            generator=generator,
            answer_solver=solver,
            answer_generator=answer_gen,
            quality_gate=quality_gate,
            duplicate_detector=DefaultDuplicateDetector(embedding_provider=emb, vector_store=vs),
            embedding_provider=emb,
            vector_store=vs,
        )
        req = GenerationRequest(
            seed_question="A train moves 450m in 15 seconds. Calculate its velocity.",
            domain="Physics",
            count=1,
        )
        response, _, _ = agent.orchestrate_generation(req)
        assert len(response.variations) == 1
        physics_terms = {"velocity", "speed", "distance", "time", "m/s", "calculate", "find"}
        for v in response.variations:
            lower = v.question.lower()
            has_term = any(t in lower for t in physics_terms)
            assert has_term, f"No physics vocabulary in: {v.question}"
