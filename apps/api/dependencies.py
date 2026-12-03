"""
Dependency injection container for API routes.
Provides MasterAgent, services, repositories, RAG providers, and model providers (MockLLMProvider or LocalLLMProvider).
"""

from fastapi import Depends
from sqlalchemy.orm import Session

from packages.common.config import settings
from packages.common.exceptions import ProviderError
from packages.common.providers.mock_provider import MockLLMProvider, MockEmbeddingProvider, MockVectorStore
from packages.common.providers.local_provider import LocalLLMProvider
from packages.common.providers.ollama_embedding_provider import OllamaEmbeddingProvider
from packages.common.rag import DefaultKnowledgeContextProvider, InMemoryKnowledgeRetriever
from apps.api.database import get_db, engine, Base, _run_migrations
from apps.api.repository import GenerationRepository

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
from apps.orchestrator.interfaces import OrchestratorInterface

# Initialize database schema tables and run additive column migrations
Base.metadata.create_all(bind=engine)
_run_migrations()

# Shared in-memory vector index for the current application process.
_vector_store = MockVectorStore()
_knowledge_store = MockVectorStore()


def get_llm_provider():
    """
    Factory creating the configured LLM provider.
    Reads settings at call time (not import time) so environment variables
    set after process start are respected.
    Never silently falls back to MockLLMProvider when local/ollama is configured.
    """
    from packages.common.config import settings as _s  # re-read at call time
    provider_name = _s.llm_provider.lower()
    if provider_name in {"local", "ollama"}:
        return LocalLLMProvider(
            base_url=_s.local_base_url,
            model_name=_s.local_model,
            timeout=_s.llm_timeout,
            max_retries=_s.llm_max_retries,
        )
    if provider_name == "mock":
        return MockLLMProvider()
    raise ProviderError(f"Unsupported LLM provider: {_s.llm_provider!r}. "
                        f"Set LLM_PROVIDER to 'local' or 'mock'.")


def get_embedding_provider():
    """
    Factory creating the configured embedding provider.
    Reads settings at call time.
    Raises ProviderError if mock embeddings are requested alongside a real LLM.
    """
    from packages.common.config import settings as _s  # re-read at call time
    provider_name = _s.embedding_provider.lower()
    if provider_name in {"ollama", "local"}:
        return OllamaEmbeddingProvider(
            base_url=_s.local_base_url,
            model_name=_s.embedding_model,
            expected_dimension=_s.embedding_dimension,
            timeout=_s.embedding_timeout,
        )
    if provider_name == "mock":
        if _s.llm_provider.lower() in {"local", "ollama"}:
            raise ProviderError(
                "Mock embeddings cannot be used with local/ollama generation. "
                "Set EMBEDDING_PROVIDER=ollama."
            )
        return MockEmbeddingProvider(dimension=64)
    raise ProviderError(f"Unsupported embedding provider: {_s.embedding_provider!r}. "
                        f"Set EMBEDDING_PROVIDER to 'ollama' or 'mock'.")


def get_orchestrator() -> OrchestratorInterface:
    """Factory yielding configured MasterAgent instance."""
    llm = get_llm_provider()
    embedding_provider = get_embedding_provider()

    parser = DefaultQuestionParser(llm_provider=llm)
    objective_analyzer = DefaultLearningObjectiveAnalyzer(llm_provider=llm)
    seed_analyzer = DefaultSeedAnalyzer(parser=parser, objective_analyzer=objective_analyzer, llm_provider=llm)

    knowledge_retriever = InMemoryKnowledgeRetriever(embedding_provider, _knowledge_store)
    knowledge_retriever.ingest_document("kinematics-velocity", "Physics kinematics: velocity equals distance divided by time, v = d / t. Preserve units of m/s.", {"domain": "Physics", "type": "formula"})
    knowledge_retriever.ingest_document("circuits-ohms-law", "Electrical engineering: Ohm's law states voltage equals current times resistance, V = I * R.", {"domain": "Electrical Engineering", "type": "formula"})
    knowledge_retriever.ingest_document("chemistry-yield", "Chemistry: percent yield equals actual yield divided by theoretical yield multiplied by 100.", {"domain": "Chemistry", "type": "formula"})
    knowledge_retriever.ingest_document("cs-complexity", "Computer Science: algorithm analysis uses asymptotic operation counts and input-size complexity.", {"domain": "Computer Science", "type": "concept"})
    knowledge_retriever.ingest_document("math-parameter", "Mathematics: state given parameters, preserve the derivation, and report the result with correct units.", {"domain": "Mathematics", "type": "worked-example"})
    knowledge_provider = DefaultKnowledgeContextProvider(retriever=knowledge_retriever)
    planner = DefaultVariationPlanner()
    blueprint_generator = DefaultBlueprintGenerator()
    solver = DefaultAnswerSolver()

    answer_generator = DefaultAnswerKeyGenerator(llm_provider=llm, solver=solver)
    generator = DefaultVariationGenerator(
        llm_provider=llm,
        answer_generator=answer_generator,
        blueprint_generator=blueprint_generator
    )

    diff_analyzer = DefaultDifficultyAnalyzer()
    equiv_validator = DefaultDifficultyEquivalenceValidator()
    dup_detector = DefaultDuplicateDetector(embedding_provider=embedding_provider, vector_store=_vector_store)
    ans_validator = DefaultAnswerValidator()
    obj_validator = DefaultLearningObjectiveConsistencyValidator()
    bloom_evaluator = DefaultBloomEvaluator(classifier=DefaultBloomClassifier())

    quality_gate = SpecializedQualityGate(
        objective_validator=obj_validator,
        answer_validator=ans_validator,
        difficulty_analyzer=diff_analyzer,
        equivalence_validator=equiv_validator,
        duplicate_detector=dup_detector,
        bloom_evaluator=bloom_evaluator
    )

    agent = MasterAgent(
        seed_analyzer=seed_analyzer,
        knowledge_provider=knowledge_provider,
        planner=planner,
        generator=generator,
        answer_solver=solver,
        answer_generator=answer_generator,
        quality_gate=quality_gate,
        duplicate_detector=dup_detector,
        embedding_provider=embedding_provider,
        vector_store=_vector_store
    )
    return agent


def get_repository(db: Session = Depends(get_db)) -> GenerationRepository:
    """Dependency yielding GenerationRepository instance bound to DB session."""
    return GenerationRepository(db)
