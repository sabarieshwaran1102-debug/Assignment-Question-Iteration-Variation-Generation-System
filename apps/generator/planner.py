"""
Variation Planner module.
Creates diverse VariationBlueprints with 8 rotating strategy patterns.
Delegates all scenario/parameter selection to blueprint._make_blueprint
so every domain gets its own realistic scenario table.
"""

from abc import ABC, abstractmethod
from typing import List, Optional

from packages.schemas.models import VariationBlueprint, SeedQuestionAnalysis, RAGKnowledgeContext
from apps.generator.blueprint import _make_blueprint, STRATEGIES


class VariationPlanner(ABC):

    @abstractmethod
    def plan_variations(
        self,
        analysis: SeedQuestionAnalysis,
        count: int,
        rag_context: Optional[RAGKnowledgeContext] = None,
        start_index: int = 0,
    ) -> List[VariationBlueprint]:
        pass

    @abstractmethod
    def repair_blueprint(
        self,
        blueprint: VariationBlueprint,
        failure_reasons: List[str],
    ) -> VariationBlueprint:
        pass


class DefaultVariationPlanner(VariationPlanner):

    def plan_variations(
        self,
        analysis: SeedQuestionAnalysis,
        count: int,
        rag_context: Optional[RAGKnowledgeContext] = None,
        start_index: int = 0,
    ) -> List[VariationBlueprint]:
        domain = analysis.domain
        topic = analysis.topic or analysis.subtopic or "Core Principles"
        obj_text = analysis.learning_objective or f"Apply {domain} principles."
        bloom = analysis.bloom_level or "Apply"

        blueprints: List[VariationBlueprint] = []
        for offset in range(count):
            index = start_index + offset
            strategy = STRATEGIES[index % len(STRATEGIES)]
            bp = _make_blueprint(
                domain=domain,
                topic=topic,
                obj_text=obj_text,
                index=index,
                strategy=strategy,
                bloom_level=bloom,
            )
            blueprints.append(bp)
        return blueprints

    def repair_blueprint(
        self,
        blueprint: VariationBlueprint,
        failure_reasons: List[str],
    ) -> VariationBlueprint:
        repaired = blueprint.model_copy(deep=True)
        reasons = " ".join(failure_reasons).lower()
        kv = repaired.known_variables

        if "duplicate" in reasons:
            curr = STRATEGIES.index(repaired.strategy_name) if repaired.strategy_name in STRATEGIES else 0
            repaired.strategy_name = STRATEGIES[(curr + 3) % len(STRATEGIES)]
            repaired.scenario = f"alternative {repaired.scenario}"
            if "distance" in kv:
                kv["distance"] = round(kv["distance"] + 120.0, 1)
            elif "current" in kv:
                kv["current"] = round(kv["current"] * 1.5, 4)
            elif "actual" in kv:
                kv["actual"] = round(kv["actual"] + 2.0, 1)
                kv["theoretical"] = round(kv["theoretical"] + 2.0, 1)
            elif "size" in kv:
                kv["size"] = round(kv["size"] * 2.0)
            elif "parameter_a" in kv:
                kv["parameter_a"] = round(kv["parameter_a"] + 10.0, 1)

        if "objective" in reasons or "bloom" in reasons:
            repaired.target_bloom_level = "Apply"
            repaired.task_type = "quantitative calculation"

        if "difficulty" in reasons:
            if "distance" in kv:
                kv["distance"] = round(kv["distance"] * 1.5, 1)
            elif "size" in kv:
                kv["size"] = round(kv["size"] * 1.5)
            elif "parameter_a" in kv:
                kv["parameter_a"] = round(kv["parameter_a"] * 1.5, 1)

        if "answer" in reasons:
            if "distance" in kv:
                kv["distance"] = 200.0
                kv["time"] = 10.0
            elif "current" in kv:
                kv["current"] = 2.0
                kv["resistance"] = 50.0
            elif "actual" in kv:
                kv["actual"] = 18.0
                kv["theoretical"] = 20.0
            elif "size" in kv:
                kv["size"] = 1024.0
                kv["constant"] = 1.0
            elif "parameter_a" in kv:
                kv["parameter_a"] = 60.0
                kv["parameter_b"] = 12.0

        return repaired
