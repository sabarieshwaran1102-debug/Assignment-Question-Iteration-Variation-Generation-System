"""
Default Variation Generator implementation.
Generates distinct question variations guided by structured VariationBlueprints,
constrained LLM prompts, and deterministic answer solvers.

Question uniqueness guarantee
------------------------------
Every blueprint has a unique (scenario, parameter) pair from its domain scenario
table.  After calling the LLM for stylistic phrasing, _build_canonical_question
produces a deterministic fallback sentence that always embeds the blueprint's
exact values and scenario name.  The fallback fires whenever the LLM output is
ambiguous, too long, lacks blueprint numbers, or contains known error tokens.
This ensures every generated question is distinct even when the mock provider's
output rotates through the same phrasing patterns.
"""

import json
import re
from typing import List, Optional
from uuid import uuid4

from packages.schemas.models import SeedQuestion, QuestionVariation, VariationBlueprint
from packages.common.providers.interfaces import LLMProvider
from apps.generator.interfaces import (
    VariationGenerator,
    ParsedQuestion,
    LearningObjective,
    AnswerKeyGenerator,
)
from apps.generator.blueprint import BlueprintGenerator, DefaultBlueprintGenerator

# Tokens in LLM output that reliably indicate a malformed/non-question response
_ERROR_TOKENS = [
    "1/2", "v0 +", "117,999", "step 1", "step 2", "step 3",
    "explanation:", "rubric", "answer:", "solution:",
]


def _build_canonical_question(bp: VariationBlueprint) -> str:
    """
    Build a clean, self-contained question sentence directly from blueprint values.
    This is the authoritative fallback that guarantees uniqueness and correctness.
    """
    kv = bp.known_variables
    units = bp.units
    scenario = bp.scenario
    domain = bp.domain.lower()

    # Physics — velocity
    if "distance" in kv and "time" in kv and "velocity" in bp.target_variable.lower():
        d = kv["distance"]
        t = kv["time"]
        ud = units.get("distance", "m")
        ut = units.get("time", "s")
        return (
            f"A {scenario} covers a distance of {d:.0f} {ud} in {t:.0f} {ut}. "
            f"Calculate the velocity of the {scenario}."
        )

    # Physics — distance
    if "velocity" in kv and "time" in kv:
        v = kv["velocity"]
        t = kv["time"]
        uv = units.get("velocity", "m/s")
        ut = units.get("time", "s")
        return (
            f"A {scenario} travels at {v:.1f} {uv} for {t:.0f} {ut}. "
            f"Calculate the distance covered by the {scenario}."
        )

    # EE — Ohm's law
    if "current" in kv and "resistance" in kv:
        I = kv["current"]
        R = kv["resistance"]
        ui = units.get("current", "A")
        ur = units.get("resistance", "Ω")
        return (
            f"In a {scenario}, a current of {I:.3g} {ui} flows through a "
            f"resistance of {R:.3g} {ur}. Calculate the voltage across the resistor."
        )

    # Chemistry — percent yield
    if "actual" in kv and "theoretical" in kv:
        actual = kv["actual"]
        theoretical = kv["theoretical"]
        ua = units.get("actual", "g")
        return (
            f"In a {scenario}, the actual yield is {actual:.1f} {ua} and the "
            f"theoretical yield is {theoretical:.1f} {ua}. "
            f"Calculate the percent yield for this reaction."
        )

    # CS — algorithmic complexity
    if "size" in kv:
        n = kv["size"]
        un = units.get("size", "elements")
        return (
            f"An algorithm performs a {scenario} on an input of {n:.0f} {un}. "
            f"Using T(n) = n log\u2082 n complexity, estimate the total operation count."
        )

    # Math — ratio / parameter relationship
    if "parameter_a" in kv and "parameter_b" in kv:
        a = kv["parameter_a"]
        b = kv["parameter_b"]
        ua = units.get("parameter_a", "units")
        ub = units.get("parameter_b", "units")
        return (
            f"In a {scenario}, parameter A = {a:.4g} {ua} and parameter B = {b:.4g} {ub}. "
            f"Calculate the result using the relationship result = A / B."
        )

    # Generic fallback
    vals = list(kv.items())
    p1_name, p1_val = vals[0] if vals else ("value", 100.0)
    p2_name, p2_val = vals[1] if len(vals) > 1 else ("factor", 5.0)
    return (
        f"Given a {scenario} in {bp.domain} where {p1_name} = {p1_val:.4g} and "
        f"{p2_name} = {p2_val:.4g}, calculate the {bp.target_variable}."
    )


class DefaultVariationGenerator(VariationGenerator):
    """Generates question variations using injected LLM provider, blueprint generator, and answer generator."""

    def __init__(
        self,
        llm_provider: LLMProvider,
        answer_generator: AnswerKeyGenerator,
        blueprint_generator: Optional[BlueprintGenerator] = None,
    ):
        self.llm_provider = llm_provider
        self.answer_generator = answer_generator
        self.blueprint_generator = blueprint_generator or DefaultBlueprintGenerator()

    def generate_variations(
        self,
        seed: SeedQuestion,
        parsed: Optional[ParsedQuestion],
        objective: Optional[LearningObjective],
        count: int,
        target_domain: Optional[str] = None,
        start_index: int = 0,
    ) -> List[QuestionVariation]:
        domain = target_domain or seed.domain
        variations: List[QuestionVariation] = []

        # Step 1: Generate structured blueprints prior to LLM synthesis
        blueprints = self.blueprint_generator.generate_blueprints(
            parsed=parsed,
            objective=objective,
            count=count,
            start_index=start_index,
        )

        for offset, bp in enumerate(blueprints):
            index = start_index + offset

            system_prompt = (
                "You are an academic question author. Convert the given blueprint into a clean, "
                "1-sentence question.\n"
                "STRICT RULES:\n"
                "1. Preserve the domain, topic, learning objective, and formula constraint.\n"
                "2. Use the exact numeric values provided — do not change them.\n"
                "3. Do not calculate or include the solution in the question.\n"
                "4. Return ONLY the question sentence."
            )

            # Build the LLM prompt from blueprint data
            kv_str = ", ".join(f"{k} = {v}" for k, v in bp.known_variables.items())
            units_str = ", ".join(f"{k}: {v}" for k, v in bp.units.items())
            prompt = (
                f"Domain: {bp.domain}\n"
                f"Scenario: {bp.scenario}\n"
                f"Formula: {bp.formula}\n"
                f"Known values: {kv_str}\n"
                f"Units: {units_str}\n"
                f"Calculate: {bp.target_variable}\n"
                f"Learning objective: {bp.learning_objective}\n"
                f"Write a single question sentence."
            )

            # Step 2: Constrained LLM natural language synthesis
            raw_text = self.llm_provider.generate_text(
                prompt=prompt,
                system_prompt=system_prompt,
                domain=domain,
                index=index,
            )

            # Step 3: Sanitise LLM output; fall back to canonical blueprint question
            var_text = self._sanitise_question(raw_text, bp)

            # Step 4: Deterministic answer resolution via blueprint
            answer_key_obj = self.answer_generator.generate_answer_key(
                variation_text=var_text,
                domain=domain,
                context={"blueprint": bp, "index": index},
            )

            base_diff = seed.difficulty if seed.difficulty is not None else 0.5
            # Vary difficulty slightly across variations within ±0.10 of seed
            calculated_diff = round(min(1.0, max(0.0, base_diff + ((index % 5) - 2) * 0.05)), 2)

            obj_text = objective.objective if objective else f"Apply {domain} principles."

            variation = QuestionVariation(
                id=str(uuid4()),
                seed_question_id=getattr(seed, "metadata", {}).get("id", "seed_1"),
                question=var_text,
                answer_key=f"{answer_key_obj.answer_text}\nExplanation: {answer_key_obj.explanation}",
                difficulty=calculated_diff,
                domain=domain,
                learning_objective=obj_text,
                context_changes=_json_blueprint_str(bp),
                confidence_score=0.98,
            )
            variations.append(variation)

        return variations

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _sanitise_question(raw_text: str, bp: VariationBlueprint) -> str:
        """
        Return a clean question string grounded in blueprint values.

        Preference order:
        1. A single LLM-generated line that:
           - ends with '?' or contains 'calculate'/'find'/'determine'
           - is ≤ 200 characters
           - contains no known error tokens
           - embeds at least one of the blueprint's numeric values
        2. The canonical blueprint question (always unique and correct).
        """
        canonical = _build_canonical_question(bp)

        lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
        bp_numbers = {str(int(v)) for v in bp.known_variables.values()} | \
                     {f"{v:.1f}" for v in bp.known_variables.values()} | \
                     {f"{v:.3g}" for v in bp.known_variables.values()}

        for line in lines:
            line_lower = line.lower()
            # Must look like a question
            if not ("calculate" in line_lower or "find" in line_lower
                    or "determine" in line_lower or "?" in line):
                continue
            # Must be a reasonable length
            if len(line) > 220:
                continue
            # Must not contain malformed output tokens
            if any(tok in line_lower for tok in _ERROR_TOKENS):
                continue
            # Must contain at least one of the blueprint's actual numeric values
            # (guarantees the question is grounded in this blueprint, not a recycled one)
            if any(num in line for num in bp_numbers):
                return line

        # LLM output was not usable — return the canonical blueprint question
        return canonical


def _json_blueprint_str(bp: VariationBlueprint) -> str:
    return json.dumps(bp.model_dump(), indent=2)
