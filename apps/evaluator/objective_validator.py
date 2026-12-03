"""
Learning Objective Consistency Validator.

Validates that a candidate variation preserves the pedagogical intent of the seed
question.  Uses a two-tier approach:

Tier 1 — Subtopic conflict detection (hard fail):
  Detects explicit cross-domain subtopic conflicts using keyword patterns.
  E.g. a kinematics seed must not map to a thermodynamics candidate.

Tier 2 — Domain keyword presence (soft check):
  When the seed contains strong domain indicators, the candidate must retain
  at least one related keyword.  Prevents drift to completely unrelated domains
  while allowing surface rephrasing.

Both tiers must pass for the validator to return True.
"""

import re
from typing import Optional, Set
from apps.evaluator.interfaces import LearningObjectiveValidator

# --------------------------------------------------------------------- Tier 1
# Mutually exclusive subtopic groups.  If the seed matches group A and the
# candidate matches a *different* group without also matching group A, it fails.
_SUBTOPICS = {
    "kinematics":      re.compile(r"\b(velocity|speed|distance|displacement|acceleration|kinematics|motion|projectile|trajectory|stopping distance)\b", re.I),
    "thermodynamics":  re.compile(r"\b(carnot|heat engine|thermal efficiency|entropy|reservoir|thermodynamic|isothermal|adiabatic)\b", re.I),
    "circuits":        re.compile(r"\b(rlc|circuit|resistor|capacitor|inductor|voltage|current|impedance|resonance|ohm)\b", re.I),
    "cs_algorithms":   re.compile(r"\b(sorting|search|binary tree|asymptotic|dijkstra|graph|algorithm|complexity|hash|trie|heap)\b", re.I),
    "chemistry":       re.compile(r"\b(yield|reaction|molar|titration|stoichiometry|reagent|catalyst|equilibrium|ph)\b", re.I),
    "statistics":      re.compile(r"\b(probability|mean|variance|distribution|hypothesis|regression|confidence interval|chi.squared)\b", re.I),
    "quantum":         re.compile(r"\b(quantum|wave function|eigenvalue|schrodinger|photon|electron spin|orbital)\b", re.I),
}

# Groups that are mutually exclusive with each other
_EXCLUSIVE_PAIRS = [
    ("kinematics",    "thermodynamics"),
    ("kinematics",    "chemistry"),
    ("kinematics",    "quantum"),
    ("thermodynamics","cs_algorithms"),
    ("thermodynamics","chemistry"),
    ("circuits",      "cs_algorithms"),
    ("circuits",      "chemistry"),
    ("cs_algorithms", "chemistry"),
    ("cs_algorithms", "statistics"),
    ("quantum",       "cs_algorithms"),
    ("quantum",       "chemistry"),
    ("statistics",    "quantum"),
]

# --------------------------------------------------------------------- Tier 2
# If a seed contains these strong domain markers, the candidate must have at
# least one token from the same group.
_DOMAIN_MARKERS = {
    "physics_motion": re.compile(r"\b(velocity|speed|distance|time|acceleration|force|mass)\b", re.I),
    "electrical":     re.compile(r"\b(voltage|current|resistance|ohm|circuit|watt|ampere)\b", re.I),
    "chemistry":      re.compile(r"\b(yield|mole|reaction|acid|base|titration|reagent)\b", re.I),
    "cs_core":        re.compile(r"\b(algorithm|array|sort|search|tree|graph|complexity|function|code)\b", re.I),
    "math_calc":      re.compile(r"\b(integral|derivative|matrix|vector|eigenvalue|probability|limit)\b", re.I),
}


def _get_subtopics(text: str) -> Set[str]:
    return {k for k, pat in _SUBTOPICS.items() if pat.search(text)}


def _get_domain_markers(text: str) -> Set[str]:
    return {k for k, pat in _DOMAIN_MARKERS.items() if pat.search(text)}


class DefaultLearningObjectiveConsistencyValidator(LearningObjectiveValidator):

    def validate_objective(
        self,
        seed_question_text: str,
        candidate_text: str,
        domain: Optional[str] = None,
    ) -> bool:
        seed_topics = _get_subtopics(seed_question_text)
        cand_topics = _get_subtopics(candidate_text)

        # Tier 1: mutually exclusive subtopic conflict check
        for group_a, group_b in _EXCLUSIVE_PAIRS:
            seed_has_a = group_a in seed_topics
            seed_has_b = group_b in seed_topics
            cand_has_a = group_a in cand_topics
            cand_has_b = group_b in cand_topics

            # Seed is firmly in group_a (not group_b) but candidate shifted to group_b
            if seed_has_a and not seed_has_b and cand_has_b and not cand_has_a:
                return False
            # Mirror
            if seed_has_b and not seed_has_a and cand_has_a and not cand_has_b:
                return False

        # Tier 2: domain-marker presence check
        seed_markers = _get_domain_markers(seed_question_text)
        cand_markers = _get_domain_markers(candidate_text)

        # If seed has strong domain markers and candidate has zero overlap,
        # but candidate *does* have markers from a different group → reject.
        if seed_markers and cand_markers:
            overlap = seed_markers & cand_markers
            if not overlap:
                # Both sides have markers but no shared ones — likely domain drift
                return False

        return True
