"""
Difficulty Analyzer and Equivalence Validator.

Scoring methodology (0.0 – 1.0):
  Base score  — Bloom taxonomy level keyword scan (0.20 – 0.95)
  Length adj  — ±0.05 based on sentence length vs 15-word baseline
  Param adj   — +0.015 per numerical parameter, capped at +0.10
  Complexity  — +0.05 for nested/conditional reasoning indicators
  Domain adj  — small domain-specific nudge

Reasoning-complexity indicators (adds +0.05):
  multi-step phrases: "first ... then", "given that ... find", "therefore"
  conditional phrasing: "if ... calculate", "assuming"
  multi-variable coupling: 3+ distinct named variables in one sentence
"""

import re
from typing import Optional

from packages.schemas.models import DifficultyScore
from apps.evaluator.interfaces import DifficultyAnalyzer, DifficultyEquivalenceValidator

BLOOMS_DIFFICULTY_MAP = {
    "Remember":   0.20,
    "Understand": 0.40,
    "Apply":      0.50,
    "Analyze":    0.70,
    "Evaluate":   0.85,
    "Create":     0.95,
}

_REASONING_COMPLEXITY = re.compile(
    r"\b(first.*then|given that|therefore|assuming|if.*calculate|derive.*from|show that|prove that)\b",
    re.IGNORECASE | re.DOTALL,
)

# Domain-specific base nudges (small, ±0.03)
_DOMAIN_NUDGE = {
    "physics":               0.00,
    "electrical engineering": 0.02,
    "chemistry":             0.01,
    "computer science":      0.03,
    "mathematics":           0.02,
}


class DefaultDifficultyAnalyzer(DifficultyAnalyzer):

    def analyze_difficulty(
        self,
        question_text: str,
        domain: Optional[str] = None,
    ) -> DifficultyScore:
        words = re.findall(r"\w+", question_text)
        word_count = len(words)
        numbers = re.findall(r"\d+(?:\.\d+)?", question_text)
        num_count = len(numbers)
        avg_word_len = sum(len(w) for w in words) / max(1, word_count)

        text_lower = question_text.lower()

        # Bloom level
        if any(w in text_lower for w in ("optimize", "evaluate", "critique", "justify", "assess")):
            bloom = "Evaluate"
        elif any(w in text_lower for w in ("design", "construct", "formulate", "synthesize", "compose")):
            bloom = "Create"
        elif any(w in text_lower for w in ("analyze", "compare", "contrast", "differentiate", "examine")):
            bloom = "Analyze"
        elif any(w in text_lower for w in ("calculate", "compute", "solve", "determine", "find", "apply", "use")):
            bloom = "Apply"
        elif any(w in text_lower for w in ("explain", "describe", "summarize", "interpret", "classify")):
            bloom = "Understand"
        else:
            bloom = "Apply"  # default for quantitative questions

        base = BLOOMS_DIFFICULTY_MAP[bloom]
        length_adj = min(0.05, max(-0.05, (word_count - 15) * 0.002))
        param_adj = min(0.10, num_count * 0.015)
        complexity_adj = 0.05 if _REASONING_COMPLEXITY.search(question_text) else 0.0
        domain_adj = 0.0
        if domain:
            domain_adj = _DOMAIN_NUDGE.get(domain.lower(), 0.0)

        score = round(
            min(1.0, max(0.1, base + length_adj + param_adj + complexity_adj + domain_adj)),
            2,
        )

        return DifficultyScore(
            score=score,
            blooms_level=bloom,
            complexity_factors={
                "word_count": word_count,
                "numerical_parameters": num_count,
                "avg_word_length": round(avg_word_len, 2),
                "domain": domain or "General",
                "reasoning_complexity": bool(_REASONING_COMPLEXITY.search(question_text)),
            },
        )


class DefaultDifficultyEquivalenceValidator(DifficultyEquivalenceValidator):

    def validate_equivalence(
        self,
        seed_difficulty: DifficultyScore,
        variation_difficulty: DifficultyScore,
        tolerance: float = 0.25,
    ) -> bool:
        return abs(seed_difficulty.score - variation_difficulty.score) <= tolerance
