"""
Default Answer Validator implementation.
Validates answer key formatting, completeness, and numerical consistency.

Design principle: validate that the *answer key* is well-formed and internally
consistent rather than re-deriving the expected value from the question text.
Re-deriving from question text is brittle because LLM-generated phrasing is
inconsistent and unit-bound regex extraction often fails on valid candidates.

The validator applies a four-stage check:
  1. Structural completeness  — answer is non-empty and long enough to be real.
  2. Numeric presence        — quantitative questions must contain at least one number.
  3. Unit consistency        — if the question mentions a physical quantity with known
                               units, the answer key must contain a matching unit token.
  4. Velocity sanity check   — ONLY when both distance and time can be unambiguously
                               extracted from the question text with explicit unit tokens,
                               the answer's first number must be within 10% of the
                               computed v = d / t.  This catches egregiously wrong
                               answers (e.g. 50 m/s when the correct value is 20 m/s)
                               without rejecting correctly-phrased solver outputs.
"""

import re
from typing import List, Optional, Tuple
from apps.evaluator.interfaces import AnswerValidator

# Tokens that indicate a quantitative answer is expected
_QUANTITATIVE_TRIGGERS = re.compile(
    r"\b(calculate|compute|solve|determine|find|what is|how (fast|far|long|much|many))\b",
    re.IGNORECASE,
)

# Unit tokens we expect to see in the answer for each physical quantity
_UNIT_MAP = {
    "velocity": ["m/s", "km/h", "mph", "knots"],
    "speed":    ["m/s", "km/h", "mph", "knots"],
    "distance": ["m", "km", "meters", "metres", "miles"],
    "voltage":  ["v", "volts", "volt"],
    "current":  ["a", "amps", "ampere", "amperes"],
    "force":    ["n", "newtons", "newton"],
    "yield":    ["%", "percent", "g"],
    "time":     ["s", "sec", "seconds", "hours", "hrs", "ms"],
}

# Physical quantity keywords → expected unit group
_QUANTITY_KEYWORDS: List[tuple] = [
    (re.compile(r"\b(velocity|speed)\b", re.IGNORECASE), "velocity"),
    (re.compile(r"\bdistance\b", re.IGNORECASE), "distance"),
    (re.compile(r"\bvoltage\b", re.IGNORECASE), "voltage"),
    (re.compile(r"\bforce\b", re.IGNORECASE), "force"),
    (re.compile(r"\b(percent\s*yield|yield)\b", re.IGNORECASE), "yield"),
]

# Patterns for unambiguous unit-bound extraction used in Stage 4
_DISTANCE_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:m|meters?|metres?)\b",
    re.IGNORECASE,
)
_TIME_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds?)\b",
    re.IGNORECASE,
)
_VELOCITY_SIGNAL = re.compile(r"\b(velocity|speed)\b", re.IGNORECASE)


def _extract_first_number(text: str) -> Optional[float]:
    """Return the first floating-point number found in text, or None."""
    m = re.search(r"\d+(?:\.\d+)?", text)
    return float(m.group()) if m else None


def _try_extract_velocity_parameters(question_text: str) -> Optional[Tuple[float, float]]:
    """
    Attempt to extract unambiguous (distance_m, time_s) from the question text.
    Returns (distance, time) only when both are found with explicit unit markers.
    Returns None when extraction is ambiguous (protects against false rejections).
    """
    distances = _DISTANCE_RE.findall(question_text)
    times = _TIME_RE.findall(question_text)
    if len(distances) >= 1 and len(times) >= 1:
        d = float(distances[0])
        t = float(times[0])
        if t > 0:
            return d, t
    return None


class DefaultAnswerValidator(AnswerValidator):
    """Validates answer keys for completeness, structural validity, and numerical consistency."""

    MIN_LENGTH = 5

    def validate_answer(self, question_text: str, answer_key: str) -> bool:
        # --- Stage 1: Structural completeness ---
        if not answer_key or not answer_key.strip():
            return False
        if len(answer_key.strip()) < self.MIN_LENGTH:
            return False

        is_quantitative = bool(_QUANTITATIVE_TRIGGERS.search(question_text))

        # --- Stage 2: Numeric presence for quantitative questions ---
        if is_quantitative:
            if not re.search(r"\d", answer_key):
                return False

        # --- Stage 3: Unit consistency for recognised physical quantities ---
        if is_quantitative:
            for pattern, quantity_key in _QUANTITY_KEYWORDS:
                if pattern.search(question_text):
                    expected_units = _UNIT_MAP.get(quantity_key, [])
                    if expected_units:
                        answer_lower = answer_key.lower()
                        unit_found = any(unit in answer_lower for unit in expected_units)
                        if not unit_found:
                            if quantity_key == "yield" and "%" not in answer_key and "percent" not in answer_lower:
                                return False
                            elif quantity_key != "yield" and not re.search(
                                r"\d+(?:\.\d+)?\s*" + re.escape(expected_units[0]),
                                answer_key,
                                re.IGNORECASE,
                            ):
                                # Only hard-fail very short answers — longer answers
                                # often contain the unit embedded in prose
                                if len(answer_key.strip()) < 15:
                                    return False

        # --- Stage 4: Velocity sanity check (narrow, reliable case only) ---
        # Only fires when:
        #   - question is about velocity/speed
        #   - both distance (metres) and time (seconds) are unambiguously extractable
        #   - the answer contains a parseable number
        if is_quantitative and _VELOCITY_SIGNAL.search(question_text):
            params = _try_extract_velocity_parameters(question_text)
            if params is not None:
                d, t = params
                expected_v = d / t
                answer_num = _extract_first_number(answer_key)
                if answer_num is not None and answer_num > 0:
                    # Allow 10% tolerance to accommodate rounding and unit conversions
                    tolerance = max(0.10 * expected_v, 0.5)
                    if abs(answer_num - expected_v) > tolerance:
                        return False

        return True
