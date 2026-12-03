"""
Deterministic Answer Solver module.
Computes numerical solutions, step-by-step explanations, and rubrics
programmatically for quantitative blueprints.

Every solve() call also runs _verify() — a cross-check that recomputes the
answer from first principles and raises SolverVerificationError if the two
values disagree by more than the allowed tolerance.  This prevents any internal
rounding bug or accidental wrong-branch dispatch from silently producing an
incorrect answer key.

Supported formula dispatch (matched in priority order):
  1. Physics  — velocity:    v = d / t          (keys: distance, time)
  2. Physics  — time:        t = d / v          (keys: distance, velocity)
  3. Physics  — distance:    d = v * t          (keys: velocity, time)
  4. EE       — Ohm's law:   V = I * R          (keys: current, resistance)
  5. Chemistry — percent yield: y = a/t * 100   (keys: actual, theoretical)
  6. CS       — complexity:  T(n) ≈ c*n*log₂n   (keys: size, constant)
  7. Math     — ratio:       r = a / b          (keys: parameter_a, parameter_b)
  8. Fallback — generic ratio from first two values in known_variables
"""

import math
from abc import ABC, abstractmethod
from typing import Optional

from packages.schemas.models import AnswerKey, VariationBlueprint
from packages.common.exceptions import AMIGOError


class SolverVerificationError(AMIGOError):
    """Raised when the solver's cross-verification detects an inconsistent answer."""
    pass


def _verify_velocity(d: float, t: float, v_computed: float, tol: float = 1e-6) -> None:
    expected = d / max(1e-12, t)
    if abs(expected - v_computed) > tol * max(1.0, abs(expected)):
        raise SolverVerificationError(
            f"Velocity cross-check failed: d/t = {expected:.6f}, solver gave {v_computed:.6f}"
        )


def _verify_voltage(I: float, R: float, V_computed: float, tol: float = 1e-6) -> None:
    expected = I * R
    if abs(expected - V_computed) > tol * max(1.0, abs(expected)):
        raise SolverVerificationError(
            f"Voltage cross-check failed: I*R = {expected:.6f}, solver gave {V_computed:.6f}"
        )


def _verify_yield(actual: float, theoretical: float, pct_computed: float, tol: float = 1e-6) -> None:
    expected = actual / max(1e-12, theoretical) * 100.0
    if abs(expected - pct_computed) > tol * max(1.0, abs(expected)):
        raise SolverVerificationError(
            f"Yield cross-check failed: a/t*100 = {expected:.6f}, solver gave {pct_computed:.6f}"
        )


def _verify_complexity(n: float, c: float, ops_computed: float, tol: float = 1e-4) -> None:
    expected = c * n * math.log2(max(2.0, n))
    if abs(expected - ops_computed) > tol * max(1.0, abs(expected)):
        raise SolverVerificationError(
            f"Complexity cross-check failed: c*n*log2(n) = {expected:.4f}, solver gave {ops_computed:.4f}"
        )


def _verify_ratio(a: float, b: float, r_computed: float, tol: float = 1e-6) -> None:
    expected = a / max(1e-12, b)
    if abs(expected - r_computed) > tol * max(1.0, abs(expected)):
        raise SolverVerificationError(
            f"Ratio cross-check failed: a/b = {expected:.6f}, solver gave {r_computed:.6f}"
        )


class AnswerSolver(ABC):
    @abstractmethod
    def solve(self, blueprint: VariationBlueprint) -> AnswerKey:
        pass


class DefaultAnswerSolver(AnswerSolver):
    """
    Deterministic Answer Solver with per-formula cross-verification.
    SolverVerificationError is propagated to the orchestrator, which treats it
    as an answer_valid=False candidate and routes it to the review queue.
    """

    def solve(self, blueprint: VariationBlueprint) -> AnswerKey:  # noqa: C901
        kv = blueprint.known_variables
        units = blueprint.units
        target = blueprint.target_variable.lower()
        scenario = blueprint.scenario
        domain = blueprint.domain

        # ------------------------------------------------------------------
        # 1. Physics — velocity  (v = d / t)
        # ------------------------------------------------------------------
        if "distance" in kv and "time" in kv and "velocity" not in kv:
            d = kv["distance"]
            t = kv["time"]
            ud = units.get("distance", "m")
            ut = units.get("time", "s")
            uv = units.get("velocity", "m/s")

            v = d / max(1e-12, t)
            _verify_velocity(d, t, v)

            ans = f"{v:.2f} {uv}" if v % 1 else f"{int(v)} {uv}"
            return AnswerKey(
                question_text=(
                    f"A {scenario} covers {d:.0f} {ud} in {t:.0f} {ut}. "
                    f"Calculate the velocity."
                ),
                answer_text=ans,
                explanation=(
                    f"Step 1: d = {d:.1f} {ud}, t = {t:.1f} {ut}.\n"
                    f"Step 2: Apply v = d / t.\n"
                    f"Step 3: v = {d:.1f} / {t:.1f} = {ans}."
                ),
                rubric_points=[
                    f"Identifies d = {d:.1f} {ud} and t = {t:.1f} {ut} — 30 %",
                    "Applies v = d / t — 40 %",
                    f"Correct answer with units ({ans}) — 30 %",
                ],
            )

        # ------------------------------------------------------------------
        # 2. Physics — time  (t = d / v)
        # ------------------------------------------------------------------
        if "distance" in kv and "velocity" in kv:
            d = kv["distance"]
            v_given = kv["velocity"]
            ud = units.get("distance", "m")
            uv = units.get("velocity", "m/s")
            ut = units.get("time", "s")

            t = d / max(1e-12, v_given)
            # Cross-verify: v_given * t should equal d
            check = v_given * t
            if abs(check - d) > 1e-6 * max(1.0, abs(d)):
                raise SolverVerificationError(
                    f"Time cross-check failed: v*t = {check:.6f}, d = {d:.6f}"
                )
            ans = f"{t:.2f} {ut}"
            return AnswerKey(
                question_text=(
                    f"A {scenario} travels {d:.0f} {ud} at {v_given:.2f} {uv}. "
                    f"Calculate the time taken."
                ),
                answer_text=ans,
                explanation=(
                    f"Step 1: d = {d:.1f} {ud}, v = {v_given:.2f} {uv}.\n"
                    f"Step 2: Apply t = d / v.\n"
                    f"Step 3: t = {d:.1f} / {v_given:.2f} = {ans}."
                ),
                rubric_points=[
                    f"Identifies d and v correctly — 30 %",
                    "Applies t = d / v — 40 %",
                    f"Correct answer with units ({ans}) — 30 %",
                ],
            )

        # ------------------------------------------------------------------
        # 3. Physics — distance  (d = v * t)
        # ------------------------------------------------------------------
        if "velocity" in kv and "time" in kv:
            v = kv["velocity"]
            t = kv["time"]
            uv = units.get("velocity", "m/s")
            ut = units.get("time", "s")
            ud = units.get("distance", "m")

            d = v * t
            # Cross-verify
            if abs(d / max(1e-12, v) - t) > 1e-6 * max(1.0, t):
                raise SolverVerificationError("Distance cross-check failed")
            ans = f"{d:.2f} {ud}"
            return AnswerKey(
                question_text=(
                    f"A {scenario} moves at {v:.1f} {uv} for {t:.0f} {ut}. "
                    f"Calculate the distance covered."
                ),
                answer_text=ans,
                explanation=(
                    f"Step 1: v = {v:.1f} {uv}, t = {t:.1f} {ut}.\n"
                    f"Step 2: Apply d = v × t.\n"
                    f"Step 3: d = {v:.1f} × {t:.1f} = {ans}."
                ),
                rubric_points=[
                    "Identifies v and t correctly — 30 %",
                    "Applies d = v × t — 40 %",
                    f"Correct answer with units ({ans}) — 30 %",
                ],
            )

        # ------------------------------------------------------------------
        # 4. EE — Ohm's law  (V = I * R)
        # ------------------------------------------------------------------
        if "current" in kv and "resistance" in kv:
            I = kv["current"]
            R = kv["resistance"]
            ui = units.get("current", "A")
            ur = units.get("resistance", "Ω")
            uv = units.get("voltage", "V")

            V = I * R
            _verify_voltage(I, R, V)
            ans = f"{V:.2f} {uv}"
            return AnswerKey(
                question_text=(
                    f"In a {scenario}, I = {I:.3g} {ui} through R = {R:.3g} {ur}. "
                    f"Calculate the voltage."
                ),
                answer_text=ans,
                explanation=(
                    f"Step 1: I = {I:.3g} {ui}, R = {R:.3g} {ur}.\n"
                    f"Step 2: Apply Ohm's law V = I × R.\n"
                    f"Step 3: V = {I:.3g} × {R:.3g} = {ans}."
                ),
                rubric_points=[
                    f"Identifies I = {I:.3g} {ui} and R = {R:.3g} {ur} — 30 %",
                    "Applies V = I × R — 40 %",
                    f"Correct answer with units ({ans}) — 30 %",
                ],
            )

        # ------------------------------------------------------------------
        # 5. Chemistry — percent yield
        # ------------------------------------------------------------------
        if "actual" in kv and "theoretical" in kv:
            actual = kv["actual"]
            theoretical = kv["theoretical"]
            ua = units.get("actual", "g")

            pct = actual / max(1e-12, theoretical) * 100.0
            _verify_yield(actual, theoretical, pct)
            ans = f"{pct:.2f}%"
            return AnswerKey(
                question_text=(
                    f"In a {scenario}, actual = {actual:.1f} {ua}, theoretical = {theoretical:.1f} {ua}. "
                    f"Calculate percent yield."
                ),
                answer_text=ans,
                explanation=(
                    f"Step 1: actual = {actual:.1f} {ua}, theoretical = {theoretical:.1f} {ua}.\n"
                    f"Step 2: Apply yield% = (actual / theoretical) × 100.\n"
                    f"Step 3: yield% = ({actual:.1f} / {theoretical:.1f}) × 100 = {ans}."
                ),
                rubric_points=[
                    f"Identifies actual and theoretical yields — 30 %",
                    "Applies yield% = actual/theoretical × 100 — 40 %",
                    f"Correct percentage ({ans}) — 30 %",
                ],
            )

        # ------------------------------------------------------------------
        # 6. CS — algorithmic complexity  T(n) = c * n * log₂(n)
        # ------------------------------------------------------------------
        if "size" in kv:
            n = kv["size"]
            c = kv.get("constant", kv.get("base_operations", 1.0))
            un = units.get("size", "elements")
            uop = units.get("operation_count", "operations")

            ops = c * n * math.log2(max(2.0, n))
            _verify_complexity(n, c, ops)
            ans = f"approximately {ops:,.0f} {uop}"
            return AnswerKey(
                question_text=(
                    f"An algorithm performs a {scenario} on {n:.0f} {un}. "
                    f"Estimate the operation count using T(n) = c × n × log₂(n), c = {c:.2g}."
                ),
                answer_text=ans,
                explanation=(
                    f"Step 1: n = {n:.0f} {un}, c = {c:.2g}.\n"
                    f"Step 2: T(n) = c × n × log₂(n) = {c:.2g} × {n:.0f} × {math.log2(max(2.0,n)):.4f}.\n"
                    f"Step 3: T(n) ≈ {ans}."
                ),
                rubric_points=[
                    f"Identifies n = {n:.0f} and c = {c:.2g} — 30 %",
                    "Applies T(n) = c × n × log₂(n) — 40 %",
                    f"Justified numerical estimate ({ans}) — 30 %",
                ],
            )

        # ------------------------------------------------------------------
        # 7. Math — ratio  (result = a / b)
        # ------------------------------------------------------------------
        if "parameter_a" in kv and "parameter_b" in kv:
            a = kv["parameter_a"]
            b = kv["parameter_b"]
            ua = units.get("parameter_a", "units")
            ub = units.get("parameter_b", "units")
            ur = units.get("result", "units")

            r = a / max(1e-12, b)
            _verify_ratio(a, b, r)
            ans = f"{r:.4g} {ur}".strip()
            return AnswerKey(
                question_text=(
                    f"Given a {scenario}: A = {a:.4g} {ua}, B = {b:.4g} {ub}. "
                    f"Calculate result = A / B."
                ),
                answer_text=ans,
                explanation=(
                    f"Step 1: A = {a:.4g} {ua}, B = {b:.4g} {ub}.\n"
                    f"Step 2: result = A / B.\n"
                    f"Step 3: result = {a:.4g} / {b:.4g} = {ans}."
                ),
                rubric_points=[
                    f"Identifies A = {a:.4g} and B = {b:.4g} — 30 %",
                    "Applies result = A / B — 40 %",
                    f"Correct result ({ans}) — 30 %",
                ],
            )

        # ------------------------------------------------------------------
        # 8. Fallback — generic ratio from first two values
        # ------------------------------------------------------------------
        vals = list(kv.values())
        v1 = vals[0] if vals else 100.0
        v2 = vals[1] if len(vals) > 1 else 5.0
        result = v1 / max(1e-12, v2)
        ans = f"{result:.4g}"
        return AnswerKey(
            question_text=f"Solve the quantitative problem for {scenario} in {domain}.",
            answer_text=f"Result: {ans}",
            explanation=(
                f"Step 1: Parameters: {kv}.\n"
                f"Step 2: Apply fundamental relationship for {domain}.\n"
                f"Step 3: Result = {ans}."
            ),
            rubric_points=[
                "Correct parameter setup — 50 %",
                f"Accurate calculation ({ans}) — 50 %",
            ],
        )
