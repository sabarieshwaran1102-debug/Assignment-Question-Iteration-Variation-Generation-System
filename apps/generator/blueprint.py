"""
Variation Blueprint Generator module.
Creates structured blueprints with locked formulas, controlled numeric parameters,
and rich entity/scenario diversity prior to LLM natural language synthesis.

Each domain has 30 scenario entries with realistic parameter values.
8 variation strategies rotate across blueprints to ensure genuine reasoning diversity
beyond superficial numeric substitution.

Strategies:
  direct_calculation   – apply the formula directly
  reverse_variable     – solve for a different variable (e.g. find time given v and d)
  real_world_scenario  – novel entity/context, same formula
  unit_conversion      – parameters in different units requiring conversion
  comparison           – compare two entities using the same formula
  error_analysis       – given a wrong answer, find the mistake
  word_problem         – multi-sentence narrative framing
  constraint_scenario  – add a boundary condition (e.g. max speed, min yield)
"""

from abc import ABC, abstractmethod
from math import log2
from typing import List, Optional, Tuple

from packages.schemas.models import VariationBlueprint
from apps.generator.interfaces import ParsedQuestion, LearningObjective

# ---------------------------------------------------------------------------
# Variation strategy rotation
# ---------------------------------------------------------------------------
STRATEGIES: List[str] = [
    "direct_calculation",
    "real_world_scenario",
    "reverse_variable",
    "comparison",
    "unit_conversion",
    "error_analysis",
    "word_problem",
    "constraint_scenario",
]

# ---------------------------------------------------------------------------
# Physics / Kinematics  (distance m, time s)  →  v = d / t
# ---------------------------------------------------------------------------
PHYSICS_KINEMATICS_SCENARIOS: List[Tuple[str, float, float]] = [
    ("cyclist",             240.0,  12.0),
    ("train",               450.0,  15.0),
    ("runner",              180.0,   9.0),
    ("delivery truck",      300.0,  15.0),
    ("boat",                120.0,   6.0),
    ("aircraft",            600.0,  20.0),
    ("athlete",             100.0,   5.0),
    ("motorcycle",          360.0,  12.0),
    ("bobsled",             250.0,  10.0),
    ("drone",               150.0,  10.0),
    ("submersible",         200.0,   8.0),
    ("tram car",            280.0,  14.0),
    ("racing car",          480.0,  16.0),
    ("skydiver",            500.0,  25.0),
    ("marathon runner",     320.0,  16.0),
    ("cable car",           160.0,   8.0),
    ("hydroplane",          420.0,  14.0),
    ("solar car",           350.0,  10.0),
    ("speedboat",           540.0,  18.0),
    ("freight train",       720.0,  24.0),
    ("fighter jet",         900.0,  30.0),
    ("hiking party",         96.0,   8.0),
    ("electric scooter",    180.0,  12.0),
    ("rowing boat",         140.0,  14.0),
    ("canoe",                90.0,   9.0),
    ("hot-air balloon",     120.0,  20.0),
    ("glider",              300.0,  15.0),
    ("snowmobile",          280.0,  14.0),
    ("wind turbine blade",  220.0,  11.0),
    ("lunar rover",         160.0,   8.0),
]

# ---------------------------------------------------------------------------
# Electrical Engineering  (current A, resistance Ω)  →  V = I × R
# ---------------------------------------------------------------------------
EE_CIRCUIT_SCENARIOS: List[Tuple[str, float, float]] = [
    ("LED indicator circuit",           0.02,    220.0),
    ("household appliance branch",      5.0,      44.0),
    ("series resistor network",         0.5,     100.0),
    ("parallel resistor branch",        1.2,      50.0),
    ("RC charging circuit",             0.08,    560.0),
    ("motor drive circuit",            10.0,      22.0),
    ("audio amplifier stage",           0.15,    330.0),
    ("battery internal resistance",     2.0,       1.5),
    ("heater element",                  8.0,      27.5),
    ("signal conditioning circuit",     0.03,   1000.0),
    ("microcontroller GPIO pin",        0.005,  1000.0),
    ("transistor base resistor",        0.001,  4700.0),
    ("voltage divider upper leg",       0.4,     250.0),
    ("voltage divider lower leg",       0.4,     125.0),
    ("solenoid coil winding",           3.0,      12.0),
    ("relay coil activation",           0.1,     120.0),
    ("solar panel output stage",        4.0,      30.0),
    ("phone charger circuit",           1.0,      18.0),
    ("EV battery cell balancer",        5.0,       1.0),
    ("industrial sensor loop",          0.02,    500.0),
    ("DC motor startup winding",       12.0,       5.0),
    ("LED strip power supply",          2.0,      60.0),
    ("resistive temperature sensor",    0.05,    680.0),
    ("emergency lighting backup",       0.3,      80.0),
    ("variable power supply load",      1.5,      40.0),
    ("wireless transmitter stage",      0.01,   3300.0),
    ("printed circuit board trace",     0.25,    200.0),
    ("fuse protection circuit",         6.0,      10.0),
    ("op-amp feedback resistor",        0.001,  10000.0),
    ("battery charger sense resistor",  2.0,       0.1),
]

# ---------------------------------------------------------------------------
# Chemistry  (actual g, theoretical g)  →  yield% = actual/theoretical × 100
# ---------------------------------------------------------------------------
CHEM_REACTION_SCENARIOS: List[Tuple[str, float, float]] = [
    ("aspirin synthesis reaction",           4.5,   5.0),
    ("biodiesel transesterification",       18.0,  20.0),
    ("nylon-6,6 polymerisation",             7.2,   8.0),
    ("copper sulfate crystallisation",      23.5,  25.0),
    ("ethanol fermentation",                 8.1,   9.0),
    ("hydrogen peroxide decomposition",     14.4,  16.0),
    ("sodium chloride precipitation",       19.6,  21.0),
    ("citric acid extraction",               6.3,   7.0),
    ("acetic acid esterification",          11.2,  14.0),
    ("calcium carbonate decomposition",     27.5,  30.0),
    ("ammonia Haber process batch",         34.0,  40.0),
    ("glucose oxidation reaction",           8.9,  10.0),
    ("iron oxide reduction smelting",       48.0,  52.0),
    ("methanol steam reforming",             5.6,   6.0),
    ("phenolphthalein indicator synthesis",  2.1,   2.5),
    ("indigo dye vat preparation",          12.5,  15.0),
    ("potassium nitrate recrystallisation", 38.0,  42.0),
    ("zinc displacement reaction",          19.0,  20.0),
    ("silver mirror reaction",               0.9,   1.0),
    ("iodine titration endpoint",            7.0,   8.0),
    ("biodegradable polymer synthesis",     16.0,  18.0),
    ("magnesium combustion product",         9.5,  10.0),
    ("starch hydrolysis experiment",        11.0,  12.5),
    ("aluminium anodisation bath",          55.0,  60.0),
    ("casein plastic moulding",              4.0,   4.5),
    ("soap saponification batch",           21.0,  24.0),
    ("fluorescent dye coupling",             3.6,   4.0),
    ("titanium dioxide photocatalysis",      7.2,   8.0),
    ("phosphoric acid esterification",      13.0,  14.0),
    ("bromine water addition reaction",      5.5,   6.0),
]

# ---------------------------------------------------------------------------
# Computer Science  (input size N, constant c)  →  T(n) = c × n × log₂(n)
# ---------------------------------------------------------------------------
CS_ALGORITHM_SCENARIOS: List[Tuple[str, float, float]] = [
    ("merge sort on integer array",             1024.0,  1.0),
    ("heapsort on floating-point list",          512.0,  1.0),
    ("quicksort average-case partition",        2048.0,  1.0),
    ("Dijkstra shortest-path traversal",         256.0,  2.0),
    ("B-tree index range scan",                  512.0,  3.0),
    ("Huffman encoding tree build",             1000.0,  1.0),
    ("FFT frequency-domain transform",          2048.0,  0.5),
    ("in-place radix sort LSD pass",            4096.0,  1.0),
    ("balanced BST insertion sequence",          800.0,  1.5),
    ("priority-queue graph relaxation",          300.0,  2.0),
    ("counting sort bucket distribution",       5000.0,  1.0),
    ("segment tree range-query build",          1024.0,  2.0),
    ("log-structured merge-tree compaction",     512.0,  4.0),
    ("k-way external merge pass",               2000.0,  3.0),
    ("cache-oblivious matrix transpose",         256.0,  1.0),
    ("tournament sort pass",                    1500.0,  1.0),
    ("introspective sort fallback heapsort",    4000.0,  1.0),
    ("trie prefix compression build",           3000.0,  1.0),
    ("sparse-graph BFS adjacency scan",          600.0,  2.0),
    ("skyline problem merge step",               400.0,  1.0),
    ("balanced merge of k sorted arrays",       2048.0,  2.0),
    ("order-statistic tree rank query",          512.0,  1.5),
    ("LZ77 sliding window compression",         8192.0,  0.5),
    ("parallel prefix-sum scan",               16384.0,  0.1),
    ("red-black tree rebalance sequence",       1024.0,  2.0),
    ("hash table probe sequence",               4096.0,  0.3),
    ("skip list insertion with n levels",        512.0,  2.0),
    ("van Emde Boas tree successor query",       256.0,  1.0),
    ("bottom-up DP knapsack fill",              2000.0,  1.0),
    ("suffix array construction SA-IS",         1024.0,  3.0),
]

# ---------------------------------------------------------------------------
# Mathematics  (parameter_a, parameter_b)  →  result = a / b
# ---------------------------------------------------------------------------
MATH_SCENARIOS: List[Tuple[str, float, float]] = [
    ("definite integral over closed interval",     48.0,   6.0),
    ("probability of compound event",               3.0,  12.0),
    ("linear regression slope estimate",           84.5,   5.0),
    ("matrix determinant expansion",              126.0,   9.0),
    ("geometric sequence nth-term ratio",          96.0,   4.0),
    ("Taylor series coefficient calculation",      15.0,   6.0),
    ("Euler method first-step approximation",      50.0,  10.0),
    ("binomial coefficient n-choose-k",           120.0,  24.0),
    ("Gaussian elimination pivot row",             72.0,   8.0),
    ("hypothesis test z-score computation",         3.6,   0.6),
    ("Fourier series amplitude coefficient",      180.0,  12.0),
    ("area under parabola by integration",         64.0,   4.0),
    ("chi-squared statistic contribution",          7.5,   2.5),
    ("confidence interval half-width",              1.96,  0.49),
    ("sample variance normalisation",             225.0,   9.0),
    ("limit of rational function at infinity",     40.0,   8.0),
    ("dot product normalisation factor",           90.0,   6.0),
    ("modular arithmetic residue",                100.0,   7.0),
    ("Stirling approximation ratio",               50.0,   5.0),
    ("linear programming objective value",        240.0,  12.0),
    ("recurrence relation closed-form term",      512.0,  16.0),
    ("eigenvalue power iteration step",            75.0,  15.0),
    ("partial derivative chain rule result",       36.0,   4.0),
    ("expected value of discrete distribution",    28.0,   7.0),
    ("surface area ratio of similar solids",       54.0,   6.0),
    ("vector projection scalar component",         45.0,   9.0),
    ("composite function inverse evaluation",      81.0,   3.0),
    ("Markov chain steady-state probability",       0.6,   0.12),
    ("numerical integration trapezoidal error",     0.5,   0.1),
    ("simplex ratio test minimum quotient",        60.0,   5.0),
]


# ---------------------------------------------------------------------------
# Domain dispatch helpers
# ---------------------------------------------------------------------------

def _get_domain_scenarios(domain: str) -> List[Tuple[str, float, float]]:
    d = domain.lower()
    if "computer" in d or d in {"cs", "algorithm"}:
        return CS_ALGORITHM_SCENARIOS
    if "electrical" in d or d in {"ee", "circuit"}:
        return EE_CIRCUIT_SCENARIOS
    if "chem" in d:
        return CHEM_REACTION_SCENARIOS
    if "math" in d:
        return MATH_SCENARIOS
    return PHYSICS_KINEMATICS_SCENARIOS


def _make_blueprint(
    domain: str,
    topic: str,
    obj_text: str,
    index: int,
    strategy: Optional[str] = None,
    bloom_level: str = "Apply",
) -> VariationBlueprint:
    """
    Build a domain-appropriate VariationBlueprint for the given scenario index.
    The strategy field is rotated by STRATEGIES[index % len(STRATEGIES)] when not supplied.
    """
    d = domain.lower()
    strat = strategy or STRATEGIES[index % len(STRATEGIES)]
    scenarios = _get_domain_scenarios(domain)
    scenario_name, param_a, param_b = scenarios[index % len(scenarios)]

    # For reverse_variable strategies in Physics, solve for distance/time instead of velocity
    if strat == "reverse_variable" and "physics" in d or (
        "distance" not in d and "time" not in d and "velocity" not in d
        and "electrical" not in d and "chem" not in d
        and "math" not in d and "computer" not in d
    ):
        # Physics reverse: find time given velocity and distance
        if strat == "reverse_variable":
            return VariationBlueprint(
                domain=domain, topic=topic, learning_objective=obj_text,
                formula="t = d / v",
                task_type="quantitative calculation",
                scenario=scenario_name,
                target_variable="time",
                known_variables={"distance": param_a, "velocity": round(param_a / param_b, 2)},
                units={"distance": "m", "velocity": "m/s", "time": "s"},
                strategy_name=strat, target_bloom_level=bloom_level,
            )

    if "computer" in d or d in {"cs", "algorithm"}:
        return VariationBlueprint(
            domain=domain, topic=topic, learning_objective=obj_text,
            formula="T(n) = c * n * log2(n)",
            task_type="algorithmic complexity analysis",
            scenario=scenario_name,
            target_variable="operation count",
            known_variables={"size": param_a, "constant": param_b},
            units={"size": "elements", "operation_count": "operations"},
            strategy_name=strat, target_bloom_level=bloom_level,
        )

    if "electrical" in d or d in {"ee", "circuit"}:
        return VariationBlueprint(
            domain=domain, topic=topic, learning_objective=obj_text,
            formula="V = I * R",
            task_type="quantitative circuit calculation",
            scenario=scenario_name,
            target_variable="voltage",
            known_variables={"current": param_a, "resistance": param_b},
            units={"current": "A", "resistance": "Ω", "voltage": "V"},
            strategy_name=strat, target_bloom_level=bloom_level,
        )

    if "chem" in d:
        return VariationBlueprint(
            domain=domain, topic=topic, learning_objective=obj_text,
            formula="yield = actual / theoretical * 100",
            task_type="quantitative chemistry calculation",
            scenario=scenario_name,
            target_variable="percent yield",
            known_variables={"actual": param_a, "theoretical": param_b},
            units={"actual": "g", "theoretical": "g", "yield": "%"},
            strategy_name=strat, target_bloom_level=bloom_level,
        )

    if "math" in d:
        return VariationBlueprint(
            domain=domain, topic=topic, learning_objective=obj_text,
            formula="result = parameter_a / parameter_b",
            task_type="quantitative mathematical calculation",
            scenario=scenario_name,
            target_variable="result",
            known_variables={"parameter_a": param_a, "parameter_b": param_b},
            units={"parameter_a": "units", "parameter_b": "units", "result": "units"},
            strategy_name=strat, target_bloom_level=bloom_level,
        )

    # Default: Physics kinematics — velocity
    return VariationBlueprint(
        domain=domain, topic=topic, learning_objective=obj_text,
        formula="v = d / t",
        task_type="quantitative calculation",
        scenario=scenario_name,
        target_variable="velocity",
        known_variables={"distance": param_a, "time": param_b},
        units={"distance": "m", "time": "s", "velocity": "m/s"},
        strategy_name=strat, target_bloom_level=bloom_level,
    )


# ---------------------------------------------------------------------------
# Abstract interface
# ---------------------------------------------------------------------------

class BlueprintGenerator(ABC):

    @abstractmethod
    def generate_blueprints(
        self,
        parsed: Optional[ParsedQuestion],
        objective: Optional[LearningObjective],
        count: int,
        start_index: int = 0,
    ) -> List[VariationBlueprint]:
        pass


# ---------------------------------------------------------------------------
# Default implementation
# ---------------------------------------------------------------------------

class DefaultBlueprintGenerator(BlueprintGenerator):

    def generate_blueprints(
        self,
        parsed: Optional[ParsedQuestion],
        objective: Optional[LearningObjective],
        count: int,
        start_index: int = 0,
    ) -> List[VariationBlueprint]:
        domain = parsed.domain if parsed else "Physics"
        topic = getattr(parsed, "concept", "Core Principles")
        obj_text = (
            objective.objective
            if objective
            else f"Apply domain principles of {domain} to solve quantitative problems."
        )
        bloom = getattr(objective, "blooms_level", "Apply") if objective else "Apply"

        blueprints: List[VariationBlueprint] = []
        for offset in range(count):
            index = start_index + offset
            bp = _make_blueprint(
                domain=domain,
                topic=topic,
                obj_text=obj_text,
                index=index,
                bloom_level=bloom,
            )
            blueprints.append(bp)
        return blueprints
