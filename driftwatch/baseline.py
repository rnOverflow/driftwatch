"""What healthy serving looks like, measured once from healthy runs (Task 5 calibrates it)."""

from dataclasses import dataclass

FLOOR = 0.01  # no rate used in a test is below this


@dataclass
class Baseline:
    revision: str  # model revision the numbers were measured with
    golden_fail_rate: float  # failed golden records / golden records
    signal_rates: dict[str, float]  # monitor signal -> flagged records / all records
    confidence_p1: float  # 1st percentile of a record's mean token probability
    outside_rate: float  # rescored tokens outside the reference top-p set / rescored tokens
    top_bias: float  # mean of (is_top - expected_top) per rescored temperature-1 token
