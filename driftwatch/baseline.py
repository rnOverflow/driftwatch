"""What healthy serving looks like, measured once from healthy runs (Task 5 calibrates it)."""

import json
from dataclasses import dataclass, replace
from pathlib import Path

from driftwatch import config

FLOOR = 0.01  # no rate used in a test is below this


@dataclass
class Baseline:
    revision: str  # model revision the numbers were measured with
    golden_fail_rate: float  # failed golden records / golden records
    signal_rates: dict[str, float]  # monitor signal -> flagged records / all records
    confidence_p1: float  # 1st percentile of a record's mean token probability
    outside_rate: float  # rescored tokens outside the reference top-p set / rescored tokens
    top_bias: float  # mean of (is_top - expected_top) per rescored temperature-1 token


def load(path: Path) -> Baseline | None:
    """The calibrated baseline with rates floored, or None if missing or measured on another revision."""
    if not path.exists():
        return None
    baseline = Baseline(**json.loads(path.read_text()))
    if baseline.revision != config.REVISION:
        return None
    return replace(
        baseline,
        golden_fail_rate=max(baseline.golden_fail_rate, FLOOR),
        signal_rates={name: max(rate, FLOOR) for name, rate in baseline.signal_rates.items()},
        outside_rate=max(baseline.outside_rate, FLOOR),
    )
