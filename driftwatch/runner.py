"""One run: seeded traffic, the serving function and the three detectors."""

from driftwatch.baseline import Baseline
from driftwatch.detectors import Alarm, Golden, Monitors, Rescoring, reference_scorer
from driftwatch.serve import serve
from driftwatch.traffic import Traffic


def detect(engine, baseline: Baseline, seed: int, active: set[str], budget: int) -> dict:
    """Serve `budget` requests, alarms or not, and return the detectors as they ended."""
    traffic = Traffic(seed)
    detectors = {
        "golden": Golden(baseline),
        "monitors": Monitors(baseline),
        "rescoring": Rescoring(baseline, reference_scorer(engine)),
    }
    for _ in range(budget):
        record = serve(engine, traffic.next(), active)
        for detector in detectors.values():
            detector.observe(record)
    return detectors


def run(
    engine, baseline: Baseline, seed: int, active: set[str], budget: int
) -> dict[str, Alarm | None]:
    detectors = detect(engine, baseline, seed, active, budget)
    return {name: detector.alarm() for name, detector in detectors.items()}
