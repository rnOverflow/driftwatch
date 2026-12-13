"""Measure what healthy serving looks like (seed 100) and write baseline.json."""

import dataclasses
import json
import math
import os
import time

from driftwatch import config
from driftwatch.baseline import Baseline
from driftwatch.detectors import SIGNALS, monitor_flags, reference_scorer
from driftwatch.engine import Engine
from driftwatch.serve import serve
from driftwatch.traffic import Traffic

SEED = 100
REQUESTS = 600


def measure(records, score) -> Baseline:
    """Unfloored rates from healthy records. `score` is a detectors.Score."""
    golden = [r for r in records if r.golden_ok is not None]
    failed = sum(not r.golden_ok or not r.output_ids for r in golden)
    means = sorted(sum(r.probs) / len(r.probs) for r in records if r.output_ids)
    p1 = means[math.ceil(len(means) / 100) - 1]  # nearest rank
    flags = [monitor_flags(r, p1) for r in records]
    outside, shortfall = [], []
    for record in records:
        if not record.output_ids:
            continue
        for is_outside, is_top, expected in score(record):
            outside.append(is_outside)
            if record.temperature > 0:
                shortfall.append(is_top - expected)
    return Baseline(
        revision=config.REVISION,
        golden_fail_rate=failed / len(golden),
        signal_rates={name: sum(name in f for f in flags) / len(records) for name in SIGNALS},
        confidence_p1=p1,
        outside_rate=sum(outside) / len(outside),
        top_bias=sum(shortfall) / len(shortfall),
    )


def main():
    engine = Engine()
    traffic = Traffic(SEED)
    records = []
    start = time.monotonic()
    for i in range(REQUESTS):
        records.append(serve(engine, traffic.next(), set()))
        if (i + 1) % 50 == 0:
            elapsed = time.monotonic() - start
            print(f"served {i + 1}/{REQUESTS}, {(i + 1) / elapsed:.2f} requests/s", flush=True)

    reference = reference_scorer(engine)
    scored = []  # every token, kept to print the counts behind the rates

    def score(record):
        rows = reference(record)
        scored.extend((outside, is_top, expected, record.temperature) for outside, is_top, expected in rows)
        return rows

    print("rescoring every record", flush=True)
    baseline = measure(records, score)

    path = config.ROOT / "baseline.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dataclasses.asdict(baseline), indent=2) + "\n")
    os.replace(tmp, path)

    t1 = [(is_top, q) for _, is_top, q, temperature in scored if temperature > 0]
    bias_se = math.sqrt(sum(q * (1 - q) for _, q in t1)) / len(t1)
    print(f"golden records {sum(r.golden_ok is not None for r in records)}")
    print(f"empty records {sum(not r.output_ids for r in records)}")
    print(f"rescored tokens {len(scored)}, outside {sum(o for o, *_ in scored)}, at temperature 1 {len(t1)}")
    print(f"top_bias standard error {bias_se:.4f}")
    print(json.dumps(dataclasses.asdict(baseline), indent=2))
    print(f"wrote {path} (unfloored; load() floors rates) in {time.monotonic() - start:.0f}s")


if __name__ == "__main__":
    main()
