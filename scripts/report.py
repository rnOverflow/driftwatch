"""Race the three detectors: healthy runs and each fault alone, seeds 1-3, budget 400.

results.md and results.json are rewritten after every run, so stopping keeps the finished ones.
"""

import argparse
import json
import os
import statistics
import time
from collections import Counter
from pathlib import Path

from driftwatch import config, faults, runner
from driftwatch.baseline import load
from driftwatch.engine import Engine

SEEDS = [1, 2, 3]
BUDGET = 400
DETECTORS = ("golden", "monitors", "rescoring")
HEALTHY = "healthy"


def diagnoses(values: list[str]) -> str:
    return ", ".join(f"{name} x{n}" if n > 1 else name for name, n in sorted(Counter(values).items()))


def markdown(runs: list[dict], budget: int, seeds: list[int], total: int) -> str:
    lines = [
        "# Driftwatch results",
        "",
        f"{len(runs)} of {total} runs finished. Budget {budget} requests per run, seeds "
        f"{', '.join(map(str, seeds))}. Every run uses the full budget, alarm or not.",
        "",
        "Median requests to alarm is over the detected runs only. Diagnosis at alarm is the first "
        "call; diagnosis at end uses the evidence after the last request.",
        "",
        "| Fault | Detector | Runs detected | Median requests to alarm | Diagnosis at alarm "
        "| Diagnosis at end | False alarms on healthy runs |",
        "|---|---|---|---|---|---|---|",
    ]
    healthy = [r for r in runs if r["condition"] == HEALTHY]
    for fault in faults.NAMES:
        done = [r for r in runs if r["condition"] == fault]
        for name in DETECTORS:
            false = sum(r["detectors"][name]["seen"] is not None for r in healthy)
            false = f"{false}/{len(healthy)}" if healthy else "not run"
            hits = [r["detectors"][name] for r in done if r["detectors"][name]["seen"] is not None]
            if not done:
                cells = ["not run"] * 4
            elif not hits:
                cells = [f"0/{len(done)}", "miss", "miss", "miss"]
            else:
                cells = [
                    f"{len(hits)}/{len(done)}",
                    f"{statistics.median(h['seen'] for h in hits):g}",
                    diagnoses([h["at_alarm"] for h in hits]),
                    diagnoses([h["at_end"] for h in hits]),
                ]
            lines.append("| " + " | ".join([fault, name, *cells, false]) + " |")
    lines += [
        "",
        "## Runs",
        "",
        "| Run | Seed | Detector | Alarm at request | Signals at alarm | Diagnosis at alarm "
        "| Diagnosis at end |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in runs:
        for name in DETECTORS:
            d = r["detectors"][name]
            if d["seen"] is None:
                cells = ["miss", "-", "-", "-"]
            else:
                cells = [str(d["seen"]), ", ".join(d["signals"]), d["at_alarm"], d["at_end"]]
            lines.append("| " + " | ".join([r["condition"], str(r["seed"]), name, *cells]) + " |")
    return "\n".join(lines) + "\n"


def summary(detector) -> dict:
    alarm = detector.alarm()
    return {
        "seen": alarm and alarm.seen,
        "signals": sorted(alarm.signals) if alarm else [],
        "at_alarm": alarm and alarm.diagnosis,
        "at_end": detector.diagnosis_now(),
        "scores": detector.scores(),  # (value, limit) after the last request
    }


def write(path: Path, text: str):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--out", type=Path, default=config.ROOT, help="directory for the results")
    args = parser.parse_args()

    baseline = load(config.ROOT / "baseline.json")
    if baseline is None:
        raise SystemExit("not calibrated: run `make calibrate` first")
    args.out.mkdir(parents=True, exist_ok=True)
    engine = Engine()

    # Healthy runs first, so false alarms are known early.
    jobs = [(c, seed) for c in (HEALTHY, *faults.NAMES) for seed in args.seeds]
    runs = []
    for i, (condition, seed) in enumerate(jobs, 1):
        print(f"run {i}/{len(jobs)}: {condition} seed {seed}, {args.budget} requests", flush=True)
        active = set() if condition == HEALTHY else {condition}
        start = time.monotonic()
        detectors = runner.detect(engine, baseline, seed, active, args.budget)
        seconds = time.monotonic() - start
        results = {name: summary(d) for name, d in detectors.items()}
        runs.append(
            {"condition": condition, "seed": seed, "seconds": round(seconds, 1), "detectors": results}
        )
        write(args.out / "results.json", json.dumps({"budget": args.budget, "runs": runs}, indent=2))
        write(args.out / "results.md", markdown(runs, args.budget, args.seeds, len(jobs)))
        found = ", ".join(
            f"{name} " + ("miss" if d["seen"] is None else f"{d['seen']} {d['at_alarm']}->{d['at_end']}")
            for name, d in results.items()
        )
        print(f"  {seconds:.0f}s ({args.budget / seconds:.2f} requests/s): {found}", flush=True)
    print(markdown(runs, args.budget, args.seeds, len(jobs)))


if __name__ == "__main__":
    main()
