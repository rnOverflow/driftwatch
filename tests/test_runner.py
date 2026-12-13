import dataclasses
import json

import pytest
import torch

from driftwatch import config, runner
from driftwatch.baseline import Baseline, load
from driftwatch.engine import Engine
from driftwatch.serve import Record
from scripts import calibrate, report

BASELINE = Baseline(
    revision=config.REVISION,
    golden_fail_rate=0.01,
    signal_rates={"odd_script": 0.01, "repetition": 0.01, "low_confidence": 0.01, "empty": 0.01},
    confidence_p1=0.3,
    outside_rate=0.01,
    top_bias=0.0,
)


@pytest.fixture(scope="module")
def engine():
    return Engine()


class BadStream:
    """Stub engine: serves odd-script text that its own reference pass would never produce."""

    eos_id = 2
    odd_ids = [3]

    def __init__(self):
        self.served = 0

    def encode(self, prompt):
        return [0]

    def decode(self, ids):
        return "汉" * len(ids)

    def stream(self, ids, long_context=False):
        self.served += 1
        return self

    def next_logits(self):
        return torch.tensor([0.0, 100.0, 0.0, 0.0])

    def push(self, token):
        pass

    def all_logits(self, ids, long_context=False):
        return torch.tensor([0.0, 0.0, 0.0, 100.0]).repeat(len(ids), 1)


def test_missing_or_stale_baseline_is_none(tmp_path):
    path = tmp_path / "baseline.json"
    assert load(path) is None
    path.write_text(json.dumps(dataclasses.asdict(BASELINE) | {"revision": "another"}))
    assert load(path) is None
    path.write_text(json.dumps(dataclasses.asdict(BASELINE)))
    assert load(path) == BASELINE


def test_load_floors_rates_but_not_bias(tmp_path):
    path = tmp_path / "baseline.json"
    zero = dataclasses.asdict(BASELINE) | {
        "golden_fail_rate": 0.0,
        "signal_rates": dict.fromkeys(BASELINE.signal_rates, 0.0),
        "outside_rate": 0.0,
        "top_bias": -0.02,
    }
    path.write_text(json.dumps(zero))
    assert load(path) == dataclasses.replace(BASELINE, top_bias=-0.02)


def test_run_with_stub_engine_alarms_on_bad_stream():
    stub = BadStream()
    alarms = runner.run(stub, BASELINE, seed=7, active=set(), budget=100)
    assert set(alarms) == {"golden", "monitors", "rescoring"}
    assert all(alarm is not None for alarm in alarms.values())
    assert alarms["monitors"].diagnosis == "corrupt"
    assert alarms["rescoring"].signals == {"outside"}
    assert stub.served == 100  # the run goes on to the budget after the alarms


def test_healthy_short_run_has_no_alarm(engine):
    baseline = load(config.ROOT / "baseline.json")
    assert baseline is not None, "run `make calibrate` first"
    alarms = runner.run(engine, baseline, seed=4, active=set(), budget=60)
    assert alarms == {"golden": None, "monitors": None, "rescoring": None}


def test_calibration_denominators():
    def rec(i, probs, text="a b c", golden_ok=None, temperature=1.0):
        ids = list(range(len(probs)))
        return Record(i, i, 0, [0], ids, probs, text if ids else "", golden_ok, temperature)

    records = [
        rec(0, [0.2, 0.2]),  # lowest mean: the 1st percentile
        rec(1, [0.8], golden_ok=False, temperature=0.0),
        rec(2, [0.8], golden_ok=True, temperature=0.0),
        rec(3, [], golden_ok=True, temperature=0.0),  # empty golden counts as failed
        rec(4, [0.8, 0.8], text="汉"),
    ]

    def score(record):
        # first token of each record is outside; a top pick expected with 0.5
        return [(i == 0, record.temperature > 0, 0.5) for i in range(len(record.output_ids))]

    baseline = calibrate.measure(records, score)
    assert baseline.revision == config.REVISION
    assert baseline.golden_fail_rate == 2 / 3  # per golden record
    assert baseline.signal_rates == {  # per record, empty ones included
        "odd_script": 1 / 5,
        "repetition": 0.0,
        "low_confidence": 0.0,  # strictly below p1
        "empty": 1 / 5,
    }
    assert baseline.confidence_p1 == 0.2  # nearest rank over the non-empty records
    assert baseline.outside_rate == 4 / 6  # per rescored token, temperature 0 included
    assert baseline.top_bias == 0.5  # temperature-1 tokens only


def test_report_shows_misses_and_both_diagnoses():
    def result(seen=None, at_alarm=None, at_end=None):
        return {"seen": seen, "signals": [], "at_alarm": at_alarm, "at_end": at_end, "scores": {}}

    def one(condition, seed, golden):
        detectors = {"golden": golden, "monitors": result(), "rescoring": result()}
        return {"condition": condition, "seed": seed, "seconds": 1.0, "detectors": detectors}

    runs = [
        one("healthy", 1, result(50, "unknown", "unknown")),
        one("healthy", 2, result()),
        one("corrupt", 1, result(100, "unknown", "corrupt")),
        one("corrupt", 2, result(200, "unknown", "unknown")),
        one("corrupt", 3, result()),
    ]
    text = report.markdown(runs, budget=400, seeds=[1, 2, 3], total=12)
    assert "5 of 12 runs" in text
    assert "| corrupt | golden | 2/3 | 150 | unknown x2 | corrupt, unknown | 1/2 |" in text
    assert "| corrupt | monitors | 0/3 | miss | miss | miss | 0/2 |" in text
    assert "| misroute | golden | not run | not run | not run | not run | 1/2 |" in text
    assert "| corrupt | 3 | golden | miss |" in text  # per-run details
    assert "| healthy | 1 | golden | 50 |" in text
