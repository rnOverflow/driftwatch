import dataclasses
import json

import pytest
import torch

from driftwatch import config, faults
from driftwatch.engine import Engine
from driftwatch.serve import serve
from driftwatch.traffic import Request, Traffic


@pytest.fixture(scope="module")
def engine():
    return Engine()


def take(traffic, n):
    return [traffic.next() for _ in range(n)]


def test_same_seed_same_record(engine):
    first, second = take(Traffic(1), 40), take(Traffic(1), 40)
    assert first == second
    assert first != take(Traffic(2), 40)
    record = serve(engine, first[0], set())
    serve(engine, first[1], set(faults.NAMES))  # another request in between changes nothing
    assert serve(engine, second[0], set()) == record


def test_no_fault_matches_reference(engine):
    requests = take(Traffic(1), 20)
    for request in requests[:3] + requests[-1:]:  # the last one is golden
        record = serve(engine, request, set())
        assert record.output_ids
        assert record.temperature == (1.0 if request.answer is None else 0)
        full = engine.all_logits(record.prompt_ids + record.output_ids)
        start = len(record.prompt_ids) - 1
        for i, (token, prob) in enumerate(zip(record.output_ids, record.probs, strict=True)):
            logits = full[start + i]
            assert token in faults.nucleus(logits).tolist()
            assert prob == pytest.approx(float(logits.softmax(-1)[token]), abs=1e-3)


def test_traffic_is_one_golden_in_twenty():
    golden = json.loads((config.ROOT / "driftwatch" / "data" / "golden.json").read_text())
    requests = take(Traffic(3), 1000)
    for start in range(0, 1000, 20):
        assert sum(r.answer is not None for r in requests[start : start + 20]) == 1
    asked = {(r.prompt, r.answer) for r in requests if r.answer is not None}
    assert asked <= {(item["prompt"], item["answer"]) for item in golden}
    assert len({r.prompt for r in requests if r.answer is None}) >= 100
    assert [r.id for r in requests] == list(range(1000))
    assert {r.session for r in requests} == set(range(50))
    assert {r.batch for r in requests} == {1, 2, 3, 4}


def test_record_has_no_fault_field(engine):
    record = serve(engine, take(Traffic(1), 1)[0], set(faults.NAMES))
    assert [field.name for field in dataclasses.fields(record)] == [
        "id", "session", "server", "prompt_ids", "output_ids", "probs", "text",
        "golden_ok", "temperature",
    ]


class EndsAtOnce:
    """Stub engine whose model puts everything on the end token."""

    eos_id = 2
    odd_ids = [3]

    def encode(self, prompt):
        return [1]

    def decode(self, ids):
        assert not ids
        return ""

    def stream(self, ids, long_context=False):
        return self

    def next_logits(self):
        return torch.tensor([0.0, 0.0, 100.0, 0.0])


def test_empty_output_is_recorded():
    record = serve(EndsAtOnce(), Request(0, 7, 1, 0, "p", None), set())
    assert (record.output_ids, record.probs, record.text, record.golden_ok) == ([], [], "", None)
    assert record.server == 1
    golden = serve(EndsAtOnce(), Request(1, 7, 1, 0, "p", "Paris"), set())
    assert golden.golden_ok is False
