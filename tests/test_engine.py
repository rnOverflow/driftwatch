import re

import pytest
import torch

from driftwatch.engine import Engine

PROMPT = "What is the capital of France?"


@pytest.fixture(scope="module")
def engine():
    return Engine()


def test_cached_matches_full_pass(engine):
    ids = engine.encode(PROMPT)
    session = engine.stream(ids)
    pushed = []
    for _ in range(3):
        token = int(session.next_logits().argmax())
        session.push(token)
        pushed.append(token)
    full = engine.all_logits(ids + pushed)
    assert torch.allclose(session.next_logits(), full[-1], atol=1e-3)


def test_long_context_changes_logits_and_restores(engine):
    ids = engine.encode(PROMPT)
    first = engine.all_logits(ids)
    long = engine.all_logits(ids, long_context=True)
    assert not torch.allclose(first, long, atol=1e-3)
    assert torch.equal(engine.all_logits(ids), first)


def test_odd_ids_decode_to_cjk_or_thai(engine):
    odd = re.compile("[฀-๿぀-ヿ㐀-䶿一-鿿가-힯豈-﫿]")
    assert engine.odd_ids
    assert all(odd.search(engine.decode([i])) for i in engine.odd_ids)
    assert not set(engine.encode("hello")) & set(engine.odd_ids)
