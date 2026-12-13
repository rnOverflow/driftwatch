import random

import pytest
import torch

from driftwatch import faults

# Ids 0, 1, 2 reach 0.9 of the mass (0.5, 0.3, 0.15); 3 and 4 are outside the top-p set.
PROBS = [0.5, 0.3, 0.15, 0.04, 0.01]
LOGITS = torch.tensor(PROBS).log()


def draw(n, temperature=1.0, corrupt=False, drop_top=False, odd_ids=()):
    rng = random.Random(0)
    return [
        faults.sample(LOGITS, rng, temperature, corrupt, drop_top, list(odd_ids))
        for _ in range(n)
    ]


def test_healthy_top_p_never_leaves_nucleus():
    assert set(faults.nucleus(LOGITS).tolist()) == {0, 1, 2}
    assert {token for token, _ in draw(1000)} == {0, 1, 2}


def test_temperature_zero_is_argmax():
    assert {token for token, _ in draw(100, temperature=0)} == {0}


def test_drop_top_never_picks_argmax():
    assert 0 not in {token for token, _ in draw(1000, drop_top=True)}
    assert {token for token, _ in draw(100, temperature=0, drop_top=True)} == {1}


def test_corrupt_emits_odd_ids():
    tokens = [token for token, _ in draw(2000, corrupt=True, odd_ids=[3, 4])]
    share = sum(token in (3, 4) for token in tokens) / len(tokens)
    assert 0.07 <= share <= 0.13


def test_probability_is_from_clean_distribution():
    draws = draw(200, drop_top=True) + draw(200, corrupt=True, odd_ids=[4])
    assert 4 in {token for token, _ in draws}
    for token, prob in draws:
        assert prob == pytest.approx(PROBS[token], abs=1e-6)


def test_only_server_5_is_long_and_only_when_on():
    assert [faults.server_for(session) for session in (0, 5, 6, 49)] == [0, 5, 0, 1]
    on = [s for s in range(6) if faults.long_context(s, {"misroute"})]
    assert on == [5]
    assert not any(faults.long_context(s, set()) for s in range(6))
    assert not any(faults.long_context(s, {"corrupt", "top_drop"}) for s in range(6))


def test_plan_rate_batch_rule_and_independence():
    def plans(active):
        return [faults.plan(seed, seed % 4 + 1, active) for seed in range(20000)]

    both = plans({"corrupt", "top_drop"})
    assert both == plans({"corrupt", "top_drop"})
    assert 0.04 <= sum(corrupt for corrupt, _ in both) / len(both) <= 0.06
    assert [drop for _, drop in both] == [seed % 4 + 1 == 4 for seed in range(20000)]
    # Each fault's choice is the same whether or not the other is on.
    assert plans({"corrupt"}) == [(corrupt, False) for corrupt, _ in both]
    assert plans({"top_drop"}) == [(False, drop) for _, drop in both]
    assert not any(corrupt or drop for corrupt, drop in plans(set()))
