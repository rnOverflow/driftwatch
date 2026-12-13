"""The three imitation faults and the sampler they act on."""

import random

import torch

from driftwatch import config

NAMES = ("misroute", "corrupt", "top_drop")
CORRUPT_REQUESTS = 0.05
CORRUPT_TOKENS = 0.1
DROP_BATCH = 4  # batch sizes are 1-4


def server_for(session: int) -> int:
    return session % config.SERVERS


def long_context(server: int, active: set[str]) -> bool:
    return "misroute" in active and server == config.BAD_SERVER


def plan(request_seed: int, batch: int, active: set[str]) -> tuple[bool, bool]:
    """(corrupt, drop_top) for one request."""
    # Its own stream, so the choice says nothing about the sampler's draws for the same seed.
    rng = random.Random(f"corrupt:{request_seed}")
    corrupt = "corrupt" in active and rng.random() < CORRUPT_REQUESTS
    drop_top = "top_drop" in active and batch == DROP_BATCH
    return corrupt, drop_top


def nucleus(logits: torch.Tensor) -> torch.Tensor:
    """The top-p set of a 1-D logits tensor, as token ids, most likely first.

    It is the smallest set of highest-probability tokens whose mass reaches config.TOP_P
    (the token that crosses the line is included). Probabilities are the softmax at
    temperature 1, in float64; equal probabilities are ordered by lower id first.
    """
    probs, ids = torch.softmax(logits.double(), -1).sort(descending=True, stable=True)
    return ids[probs.cumsum(0) - probs < config.TOP_P]


def sample(
    logits: torch.Tensor,
    rng: random.Random,
    temperature: float,
    corrupt: bool,
    drop_top: bool,
    odd_ids: list[int],
) -> tuple[int, float]:
    """One token, and its probability under the unmodified distribution (temperature 1, no top-p)."""
    clean = torch.softmax(logits.double(), -1)
    if drop_top:
        logits = logits.clone()
        logits[logits.argmax()] = float("-inf")
    if temperature == 0:
        token = int(logits.argmax())
    else:
        scaled = logits / temperature
        ids = nucleus(scaled)
        weights = torch.softmax(scaled.double(), -1)[ids]
        token = rng.choices(ids.tolist(), weights.tolist())[0]
    if corrupt and rng.random() < CORRUPT_TOKENS:
        token = rng.choice(odd_ids)
    return token, float(clean[token])
