"""Answers one request and records what a serving log would hold."""

import random
import re
from dataclasses import dataclass

from driftwatch import config, faults
from driftwatch.traffic import Request


@dataclass
class Record:
    """Never says which faults were on."""

    id: int
    session: int
    server: int
    prompt_ids: list[int]
    output_ids: list[int]  # without the end token
    probs: list[float]  # one per output token
    text: str
    golden_ok: bool | None  # None unless the request is a golden question
    temperature: float


def correct(text: str, answer: str) -> bool:
    """True if the answer appears as its own word (and, for numbers, not inside a longer one)."""
    pattern = rf"(?<!\w)(?<!\d[.,]){re.escape(answer)}(?!\w)(?![.,]\d)"
    return re.search(pattern, text, re.IGNORECASE) is not None


def serve(engine, request: Request, active: set[str]) -> Record:
    server = faults.server_for(request.session)
    corrupt, drop_top = faults.plan(request.seed, request.batch, active)
    temperature = 1.0 if request.answer is None else 0.0
    # One generator per request: a corrupted request draws extra numbers.
    rng = random.Random(request.seed)
    prompt_ids = engine.encode(request.prompt)
    stream = engine.stream(prompt_ids, faults.long_context(server, active))
    output_ids, probs = [], []
    while len(output_ids) < config.MAX_NEW:
        token, prob = faults.sample(
            stream.next_logits(), rng, temperature, corrupt, drop_top, engine.odd_ids
        )
        if token == engine.eos_id:
            break
        output_ids.append(token)
        probs.append(prob)
        if len(output_ids) < config.MAX_NEW:
            stream.push(token)
    text = engine.decode(output_ids)
    golden_ok = None if request.answer is None else correct(text, request.answer)
    return Record(
        request.id, request.session, server, prompt_ids, output_ids, probs, text,
        golden_ok, temperature,
    )
