"""Seeded request generator. It knows nothing about faults."""

import json
import random
from dataclasses import dataclass

from driftwatch import config, faults

GOLDEN_EVERY = 20
DATA = config.ROOT / "driftwatch" / "data"


@dataclass
class Request:
    id: int
    session: int
    batch: int  # 1-4
    seed: int
    prompt: str
    answer: str | None  # expected substring, golden questions only


class Traffic:
    def __init__(self, seed: int):
        self._rng = random.Random(seed)
        self._prompts = json.loads((DATA / "prompts.json").read_text())
        self._golden = json.loads((DATA / "golden.json").read_text())
        self._next_id = 0

    def next(self) -> Request:
        rng = self._rng
        request_id, self._next_id = self._next_id, self._next_id + 1
        session = rng.randrange(config.SESSIONS)
        batch = rng.randint(1, faults.DROP_BATCH)
        seed = rng.getrandbits(32)
        if request_id % GOLDEN_EVERY == GOLDEN_EVERY - 1:
            item = rng.choice(self._golden)
            prompt, answer = item["prompt"], item["answer"]
        else:
            prompt, answer = rng.choice(self._prompts), None
        return Request(request_id, session, batch, seed, prompt, answer)
