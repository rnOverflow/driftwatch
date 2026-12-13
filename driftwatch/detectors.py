"""Three detectors. They see only records, never which faults are on.

Each one keeps a window, tests it after every record and latches its first alarm.
"""

import math
import random
import re
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass

import torch

from driftwatch import faults
from driftwatch.baseline import FLOOR, Baseline
from driftwatch.diagnose import diagnose
from driftwatch.engine import ODD_CHARS
from driftwatch.serve import Record
from driftwatch.stats import binomial_threshold

GOLDEN_WINDOW = 20  # golden records
MONITOR_WINDOW = 100  # records
TOKEN_WINDOW = 2000  # rescored tokens
REPEAT = 3  # a word 3-gram seen this many times in one response
Z_LIMIT = -4.5
MIN_VARIANCE = 25  # top_shortfall alarms only once sum q(1-q) reaches this (normal approximation)
SIGNALS = ("odd_script", "repetition", "low_confidence", "empty")

Score = Callable[[Record], list[tuple[bool, bool, float]]]


@dataclass
class Alarm:
    signals: set[str]
    diagnosis: str
    seen: int  # records observed when it fired, the one that fired it included


class _Detector:
    def __init__(self):
        self._seen = 0
        self._alarm: Alarm | None = None
        self._crossed: set[str] = set()  # every signal over its threshold at some check

    def alarm(self) -> Alarm | None:
        """The first alarm, latched with its time and diagnosis."""
        return self._alarm

    def diagnosis_now(self) -> str | None:
        """None before the alarm; after it, the diagnosis from the evidence as it stands now."""
        if self._alarm is None:
            return None
        return diagnose(self._crossed, self._flagged_servers(self._crossed))

    def scores(self) -> dict[str, tuple[float, float]]:
        raise NotImplementedError

    def _over(self) -> set[str]:
        """Signals past their threshold. Counts alarm at or above it."""
        return {name for name, (value, limit) in self.scores().items() if value >= limit}

    def _flagged_servers(self, signals: set[str]) -> list[int]:
        raise NotImplementedError

    def _check(self):
        over = self._over()
        self._crossed |= over
        if self._alarm is None and over:
            self._alarm = Alarm(over, diagnose(over, self._flagged_servers(over)), self._seen)


class Golden(_Detector):
    """Failures among the last 20 golden records, against the healthy fail rate."""

    def __init__(self, baseline: Baseline):
        super().__init__()
        self._rate = max(baseline.golden_fail_rate, FLOOR)
        self._window: deque[tuple[bool, int]] = deque(maxlen=GOLDEN_WINDOW)  # (failed, server)

    def observe(self, record: Record) -> None:
        self._seen += 1
        if record.golden_ok is not None:
            failed = not record.golden_ok or not record.output_ids
            self._window.append((failed, record.server))
        self._check()

    def scores(self) -> dict[str, tuple[float, float]]:
        fails = sum(failed for failed, _ in self._window)
        return {"fail": (float(fails), float(binomial_threshold(len(self._window), self._rate)))}

    def _flagged_servers(self, signals):
        return [server for failed, server in self._window if failed]


def repeated(text: str) -> bool:
    words = re.findall(r"\w+", text.lower())
    grams = Counter(zip(words, words[1:], words[2:]))
    return any(count >= REPEAT for count in grams.values())


def monitor_flags(record: Record, confidence_p1: float) -> set[str]:
    """The monitor signals one record raises. An empty record raises only `empty`."""
    if not record.output_ids:
        return {"empty"}
    flags = set()
    if ODD_CHARS.search(record.text):
        flags.add("odd_script")
    if repeated(record.text):
        flags.add("repetition")
    if sum(record.probs) / len(record.probs) < confidence_p1:
        flags.add("low_confidence")
    return flags


class Monitors(_Detector):
    """Per signal: flagged records among the last 100, against that signal's healthy rate."""

    def __init__(self, baseline: Baseline):
        super().__init__()
        self._p1 = baseline.confidence_p1
        self._rates = {name: max(baseline.signal_rates[name], FLOOR) for name in SIGNALS}
        self._window: deque[tuple[set[str], int]] = deque(maxlen=MONITOR_WINDOW)

    def observe(self, record: Record) -> None:
        self._seen += 1
        self._window.append((monitor_flags(record, self._p1), record.server))
        self._check()

    def scores(self) -> dict[str, tuple[float, float]]:
        n = len(self._window)
        return {
            name: (
                float(sum(name in flags for flags, _ in self._window)),
                float(binomial_threshold(n, self._rates[name])),
            )
            for name in SIGNALS
        }

    def _flagged_servers(self, signals):
        return [server for flags, server in self._window if flags & signals]


@dataclass
class _Token:
    outside: bool
    is_top: bool
    expected_top: float
    sampled_at_t1: bool  # only these count for top_shortfall
    record_id: int
    server: int


class Rescoring(_Detector):
    """A known-good copy scores a share of responses, chosen by record id.

    `outside`: tokens outside the reference top-p set among the last 2000 rescored tokens,
    against the healthy rate (binomial). `top_shortfall`: z-score of observed minus expected
    top picks over the temperature-1 tokens in that window, after the healthy bias; alarms
    below -4.5 once sum q(1 - q) >= 25. Under a healthy sampler each is_top is Bernoulli(expected_top) given the
    prefix, so the sum of differences is a martingale with variance sum q(1 - q).
    """

    def __init__(self, baseline: Baseline, score: Score, share: float = 0.2):
        super().__init__()
        self._score = score
        self._share = share
        self._outside_rate = max(baseline.outside_rate, FLOOR)
        self._bias = baseline.top_bias
        self._tokens: deque[_Token] = deque(maxlen=TOKEN_WINDOW)

    def sampled(self, record_id: int) -> bool:
        return random.Random(f"rescore:{record_id}").random() < self._share

    def observe(self, record: Record) -> None:
        self._seen += 1
        if record.output_ids and self.sampled(record.id):
            for outside, is_top, expected in self._score(record):
                self._tokens.append(
                    _Token(outside, is_top, expected, record.temperature > 0, record.id, record.server)
                )
        self._check()

    def _top_shortfall(self) -> tuple[float, float]:
        """(z, variance sum) over the temperature-1 tokens in the window."""
        diff = var = 0.0
        for t in self._tokens:
            if t.sampled_at_t1:
                diff += t.is_top - t.expected_top - self._bias
                var += t.expected_top * (1 - t.expected_top)
        return (diff / math.sqrt(var) if var > 0 else 0.0), var

    def scores(self) -> dict[str, tuple[float, float]]:
        outside = sum(t.outside for t in self._tokens)
        limit = binomial_threshold(len(self._tokens), self._outside_rate)
        z, _ = self._top_shortfall()
        return {"outside": (float(outside), float(limit)), "top_shortfall": (z, Z_LIMIT)}

    def _over(self):
        outside, limit = self.scores()["outside"]
        z, var = self._top_shortfall()
        over = set()
        if outside >= limit:
            over.add("outside")
        if z < Z_LIMIT and var >= MIN_VARIANCE:
            over.add("top_shortfall")
        return over

    def _flagged_servers(self, signals):
        # Records with an outside token; a top-token shortfall cannot be pinned on one record.
        return list({t.record_id: t.server for t in self._tokens if t.outside}.values())


def reference_scorer(engine) -> Score:
    """Per output token: (outside the top-p set, is the top token, probability that a healthy
    top-p sampler picks the top token). Always the normal position encoding (long_context=False)
    and faults.nucleus, the same top-p definition serving uses."""

    def score(record: Record) -> list[tuple[bool, bool, float]]:
        if not record.output_ids:
            return []
        logits = engine.all_logits(record.prompt_ids + record.output_ids, long_context=False)
        start = len(record.prompt_ids) - 1
        out = []
        for i, token in enumerate(record.output_ids):
            row = logits[start + i]
            ids = faults.nucleus(row)
            probs = torch.softmax(row.double(), -1)
            top = int(ids[0])
            out.append(
                (
                    not bool((ids == token).any()),
                    token == top,
                    float(probs[top] / probs[ids].sum()),
                )
            )
        return out

    return score
