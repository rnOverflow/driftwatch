"""The live service: one worker thread serves traffic and feeds the detectors.

Only the worker thread calls the engine (long context swaps shared rotary state), so the
detectors observe on it too: re-scoring runs the model.
"""

import logging
import threading
from collections import deque

from driftwatch import faults
from driftwatch.baseline import Baseline
from driftwatch.detectors import (
    MIN_VARIANCE,
    Golden,
    Monitors,
    Rescoring,
    monitor_flags,
    reference_scorer,
)
from driftwatch.serve import serve
from driftwatch.traffic import Traffic

SEED = 7  # not one used for calibration or the report
RECENT = 8
HISTORY = 600  # chart points kept per detector, one per request
NAMES = ("golden", "monitors", "rescoring")

log = logging.getLogger(__name__)


class Live:
    def __init__(self, engine_factory, baseline: Baseline | None):
        self._engine_factory = engine_factory
        self._baseline = baseline
        self._lock = threading.Lock()  # guards everything below
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._status = "loading"
        self._error = None
        self._faults: set[str] = set()
        self._score = None
        self._generation = 0  # bumped by reset
        self._in_flight = None  # generation of the request being served
        self._clear()

    def _clear(self):
        """Forget all evidence. The fault switches stay as they are."""
        self._requests = 0
        self._changed_at = 0 if self._faults else None  # requests before the latest fault change
        self._recent = deque(maxlen=RECENT)
        self._history = {name: deque(maxlen=HISTORY) for name in NAMES}
        self._detectors = {}
        if self._baseline is not None and self._score is not None:
            self._detectors = {
                "golden": Golden(self._baseline),
                "monitors": Monitors(self._baseline),
                "rescoring": Rescoring(self._baseline, self._score),
            }

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=10)

    def set_faults(self, names: set[str]):
        unknown = set(names) - set(faults.NAMES)
        if unknown:
            raise ValueError(f"unknown faults: {sorted(unknown)}")
        with self._lock:
            if set(names) != self._faults:
                self._faults = set(names)
                # A request already being served does not have the new faults.
                self._changed_at = self._requests + (self._in_flight == self._generation)

    def reset(self):
        with self._lock:
            self._generation += 1
            self._clear()

    def _run(self):
        try:
            engine = self._engine_factory()
            traffic = Traffic(SEED)
            with self._lock:
                self._score = reference_scorer(engine)
                self._clear()
                self._status = "ok" if self._baseline else "not_calibrated"
            while not self._stop.is_set():
                with self._lock:
                    generation = self._in_flight = self._generation
                    active = set(self._faults)
                record = serve(engine, traffic.next(), active)
                with self._lock:
                    self._in_flight = None
                    if generation == self._generation:  # else: reset while it was generating
                        self._observe(record)
        except Exception as error:
            log.exception("live serving stopped")
            with self._lock:
                self._status = "error"
                self._error = f"{type(error).__name__}: {error}"

    def _observe(self, record):
        self._requests += 1
        p1 = self._baseline.confidence_p1 if self._baseline else 0.0
        flags = sorted(monitor_flags(record, p1))
        if record.golden_ok is False:
            flags.append("golden_fail")
        self._recent.append(
            {"n": self._requests, "server": record.server, "text": record.text, "flags": flags}
        )
        for name, detector in self._detectors.items():
            detector.observe(record)
            ratios = [s["ratio"] for s in _scores(detector).values() if s["ratio"] is not None]
            self._history[name].append(max(ratios, default=0.0))

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "status": self._status,
                "error": self._error,
                "faults": sorted(self._faults),
                "requests": self._requests,
                "changed_at": self._changed_at,
                "recent": list(self._recent),
                "detectors": {name: self._card(name) for name in NAMES},
            }

    def _card(self, name):
        detector = self._detectors.get(name)
        card = {
            "verdict": "none",
            "since_fault": None,
            "alarm_at": None,
            "diagnosis": None,  # at the first alarm
            "diagnosis_now": None,
            "scores": _scores(detector) if detector else {},
            "history": list(self._history[name]),
        }
        if detector is None or self._status != "ok":
            return card
        alarm = detector.alarm()
        card["verdict"] = "alarm" if alarm else "quiet"
        if alarm:
            card["alarm_at"] = alarm.seen
            card["diagnosis"] = alarm.diagnosis
            card["diagnosis_now"] = detector.diagnosis_now()
        if self._changed_at is not None:
            if alarm is None:
                card["since_fault"] = max(0, self._requests - self._changed_at)
            elif alarm.seen > self._changed_at:  # else it fired before the latest change
                card["since_fault"] = alarm.seen - self._changed_at
        return card


def _scores(detector) -> dict:
    """Each signal's value, limit and value/limit (alarm at 1). Ratio None: cannot alarm yet."""
    out = {}
    for signal, (value, limit) in detector.scores().items():
        # For top_shortfall both are negative z-scores, so the ratio still rises towards 1.
        ratio = max(0.0, value / limit)
        if signal == "top_shortfall" and detector._top_shortfall()[1] < MIN_VARIANCE:
            ratio = None  # too little evidence for this signal so far
        out[signal] = {"value": value, "limit": limit, "ratio": ratio}
    return out
