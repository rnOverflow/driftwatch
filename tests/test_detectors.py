import random

from driftwatch.baseline import Baseline
from driftwatch.detectors import Golden, Monitors, Rescoring
from driftwatch.diagnose import diagnose
from driftwatch.serve import Record
from driftwatch.stats import binomial_threshold

BASELINE = Baseline(
    revision="test",
    golden_fail_rate=0.0,
    signal_rates={"odd_script": 0.0, "repetition": 0.0, "low_confidence": 0.01, "empty": 0.0},
    confidence_p1=0.3,
    outside_rate=0.0,
    top_bias=0.0,
)
WORDS = "river stone light paper green window cloud honest market quiet".split()


def record(i, text=None, probs=None, server=None, golden_ok=None, temperature=1.0, empty=False):
    rng = random.Random(i)
    if text is None:
        text = " ".join(rng.sample(WORDS, 6))
    if probs is None:
        probs = [0.7] * 6
    output_ids = [] if empty else list(range(1, len(probs) + 1))
    probs = [] if empty else probs
    text = "" if empty else text
    server = i % 6 if server is None else server
    return Record(i, i, server, [0], output_ids, probs, text, golden_ok, temperature)


def healthy(i):
    # One low-confidence record in 100, the healthy 1%.
    return record(i, probs=[0.1] * 6 if i % 100 == 50 else None)


def run(detector, records):
    for r in records:
        detector.observe(r)
    return detector.alarm()


# --- stats -------------------------------------------------------------------


def test_binomial_threshold_known_value():
    assert binomial_threshold(10, 0.5, 0.05) == 9


def test_binomial_threshold_edges():
    assert binomial_threshold(20, 0.01) == 4  # P(X>=4) = 4.3e-5, P(X>=3) = 1.0e-3
    assert binomial_threshold(3, 0.3) == 4  # no k <= n is rare enough: never alarms
    assert binomial_threshold(2000, 0.01) > 20


# --- golden ------------------------------------------------------------------


def golden_stream(fail_every):
    out = []
    for i in range(400):
        if i % 20 == 19:
            ok = not (fail_every and (i // 20) % fail_every == 0)
            out.append(record(i, golden_ok=ok, temperature=0.0))
        else:
            out.append(healthy(i))
    return out


def test_golden_quiet_on_healthy():
    assert run(Golden(BASELINE), golden_stream(0)) is None


def test_golden_alarms_on_failures():
    alarm = run(Golden(BASELINE), golden_stream(2))
    assert alarm is not None and alarm.signals == {"fail"}
    assert alarm.seen % 20 == 0  # it alarms right after a golden record


def test_golden_counts_empty_as_fail():
    detector = Golden(BASELINE)
    for i in range(200):
        golden = i % 20 == 19
        detector.observe(record(i, golden_ok=True if golden else None, empty=golden, temperature=0.0))
    assert detector.alarm() is not None


# --- monitors ----------------------------------------------------------------


def test_monitors_quiet_on_healthy():
    detector = Monitors(BASELINE)
    assert run(detector, [healthy(i) for i in range(1000)]) is None
    assert set(detector.scores()) == {"odd_script", "repetition", "low_confidence", "empty"}


def bad_every_fifth(make):
    return [make(i) if i % 5 == 0 else healthy(i) for i in range(300)]


def test_monitors_odd_script():
    alarm = run(Monitors(BASELINE), bad_every_fifth(lambda i: record(i, text="river 日本 stone")))
    assert alarm is not None and "odd_script" in alarm.signals


def test_monitors_repetition():
    text = "the cat sat " * 3
    alarm = run(Monitors(BASELINE), bad_every_fifth(lambda i: record(i, text=text)))
    assert alarm is not None and alarm.signals == {"repetition"}


def test_repetition_needs_three_times():
    text = "the cat sat on the cat sat down"  # twice only
    assert run(Monitors(BASELINE), bad_every_fifth(lambda i: record(i, text=text))) is None


def test_monitors_low_confidence():
    alarm = run(Monitors(BASELINE), bad_every_fifth(lambda i: record(i, probs=[0.2] * 6)))
    assert alarm is not None and alarm.signals == {"low_confidence"}


def test_monitors_empty():
    alarm = run(Monitors(BASELINE), bad_every_fifth(lambda i: record(i, empty=True)))
    assert alarm is not None and alarm.signals == {"empty"}


def test_monitors_window_forgets():
    detector = Monitors(BASELINE)
    # Two repetitive records in every 100 are tolerated, however long the run.
    records = [record(i, text="a b c " * 3) if i % 50 == 0 else healthy(i) for i in range(2000)]
    assert run(detector, records) is None


def test_alarm_is_latched():
    detector = Monitors(BASELINE)
    alarm = run(detector, bad_every_fifth(lambda i: record(i, probs=[0.2] * 6)))
    assert alarm is not None
    run(detector, [healthy(i) for i in range(300, 800)])
    assert detector.alarm() == alarm
    assert detector.scores()["low_confidence"][0] < detector.scores()["low_confidence"][1]


def test_empty_output_ignored():
    calls = []

    def score(r):
        calls.append(r.id)
        return [(False, True, 0.6)] * len(r.output_ids)

    empties = [record(i, empty=True) for i in range(200)]
    monitors = Monitors(BASELINE)
    rescoring = Rescoring(BASELINE, score)
    for r in empties:
        monitors.observe(r)
        rescoring.observe(r)
    assert calls == []
    assert rescoring.alarm() is None
    assert monitors.alarm().signals == {"empty"}  # empty is its own signal, nothing else moves


# --- rescoring ---------------------------------------------------------------


def scorer(outside_share=0.0, drop_top=False):
    """Fake reference: each token's top pick has probability q; healthy picks it with probability q."""

    def score(r):
        rng = random.Random(r.id)
        out = []
        for _ in r.output_ids:
            q = rng.choice([0.3, 0.6, 0.9, 0.99])
            is_top = False if drop_top else rng.random() < q
            out.append((rng.random() < outside_share, is_top, q))
        return out

    return score


def long_records(n, temperature=1.0):
    return [record(i, probs=[0.7] * 30, temperature=temperature) for i in range(n)]


def test_rescoring_quiet_on_healthy():
    detector = Rescoring(BASELINE, scorer())
    assert run(detector, long_records(3000)) is None
    assert set(detector.scores()) == {"outside", "top_shortfall"}


def test_rescoring_outside():
    alarm = run(Rescoring(BASELINE, scorer(outside_share=0.05)), long_records(3000))
    assert alarm is not None and "outside" in alarm.signals


def test_rescoring_top_shortfall():
    alarm = run(Rescoring(BASELINE, scorer(drop_top=True)), long_records(3000))
    assert alarm is not None and alarm.signals == {"top_shortfall"}


def test_rescoring_excludes_temperature_zero_from_top_shortfall():
    detector = Rescoring(BASELINE, scorer(drop_top=True))
    assert run(detector, long_records(3000, temperature=0.0)) is None


def test_rescoring_applies_healthy_bias():
    # A healthy stream that picks the top token less than predicted by 0.1 a token is
    # healthy for this baseline once the bias is known.
    def score(r):
        rng = random.Random(r.id)
        return [(False, rng.random() < 0.5, 0.6) for _ in r.output_ids]

    biased = Baseline(**{**BASELINE.__dict__, "top_bias": -0.1})
    assert run(Rescoring(BASELINE, score), long_records(3000)) is not None
    assert run(Rescoring(biased, score), long_records(3000)) is None


def test_rescoring_samples_by_record_id():
    def sampled(records):
        seen = []
        detector = Rescoring(BASELINE, lambda r: seen.append(r.id) or [])
        run(detector, records)
        return seen

    first = sampled(long_records(1000))
    again = sampled([record(i, text="other words here", server=3) for i in range(1000)])
    assert first == again
    assert 150 <= len(first) <= 250


# --- diagnosis ---------------------------------------------------------------


def test_odd_script_means_corrupt():
    assert diagnose({"odd_script", "repetition"}, [5] * 10) == "corrupt"


def test_one_server_means_misroute():
    assert diagnose({"repetition"}, [5, 5, 5, 0, 1, 2]) == "misroute"  # exactly half of 6
    assert diagnose({"outside", "top_shortfall"}, [5] * 7 + [1] * 3) == "misroute"


def test_misroute_needs_six_records_and_half():
    assert diagnose({"repetition"}, [5] * 5) == "unknown"
    assert diagnose({"repetition"}, [5, 5, 0, 1, 2, 3]) == "unknown"


def test_top_shortfall_means_top_drop():
    assert diagnose({"top_shortfall"}, [0, 1, 2, 3, 4, 5]) == "top_drop"
    assert diagnose({"outside", "top_shortfall"}, []) == "top_drop"


def test_otherwise_unknown():
    assert diagnose({"low_confidence"}, [0, 1, 2, 3, 4, 5, 0]) == "unknown"
    assert diagnose({"fail"}, [5, 5, 5]) == "unknown"


def test_alarm_carries_diagnosis():
    records = [record(i, text="river 日本 stone") if i % 5 == 0 else healthy(i) for i in range(300)]
    assert run(Monitors(BASELINE), records).diagnosis == "corrupt"
    # With a full window the alarm needs more flagged records than the misroute rule's 6.
    repeat = [
        record(i, text="a b c " * 3, server=5) if i >= 100 and i % 5 == 0 else healthy(i)
        for i in range(400)
    ]
    assert run(Monitors(BASELINE), repeat).diagnosis == "misroute"
    # Early in a run the alarm comes after 4 flagged records: too few to name a server.
    early = [record(i, text="a b c " * 3, server=5) if i % 5 == 0 else healthy(i) for i in range(300)]
    assert run(Monitors(BASELINE), early).diagnosis == "unknown"


# --- diagnosis now, variance guard -------------------------------------------


def test_diagnosis_now_follows_evidence_while_alarm_stays_latched():
    detector = Monitors(BASELINE)
    assert detector.diagnosis_now() is None
    early = [record(i, text="a b c " * 3, server=5) if i % 5 == 0 else healthy(i) for i in range(300)]
    alarm = run(detector, early)
    assert alarm.diagnosis == "unknown"  # 4 flagged records at the alarm
    assert detector.diagnosis_now() == "misroute"  # more server-5 records since
    assert detector.alarm() == alarm


def test_diagnosis_now_uses_signals_crossed_since():
    detector = Monitors(BASELINE)
    run(detector, bad_every_fifth(lambda i: record(i, probs=[0.2] * 6)))
    assert detector.alarm().signals == {"low_confidence"}
    odd = [record(i, text="river 日本 stone") if i % 5 == 0 else healthy(i) for i in range(300, 400)]
    run(detector, odd)
    assert detector.diagnosis_now() == "corrupt"
    assert detector.alarm().diagnosis == "unknown"


def test_top_shortfall_needs_variance_25():
    def score(r):
        return [(False, False, 0.5)] * len(r.output_ids)  # var 0.25 a token

    detector = Rescoring(BASELINE, score, share=1.0)
    detector.observe(record(0, probs=[0.7] * 40))  # var 10, z = -6.3
    assert detector.scores()["top_shortfall"][0] < -4.5
    assert detector.alarm() is None
    for i in range(1, 3):  # var 30
        detector.observe(record(i, probs=[0.7] * 40))
    assert detector.alarm().signals == {"top_shortfall"}
