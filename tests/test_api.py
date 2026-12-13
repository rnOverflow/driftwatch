import asyncio
import json
import threading
import time

import pytest
import torch

from driftwatch import config
from driftwatch.baseline import Baseline
from driftwatch.live import Live
from driftwatch.main import create_app

BASELINE = Baseline(
    revision=config.REVISION,
    golden_fail_rate=0.01,
    signal_rates={"odd_script": 0.01, "repetition": 0.01, "low_confidence": 0.01, "empty": 0.01},
    confidence_p1=0.3,
    outside_rate=0.01,
    top_bias=0.0,
)


class Stub:
    """Each response waits for one `let()`, so a test decides when a record arrives."""

    eos_id = 2
    odd_ids = [3]

    def __init__(self):
        self.gate = threading.Semaphore(0)
        self.started = 0  # responses begun
        self.word = "fine"
        self.open = False

    def let(self, n=1):
        """Finish n responses and wait until the worker is inside the next one."""
        want = self.started + n
        self.gate.release(n)
        wait(lambda: self.started >= want)

    def encode(self, prompt):
        return [0]

    def decode(self, ids):
        return self.word

    def stream(self, ids, long_context=False):
        self.started += 1
        if not self.open:
            self.gate.acquire()
        return self

    def next_logits(self):
        return torch.tensor([0.0, 100.0, 0.0, 0.0])

    def push(self, token):
        pass

    def all_logits(self, ids, long_context=False):
        return torch.tensor([0.0, 100.0, 0.0, 0.0]).repeat(len(ids), 1)


def call(app, method, path, body=None):
    """One request straight to the ASGI app (TestClient needs httpx, which is not installed)."""
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method,
        "path": path, "raw_path": path.encode(), "root_path": "", "scheme": "http",
        "query_string": b"", "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 8001),
    }
    requests = [{"type": "http.request", "body": json.dumps(body).encode() if body else b""}]
    sent = []

    async def receive():
        if not requests:
            await asyncio.Event().wait()  # the client stays connected
        return requests.pop()

    async def send(message):
        sent.append(message)

    asyncio.run(app(scope, receive, send))
    content = b"".join(m.get("body", b"") for m in sent[1:])
    return sent[0]["status"], content.decode()


def wait(condition):
    deadline = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.005)


def verdicts(snapshot):
    return {d["verdict"] for d in snapshot["detectors"].values()}


@pytest.fixture
def running():
    """Start a Live on a stub engine, held inside its first response."""
    started = []

    def start(baseline=BASELINE):
        stub = Stub()
        live = Live(lambda: stub, baseline)
        started.append((live, stub))
        live.start()
        wait(lambda: stub.started == 1)
        return live, stub

    yield start
    for live, stub in started:
        stub.open = True
        stub.gate.release(100)
        live.stop()


def test_unknown_fault_is_422():
    live = Live(Stub, BASELINE)
    app = create_app(live)
    assert call(app, "POST", "/faults", {"faults": ["gremlins"]})[0] == 422
    assert live.snapshot()["faults"] == []
    assert call(app, "POST", "/faults", {"faults": ["top_drop", "corrupt"]})[0] == 200
    assert json.loads(call(app, "GET", "/snapshot")[1])["faults"] == ["corrupt", "top_drop"]
    assert call(app, "POST", "/reset")[0] == 200
    with pytest.raises(ValueError):
        live.set_faults({"gremlins"})


def test_reset_drops_in_flight_record(running):
    live, stub = running()
    stub.let(2)
    assert live.snapshot()["requests"] == 2
    live.reset()  # the third response is still generating
    stub.let()
    snap = live.snapshot()
    assert snap["requests"] == 0 and snap["recent"] == []
    assert all(d["history"] == [] for d in snap["detectors"].values())
    stub.let()
    assert live.snapshot()["requests"] == 1


def test_since_fault_counts_from_toggle(running):
    live, stub = running()
    stub.let(30)
    assert live.snapshot()["detectors"]["monitors"]["since_fault"] is None
    live.set_faults({"corrupt"})  # request 31 is in flight, served without the fault
    stub.let()
    assert live.snapshot()["detectors"]["monitors"]["since_fault"] == 0
    stub.word = "汉"
    for _ in range(20):
        stub.let()
        monitors = live.snapshot()["detectors"]["monitors"]
        if monitors["verdict"] == "alarm":
            break
    caught_after = live.snapshot()["requests"] - 31
    assert monitors["verdict"] == "alarm"
    assert monitors["since_fault"] == caught_after < 31
    assert monitors["diagnosis"] == monitors["diagnosis_now"] == "corrupt"
    assert live.snapshot()["recent"][-1]["flags"].count("odd_script") == 1
    stub.let(3)  # time-to-detect stays fixed once the alarm has fired
    assert live.snapshot()["detectors"]["monitors"]["since_fault"] == caught_after
    live.set_faults({"corrupt"})  # no change, so no new starting point
    assert live.snapshot()["detectors"]["monitors"]["since_fault"] == caught_after
    live.set_faults(set())  # the alarm now predates the latest change
    assert live.snapshot()["detectors"]["monitors"]["since_fault"] is None


def test_load_failure_gives_error_and_no_verdict():
    def broken():
        raise OSError("model not downloaded")

    live = Live(broken, BASELINE)
    assert live.snapshot()["status"] == "loading"
    assert verdicts(live.snapshot()) == {"none"}
    live.start()
    wait(lambda: live.snapshot()["status"] != "loading")
    snap = live.snapshot()
    live.stop()
    assert snap["status"] == "error" and "model not downloaded" in snap["error"]
    assert verdicts(snap) == {"none"}


def test_generation_failure_gives_error_and_no_verdict(running):
    live, stub = running()
    stub.let(5)
    stub.next_logits = None  # the response in flight now raises
    stub.gate.release()
    wait(lambda: live.snapshot()["status"] == "error")
    assert verdicts(live.snapshot()) == {"none"}


def test_no_baseline_gives_not_calibrated(running):
    live, stub = running(baseline=None)
    stub.word = "汉"
    stub.let(30)
    snap = live.snapshot()
    assert snap["status"] == "not_calibrated" and snap["requests"] == 30
    assert verdicts(snap) == {"none"}
    assert len(snap["recent"]) == 8 and "odd_script" in snap["recent"][0]["flags"]


def test_page_served():
    status, page = call(create_app(Live(Stub, BASELINE)), "GET", "/")
    assert status == 200
    assert "Driftwatch" in page
    assert "innerHTML" not in page  # model text is untrusted
    assert "http://" not in page and "https://" not in page
