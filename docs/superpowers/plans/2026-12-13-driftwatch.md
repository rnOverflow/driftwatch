# Driftwatch Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Inject three imitation infrastructure faults into a small local model and show which of three detectors catches each one.

**Architecture:** One Python process. A traffic generator feeds a serving function (model plus fault hooks); each response record goes to three detectors that know nothing about the faults. FastAPI streams state to one HTML page.

**Tech Stack:** Python 3.12, uv, PyTorch (CPU), transformers, FastAPI, uvicorn, pytest.

**Spec:** `docs/superpowers/specs/2026-12-13-driftwatch-design.md`

## Global Constraints
- Model `HuggingFaceTB/SmolLM2-135M-Instruct`, revision pinned in `driftwatch/config.py` after the spike.
- CPU only. `HF_HOME=.hf` and `UV_CACHE_DIR=.uv-cache` inside the project; both git-ignored.
- Sampling: top-p 0.9, temperature 1.0, at most 40 new tokens. Golden questions use temperature 0.
- 6 servers (0-5), 50 sessions, sessions stick to `session % 6`. One request in 20 is golden.
- Fault names `misroute`, `corrupt`, `top_drop`. `misroute`: server 5 is misconfigured. `corrupt`: 5% of requests. `top_drop`: batch size 4 of 1-4.
- A response record never says which faults are on. Detectors receive only records.
- Thresholds come from healthy runs with seed 100; report runs use seeds 1-3.
- No verdict (never "quiet") when the model or the baseline is unavailable.
- One plain HTML page, no external assets. The server binds to 127.0.0.1.

## Review Focus
- Reset while a response is generating: it must not reach the new detectors (Task 6).
- Fault toggled mid-run: time-to-detect counts from the toggle, not from the start (Task 6).
- Model not downloaded or failing to load: cards show no verdict (Task 6).
- Baseline missing or made with another model revision: "not calibrated", no alarms (Task 5).
- Empty output (end token first): detectors skip it without dividing by zero (Tasks 3, 4).

---

### Task 1: Setup, engine and spike

**Files:** Create `.gitignore`, `pyproject.toml`, `Makefile`, `driftwatch/__init__.py`, `driftwatch/config.py`, `driftwatch/engine.py`, `scripts/spike.py`, `tests/test_engine.py`

**Interfaces (Produces):**
- `config`: `MODEL_ID`, `REVISION`, `TOP_P = 0.9`, `MAX_NEW = 40`, `SERVERS = 6`, `BAD_SERVER = 5`
- `engine.Engine()`: `encode(prompt: str) -> list[int]` (chat template applied), `decode(ids) -> str`, `eos_id`, `stream(ids, long_context: bool = False)`: a session with `next_logits() -> Tensor[vocab]` and `push(token: int)` (key-value cached); `all_logits(ids, long_context=False) -> Tensor[len, vocab]`
- `long_context=True` swaps the rotary `inv_freq` for a long-context (linear scaling, factor 8) version for that call and restores it.

- [ ] **Step 1:** `git init -b build`, commit the docs, add the project files. `uv sync` (downloads PyTorch CPU and packages; approved).
- [ ] **Step 2:** Write `tests/test_engine.py`: `test_cached_matches_full_pass` (for one prompt, logits from `stream` after three pushes are `allclose` to `all_logits` at the same position, `atol=1e-3`); `test_long_context_changes_logits_and_restores` (long differs; a later normal call equals the first normal call).
- [ ] **Step 3:** Run `uv run pytest -v`. Expected: FAIL (no engine).
- [ ] **Step 4:** Implement `engine.py`; record the downloaded revision in `config.py`.
- [ ] **Step 5:** Run tests. Expected: 2 passed.
- [ ] **Step 6:** `scripts/spike.py` prints: tokens per second and responses per second; how many of 60 candidate questions the healthy model answers correctly at temperature 0; five sample outputs each, healthy and long-context.
- [ ] **Step 7: Gate.** Continue only if at least 1 response/s, at least 20 questions pass, and long-context output visibly differs for the worse. Otherwise stop and report the numbers to the user with options.
- [ ] **Step 8:** Commit `"engine and spike"`.

### Task 2: Faults and sampling

**Files:** Create `driftwatch/faults.py`, `tests/test_faults.py`

**Interfaces (Produces):**
- `faults.NAMES = ("misroute", "corrupt", "top_drop")`
- `server_for(session: int) -> int`
- `long_context(server: int, active: set[str]) -> bool`
- `plan(request_seed: int, batch: int, active: set[str]) -> tuple[bool, bool]`: (corrupt, drop_top)
- `sample(logits, rng, temperature, corrupt: bool, drop_top: bool, odd_ids: list[int]) -> tuple[int, float]`: chosen token, and its probability under the unmodified distribution. With `corrupt`, each token is replaced with probability 0.1 by a random id from `odd_ids` (tokens that decode to CJK or Thai).

- [ ] **Step 1:** Tests on hand-made logits, no model: `test_healthy_top_p_never_leaves_nucleus` (1000 draws); `test_temperature_zero_is_argmax`; `test_drop_top_never_picks_argmax` (also at temperature 0); `test_corrupt_emits_odd_ids` (share near 0.1 over 2000 draws, between 0.07 and 0.13); `test_probability_is_from_clean_distribution`; `test_only_server_5_is_long_and_only_when_on`.
- [ ] **Step 2:** Run `uv run pytest tests/test_faults.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement with a passed-in `random.Random`.
- [ ] **Step 4:** Run. Expected: 6 passed.
- [ ] **Step 5:** Commit `"faults and sampling"`.

### Task 3: Traffic and serving

**Files:** Create `driftwatch/traffic.py`, `driftwatch/serve.py`, `driftwatch/data/prompts.json`, `driftwatch/data/golden.json`, `tests/test_serve.py`

**Interfaces:**
- Consumes: `Engine`, `faults`
- Produces: `traffic.Request(id, session, batch, seed, prompt, answer: str | None)`; `traffic.Traffic(seed).next() -> Request`
- `serve.Record(id, session, server, prompt_ids, output_ids, probs, text, golden_ok: bool | None, temperature)`; `serve.serve(engine, request, active: set[str]) -> Record`
- `golden.json`: the questions the spike showed the healthy model answers, each with the expected substring; `prompts.json`: at least 100 varied prompts.

- [ ] **Step 1:** Tests: `test_same_seed_same_record` ; `test_no_fault_matches_reference` (each output token is in the top-p set of `engine.all_logits`); `test_traffic_is_one_golden_in_twenty`; `test_record_has_no_fault_field`; `test_empty_output_is_recorded` (stub engine that returns the end token first gives `output_ids == []`).
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. The record's `text` excludes the end token.
- [ ] **Step 4:** Run. Expected: 5 passed.
- [ ] **Step 5:** Commit `"traffic and serving"`.

### Task 4: Detectors and diagnosis

**Files:** Create `driftwatch/stats.py`, `driftwatch/detectors.py`, `driftwatch/diagnose.py`, `tests/test_detectors.py`

**Interfaces:**
- Consumes: `Record`
- `stats.binomial_threshold(n: int, p0: float, alpha: float = 1e-4) -> int`: smallest k with P(X >= k) < alpha
- `Golden(baseline)`, `Monitors(baseline)`, `Rescoring(baseline, score: Callable[[Record], list[tuple[bool, bool, float]]], share=0.2)`, each with `observe(record) -> None`, `alarm() -> Alarm | None` (latched), `scores() -> dict[str, tuple[float, float]]` (value, threshold)
- `score` gives per output token: (outside_top_p, is_top, expected_top)
- `detectors.reference_scorer(engine)` builds `score`, always with `long_context=False`
- `Alarm(signals: set[str], diagnosis: str, seen: int)`
- `diagnose.diagnose(signals: set[str], flagged_servers: list[int]) -> str`

Rules: Golden fails over its last 20 golden records; Monitors keep a window of 100 records with signals `odd_script`, `repetition` (a word 3-gram seen 3 times), `low_confidence` (mean prob below the healthy 1st percentile); Rescoring keeps 2000 tokens with `outside` (binomial) and `top_shortfall` (z-score of observed minus expected top picks, after the healthy bias, below -4.5; temperature-0 records excluded). Diagnosis in order: `odd_script` gives `corrupt`; one server holding at least half of at least 6 flagged records gives `misroute`; `top_shortfall` gives `top_drop`; else `unknown`.

- [ ] **Step 1:** Tests with made-up records, no model: each signal alarms on a bad stream and stays quiet on a healthy one; `test_alarm_is_latched`; `test_empty_output_ignored`; `test_binomial_threshold_known_value` (`binomial_threshold(10, 0.5, 0.05) == 9`); one test per diagnosis rule; `test_rescoring_samples_by_record_id` (same ids, same sample).
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. The exact binomial tail with `math.comb`; no SciPy.
- [ ] **Step 4:** Run. Expected: all pass.
- [ ] **Step 5:** Commit `"three detectors and diagnosis"`.

### Task 5: Calibration and report

**Files:** Create `driftwatch/baseline.py`, `driftwatch/runner.py`, `scripts/calibrate.py`, `scripts/report.py`, `tests/test_runner.py`

**Interfaces:**
- `baseline.Baseline` (golden_fail_rate, signal rates, confidence_p1, outside_rate, top_bias, revision); `load(path) -> Baseline | None` (None if missing or `revision` differs); rates are floored at 0.01
- `runner.run(engine, baseline, seed, active: set[str], budget: int) -> dict[str, Alarm | None]` keyed `golden`, `monitors`, `rescoring`
- `make calibrate` runs 600 healthy requests with seed 100 and writes `baseline.json`
- `make report` runs healthy and each fault alone, seeds 1-3, budget 400; prints a Markdown table: runs detected, median requests to alarm, diagnosis given, false alarms on healthy runs

- [ ] **Step 1:** Tests: `test_missing_or_stale_baseline_is_none`; `test_run_with_stub_engine_alarms_on_bad_stream`; `test_healthy_short_run_has_no_alarm` (real engine, 60 requests, real baseline).
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement, then `make calibrate`.
- [ ] **Step 4:** Run tests. Expected: all pass.
- [ ] **Step 5:** `make report` in the background (estimate the time from the spike's speed first). Keep the output as measured; do not adjust thresholds afterwards.
- [ ] **Step 6:** Commit `"calibration and report"`.

### Task 6: Live service and dashboard

**Files:** Create `driftwatch/live.py`, `driftwatch/main.py`, `driftwatch/static/index.html`, `tests/test_api.py`

**Interfaces:**
- `live.Live(engine_factory, baseline)`: `start()`, `stop()`, `set_faults(set[str])`, `reset()`, `snapshot() -> dict` with `status` (`ok`, `loading`, `not_calibrated`, `error`), `faults`, `requests`, `recent` (last 8: server, text, flags), `detectors` (name: verdict `quiet` / `alarm` / `none`, since_fault, diagnosis, scores)
- `GET /`, `GET /events` (SSE every 0.5 s), `GET /snapshot`, `POST /faults {"faults": [...]}`, `POST /reset`; `make up` serves on 127.0.0.1:8001
- Generation runs in a worker thread; a generation number drops records from before a reset. `since_fault` counts requests from the latest change to the fault set.

- [ ] **Step 1:** Tests with a stub engine: `test_unknown_fault_is_422`; `test_reset_drops_in_flight_record`; `test_since_fault_counts_from_toggle`; `test_load_failure_gives_error_and_no_verdict`; `test_no_baseline_gives_not_calibrated`; `test_page_served`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. Page: three fault switches, Reset, live responses with flagged ones marked, three detector cards, one chart of score against threshold per detector.
- [ ] **Step 4:** Run. Expected: all pass.
- [ ] **Step 5:** Verify in the browser: healthy for 2 minutes with no alarm; each fault alone and what each card does; no console errors.
- [ ] **Step 6:** Commit `"live dashboard"`.

### Task 7: README

**Files:** Create `README.md`

- [ ] **Step 1:** Problem statement, the source link, the three faults and what they imitate, the three detectors, how to run, the real `make report` table (including misses and false alarms), and the spec's limits.
- [ ] **Step 2:** Run the full suite. Expected: all pass.
- [ ] **Step 3:** Commit `"README"`.
