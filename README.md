# Driftwatch

Inject three imitation infrastructure faults into a small local model, then see which of three
detectors notices each one.

![Dashboard in a live run with corrupt switched on: output monitors alarmed, golden tests and re-scoring quiet](docs/media/dashboard.jpg)

*One live run with `corrupt` on: the monitors alarmed 132 requests after the switch, and the other
two stayed quiet.*

## The problem

*This project's wording:* a model service can get quietly worse while nothing crashes. Some answers
degrade, others look normal, and the usual checks may stay green. What would notice?

The starting point is Anthropic's
[A postmortem of three recent issues](https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues)
(17 September 2025). In short: three separate infrastructure bugs lowered the quality of some Claude
responses in August and early September 2025, and Anthropic's evaluations did not clearly capture
the degradation.

## Three faults

The faults here are imitations of the effects. They do not reproduce Anthropic's bugs, hardware or
compiler.

| Fault | From the post | Ours |
|---|---|---|
| `misroute` | Some Sonnet 4 requests went to servers configured for a 1M-token context window; 16% of Sonnet 4 requests in the worst hour | 1 of 6 simulated servers gets long-context position encoding (rope scaling factor 2). Sessions stick to a server, so it takes 8 of 50 sessions (16%) |
| `corrupt` | Stray characters (such as Thai or Chinese in English replies) and syntax errors in code | In 5% of requests, each token has a 10% chance of being swapped for a Thai, kana, CJK or Hangul token. No code errors are imitated |
| `top_drop` | A compiler bug in approximate top-k could drop the most likely token, only for certain batch sizes and model configurations | Each request draws a batch size from 1 to 4; at size 4 (25%) the top token is removed before sampling |

The 16% follows the post's worst hour. The other shares and settings are chosen for the demo.

## Three detectors

Detectors see only the serving records (prompt, output tokens, token probabilities, server, session,
golden pass or fail). No record says which faults are on.

| Detector | What it does | Alarms when |
|---|---|---|
| Golden tests | 1 request in 20 is one of 42 fixed questions, answered at temperature 0 | Failures among the last 20 golden answers are far above healthy |
| Output monitors | Flags each response for odd script, repeated phrases, low mean token probability or an empty reply | Any flag's count in the last 100 responses is far above healthy |
| Reference re-scoring | A clean configuration of the same model re-scores a 20% sample of responses | Too many tokens fall outside its top-p set, or its top token is picked far less often than it predicts |

The count tests are binomial (tail probability below 1e-4, healthy rate floored at 1%). The top-token
test is a z-score below -4.5. They are checked after every request, and the first alarm stays latched.
Each alarm also names a likely fault (`corrupt`, `misroute`, `top_drop` or "unknown") from simple
rules on its signals and on which server the flagged responses came from.

## Results

12 of 12 runs: healthy and each fault alone, seeds 1-3, 400 requests per run, with the fault on from
the first request. Per-run detail is in [results.md](results.md) and [results.json](results.json).

| Fault | Detector | Runs detected | Median requests to alarm | Diagnosis at alarm | Diagnosis at end | False alarms on healthy runs |
|---|---|---|---|---|---|---|
| misroute | golden | 0/3 | miss | miss | miss | 0/3 |
| misroute | monitors | 3/3 | 44 | misroute, unknown x2 | misroute x3 | 0/3 |
| misroute | rescoring | 3/3 | 178 | misroute, unknown x2 | misroute x2, top_drop | 0/3 |
| corrupt | golden | 0/3 | miss | miss | miss | 0/3 |
| corrupt | monitors | 3/3 | 66 | corrupt x3 | corrupt x3 | 0/3 |
| corrupt | rescoring | 0/3 | miss | miss | miss | 0/3 |
| top_drop | golden | 1/3 | 300 | unknown | unknown | 0/3 |
| top_drop | monitors | 3/3 | 17 | unknown x3 | unknown x3 | 0/3 |
| top_drop | rescoring | 3/3 | 11 | unknown x3 | top_drop x3 | 0/3 |

How to read it:

- **Output monitors** were the only detector that caught all three faults in every run. That is
  detection, not diagnosis: they never named `top_drop`.
- **Re-scoring** was the quickest on `top_drop` and the only one to name it. It was slower than the
  monitors on `misroute`, and in one run ended up calling it `top_drop`.
- **Re-scoring missed `corrupt` in all 3 runs.** It ended with 7, 12 and 5 tokens outside top-p
  against a limit of 39. The healthy rate measured 0, so that limit comes from the 1% floor.
- **Golden tests** missed `misroute` and `corrupt` and caught `top_drop` once, at request 300. A run
  holds only 20 golden requests, so this says as much about that volume as about the method.
- **First diagnoses were often "unknown"**, because an alarm can fire before there is enough evidence
  to name a cause. "At end" uses the evidence after all 400 requests.
- **No detector raised a false alarm** in 3 healthy runs of 400 requests. That is a small sample, not
  a measured false-alarm rate.

The golden-test misses are consistent with the post's account of evaluations not capturing the
degradation. This toy setup does not confirm anything about Anthropic's systems.

## Caveats

- One tiny model (`SmolLM2-135M-Instruct`) on one laptop. The faults are imitations. Results will not
  transfer directly to large production models.
- **Fault strength was chosen.** `misroute` uses rope scaling factor 2, picked from a trial before any
  detector existed. Factor 8 destroyed every answer (0 of 43 golden questions passed); factor 2
  passed 28 of 42.
- **Some reporting was added after seeing signals.** The "diagnosis at end" column (`diagnosis_now`
  in the code) was added after looking at forced-fault signals. The diagnosis rules did not change.
- `odd_script` looks for the same character set that `corrupt` injects, which flatters the monitors.
- The `low_confidence` threshold is the 1st percentile of the same healthy run that set its expected
  rate (in-sample).
- Re-scoring samples the same request ids in every run, so seeds do not vary what it looks at.
- The "reference copy" is the same weights with a clean configuration. It cannot catch anything wrong
  with the weights themselves.
- Runs start with empty detector windows. Switching a fault on mid-run, after healthy traffic has
  filled them, can take longer than the table shows.

Thresholds come from a healthy calibration run (seed 100, 600 requests); the report uses seeds 1-3.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12. No API key; PyTorch on CPU.

```sh
export UV_CACHE_DIR="$PWD/.uv-cache"
uv sync     # install dependencies (a large download, mostly PyTorch)
make up     # dashboard at http://127.0.0.1:8001
```

The first run that loads the model (`make up` or `make test`) downloads it into `.hf/` inside the
project, so leave `HF_HUB_OFFLINE` unset that time. After that you can use `HF_HUB_OFFLINE=1` to stop
any contact with the Hugging Face Hub.

| Command | What it does |
|---|---|
| `make up` | Live dashboard: switch faults on and off, watch the detectors, Reset |
| `make test` | Test suite |
| `make calibrate` | Re-measures healthy behaviour and overwrites `baseline.json` |
| `make report` | All 12 runs. Took about 2 hours here and **overwrites** `results.md` and `results.json` |

Design notes: [docs/superpowers/specs](docs/superpowers/specs/2026-12-13-driftwatch-design.md).
