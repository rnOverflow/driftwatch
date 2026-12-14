# Driftwatch

Inject three imitation infrastructure faults into a small local model, then see which of three
detectors notices each one.

![Dashboard in a live run with corrupt switched on: output monitors alarmed, golden tests and re-scoring quiet](docs/media/dashboard.jpg)

*One live run with `corrupt` on: the monitors alarmed 132 requests after the switch, and the other
two stayed quiet.*

## Demo

[Watch the demo video](docs/media/driftwatch-demo.mp4) (112 s, no sound). The three fault runs in it are
real captures of the dashboard, sped up. They are single live runs, so their alarm times differ from
the medians in [Results](#results).

| | |
|---|---|
| **The problem**<br>![The problem](docs/media/01-problem.png) | **How it works**<br>![How it works](docs/media/02-how-it-works.png) |
| **The three faults**<br>![The three faults](docs/media/03-faults.png) | **misroute caught**<br>![misroute caught](docs/media/04-misroute-caught.png) |
| **corrupt caught**<br>![corrupt caught](docs/media/05-corrupt-caught.png) | **top_drop caught**<br>![top_drop caught](docs/media/06-top-drop-caught.png) |
| **Results**<br>![Results](docs/media/07-results.png) | **Limits**<br>![Limits](docs/media/08-limits.png) |
| **Tests**<br>![Tests](docs/media/09-tests.png) |  |

## The problem

*This project's wording:* a model service can get quietly worse while nothing crashes. Some answers
degrade, others look normal, and the usual checks may stay green. What would notice?

The starting point is Anthropic's
[A postmortem of three recent issues](https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues)
(17 September 2025). In short: three separate infrastructure bugs lowered the quality of some Claude
responses in August and early September 2025, and Anthropic's evaluations did not clearly capture
the degradation.

In the post's words, three bugs "intermittently degraded Claude's response quality" [[1]](#references).

| What the post reports | Bug | Imitated here as |
|---|---|---|
| Some requests went to servers set up for a different context length | Context window routing error | `misroute` |
| A server misconfiguration produced unexpected characters and code errors | Output corruption | `corrupt` |
| A compiler bug could drop the most probable next token | Approximate top-k miscompilation | `top_drop` |

## Three faults

The faults here are imitations of the effects. They do not reproduce Anthropic's bugs, hardware or
compiler.

| Fault | From the post | Ours |
|---|---|---|
| `misroute` | Some Sonnet 4 requests went to servers configured for a 1M-token context window; 16% of Sonnet 4 requests in the worst hour | 1 of 6 simulated servers gets long-context position encoding (rope scaling factor 2). Sessions stick to a server, so it takes 8 of 50 sessions (16%) |
| `corrupt` | Stray characters (such as Thai or Chinese in English replies) and syntax errors in code | In 5% of requests, each token has a 10% chance of being swapped for a Thai, kana, CJK or Hangul token. No code errors are imitated |
| `top_drop` | A compiler bug in approximate top-k could drop the most likely token, only for certain batch sizes and model configurations | Each request draws a batch size from 1 to 4; at size 4 (25%) the top token is removed before sampling |

The 16% follows the post's worst hour. The other shares and settings are chosen for the demo.

`corrupt` is further from the real bug than the table suggests. The post describes a high probability
being given to tokens that should rarely appear. Ours samples normally, then swaps in a uniformly
random odd-script token and logs that token's (tiny) healthy probability. That is a side channel into
the `low_confidence` monitor, though it drove none of the alarms.

## Three detectors

Detectors see only the serving records (prompt, output tokens, token probabilities, server, session,
temperature, golden pass or fail). No record says which faults are on.

| Detector | What it does | Alarms when |
|---|---|---|
| Golden tests | 1 request in 20 is one of 42 fixed questions, answered at temperature 0 | Failures among the last 20 golden answers are far above healthy |
| Output monitors | Flags each response for odd script, repeated phrases, low mean token probability or an empty reply | Any flag's count in the last 100 responses is far above healthy |
| Reference re-scoring | A clean configuration of the same model re-scores a 20% sample of responses | Too many tokens fall outside its top-p set, or its top token is picked far less often than it predicts |

The count tests are binomial (tail probability below 1e-4, healthy rate floored at 1%). The top-token
test is a z-score below -4.5, used only once there is enough evidence (the variance, sum of q(1-q)
over the tokens, is at least 25). They are checked after every request, and the first alarm stays
latched.

Each alarm also names a likely fault from simple rules on its signals and on which server the flagged
responses came from. No detector can give every name:

| Detector | Can say | Note |
|---|---|---|
| Golden tests | `misroute`, "unknown" | At alarm in practice "unknown": it fires at 4 failures or fewer, and naming `misroute` takes 6 |
| Output monitors | `corrupt`, `misroute`, "unknown" | Cannot name `top_drop` |
| Reference re-scoring | `misroute`, `top_drop`, "unknown" | The only one that can name `top_drop`; cannot name `corrupt` |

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

**Several outcomes follow from design choices.** Golden failures and tokens outside top-p have a
healthy rate of zero by construction: golden questions run at temperature 0 and were chosen because
they pass, and the reference uses the same weights, top-p rule and CPU as serving. Odd-script
and empty responses also measured zero (English prompts, a small English model). So the alarm limits
for all four come only from the 1% floor. The other monitor rates were below 1% too, so the floor
sets every monitor limit.

- **Re-scoring had very little chance on `corrupt`.** At the designed strength about 0.5% of tokens
  are swapped, against a limit near 2% on a full window (39 of 2000). The three runs ended with 7, 12
  and 5 stray tokens in the window.
- **Golden tests need 4 failures of the last 20.** Some faulty runs ended with 2 or 1, others with none.
- **The monitors' `corrupt` catch is marginal.** About 4.9 flags per 100 responses are expected,
  against a limit of 7. Monitors count responses, all of them; re-scoring counts tokens, from a 20%
  sample of responses.
- **"No false alarms" says little for these four signals.** Only `low_confidence`, `repetition` and
  `top_shortfall` had healthy variation that could have set them off. And 3 healthy runs of 400
  requests are too few to measure a false-alarm rate.

How to read the rest:

- **Output monitors** were the only detector that caught all three faults in every run. They could
  not name `top_drop`, so catching it is not the same as diagnosing it.
- **Re-scoring** was the quickest on `top_drop`, through a different signal than the design expected.
  In all 3 runs the alarm came from tokens outside top-p, not the top-token shortfall: when the top
  token holds 90% or more, the top-p set is that token alone, so any replacement falls outside. The
  shortfall arrived later and supplied the name.
- **Re-scoring was slower than the monitors on `misroute`** in the median, and in one run ended up
  calling it `top_drop`. Its one early alarm (seed 1, request 15) came from 9 stray tokens in just two
  responses: the test treats each token as independent, but a bad response produces several at once.
- **Golden tests** caught only `top_drop`, once, at request 300. A run holds only 20 golden requests,
  so this says as much about that volume as about the method.
- **First diagnoses were often "unknown"**, because an alarm can fire before there is enough evidence
  to name a cause. "At end" uses the evidence after all 400 requests.

## Caveats

- One tiny model (`SmolLM2-135M-Instruct`) on one laptop. The faults are imitations. Results will not
  transfer directly to large production models.
- **Fault strength was chosen**, and it decides much of the table (see the changes below).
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
The results come from the code at commit `c9f33a4`, with the committed `baseline.json` and a 20%
re-scoring share.

## Changes from the design notes and plan

- **Golden questions:** 42 (in a window of 20), not 20.
- **`misroute` strength:** rope scaling factor 2, not the plan's 8. It was picked from a trial before
  any detector existed, on 43 questions (one was removed afterwards, leaving the current 42):

  | Factor | 1.25 | 1.5 | 2 | 3 | 4 | 8 |
  |---|---|---|---|---|---|---|
  | Golden questions passed, of 43 | 41 | 37 | 28 | 25 | 7 | 0 |

- **`corrupt`:** a token is swapped after sampling, instead of a rare token being boosted during it.
- **Speed:** the report runs managed 0.44-0.68 requests/s on this laptop, below the planned 1.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12. No API key; PyTorch on CPU.

```sh
export UV_CACHE_DIR="$PWD/.uv-cache"
uv sync     # install dependencies (a large download, mostly PyTorch)
make up     # dashboard at http://127.0.0.1:8001
```

On Linux, `uv sync` may pull a much larger CUDA build of PyTorch.

For a live demo, press Reset between faults, and expect an alarm to take a few minutes.

The first run that loads the model (`make up` or `make test`) downloads it into `.hf/` inside the
project, so leave `HF_HUB_OFFLINE` unset that time. After that you can use `HF_HUB_OFFLINE=1` to stop
any contact with the Hugging Face Hub.

| Command | What it does |
|---|---|
| `make up` | Live dashboard: switch faults on and off, watch the detectors, Reset |
| `make test` | Test suite |
| `make calibrate` | Re-measures healthy behaviour and overwrites `baseline.json`. Took about 18 minutes here |
| `make report` | All 12 runs. Took about 2 hours here and **overwrites** `results.md` and `results.json` |

Design notes: [docs/superpowers/specs](docs/superpowers/specs/2026-12-13-driftwatch-design.md).

## References

1. Anthropic, [A postmortem of three recent issues](https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues),
   17 September 2025. The source of the problem and of the three bugs imitated here, and of the quote
   above.
2. Hugging Face, [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct),
   the model used.

This is an independent project. It is not affiliated with Anthropic and does not measure their
systems.
