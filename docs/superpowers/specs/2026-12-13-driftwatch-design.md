# Driftwatch: catch a model getting quietly worse

## Intent
A week-sized portfolio project built on Anthropic's "A postmortem of three recent issues"
(17 September 2025, https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues):
three infrastructure bugs degraded some answers, nothing crashed, and evaluations did not catch it.
We inject imitations of those bugs into a small local model and race three detectors against them.
Purpose (assumed, as with Stalewatch): portfolio and video demo.

## Goals
- Switch each fault on live and see which detectors notice, how fast, and what they call it.
- Report time-to-detect and false alarms from real runs.
- Runs on the laptop with no API key.

## Non-goals
- No server fleet, cloud or GPU cluster.
- Not a reproduction of Anthropic's compiler bug or hardware; imitations of the effects.
- Not a general evaluation product.

## Anti-goals
- Thresholds tuned on faulty runs. They are set from healthy runs only.
- A detector that can see which fault is switched on.
- Claiming a result before it is measured. A detector missing a fault is a valid result.

## Approaches
- A. Golden tests and output monitors: quickest, may never catch the word-selection fault.
- B. A plus reference re-scoring, all three compared. **Chosen.**
- C. B across a simulated server fleet: most realistic, too heavy for a week.

## How it works
Python 3.12 run natively with `uv`; PyTorch on CPU for repeatable numbers; FastAPI; one HTML page.
Model: SmolLM2-135M-Instruct from Hugging Face (my call; a week-one spike may change it).

**Serving.** A traffic generator sends requests from a seeded prompt pool. Each request has a
session, is served by one of 6 simulated servers (sessions stick to a server) and is answered by
sampling with top-p. The log records prompt, output tokens, server and session, as real serving
logs would. A route label would give the routing fault away, so there is none.

### Faults
| Fault | Imitates | What we change | Default share |
|---|---|---|---|
| `misroute` | short requests sent to 1M-context servers | one of the 6 servers has its position encoding configured for long context | 1 server, about 16% of sessions |
| `corrupt` | stray characters and broken code | a rare token is sometimes boosted during sampling | 5% of requests |
| `top_drop` | compiler bug that lost the likeliest token | for some batch sizes the top token is removed before sampling | 25% of requests |

16% is the post's worst-hour routing figure; the other shares are chosen for the demo.
Each request draws a seeded batch size from 1 to 4; `top_drop` fires at size 4. `corrupt` and
`top_drop` also apply at temperature 0. The log never records which faults are on. About one request
in 20 is a golden question.

### Detectors
| Detector | How | Alarms when |
|---|---|---|
| Golden tests | 20 fixed questions, temperature 0, sent through the same serving path, run repeatedly; only questions the healthy model gets right | pass rate falls below the healthy range |
| Output monitors | every response: unexpected scripts, repetition, average token confidence | the flagged rate in a sliding window is significantly above healthy |
| Reference re-scoring | a known-good copy scores a 20% sample of responses | too many tokens fall outside its top-p set, or its top token is chosen far less often than it predicts |

The second re-scoring signal matters: dropping the top token leaves every chosen token plausible,
so only the shortfall shows it.

**Diagnosis.** Each alarm names a likely fault from its signals: odd scripts mean `corrupt`;
trouble concentrated on one server means `misroute`; top-token shortfall without the rest means
`top_drop`. If none fits, it says "unknown".

**False alarms.** Thresholds come from healthy runs with seeds that are not used in the report.

## Dashboard
    faults: [misroute] [corrupt] [top_drop]          [Reset]
    live responses (flagged ones marked)
    three detector cards: quiet / ALARM, time since fault on, diagnosis
    chart of each detector's score against its threshold

## Report
`make report`: each fault alone, several seeds, fixed request budget. A table of detector by fault:
runs detected, median requests until the alarm, plus false alarms on healthy runs.

## Errors
If the model fails to load or generation stops, the cards show no verdict rather than "quiet".

## Testing
- Each fault changes output or token choice in a forced test with a fixed seed.
- With no fault, serving matches the reference exactly for a fixed seed.
- Detector maths tested on made-up logs (no model needed).
- A short healthy run raises no alarm.

## First step: a spike, before the rest
Download the model, then check speed (at least about 1 response per second), whether it answers
enough golden questions, and whether each fault has a visible effect. If not, stop and revisit.

## Downloads needed
PyTorch, transformers and the web packages, and the model (roughly 300 MB). Several hundred MB
in total; nothing is fetched until you approve this design.

## Left to the builder
File layout, styling, prompt pool, window sizes, exact test statistic.

## Limits to state in the README
One small model on one machine; faults are imitations; results will not transfer directly to
large production models.
