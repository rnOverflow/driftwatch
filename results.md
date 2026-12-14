# Driftwatch results

12 of 12 runs finished. Budget 400 requests per run, seeds 1, 2, 3. Every run uses the full budget, alarm or not.

Median requests to alarm is over the detected runs only. Diagnosis at alarm is the first call; diagnosis at end uses the evidence after the last request.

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

## Runs

| Run | Seed | Detector | Alarm at request | Signals at alarm | Diagnosis at alarm | Diagnosis at end |
|---|---|---|---|---|---|---|
| healthy | 1 | golden | miss | - | - | - |
| healthy | 1 | monitors | miss | - | - | - |
| healthy | 1 | rescoring | miss | - | - | - |
| healthy | 2 | golden | miss | - | - | - |
| healthy | 2 | monitors | miss | - | - | - |
| healthy | 2 | rescoring | miss | - | - | - |
| healthy | 3 | golden | miss | - | - | - |
| healthy | 3 | monitors | miss | - | - | - |
| healthy | 3 | rescoring | miss | - | - | - |
| misroute | 1 | golden | miss | - | - | - |
| misroute | 1 | monitors | 44 | low_confidence | unknown | misroute |
| misroute | 1 | rescoring | 15 | outside | unknown | top_drop |
| misroute | 2 | golden | miss | - | - | - |
| misroute | 2 | monitors | 36 | low_confidence | unknown | misroute |
| misroute | 2 | rescoring | 178 | outside | unknown | misroute |
| misroute | 3 | golden | miss | - | - | - |
| misroute | 3 | monitors | 107 | low_confidence | misroute | misroute |
| misroute | 3 | rescoring | 366 | outside | misroute | misroute |
| corrupt | 1 | golden | miss | - | - | - |
| corrupt | 1 | monitors | 66 | odd_script | corrupt | corrupt |
| corrupt | 1 | rescoring | miss | - | - | - |
| corrupt | 2 | golden | miss | - | - | - |
| corrupt | 2 | monitors | 59 | odd_script | corrupt | corrupt |
| corrupt | 2 | rescoring | miss | - | - | - |
| corrupt | 3 | golden | miss | - | - | - |
| corrupt | 3 | monitors | 205 | odd_script | corrupt | corrupt |
| corrupt | 3 | rescoring | miss | - | - | - |
| top_drop | 1 | golden | 300 | fail | unknown | unknown |
| top_drop | 1 | monitors | 17 | low_confidence | unknown | unknown |
| top_drop | 1 | rescoring | 11 | outside | unknown | top_drop |
| top_drop | 2 | golden | miss | - | - | - |
| top_drop | 2 | monitors | 19 | low_confidence | unknown | unknown |
| top_drop | 2 | rescoring | 15 | outside | unknown | top_drop |
| top_drop | 3 | golden | miss | - | - | - |
| top_drop | 3 | monitors | 7 | low_confidence | unknown | unknown |
| top_drop | 3 | rescoring | 7 | outside | unknown | top_drop |
