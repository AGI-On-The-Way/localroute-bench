# Arm benchmark evidence

Machine: Apple M4 (`arm64`)  
Runtime: Python 3.14; isolated Ollama 0.13.5 using Metal  
Models: Qwen3 0.6B Q4_K_M (522,653,767-byte payload), Qwen3 1.7B Q4_K_M (1,359,293,444-byte payload)  
Model license: Apache-2.0

| Experiment | Evaluation use | Accuracy | Coverage | P50 latency | P95 latency |
|---|---|---:|---:|---:|---:|
| Compact model v1 | first holdout | 100% on covered | 33.3% | sub-ms | sub-ms |
| 0.6B hybrid v1 | diagnostic | 86.7% | 100% | 331 ms | 474 ms |
| 0.6B hybrid v2 | post-hoc, not unbiased | 96.7% | 100% | 318 ms | 350 ms |
| 0.6B hybrid v2 | untouched confirmatory | 80.0% | 100% | 357 ms | 427 ms |
| 1.7B hybrid | model-size comparison | 80.0% | 100% | 618 ms | 691 ms |
| Expanded compact model | final untouched holdout | 100% on covered | 76.7% | 0.006167 ms | 0.007292 ms |

## Decision

The 1.7B model is rejected: it produced no quality gain and materially higher
latency and storage. The expanded compiled classifier is retained because it
more than doubled safe local coverage while preserving 100% selective accuracy
on the final holdout.

The final-route latency values are measured from 3,000 predictions across the
30-example final holdout during the acceptance run, not copied from the earlier
diagnostic benchmark.

The remaining 23.3% must continue to abstain until a fallback passes an
independent quality gate. Self-reported model confidence is not trusted: both
Qwen models emitted high confidence on incorrect classifications.

## Resource evidence

Both models were warmed in an isolated Ollama server on the Apple M4, then
measured through Ollama's `/api/ps` endpoint with a 4,096-token context.

| Model | Reported parameters | Resident/VRAM bytes | Payload bytes |
|---|---:|---:|---:|
| Qwen3 0.6B | 751.63M | 1,028,598,816 | 522,653,767 |
| Qwen3 1.7B | 2.0B | 1,886,009,376 | 1,359,293,444 |

The isolated model store occupied 1,881,960,448 allocated bytes in total.
Therefore, the larger model consumed about 83% more loaded memory and 160% more
payload storage while producing no accuracy gain on the comparison set. Exact
digests and measurements are recorded in
`artifacts/runtime-evidence.json`.

Generated JSON evidence is under ignored `artifacts/`; it can be regenerated
with commands documented in `README.md`.
