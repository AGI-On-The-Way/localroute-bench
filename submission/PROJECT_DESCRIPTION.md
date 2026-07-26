# LocalRoute Bench

## Compile repetitive LLM decisions into zero-token routes on Arm

**Selected track:** Track 3 — Mobile AI

LocalRoute Bench is a small, reproducible developer tool that turns labelled
examples into a confidence-gated local classifier. It is designed for repetitive
structured decisions—such as routing, intent classification, and workflow
selection—that often do not need a generative model on every request.

The runtime cascade is:

1. auditable deterministic rules for exact cases;
2. a dependency-free compiled classifier for learned cases;
3. explicit abstention whenever confidence is below a validated threshold;
4. an optional local or cloud fallback owned by the consuming application.

The project was built and measured on an Apple M4 (`arm64`). Across 3,000
final-route predictions, the retained compiled route measured 0.006167 ms P50
and 0.007292 ms P95, used zero external model calls, and reached 76.7% coverage
with 100% accuracy on covered examples in a final untouched 30-example holdout.
The remaining 23.3% abstained instead of returning an untrusted label.

## Why this is an Arm optimization

The optimization is not simply replacing one large model with a smaller one.
It changes the execution plan:

- repeated labelled work is compiled once;
- accepted requests run as local Python code on Arm;
- uncertain requests preserve a quality boundary by abstaining;
- generative inference is reserved for cases that actually need it.

This reduces model memory, latency, and external token use for the covered
portion of the workload while keeping the failure boundary visible.

The accepted route runs locally on an Arm-powered Apple M4 laptop and requires
no network access. That matches the Mobile AI track's client-device focus:
responsive, private, offline-capable inference with reduced cloud dependence.

## Measured comparison

| Route | Evaluation role | Accuracy | Coverage | P50 | P95 |
|---|---|---:|---:|---:|---:|
| Compiled classifier v1 | diagnostic holdout | 100% on covered | 33.3% | sub-ms | sub-ms |
| Qwen3 0.6B hybrid | untouched confirmatory set | 80.0% | 100% | 357 ms | 427 ms |
| Qwen3 1.7B hybrid | same comparison set | 80.0% | 100% | 618 ms | 691 ms |
| Expanded compiled classifier | final untouched holdout | 100% on covered | 76.7% | 0.006167 ms | 0.007292 ms |

The larger Qwen model gave no quality improvement. Ollama reported
1,028,598,816 resident/VRAM bytes for Qwen3 0.6B and 1,886,009,376 bytes for
Qwen3 1.7B at a 4,096-token context. The 1.7B route was therefore rejected.

## Reproducibility

The offline acceptance command runs the tests, selects a threshold only on the
validation set, opens the final holdout after selection, and emits a
machine-readable verdict:

```bash
python3 src/verify.py
```

The command fails unless:

- the host reports `arm64`;
- selective accuracy is at least 95%;
- coverage is at least 70%;
- uncertain cases still abstain;
- the accepted route makes zero external model calls.

## What we learned

Small generative models are not automatically reliable routers, and
self-reported confidence is not a sufficient quality gate. For this workload,
adding labelled compiler input produced a larger practical gain than increasing
the generative model size. The reusable result is a local-first routing pattern
that treats abstention as a first-class outcome.
