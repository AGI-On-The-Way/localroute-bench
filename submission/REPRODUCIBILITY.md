# Reproducibility guide

## Required path

- macOS or Linux on an `arm64` host
- Python 3.11 or newer
- no network access and no model download for the core acceptance test

## Core acceptance

From the repository root:

```bash
python3 src/verify.py
```

Expected properties in `artifacts/verification.json`:

```json
{
  "passed": true,
  "environment": {"machine": "arm64"},
  "holdout": {
    "coverage": 0.7666666666666667,
    "accuracy_on_covered": 1.0,
    "fallback_rate": 0.23333333333333334,
    "latency_samples": 3000,
    "latency_ms_p50": 0.006167,
    "latency_ms_p95": 0.007292
  }
}
```

Exact latency values vary by host load. The verifier requires at least 3,000
samples and fails when final-route P95 is one millisecond or higher.

The verifier regenerates the experiment report. It does not require Ollama or
an external API.

## Resource comparison

The optional resource probe requires an already-running, loopback-only Ollama
server and locally installed models. It never pulls a model:

```bash
python3 src/runtime_probe.py \
  --base-url http://127.0.0.1:11435 \
  --model-store models \
  --output artifacts/runtime-evidence.json
```

Warm each intended model before running the probe. The output records installed
payload size, loaded resident/VRAM bytes, context length, quantization, model
digest, machine architecture, and allocated model-store bytes.

## Evidence discipline

- `data/confirmatory.jsonl` selected the threshold.
- `data/final_holdout.jsonl` was opened after threshold selection.
- The 96.7% Qwen3 diagnostic result reused a tuned set and is explicitly
  post-hoc; it is not the confirmatory result.
- Generated artifacts are reproducible and intentionally excluded from version
  control until the publication package is finalized.
