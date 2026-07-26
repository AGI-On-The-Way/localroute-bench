# LocalRoute Bench

LocalRoute Bench compiles labelled examples into a local-first classification
route for Arm devices:

1. deterministic rules handle exact high-confidence cases;
2. a compact multinomial Naive Bayes model handles learned cases locally;
3. uncertain inputs abstain so a future cloud adapter can handle them safely.

This is the first competition-period implementation for **Arm Create: AI
Optimization Challenge 2026**. The pre-existing `tools/compiler` asset contained
only a concept and workflow README; this directory contains the newly implemented
compiler, router, evaluation harness, fixtures and evidence.

## Layout

```text
data/          public synthetic train/evaluation fixtures
src/           compiler, local model, router and benchmark CLI
tests/         deterministic unit and integration tests
artifacts/     generated benchmark reports (ignored)
WORKLOG.md     dated competition-period change log
```

## Run

```bash
python3 -m unittest discover -s tests -v
python3 src/benchmark.py \
  --train data/train.jsonl \
  --eval data/eval.jsonl \
  --output artifacts/baseline.json
python3 src/experiment.py \
  --train data/train.jsonl data/holdout.jsonl \
  --validation data/confirmatory.jsonl \
  --test data/final_holdout.jsonl \
  --output artifacts/expanded-compact-final.json
python3 src/verify.py
```

`experiment.py` selects its confidence threshold on validation data and evaluates
the frozen choice once on a separate holdout set. This avoids presenting a
threshold tuned directly on the reported test set.

`verify.py` is the offline acceptance command. It reruns all tests and the frozen
experiment, then fails unless it is running on `arm64`, selective accuracy is at
least 95%, coverage is at least 70%, uncertain cases still fail closed, at least
3,000 final-route latency samples are recorded, and P95 latency stays below one
millisecond. It writes `artifacts/verification.json`.

A 2026-07-25 Apple M4 acceptance run measured the retained route at 0.006167 ms
P50 and 0.007292 ms P95 across 3,000 final-holdout predictions.

Before publishing, run both release checks:

```bash
python3 src/publication_audit.py
python3 src/publication_audit.py --require-license
```

The strict command must remain red until the human owner chooses MIT or
Apache-2.0 and approves public release.

To capture local-model resource evidence after warming the models in an isolated
Ollama server:

```bash
python3 src/runtime_probe.py \
  --base-url http://127.0.0.1:11435 \
  --model-store models \
  --output artifacts/runtime-evidence.json
```

The current milestone proves the compile/evaluate loop without using an external
account. The Ollama adapter does not pull models automatically; model selection
and its license are recorded explicitly before an on-device comparison.
