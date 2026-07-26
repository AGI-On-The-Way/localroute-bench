# Competition-period work log

## 2026-07-23 — baseline frozen and implementation started

- Source asset inspected: the internal pre-existing `tools/compiler/README.md`.
- Pre-existing state: concept, directory convention and proposed workflow only;
  no end-to-end implementation, proof command or benchmark report.
- Test machine: Apple M4, `arm64`.
- Local inference environment: Ollama executable exists; no model is installed.
- New work started in this isolated directory: compiler, compact local model,
  confidence-gated router, synthetic fixtures, tests and benchmark evidence.

## 2026-07-23 — local model experiment

- Added a validation-selected confidence threshold and a 30-example holdout.
- Compact model alone covered 33.3% at 100% selective accuracy; 66.7% safely
  abstained.
- Downloaded `qwen3:0.6b` (Apache-2.0, 522 MB payload) into the ignored project
  `models/` directory and ran it through an isolated loopback Ollama server on
  Apple M4 Metal.
- Initial hybrid accuracy was 86.7%. Error inspection showed the prompt lacked
  label definitions. Adding definitions raised accuracy to 96.7% on the same
  set, but this is post-hoc tuning and is not treated as unbiased evidence.
- Created `data/confirmatory.jsonl` after freezing the v2 prompt. Its result is
  the confirmatory measurement; no further prompt change may be justified by
  that set without creating another untouched set.

## 2026-07-23 — model-size rejection and expanded compiler

- Untouched confirmatory accuracy for Qwen3 0.6B hybrid: 80.0%.
- Qwen3 1.7B Q4_K_M accuracy on the same comparison set: also 80.0%, while
  median latency increased from about 357 ms to 618 ms. The 1.7B route is
  rejected as strictly worse for this workload.
- Converted the first diagnostic holdout into additional labelled compiler
  input, selected threshold `0.60` only on the confirmatory set, and then opened
  a new 30-example final holdout once.
- Expanded compact model final result: 76.7% coverage, 100% accuracy on covered
  examples, 23.3% fail-closed fallback rate, zero external tokens.
- This demonstrates the intended optimization: more examples improve the
  sub-millisecond compiled route; a larger generative fallback did not improve
  quality and should not be deployed merely because it is larger.

## 2026-07-23 — Arm acceptance gate and runtime evidence

- Warmed both candidate models in the isolated loopback Ollama server and
  captured `/api/tags` plus `/api/ps` evidence in
  `artifacts/runtime-evidence.json`.
- Corrected the model metadata from the authoritative runtime response: both
  payloads are Q4_K_M; Ollama reports 751.63M and 2.0B parameters.
- Qwen3 0.6B used 1,028,598,816 resident/VRAM bytes; Qwen3 1.7B used
  1,886,009,376 bytes. The isolated store occupied 1,881,960,448 allocated
  bytes.
- Added `src/verify.py` as the offline acceptance gate. It reruns tests and the
  frozen experiment, requires an Arm64 host, at least 95% selective accuracy,
  at least 70% coverage, explicit fail-closed abstention, and no external model
  calls.
- The acceptance gate passed on Apple M4: 76.7% coverage, 100% accuracy on
  covered examples, and 23.3% abstention.

## 2026-07-25 — publication evidence tightened

- Added final-route latency measurement to the frozen acceptance experiment
  instead of reusing the earlier diagnostic benchmark.
- Measured 3,000 final-holdout predictions on Apple M4: 0.006167 ms P50 and
  0.007292 ms P95.
- Added acceptance gates requiring at least 3,000 latency samples and P95 below
  one millisecond.
- Expanded the publication audit to scan `.gitignore` and support a strict
  license gate. The ordinary private-material scan passes; strict release
  remains intentionally blocked until the human owner chooses MIT or
  Apache-2.0.

## 2026-07-25 — public source release accepted

- The human owner explicitly approved Apache-2.0 and public release to
  `AGI-On-The-Way/localroute-bench`; final Devpost submission and public video
  remained unapproved.
- Added the exact Apache-2.0 text and passed the strict publication audit across
  22 whitelisted files with zero findings.
- Published `https://github.com/AGI-On-The-Way/localroute-bench`.
- Compared all 22 remote blob hashes with the isolated release tree; every file
  matched.
- GitHub recognized the repository as public with Apache-2.0, and anonymous
  probes from the local and Tokyo networks reached the repository, README, and
  license.
