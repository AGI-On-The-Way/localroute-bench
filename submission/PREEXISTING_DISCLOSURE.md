# Pre-existing work and competition-period disclosure

## Before the competition period

The internal pre-existing `tools/compiler/README.md` documented a general “LLM as
compiler” concept, proposed directory conventions, and a workflow. It also
contained unrelated examples. It did not contain LocalRoute Bench, its
classifier/router implementation, benchmark datasets, Arm measurements,
acceptance command, Ollama adapter, runtime probe, or Devpost materials.

## Implemented during the competition period

- the LocalRoute dependency-free classifier and confidence-gated router;
- synthetic training, validation, confirmatory, and final holdout fixtures;
- deterministic benchmark and experiment CLIs;
- a loopback-only, fail-closed Ollama adapter;
- Qwen3 0.6B and 1.7B Arm/Metal comparisons;
- loaded-memory and model-store measurement tooling;
- the offline Arm64 acceptance gate;
- the reusable internal `tools/runtime/compiled_routes.py` extraction;
- tests, work log, benchmark report, and submission drafts.

## Boundary

The pre-existing concept is disclosed rather than presented as new. The
competition submission is the significant implementation and measured Arm
optimization created during the event period.
