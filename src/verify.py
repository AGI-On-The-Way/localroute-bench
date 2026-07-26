#!/usr/bin/env python3
"""Run the offline acceptance gate and emit one machine-readable verdict."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
EXPERIMENT_REPORT = ARTIFACTS / "expanded-compact-final.json"
VERIFICATION_REPORT = ARTIFACTS / "verification.json"


def run_command(command: list[str]) -> None:
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> int:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, object]] = []

    run_command(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]
    )
    checks.append({"name": "unit_tests", "passed": True})

    run_command(
        [
            sys.executable,
            "src/experiment.py",
            "--train",
            "data/train.jsonl",
            "data/holdout.jsonl",
            "--validation",
            "data/confirmatory.jsonl",
            "--test",
            "data/final_holdout.jsonl",
            "--output",
            str(EXPERIMENT_REPORT),
        ]
    )
    experiment = json.loads(EXPERIMENT_REPORT.read_text(encoding="utf-8"))
    holdout = experiment["holdout"]
    gates = {
        "arm64_machine": platform.machine() == "arm64",
        "accuracy_on_covered_at_least_0_95": (
            holdout["accuracy_on_covered"] >= 0.95
        ),
        "coverage_at_least_0_70": holdout["coverage"] >= 0.70,
        "fail_closed_abstention_present": holdout["fallback_rate"] > 0,
        "latency_samples_at_least_3000": holdout["latency_samples"] >= 3000,
        "latency_p95_below_1ms": holdout["latency_ms_p95"] < 1.0,
        "zero_external_model_calls": (
            experiment["method"].get("external_model_calls") == 0
        ),
    }
    checks.extend(
        {"name": name, "passed": passed} for name, passed in gates.items()
    )
    passed = all(bool(check["passed"]) for check in checks)
    report = {
        "schema_version": 1,
        "passed": passed,
        "environment": {
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "source_report": str(EXPERIMENT_REPORT),
        "holdout": holdout,
        "checks": checks,
    }
    VERIFICATION_REPORT.write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
