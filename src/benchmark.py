#!/usr/bin/env python3
"""Compile a compact model and emit reproducible local Arm benchmark evidence."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

from localroute import LocalClassifier, Router, load_jsonl


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, int((len(ordered) - 1) * fraction))
    return ordered[index]


def run(train_path: Path, eval_path: Path, threshold: float) -> dict:
    train = load_jsonl(train_path)
    evaluation = load_jsonl(eval_path)
    model = LocalClassifier().fit(train)
    router = Router(model, threshold)
    durations = []
    correct = 0
    covered = 0
    routes = {"rule": 0, "local_model": 0, "abstain": 0}
    results = []
    for example in evaluation:
        started = time.perf_counter_ns()
        prediction = router.predict(example["text"])
        durations.append((time.perf_counter_ns() - started) / 1_000_000)
        routes[prediction.route] += 1
        if prediction.label is not None:
            covered += 1
            correct += prediction.label == example["label"]
        results.append(
            {
                "expected": example["label"],
                "predicted": prediction.label,
                "route": prediction.route,
                "confidence": round(prediction.confidence, 6),
            }
        )
    return {
        "schema_version": 1,
        "environment": {
            "machine": platform.machine(),
            "processor": platform.processor(),
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
        "parameters": {
            "confidence_threshold": threshold,
            "train_examples": len(train),
            "eval_examples": len(evaluation),
        },
        "metrics": {
            "coverage": covered / len(evaluation),
            "accuracy_on_covered": correct / covered if covered else 0,
            "end_to_end_accuracy": correct / len(evaluation),
            "latency_ms_p50": statistics.median(durations),
            "latency_ms_p95": percentile(durations, 0.95),
            "route_counts": routes,
            "external_tokens": 0,
        },
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.72)
    args = parser.parse_args()
    report = run(args.train, args.eval, args.threshold)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["metrics"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
