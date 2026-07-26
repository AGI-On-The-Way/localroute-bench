#!/usr/bin/env python3
"""Select a local confidence gate on validation data, then open the holdout once."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

from localroute import LocalClassifier, Router, load_jsonl


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, int((len(ordered) - 1) * fraction))
    return ordered[index]


def evaluate(
    router: Router,
    examples: list[dict[str, str]],
    *,
    latency_repeats: int = 0,
) -> dict:
    correct = 0
    covered = 0
    route_counts = {"rule": 0, "local_model": 0, "abstain": 0}
    for example in examples:
        prediction = router.predict(example["text"])
        route_counts[prediction.route] += 1
        if prediction.label is not None:
            covered += 1
            correct += prediction.label == example["label"]
    total = len(examples)
    metrics = {
        "examples": total,
        "coverage": covered / total,
        "fallback_rate": (total - covered) / total,
        "accuracy_on_covered": correct / covered if covered else 0,
        "end_to_end_accuracy_without_fallback": correct / total,
        "route_counts": route_counts,
    }
    if latency_repeats:
        durations = []
        for _ in range(latency_repeats):
            for example in examples:
                started = time.perf_counter_ns()
                router.predict(example["text"])
                durations.append((time.perf_counter_ns() - started) / 1_000_000)
        metrics.update(
            {
                "latency_samples": len(durations),
                "latency_ms_p50": statistics.median(durations),
                "latency_ms_p95": percentile(durations, 0.95),
            }
        )
    return metrics


def choose_threshold(
    model: LocalClassifier,
    validation: list[dict[str, str]],
    thresholds: list[float],
    minimum_accuracy: float,
) -> tuple[float, list[dict]]:
    sweep = []
    for threshold in thresholds:
        metrics = evaluate(Router(model, threshold), validation)
        sweep.append({"threshold": threshold, **metrics})
    eligible = [
        item for item in sweep if item["accuracy_on_covered"] >= minimum_accuracy
    ]
    if not eligible:
        raise ValueError("no threshold satisfies the validation accuracy gate")
    selected = max(
        eligible,
        key=lambda item: (
            item["coverage"],
            item["accuracy_on_covered"],
            item["threshold"],
        ),
    )
    return selected["threshold"], sweep


def run(
    train_paths: list[Path],
    validation_path: Path,
    test_path: Path,
    minimum_accuracy: float,
) -> dict:
    train = [
        example
        for train_path in train_paths
        for example in load_jsonl(train_path)
    ]
    validation = load_jsonl(validation_path)
    test = load_jsonl(test_path)
    model = LocalClassifier().fit(train)
    thresholds = [round(value / 100, 2) for value in range(50, 96, 5)]
    selected, sweep = choose_threshold(
        model, validation, thresholds, minimum_accuracy
    )
    return {
        "schema_version": 1,
        "environment": {
            "machine": platform.machine(),
            "processor": platform.processor(),
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
        "method": {
            "threshold_selected_on": str(validation_path),
            "holdout_opened_after_selection": str(test_path),
            "minimum_validation_accuracy_on_covered": minimum_accuracy,
            "selected_threshold": selected,
            "external_model_calls": 0,
        },
        "validation_sweep": sweep,
        "holdout": evaluate(
            Router(model, selected),
            test,
            latency_repeats=100,
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True, nargs="+")
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum-accuracy", type=float, default=0.95)
    args = parser.parse_args()
    report = run(
        args.train,
        args.validation,
        args.test,
        args.minimum_accuracy,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"method": report["method"], "holdout": report["holdout"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
