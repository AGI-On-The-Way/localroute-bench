#!/usr/bin/env python3
"""Benchmark rule → compact model → Ollama fallback on the frozen holdout."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

from localroute import LocalClassifier, Router, load_jsonl
from ollama_adapter import OllamaAdapter


def run(
    train_paths: list[Path],
    test_path: Path,
    model_name: str,
    endpoint: str,
    threshold: float,
) -> dict:
    train = [
        example
        for train_path in train_paths
        for example in load_jsonl(train_path)
    ]
    test = load_jsonl(test_path)
    router = Router(LocalClassifier().fit(train), threshold)
    ollama = OllamaAdapter(model_name, endpoint=endpoint, timeout=120)
    route_counts = {"rule": 0, "compact_model": 0, "ollama": 0}
    correct = 0
    latencies = []
    prompt_tokens = 0
    output_tokens = 0
    rows = []
    for example in test:
        started = time.perf_counter_ns()
        first = router.predict(example["text"])
        if first.label is None:
            fallback = ollama.classify(
                example["text"],
                sorted(router.model.label_docs),
                {
                    "search": "locate, retrieve, research, or identify information",
                    "summarize": "compress supplied content into a shorter account",
                    "delete": "remove, discard, purge, unlink, or destroy an artifact",
                },
            )
            predicted = fallback["label"]
            confidence = fallback["confidence"]
            route = "ollama"
            prompt_tokens += fallback["prompt_tokens"]
            output_tokens += fallback["output_tokens"]
        else:
            predicted = first.label
            confidence = first.confidence
            route = "rule" if first.route == "rule" else "compact_model"
        elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000
        latencies.append(elapsed_ms)
        route_counts[route] += 1
        correct += predicted == example["label"]
        rows.append(
            {
                "expected": example["label"],
                "predicted": predicted,
                "route": route,
                "confidence": round(confidence, 6),
                "latency_ms": round(elapsed_ms, 3),
            }
        )
    ordered = sorted(latencies)
    p95 = ordered[int((len(ordered) - 1) * 0.95)]
    return {
        "schema_version": 1,
        "environment": {
            "machine": platform.machine(),
            "processor": platform.processor(),
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
        "model": {
            "name": model_name,
            "endpoint": endpoint,
            "license": "Apache-2.0",
        },
        "parameters": {"compact_model_threshold": threshold},
        "metrics": {
            "examples": len(test),
            "accuracy": correct / len(test),
            "latency_ms_p50": statistics.median(latencies),
            "latency_ms_p95": p95,
            "route_counts": route_counts,
            "local_prompt_tokens": prompt_tokens,
            "local_output_tokens": output_tokens,
            "external_tokens": 0,
        },
        "results": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True, nargs="+")
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--model", default="qwen3:0.6b")
    parser.add_argument(
        "--endpoint", default="http://127.0.0.1:11435/api/generate"
    )
    parser.add_argument("--threshold", type=float, default=0.6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(
        args.train, args.test, args.model, args.endpoint, args.threshold
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["metrics"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
