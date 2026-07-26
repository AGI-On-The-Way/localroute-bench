#!/usr/bin/env python3
"""Capture reproducible Ollama storage and loaded-memory evidence."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlopen


def read_json(url: str, timeout: float) -> dict:
    parsed = urlparse(url)
    if parsed.scheme != "http" or parsed.hostname != "127.0.0.1":
        raise ValueError("only a loopback Ollama endpoint is allowed")
    with urlopen(url, timeout=timeout) as response:
        return json.loads(response.read().decode())


def allocated_bytes(path: Path) -> int:
    """Return allocated bytes without following symlinks outside the model store."""
    total = 0
    for item in path.rglob("*"):
        if item.is_symlink() or not item.is_file():
            continue
        total += item.stat().st_blocks * 512
    return total


def run(base_url: str, model_store: Path, timeout: float) -> dict:
    tags = read_json(f"{base_url}/api/tags", timeout).get("models", [])
    running = read_json(f"{base_url}/api/ps", timeout).get("models", [])
    return {
        "schema_version": 1,
        "environment": {
            "machine": platform.machine(),
            "platform": platform.platform(),
        },
        "ollama": {
            "base_url": base_url,
            "model_store": str(model_store.resolve()),
            "model_store_allocated_bytes": allocated_bytes(model_store),
            "installed_models": [
                {
                    "name": model["name"],
                    "digest": model["digest"],
                    "payload_bytes": model["size"],
                    "parameter_size": model.get("details", {}).get("parameter_size"),
                    "quantization_level": model.get("details", {}).get(
                        "quantization_level"
                    ),
                }
                for model in tags
            ],
            "loaded_models": [
                {
                    "name": model["name"],
                    "digest": model["digest"],
                    "resident_bytes": model["size"],
                    "vram_bytes": model["size_vram"],
                    "context_length": model["context_length"],
                    "parameter_size": model.get("details", {}).get("parameter_size"),
                    "quantization_level": model.get("details", {}).get(
                        "quantization_level"
                    ),
                }
                for model in running
            ],
        },
        "measurement_note": (
            "resident_bytes and vram_bytes are Ollama /api/ps measurements after "
            "warming each model; payload_bytes comes from /api/tags."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:11435")
    parser.add_argument("--model-store", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=10)
    args = parser.parse_args()
    report = run(args.base_url.rstrip("/"), args.model_store, args.timeout)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
