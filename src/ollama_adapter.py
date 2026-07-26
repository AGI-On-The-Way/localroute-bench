"""Fail-closed HTTP adapter for an already-running local Ollama model."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any
from urllib.request import Request, urlopen


Transport = Callable[[Request, float], bytes]


def default_transport(request: Request, timeout: float) -> bytes:
    with urlopen(request, timeout=timeout) as response:
        return response.read()


class OllamaAdapter:
    def __init__(
        self,
        model: str,
        endpoint: str = "http://127.0.0.1:11434/api/generate",
        timeout: float = 30,
        transport: Transport = default_transport,
    ) -> None:
        if not model.strip():
            raise ValueError("model is required")
        if not endpoint.startswith("http://127.0.0.1:"):
            raise ValueError("only a loopback Ollama endpoint is allowed")
        self.model = model
        self.endpoint = endpoint
        self.timeout = timeout
        self.transport = transport

    def classify(
        self,
        text: str,
        labels: list[str],
        label_descriptions: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        if not labels or any(not label.strip() for label in labels):
            raise ValueError("non-empty labels are required")
        descriptions = label_descriptions or {}
        unknown_descriptions = set(descriptions) - set(labels)
        if unknown_descriptions:
            raise ValueError(
                f"descriptions contain unknown labels: {sorted(unknown_descriptions)}"
            )
        definitions = "; ".join(
            f"{label} = {descriptions.get(label, label)}" for label in labels
        )
        prompt = (
            "Classify the user text into exactly one allowed label. "
            "Use the user's requested action, not incidental words. "
            "Return JSON only with keys label and confidence. "
            f"Label definitions: {definitions}. "
            f"Allowed labels: {json.dumps(labels)}. User text: {json.dumps(text)}"
        )
        payload = json.dumps(
            {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "think": False,
                "format": {
                    "type": "object",
                    "properties": {
                        "label": {"type": "string", "enum": labels},
                        "confidence": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": 1,
                        },
                    },
                    "required": ["label", "confidence"],
                },
                "options": {"temperature": 0, "num_predict": 80},
            }
        ).encode()
        request = Request(
            self.endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        raw = json.loads(self.transport(request, self.timeout).decode())
        parsed = json.loads(raw.get("response", ""))
        label = parsed.get("label")
        confidence = parsed.get("confidence")
        if label not in labels:
            raise ValueError(f"model returned disallowed label: {label!r}")
        if not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
            raise ValueError("model returned invalid confidence")
        if raw.get("done") is not True:
            raise ValueError("model response was incomplete")
        return {
            "label": label,
            "confidence": float(confidence),
            "prompt_tokens": int(raw.get("prompt_eval_count", 0)),
            "output_tokens": int(raw.get("eval_count", 0)),
            "total_duration_ns": int(raw.get("total_duration", 0)),
        }
