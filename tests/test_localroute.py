import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("localroute", ROOT / "src/localroute.py")
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)
ADAPTER_SPEC = importlib.util.spec_from_file_location(
    "ollama_adapter", ROOT / "src/ollama_adapter.py"
)
ADAPTER = importlib.util.module_from_spec(ADAPTER_SPEC)
assert ADAPTER_SPEC and ADAPTER_SPEC.loader
sys.modules[ADAPTER_SPEC.name] = ADAPTER
ADAPTER_SPEC.loader.exec_module(ADAPTER)
PROBE_SPEC = importlib.util.spec_from_file_location(
    "runtime_probe", ROOT / "src/runtime_probe.py"
)
PROBE = importlib.util.module_from_spec(PROBE_SPEC)
assert PROBE_SPEC and PROBE_SPEC.loader
sys.modules[PROBE_SPEC.name] = PROBE
PROBE_SPEC.loader.exec_module(PROBE)
PUBLICATION_SPEC = importlib.util.spec_from_file_location(
    "publication_audit", ROOT / "src/publication_audit.py"
)
PUBLICATION = importlib.util.module_from_spec(PUBLICATION_SPEC)
assert PUBLICATION_SPEC and PUBLICATION_SPEC.loader
sys.modules[PUBLICATION_SPEC.name] = PUBLICATION
PUBLICATION_SPEC.loader.exec_module(PUBLICATION)
EXPERIMENT_SPEC = importlib.util.spec_from_file_location(
    "experiment", ROOT / "src/experiment.py"
)
EXPERIMENT = importlib.util.module_from_spec(EXPERIMENT_SPEC)
assert EXPERIMENT_SPEC and EXPERIMENT_SPEC.loader
sys.modules[EXPERIMENT_SPEC.name] = EXPERIMENT
EXPERIMENT_SPEC.loader.exec_module(EXPERIMENT)


class LocalRouteTest(unittest.TestCase):
    def setUp(self):
        self.model = MODULE.LocalClassifier().fit(
            MODULE.load_jsonl(ROOT / "data/train.jsonl")
        )

    def test_rule_route_is_exact_and_auditable(self):
        prediction = MODULE.Router(self.model).predict("delete the temporary file")
        self.assertEqual(prediction.label, "delete")
        self.assertEqual(prediction.route, "rule")
        self.assertEqual(prediction.confidence, 1)

    def test_uncertain_input_abstains_fail_closed(self):
        prediction = MODULE.Router(self.model, 0.99).predict(
            "please handle this ambiguous thing"
        )
        self.assertIsNone(prediction.label)
        self.assertEqual(prediction.route, "abstain")

    def test_classifier_returns_normalized_probabilities(self):
        probabilities = self.model.probabilities("condense these findings")
        self.assertAlmostEqual(sum(probabilities.values()), 1)
        self.assertEqual(max(probabilities, key=probabilities.get), "summarize")

    def test_invalid_training_data_fails_closed(self):
        with self.assertRaises(ValueError):
            MODULE.LocalClassifier().fit([{"text": "only", "label": "one"}])

    def test_ollama_adapter_accepts_only_loopback_and_allowed_label(self):
        def transport(request, timeout):
            self.assertEqual(request.full_url, "http://127.0.0.1:11434/api/generate")
            self.assertEqual(timeout, 5)
            return json.dumps(
                {
                    "response": json.dumps(
                        {"label": "search", "confidence": 0.9}
                    ),
                    "done": True,
                }
            ).encode()

        adapter = ADAPTER.OllamaAdapter("tiny", timeout=5, transport=transport)
        self.assertEqual(
            adapter.classify("locate evidence", ["search", "summarize"]),
            {
                "label": "search",
                "confidence": 0.9,
                "prompt_tokens": 0,
                "output_tokens": 0,
                "total_duration_ns": 0,
            },
        )
        with self.assertRaises(ValueError):
            ADAPTER.OllamaAdapter("tiny", endpoint="https://remote.example/api")
        with self.assertRaises(ValueError):
            adapter.classify(
                "locate evidence",
                ["search"],
                {"not_allowed": "bad definition"},
            )

    def test_ollama_adapter_rejects_invalid_model_output(self):
        def transport(_request, _timeout):
            return json.dumps(
                {
                    "response": json.dumps(
                        {"label": "invented", "confidence": 1}
                    ),
                    "done": True,
                }
            ).encode()

        adapter = ADAPTER.OllamaAdapter("tiny", transport=transport)
        with self.assertRaises(ValueError):
            adapter.classify("anything", ["search", "summarize"])

    def test_runtime_probe_rejects_non_loopback_and_counts_model_store(self):
        with self.assertRaises(ValueError):
            PROBE.read_json("https://remote.example/api/ps", 1)
        with tempfile.TemporaryDirectory() as directory:
            payload = Path(directory) / "blob"
            payload.write_bytes(b"x" * 4097)
            allocated = PROBE.allocated_bytes(Path(directory))
            self.assertGreaterEqual(allocated, payload.stat().st_size)

    def test_publication_audit_detects_private_material(self):
        self.assertIn(
            "absolute_user_path",
            PUBLICATION.scan_text("/" + "Users/example/private/file.txt"),
        )
        self.assertIn(
            "excluded_project",
            PUBLICATION.scan_text("workspaces/ai-audit/products/" + "tax"),
        )
        self.assertTrue(PUBLICATION.run()["passed"])

    def test_strict_publication_audit_requires_license(self):
        with tempfile.TemporaryDirectory() as directory:
            release_root = Path(directory) / "release"
            shutil.copytree(
                ROOT,
                release_root,
                ignore=shutil.ignore_patterns(
                    "LICENSE",
                    "artifacts",
                    "models",
                    "__pycache__",
                    "*.pyc",
                ),
            )
            report = PUBLICATION.run(
                require_license=True,
                root=release_root,
            )
            self.assertFalse(report["passed"])
            self.assertIn(
                {"path": "LICENSE", "issue": "missing_license"},
                report["findings"],
            )

    def test_final_experiment_records_measured_latency(self):
        report = EXPERIMENT.run(
            [ROOT / "data/train.jsonl", ROOT / "data/holdout.jsonl"],
            ROOT / "data/confirmatory.jsonl",
            ROOT / "data/final_holdout.jsonl",
            0.95,
        )
        holdout = report["holdout"]
        self.assertGreater(holdout["latency_samples"], 0)
        self.assertGreater(holdout["latency_ms_p50"], 0)
        self.assertGreaterEqual(
            holdout["latency_ms_p95"],
            holdout["latency_ms_p50"],
        )


if __name__ == "__main__":
    unittest.main()
