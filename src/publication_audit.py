#!/usr/bin/env python3
"""Fail closed when the proposed public package contains private material."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PUBLIC_FILES = [
    Path(".gitignore"),
    Path("README.md"),
    Path("BENCHMARK.md"),
    Path("WORKLOG.md"),
    Path("submission/PROJECT_DESCRIPTION.md"),
    Path("submission/REPRODUCIBILITY.md"),
    Path("submission/PREEXISTING_DISCLOSURE.md"),
]
PUBLIC_DIRECTORIES = [Path("src"), Path("data"), Path("tests")]
PUBLIC_TEXT_SUFFIXES = {".py", ".json", ".jsonl", ".md", ".txt"}
BANNED = {
    "absolute_user_path": re.compile("/" + r"Users/[^/\s]+/"),
    "excluded_project": re.compile(
        r"(?:workspaces/" + r"valuation|workspaces/ai-audit/products/" + r"tax)",
        re.I,
    ),
    "email_address": re.compile(
        r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I
    ),
    "credential_assignment": re.compile(
        r"\b(?:api[_-]?key|password|secret|access[_-]?token)"
        r"\s*[:=]\s*[\"']?[^\s\"']+",
        re.I,
    ),
    "private_key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
}


def candidate_files(root: Path = ROOT) -> list[Path]:
    files = [root / path for path in PUBLIC_FILES]
    license_path = root / "LICENSE"
    if license_path.exists():
        files.append(license_path)
    for relative_directory in PUBLIC_DIRECTORIES:
        directory = root / relative_directory
        files.extend(
            path
            for path in directory.rglob("*")
            if path.is_file() and path.suffix in PUBLIC_TEXT_SUFFIXES
        )
    return sorted(set(files))


def scan_text(text: str) -> list[str]:
    return [name for name, pattern in BANNED.items() if pattern.search(text)]


def run(*, require_license: bool = False, root: Path = ROOT) -> dict:
    findings = []
    license_path = root / "LICENSE"
    if require_license and not license_path.exists():
        findings.append({"path": "LICENSE", "issue": "missing_license"})
    elif license_path.exists():
        license_text = license_path.read_text(encoding="utf-8")
        if "Apache License" not in license_text and "MIT License" not in license_text:
            findings.append({"path": "LICENSE", "issue": "unsupported_license"})
    for path in candidate_files(root):
        text = path.read_text(encoding="utf-8")
        for issue in scan_text(text):
            findings.append({"path": str(path.relative_to(root)), "issue": issue})
    return {
        "schema_version": 1,
        "require_license": require_license,
        "passed": not findings,
        "files_scanned": len(candidate_files(root)),
        "findings": findings,
        "note": (
            "This deterministic scan is necessary but not sufficient; a human "
            "must still review the exact public tree before release."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-license", action="store_true")
    args = parser.parse_args()
    report = run(require_license=args.require_license)
    output = ROOT / "artifacts/publication-audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
