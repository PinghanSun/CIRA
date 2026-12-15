"""Reproducible local verification and provenance capture; never edits sources."""

from __future__ import annotations
import hashlib
import json
import math
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
import torch
from softcas.cli import environment
from softcas.config import METHODS, ABLATIONS
from softcas.controller import Ridge
from softcas.state import State, Package, canonical
from softcas.tables import export_tables

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_suite(path):
    if not __debug__:
        raise RuntimeError("Run verification with Python assertions enabled")
    summaries = json.loads((path / "suite.json").read_bytes())
    variants = {(m, "none") for m in METHODS} | {("softcas", a) for a in ABLATIONS}
    assert len(summaries) == len(variants)
    assert {(s["method"], s["ablation"]) for s in summaries} == variants
    expected_stages = {}
    labels = {}
    for summary in summaries:
        variant = (summary["method"], summary["ablation"])
        labels[variant] = (summary["purpose"], summary["metric"])
        folder = path / "__".join(variant)
        assert json.loads((folder / "summary.json").read_bytes()) == summary
        clients = len(summary["source_serving"])
        stage_count = len(summary["endpoints"])
        assert clients > 0 and stage_count > 0
        assert summary["events"] == clients * stage_count
        for client in range(clients):
            for stage in range(1, stage_count + 1):
                expected_stages[
                    folder / f"client{client}" / f"stage{stage}" / "stage.json"
                ] = variant
    assert set(path.glob("*/client*/stage*/stage.json")) == expected_stages.keys()
    attempts, failures, stages, flags = 0, 0, 0, []
    for stage_file, variant in sorted(expected_stages.items()):
        directory = stage_file.parent
        info = json.loads(stage_file.read_bytes())
        purpose, metric = labels[variant]
        assert (info["purpose"], info["metric"]) == (purpose, metric)
        assert info["config"]["purpose"] == purpose
        assert info["runtime_identity"]["device"] == "cpu_fixture"
        if purpose.endswith("_INPUT_BEHAVIOR_CHECK"):
            assert info["execution"] == "cpu_float32_eager_batch2"
            assert metric == "fixture_quality_NOT_AP"
        else:
            # Earlier CPU fixtures used the same source name in both labels.
            source = purpose.removesuffix("_BEHAVIOR_ONLY")
            assert source and source != purpose and source.isupper()
            assert metric == f"{source.lower()}_quality_NOT_AP"
        stage = int(directory.name.removeprefix("stage"))
        if stage > 1:
            previous = directory.parent / f"stage{stage - 1}" / "stage.json"
            assert info["incumbent"] == json.loads(previous.read_bytes())["deployed"]
        config = info["config"]
        assert (config["method"], config["ablation"]) == variant
        rows = [
            json.loads(line)
            for line in (directory / "actions.jsonl").read_bytes().splitlines()
        ]
        assert len(rows) <= config["attempts"]
        assert info["actual"]["search"]["E"] <= 1 + len(rows)
        audit = info["audit"]
        assert audit["deployed"] == info["deployed"]
        assert audit["incumbent"] == info["incumbent"]
        if audit["released"]:
            assert audit["locked"] == info["champion"] == info["deployed"]
            assert audit["device_pass"] and audit["difference"] >= audit["threshold"]
            assert not any(info["violations"].values())
        else:
            assert info["deployed"] == info["incumbent"]
            assert not info["published"]
        assert (
            State.load(directory / "checkpoints" / (info["deployed"] + ".json")).hash
            == info["deployed"]
        )
        ridge = Ridge(len(config["features"]["fields"]), config["ridge_lambda"])
        for row in rows:
            assert len(row["features"]) == len(config["features"]["fields"])
            mu, s = ridge.predict(row["features"])
            assert math.isclose(mu, row["prediction"], abs_tol=1e-10, rel_tol=1e-8)
            assert math.isclose(s, row["coverage"], abs_tol=1e-10, rel_tol=1e-8)
            assert row["predictor_n_before"] == ridge.n
            retained = set(row["archive_after"])
            assert (
                len(retained) == len(row["archive_after"]) <= config["archive_capacity"]
            )
            assert {info["incumbent"], row["champion_after"]} <= retained
            if row["status"] == "failed":
                assert row["gain"] == 0 and row["child"] == row["parent"]
                assert row["score"] is None
                assert row["child_retained"] is None
                assert row["champion_before"] == row["champion_after"]
                failures += 1
            else:
                assert row["status"] == "complete" and math.isfinite(row["score"])
                assert row["child_retained"] == (row["child"] in retained)
                assert math.isclose(
                    row["gain"],
                    row["child_utility"] - row["parent_utility"],
                    abs_tol=1e-12,
                )
            ridge.update(row["features"], row["gain"])
            assert row["predictor_n_after"] == ridge.n
        events = [
            json.loads(line)
            for line in (directory / "ledger.jsonl").read_bytes().splitlines()
        ]
        for scope in ("search", "release"):
            for r in ("F", "E", "B", "W"):
                total = sum(e["cost"][r] for e in events if e["scope"] == scope)
                assert math.isclose(
                    total, info["actual"][scope][r], rel_tol=1e-12, abs_tol=1e-9
                )
        for package_file in list((directory / "packages").glob("*.json")) + list(
            (directory / "published").glob("*.json")
        ):
            package = Package.read(package_file.read_bytes())
            assert package.hash == package_file.stem == sha(package_file)
            if package_file.parent.name == "published":
                assert package.owner == directory.parent.name.removeprefix("client")
        flags.extend(
            info["violations"][scope]
            for scope in ("search", "release")
            if info["violations"][scope]
        )
        stages += 1
        attempts += len(rows)
    assert attempts == sum(s["attempts"] for s in summaries)
    return {
        "variants": len(variants),
        "client_stages": stages,
        "attempts": attempts,
        "observed_failures": failures,
        "ledger_reconciled": True,
        "ridge_replayed": True,
        "package_hashes_verified": True,
        "budget_violation_lists": flags,
        "suite_path": str(path),
    }


def provenance():
    files = [
        p
        for folder in ("softcas", "configs", "tests")
        for p in (ROOT / folder).rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    ]
    return {
        "implementation_sha256": {p.relative_to(ROOT).as_posix(): sha(p) for p in files}
    }


def main(argv=None):
    import argparse
    import re

    parser = argparse.ArgumentParser(
        description="Current CPU tests and optional explicit fixture replay; no training or historical report reuse"
    )
    parser.add_argument(
        "--output", required=True, help="A new or empty verification directory"
    )
    parser.add_argument(
        "--suite",
        help="CPU fixture suite to replay",
    )
    args = parser.parse_args(argv)
    if not __debug__:
        parser.error("Run verification with Python assertions enabled")
    output = Path(args.output).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(
            "Choose a new/empty verification output; old evidence is preserved"
        )
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    process = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    (output / "unit_tests.txt").write_text(
        process.stdout + process.stderr, encoding="utf-8"
    )
    if process.returncode:
        print(process.stderr)
        raise SystemExit(process.returncode)
    match = re.search(r"Ran (\d+) tests", process.stdout + process.stderr)
    if not match:
        raise RuntimeError("Missing current test count")
    summary = {
        "scope": "CPU_SOFTWARE_BEHAVIOR_NOT_DETECTOR_OR_DEVICE_RESULTS",
        "unit_tests": {"count": int(match[1]), "passed": True},
        "suite": check_suite(Path(args.suite)) if args.suite else None,
        "environment": environment(),
        "formal_detection_result": False,
        "historical_interface_reports_used": False,
        "provenance": provenance(),
    }
    (output / "verification.json").write_bytes(canonical(summary))
    print(
        json.dumps(
            {
                "unit_tests": summary["unit_tests"],
                "explicit_suite_checked": bool(args.suite),
                "formal_detection_result": False,
                "output": str(output),
            }
        )
    )


if __name__ == "__main__":
    main()
