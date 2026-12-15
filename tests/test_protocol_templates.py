"""Regression checks for detector templates and protocol exports."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from softcas.config import load_config
from softcas.paper_protocol import build_matrix, export, native_config, settings


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


class DetectorTemplateTests(unittest.TestCase):
    def test_default_is_stage_based_and_archived_budgets_are_explicit(self):
        current = load_config(CONFIGS / "native_epochs.json")
        self.assertIsNone(current["round_budget"])
        self.assertEqual(current["proposal_protocol"], "native_epochs")
        self.assertEqual(current["fitting"]["stage_epochs"], 100)
        self.assertEqual(current["attempts"], 16)
        for rounds in (300, 500, 1000):
            with self.subTest(rounds=rounds):
                archived = load_config(
                    CONFIGS / f"archived_{rounds // 2}epochs_64attempts.json"
                )
                self.assertEqual(archived["round_budget"]["per_client"], rounds)
                self.assertEqual(archived["fitting"]["stage_epochs"], rounds // 2)
                self.assertEqual(archived["attempts"], 64)
                self.assertEqual(archived["fitting"]["local_epochs"], 32)
                self.assertEqual(archived["fitting"]["receiving_epochs"], 16)

    def test_published_detector_and_intervention_names(self):
        self.assertEqual(
            load_config(CONFIGS / "detector_development.json"),
            load_config(CONFIGS / "native_epochs.json"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            export(tmp, CONFIGS)
            root = Path(tmp)
            expected = {
                "E3_configuration_composition": "configuration_composition",
                "E4_receiving_weights": "receiving",
                "E5_parameter_inheritance": "continuation",
            }
            for name, kind in expected.items():
                spec = json.loads((root / f"{name}.example.json").read_bytes())
                self.assertEqual(spec["kind"], kind)
                for field in ("config", "detector_config"):
                    self.assertTrue((CONFIGS.parent / spec[field]).is_file())
            e3 = json.loads(
                (root / "E3_configuration_composition.example.json").read_bytes()
            )["diagnostic"]
            self.assertEqual(len(e3["configurations"]), 2)
            self.assertTrue(0 < e3["total_peer_mass"] < 1)

    def test_optional_templates_export_separately_without_overwrite(self):
        counts = {"data": 5, "devices": 7, "baselines": 4, "studies": 10}
        with tempfile.TemporaryDirectory() as tmp:
            for group, count in counts.items():
                root = Path(tmp) / group
                result = export(root, CONFIGS, group=group)
                self.assertEqual(result["files"], count)
                files = {p.name: json.loads(p.read_bytes()) for p in root.iterdir()}
                catalog = CONFIGS / "templates" / f"{group}.json"
                self.assertEqual(files, json.loads(catalog.read_bytes()))
                with self.assertRaises(FileExistsError):
                    export(root, CONFIGS, group=group)
            with self.assertRaises(ValueError):
                export(tmp, CONFIGS, group="../private")

    def test_release_export_digests(self):
        expected = json.loads(
            Path(__file__).with_name("protocol_sha256.json").read_bytes()
        )
        with tempfile.TemporaryDirectory() as tmp:
            export(tmp, CONFIGS)
            self.assertEqual(
                {
                    f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                    for f in Path(tmp).iterdir()
                },
                expected,
            )

    def test_local_export_covers_protocol_and_budget_grid(self):
        with tempfile.TemporaryDirectory() as tmp:
            export(tmp, CONFIGS)
            paper = Path(tmp)
            self.assertEqual(
                json.loads((paper / "protocol.json").read_bytes()), settings()
            )
            self.assertEqual(
                json.loads((paper / "matrix.json").read_bytes()), build_matrix()
            )
            for epochs in (50, 100, 200):
                for attempts in (8, 16, 32):
                    with self.subTest(epochs=epochs, attempts=attempts):
                        path = (
                            paper / f"detector_{epochs}epochs_{attempts}attempts.json"
                        )
                        self.assertEqual(
                            json.loads(path.read_bytes()),
                            native_config(CONFIGS, epochs, attempts),
                        )
