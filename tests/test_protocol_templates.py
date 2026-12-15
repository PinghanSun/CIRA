"""Regression checks for detector templates and protocol exports."""

import json
import unittest
from pathlib import Path

import tempfile
from softcas.config import load_config
from softcas.paper_protocol import export
from softcas.paper_protocol import build_matrix, native_config, settings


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
            for path in (CONFIGS / "paper").glob("E[345]_*.example.json"):
                self.assertEqual(
                    json.loads(path.read_bytes()),
                    json.loads((Path(tmp) / path.name).read_bytes()),
                )
            e3 = json.loads(
                (Path(tmp) / "E3_configuration_composition.example.json").read_bytes()
            )["diagnostic"]
            self.assertEqual(len(e3["configurations"]), 2)
            self.assertTrue(0 < e3["total_peer_mass"] < 1)

    def test_checked_in_templates_match_the_generator(self):
        paper = CONFIGS / "paper"
        self.assertEqual(json.loads((paper / "protocol.json").read_bytes()), settings())
        self.assertEqual(
            json.loads((paper / "matrix.json").read_bytes()), build_matrix()
        )
        for epochs in (50, 100, 200):
            for attempts in (8, 16, 32):
                with self.subTest(epochs=epochs, attempts=attempts):
                    path = paper / f"detector_{epochs}epochs_{attempts}attempts.json"
                    self.assertEqual(
                        json.loads(path.read_bytes()),
                        native_config(CONFIGS, epochs, attempts),
                    )
