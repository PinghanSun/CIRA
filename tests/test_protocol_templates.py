"""Regression checks for detector templates and numerical companion catalogs."""

import json
import unittest
from pathlib import Path

from analysis.recompute import response_series
from softcas.config import load_config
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
                archived = load_config(CONFIGS / f"native_rounds_{rounds}.json")
                self.assertEqual(archived["round_budget"]["per_client"], rounds)
                self.assertEqual(archived["fitting"]["stage_epochs"], rounds // 2)
                self.assertEqual(archived["attempts"], 64)
                self.assertEqual(archived["fitting"]["local_epochs"], 32)
                self.assertEqual(archived["fitting"]["receiving_epochs"], 16)

    def test_checked_in_templates_match_the_generator(self):
        paper = CONFIGS / "paper"
        self.assertEqual(json.loads((paper / "protocol.json").read_bytes()), settings())
        self.assertEqual(
            json.loads((paper / "matrix.json").read_bytes()), build_matrix()
        )
        for epochs in (50, 100, 200):
            for attempts in (8, 16, 32):
                with self.subTest(epochs=epochs, attempts=attempts):
                    path = paper / f"native_E{epochs}_M{attempts}.json"
                    self.assertEqual(
                        json.loads(path.read_bytes()),
                        native_config(CONFIGS, epochs, attempts),
                    )


class NumericalCatalogTests(unittest.TestCase):
    tables = [
        "endpoints",
        "ledger",
        "label_attribution",
        "domain_scores",
        "client_stage_scores",
        "search_replay",
        "strict_preset_pairs",
    ]

    def test_series_uses_original_identifier_and_ignores_other_tables(self):
        files = [f"archived_model_{name}.csv" for name in self.tables]
        self.assertEqual(
            response_series(files + ["other_endpoints.csv"]), "archived_model"
        )

    def test_refuse_missing_ambiguous_and_mixed_series(self):
        files = [f"model_{name}.csv" for name in self.tables]
        for rows in (
            [],
            files + ["second_strict_preset_pairs.csv"],
            files[1:] + ["other_endpoints.csv"],
        ):
            with self.subTest(files=rows), self.assertRaises(ValueError):
                response_series(rows)
