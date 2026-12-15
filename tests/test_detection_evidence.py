"""Verify a recorded detector readout without running training or loading weights."""

from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
import torch

from softcas.coco_evaluation import coco_bbox_report
from softcas.detection_evidence import write_detections, verify_detections, FILENAME


class DetectionEvidenceTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / FILENAME
        self.split = SimpleNamespace(
            client="0",
            stage=1,
            role="T",
            domain="fog",
            identity="b" * 64,
            records=[{"image_sha256": "c" * 64}],
        )
        self.pred = [torch.tensor([[1, 1, 5, 5, 0.8, 0]])]
        self.gt = [
            dict(
                boxes=torch.tensor([[0, 1, 1, 5, 5]]),
                iscrowd=torch.tensor([0]),
                ignore=torch.tensor([0]),
            )
        ]
        self.report = coco_bbox_report(self.pred, self.gt, ["person"])
        evidence = write_detections(
            self.path, "a" * 64, self.split, ["person"], self.pred, self.gt, self.report
        )
        self.row = dict(
            deployed="a" * 64,
            test_manifest=self.split.identity,
            client="0",
            stage=1,
            domain="fog",
            detections=evidence,
            metric="AP50:95",
            score=self.report["AP50_95"],
        )

    def test_saved_test_evidence_and_exact_binding(self):
        result = verify_detections(self.path, [self.row])
        self.assertTrue(result["verified"])
        self.assertAlmostEqual(result["AP50_95"], 1)
        for field, value in [
            ("score", 0),
            ("client", "1"),
            ("stage", 2),
            ("domain", "snow"),
            ("deployed", "x"),
            ("test_manifest", "other"),
            ("metric", "AP50"),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify_detections(self.path, [{**self.row, field: value}])

    def test_modified_or_duplicated_evidence_is_rejected(self):
        with self.assertRaises(ValueError):
            verify_detections(self.path, [self.row, self.row])
        self.path.write_bytes(self.path.read_bytes() + b" ")
        with self.assertRaises(ValueError):
            verify_detections(self.path, [self.row])

    def test_only_complete_test_splits(self):
        for changes in (
            dict(role="V"),
            dict(role="A"),
            dict(role="D"),
            dict(records=[]),
        ):
            split = SimpleNamespace(**{**vars(self.split), **changes})
            with self.assertRaises(ValueError):
                write_detections(
                    self.path,
                    "a" * 64,
                    split,
                    ["person"],
                    self.pred,
                    self.gt,
                    self.report,
                )
