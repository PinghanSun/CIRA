"""Test the detector output writer."""

import hashlib
import json

from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
import torch

from softcas.coco_evaluation import coco_bbox_report
from softcas.detection_evidence import write_detections, FILENAME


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
        self.output = write_detections(
            self.path, "a" * 64, self.split, ["person"], self.pred, self.gt, self.report
        )

    def test_writer_preserves_boxes_and_image_identity(self):
        payload = json.loads(self.path.read_bytes())
        self.assertEqual(payload["predictions"], [v.tolist() for v in self.pred])
        self.assertEqual(payload["image_sha256"], ["c" * 64])
        self.assertEqual(payload["role"], "T")
        self.assertEqual(
            self.output["sha256"], hashlib.sha256(self.path.read_bytes()).hexdigest()
        )

    def test_image_count_must_match(self):
        with self.assertRaises(ValueError):
            write_detections(
                self.path, "a" * 64, self.split, ["person"], [], self.gt, self.report
            )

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
