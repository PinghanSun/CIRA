"""One CPU detector-head update on random image tensors."""

import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from softcas.initialization import run_yolo_initialization
from softcas.paper_protocol import LABELS


class NativeInitializationInterfaceTest(unittest.TestCase):
    def test_ema_pseudo_box_pipeline_saves_reloadable_eight_class_checkpoint(self):
        from ultralytics import YOLO

        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            paths = {}
            for name, role, n in [
                ("L", "SOURCE", 2),
                ("V", "SOURCE_VAL", 1),
                ("U", "U", 2),
            ]:
                rows = []
                for i in range(n):
                    p = root / f"{name}{i}.png"
                    Image.fromarray(
                        np.full(
                            (64, 64, 3), 40 * (1 + "LVU".index(name)) + i * 10, np.uint8
                        )
                    ).save(p)
                    import hashlib

                    rows.append(
                        {
                            "image": str(p),
                            "image_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                            "scene_id": f"{name}{i}",
                            "role": role,
                            "domain": "clear" if name != "U" else "fog",
                            "boxes": [[0, 0.5, 0.5, 0.4, 0.4]] if name != "U" else [],
                        }
                    )
                dest = root / (name + ".json")
                dest.write_text(json.dumps({"labels": LABELS, "records": rows}))
                paths[name] = str(dest)
            result = run_yolo_initialization(
                {
                    "condition": "C2",
                    "detector": "YOLOv8n",
                    "seed": 1001,
                    "device": "cpu",
                    "image_size": 64,
                    "batch_size": 2,
                    "allow_random_initialization": True,
                    "labeled_manifest": paths["L"],
                    "validation_manifest": paths["V"],
                    "unlabeled_manifest": paths["U"],
                    "output": str(root / "run"),
                    "recipe": {
                        "updates": 1,
                        "validation_interval": 1,
                        "lr": 1e-4,
                        "teacher_momentum": 0.9,
                        "pseudo_confidence": 0.001,
                        "unlabeled_weight": 0.1,
                    },
                }
            )
            self.assertIsNone(result["initial_checkpoint_sha256"])
            self.assertEqual(result["actual_optimizer_updates"], 1)
            self.assertEqual(result["U_image_reads"], 2)
            model = YOLO(result["checkpoint"]).model
            self.assertEqual(tuple(model.names.values()), LABELS)
            self.assertIsNone(getattr(model, "criterion", None))
            # Exercise an older file carrying a device-specific loss object.
            from softcas.backend import YoloBackend
            from softcas.detector_baselines import new_detector

            model.criterion = {"stale_projection": torch.ones(2)}
            legacy = root / "old_head.pt"
            torch.save({"model": model}, legacy)
            backend = YoloBackend(
                legacy, [4, 6, 9, 15, 18, 21], LABELS, "letterbox", 64
            )
            self.assertIsNone(backend.base.criterion)
            self.assertIsNone(
                new_detector("YOLOv8n", "cpu", checkpoint=legacy).criterion
            )
            self.assertTrue((root / "run" / "teacher.pt").is_file())
            from ultralytics.nn.tasks import DetectionModel

            source = DetectionModel("yolov8n.yaml", nc=80, verbose=False)
            source_path = root / "eighty_class_software_fixture.pt"
            torch.save({"model": source}, source_path)
            c1 = run_yolo_initialization(
                {
                    "condition": "C1",
                    "detector": "YOLOv8n",
                    "seed": 1001,
                    "device": "cpu",
                    "initial_checkpoint": str(source_path),
                    "initial_checkpoint_type": "coco_compatible",
                    "image_size": 64,
                    "batch_size": 2,
                    "labeled_manifest": paths["L"],
                    "validation_manifest": paths["V"],
                    "output": str(root / "c1"),
                    "recipe": {
                        "updates": 1,
                        "validation_interval": 1,
                        "lr": 1e-4,
                        "unlabeled_weight": None,
                    },
                }
            )
            self.assertGreater(c1["COCO_transferred_elements"], 0)
            self.assertEqual(c1["U_image_reads"], 0)
            self.assertEqual(
                c1["initial_checkpoint_sha256"],
                hashlib.sha256(source_path.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                c1["checkpoint_sha256"],
                hashlib.sha256(Path(c1["checkpoint"]).read_bytes()).hexdigest(),
            )
            self.assertNotEqual(
                c1["initial_checkpoint_sha256"], c1["checkpoint_sha256"]
            )

    def test_split_leakage_with_renamed_scene(self):
        from softcas.initialization import check_preparation_splits

        for field in ("base_id", "allocation_group", "image_sha256", "scene_id"):
            a = dict(
                base_id="a", scene_id="x", allocation_group="g1", image_sha256="first"
            )
            b = dict(
                base_id="b", scene_id="y", allocation_group="g2", image_sha256="second"
            )
            b[field] = a[field]
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                check_preparation_splits({"records": [a]}, {"records": [b]})


if __name__ == "__main__":
    unittest.main()
