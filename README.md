# CIRA

| Code | Purpose |
| --- | --- |
| [`softcas/paper_cli.py`](softcas/paper_cli.py) | Prepares datasets and launches detector training jobs. |
| [`softcas/model.py`](softcas/model.py) | Combines local and peer adapters. |
| [`softcas/proposals.py`](softcas/proposals.py) and [`controller.py`](softcas/controller.py) | Propose and rank candidate adapter configurations. |
| [`softcas/engine.py`](softcas/engine.py) and [`releases.py`](softcas/releases.py) | Run each training stage and track checkpoints for reuse. |
| [`softcas/production.py`](softcas/production.py) | Coordinates device execution and inference. |
| [`softcas/coco_evaluation.py`](softcas/coco_evaluation.py) | Computes COCO bounding-box average precision. |
| [`softcas/baselines/`](softcas/baselines/) | Implements comparison methods. |
| [`configs/`](configs/) | Detector, training and device settings. |
| [`tests/`](tests/) | Unit and integration tests. |
| [`docs/`](docs/) | Training and evaluation guides. |
