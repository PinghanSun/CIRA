# CIRA

**Composition-Informed Receiver Adaptation** for continual object detection in decentralized federated learning.

Each receiver chooses which local adapters to train and which peer adapters to use. Both searches draw from a shared archive of evaluated states. A separate audit decides whether the selected state replaces the deployed detector.

[Detector workflow](docs/workflow.md) · [Verification and ablations](docs/experiments.md) · [Default configuration](configs/detector_development.json)

## Start here

Use Python 3.12 from the repository root.

```sh
python -m pip install -e ".[yolo]"
python -m softcas.verify_releases
cira export --output runs/configs
```

The first check verifies the rule for retaining up to eight successful releases per receiver. The export writes the experiment plan, detector settings and configuration templates to a fresh local directory. Neither command trains a detector.

## Run a detector

1. Obtain the images and annotations from [Cityscapes and Foggy Cityscapes](https://www.cityscapes-dataset.com/downloads/), [ACDC](https://acdc.vision.ee.ethz.ch/) or [BDD100K](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst).
2. Follow the [data and initialization steps](docs/workflow.md#prepare-the-data-and-initialization) to register disjoint splits and prepare an eight-class checkpoint. Templates cover YOLOv8n, YOLO11n and YOLO26n.
3. [Bind and run a job](docs/workflow.md#select-and-bind-a-configuration) with the checkpoint, data, contacts and device limits. [Verify the saved predictions](docs/workflow.md#verify-held-out-detections) against the evaluation record.

Keep datasets, checkpoints, private configuration files, logs and per-image predictions outside version control. The repository ships source and reproducible experiment definitions. Detection accuracy requires a completed run with held-out predictions.

## Explore the implementation

| Question | Start with |
| --- | --- |
| How are candidates ranked and trained? | [Controller](softcas/controller.py) and [stage execution](softcas/engine.py) |
| Which checkpoints can be reused? | [Release rules](softcas/releases.py) and [tests](tests/test_release_window.py) |
| How are the contributions measured? | [Decision replay](softcas/decision_audit.py) and [fixed-parent comparisons](softcas/mechanism.py) |
| How are AP scores checked? | [Detection records](softcas/detection_evidence.py) and [COCO reference tests](tests/test_coco_reference.py) |

See the [configuration guide](docs/workflow.md#configuration-guide) for optional examples and [third-party notices](THIRD_PARTY_NOTICES.md) for dependencies.
