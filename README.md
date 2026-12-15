# CIRA

Composition-Informed Receiver Adaptation for continual object detection in decentralized federated learning.

A receiver can change its local adapter configuration or the peer adapters it uses. Both operations start from evaluated states in a shared archive. The controller allocates fitting and evaluation resources, then sends one selected state to a separate release audit.

## Detector experiments

Install the package from this checkout with Python 3.12.

```sh
python -m pip install -e ".[yolo,plots]"
cira --help
cira-runtime --help
```

Use `cira` for data preparation, training plans, execution and independent evaluation checks. Use `cira-runtime` for device jobs and interventions. The existing Python imports and saved method identifiers remain compatible.

## Choose a workflow

| Goal | Start here | Output |
| --- | --- | --- |
| Check the software on CPU | [Quick check](#quick-check) | Test records from seeded random tensors |
| Plan and run detectors | [Detector workflow](docs/workflow.md) | Job plans, followed by detector records when bound jobs run |
| Verify release and search decisions | [Verification](docs/experiments.md) | Invariant checks, decision replays and matched detector comparisons |

Only completed detector jobs with held-out predictions support detection accuracy claims. Device measurements require logs from the device.

## Quick check

Use Python 3.12 and fresh output directories.

```sh
cira-check suite --clients 2 --stages 2 --output runs/example
python verify.py --suite runs/example --output runs/check
```

After a detector job, [verify the saved predictions](docs/workflow.md#verify-held-out-detections) with `cira verify-detections`.

The [archive tests](tests/test_archive_model.py) check state retention. The [detector example](examples/verify_detector_ports.py) reads local images and boxes from a manifest.

## Detector configuration

The [default development template](configs/detector_development.json) allows 100 fitting epochs across candidates and 16 attempts per client and stage. Configuration and membership updates use blocks of up to 8 and 4 epochs. Use the [detector workflow](docs/workflow.md) to bind data, checkpoints, contact traces and resource limits.

```sh
cira export --output runs/configs
cira matrix --receiver-study pilot --output runs/receiver/pilot.json
```

These commands export templates and a development plan. Training starts only when a bound job runs.

## Datasets

[ACDC](https://acdc.vision.ee.ethz.ch/) · [Cityscapes and Foggy Cityscapes](https://www.cityscapes-dataset.com/downloads/) (ControlledFog) · [BDD100K](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst)
