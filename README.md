# CIRA

Composition-Informed Receiver Adaptation for continual object detection in decentralized federated learning.

## Installation

Use Python 3.12 from the repository root.

```sh
python -m pip install -e ".[yolo]"
cira export --output runs/configs
```

## Training and evaluation

1. [Prepare images, annotations and an initial checkpoint](docs/workflow.md#prepare-the-data-and-initialization) for ACDC, Foggy Cityscapes or BDD100K.
2. [Bind the data and detector settings](docs/workflow.md#select-and-bind-a-configuration), then [run the training job](docs/workflow.md#run-a-bound-job).
3. [Recompute AP from held-out detections](docs/workflow.md#verify-held-out-detections).

See [release checks and ablations](docs/experiments.md) for the verification procedures. Keep datasets, checkpoints, credentials and per-image detections outside the repository.
