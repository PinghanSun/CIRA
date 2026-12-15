# CIRA

Composition-Informed Receiver Adaptation for continual object detection in decentralized federated learning.

## Installation

Use Python 3.12 in the repository root.

```sh
python -m pip install -e ".[yolo]"
cira export --output runs/configs
```

[Train a detector](docs/workflow.md#prepare-the-data-and-initialization) · [Verify predictions](docs/workflow.md#verify-held-out-detections) · [Run ablations](docs/experiments.md) · [Source code](softcas/)
