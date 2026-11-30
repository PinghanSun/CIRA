# CIRA

## Example

The CPU example uses seeded random tensors. Use Python 3.12 and an empty output directory.

```sh
python -m pip install -e ".[yolo,plots]"
python -m softcas.cli suite --clients 2 --stages 2 --output runs/example
```

## Verification

```sh
python verify.py --suite runs/example --output runs/check
```

[Finite-state archive check](tests/test_archive_model.py) · [Numerical studies](docs/experiments.md) · [Detector runs](docs/workflow.md)

## Datasets

[ACDC](https://acdc.vision.ee.ethz.ch/) · [Cityscapes and Foggy Cityscapes](https://www.cityscapes-dataset.com/downloads/) (ControlledFog) · [BDD100K](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst)

The [detector example](examples/verify_detector_ports.py) reads local images and boxes from a manifest.
