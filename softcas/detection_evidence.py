"""Store independent detections on the evaluator."""

import hashlib
from pathlib import Path

from .state import canonical
from .storage import atomic_write

SCHEMA = "cira.detections.v1"
FILENAME = "test_detections.json"


def write_detections(path, state_hash, split, labels, predictions, targets, report):
    if split.role != "T":
        raise ValueError("Independent T detections required")
    images = [r["image_sha256"] for r in split.records]
    if not images or len(images) != len(predictions) or len(images) != len(targets):
        raise ValueError("One detection record required for each image")
    obj = dict(
        schema=SCHEMA,
        deployed=state_hash,
        test_manifest=split.identity,
        role=split.role,
        client=str(split.client),
        stage=split.stage,
        domain=split.domain,
        labels=list(labels),
        image_sha256=images,
        evaluator=report["evaluator"],
        predictions=[x.detach().cpu().tolist() for x in predictions],
        targets=[
            {k: v.detach().cpu().tolist() for k, v in row.items()} for row in targets
        ],
    )
    data = canonical(obj)
    atomic_write(path, data)
    return dict(
        sha256=hashlib.sha256(data).hexdigest(),
        images=len(images),
        file=Path(path).name,
        evaluator=report["evaluator"],
    )
