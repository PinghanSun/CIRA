"""Store independent detections on the evaluator and replay a bound test row."""

import hashlib
import json
import math
from pathlib import Path

from .coco_evaluation import coco_bbox_report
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


def verify_detections(evidence, rows):
    """Check the file against its separately saved controller-side record."""
    data = Path(evidence).read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    matches = [r for r in rows if r.get("detections", {}).get("sha256") == sha]
    if len(matches) != 1:
        raise ValueError("Expected one test record matching the evidence checksum")
    row = matches[0]
    obj = json.loads(data)
    if (
        obj.get("schema") != SCHEMA
        or obj.get("role") != "T"
        or row.get("metric") != "AP50:95"
        or any(
            obj[k] != row[k] for k in ("deployed", "test_manifest", "domain", "stage")
        )
        or str(row["client"]) != obj["client"]
    ):
        raise ValueError("Detector, evaluation role or data identity mismatch")
    images = obj["image_sha256"]
    if len(images) != row["detections"]["images"] or len(images) != len(
        obj["predictions"]
    ):
        raise ValueError("Detection image count mismatch")
    report = coco_bbox_report(obj["predictions"], obj["targets"], obj["labels"])
    if not (report["evaluator"] == row["detections"]["evaluator"] == obj["evaluator"]):
        raise ValueError("Evaluator mismatch")
    if report["AP50_95"] is None or not math.isclose(
        report["AP50_95"], row["score"], abs_tol=1e-12, rel_tol=0
    ):
        raise ValueError("Held-out AP differs from the reported score")
    return {"verified": True, "deployed": row["deployed"], "sha256": sha, **report}
