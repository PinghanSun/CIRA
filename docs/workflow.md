# Detector workflow

## Prepare the data and initialization

```bash
python -m pip install -e ".[yolo]"
python -m softcas.paper_cli export --output runs/configs
python -m softcas.paper_cli matrix --blocks primary BDD --output runs/matrix.json
```

Fill the paths in local `*.private.json` copies. Use the [protocol class order](../configs/paper/protocol.json).

| Task | Template | Command |
| --- | --- | --- |
| Import a stage allocation | [Allocation](../configs/paper/allocation_import.example.json) | `python -m softcas.paper_cli import-allocation --spec runs/allocation.private.json` |
| Create an image registry | [Registry](../configs/paper/registry.example.json) | `python -m softcas.paper_cli registry --spec runs/registry.private.json` |
| Convert BDD100K annotations | [BDD100K conversion](../configs/paper/BDD100K_conversion.example.json) | `python -m softcas.paper_cli convert-bdd --spec runs/bdd.private.json` |
| Build the single-exposure allocation | [Exposure](../configs/paper/single_exposure.example.json) | `python -m softcas.paper_cli single-exposure --spec runs/exposure.private.json` |
| Prepare a base detector | [C0](../configs/paper/C0_initialization.example.json), [C1](../configs/paper/C1_initialization.example.json), [C2](../configs/paper/C2_initialization.example.json) | `python -m softcas.paper_cli initialize --spec runs/initialization.private.json` |

D is for fitting, V for selection, A for release audit and T for reporting.

## Select and bind a configuration

In the [bindings template](../configs/paper/bindings.example.json), supply paths and SHA-256 hashes for checkpoints, registries, detector configurations and contact traces. Set the resource profile and limits per cell. Physical runs require four node endpoints and a shared start time.

```bash
python -m softcas.paper_cli matrix --blocks dev BDD_dev --output runs/dev.json
python -m softcas.paper_cli compile --matrix runs/dev.json --bindings runs/bindings.private.json --output runs/dev-plan
```

Fill the [development lock](../configs/paper/dev_lock.example.json) with the selected settings before compiling the jobs.

```bash
python -m softcas.paper_cli dev-lock --spec runs/dev-lock.private.json --output runs/dev-lock.json
python -m softcas.paper_cli freeze-matrix --matrix runs/matrix.json --lock runs/dev-lock.json --output runs/locked.json
python -m softcas.paper_cli preflight --bindings runs/bindings.private.json --configs runs/configs --output runs/preflight.json
python -m softcas.paper_cli compile --matrix runs/locked.json --bindings runs/bindings.private.json --output runs/compiled
```

## Run a bound job

Use the assigned device's `paper_job_id` and `node_id` from `runs/compiled/compiled.json`.

```bash
python -m softcas.paper_cli run-job --plan runs/compiled/compiled.json --id JOB_ID --node-id NODE_ID
```

The [result renderer](../analysis/render_results.py) reads completed trajectories.
