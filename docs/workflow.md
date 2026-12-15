# Detector workflow

## Configuration guide

Use Python 3.12 from the repository root. Export the templates to a new or empty directory.

```sh
python -m pip install -e ".[yolo]"
cira export --output runs/configs
```

`protocol.json` records the class order, stages and evaluation rules. The [export checksums](../tests/protocol_sha256.json) pin the file contents. To use a new export, supply an empty directory and keep the old directory with the runs that used it.

### Optional templates

Use `cira export --group data --output runs/data` to unpack only the data templates. The other groups are [devices](../configs/templates/devices.json), [studies](../configs/templates/studies.json) and [baselines](../configs/templates/baselines.json). Choose an empty output directory for each group. The [data](../configs/templates/data.json) templates and all other groups retain their original filenames on export. Resolve paths starting with `configs/` from the checkout root.

## Prepare the data and initialization

Use the class order in `runs/configs/protocol.json`. Select the relevant data preparation commands below. Each command expects a filled-in local copy of its template.

| Task | Template in `runs/configs/` | Command |
| --- | --- | --- |
| Import a stage allocation | `allocation_import.example.json` | `cira import-allocation --spec runs/allocation.private.json` |
| Create an image registry | `registry.example.json` | `cira registry --spec runs/registry.private.json` |
| Convert BDD100K annotations | `BDD100K_conversion.example.json` | `cira convert-bdd --spec runs/bdd.private.json` |
| Build the single-exposure allocation | `single_exposure.example.json` | `cira single-exposure --spec runs/exposure.private.json` |
| Prepare a base detector | `C0_initialization.example.json`, `C1_initialization.example.json` or `C2_initialization.example.json` | `cira initialize --spec runs/initialization.private.json` |

D is for fitting, V for selection, A for release audit and T for reporting.

Keep SOURCE training, SOURCE validation and U disjoint by image, scene, base and allocation group. For a pretrained start, bind the SHA-256 of the input weights in the optional field `initial_checkpoint_sha256`. The preparation record stores the input hash separately from the selected checkpoint hash. The C0 paper template expects 540 clear training images and 60 clear validation images. Record a different allocation explicitly in a separate development specification. Avoid using that run as the locked C0 comparison.

## Select and bind a configuration

In a copy of `runs/configs/bindings.example.json`, supply paths and SHA-256 hashes for checkpoints, registries, detector configurations and contact traces. Each file binding has two fields, `path` and `sha256`. Use the key `dataset/detector/initialization/seed` for each cell. Set the resource profile and limits per cell. Physical runs require four node endpoints and a shared start time.

```bash
cira matrix --blocks dev BDD_dev --output runs/dev.json
cira compile --matrix runs/dev.json --bindings runs/bindings.private.json --output runs/dev-plan
```

Review `runs/dev-plan/compiled.json` for blocked inputs. Use the [job command](#run-a-bound-job) with this development plan first. Record their selected settings in a copy of `runs/configs/dev_lock.example.json`. Select the evaluation blocks, freeze the plan and confirm that every preflight check passes before launching a formal run.

```bash
cira matrix --blocks primary BDD --output runs/matrix.json
cira dev-lock --spec runs/dev-lock.private.json --output runs/dev-lock.json
cira freeze-matrix --matrix runs/matrix.json --lock runs/dev-lock.json --output runs/locked.json
cira preflight --bindings runs/bindings.private.json --configs runs/configs --output runs/preflight.json
cira compile --matrix runs/locked.json --bindings runs/bindings.private.json --output runs/compiled
```

## Run a bound job

Use the assigned device's `paper_job_id` and `node_id` from `runs/compiled/compiled.json`.

```bash
cira run-job --plan runs/compiled/compiled.json --id JOB_ID --node-id NODE_ID
```

## Join training nodes

For each seed and method, list the node-level `trajectory.json` paths in the `node_results` array of `runs/join.private.json`. Each node's recorded output directory must be readable from the host doing the join.

```sh
cira-runtime join-nodes --spec runs/join.private.json --output runs/joined
```
