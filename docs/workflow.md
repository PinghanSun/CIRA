# Detector workflow

## Configuration guide

Install from the repository root and export a fresh set of templates. If you already ran these commands in the [installation guide](../README.md#installation), reuse that directory.

```sh
python -m pip install -e ".[yolo]"
cira export --output runs/configs
```

The export contains 26 files. `protocol.json` records the class order, stages and evaluation rules. `matrix.json` lists planned jobs. The [export checksums](../tests/protocol_sha256.json) pin the file contents. To use a new export, supply an empty directory and keep the old directory with the runs that used it.

### Training budgets

The default allows 100 fitting epochs across candidates and 16 attempts per client and stage. The block caps regulate the local configuration and peer membership updates.

| Template | Epochs per stage | Attempt cap | Local / membership block caps |
| --- | ---: | ---: | ---: |
| [Default](../configs/detector_development.json) | 100 | 16 | 8 / 4 |
| Exported `detector_<epochs>epochs_<attempts>attempts.json` | 50, 100, 200 | 8, 16, 32 | 8 / 4 |
| Archived budgets [300](../configs/archived_150epochs_64attempts.json), [500](../configs/archived_250epochs_64attempts.json), [1000](../configs/archived_500epochs_64attempts.json) | 150, 250, 500 | 64 | 32 / 16 |
| [Extended development](../configs/extended_1000epochs_48attempts.development.json) | 1000 | 48 | 32 / 16 |

The last two rows use cumulative budgets across four stages. Each unit allows two fitting epochs. The older `native_epochs.json` path still resolves to the default development settings. Keep the original method identifiers and retain existing locks with their corresponding jobs.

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

## Join results and build figures

For each seed and method, list the node-level `trajectory.json` paths in the `node_results` array of `runs/join.private.json`. Each node's recorded output directory must be readable from the host doing the join.

```sh
cira-runtime join-nodes --spec runs/join.private.json --output runs/joined
```


Install the plotting dependencies with `python -m pip install -e ".[yolo,plots]"`. Use the final joined records from the formal four-client, four-stage experiment. Collect the private controller records and the corresponding evaluator files on a trusted machine. Prepare a local JSON specification with the following fields.

| Field | Contents |
| --- | --- |
| `evidence_scope` | `native_detector` |
| `trajectory_files` | An array of objects with `path` and `sha256` for each joined `trajectory.json`. Each object also contains a `test_matrix` object with `path` and `sha256` for the corresponding `test_matrix.jsonl`. |
| `detections` | An object mapping each controller record's `detections.sha256` to the local path of its evaluator's `test_detections.json`. |
| `seeds` | The declared numeric federation seeds for this comparison. |
| `reference`, `comparators` | Use `softcas` for the full method. Comparators can include `softcas/no_handoff`, `softcas/no_gain` and `serial`. |

```sh
cira render --spec runs/figures.private.json --output runs/figures
```

The renderer checks the job identity, coverage and file digests, recomputes each held-out score from detections, and compares the final equal-client SeenAP to the trajectory. It excludes incomplete runs, records their paths in the analysis and stops if no complete runs remain. Keep the original controller records under independent custody. Consistency checks alone cannot authenticate their origin.

## Verify held-out detections

For each native T evaluation the target stores `test_detections.json` under its job directory. The controller stores the target job ID, file digest, deployed state hash, split identity and AP in `independent_test.json`. Copy the corresponding record to the evaluation machine or use an authorized local copy of both files.

```bash
cira verify-detections --evidence TARGET_JOB_DIR/test_detections.json --test-record STAGE_DIR/independent_test.json
```

The verifier checks the checksum and identity fields before recomputing the AP report from per-image boxes, scores and labels. This tests consistency with a trusted controller record. It does not authenticate the origin of that record. Keep the detection file private because it contains annotations. Account for its size when provisioning the job store. Older runs that saved only AP cannot be replayed by this command.
