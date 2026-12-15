# Detector workflow

## Select a budget

The proposal protocol `native_epochs` specifies how fitted candidates consume optimizer steps. The budget is a separate setting.

| Template | Epochs per client per stage | Attempt cap | Local / membership block caps |
| --- | ---: | ---: | ---: |
| [Default development](../configs/detector_development.json) | 100 | 16 | 8 / 4 |
| [Development grid](../configs/paper/) | 50, 100, 200 | 8, 16, 32 | 8 / 4 |
| [Archived budget 300](../configs/archived_150epochs_64attempts.json), [500](../configs/archived_250epochs_64attempts.json), [1000](../configs/archived_500epochs_64attempts.json) | 150, 250, 500 | 64 | 32 / 16 |
| [Extended development](../configs/extended_1000epochs_48attempts.development.json) | 1000 | 48 | 32 / 16 |

Only the last two rows use a cumulative budget across four stages. Each budget unit permits two fitting epochs. Communication events are counted separately. The archived matrix and context examples retain their original budget.

### Configuration names

The default detector template is `detector_development.json`. The older `native_epochs.json` path still resolves to the same settings. Files such as `detector_100epochs_16attempts.json` name the two budget limits. The E3, E4 and E5 examples describe configuration and composition, receiving weights, and parameter inheritance. Internal method identifiers are unchanged so that existing job identities remain stable.

### Updating a local configuration

- Start from the new template and reapply local asset paths and calibrated limits. For a four-stage budget of 300, 500 or 1000 units, select the archived template with 150, 250 or 500 epochs per stage, respectively. The 2000-unit extension uses 1000 epochs per stage and 48 attempts.
- Use `native_epochs` for `proposal_protocol` and `native_detector_selection` for the native development selection scope. Keep software fixture locks separate.
- Rebuild job matrices and development locks from their inputs. The protocol digest changed. Preserve original plans and locks alongside completed runs for reproducibility.
- The example binding inventory uses `budget_<epochs>epochs_64attempts.json` paths. Set the paths in your private copy to the actual local asset names.

## Prepare the data and initialization

```bash
python -m pip install -e ".[yolo]"
cira export --output runs/configs
cira matrix --blocks primary BDD --output runs/matrix.json
```

Fill the paths in local `*.private.json` copies. Use the [protocol class order](../configs/paper/protocol.json).

| Task | Template | Command |
| --- | --- | --- |
| Import a stage allocation | [Allocation](../configs/paper/allocation_import.example.json) | `cira import-allocation --spec runs/allocation.private.json` |
| Create an image registry | [Registry](../configs/paper/registry.example.json) | `cira registry --spec runs/registry.private.json` |
| Convert BDD100K annotations | [BDD100K conversion](../configs/paper/BDD100K_conversion.example.json) | `cira convert-bdd --spec runs/bdd.private.json` |
| Build the single-exposure allocation | [Exposure](../configs/paper/single_exposure.example.json) | `cira single-exposure --spec runs/exposure.private.json` |
| Prepare a base detector | [C0](../configs/paper/C0_initialization.example.json), [C1](../configs/paper/C1_initialization.example.json), [C2](../configs/paper/C2_initialization.example.json) | `cira initialize --spec runs/initialization.private.json` |

D is for fitting, V for selection, A for release audit and T for reporting.

Keep SOURCE training, SOURCE validation and U disjoint by image, scene, base and allocation group. For a pretrained start, bind the SHA-256 of the input weights in the optional field `initial_checkpoint_sha256`. The preparation record stores the input hash separately from the selected checkpoint hash. The C0 paper template expects 540 clear training images and 60 clear validation images. Record a different allocation explicitly in a separate development specification. Avoid using that run as the locked C0 comparison.

## Select and bind a configuration

In the [bindings template](../configs/paper/bindings.example.json), supply paths and SHA-256 hashes for checkpoints, registries, detector configurations and contact traces. Set the resource profile and limits per cell. Physical runs require four node endpoints and a shared start time.

```bash
cira matrix --blocks dev BDD_dev --output runs/dev.json
cira compile --matrix runs/dev.json --bindings runs/bindings.private.json --output runs/dev-plan
```

Fill the [development lock](../configs/paper/dev_lock.example.json) with the selected settings before compiling the jobs.

```bash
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

The [result renderer](../analysis/render_results.py) reads completed trajectories.

## Verify held-out detections

For each native T evaluation the target stores `test_detections.json` under its job directory. The controller stores the target job ID, file digest, deployed state hash, split identity and AP in `independent_test.json`. Copy the corresponding record to the evaluation machine or use an authorized local copy of both files.

```bash
cira verify-detections --evidence TARGET_JOB_DIR/test_detections.json --test-record STAGE_DIR/independent_test.json
```

The verifier checks the checksum and identity fields before recomputing the AP report from per-image boxes, scores and labels. This tests consistency with a trusted controller record. It does not authenticate the origin of that record. Keep the detection file private because it contains annotations. Account for its size when provisioning the job store. Older runs that saved only AP cannot be replayed by this command.
