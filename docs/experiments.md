# Numerical studies

These scripts reproduce numerical response models and reduced-feature diagnostics. The continuation model uses prescribed endpoint differences. The time and revisit models generate response trajectories and resource estimates. Their outputs do not establish measured detector AP, hardware performance or the effect of an ablation.

Use the [detector workflow](workflow.md) for training and evaluating detectors.

## Companion tables

Supply the companion archive separately. Extract `CIRA_Companion_Data.zip` into `runs/companion` with `SHA256SUMS.txt`, `data_catalog.csv` and `data/` at its root. Keep the original file names and checksums. The script identifies the response series from the catalog entry ending in `_strict_preset_pairs.csv` and requires the corresponding tables to share its prefix.

The JSON report uses the stable key `numerical_response`. The `response_series` field records the original series identifier for tracing the source tables.

```bash
python analysis/recompute.py --data-root runs/companion
```

## Receiver configurations

```bash
python -m softcas.paper_cli matrix --receiver-study pilot --output runs/receiver/pilot.json
python -m softcas.paper_cli matrix --receiver-study core --output runs/receiver/core.json
python -m softcas.paper_cli matrix --receiver-study extended --output runs/receiver/extended.json
```

For detector jobs, bind local inputs using the [detector workflow](workflow.md).

## Continuation, time budgets and domain revisits

The commands below read the job descriptions to generate numerical scenarios. They do not execute the listed detector jobs.

```bash
python studies/continuation/generate.py --core-matrix runs/receiver/core.json --extended-matrix runs/receiver/extended.json --output runs/continuation
python studies/time_and_revisits/generate.py --inputs runs/continuation/tables.json --output runs/time_revisit_tables.json
```

## Reduced feature model

```sh
python studies/run.py feature --case-id CL-HYP-00001 --output runs/feature
```
