# Numerical studies

## Companion tables

The archived continuation, time-budget and revisit tables contain model estimates. Recomputing their summaries does not train or evaluate a detector.

Extract `CIRA_Companion_Data.zip` into `runs/companion`.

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

## Reduced feature model

```sh
python studies/run.py feature --case-id CL-HYP-00001 --output runs/feature
```
