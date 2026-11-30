# Numerical studies

## Tables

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

## Continuation, time budgets and domain revisits

The continuation model uses preset endpoint contrasts.

```bash
python studies/continuation/generate.py --core-matrix runs/receiver/core.json --extended-matrix runs/receiver/extended.json --output runs/continuation
python studies/time_and_revisits/generate.py --inputs runs/continuation/tables.json --output runs/time_revisit_tables.json
```

## Reduced feature model

```sh
python studies/run.py feature --case-id CL-HYP-00001 --output runs/feature
```
