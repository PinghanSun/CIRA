# Verification

## Release eligibility

Run the finite-state check from the repository root.

```bash
python -m softcas.verify_releases
python -m unittest discover -s tests -p "test_release_window.py"
```

For each client, the release window contains the last eight distinct successfully activated state hashes, newest first. The initial checkpoint is available as the incumbent. It has no release entry at startup. An empty publication payload can accompany a successful change in receiving weights.

Let H be the release history in chronological order. The invariant is that the stored window equals the first k distinct elements of reverse(H), with 1 ≤ k ≤ 8. It holds for the empty history. Rejection leaves H unchanged. Acknowledged activation of x puts x first, removes any earlier occurrence of x and keeps the first k−1 other entries in their prior order. Every entry needed by that operation is in the old window. Induction therefore preserves both the order and the cap.

The checker enumerates each permitted cap and window length. State identities enter the transition only through equality. A newly activated state may equal an older entry or differ from every retained entry. The checker covers each such position, rejection, missing acknowledgement and each subset of versions with available dependencies. The filter runs after truncation. Missing dependencies cannot admit an older checkpoint.

The [release implementation](../softcas/releases.py) reads the per-client list in the trajectory progress file. The persistent object index also contains unapproved candidates and has no authority to grant eligibility. The [storage tests](../tests/test_release_window.py) check recovery, corruption and dependency loss. The finite check covers window transitions under the stated identity and acknowledgement assumptions. Storage, transport and detector accuracy require separate checks.

## Detector evidence

Follow the [detector workflow](workflow.md) to bind images, annotations, checkpoints and device endpoints. Keep fitting (D), selection (V), release audit (A) and independent evaluation (T) disjoint by scene. For each client and stage, the hash in every independent test row must match the deployed state, including after a failed release. Preserve the source manifests and detector outputs.

Compare the full policy with `no_gain` and `no_handoff` in separate trajectories with the same initial model, split, seed, stage order, contact opportunities and budget limits. Record actual update counts and release outcomes. Summarize paired final seen-domain AP by federation seed. Client stages within a trajectory are dependent.

Formal detector runs check the active classification projections at every detection scale. A class with all-zero output weights has a constant logit for that scale. If all scales put its constant probability at or below the decoding threshold, upstream adapters cannot recover the class. The run stops and identifies the affected label. Passing this check gives no guarantee of recall.

## Decision replay

Supply a JSON file with an `action_files` array of distinct paths to stage `actions.jsonl` files from one arm. Run the command once per arm.

```bash
cira-runtime decision-audit --spec runs/actions.private.json --output runs/replay.json
```

Each executed priority choice is replayed twice over its recorded candidate pool with the original tie order. The second replay sets the predicted mean to zero while retaining the coverage term. The pooled fraction divides changed choices by eligible priority choices. It excludes cold starts and terminal stops. A missing pool, mismatched replay or empty denominator leaves the pooled fraction undefined. This diagnostic measures selection sensitivity. Independent trajectories measure the effect on deployed AP.

For a paired receiver comparison, reuse the exact published package files and compare their hashes. Publication timestamps enter the version identity and can change the order of tied cold-start proposals even with identical tensors. Check the candidate sets and selected proposals before attributing a change in AP to the predictor. Record actual update counts and remaining budgets.

## Fixed-parent interventions

Use the [local export](workflow.md#configuration-guide) under `runs/configs/` for these templates.

The template `E3_configuration_composition.example.json` provides two example port masks and equal peer mass in the occupied ports. Bind the intended configurations and peer mass before evaluation. The template `E4_receiving_weights.example.json` compares receiving rules with the same donor versions.

Bind `E5_parameter_inheritance.example.json` to a parent selected before reading T. Supply its exact hash, package versions, snapshot time and the locked settings for the run.

```bash
cira-runtime mechanism --spec runs/inheritance.private.json
```

All four branches retain structure, fitting settings and peer membership. They use the same batch schedule and a new optimizer per branch.

| Branch | Local weights | Receiving logits |
| --- | --- | --- |
| complete_state | retained | retained |
| reset_local_only | reinitialized | retained |
| reset_receiving | retained | zero |
| cold_local | reinitialized | zero |

The decision file is written before T is read. The output directory includes initial and fitted checkpoints for successful branches. The paired readout uses the four held-out scores in table order, a, b, c and d. It reports a−b, a−c, a−d and the interaction a−b−c+d. Failed fits, unequal schedules, zero updates and ineffective resets are ineligible. Equal update counts can still have different costs.


## Software tests

Run the test suite from a source checkout with the development dependencies installed.

```sh
python -m pip install -e ".[yolo,plots,dev]"
python -m unittest discover -s tests -q
```

For a CPU-only check of the runtime, the following commands exercise a small fixture with seeded random tensors. The output is for software testing only.

```sh
cira-check suite --clients 2 --stages 2 --output runs/example
python verify.py --suite runs/example --output runs/check
```
