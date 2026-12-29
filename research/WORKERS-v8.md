# Host-local J and Y replication

The coordinator owns the assignments below. Never launch these studies on SCP079 or from two sessions on the same host. Each worker needs an authorized local research goal, an active local Codex session with its own wake transport, and approval of its actual power limits. Stop if any prerequisite is missing. No controller or run may inherit a different host's wake context.

| Host | Study | GPU 0 | GPU 1 | Expected device and current limits |
|---|---|---|---|---|
| Onyx | compass-loop-v8-onyx | pretrain-onyx-j-seed0 | pretrain-onyx-y-seed0 | RTX 3090, 390 / 350 W |
| Obsidian | compass-loop-v8-obsidian | pretrain-obsidian-j-seed0 | pretrain-obsidian-y-seed0 | RTX 5090, 575 / 575 W |

The preliminary pair adds `-smoke` to the study ID and inserts `-smoke` before `-seed0`. Only the named host may run that pair. Run both one-epoch checks and verify validation, tracker, controller delivery, saved weights and restoration before starting the corresponding 400-epoch pair. Stop after two scientific jobs per host. No retries without failure diagnosis.

## Prepare each destination

Use the supplied isolated flash snapshot on each host. Keep logs, cache, temporary files, Python, W&B data and compiler artifacts on that volume. Reuse the worker setup environment, including the process-scoped Git rewrites for the exact tandem commits. Do not reconfigure global Git settings, copy credentials, clean other files or change power limits. Keep the existing shared GPU lock location. Ensure the short hostname matches the study. Confirm that both physical cards are idle.

1. Verify that the parent is clean and at the coordinator's published commit on `codex/research/compass-loop-v8`, with its upstream at that exact commit. Check out the two clean detached tandem snapshots on local research branches at the SHAs in the YAML. Do not push either tandem repository.
2. Use the supplied uv 0.11.28 with `uv sync --locked`. Set `CIFAR10_DATA` to the absolute flash path for `data/cifar-10-batches-py`. Use only the fixed stratified 45,000 / 5,000 partition. Never access the official test set.
3. Run `make check test-ci` with CUDA hidden for CPU tests only. Save the host CPU model, available CPU count, mounts, filesystem free space and device information with each study. Verify local W&B authentication via managed preflight. Verify that the registered notification root, local daemon, originating goal and active permission profile are available. A standalone SSH shell is insufficient.
4. For each phase, set `sid` to its exact identifier. Run the following from the parent repository in the worker session. Retain the preflight and controller logs under the managed log root.

```sh
set -eu
spec="research/studies/$sid.yaml"
mkdir -p logs/research/.event-controller
uv run --locked python scripts/research.py preflight "$spec" >"logs/research/$sid-preflight.json"
uv run --locked python scripts/research.py launch "$spec" --dry-run
uv run --locked python scripts/research.py status "$spec"
```

If a previous attempt exists, reconcile it with the coordinator before continuing. Otherwise start one persistent `scripts/research.py event-controller --root logs/research --study-id "$sid"` under the worker environment. Verify its durable startup record and PID. Use `uv run --locked python scripts/research.py launch "$spec"` once. Verify supervisor PIDs, devices, tracker URLs, wake contexts and the first checkpoints. Recover through the managed monitor. Never start an unmanaged trainer or change the GPU mapping to fill a busy slot.

## Analysis

Record both 17,400-step trajectories, first validation at or above 87.685%, peak and final validation, common-horizon AUC, throughput, memory and active seconds. Report Y divided by J separately on each host. The Onyx power difference confounds timing. Treat these as hardware replications at the same seed. Never pool hardware timing, interpret memory between hosts as an architecture gain, or count these as independent training seeds. Preserve checkpoints and provenance. Return results to the coordinator for a single publication.
