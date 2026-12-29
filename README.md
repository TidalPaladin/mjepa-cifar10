# MJEPA CIFAR-10

Scripts for training a ViT model on CIFAR-10 using [MJEPA](https://github.com/TidalPaladin/mjepa).

## Requirements

- Python 3.11 through 3.14
- uv 0.11.28
- An NVIDIA Turing-generation or newer GPU for the default CUDA 13 PyTorch wheels
- NVIDIA driver 580.65.06 or newer on Linux
- A Weights & Biases account for training logs

## Setup

1. Run `make init` to create the virtual environment from `uv.lock`.
2. Run `wandb login`.

Use `make update` after changing a dependency pin. This upgrades `uv.lock` and synchronizes every dependency group.

## Development checks

- `make check` runs Ruff checks, basedpyright, and the CI-safe test suite without rewriting files.
- `make style` applies Ruff lint and formatting fixes.
- `make test-ci` runs the CI-safe tests and writes `coverage.xml`.
- `uv run pytest -m ci_skip` runs the multi-GPU tests when at least two CUDA devices are available.

## Training

The default ViT-S/4 configuration uses one backbone CLS token, seven register
tokens, and four independently lifted channel partitions as the auxiliary CLS
predictor context. The CLS/register prefix and visual tokens use separate
pre-attention and pre-MLP normalization and LayerScale parameters in every
encoder block, with separate QKV projections in the first four blocks. These
branches start from identical weights, so specialization preserves the initial
function and the model input/output contract.

Use `vit-small-shared-path-legacy.yaml` to resume or fine-tune checkpoints made
with shared global/visual paths. Completed studies that used the former
four-CLS baseline refer to the explicit `vit-small-four-cls-legacy.yaml`
configs.

To run model training:

1. Create your training configuration:

   ```bash
   cp Makefile.config.template Makefile.config
   ```

2. Edit `Makefile.config` with your training parameters (data path, device, etc.)
3. Run pretraining:

   ```bash
   make train          # runs distributed or single GPU based on NUM_TRAINERS
   make train-single   # forces single GPU training
   ```

4. Run finetuning from a backbone checkpoint:

   ```bash
   make finetune        # requires CONFIG to point at config/finetune/* and CHECKPOINT to a backbone.safetensors file
   make finetune-single # forces single GPU finetuning
   ```

## Goal-mode research studies

Invoke the repository-scoped `$autoresearch` skill followed by
`$run-jepa-research` when a Codex goal should own a bounded JEPA ablation from
hypothesis through evaluation and retention. The generic skill supplies the
research safety contract; the JEPA skill supplies this repository's commands,
metrics, data protocol, and retention rules. The harness stores recoverable
local state under `logs/research/<study-id>` and tracks declared metrics,
configs, and provenance in W&B online by default.

Create a committed YAML file under `research/studies/`, then use:

```bash
uv run python scripts/research.py preflight research/studies/<study-id>.yaml
uv run python scripts/research.py launch research/studies/<study-id>.yaml
uv run python scripts/research.py status research/studies/<study-id>.yaml
uv run python scripts/research.py monitor research/studies/<study-id>.yaml
uv run python scripts/research.py notify research/studies/<study-id>.yaml <run-id>
uv run python scripts/research.py register-root --root logs/research
uv run python scripts/research.py notify-worker --once --root logs/research --study-id <study-id>
uv run python scripts/research.py event-controller --root logs/research --study-id <study-id>
uv run python scripts/research.py summarize research/studies/<study-id>.yaml --record
uv run python scripts/research.py storage-report research/studies/<study-id>.yaml
uv run python scripts/research.py inventory --wandb-entity <entity>
```

Set `resources.physical_gpus` in the study YAML to select distinct, nonnegative physical indices from
`nvidia-smi`. For a two-card worker, use `physical_gpus: [0, 1]` and `max_concurrent_jobs: 2`.
Set `resources.hostname` to the short host name to prevent an accidental launch elsewhere.
With `pin_variant_gpus: true`, list one GPU per variant in baseline-first order. A busy device delays
its assigned variant. All studies on a host must share the default GPU lock directory.
Preflight checks the inventory. The worker checks it again under the lock, binds the device by UUID,
and records the physical index, driver, memory, PCI address and power limit. It does not change power limits.

`launch --dry-run` creates the atomic study state without starting training. A real launch uses physical GPUs 1 and 2 by default, exposes one GPU to each process, runs at most two jobs, and enforces a 24-hour job timeout. Before each launch, the harness checks for at least `50 GiB + 2 * concurrent_jobs * estimated_checkpoint_size` free.

The primary study repository must be clean and pushed at its recorded SHA.
Tandem repositories such as `mjepa` and `vit` may remain local: a clean commit
on a study branch, an exact recorded SHA, a matching dependency pin, and a
frozen import from that commit satisfy provenance. Local tandem branches and
commits are authorized, but their pushes require separate permission.

An explicitly scoped candidate-only follow-up can set `baseline_reference` in
its study YAML instead of launching another baseline. The referenced
`metrics.jsonl` curve must be committed under `research/baselines/` with its
SHA-256 recorded in the specification. The harness uses that curve for the
fixed convergence targets and common horizons, schedules every configured
seed-0 candidate, and reports a qualifying result as `reference-promotion`.
That phase is a fixed-reference screen, not paired three-seed confirmation, and
does not trigger supervised evaluation.

For paired confirmation, set `confirmation_references` to a list with one
entry for the baseline and each candidate. Each entry specifies `study_id`,
`run_id` (pretrain-<variant>-seed0), `metrics`, and `metrics_sha256`. The runner
reuses the saved seed-0 curves and schedules each variant for seeds 1 and 2.
It evaluates each candidate against the shared baseline separately and stops
before supervised evaluation. See `research/studies/compass-init-confirm-v1.yaml`.

Managed trainers write `progress.json` locally and create `first-cycle.json` only
after the first train, validation, and recoverable checkpoint cycle completes.
The controller creates `supervisor-lost.json` when a supervisor exits without
terminal state and `progress-stalled.json` when trainer progress exceeds its
deadline. Terminal workers write `terminal.json` before queueing under
`logs/research/.notify-wake/v2/`.

Launch registers the exact research root with `.mjepa-research-root.json` and
the v2 notification namespace. `register-root` is idempotent but does not
migrate old state. Version-1 contexts, queues, ledgers, and response shapes are
inert audit history. A contract mismatch fails with `unsupported notify-wake
contract; cutover required`.

The installable `notify-wake-runtime` package from `$notify-wake` owns socket
discovery, app-server transport, authority capture, delivery, reconciliation,
serialization, and goal waits. Its default `research_compatibility` policy
starts an idle root turn or steers the exact active turn. The runtime never
includes `model` or `effort` in root `turn/start`. Training never waits for
Codex, and notification failure cannot alter terminal run status.

After a launch returns, verify the supervisor PID, GPU, run directory, tracker
identity, durable startup state, and armed controller for every dispatched run.
If the goal is active, no implementation, analysis, transition, or other
immediate work remains, and the goal API permits blocking, enter the owned
notify-wait lifecycle. Do the same after a nonterminal event when no immediate
mutation remains.

Only an exact blocked goal revision with an acknowledged owned lease may be
reactivated. A blocked goal with no matching lease, changed metadata, or an
uncertain lease is treated as manually blocked and remains untouched. Codex
0.146.0 has no compare-and-set goal update or atomic idle-turn start, so a user
or another client can still race between the notifier's read and write. The
lease and `updatedAt` checks detect changes before and after that window but
cannot close it.

Run `event-controller` as the primary local event source. It uses Linux inotify
for durable state, pidfds for supervisor exits, and a local progress-deadline
timer. Routine progress and notification retry writes never wake Codex. A run
can wake once after its first train-validation-checkpoint cycle, on a supervisor
loss or progress stall, and on terminal state. The controller queues events
even when app-server is unavailable and stops delivery attempts until the daemon
socket is replaced after a transport failure. Pass the active `--study-id` so a
stale retry from another study cannot disarm delivery for the current study.
Direct Unix-socket delivery is the default. The CLI discovers the current
socket path from `codex app-server daemon version`.

Never keep a Codex turn open to sleep or poll. Use a same-task scheduled
follow-up only as a sparse fallback: check at 10 and 20 minutes to catch startup
failures, then every 30 minutes, with no more than five routine checks. Pin that
read-only follow-up to GPT-5.6 Luna with medium reasoning in the scheduled-task
settings instead of inheriting the chat default. Luna with medium reasoning may
also run a dedicated relay task or model-selectable subagent that validates
durable evidence and sends a concise event summary to the root model. Never
change the model used by the active root conversation. The root model keeps
goal changes, launches, recovery, scientific decisions, code and Git changes,
and checkpoint deletion. Codex 0.146.0 agent-mail wakeups may optimize relay
delivery, but direct root delivery remains the correctness path. Automated
tests use fake app-server transports and must never wake a real task.

Start the controller with:

```bash
uv run python scripts/research.py event-controller \
  --root logs/research \
  --study-id <study-id> \
  --progress-timeout-seconds 1800
```

Use `--socket <absolute-socket-path>` only to override the daemon-discovered
socket. Use `--defer-until-socket-replaced` after a confirmed transport
failure so pending events remain durable without spending retries until the
operator restarts the daemon. Runs launched before this instrumentation do not
emit trainer progress or first-cycle events, but the controller can still watch
their supervisor and terminal state.

Usage reporting is opportunistic. While an existing monitoring, terminal, or
handoff report is already running, sample current Codex rate-limit telemetry
once when available and include its timestamp, used and remaining percentages,
reset time, and change from the previous report. Do not create a separate
schedule, wake, wait, or polling loop for usage alone, and do not count the
sample as a research monitoring check.

When an authorized pull request includes terminal comparative results, refresh
its body after pushing the result commit. Add a `## Findings` table generated
from `logs/research/<study-id>/summary.json` with every evaluated variant, key
optimizer settings, peak and final outcomes, convergence metrics, per-run wall
time, and promotion decision. Report the total study wall span and summed run
time or compute cost separately, mark censored results, and distinguish active
time from wall time and nominal from effective hyperparameters. Omit this
section for protocol-only changes and studies that are still active.

W&B online operations have standing authorization in this repository. Launch emits
`metrics`, `configs`, and `provenance`; summary emits `metrics` and `provenance`.
Every scientific study records `authorized: true`, a named entity, an explicit
matching manifest, and approval for all emitted classes. Preflight rejects an
offline request or incomplete W&B declaration instead of silently changing a
scientific launch to local-only mode. Local provenance records the requested
mode, effective mode, destination, manifest, standing authorization, and gate
decision before each launch, summary, or backfill write. Offline mode remains
available only for an explicitly scoped fallback test or a recorded outage.

The fixed CIFAR-10 evaluation protocol uses 45,000 training examples and a stratified 5,000-example validation set with 500 examples per class. The official test set is reserved for the confirmed baseline and winner. The online probe applies the classifier head to teacher features computed under `torch.inference_mode()`, so isolated probe loss updates only the head.

See [.agents/skills/run-jepa-research/SKILL.md](.agents/skills/run-jepa-research/SKILL.md) for the workflow and [research/LOG.md](research/LOG.md) for the append-only result record. Existing weights under `logs/` are legacy artifacts and are not eligible for automatic retention.

For interrupted managed pretraining, use `scripts/research.py launch <study.yaml> --retry-failed`.
A retry restores the run's local `checkpoint.pt` when present and keeps its W&B
identity. Without a checkpoint it starts from the first epoch.
