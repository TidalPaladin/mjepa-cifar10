# Looped Compass ViT screen

Can six distinct encoder blocks preserve validation accuracy and convergence
speed while reducing encoder parameters and adaptive inference latency?

Use the D/F confirmation winner for every case. The letters below identify
architectures independently of the initialization recipe. Use the saved
12-block curve only after checking that the data split, optimizer, predictor,
initialization, seeds and training schedule match. Keep 400 epochs and the
45,000/5,000 split. Exclude the official test set.

| Case | Distinct blocks | Student | Teacher | Supervision |
| --- | ---: | --- | --- | --- |
| A | 12 | 12 | 12 | Final |
| B | 6 | 6 | 6 | Final |
| C | 6 | Repeat all six twice | Same | Final |
| D | 6 | Four prefix blocks and four passes of two | Same | Final |
| E | 6 | Four prefix blocks and one to four passes of two | Four passes | Sampled exit |
| F | 6 | Four prefix blocks and four passes of two | Four passes | Equal loss at all exits |

C repeats the specialized QKV projections. D through F specialize only the
prefix QKV projections. Norms and LayerScale stay shared between executions.
Use identical non-overlapping patches, masks, Compass, SwiGLU, replay NorMuon
and the four-block predictor. Count actual passes at the last student block.
Exclude checkpoint recomputation. Report example-weighted passes and depth.

Run `python scripts/loop_diagnostics.py --recipe d` or use `--recipe f`.
For a CUDA check, select one available capped GPU and add `--device cuda`.
Use `--write-configs config/pretrain` to materialize B through F once.
Run B, C and D as controls first. Then screen E and F against the same A.
Use seed 0 for screening and matched seeds 1 and 2 for confirmation.

Use `scripts/loop_score.py --baseline <files> --candidate <files> --parameters <A> <candidate>`
with files in seed order. Use the first measured crossing of 87.685%. The
loop screen overrides the generic 95% of recipe peak calculation, which differs
from this fixed target. Treat missing crossings as censored. Require at least
45% fewer encoder parameters, mean peak and final losses at most 0.3 and 0.5
percentage points and mean active time to target at most 1.05 times A.
Report optimizer state bytes, gradient norms, peak allocation, throughput and
loss spikes separately. Passing the training screen alone does not establish
an inference speedup.

For the best variable-depth checkpoint, evaluate the EMA encoder and the
same frozen online classifier on validation images. Compare fixed passes
1 through 6, including the two extrapolated depths. Sweep cosine distance
thresholds for CLS, patch mean and patch p95. Measure synchronized end-to-end
latency with compaction, including stopping and scatter costs. Report the
exit histogram, mean executed blocks and accuracy for each point. Compare
against the fastest fixed budget at matched accuracy. A synthetic median
threshold only checks the implementation. Learned image and token gates
are separate follow-ups.

## Preparation checks

The independent encoder has 30,206,592 parameters without the classifier.
All six-block cases have 15,999,360. A synthetic JEPA step used 161,630,896
optimizer tensor bytes for A and 104,475,904 for C through F. With recurrence
disabled, the old and new frozen environments matched on the student state,
CPU outputs, parameter gradients and RNG state for both initialization recipes.

Synthetic GPU 1 inference used batches of 64 at 250 W with BF16 autocast and
20 timed repeats. Each median CLS threshold selected an average of 2.5 passes
out of four. Fixed and compact readouts matched exactly at each selected exit.
Times below are median milliseconds per batch. These checks do not measure
accuracy on trained checkpoints.

| Initialization | Grid | Four passes | Compact |
| --- | --- | ---: | ---: |
| D | 8×8 | 12.65 | 11.57 |
| D | 14×14 | 23.63 | 18.43 |
| D | 16×16 | 31.01 | 24.33 |
| F | 8×8 | 12.43 | 11.34 |
| F | 14×14 | 23.62 | 18.37 |
| F | 16×16 | 31.02 | 24.29 |

## Follow-up after S (compass-loop-v6)

- T compares J against a compute-matched independent encoder.
- U uses six prefix blocks and three passes of a two-block core.
- V uses four independent prefix blocks, three passes of a shared two-block core
  and two independent output blocks.

These are separate from the unlooped masked JEPA screen.

## Direct exit alignment (compass-exits-v1)

Keep J's four-pass student, full EMA teacher, predictor and final losses.
Use the same masked forward pass for all exits. For exits one through three,
average the cosine distance to the detached fourth exit after output normalization.
The CLS run uses weight 0.1 for CLS. The dense run adds weight 0.1 for
corresponding visible patches, averaged over positions. Exclude registers.
The extra loss has no predictor or inference parameters. Log its weighted
contribution as pretrain/loss_exit. Both weights default to zero.

Compare all four exits with saved J using independent frozen probes.
Keep labels out of alignment, feature adaptation and stopping calibration.
See [the study](studies/compass-exits-v1.yaml) for rejection criteria.
