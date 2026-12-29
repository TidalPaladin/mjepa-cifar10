# Recurrent encoder screen against J

Keep J for general-purpose adaptive inference. No candidate passed the [FFN](../../studies/compass-loop-v7.yaml) or [core](../../studies/compass-loop-v7-core.yaml) criteria. These are seed-0 screens on 5,000 stratified CIFAR-10 validation images. The official test set was unused.

## Training

Each candidate completed 400 epochs and 17,400 updates. The target is the first observed validation at or above 87.685% with ten-epoch sampling. The managed reports also use 90% and 95% of J's peak, which are separate targets. Times exclude downtime. All checkpoints restored with finite tensors and no sampled JEPA loss doubled its preceding 20-sample median. AA had the largest observed gradient norm at 5.51.

| Encoder | Online peak / final % | Δ final pp | Target min | Active min | Images/s | Peak GiB | Optimizer ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| J shared 3584 | 93.40 / 93.38 | — | 80.54 | 228.84 | 1301 | 11.34 | 16.55 |
| W 4096 / 2560 | 92.34 / 92.34 | −1.04 | 85.49 | 212.62 | 1401 | 10.73 | 16.86 |
| X 4608 / 1536 | 92.40 / 92.16 | −1.22 | 89.94 | 198.96 | 1499 | 10.07 | 16.21 |
| Y visual injection | 93.58 / 93.30 | −0.08 | 75.74 | 231.97 | 1283 | 11.40 | 16.53 |
| Z rank-16 Q/V | 93.40 / 92.88 | −0.50 | 75.00 | 229.47 | 1294 | 11.35 | 19.24 |
| AA staged | 92.76 / 92.68 | −0.70 | 74.91 | 228.93 | 1301 | 11.35 | 16.50 |

W, X and AA match J's 30,208,128 encoder parameters. Y adds three scalars and Z adds 196,608 weights. All use independent normalization and LayerScale by visit, orthogonal patch initialization, NorMuon and the same four-block predictor. W and X move FFN capacity to the prefix. They use less memory and finish sooner but reach the target later.

## Frozen EMA readouts

All global scores below use a separate centered ridge probe per exit fitted on 40,000 training images. The feature averages raw CLS and the mean of the raw visual tokens. Exits occur after 6, 8, 10 and 12 blocks. AA executes EEEEFFFF after the prefix. All other models use EFEFEFEF. Only AA lacks F at the first two exits. Its large jump after exit two suggests the order matters for early prediction.

| Model | Exit 1 % | Exit 2 % | Exit 3 % | Exit 4 % | Label-free % | Loops | µs/image | Supervised % | Supervised loops |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| J | 87.08 | 91.52 | 92.88 | 93.00 | 92.50 | 2.336 | 145.26 | 92.90 | 2.371 |
| W | 83.64 | 89.72 | 91.28 | 91.98 | 90.12 | 2.329 | 139.30 | 91.84 | 2.326 |
| X | 85.32 | 89.96 | 91.32 | 92.24 | 91.02 | 2.347 | 127.36 | 92.06 | 2.356 |
| Y | 86.86 | 91.60 | 92.70 | 93.50 | 92.32 | 2.319 | 145.54 | 93.42 | 2.344 |
| Z | 85.64 | 90.28 | 92.00 | 92.82 | 91.64 | 2.339 | 145.60 | 92.72 | 2.341 |
| AA | 78.98 | 84.66 | 91.56 | 92.64 | 88.80 | 2.304 | 146.72 | 91.80 | 2.323 |

The label-free prototype entropy gate and patch adapters used training features only. We locked thresholds before fitting labeled evaluation probes. Supervised confidence used a separate labeled calibration split. Both targeted 2.29 passes on calibration data. Timings include actual batch compaction and dense outputs at batch 512, excluding the evaluation classifier. We verified executed block counts against the sum of exit depths. J reused its locked label-free weights and thresholds. We measured J again in the same environment.

## Spatial quality and fixed-depth latency

The exit-two visual probe uses all 45,000 training images. Flip retrieval checks the correct mirrored token among 64 locations. The CSV includes the true-match cosine gap against an unrelated image at the same location. These are spatial proxies. No segmentation or localization task was run.

| Model | Exit 2 visual % | Exit 2 flip % | Adaptive flip % | 8×8 µs | 14×14 µs | 16×16 µs |
|---|---:|---:|---:|---:|---:|---:|
| J | 91.66 | 76.52 | 82.88 | 192.16 | 546.53 | 722.74 |
| W | 89.82 | 79.73 | 83.49 | 172.40 | 500.42 | 658.14 |
| X | 90.30 | 67.74 | 67.86 | 156.80 | 434.49 | 574.27 |
| Y | 92.00 | 74.07 | 73.61 | 196.34 | 557.14 | 736.98 |
| Z | 90.72 | 73.87 | 79.76 | 194.45 | 547.76 | 721.33 |
| AA | 84.88 | 52.88 | 55.62 | 192.08 | 548.64 | 724.56 |

The last three columns use fixed four-pass synthetic batches of 128 on GPU 2, RTX 3090 at 250 W, BF16 autocast, five synchronized timing sweeps. Higher resolutions measure latency only. Z forms weight updates at runtime. No separate merged inference model was timed.

Y learned EMA injection gains of 0.821, 1.871 and 5.984. Its 0.50-point final frozen gain has an approximate paired 95% interval of −0.07 to +1.07 points. Its 9.26-point adaptive flip loss has an interval of −9.50 to −9.02. Intervals use per-image paired differences conditional on the fitted models. They do not account for training-seed uncertainty. Y merits a classification-specific follow-up. It failed the two-point exit-two spatial tolerance and did not improve label-free accuracy. X was fastest across grids but lost 1.48 points under label-free routing. W preserved spatial matching at the cost of classification. Z and AA provided no general advantage.

## Artifacts

[All budgets and metrics](results.csv) · [Paired intervals](paired.json) · [Training](training.json) · [Run IDs, hashes and convergence](provenance.json)

Each model directory contains raw sweeps and thresholds. Compare active-time AUC only within the same study because common horizons differ. The retained J checkpoint comes from compass-loop-v3. The two scientific groups are [W and X](https://wandb.ai/tidalpaladin/mjepa-cifar10/groups/compass-loop-v7) and [Y, Z and AA](https://wandb.ai/tidalpaladin/mjepa-cifar10/groups/compass-loop-v7-core). All weights remain local.

Run the diagnostics from the study parent with the locked environment. Copy the scripts to /mnt/data/compass-loop-v7, run prepare.py once per model name, and supply J's retained label-free reference caches, indices, thresholds and weights in reference/. Run score.sh with the model names on GPU 2. Run training.py, report.py and paired.py to regenerate the tables. The saved per-image evaluations support paired.py without re-extracting features.
