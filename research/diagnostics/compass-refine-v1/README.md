# Recurrent refinement of pretrained A

## Decision

Keep conventional continuation R0. R3 learned to use the extra pass. Its final online accuracy improved by 0.54 percentage points over its own 12-block path (paired 95% interval +0.09 to +0.99). However, the 16-block path finished 0.36 points below matched R0 (−0.69 to −0.03) and 0.10 below the original A. The 12-block path lost 0.64 points versus A and 0.90 versus R0. This misses both the +0.30 improvement and the 0.30 original-path loss limits. The 16-block visual probe met the 0.50 point loss limit versus R0. No further runs are scheduled.

![Validation accuracy by active time](continuation.svg)

## Full continuation

| Budget | Online | Frozen CLS | Visual | Combined | Mirror | Signal AUROC | Sensitivity at matched 95% | Localization |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A, 12 | 92.56 | 92.60 | 93.04 | 92.90 | 36.11 | 64.43 | 20.78 | 45.54 |
| R0, 12 | 92.82 | 92.86 | 92.90 | 93.04 | 34.94 | 64.61 | 20.88 | 45.76 |
| R3, 12 | 91.92 | 91.88 | 92.12 | 92.18 | 29.39 | 64.37 | 21.56 | 45.84 |
| R3, 16 | 92.46 | 92.66 | 92.64 | 92.80 | 33.05 | 64.80 | 20.58 | 46.44 |

Percentages, with AUROC multiplied by 100. A comes from the pre-conversion diagnostic sweep. Comparisons use identical validation IDs. R3 gained 0.62 points on the refitted combined probe relative to its own short path. Against R0 it lost 0.24 (−0.52 to +0.04). The small improvements in AUROC (+0.19) and localization (+0.68) came with lower matched sensitivity (−0.30), mirrored correspondence (−1.88) and weak-signal AUROC (53.22 versus 53.42). The synthetic signals do not establish clinical performance.

| Measure | R0 | R3 |
|---|---:|---:|
| Peak online accuracy (%) | 92.90 | 92.68 |
| Minutes to recover 92.56% | 7.58 | 17.74 |
| Active minutes | 23.75 | 27.31 |
| Images per second | 1,563 | 1,359 |
| Peak allocated MiB | 8,837 | 10,338 |
| Optimizer state MiB | 154.14 | 154.29 |
| Mean accuracy over shared active time (%) | 92.60 | 92.32 |
| Mean accuracy over shared update range (%) | 92.60 | 92.34 |

Both started above 87.685% and 90%. Recovery uses the first post-conversion epoch that regained A's score. R3 added 18,944 parameters, approximately 0.063% of A, but took 15.0% longer and used 17.0% more peak memory. Both ran 2,175 updates. The matched comparison does not establish the cost versus training a 16-block encoder from scratch.

## Frozen-projection screen

| Run | Trainable backbone subset | Online | Combined | Visual | Signal AUROC |
|---|---|---:|---:|---:|---:|
| P0 | Original norms and LayerScale | 91.86 | 92.26 | 92.36 | 64.43 |
| P1 | Added norms including Q/K | 91.12 | 91.66 | 91.62 | 64.09 |
| P2 | Added LayerScale | 91.00 | 91.58 | 91.66 | 64.12 |
| P3 | Both | 91.14 | 91.70 | 91.76 | 64.19 |
| P4 | Time embedding | 91.10 | 91.48 | 91.58 | 63.94 |
| P5 | Modulation and initially closed gates | 91.78 | 92.02 | 92.22 | 64.33 |
| P6 | Continuous modulation | 91.20 | 91.60 | 91.72 | 64.13 |

All seven ran 870 updates. No run recovered A's starting validation accuracy. P0 uses 12 blocks. P1–P6 use 16 in the table. Their 12-block combined probes all scored 91.98%. P5 learned small per-channel gates with branch mean absolute values between 0.0056 and 0.0174. It gained only 0.04 points over its short path. P6 uses four Fourier features at one added pass index, so the screen cannot establish generalization across indices.

Projection tensors were unchanged in all P runs. Original student encoder weights were unchanged in P1–P6. The conventional EMA continued to move toward this frozen student. After 870 updates the original EMA encoder weights differed from the source EMA by 11.97% in relative L2 norm and from the source student by only 0.00022%. A zero-learning-rate diagnostic with 43 EMA updates reduced A's online accuracy from 92.56% to 91.98%. This limits interpretation of the frozen screen. It does not explain away the matched R3 versus R0 result. If revisited, isolate the choice of checkpoint initialization and preserve the original path explicitly before screening more architectures.

## Methods

Reused A from compass-init-v1/pretrain-d-orthogonal-seed0, SHA-256 3691138860c1e49cc241e5592384028f54923581c2e73e41dadd157022597c11. Started from step 17,400, epoch index 399. Restored both encoders and predictor. Transferred optimizer state by existing parameter identity, excluding frozen tensors. Newly added tensors start without moments. Steps in the new scheduler and checkpoints are local to continuation. The lifetime step is logged separately. The conventional EMA uses momentum 0.98 throughout. No Gram reference or loss. The detached classifier trains in all cases.

Repeat blocks 5–8 once after the first eight blocks. Interpolate at the end of the entire extra pass, then run blocks 9–12 once without depth rescaling. Clone norm and LayerScale tensors separately for student and teacher. Increase gain from zero at conversion to 0.1 at epoch one and 1.0 at epoch ten, except for P5's learned gates. Full training updates shared parameters once per optimizer step. Use the short budget by requesting iterations=1 on the converted encoder. A zero gain still incurs compute.

The 10%, 5%, 2.5% and 1% control-only smoke runs scored 92.10%, 92.22%, 92.16% and 92.06%. None passed the provisional 92.26% smoke threshold. Following the EMA-only check, selected 5% before any candidate training and recorded the exception. Peak NorMuon and AdamW rates were 0.0002 and 0.0001. The first 5% of updates warm up from 10% of peak and cosine decay finishes at 1%. Single-epoch controls have a shorter schedule than the scientific trials. No per-candidate rate tuning. No multi-seed confirmation or official test evaluation.

Use the project environment with the project root, research/diagnostics/deploy-v1 and research/diagnostics/j-label-free-exits-v1 on PYTHONPATH. Set CIFAR10_ROOT to the data directory. Run eval_model.py A with the run directory as the next argument. Store outputs beside the script in a writable copy. Run report.py, drift.py and plot.py from the project root. The timing script uses the final R0 and R3 checkpoint paths. The preceding deployment study supplies the saved source order and synthetic pairs. Source hashes, tracker IDs, active times, gradient maxima, drawdown and common-window AUC averages are in training.csv. All checks used GPUs 1 and 2 at 250 W. MJEPA 8cd62e633355b3a390742dd398517340cfd1176b and ViT a47e1536e303173bfd5f6b6736db6c0f97223eed were unchanged.

The readouts use EMA features, 40,000 training examples for ridge probes and 5,000 validation images. Combined means the average of CLS and mean visual features. The signal readout uses 10,000 training and 2,500 calibration pairs, then 5,000 matched validation pairs. Its four independent slots repeat the available budgets. F1 is 12 blocks and F2 is 16 when available. The remaining slots are duplicates. Ignore their inherited loop counters. Sensitivity in paired.csv uses thresholds from calibration negatives. The sens95 and sens99 columns in exits.csv use empirical validation ROC points for retrospective comparisons. Localization measures whether the top patch intersects the signal regardless of threshold. Paired intervals condition on fitted probes, thresholds and one training seed. They use paired source-image differences and paired AUROC placement influences, with no multiple-comparison adjustment.

## Fixed-budget measurements

Median CUDA graph replay in milliseconds for the EMA encoders on GPU 1 at 250 W. The last two columns use R0 as reference. Use latency.csv for ordinary execution and incremental memory. Used resident synthetic images with BF16 autocast and weight cache disabled, five warmups before capture, three per mode and 20 timed samples. Excludes transfer, classification and graph capture. Dense and half-visible indexed R3 gradients were finite on all three grids, and all added trainable tensors received gradients. Fixed-budget graph replay matched direct execution. CPU full-graph capture and strict export used a reduced-width test encoder. No adaptive policy was trained.

| Grid | Batch | R0 | R3 short | R3 long | Short change | Long change |
|---|---:|---:|---:|---:|---:|---:|
| 8 | 1 | 1.206 | 1.205 | 1.572 | -0.1% | +30.3% |
| 8 | 32 | 4.489 | 4.453 | 5.929 | -0.8% | +32.1% |
| 8 | 512 | 60.211 | 60.130 | 79.578 | -0.1% | +32.2% |
| 14 | 1 | 1.285 | 1.285 | 1.677 | +0.0% | +30.5% |
| 14 | 32 | 11.347 | 11.192 | 14.879 | -1.4% | +31.1% |
| 14 | 512 | 169.422 | 168.790 | 223.846 | -0.4% | +32.1% |
| 16 | 1 | 1.366 | 1.369 | 1.791 | +0.2% | +31.1% |
| 16 | 32 | 15.400 | 15.402 | 20.690 | +0.0% | +34.4% |
| 16 | 512 | 227.527 | 227.384 | 302.321 | -0.1% | +32.9% |
