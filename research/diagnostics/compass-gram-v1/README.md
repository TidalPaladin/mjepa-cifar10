# Gram anchoring on the J encoder

See the compass-gram-v1 plan in research/LOG.md and the three corresponding study files. All comparisons use J's frozen checkpoint as a reference. The lightweight runs remove the snapshot encoder. The AB snapshot control restores the omitted reference update and checkpoint state in the CIFAR trainer. All runs use the same final EMA features for the online probe and unchanged JEPA prediction targets.

## Measurements before launch

Run bench.py with one RTX 3090 at 250 W, PyTorch 2.15.0+cu132, Dynamo enabled. Each measurement uses random resident FP32 inputs, 384 features, half of each grid visible, seed 0, 8 warmups and 40 CUDA events. The batch varies by grid and stays constant across methods within a grid. The backward rows include the forward pass and gradient with respect to student features. Memory is the peak increase over resident tensors. The reference is the existing compiled signed Gram MSE. The dual row forces eager feature-space products. The ema_first row is the common kernel for AC, AD and AE. The compiled kernel uses feature products above 768 visible tokens. CKA has a corresponding centered feature-space path. The local loss averages over undirected visible eight-neighbor edges per image. No encoder timing is included.

bench.csv reports compiled variants. bench-eager.csv records the first run with the online kernels in eager mode and the same compiled reference. To reproduce the latter import geometry instead of compiled_geometry. Direct and feature-space values and input gradients must agree for random inputs. The identity is valid for signed similarities. It can lose precision at very small errors. The training grid uses token-space products.

grad.py uses the same 64 training images and resets the RNG for two forwards so each backward can release its buffers. It compares the norm and cosine of encoder gradients from each Gram term with the remaining pretraining objective. AB synchronizes the initial weights and exercises its active loss. This diagnostic checks the code path, and cannot predict the gradient scale after 200 epochs.

verify.py reads each retained checkpoint, restores all model components, optimizer and scheduler, compares weights, checks finiteness and repeats a seeded prediction. Use the complete study identifier as the first argument.

## Decision

Retain J as the general baseline. AG is the strongest spatial candidate. It matches only neighboring visible patches against the existing first-pass EMA features. It needs no extra encoder or snapshot schedule. The unit-weight run trades away too much semantic accuracy for general use. Test a lower fixed weight before adding a scheduler. Keep a no-training alternative in the comparison by using J's first exit for dense features and its final exit for global features.

All rows use the last EMA checkpoint, one seed, 400 epochs and 17,400 updates. J is the saved control. The frozen global column uses a ridge classifier on the average of CLS and mean visual features. Mirror measures correct patch retrieval after horizontal reflection. AUROC is multiplied by 100. Sensitivity and specificity use a threshold fitted to 2,500 calibration negatives at nominal 95% specificity. Localization is the fraction of all positive images with the highest-scored patch inside the signal mask. Response is the fraction of normalized feature change energy inside that mask.

| Target | Online final | Active min | Frozen global | Visual | Mirror | AUROC | Sens. | Spec. | Localization | Response |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| J baseline | 93.38 | 228.84 | 93.02 | 93.04 | 80.01 | 61.05 | 17.64 | 94.22 | 40.38 | 57.18 |
| AB snapshot | 92.38 | 259.63 | 92.00 | 92.14 | 48.89 | 63.52 | 21.42 | 93.52 | 43.30 | 68.04 |
| AC final EMA | 73.52 | 230.69 | 75.36 | 75.56 | 50.51 | 57.31 | 14.68 | 92.92 | 34.32 | 71.31 |
| AD early EMA | 86.80 | 231.51 | 87.02 | 87.64 | 76.94 | 63.41 | 20.48 | 94.44 | 44.56 | 83.01 |
| AE student | 44.98 | 230.26 | 56.04 | 53.04 | 25.27 | 60.23 | 16.80 | 94.32 | 36.34 | 57.85 |
| AF centered | 51.06 | 230.57 | 60.72 | 58.72 | 5.49 | 60.32 | 16.24 | 94.70 | 37.44 | 90.16 |
| AG local | 89.94 | 231.60 | 90.00 | 90.26 | 86.71 | 68.15 | 28.28 | 94.80 | 50.54 | 74.36 |
| AH CKA | 53.42 | 230.07 | 62.90 | 60.86 | 12.90 | 62.38 | 20.14 | 94.42 | 41.40 | 86.89 |

### Interpretation

- AG improved AUROC by 7.10 points (paired 95% interval 6.47 to 7.73), localization by 10.16 (8.78 to 11.54) and mirror retrieval by 6.70. Global accuracy fell by 3.02 points (loss of 2.31 to 3.73) and the mean visual probe lost 2.78. Training took 1.2% longer. Time to 87.685% rose from 80.54 to 156.51 active minutes.
- At exactly 95% empirical specificity, sensitivity rose from 16.26% to 28.14%. This retrospective ROC comparison does not provide a deployable threshold. In the 840 small, low-amplitude cases, AUROC increased from 52.05 to 54.68. Calibrated sensitivity gained only 1.43 points (−0.86 to 3.71). Both boundary strata gained more than 7 AUROC points. A separate local CNN control achieved 68.65 overall AUROC.
- J at exit one already reached 66.16 AUROC and 47.02% localization. AG at exit two reached 69.09 and 52.32%. These are independently trained readouts. Joint downstream use of early dense and late global features remains untested.
- AB had the smallest global loss among the anchors, 1.02 points. It reduced mirror retrieval by 31.12 points. It took 13.5% longer overall and 26% longer during the active half. Its early crossing of 87.685% preceded activation and cannot be attributed to the loss.
- AD improved localization but lost 6.00 global points. AC and AE show that reuse of final EMA or detached early student features alone was insufficient. AE lost 26.10 online points from peak. AF had 90.16% response concentration despite only 5.49% mirrored retrieval. Its maximum logged gradient norm reached 50.38 versus 2.17 for J. Concentration alone is an unreliable selection metric.

- AH increased response concentration to 86.89% but reduced frozen global accuracy to 62.90% and mirror retrieval to 12.90%. Its maximum logged gradient norm reached 23.43.

### Costs

Median forward plus backward loss time in milliseconds and incremental peak allocation in MiB. Compare within each grid. Local changes the objective. The optimized signed loss retains the reference objective.

| Grid | Batch | Reference | Optimized signed | Local |
|---|---:|---:|---:|---:|
| 8 | 512 | 1.191 / 82 | 1.207 / 82 | 1.008 / 50 |
| 14 | 167 | 0.888 / 86 | 0.897 / 86 | 1.634 / 49 |
| 16 | 128 | 0.834 / 88 | 0.836 / 88 | 1.663 / 49 |
| 32 | 32 | 2.331 / 112 | 2.309 / 112 | 1.684 / 49 |
| 64 | 8 | 8.003 / 288 | 2.306 / 109 | 1.836 / 49 |

The local implementation uses less memory at every size. It takes longer at 14 and 16. At 64 the feature-space identity delivers a 3.47× signed-loss speedup. The crossover depends on feature width and hardware.

J carried an inactive snapshot. For a clean cost control, isolated.py removes it from J0. Three randomized repeats on one 250 W RTX 3090 used 512 synthetic images, five warmups and 20 timed JEPA forward and backward passes per condition. The median of medians was 367.46 ms for J0, 366.33 for AG and 461.26 for active AB. Peak allocation was 10,942, 10,971 and 11,091 MiB respectively. The small AG timing difference is within run variation. AB alone keeps an additional 115.25 MiB reference. The isolated test excludes data movement, optimizer and EMA updates. Training times include these operations.

### Protocol and reproduction

AB freezes the EMA at epoch index 100, starts the loss at 200 and refreshes at 300. The CIFAR trainer now updates and checkpoints this reference. AC–AH use a detached target at unit weight from the start. AC uses final EMA tokens. AD uses first-pass EMA tokens. AE uses first-pass student tokens. AF centers the early EMA features before normalization. AG uses visible eight-neighbor pairs. AH uses centered kernel alignment on normalized features. The student uses final visible context tokens. All preserve the conventional prediction target, shared projections, independent iteration norms and LayerScale, and hybrid NorMuon. No inference path changed.

Use the project environment from the repository root. Set CIFAR10_ROOT to the data directory and add the project root, research/diagnostics/deploy-v1 and research/diagnostics/j-label-free-exits-v1 to PYTHONPATH. Run evaluate.py J with the run directory as the second argument for each checkpoint. Run analyze.py after all checkpoints. The local scripts use the retained deployment pairs in /mnt/data/deploy-v1 and the output root /mnt/data/compass-gram-v1. The source revisions for MJEPA and ViT are 8cd62e633355b3a390742dd398517340cfd1176b and a47e1536e303173bfd5f6b6736db6c0f97223eed. The study manifests and research log record the trainer revisions.

Use 40,000 training IDs for ridge probes and 5,000 held-out validation IDs. H0 fits independent patch classifiers for the four exits on 10,000 synthetic training pairs. Calibration and validation are disjoint. Intervals are pointwise normal approximations over paired validation sources, using paired placement influences for AUROC. They exclude seed, fitting and calibration variability. No official test data or clinical images were used. Synthetic detection results cannot establish clinical performance.

See frozen.csv and paired.csv for all exits, signals.csv and strata.csv for subgroup results, and roc_points.csv for matched specificity. See training.csv for time to target, peak memory and gradient metrics. The efficiency.csv columns average linearly interpolated accuracy over common observed step and active-time intervals. The original curves are in curves.csv. The predeclared gates require at least +2 AUROC, +3 sensitivity, +3 localization and +5 response points, at most 0.3 global and 0.5 visual points lost, and at most 5% extra active time for lightweight candidates. No run passed all gates.
