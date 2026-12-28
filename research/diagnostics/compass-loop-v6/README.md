# Compass loop depth and placement

All rows use seed 0 and 400 epochs. A, I and J use retained checkpoints. T, U and V each completed 17,400 updates. All comparisons use the CIFAR-10 training split with 45,000 training and 5,000 validation images. The official test set was unused.

| Encoder | Parameters | Peak / final (%) | Minutes to 87.685% / total | Peak GiB | Median optimizer ms | Full µs/image |
|---|---:|---:|---:|---:|---:|---:|
| A independent | 30,206,592 | 92.86 / 92.56 | 52.25 / 172.62 | 8.74 | 18.27 | 110.46 |
| I shared | 16,027,776 | 91.76 / 91.76 | 72.45 / 169.35 | 8.47 | 12.24 | 113.37 |
| J shared, wide FFN | 30,208,128 | 93.40 / 93.38 | 80.54 / 228.84 | 11.34 | 16.55 | 183.82 |
| T independent, wide FFN | 58,567,296 | 92.54 / 92.02 | 76.02 / 232.07 | 11.89 | 25.92 | 183.81 |
| U six prefix blocks | 20,754,048 | 91.84 / 91.76 | 77.36 / 171.33 | 8.56 | 14.28 | 113.81 |
| V four prefix and two suffix blocks | 20,754,048 | 91.38 / 91.38 | 68.19 / 169.82 | 8.56 | 14.08 | 114.77 |

Validation occurs every ten epochs. Times use the first recorded crossing. Optimizer tensor storage from the restored checkpoints was 275,466,928 bytes for T and 123,679,376 each for U and V. No sampled JEPA loss exceeded twice the preceding 20-sample median. T had the highest recorded gradient maximum (11.32, p99 1.53). All logged metrics and restored tensors passed finite checks.

## Frozen features

Values are percentages except for the cosine gap. CLS and visual scores use centered ridge classification. The visual feature is the mean of all 64 patches. The flip score is nearest-neighbor retrieval of the correct mirrored patch across all 64 candidates. The gap subtracts the cosine at that mirrored location in an unrelated image from the true match cosine.

| Encoder | EMA block 8 visual | EMA block 12 CLS / visual | Online block 12 CLS / visual | EMA flip 8 / 12 | EMA gap 12 |
|---|---:|---:|---:|---:|---:|
| A | 83.72 | 92.70 / 93.04 | 91.78 / 92.12 | 52.10 / 36.11 | .340 |
| I | 89.80 | 91.44 / 91.96 | 91.00 / 91.58 | 82.43 / 78.28 | .475 |
| J | 91.58 | 93.00 / 93.08 | 92.32 / 91.84 | 84.56 / 80.00 | .572 |
| T | 83.34 | 92.48 / 92.48 | 91.96 / 92.20 | 65.29 / 44.21 | .496 |
| U | 88.88 | 91.68 / 91.58 | 90.96 / 90.62 | 64.76 / 71.06 | .447 |
| V | 86.70 | 91.96 / 91.88 | 91.38 / 91.16 | 61.47 / 59.05 | .403 |

## Decisions

All three preregistered claims failed. J beat compute-matched T by 1.36 final points with 48.4% fewer encoder parameters. J's EMA visual advantage was 0.60 points (paired image bootstrap 95% interval −0.06 to 1.26), while T led the online visual probe by 0.36. The strongest J advantage was spatial retrieval. The flip diagnostic alone cannot establish downstream dense-task performance.

V gained 0.30 EMA visual points over U (−0.34 to 0.94) but lost 0.38 final points and 12.01 flip points. U and V trailed A by 0.80 and 1.18 final points. None of T, U and V passed the separate promotion rule. A remains the fastest to target. J is the strongest candidate for replication if spatial features matter. At two iterations V retained 91.08% at 96.61 µs/image versus its remeasured 91.40% at 114.77 µs/image at three. These are fixed budgets. Input-dependent routing was not measured.

## Reproduction

Run from the study repository root using its locked environment and retained run directories in tvpaths.sh. Adjust local roots if needed. Run check.py for gradients and block order. Pass the six trusted run directories to probe.py, then run `zsh research/diagnostics/compass-loop-v6/tvtime.sh a i j u v t`. Run analysis.py and paired.py to rebuild the CSVs. Per-image scores are kept locally. The bootstrap uses 20,000 paired resamples conditional on fitted probes and weights. It excludes training seed variation.

Block 8 counts executions and uses parameter-free layer normalization. Block 12 uses the model's final norm. Ridge uses 0.01 times the mean covariance eigenvalue. See dense.csv for both encoders and layers, centroid accuracy, geometry and unrelated controls. Timing uses EMA weights, the trained online classifier and resident BF16-autocast batches of up to 512 on GPU 2 at 250 W. Reported time is the median of three synchronized validation sweeps divided by 5,000. Minor differences from logged validation are possible. See timing.csv for all budgets and curves.csv for validation history.
