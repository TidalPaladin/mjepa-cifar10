# Compressing J's global readout

[Plan](PLAN.md) · [All budgets, paired differences and latency](results.csv) · [Raw timing sweeps](times.json)

For new heads, average raw CLS and the mean of the raw visual tokens at the selected exit. This gives a 384-wide vector with no new coefficients. For a frozen final CLS head, the best tested alternative was ridge regression to the final CLS, with a larger storage cost. Keep the original patch adapter separate. No architecture changes or new pretraining.

| Readout | Width | Exit 1 | Exit 2 | Exit 3 | Exit 4 | I | S | I unchanged head | I µs/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Concatenation | 768 | 88.22 | 92.14 | 92.94 | 93.20 | 92.70 | 93.08 | — | 145.91 |
| CLS | 384 | 83.14 | 90.10 | 92.40 | 92.98 | 91.52 | 92.86 | 83.18 | 146.12 |
| Mean patch | 384 | 87.14 | 91.56 | 92.50 | 92.96 | 92.34 | 92.84 | 61.74 | 145.81 |
| Average | 384 | 87.08 | 91.52 | 92.88 | 93.00 | 92.50 | 92.90 | 86.48 | 145.75 |
| Shared PCA | 384 | 87.16 | 91.50 | 92.80 | 92.94 | 92.40 | 92.84 | — | 146.25 |
| Per-exit PCA | 384 | 87.68 | 91.68 | 92.74 | 93.02 | 92.40 | 92.92 | — | 146.14 |
| Split PCA | 384 | 87.32 | 91.58 | 92.88 | 92.90 | 92.26 | 92.80 | — | 146.17 |
| Rotated PCA | 384 | 87.68 | 91.68 | 92.74 | 93.02 | 92.40 | 92.92 | 90.98 | 146.32 |
| Ridge to final CLS | 384 | 87.78 | 91.30 | 92.66 | 92.98 | 92.12 | 92.86 | 92.14 | 145.93 |
| Rank-64 residual | 384 | 86.74 | 91.08 | 92.60 | 92.98 | 92.14 | 92.86 | 91.92 | 146.10 |

All accuracies are percentages. I uses label-free prototype entropy and S uses the previously calibrated supervised confidence reference. At the 2.29 target they averaged 2.336 and 2.371 passes. Averaging lost 0.20 points against concatenation for I (95% paired interval −0.56 to +0.16), within the point-estimate tolerance but insufficient to establish equivalence. Averaging retained a 0.40-point gap to S. It saved 22.4% relative to its own four-pass timing. The global vector is half as wide. Encoder compute, dense output size and inference latency barely change.

The gate and linear patch adapter use 592,514 coefficients, or 1.96% of J's 30,208,128 encoder parameters. All fitted projections exceed the 2% total overhead target. Ridge adds 885,888 coefficients for three exits. Rank-64 adds 222,336. Split PCA stores dense block-diagonal matrices in this implementation. Rotated PCA aligns principal components to final CLS by orthogonal Procrustes. Rotation preserves pairwise distances and fitted classifier decisions. PCA coordinates without alignment have no natural mapping to the existing head.

## Method

Frozen seed-0 EMA checkpoint from compass-loop-v3. All transforms used the first 25k shuffled training examples from j-label-free-exits-v1 without labels. Thresholds, reference heads and routes were reused unchanged. Projection weights and route hashes were locked before evaluation. Fitted ridge probes used the same 40k training examples per exit as the previous concatenation control. The unchanged probe is the saved 45k final CLS ridge classifier. No official test data. The 5,000-image validation set reproduced every saved 768-wide classification decision at the fast budget and full depth. Intervals condition on one checkpoint and use paired normal approximations without multiple-comparison correction.

GPU 1 measured physically compacted inference with resident batches up to 512, BF16 encoder, FP32 projection, patch readout and output scatter. Three randomized synchronized sweeps followed a validation sweep. Report the median. Timings exclude downstream evaluation classifiers. Full-depth uses the same execution harness with four passes. Counts agreed for all 5,000 images and all ten readouts, with core invocations verified by hooks. The first batch had bit-identical patch outputs within each policy. Thus the earlier linear patch metrics apply, including 82.88% mirrored retrieval for I. This does not establish cross-domain dense task accuracy.

## Replay

Use the frozen CIFAR checkout and cached inputs from j-readout-v1. Set PYTHONPATH to this directory, the j-readout-v1 and j-label-free-exits-v1 diagnostic directories, and the repository root. Run fit.py on GPU 2. Hash weights and the four upstream artifacts listed in locked.sha256 before running score.py on GPU 2 or latency.py on GPU 1 with compilation enabled. Run verify.py and report.py. All output goes to /mnt/data/j-compress-v1. The original model and data stay local.
