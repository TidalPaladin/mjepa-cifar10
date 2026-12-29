# Frozen J exit readouts

[Plan](PLAN.md) · [Fixed and adaptive measurements](results.csv) · [Exploratory controls](control.json) · [Routing latency samples](times.json) · [Fixed latency samples](fixed.json)

The pooled residual readout improved mean accuracy over the first two exits by 2.60 points over raw CLS. With the original label-free gate I at the 2.29 calibration target, the pooled readout gained 0.62 points over the linear readout (paired 95% interval +0.27 to +0.97). The CLS-only model gained 0.14 points. The learned patch readout recovered most of the transfer loss from applying a final-layer probe to early patch features. No candidate met all transfer, cost and spatial thresholds.

| Readout | Exit 1 | Exit 2 | Exit 3 | I probe | I fixed CLS | I fixed visual | I flip | I µs/image | S probe | S µs/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R Raw | 83.14 | 90.10 | 92.40 | 91.52 | 83.18 | 83.70 | 75.11 | — | 92.86 | — |
| L Original linear | 82.04 | 90.10 | 92.56 | 91.50 | 90.90 | 91.70 | 82.88 | 145.12 | 92.86 | 143.06 |
| C CLS MLP | 82.30 | 90.18 | 92.72 | 91.64 | 91.68 | 83.70 | 75.11 | 140.85 | 92.86 | 139.19 |
| P CLS and patch mean | 87.22 | 91.22 | 92.62 | 92.12 | 92.18 | 83.70 | 75.11 | 141.35 | 92.86 | 139.41 |
| D P plus patch MLP | 87.22 | 91.22 | 92.62 | 92.12 | 92.18 | 91.88 | 79.43 | 145.61 | 92.86 | 143.24 |

All figures except latency are percentages. Exit four was identical for all readouts, with 92.98% per-exit probe accuracy, 93.00% fixed CLS, 93.08% fixed visual, 80.00% mirrored retrieval and 185.41 µs/image. I used 2.336 loops and S used 2.371. D saved 21.46% of full time. Its fixed CLS and visual losses were 0.82 and 1.20 points. P keeps the original patch features exactly, so its weak fixed visual score measures cross-depth incompatibility. D adds 740,546 coefficients including the gate (2.45% of 30,208,128 encoder parameters). P with I uses 591,746 (1.96%). The linear readout has separate biases and a shared projection within each exit. C and P do not modify patches. D reuses P and separately predicts final patch features. All readouts leave the next pass unchanged.

## Exploratory control

After seeing P outperform C, fit evaluation probes on the raw patch mean and on raw CLS concatenated with the mean. The latter doubles the input width to 768. At the fast budget, mean alone gave 92.34% for I. Concatenation gave 92.70% for I and 93.08% for S, versus 93.20% at full depth. Returning the two vectors alongside the original linear-adapted patches took 145.88 and 144.06 µs respectively. The gate and patch readout are identical to L. The full-depth time above is the standard encoder reference and excludes concatenation. This control uses a wider evaluation head. It cannot directly replace a 384-wide CLS interface. These results warrant a held-out replication before generalizing beyond this checkpoint.

## Evaluation and reproduction

Use the frozen CIFAR checkout at 12a34a0 with J's seed-0 EMA checkpoint and the original j-label-free-exits-v1 feature shards, thresholds and weights. No pretraining, validation selection or official test use. Only the training caches entered fit.py. The saved I gate and its thresholds were fixed before this study. S alone uses the saved supervised confidence classifier and calibration from compass-exits-v1/reference. After locking the adapters, ridge probes use 40,000 training images for each exit and 45,000 for the fixed final readouts. Labels enter only the supervised reference and evaluation. Probe accuracy measures a separately fitted linear classifier on each readout. Earlier reports used raw exit classifiers, so use R for that comparison. Fixed transfer uses unchanged final classifiers at every exit.

All measurements use the same 5,000 held-out images. The controller runs on GPU 1 with synchronized BF16 encoder inference, FP32 adapters, resident batches of 512, three shuffled sweeps after warm-up and an RTX 3090 at 250 W. Timings include readouts and compaction and exclude the evaluation heads. Raw adaptive scores use the identical recorded routes without a separate latency measurement. Hook counts matched total loops for every policy. The original and flipped images route independently. The CSV gap subtracts the cosine to an unrelated flipped image at the same mirrored position. Paired intervals use the normal approximation across images, conditional on a single checkpoint, without correction for multiple comparisons. CSV differences use R for fixed exits and L for routed rows.

Run from the repository root with the study directory, research/diagnostics/j-label-free-exits-v1 and repository root on PYTHONPATH. Create /mnt/data/j-readout-v1. Run fit.py on GPU 1, hash the readouts and upstream weights, thresholds and indices before evaluation. Run run.py and check.py on GPU 1 with compilation enabled, and probes.py on GPU 2. Run results.py after both routing and probes complete. Then run control.py and concat.py for the exploratory controls. Live compaction was checked against the corresponding full batch features on the first 512 images. Minimum observed token cosine exceeded 0.99998.
