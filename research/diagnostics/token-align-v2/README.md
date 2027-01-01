# Token age and continuous alignment

[Registration](PLAN.md) · [Results](summary.csv) · [Paired intervals](paired.csv) · [Timing](dual_latency.csv) · [Input control](controls.csv) · [Sensitivity checks](audit.csv)

## Decision

Keep rank 32 for general sparse inference. Test age-specific maps where correspondence is critical. None of the new methods gained the required one point of mean foreground IoU against rank 32. With equal weight for J and G, each Oxford resolution and six unseen sparse paths, rank 64 gave the best mean IoU. Age gave the best mirror retrieval. Applying both age and strength added little. The weak spot benchmark did not distinguish the methods.

| Method | Oxford foreground IoU | Oxford mirror | CIFAR visual probe | CIFAR localization | Cost at batch 1 | Cost at batch 32 |
|---|---:|---:|---:|---:|---:|---:|
| Raw visual | 84.37 | 52.85 | 75.93 | 29.38 | reference | reference |
| Rank 32 | 85.90 | 56.08 | 89.90 | 37.75 | 1.82% | 0.83% |
| Rank 64 | 86.19 | 54.18 | 90.28 | 38.18 | 1.96% | 0.86% |
| Age | 86.16 | 57.88 | 89.91 | 41.10 | 5.31% | 3.15% |
| Strength | 86.10 | 56.46 | 89.85 | 39.98 | 3.23% | 1.20% |
| Both | 86.17 | 57.87 | 89.90 | 41.13 | 6.61% | 3.44% |

These are percentages. Each result uses a single seed per checkpoint. J and G share training history. Resolutions reuse images. Intervals in paired.csv use 2,000 bootstrap draws over images with paths paired, separately for each checkpoint and resolution. They exclude training and dataset uncertainty.

## Training and inference

Freeze the original J and continuation G and the existing linear token router. The teacher target for the maps is the same image at four dense visits. Match the previous 40k unlabeled CIFAR training images and four assigned budgets. Fit a reduced-rank residual on visual features per executed visit count, using the original ridge penalty and rank 32. There are 960k, 800k and 720k pairs for ages one, two and three. Age four or greater bypasses the age-specific correction. Independent of the age regression, estimate eight strength coefficients on the other 5k unlabeled training images, using least squares weighted by residual energy. Features are normalized age deficit, depth deficit, fraction of skipped visual updates, their products and quadratic terms. Clamp gains to [0, 1.5]. No labels in fitting. No official CIFAR test. These are output corrections only.

See age.py for exact dispatch. Baseline rank maps bypass dense three and above. New methods bypass dense four and above. The original pooled alignment is unchanged for all quality comparisons. The visual probe is trained at dense depth four. Unseen paths are 123-750, 1234-250, 1234-750, 1234-front, 1234-late and 12334-500. Digits give norm slots. Numeric suffixes keep the specified fraction in thousandths of remaining visual queries. Front and late use scaled count schedules in the v1 router. Sparse attention retains all global queries and dense keys and values.

## Higher-resolution transfer

Use the [Oxford-IIIT Pet dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) with 3,680 trainval and 3,669 test images. Resize full images to 56 or 64 pixels square with Lanczos and labels with nearest neighbor. This gives 14 and 16 grids for the existing 4-pixel patch encoder. Fit one linear foreground head per checkpoint and resolution on full-depth trainval features, weighted by valid foreground and background area per patch. Bilinearly upsample logits. Ignore uncertain trimap pixels in IoU. Pick the unrestricted peak for pointing. An initial pointing implementation masked uncertain pixels before the peak. Discarded that pass and recomputed both grids. Unrelated-image control shifts targets by half a test split. Seven test masks per grid had no foreground after resizing. Include them as zero in mean IoU. See audit.csv for the nonempty-only comparison.

For localization, add a Gaussian spot with 1.5 or 3 pixel FWHM and amplitude 0.5 or 1.5 times local standard deviation to paired images. Learn a separate linear patch detector from trainval, then score test clean and positive pairs. Report peak localization, image AUROC, and descriptive sensitivity at the fifth percentile upper tail of clean scores. This is an ROC diagnostic without a deployed threshold. Weak AUROC was about 50% and weak sensitivity about 5% at 5% false positives for every method. The input-only contrast baseline also failed. A grayscale diagnostic supplied the true location and sign scored about 69–70% weak AUROC. This privileged diagnostic cannot serve as a detector. CIFAR signal scores use the earlier, different synthetic suite. No claim of clinical sensitivity or equivalence.

## Latency and reproducibility

Measure complete GPU-resident inference with BF16 autocast on two RTX 3090 GPUs at 250 W. Use the median of three shuffled trials of 31 CUDA graph replays per cell. Compare each corrected dual readout to raw pooled and visual outputs on the same path. Costs aggregate four timed paths, two checkpoints and two resolutions. The age implementation evaluates three low-rank residuals and masks outputs. It has not been optimized. Accuracy applies maps in FP32 to rounded BF16 features.

Run from the CIFAR checkout. Copy scripts to a writable output directory. Include the checkout and research/diagnostics/{deploy-v1,j-label-free-exits-v1,compass-drop-v2,token-align-v1} in PYTHONPATH, in that order. Use the v1 caches and CIFAR10_ROOT. Put Oxford images.tar.gz and annotations.tar.gz under pets in the output directory. Run prepare.py to verify both checksums and create tensors. For each arm run fit_age.py, check.py, cifar.py, pets_eval.py and timing.py with arguments J j or J g. Run controls.py and summary.py with J j, then audit.py and time_report.py without arguments. Checkpoints, projections, evaluation heads and per-image results remain local. Only aggregate results and scripts are committed.
