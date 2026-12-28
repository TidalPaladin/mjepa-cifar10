# Frozen J — label-free exit policies J–M

[Plan](PLAN.md) · [Full results](comparison.csv) · [Timing sweeps](timings.csv) · [Allocation diagnostic](allocation.csv)

The encoder is the same four-loop J checkpoint throughout. Here J–M identify stopping policies. S uses the saved supervised confidence thresholds with the same adapters, and I is the previous label-free prototype entropy baseline. A always runs four loops. Each numeric suffix gives a target mean budget on the calibration subset. The table gives actual measurements at the 2.29-loop target.

| Policy | Classification % | Fixed CLS % | Fixed visual % | Flip match % | Loops | µs/image |
|---|---:|---:|---:|---:|---:|---:|
| A Full | 93.40 | 93.00 | 93.08 | 80.00 | 4.00 | 185.0 |
| S Supervised | 93.22 | 92.82 | 92.64 | 79.80 | 2.29 | 139.9 |
| I Prototype entropy | 91.70 | 90.90 | 91.70 | 82.88 | 2.34 | 144.7 |
| J Marginal gain | 91.68 | 91.18 | 91.42 | 85.11 | 2.31 | 141.2 |
| K Neighborhood stability | 91.62 | 91.18 | 91.50 | 85.07 | 2.33 | 143.6 |
| L Prototype stability | 91.10 | 90.36 | 90.96 | 82.29 | 2.31 | 142.1 |
| M L with patch safeguard | 91.14 | 90.38 | 91.18 | 83.37 | 2.29 | 144.0 |

## Interpretation

None passed all the prespecified criteria. J matched I within one correct image and retained more flip matches. K produced similar results. Their decisions clustered around two and three passes. L varied depth more widely, but switching to predicted prototype stability lost 0.60 classification points relative to entropy. M improved on L by 1.09 points in flip matching and 0.22 points in fixed visual transfer. M requires 618,054 stored coefficients including the prototype bank, above the 2% cap. All other J–L policies fit the cap.

At the 3.08 target, K reached 92.74% classification and 92.96% fixed visual with 3.15 loops. L reached 92.86% and 92.64% with 3.12 loops. The I control reached 92.98% and 92.68% with 3.09 loops. The more conservative K configuration reached 93.28% with just 1.89% time saved. No claim of statistical equivalence or domain generality follows from this screen.

Post-hoc diagnostic. For a fixed set of exit frequencies the expected accuracy of randomly assigning images is the weighted average of the four fixed classifier accuracies. At the fast budget S gained 4.75 points over its own random assignment, I gained 1.49, J 0.86, K 0.79, L 1.13 and M 0.85. Each policy has a different exit mix. The gain measures selection within that mix. Every routed correctness vector matched the saved fixed-exit predictions indexed by actual loop counts.

## Methods and reproducibility

Use the locked environment of the CIFAR checkout at 6d7e738 with the updated diagnostic scripts. The ViT and MJEPA commits are bec2549 and fe06959. See the [original study](../j-label-free-exits-v1/README.md) for cached features and split indices. Training accesses only those unlabeled cache shards and frozen adapters. The original indices follow the established stratified partition. Three disjoint subsets of 25,000, 15,000 and 5,000 examples support reference construction, gate training and threshold calibration. The supervised classifiers enter only for the S reference and evaluation. No test data was used. All methods stop by loop four. The fitting script seeds the PyTorch RNG with zero. K uses the bank only during training. L and M share 64 prototype centers across exits. Their gate inputs include the current CLS vector, top cosine, top-two margin and softmax entropy. M reuses the first study's patch regression head. The per-exit classifiers for classification read raw features at the observed exit. The fixed ridge probes and spatial diagnostics consume adapted tokens. The same fixed full-depth probes apply to all cases.

Run from the CIFAR checkout root with PYTHONPATH set to the absolute directory of the first study's diagnostic scripts. Use the training script on GPU 1 and hash weights and thresholds before evaluation. Run run.py and then run.py large on GPU 2. Run run.py evaluate on GPU 1 after primary output capture. Run report.py and allocation.py, then plot.py with Matplotlib 3.11.2. Logs and artifacts reside under /mnt/data/j-label-free-exits-v2. Inputs include the prior frozen J checkpoint, first study cache and supervised probe bundle. Replaying the pipeline requires the local dataset and these retained files.

Times are medians of three synchronized, randomized sweeps after warm-up. Measurements include the encoder, adapters, stopping decisions, compaction and dense-output scatter. They exclude transfer and downstream decoding. The first recurrent block records the number of active images to verify total work. The main protocol uses 5,000 validation images at batch 512. The other grids and batches use the same 480-example subset with resizing and unchanged thresholds. Larger grids test execution cost only. Images are independently routed after flipping. The unrelated-image cosine control uses the same mirrored positions. The CSV gives normal-approximation paired 95% intervals for image-level differences, conditional on one seed and without multiple-comparison correction.

## Timing transfer

At batch 128 the fast J setting saved 17.49%, 18.21% and 16.75% at 8, 14 and 16 grids. Corresponding K savings were 12.07%, 15.69% and 15.78%. J remained faster than full depth at batch 32 across all three grids. L and M were slower than full depth at batch 32 on the 8 and 14 grids. These are measured results for a single GPU and fixed thresholds. The fast J gap to S was −1.54 points (paired 95% interval −2.13 to −0.95) on native-resolution classification. Its difference from I was −0.02 points (−0.50 to +0.46). Replaying A, S and I confirmed their original exit counts and classification decisions.

## Reproduction commands

From the CIFAR checkout root after the first study, use the following commands. Keep training and evaluation on separate invocations. The weights, thresholds and cached inputs are identified by their hashes. Scripts expect trusted local study artifacts.

```sh
export PYTHONPATH="$PWD/research/diagnostics/j-label-free-exits-v1"
export OMP_NUM_THREADS=2
p=research/diagnostics/j-label-free-exits-v2
d=/mnt/data/j-label-free-exits-v2
mkdir -p "$d"
sha256sum -c /mnt/data/j-label-free-exits-v1/locked.sha256
sha256sum -c /mnt/data/j-exits/probes/checkpoint.sha256
CUDA_VISIBLE_DEVICES=1 .venv/bin/python "$p/train.py"
CUDA_VISIBLE_DEVICES=2 .venv/bin/python "$p/run.py"
CUDA_VISIBLE_DEVICES=2 .venv/bin/python "$p/run.py" large
CUDA_VISIBLE_DEVICES=1 .venv/bin/python "$p/run.py" evaluate
.venv/bin/python "$p/report.py"
.venv/bin/python "$p/allocation.py"
uv run --no-project --with matplotlib==3.11.2 python "$p/plot.py"
```
