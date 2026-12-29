# Direct alignment of recurrent exits

Reject both candidates for general-purpose use. Two seed-0 runs reproduced J's four-pass layout and retained the final JEPA objective. A cosine loss of weight 0.1 aligned each of the first three CLS outputs with the detached final CLS on the same masked view. Dense added the same weight for the mean over corresponding visible patches. Registers were excluded. All results use CIFAR-10 validation data.

[Study and decision criteria](../../studies/compass-exits-v1.yaml) · [All exits and policies](comparison.csv) · [Training metrics](training.json)

| Frozen EMA model | CLS 1 | CLS 2 | CLS 3 | CLS 4 | Visual 2 | Flip 2 | Matched cosine gap 2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| J | 83.14 | 90.10 | 92.40 | 92.98 | 91.66 | 76.52 | 0.579 |
| CLS | 89.60 | 91.20 | 91.86 | 92.28 | 91.50 | 46.45 | 0.420 |
| Dense | 90.08 | 91.28 | 91.78 | 91.80 | 91.68 | 32.81 | 0.160 |

The first two CLS exits gained 3.78 and 4.06 percentage points on average. Exit four lost 0.70 and 1.18 points, beyond the 0.50 limit. Exit-two visual accuracy stayed within one point. Mirrored patch retrieval lost 30.07 and 43.70 points, beyond the two-point limit. The cosine gap compares the true mirrored patch with the same position in an unrelated flipped image. Both diagnostics indicate weaker spatial discrimination despite competitive mean-pooled accuracy. This is a proxy for dense utility. No segmentation or localization tasks were evaluated.

| Model | Online peak / final (%) | First 87.685% (min) | Active min | Peak GiB | I accuracy / loops / µs | S accuracy / loops / µs |
|---|---:|---:|---:|---:|---:|---:|
| J | 93.40 / 93.38 | 80.54 | 228.84 | 11.34 | 91.52 / 2.34 / 146.3 | 92.86 / 2.37 / 144.0 |
| CLS | 92.92 / 92.44 | 69.56 | 230.48 | 11.52 | 91.70 / 2.34 / 144.9 | 92.28 / 2.36 / 144.2 |
| Dense | 92.20 / 91.96 | 69.98 | 231.50 | 11.59 | 91.40 / 2.32 / 144.3 | 91.80 / 2.36 / 144.2 |

Time to target uses the first observed crossing at ten-epoch intervals. The 400-epoch runs completed 17,400 updates each. Both restored student, teacher, predictor and optimizer state with finite checkpoint tensors. Neither had a sampled JEPA spike above twice the previous 20-sample median. The saved J curve was verified against its original run. The new training and smoke studies used GPUs 1 and 2 at 250 W.

## Frozen evaluation

Use the final EMA weights, four independent centered ridge CLS probes on 40,000 images and separate mean-patch probes on all 45,000 training images. Evaluate on 5,000 disjoint images. No official test use. Fixed exits use raw features. Adaptive evaluation uses the classifier of the selected exit, including the frozen fourth probe. Earlier routing reports used the online classifier at exit four, so use the remeasured J rows here. The adaptive visual probe uses the full-depth readout on adapted tokens.

I uses prototype entropy and the retained feature adapter method. Only unlabeled features enter its 25,000/15,000/5,000 fitting and threshold splits. S uses supervised classifier confidence with a separate 5,000-example training calibration set. Both target 2.29 loops in the table. The CSV also reports 3.08 and 3.50 budgets. Routing compacts the active batch and verifies core calls against the recorded counts. Latency is median synchronized µs per image over three shuffled sweeps with resident inputs on RTX 3090 GPU 1 at 250 W, BF16 autocast, batch 512. Fixed timing covers the encoder. Adaptive timing includes routing, feature adaptation and output assembly. Both omit downstream decoding. CSV differences are relative to the corresponding J row. Intervals are normal approximations over paired validation images at one seed, without multiple-comparison correction. They do not measure seed variability.

## Reproduction

Use the frozen CIFAR checkout at 40c6d47 and the retained pretrained checkpoints. Copy the scripts here to `/mnt/data/compass-exits-v1`. From the checkout root, run `prepare.py` with each of `reference`, `cls` and `dense` to specialize the original frozen-J scripts. The reference directory uses the original j-label-free-exits-v1 training caches, indices, weights and the I entries from thresholds.json. Use `score.sh cls reference dense` for sequential evaluation. The study prepared dense features and weights separately on GPU 2 and timed all checkpoints on GPU 1. Run training.py and report.py from the checkout root, then plot.py with Matplotlib 3.11.2. The original frozen checkpoint and feature caches stay local.

## Fixed budgets and interpretation

Median latency per image was 94.7–94.8 µs at one pass, 125.2–125.3 at two, 155.7–155.8 at three and 186.7–186.9 at four. Dense at one pass matched J at two within one correct image (90.08% versus 90.10%) at 24.4% lower latency. This is a classification-only tradeoff. Mirrored retrieval was 29.71% versus 76.52%. At the 2.29 target the I accuracy differences were +0.18 points for CLS (95% interval −0.53 to +0.89) and −0.12 for dense (−0.81 to +0.57). Stronger shallow classifiers did not establish an adaptive accuracy gain.

Keep J for general use. A future experiment could train a small exit-specific readout while stopping alignment gradients at the backbone. Test whether that preserves J's patch retrieval and improves first-exit accuracy after charging the readout's inference cost. No extension was launched.
