# Frozen J early exits

See [protocol](PLAN.md), [all 27 operating points](comparison.csv), [87 timing rows](timings.csv) and [matched adapter control](control.csv). A is the four-pass J encoder. S uses previously trained supervised confidence heads. Letters B–I use no class information for routing, training or threshold selection. The numeric suffix is a target budget on the calibration subset. Actual loops vary on validation. S uses its saved thresholds of 0.975 and 0.997733.

## Findings

No label-free setting passed all six gates. The eight methods have fewer than 2% extra parameters. At a target of 2.29 loops, I led label-free classification with 91.70%, 1.52 points behind S (approximate paired 95% interval −2.03 to −1.01). At a target of 3.08, I reached 92.98% versus S at 93.40% (−0.74 to −0.10 points). These paired normal intervals condition on one trained checkpoint and do not include seed variation or adjust for multiple comparisons.

| Method | Classification % | Fixed CLS % | Fixed visual % | Flip % | Loops | µs/image |
|---|---:|---:|---:|---:|---:|---:|
| A full | 93.40 | 93.00 | 93.08 | 80.00 | 4.00 | 185.7 |
| B CLS change | 90.16 | 84.76 | 80.16 | 76.60 | 2.23 | 133.4 |
| C mean patch change | 90.40 | 85.14 | 80.24 | 76.46 | 2.22 | 135.3 |
| D adapted change | 90.98 | 90.08 | 90.64 | 85.07 | 2.24 | 140.5 |
| E CLS error | 91.58 | 91.20 | 91.40 | 85.14 | 2.32 | 141.4 |
| F patch error | 91.44 | 90.80 | 91.34 | 84.87 | 2.31 | 145.7 |
| G joint error | 91.54 | 91.02 | 91.22 | 84.96 | 2.31 | 145.9 |
| H joint plus local error | 91.50 | 91.06 | 91.28 | 84.99 | 2.31 | 145.6 |
| I prototypes | 91.70 | 90.90 | 91.70 | 82.88 | 2.34 | 144.6 |
| S confidence | 93.22 | 71.64 | 73.38 | 71.59 | 2.29 | 135.7 |

**Interpretation.** Classification uses the same independent early heads and original final head applied to the raw exit selected by each route. Fixed probes use the actual returned features and a single ridge classifier trained on all 45k full-depth embeddings for each of CLS and mean visual. B, C and S return raw tokens in the primary comparison. D–I return adapted tokens. Applying the same adapter after S decisions restored fixed CLS, visual and flip scores to 92.82%, 92.64% and 79.80%. This took 140.34 µs per image versus 185.17 for A in the same [control sweep](aligned-timing.json), a 24.21% saving. This control separates feature-space alignment from image selection. It does not turn S into a label-free policy.

G sent 3,491 images to exit two, 1,475 to three, 34 to four and none to one. S sent 2,024 to one and 1,546 to four. Most reconstruction gates predict the current depth well but allocate little of the budget to difficult images at depth four. H added no discernible improvement. I spread exits more widely but changed its decision on 33.12% of horizontal flips versus E at 8.26%. E had the strongest fixed CLS result among fast label-free methods and high correspondence with lower overhead than G/H. Flip matching is a proxy for localization. Segmentation and domain transfer remain untested.

At batch 128 the fast G setting saved 18.47% and 18.21% at 14 and 16 grids. I saved 8.54% and 6.88% and became slower than A at batch 32 on both grids. Resizing changed the exit distribution. Recalibrate budgets using unlabeled target-domain images before deployment.

## Reproduction

Use the frozen CIFAR study environment and J checkpoint specified in PLAN.md. Use the existing CIFAR-10 training directory and saved supervised heads under /mnt/data/j-exits/probes. The code writes to /mnt/data/j-label-free-exits-v1. Keep the GPUs at 250 W. From the repository root run cache.py, train.py, bench.py, bench.py large, evaluate.py, evaluate.py --control, bench.py control, report.py, then plot.py with Matplotlib 3.11.2. Use a single visible GPU for each invocation. All timing runs used GPU 2, training and evaluation used GPU 1. Verify weights and thresholds against locked.sha256. The pre-existing stratified partition is held constant, and the policy code reads only cached representations from its training side. Adapters use one common residual linear map with stream-specific intercepts, balancing CLS and four sampled patches per image. Gates use 64 hidden units. I uses separate 64-center spherical clusters and linear softmax heads. Training and calibration are separate from the evaluation readouts.

Timing includes the encoder, gates, adapters where applicable, physically compacting survivors and restoring dense output order. It excludes downstream task decoding and host transfers. Check the three raw sweep times and loop histograms in timings.csv. Full validation uses 5,000 resident images, other timing rows use a deterministic 480-image subset. Median synchronized sweep time divided by images measures batched cost. The code verifies the number of images entering the first repeated block, finite outputs and repeatable exit counts. Spatial scoring independently routes the flipped image, matches each patch against 64 candidates, and compares matched cosine with the same mirrored location on an unrelated image. Error fields measure cosine distance to full depth, with local error measured as mean absolute neighborhood similarity change. Additional parameters count weights used per policy, excluding shared evaluation heads.
