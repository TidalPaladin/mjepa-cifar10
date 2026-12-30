# Frozen deployment screen · deploy-v1

**Keep A as the deployment reference. Keep J for experiments at fixed depths. Defer width scaling and automatic exit.** J learned strong early features relative to the arithmetic-matched T. A was faster at comparable quality when we removed most host dispatch. Patch correspondence did not predict sensitivity to local changes.

This is a seed-0 screen on previously inspected CIFAR-10 validation data. No fine-tuning, official test, new pretraining or clinical evaluation. See the [plan and checkpoint hashes](../../LOOP-DEPLOYMENT.md). Intervals condition on the fitted model and thresholds. They do not estimate training-seed variability.

## Frozen probe and timing

Each cell gives accuracy in percent followed by µs/image at batch 32 for the ordinary path and fixed CUDA graph replay. The readout is a ridge classifier on the average of CLS and mean visual features.

| Encoder | 6 blocks | 8 blocks | 10 blocks | 12 blocks |
|---|---:|---:|---:|---:|
| A, standard | 74.58 / 214 / 75 | 82.64 / 272 / 96 | 89.46 / 330 / 117 | 92.92 / 386 / 135 |
| J, shared | 87.14 / 212 / 112 | 91.46 / 284 / 146 | 92.88 / 357 / 179 | 93.02 / 423 / 210 |
| T, wide standard | 74.46 / 214 / 112 | 82.68 / 274 / 146 | 89.88 / 333 / 178 | 92.48 / 388 / 209 |

* J at pass 2 beat A at block 8 by 8.82 points (paired 95% interval 7.88 to 9.74) and T by 8.78 (7.84 to 9.70). J passes 1 and 2 each passed the ordinary-path matched-latency criterion and differed in latency by 34%.
* J at pass 3 versus full A gave −0.04 points (−0.66 to +0.58). These were the fastest qualifying points at both margins for batch 32. J saved 7.4%, short of 10%. Graph replay instead took 32.3% longer for J. With replay, even J pass 2 cost more than full A. At batches 1 and 512, replay took 1191 vs 1084 and 157 vs 114 µs/image for J3 vs A4. At batch 1 the best ordinary supervised paths took 9.82 ms for J and 11.33 ms for A. Do not extrapolate this host overhead to an optimized runtime.
* Fixed replay also omits the intermediate output norms discarded by the ordinary fixed harness. The comparison measures the whole implementation change. Neither path establishes AOT runtime performance. Random-input batch-32 backbone checks at 14×14 and 16×16 took 555 and 766 µs/image for full J versus 383 and 503 for full A. These checks measure cost only.

| Target 2.29 | Mean exit | Label-free accuracy | Matched random | Supervised accuracy | Raw / adapted mirrored retrieval | Label-free µs/image at 32 |
|---|---:|---:|---:|---:|---:|---:|
| A | 2.31 | 87.36 | 84.52 | 90.80 | 32.97 / 43.39 | 437 |
| J | 2.34 | 92.48 | 91.46 | 92.92 | 75.11 / 82.86 | 490 |
| T | 2.30 | 87.62 | 84.52 | 90.94 | 57.13 / 47.65 | 450 |

Mean exit, random and retrieval refer to the label-free policy. S uses labeled CLS confidence and separate thresholds. I uses prototype entropy. The random reference averages 100 permutations of the same exits. The two mirrored inputs route independently. The gap column in frontier.csv subtracts similarity to a different image at the same mapped location. Full replay over 5,000 images in groups of 500 confirmed block counts. At most 9 decisions per policy differed from cached routes with compacted batch shapes. The CSV gives cached metrics and separate live accuracy. Every fixed truncation matched its full trace exactly on the check batch.

## Can one head serve all exits?

Here H0 uses independent AdamW heads. Its scores differ from the ridge screen. Each entry below gives the worst signed change from H0 in percentage points over the indicated exits. Accept changes of −0.30 or better on both tasks.

| J treatment | Global 1–4 | Dense AUROC 1–4 | Global 2–4 | Dense AUROC 2–4 |
|---|---:|---:|---:|---:|
| H1 shared | −3.02 | −2.00 | −1.02 | −2.00 |
| H2 affine LayerNorm | −0.38 | −1.66 | −0.38 | −0.23 |
| H3 frozen linear | −0.16 | −2.29 | −0.16 | −0.48 |
| H4 frozen rank 64 | −0.20 | −1.54 | −0.20 | −0.11 |
| H5 joint rank 64 | −0.16 | −1.47 | −0.16 | −1.47 |

Only H4 met both point margins for J exits 2–4. No shared treatment did so for A. H4 global accuracy was 85.76 / 91.60 / 93.34 / 93.64. The last-exit difference was −0.20 (−0.48 to +0.06), so noninferiority remains uncertain. H4 uses separate global and dense maps. Its global path needs 152,458 parameters versus 15,400 for H0. At exit 2 the global and dense H4 readouts took 101 and 114 µs per batch of 32 versus 30 and 37 for H0. Sharing simplifies the downstream interface but adds storage and compute here. Keep H0 as the reference. H2 is a smaller dense-only option at exits 2–4. H5 improved dense AUROC by 3.12 to 3.51 points at exits 1–3 but lost 1.47 at exit 4.

## Localized signal retention

H0 pointwise logits use max pooling. Thresholds use the 95th percentile of each path's calibration negatives. Localization counts every positive whose top patch overlaps the signal, including detection misses.

| Path | AUROC | Sensitivity | Achieved specificity | Localization |
|---|---:|---:|---:|---:|
| A block 8 | 68.90 | 29.56 | 94.40 | 51.50 |
| A full | 64.43 | 21.58 | 94.78 | 45.62 |
| J pass 1 | 66.16 | 23.02 | 95.56 | 47.02 |
| J full | 61.05 | 17.64 | 94.22 | 40.38 |
| A entropy | 68.00 | 28.50 | 94.30 | 50.02 |
| J entropy | 63.79 | 20.72 | 95.10 | 44.42 |
| J supervised confidence | 63.58 | 20.12 | 94.96 | 44.06 |
| J detector margin | 63.66 | 20.16 | 94.40 | 43.04 |

J entropy versus A entropy lost 7.78 sensitivity points (−8.98 to −6.62 signed) and 5.60 localization points (−6.92 to −4.30). Versus full A the differences were −0.86 (−2.02 to +0.28) and −1.20 (−2.50 to +0.14). Both lower bounds breach the two-point safeguard. J entropy exceeded full J by 3.08 and 4.04 points but missed 152 positives found at full depth among 5,000 positives. Exit counts were 502 / 2780 / 1112 / 606 with 12 / 95 / 45 early losses. Separate thresholds contribute to these disagreements. Detector-margin routing reduced losses to 6.6 per 1,000 at mean exit 2.52 without recovering aggregate sensitivity.

The position control gave 50% AUROC. The simple pixel control gave 52.79%, and the small raw-image CNN gave 68.65%. For 840 weak 1–2 pixel signals the CNN reached only 53.18%. Treat this stratum as inconclusive. The unrelated control shuffles within each class and tests localization only. The synthetic benchmark cannot establish safety or utility in a clinical domain.

## Reproduction and evidence

* Use the study environment at fd92945, the saved teacher weights, and the original v7 reference cache. Set CIFAR10_ROOT to the local dataset root. Set PYTHONPATH to this folder, the repository root and the sibling j-label-free-exits-v1 directory. Run from the study repository with TORCHDYNAMO_DISABLE=0 and OMP_NUM_THREADS=2. Use an empty deployment output directory for a fresh run. The retained output is under /mnt/data/deploy-v1 on SCP079.
* Run cache_all, probe, flip, anchors, timing, replay and grid as Python scripts with A, J or T as the positional argument. Use each architecture's output norm on a copy. The two historical J block-eight visual probes with 45k fits reproduced 91.58% without affine parameters and 91.66% with the output norm. Main fits use the first 40k of the locked training order, calibration the next 5k and validation the separate stratified 5k. This fit order differs from the old supervised subset. Label-free fitting uses 25k for maps and prototypes and 15k for auxiliary fitting. No calibration or validation labels enter I.
* Run heads, patches and synthetic for A and J, with A first for generation. Run local_control once with A. Run dense, metrics and overhead for A and J. The global and dense fits use 20 and 12 epochs respectively. H3 and H4 use four random distinct patches per image across all 64 positions. The reported fits replace a preliminary column-biased sample. Threshold selection uses 2,500 paired calibration sources, separate from 10k fit and 5k validation sources.
* The 120 cells combine five signal types, four nominal widths, three contrasts and two boundary conditions. Contrast is 0.5, 1.5 or 3 times local 9×9 grayscale SD with a 0.04 floor. Generate in pixel space with clipping and a matching sham. Mark patches above 25% of peak absolute injected amplitude. Hold out line angles and source seeds. Class and texture proportions follow the split without explicit matching by cell. Treat fine strata as exploratory. Distance uses patch units. The two-target metric checks the two center patches against the top two scores.
* Run intervals, verify, report and audit without arguments. Intervals use 10,000 paired source resamples. Dense AUROC intervals use paired placement influences with positive and negative observations clustered by source. All intervals are pointwise. The CSV files include split cell counts, measured best settings, head storage, the 99% operating point, false positives per image and subgroup results.
* RTX 3090 GPUs 1 and 2 at 250 W each. Each timing series used one GPU, BF16 encoder, FP32 readouts, resident inputs and five randomized synchronized sweeps. Ordinary throughput used 64, 32 and 4 batches per sweep at sizes 1, 32 and 512. The first call can reuse compiler caches. Peak allocated memory includes resident data. Fixed graph replay includes an input copy. Dynamic timing includes selection, compaction and scatter. The H0–H5 head timings are separate from the ridge paths. The synthetic gate scores use cached features and have no separate latency claim.

After review, compare matched A and J fine-tuning with fixed depths and H4 exits 2–4, keeping H0 and the local task. Fix and test fine-tuning accumulation before launch.
