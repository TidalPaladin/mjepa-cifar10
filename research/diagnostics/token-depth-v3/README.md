# How wide is J's inference budget?

**Use three dense visits for a low-latency mode and four for the reference.** Executing slots 1, 2 and 4 scored 92.76% on the same fixed head as the four-visit reference (93.04%). It saved about 16% at batch 1. The paired difference was −0.28 points with a 95% interval of −0.65 to +0.09. This is a promising operating point, with insufficient evidence for a guaranteed 0.50-point margin. Two dense visits reached at most 90.08% with the fixed head.

### Beyond the trained depth

![Depth sweep](depth.svg)

The table gives the last contiguous visit starting at four that met each loss tolerance. In parentheses is the endpoint using the lower paired 95% bound at each visit. These are pointwise limits from one checkpoint.

| Extra visits | ≤0.25 points | ≤0.50 points | ≤1.00 point |
|---|---:|---:|---:|
| Repeat the final slot | 7 (5) | 10 (6) | 16 (10) |
| Repeat slot 3, end with slot 4 | 10 (6) | 13 (9) | 24 (14) |

Preserving the trained ending gave 93.16% at both five and six visits. The five-visit gain of 0.12 points had an interval of −0.10 to +0.34. At 16×16 batch 32 those paths cost 16.5% and 32.9% more than the four-visit reference. Further depth preserved much of the classification performance without a clear benefit. At 13 visits classification was 92.58%, mirror retrieval 69.07% and localization 32.44%, compared with 93.04%, 80.01% and 40.38% at four visits. At 32 visits the same measures were 91.68%, 62.29% and 27.06%. Repeating slot 4 directly produced 91.08%, 62.99% and 22.92% at 32 visits.

### Changing patch counts

The previous sweep refitted the probe for each policy. At four visits with 50% retention it gave 92.90%. The original four-visit head gave only 91.12% on that path. Much of the apparent flexibility depended on downstream adaptation.

| Policy | Fixed % | Aligned % | Aligned mirror % | Aligned localization % | 14×14 B32 ms | 16×16 B32 ms |
|---|---:|---:|---:|---:|---:|---:|
| Four dense | 93.04 | 93.04 | 80.01 | 40.38 | 17.00 | 23.72 |
| Dense 124 | 92.76 | 92.76 | 82.09 | 41.02 | 14.27 | 19.84 |
| Four at 75% | 92.52 | 92.92 | 74.54 | 40.50 | 16.22 | 21.50 |
| Four at 50% | 91.12 | 92.38 | 70.34 | 40.94 | 14.21 | 18.84 |

These GPU 1 timings include alignment where needed. The aligned 75% path lost 0.12 points (−0.44 to +0.20). The 50% path lost 0.66 (−1.12 to −0.20). At 16×16 batch 512 the aligned 50% path saved 24.3% in the single large-batch correction trial. At batch 1 it cost 5.7% more than dense four. A late reduction of 64/64/48/16 retained 92.88% after alignment and 79.31% mirror retrieval. It saved 7.0% at 16×16 batch 32. This is the strongest routed candidate for spatial follow-up.

### What transferred to unseen budgets?

| Readout or calibration | Paths within 0.50 of 93.04 | Routed paths within 0.50 | Paths within 1.00 |
|---|---:|---:|---:|
| Original four-visit head | 16/53 | 6/39 | 23/53 |
| One head trained on dense visits 2 and 4 | 19/53 | 10/39 | 26/53 |
| One head trained on dense visits 3 and 4 | 20/53 | 10/39 | 25/53 |
| One head trained on all dense visits | 18/53 | 9/39 | 28/53 |
| Shared pooled alignment | 19/53 | 11/39 | 33/53 |
| Last-slot alignment | 22/53 | 12/39 | 33/53 |
| Separate pooled alignment per budget | 27/53 | 17/39 | 35/53 |

Last-slot alignment used only dense traces. All 39 routed paths were unseen during its fit. It doubled the number passing the 0.50-point threshold compared with the original head and recovered localization at 50% retention from 24.54% to 40.94%. It did not restore mirror correspondence fully. The common head trained on visits 3 and 4 is the simplest low-cost option where labels are available. The per-budget fit is a diagnostic comparator.

### Recommended next training screen

Hold the teacher at four dense visits and the predictor unchanged. Use one student forward per example, with no auxiliary readout invocations. Compare a matched fixed baseline with depth sampling alone, retention sampling alone, and joint sampling. Select 2, 3 or 4 student visits and 50%, 75% or 100% retention from a fixed menu per minibatch. Reserve some full-budget steps to protect full-depth quality and exercise every parameter. Check skipped-slot optimizer and EMA updates explicitly. Keep 62.5%, 87.5%, nongeometric schedules and visits 5–8 held out. Test the same downstream head everywhere. Compare the number of held-out policies within 0.50 points, the fastest passing latency, spatial quality, and measured pretraining time. This training study remains unrun.

[Quality](quality.csv) · [Paired intervals](paired.csv) · [Coverage](coverage.csv) · [Dense stress test](stress.csv) · [Raw timings](latency.csv) · [Operating points](envelope.csv) · [Correction costs](correction_cost.csv)

## Design

Use one frozen seed-0 J EMA checkpoint, four trained visits through a shared two-block core, independent visit norms and LayerScale, four leading blocks, and the unchanged affine router from token-depth-v1. All global tokens update at every visit. All patch states remain visible to attention as keys and values. Each active patch retains its original coordinates. No training-time recipe or library default changed.

Each digit identifies the trained norm and LayerScale slot used at an execution. Thus 124 skips the third slot, 12344 reuses slot 4, and 12334 repeats slot 3 before the trained ending. Gains follow actual executed depth. Additional decisions beyond three reuse the last router. The suffix is the retention rate in thousandths, applied recursively with nearest rounding and a minimum of one token. The special schedules front, persistent, flat, late and early use 64/40/12/4, 64/20/18/18, 64/32/32/32, 64/64/48/16 and 64/48/48/32. Counts scale with grid size. Late and early compare the timing of reductions at equal total updates.

The 53-path matrix includes 14 dense and 39 routed paths. An additional exploratory stress test extends both dense repetition strategies from 4 through 32 visits. Dense depth 32 executes 68 blocks. The screen estimates the range of this checkpoint. The fraction passing depends on which budgets were sampled.

### Readouts

1. Fixed uses the same four-visit supervised ridge readout at every budget. It was fitted on 40,000 training examples and takes the average of CLS and mean patch features. Separate fixed CLS and visual probes are recorded. Reconstructing the reference fit reproduced its weights. The measured reference is 93.04%. Minor numerical differences from the previous screen are possible.
2. Ends, late and all fit one supervised ridge probe per mixture. Each of the original 40,000 training images contributes one representation, randomly balanced over visits {2,4}, {3,4} or {1,2,3,4}. No additional image or backbone pass is necessary if features are collected in the original forward. The probes see only dense prefixes. No routed or extended example enters the fits.
3. Shared fits one affine residual map to the dense four-visit representation. It uses 5,000 unlabeled calibration images and one source per image, cycling among 12, 1234 and 1234-500. Specific fits a separate map per budget on 5,000 images each. This costly comparator sees the evaluated budget during calibration. Both maps can be folded into a linear readout.
4. Aligned fits separate CLS and patch affine maps from slots 1–3 to slot 4 using 5,000 unlabeled images. A single ordinary four-visit trace provides all source and target features. Each patch uses the map for its last updated slot. The four-visit readout stays fixed. No routed, skipped or extrapolated example enters calibration. This exploratory arm followed the observed degradation of the fixed head. FP32 maps take about 3.4 MiB. The prototype applies the transforms to whole feature arrays and selects by last slot, so its timing includes unnecessary multiplies. A production version could group tokens or fold maps into linear heads.

All alignment fits predict the residual with ridge penalty 0.01 times the mean diagonal of the centered source Gram matrix. Calibration uses a disjoint training slice. Reporting uses 5,000 validation images. No official test use. Frozen H0 localization uses the original four-visit linear patch head and 5,000 synthetic clean/injected pairs. The stress test uses only the positive half for localization. Mirror retrieval is exact top-1 correspondence after horizontal reversal. These diagnostics have no clinical interpretation.

### Interpretation and timing

Coverage counts use point differences versus the same fixed reference. The stricter columns require the lower end of a paired 95% normal interval for the difference to meet the tolerance. Intervals cover sampling variation across images only. They exclude seed variation and multiplicity. The 0.25, 0.50 and 1.00 percentage point thresholds are exploratory. A passing point estimate alone does not establish noninferiority.

All semantic measurements are on the original 8×8 grid. Larger-grid inputs are synthetic and measure cost only. CUDA graph timings on RTX 3090 GPUs capped at 250 W include resident image to feature output, with no head, transfers or compilation. GPU 2 measured 20 paths at 14×14 and 16×16, batches 1, 32 and 512, three randomized trials per cell. Each trial median uses 20 samples at 1 and 32, seven at 512. Compare within GPU. GPU 1 measured the extra feature correction and its own raw controls in three randomized trials at batches 1 and 32 and one at 512. The 124 and 1234 controls use no correction. Compare corrected policies using correction_cost.csv. The envelope uses only measured raw paths and excludes token-level alignment. Its fastest policy can change with timing noise.

### Reproduction

Use the cifar-loop-study checkout, existing frozen J deployment caches, token-depth-v1/linear.pt and compass-gram-v1/J reference. Set CIFAR10_ROOT to /mnt/data/cifar10, TORCHDYNAMO_DISABLE to 0, OMP_NUM_THREADS to 3 and PYTHONPATH to the checkout root, research/diagnostics/deploy-v1 and research/diagnostics/j-label-free-exits-v1. Scripts use /mnt/data/token-depth-v3. Run routed.py J for parity, timing.py J for GPU 2, then features.py J, correct.py J, overhead.py J and stress.py J on GPU 1. Use the experiment interpreter for fit.py, report.py, envelope.py and additional.py in order on CPU. The archive includes raw timing trials. Cached features stay on the experiment host.
