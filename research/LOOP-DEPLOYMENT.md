# Looped ViT deployment study

Planning draft. No launches or reservations. The decision is whether a single checkpoint and one head per task can cover useful operating points. Compare against an ordinary ViT with the same deployment options. Select fixed depth first. Image-dependent routing is an additional claim that must earn its overhead.

## 0 · Lock the controls

Use seed 0, the original 45,000/5,000 stratified CIFAR-10 split and no official test. The following full checkpoints were verified at epoch index 399 and update 17,400. Load the teacher strictly into its saved architecture. The corresponding backbone.safetensors files match the online encoder tensor for tensor. Keep those separate for a sensitivity check. Do not load the generic fine-tuning architecture over a recurrent checkpoint.

| ID | Source study and run | Matching rationale | SHA-256 of checkpoint.pt |
|---|---|---|---|
| A | compass-init-v1 / pretrain-d-orthogonal-seed0 | 30.21M independent, FFN 1536 | 3691138860c1e49cc241e5592384028f54923581c2e73e41dadd157022597c11 |
| J | compass-loop-v3 / pretrain-j-norms-seed0 | 30.21M recurrent, FFN 3584 | 56ed08a67acf73c85281c92c26903ecf702b72becefe0662400f395e2240b75a |
| T | compass-loop-v6 / pretrain-t-wide-seed0 | 58.57M independent, FFN 3584, matched block arithmetic | a76d48e56e2b940dcb9fb8dc471b57cf07da71984711ae557840815743d2ed6c |

A answers the deployment question at matched parameter count. T isolates weight sharing at matched arithmetic. J against A alone mixes sharing and FFN width. Existing [v6](diagnostics/compass-loop-v6/README.md) block-eight probes used non-affine normalization at intermediate depth. [v7](diagnostics/compass-loop-v7/README.md) used the model output norm at every exit. Reproduce both J anchors separately. Use each model's frozen output norm on a copy at all exits for the main comparison. Never feed normalized exits back into the residual stream.

Use one recorded split of training IDs for probe fitting (40k) and calibration (5k), disjoint from validation. Fit label-free maps on the same 25k training subset per model. Calibrate label-free policies without labels. Lock transforms and thresholds before scoring. Supervised confidence gets its own labeled calibration reference. Preserve the old 45k visual probe as a secondary reproduction only. Use paired images, record raw predictions, exit IDs, model hashes, split IDs, hardware, compiler settings and thresholds. Report paired 95% image intervals separately from seed spread. Validation has already informed previous choices, so all conclusions are exploratory.

## 1 · Establish the frontier first

For each model expose effective blocks 6, 8, 10 and 12. For J these correspond to one through four passes. Check each truncated execution against the matching full trace and verify no later block ran. Fit independent linear probes on CLS, visual mean and their 384-wide average. Exclude registers. Report raw dense tokens and the same exit-specific label-free linear patch mapping to each model's own final space. Preserve distinct raw and adapted results.

Compare fixed exits, label-free prototype entropy and supervised confidence. Sweep target mean exit indices 1.5, 2, 2.29, 2.5, 3, 3.08 and 3.5. Add a random exit assignment matched to each policy's histogram to isolate sample selection. Measure actual compacted batches with gather, scatter, routing, adapters and heads. Verify every route against replay. Include an uninstrumented full model and fixed truncations. Plot accuracy against measured time, overlay full A, and show the fastest observed option within 0.3 and 0.5 points of full A. Compare at equal latency and equal quality, not only at equal block count.

Benchmark on one idle RTX 3090 at 250 W, BF16 encoder, FP32 readouts. Use resident batches 1, 32 and 512 on CIFAR-10. Warm all shapes and report median and p95 batch latency, throughput, peak allocated memory and active batch sizes over at least five randomized synchronized sweeps. Measure the selected compiled or exported path, with cold compilation reported separately. Use 8×8, 14×14 and 16×16 fixed-grid checks to bridge previous results. Keep workstation and server results separate. Prove real batch-1 latency before claiming an interactive speedup.

**Proposed decision.** At a preselected throughput workload (batch 32), require a J point within 0.3 accuracy points of full A and at least 10% faster than the fastest qualifying A point, or at least 0.5 points better at measured latency within 5% of an A point. Require two useful J settings separated by at least 15% latency. Report batch 1 independently. If J beats only T, record a sharing benefit without claiming a deployment win. Retain a dense-only path if localization clearly improves at matched cost. Stop classification-driven scaling if A dominates.

## 2 · Share heads, then freeze the choice

Run six treatments on cached J features. Use the same optimizer, regularization, sample IDs, labels, loss scale and number of updates. Include a trainable independent-head reference with the same optimizer as the shared heads. Use equally weighted exit losses on the same images. Also score the unchanged final head as a transfer diagnostic.

| ID | Representation | Head |
|---|---|---|
| H0 | Raw | Independent at each exit |
| H1 | Raw | Shared |
| H2 | Exit-specific affine LayerNorm | Shared |
| H3 | Frozen label-free ridge map to the final exit | Shared |
| H4 | Frozen label-free residual bottleneck map to the final exit | Shared |
| H5 | Same bottleneck trained jointly with the task head | Shared |

Use rank 64 initially for H4/H5, identity at the last exit, and separate global and token mappings. Apply the global head to the averaged readout and use a shared pointwise dense head for the signal task in section 4. Mean-pool classification alone cannot establish dense head transfer. Include parameters, serialized bytes, latency and calibration overhead. Apply the winning recipe to A too.

Accept the simplest option within 0.3 percentage points of H0 at every supported exit for global accuracy and dense AUROC expressed as a percentage. Start with all four exits. Prespecify 2–4 as a fallback and report failures at exit 1. Do not drop any other exit after viewing results. Flag margins smaller than uncertainty. Prefer H1 if tied.

## 3 · Fine-tune one checkpoint

First add a failing accumulation regression. The current fine-tuner passes microbatch + 1 to a helper that adds one again. Verify first and last updates, scheduler length, gradient scaling, recovery at partial accumulation boundaries, and a whole batch with limited labels. Verify that random depth updates only executed pass-specific parameters. Account for the first-step all-parameters gradient assertion. Check independent dropout and single optimizer updates. Keep frozen probes and final supervised head scores separate.

Use matched augmentation and update schedules within each label regime. Start from the established 100-epoch fine-tuning recipe for full data. Use stratified 100-shot per class for the limited regime with batch 64, no accumulation and 100 epochs as a proposed starting schedule. Reserve the same fraction for calibration inside each label budget. Never use extra labels to tune a limited-label policy. Record actual update counts before launch. Use 10-shot only for finalists, with a batch that fits and fixed cross-fitted calibration or report uncalibrated metrics if data are insufficient.

| ID | Model and objective |
|---|---|
| FT-A | A, conventional block-12 loss |
| FT-B | J, conventional four-pass loss |
| FT-C | J, uniform random 2–4 passes per batch |
| FT-D | J, mean of four exit losses on one trace |
| FT-E | J, final loss plus 0.1 times the sum of the three earlier losses |
| FT-F | Freeze FT-B, refit the selected shared head and exit adapters using the same label budget |

Five distinct encoder fits per regime, ten total, plus two inexpensive FT-F fits. Initialize conventional controls without specialized early heads. For each report the native head at every exit and a common frozen refit to distinguish readout mismatch from feature damage. Refit gates on training features after adaptation. Also test the original frozen gate unchanged. If a multidepth objective wins, run its exact analogue on A before attributing gains to recurrence. Compare FT-E gradient norms because its loss coefficients sum to 1.3.

Require full-depth accuracy within 0.3 points of FT-A and FT-B, a retained measured speed–quality advantage and the shared-head margin. Report NLL, Brier score and 15-bin ECE by exit and for actually routed samples. Proposed safeguards are at most one point worse ECE and two points lower mirrored retrieval at matched depth relative to the corresponding frozen model. Recheck the localized task with the finalist's tuned encoder. If FT-F alone recovers, classify this as post-training adaptation.

## 4 · Stress localized features before scale-up

Prepare data in parallel with section 2. Partition by original image before synthesis. Pair each positive with the same source image processed by an identical sham pipeline. Generate after geometry and before input normalization. Save masks, coordinates and generator seeds. Balance class, background texture, position and patch boundaries. Never place related images in different splits. Include unmodified negatives and position-only, unrelated-image, raw-pixel and full-depth controls.

Use spots, point clusters, thin lines, texture changes and separated targets. Vary width across 1, 2, 4 and 8 pixels and contrast across three bands fixed on training-only pilot data in local standard-deviation units. Include patch interiors and boundaries. Use a balanced fractional design and publish cell counts. Hold out combinations and random seeds. Avoid interpreting underpowered cells. Probe frozen A and J at all exits, then the selected fine-tuned pair. Compare CLS, mean, average and dense score pooling. Keep the same detection and localization heads across encoders and check the H0–H5 comparison on dense tokens.

Primary measurements are sensitivity at 95% specificity calibrated on training negatives and target-patch hit rate. Report achieved specificity, AUROC, 99% specificity sensitivity with counts, distance error, hit rate per target and false positives per image. Score all positives, including misses. Report early false negatives rescued at full depth, harmful exits per 1,000 positives, exit histograms and disagreement by size, contrast and location. Compare the locked classification policy with fixed depths and a separately calibrated task-specific gate. Use paired bootstrap by source image.

Proposed safeguard for the smallest low-contrast stratum and overall is at most two points below both full J and full A in sensitivity and localization. Require uncertainty bounds to support that margin before enabling automatic exit for this task. If the raw control fails or full depth cannot detect the signals, call the cell inconclusive. Fixed depth remains available if routing fails. This is a feature-retention test with no claim of clinical validity.

## 5 · Conditional width study and confirmation

Reserve two fresh 400-epoch seed-0 pretrains only after reviewing the four questions above. Preserve head dimension 32, four specialized prefix blocks, one CLS, seven registers, Compass, D initialization and NorMuon. Keep the predictor identical within each width pair. Use proportional predictor FFN 4d and verify all counts, optimizer routing, memory, effective batch and compilation in smoke checks.

| Pair | Embedding | Heads | Standard FFN | Looped FFN |
|---|---:|---:|---:|---:|
| A / J | 384 | 12 | 1536 | 3584 |
| AD / AE | 768 | 24 | 3072 | 7168 |
| AB / AC, only for ambiguous width effects | 576 | 18 | 2304 | 5376 |

Compare AE at two passes against full A for replacement value, AE at four against AD for matched parameters, and AE against AD at matched latency. Include AE at one and three passes. Report absolute latency, memory, quality and compute. A larger model at fewer passes can still cost more. Repeat frozen probes, localized diagnostics and the selected fine-tuning recipe before extrapolating.

Before wide pretraining, run a synthetic memory and latency feasibility sweep with the planned image shape, patch size, view count and precision. Until acquisition sizes are specified, bracket workload with 32×32, 48×64 and 64×96 token grids at batch 1 and sequential four-view processing. Confirm real shapes before a pilot. Measure embedding, attention, core, head, peak memory, export parity and safe batch size. Use isolated memory trials, stop before the device margin, and report unsupported shapes. Do not infer accuracy or adaptive exit rates from random inputs.

Confirm the decisive A/J contrast first with matched fine-tuning seeds 1 and 2. For claims about SSL training variation, budget four fresh paired A/J pretrains for seeds 1 and 2, less only if exact compatible checkpoints exist. A second host at seed 0 does not add a seed. Report paired deltas and spread. Keep the separate v8 J/Y host replications outside this queue.

## 6 · Optional longer recurrence

Only proceed if performance is still rising materially from pass three to four and a slower budget is useful. At width 384 compare fixed six against uniform random 2–6 student passes, each with a six-pass EMA teacher and independent norms and scales at each visit. Use saved J as the four-pass reference. Count 6, 8, 10, 12, 14 and 16 executed blocks. Compare quality at equal cost, changes at exits 2–4 and marginal gains per millisecond. Do not reuse an untrained fifth or sixth normalization state. Try progressive depth only after fixed six shows a meaningful gain. This stage can be skipped entirely.

## Execution boundary

First authorize only the frozen A/J/T frontier and shared-head screen with the synthetic pilot. Review the curves before fine-tuning. Use unique study IDs under a new deployment namespace, exact checkpoint and split hashes, managed smoke checks and interruptible waits. On SCP079 use GPUs 1 and 2 at 250 W, with a single idle GPU for timings. No remote assignments. Keep all prior checkpoints. A pilot decision requires evidence on matched deployment cost, shared global and dense heads, post-tuning behavior and localized retention. A standard backbone remains the baseline in any pilot.
