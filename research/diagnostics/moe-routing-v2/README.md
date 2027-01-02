# Expert choice and recurrent routing reuse

Two separate 400-epoch seed-0 screens on CIFAR-10 with Compass, orthogonal patch initialization and NorMuon. Each pair has the same number of expert assignments per token on average. Control runs were saved earlier. No official test data or combined training run was used.

## Training

| Arm | Encoder M | Peak % | Final % | Minutes to 87.685% | Active min | Images/s | Peak GiB | Optimizer ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M3 top-one | 42.62 | 93.02 | 92.76 | 88.63 | 235.49 | 1261 | 11.46 | 20.34 |
| Expert choice | 42.62 | 93.16 | 92.78 | 83.63 | 237.22 | 1252 | 11.49 | 20.53 |
| R fresh | 30.19 | 87.42 | 87.04 | Missed | 268.13 | 1108 | 10.37 | 16.98 |
| Reuse | 30.19 | 87.12 | 86.08 | Missed | 195.35 | 1520 | 8.85 | 17.11 |

Choice matched M3 within one validation example. Both first crossed the target within one ten-epoch evaluation interval of each other. The same dense J reference finished at 93.38% and reached the target in 80.54 minutes. Use [the training summary](summary.csv), [curves](curves.csv) and [sampled loads](expert_load.csv) for the precise measurements. The administrative baseline in the harness was choice. Compare each arm with its own control.

## Recurrent routing

R uses two banks with five experts per bank. Reuse makes two router calls instead of eight per encoder pass. The first gate supplies a straight-through gradient on each execution. The two first-visit load penalties are averaged. Routes cover all rows before independent stochastic-depth selection. Each bank reuses its own assignment in the same image and token order. During training the kept image subsets change, so the model recomputes the permutation for those rows. Inference reuses the permutation and counts. Each visit still recomputes normalized features and expert outputs.

On R, 41.85% and 36.76% of tokens changed expert from visit one to four in the two banks. Changing only the inference policy on R lowered combined frozen accuracy from 87.42% to 87.00%. Switching the trained reuse checkpoint to fresh routing changed it from 86.34% to 86.36%. Neither switch recovered the gap to dense D.

### Same-weights inference

Median milliseconds per batch on physical GPU 2, RTX 3090 at 250 W. Both routing modes use the same grouped BF16 projections. Each comparison alternates policy order across two warmup groups and seven timed groups of eight encoder calls. The 14×14 and 16×16 grids use resized inputs for timing only.

| Checkpoint | Routing | 14×14 B32 | 16×16 B32 | 16×16 B1 |
|---|---|---:|---:|---:|
| R | Fresh | 17.10 | 17.26 | 16.80 |
| R | Cached | 15.38 | 16.25 | 15.38 |
| Reuse | Fresh | 17.22 | 17.23 | 16.51 |
| Reuse | Cached | 15.47 | 16.23 | 15.11 |

At 16×16 batch 32, the first reuse bank took 0.081 ms for scoring and selection, 0.166 ms for counts and permutations, 0.019 ms to gather, and 0.728 ms for the experts including activation. These are isolated CUDA event measurements. Do not add them to predict complete encoder latency.

### Training cost attribution

Historical R used host dispatch and retained the inactive Gram snapshot. The new runs omit the snapshot. The 27.1% active-time reduction includes implementation and configuration changes. In a [paired encoder benchmark](train_time.json) using the trained reuse weights and 512 synthetic CIFAR images, the masked student forward and backward took 132.27 ms with host splits, 126.16 ms with fresh GPU routing and 120.37 ms with cached GPU routing. Full-image teacher calls took 77.23, 75.44 and 75.35 ms. Caching saved 4.6% on the masked student and little on the teacher. The benchmark excludes prediction, auxiliary loss, optimizer and data loading. Host splits also use unfused dropout.

## Expert choice

At block four, each expert ranks its per-token softmax probabilities and selects 10 of 40 masked student tokens or 18 of 72 full-image tokens. Selection is per image during training and ordinary inference. Equal quotas make the auxiliary balance penalty unnecessary. Gates use unit forward gain and a straight-through gradient. Multiple expert outputs are averaged. An unselected token keeps its residual and participates in all subsequent blocks. Each of the 14 routed experts across the two trials had nonzero gradients at all 349 logged updates in its run.

| Full-image EMA token | No assignment % | Multiple assignments % | Mean count |
|---|---:|---:|---:|
| CLS | 21.88 | 23.30 | 1.028 |
| Registers | 53.78 | 9.55 | 0.575 |
| Visual | 11.04 | 15.32 | 1.046 |

On masked patches the online model and full EMA model agreed on the exact set of experts 73.97% of the time. The masked EMA model agreed with its own full-image assignments 79.34% of the time. In the reuse experiment, the respective first-visit online/full agreement rates were 86.45% and 84.53%. Set agreement and top-one agreement have different chance levels.

At 14×14 and 16×16 with batch 32, M3 took 16.04 and 22.05 ms. Per-image expert choice took 16.13 and 22.10 ms. Batch-level choice took 16.19 and 22.17 ms. At 16×16 with batch one, M3 took 12.87 ms and choice took 12.89 ms. Treat the small differences as timing noise.

## Frozen probes

Ridge heads were fit independently for each exit on the same 40,000 training images. The validation set has 5,000 images. Each alternative inference policy uses the native policy's head with no refitting. Combined means an equal blend of CLS and mean visual features. Mirror measures the fraction of visual tokens retrieved at their corresponding coordinates after horizontal reflection. Margin subtracts cosine similarity at the same mapped position in an unrelated image. All probe columns and mirror retrieval are percentages.

| Checkpoint and policy | Combined | Visual | CLS | Mirror | Margin |
|---|---:|---:|---:|---:|---:|
| M3 | 92.88 | 92.76 | 92.62 | 81.20 | 0.476 |
| Choice per image | 92.92 | 92.56 | 92.60 | 84.88 | 0.519 |
| Choice per batch | 92.90 | 92.62 | 92.64 | 84.86 | 0.520 |
| R fresh | 87.42 | 86.56 | 87.52 | 44.31 | 0.596 |
| R cached | 87.00 | 86.28 | 87.10 | 45.23 | 0.602 |
| Reuse cached | 86.34 | 85.78 | 86.06 | 43.63 | 0.572 |
| Reuse fresh | 86.36 | 85.94 | 86.34 | 41.93 | 0.566 |

Expert choice merits further spatial testing. Its gain was 3.68 points in mirror retrieval over M3, with an increased unrelated-image margin. The visual-only probe fell 0.20 points. Batch-level choice skipped 84.49% of register tokens and depends on batch composition. Use per-image selection. Recurrent reuse failed the 0.3-point final accuracy margin. Keep J as the dense reference. Results are seed-0 screening evidence only. Mirror retrieval does not establish downstream dense task performance.

## Verification and reproduction

Training used parent c5c917e, ViT a47e1536 and MJEPA 8cd62e63. Both one-epoch and 400-epoch checkpoints restored with finite state, exact weights and deterministic prediction replay at steps 43 and 17,400 respectively. The optimizer state occupied 211.4 MB for choice and 161.4 MB for reuse. No Gram reference was allocated.

The preflight CUDA checks included masked gradients, GPU versus split execution, full-graph Dynamo capture with the eager backend and strict BF16 export with save and reload. On 256 validation images using trained weights, exported versus eager relative feature L2 error was 0.84% for choice and 3.09% for reuse. Selection changed on 0.65% of choice tokens and 0.33% and 0.29% of reuse tokens. The earlier reuse export check with R weights gave 5.27% error. Export comparisons are numerical checks only. No deployment parity claim or AOTInductor benchmark is made.

Run from the study root with the locked environment. Set CIFAR10_ROOT and add the root, research/diagnostics/deploy-v1 and research/diagnostics/j-label-free-exits-v1 to PYTHONPATH. Use the saved deploy-v1 training permutation and J label cache. Expose one GPU per process. Run eval_routes.py J r reuse m3 choice and timing.py J r reuse m3 choice. For export diagnostics run replay.py J with either choice or reuse as the final argument. Run train_time.py for paired training timings. In each arm CSV, alternate means the opposite cache policy or batch-level selection for choice. Corresponding JSON filenames use 0 for native and 1 for alternate. R uses the archived checkpoint with renamed bank keys and the current GPU kernels. The logs, probes and raw outputs remain under the managed study roots and /mnt/data/moe-routing-v2.
