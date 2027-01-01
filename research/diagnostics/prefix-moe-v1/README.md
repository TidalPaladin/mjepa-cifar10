# Single-pass prefix experts on a recurrent ViT

Keep J as the reference. The prefix placement improved substantially over recurrent MoE R, but no arm beat its own dense control on final online validation accuracy. The automatic screen names M6 relative to M1. Its architecture control is J. This is one seed and does not establish a small difference across training seeds.

## CIFAR-10 screen

All runs used 400 epochs, 17,400 optimizer steps and the 45k/5k split. The official test split was unused. Time is active minutes through the last validation. Target is the first ten-epoch evaluation at or above 87.685%. The encoder count excludes the classifier. See [curves](curves.csv) and [measurements](summary.csv).

| Encoder | M parameters | Peak % | Final % | Minutes | Target | Images/s | Peak GiB | Optimizer ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A dense | 30.21 | 92.86 | 92.56 | 172.6 | 52.2 | 1720 | 8.74 | 18.3 |
| D narrow | 16.00 | 91.50 | 91.14 | 170.1 | 81.1 | 1746 | 8.46 | 12.3 |
| R recurrent MoE | 30.19 | 87.42 | 87.04 | 268.1 | Missed | 1108 | 10.37 | 17.0 |
| M1 D + 9 | 30.19 | 91.08 | 91.08 | 176.9 | 93.1 | 1679 | 8.67 | 17.3 |
| J wide | 30.21 | 93.40 | 93.38 | 228.8 | 80.5 | 1298 | 11.34 | 16.5 |
| M3 J + 4 | 42.62 | 93.02 | 92.76 | 235.5 | 88.6 | 1261 | 11.46 | 20.3 |
| M4 J + 8 | 59.17 | 92.66 | 92.56 | 240.7 | 84.6 | 1234 | 11.74 | 25.6 |
| M6 J + shared half + 8 halves | 44.69 | 92.98 | 92.96 | 234.5 | 82.7 | 1266 | 11.53 | 21.8 |

The saved controls ran earlier. M1 swaps two five-expert recurrent banks for one nine-expert bank at block four and changes dispatch. The comparison with R cannot isolate placement from dispatch or bank size. New runs omit the unused Gram snapshot. The historical loss starts at epoch 600. Memory figures include this allocation difference.

## Frozen checkpoints

Fit separate ridge probes on the first 40k examples in the existing training permutation. Report the combined CLS and mean visual probe, visual-only probe and spatial mirror retrieval on all 5k validation images. Early exits use independent probes. Sparse inference uses the fixed full-depth combined readout, all eight global tokens, nested 64/32/16/8 visual updates and dense K/V. The affine token selector was fit on J and transferred unchanged. It can favor J. Each arm CSV includes mixed and aligned readouts, all 17 paths, and the unrelated-image cosine margin. All values below are percentages.

| Arm | Combined | Visual | Mirror | Exit 1 | Exit 2 | Exit 3 | Sparse | Sparse mirror |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D | 91.60 | 91.46 | 79.25 | 83.10 | 88.16 | 90.56 | 88.28 | 55.01 |
| M1 | 90.72 | 90.74 | 80.52 | 82.68 | 87.90 | 89.84 | 87.10 | 58.58 |
| J | 93.04 | 93.04 | 80.01 | 87.14 | 91.44 | 92.90 | 91.14 | 66.37 |
| M3 | 92.88 | 92.76 | 81.20 | 84.60 | 90.26 | 92.12 | 89.16 | 55.77 |
| M4 | 92.90 | 92.58 | 72.31 | 84.46 | 90.22 | 92.16 | 89.64 | 53.14 |
| M6 | 92.96 | 93.04 | 77.12 | 84.74 | 90.48 | 92.50 | 90.62 | 50.58 |

M6 matched J on the full visual probe. It lost 2.89 points on full mirror retrieval and 15.79 points under transferred sparse selection. M3 showed the best full spatial retrieval but lost 10.60 points to J on sparse retrieval. Replaying the same input batch through the evaluation engine reproduced the four dense exits within tolerance. Comparing different batch shapes changed some BF16 results, so the parity check uses identical batch shapes.

## Routing

All experts received nonzero projection gradients at all 349 logged updates per run. See [sampled training loads](expert_load.csv). Each load is the last microbatch at that step. Equal aggregate use does not ensure a stable token assignment. M3 routed every validation CLS and register token to expert 1, which also handled 3.91% of visual patches. M6 had the lowest agreement between the masked online and full EMA encoders. This measurement combines masking and weight differences.

| Arm | Masked online vs full EMA % | Masked vs full EMA, same weights % | Mirror % | Unrelated mirror % | Brightness ×0.9 % |
|---|---:|---:|---:|---:|---:|
| M1 | 61.15 | 76.70 | 19.57 | 8.72 | 94.49 |
| M3 | 90.90 | 93.77 | 78.06 | 34.21 | 98.17 |
| M4 | 48.78 | 72.28 | 32.09 | 17.20 | 94.20 |
| M6 | 37.53 | 67.47 | 24.31 | 14.02 | 94.74 |

These are expert ID matches on corresponding visual tokens. The mirror columns above differ from the nearest-neighbor feature retrieval in the probe table.

## Dispatch and latency

The split implementation copies expert counts to the host and runs separate linear layers. The optimized implementation sorts once, keeps segment ends on the GPU, selects weight pointers inside Triton and computes input, weight and bias gradients without stacking parameters. Training also uses fused SwiGLU with replayable dropout. Both paths keep separate optimizer matrices. No router capacity limit drops tokens.

[Benchmark samples](bench.csv) use synthetic inputs with the same seed, BF16 autocast, four warmups and five groups of four synchronized calls. Compare methods within each arm on the same RTX 3090 at 250 W. M1 and M4 used GPU 1. M3 and M6 used GPU 2. Full encoder forward plus backward time fell 0.6–1.5% at 8×8 batch 512, 6.4–8.2% at 14×14 batch 32 and 2.1–8.6% at 16×16 batch 32. The isolated M4 MLP regressed 8% at 14×14 during training. The full implementation comparison includes dropout fusion. Gains cannot all be attributed to dispatch.

The following table uses trained BF16 EMA weights, four visits and real validation inputs resized for timing only. Each cell is median milliseconds per batch on GPU 1 after two warmup groups and five groups of six calls. Split and optimized runs alternate order. The per-arm latency CSVs also include two and three visits. No accuracy claims apply to larger grids.

| Arm | 8×8 B32 | 14×14 B32 | 16×16 B32 | 16×16 B1 |
|---|---:|---:|---:|---:|
| D | 10.83 | 10.92 | 13.96 | 11.00 |
| M1 | 11.50 | 11.99 | 14.55 | 11.53 |
| J | 12.00 | 16.02 | 21.88 | 12.02 |
| M3 | 12.70 | 16.53 | 22.54 | 12.58 |
| M4 | 13.06 | 16.50 | 22.55 | 13.22 |
| M6 | 12.32 | 16.30 | 22.33 | 12.45 |

## Verification and reproduction

The training commit is f6dbfa9. All four smoke runs and all four scientific checkpoints restored with exact parameter matches and deterministic prediction replay. Optimizer tensor storage was 161.4, 211.4, 277.9 and 219.8 MB for M1, M3, M4 and M6. The CUDA parity script tested empty, skewed and uneven partitions. Maximum relative L2 error was below 0.34% for individual projections and gradients and 0.58% for compiled banks. M6 compiled with training dropout. The explicit BF16 encoder export contained both grouped projections. Reload and AOTInductor package errors versus eager were 0.28% and 1.10%. Use explicit BF16 and register the custom operators at load time. The encoder wrapped in autocast failed a dtype assertion on export replay. This is a research implementation.

Run from the CIFAR study root in its locked environment. Set CIFAR10_ROOT to the training dataset, expose one 250 W GPU per process and add the root plus the deploy-v1, j-label-free-exits-v1 and compass-drop-v2 diagnostic directories to PYTHONPATH. Use the existing deploy-v1 split, label cache and token-depth-v1 affine weights. Run evaluate.py J ARM and latency.py J ARM with a lowercase arm. The first argument selects the common J execution schedule. Use bench.py ARM METHOD with split, fast or dense. Save output as ARM.METHOD.log before running summarize_bench.py. Run check.py and export.py with an output directory and a CUDA toolchain. Raw logs, predictions, compiled packages and weights remain local under /mnt/data/prefix-moe-v1 and the managed study directories.

[Deferred expert choice and reuse experiments](followups.md)
