# Expert choice before, inside and after a recurrent ViT core

## Decision

Keep dense J as the reference. If a four-expert bank is required, use prefix among these
placements. Neither new schedule warrants promotion on this seed. Prefix has higher mirror
retrieval than J, but J has the higher cosine margin over unrelated images. This test alone
does not establish downstream dense prediction quality.

| Arm | Peak / final (%) | Active min | Min to 87.685% | Images/s | Peak GiB | Optimizer ms |
|---|---:|---:|---:|---:|---:|---:|
| J | 93.40 / 93.38 | 228.84 | 80.54 | 1298 | 11.34 | 16.55 |
| Prefix | 93.16 / 92.78 | 237.22 | 83.63 | 1252 | 11.49 | 20.53 |
| Core | 92.12 / 91.56 | 250.94 | 88.36 | 1183 | 11.71 | 20.40 |
| Suffix | 86.30 / 85.66 | 237.39 | Missed | 1251 | 11.49 | 20.16 |

| Frozen EMA | Combined % | Visual % | CLS % | Mirror % | Margin | 14×14 ms | 16×16 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| [J](j.csv) | 93.04 | 93.04 | 92.94 | 80.01 | .572 | 15.65 | 21.53 |
| [Prefix](choice.csv) | 92.92 | 92.56 | 92.60 | 84.88 | .519 | 16.17 | 22.08 |
| [Core](core.csv) | 91.48 | 91.64 | 91.28 | 42.56 | .414 | 17.91 | 24.05 |
| [Suffix](suffix.csv) | 85.80 | 85.98 | 85.76 | 11.69 | .324 | 16.63 | 22.52 |

Times are per batch of 32 on an RTX 3090 at full depth. Relative to prefix, core increased
training time by 5.8% and 16×16 latency by 8.9%. Its combined probe lost 1.44 points
(paired 95% interval −2.06 to −0.80). The fourth visit left combined accuracy at 91.48%
while mirror retrieval fell from 49.03% to 42.56%. With the fixed final readout at two visits,
core reached 88.40%, ahead of prefix at 82.12% and J at 87.04%. With independent probes,
J led at that depth. Readout selection matters for early exits.

Every expert had 25% of assignments and nonzero gradient norms in all 349 logged samples
per arm. On frozen full images, [core](core.json) skipped 28–34% of visual tokens per
visit and 10.82% across all four. Exact assignment agreement between consecutive visits
rose from 66.42% to 78.57%, including empty matches. [Suffix](suffix.json) skipped only
6.60% at full depth versus 11.04% for [prefix](choice.json). Low coverage alone cannot
explain the suffix result.

[Suffix mirror retrieval](suffix-stages.csv) peaked at 75.99% after seven effective blocks.
It fell to 46.38% before F, 31.07% after attention and 11.69% after the expert MLP.
A dense suffix control with the same recurrent boundary would test whether that decline
requires expert routing. This control was not run.

Both new checkpoints restored at step 17,400 with finite tensors, exact seeded prediction
replay and 211,444,904 optimizer bytes each. The strict export round trip and full-graph eager
capture checks used initialized models. No compiled deployment package was timed.

## Design

Each model executes 12 blocks with six unique blocks. M marks a four-expert SwiGLU MLP.
All runs use seed 0 and 400 CIFAR-10 pretraining epochs. The new runs use GPUs 1 and 2 at 250 W.
J and prefix are saved controls. All four frozen checkpoints were evaluated again with the same code.
The official test split was not used.

| Arm | Execution | Expert calls per forward | Encoder parameters |
|---|---|---:|---:|
| Dense J | ABCD [E F] × 4 | 0 | 30,208,128 |
| Prefix (choice) | ABC Dᴹ [E F] × 4 | 1 | 42,618,624 |
| Core | ABCD [E Fᴹ] × 4 | 4 | 42,618,624 |
| Suffix | ABC [D E] × 4 Fᴹ | 1 | 42,618,624 |

Core reuses the bank and computes fresh assignments at each visit. Suffix moves the loop boundary
one block earlier. This repeats the fourth block with specialized QKV. The comparison measures the
whole schedule and cannot isolate the causal effect of moving the experts. Each expert selects one
quarter of each image's tokens, including global tokens in the candidate set. Tokens may receive
multiple contributions or skip the MLP. Equal expert load does not imply complete coverage.

## Measurement and reproduction

Use the study checkout and its training environment. The saved run directories are in
[models.py](models.py). Keep the validation split, label cache and sample order from
[deploy-v1](../deploy-v1/common.py). The J argument selects this shared cache.
Copy these scripts to a scratch directory for generated files. Use one idle GPU at 250 W for
the sequential evaluation below. The restore check also writes a record in each run directory.

```bash
d=$(mktemp -d)
cp research/diagnostics/moe-placement-v1/*.py "$d/"
export PYTHONPATH="$PWD:$PWD/research/diagnostics/deploy-v1:$PWD/research/diagnostics/j-label-free-exits-v1:$PWD/research/diagnostics/compass-drop-v2:$PWD/research/diagnostics/token-align-v1:$PWD/research/diagnostics/prefix-moe-v1"
export CUDA_VISIBLE_DEVICES=2 TORCHDYNAMO_DISABLE=0
for arm in core suffix; do uv run python "$d/check.py" "$arm" "$d"; done
uv run python "$d/audit.py" moe-placement-v1
uv run python "$d/verify.py" moe-placement-v1
uv run python "$d/summary.py"
uv run python "$d/evaluate.py" J j choice core suffix
uv run python "$d/compare.py"
uv run python "$d/stages.py" J j choice core suffix
uv run python "$d/latency.py" J
```

- [Training curves](curves.csv) use the recorded active time at validation. Target time is the first observed
  validation at or above 87.685%. Throughput uses 1,024 examples per optimizer step.
- Each exit has independent ridge probes fit on 40,000 training images and evaluated on 5,000 validation
  images with frozen EMA features. Combined averages CLS and mean visual features. Fixed reuses the final
  combined probe. [Paired intervals](paired.csv) resample validation images 2,000 times with the fitted
  probes held fixed. They do not quantify training seed variation.
- Mirror retrieval uses the nearest cosine match among all 64 patches in a horizontally flipped image.
  Margin subtracts cosine to the same mirrored location in another image. Stage measurements apply the
  final output norm at each tap. The post-attention tap is the input to the MLP module.
- Routing JSON contains full-image assignments by token type. Core entries are successive visits.
  Suffix entries correspond to separate exit depths. Only the last suffix entry applies at full depth.
  The training log samples the most recent bank invocation.
- [Latency](latency.csv) measures synchronized BF16 backbone calls on GPU 2. Model order rotates.
  The median uses eight groups of six forwards after two warm-up groups. Larger grids use resized
  images for timing only. The probes and correspondence results apply to the native 8×8 grid.
