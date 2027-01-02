# Frozen prefix expert diversity on CIFAR-10

**The experts learned different functions. Both encoders depended little on which expert ran at inference.**
These are fixed-readout interventions on two seed-0 EMA checkpoints. They do not establish whether
routing helped pretraining, or whether another domain or a larger model would behave the same way.

## Dependence on the bank

Both banks are in block four of ABCD [EF] × 4. Each has four SwiGLU experts. The combined probe
uses the average of CLS and mean patch features. All percentages use the same 5,000 validation images.
Numbers for families of interventions are arithmetic means over the indicated variants.

| Intervention | Expert choice accuracy | M3 token choice accuracy | Expert choice mirror retrieval | M3 mirror retrieval |
|---|---:|---:|---:|---:|
| Learned routes | 92.92 | 92.88 | 84.88 | 81.20 |
| Shuffle visual assignments within image (5) | 92.85 | 92.76 | 84.87 | 81.15 |
| Balanced random top-1 across all tokens (5) | 92.86 | 92.83 | 84.92 | 81.15 |
| Change every expert ID (9) | 92.83 | 92.74 | 84.81 | 80.97 |
| Substitute one expert (12) | 92.91 | 92.84 | 84.85 | 81.14 |
| Use one expert for all tokens (4) | 92.89 | 92.76 | 84.83 | 81.04 |
| Average two experts' weights (6) | 92.89 | 92.84 | 84.89 | 81.20 |
| Replace bank with one dense weight average | 92.88 | 92.80 | 84.93 | 81.16 |
| Remove the whole MLP update | 92.84 | 92.78 | 84.94 | 81.17 |

Bypass changed 27 of 5,000 predictions in each model. The net changes were four and five fewer
correct predictions. The paired 95% intervals were [−0.26, +0.10] and [−0.30, +0.10] percentage
points. Neither rules out a small benefit. The visual-only probes changed from 92.56 to 92.54 and
from 92.76 to 92.56. No single removal cost more than 0.12 points.

| Expert removed | Expert choice accuracy change (pp) | M3 change (pp) |
|---|---:|---:|
| 0 | 0.00 | −0.12 |
| 1 | −0.04 | −0.02 |
| 2 | +0.06 | +0.02 |
| 3 | 0.00 | −0.10 |

[Summary and paired intervals](summary.csv) · [Expert choice](choice-scores.csv) · [M3](m3-scores.csv) ·
[Expert choice relabeling and dense merge](choice-extra-scores.csv) · [M3 relabeling and dense merge](m3-extra-scores.csv)

## Specialization

Each expert processed all 320,000 original validation patches at the same normalized MLP input.
Averaging the six expert pairs gives the following statistics before LayerScale.

| Metric | Expert choice | M3 |
|---|---:|---:|
| Largest absolute cosine across corresponding projection matrices | 0.00234 | 0.00132 |
| Mean patch output cosine | 0.136 | 0.165 |
| Mean cosine after subtracting each expert's mean output | 0.121 | 0.135 |
| Mean centered linear CKA on patches | 0.456 | 0.420 |
| Mean centered linear CKA on CLS | 0.863 | 0.841 |

Raw weight cosine is sensitive to hidden-unit order. Output cosine measures direction, while CKA
compares the geometry of responses across inputs. High CLS CKA can coexist with low output cosine.
See the [expert-choice](choice-function.csv) and [M3](m3-function.csv) pairwise measurements.

- Expert choice experts 0 and 1 favored different edge orientations. Their within-image correlations
  with horizontal minus vertical absolute luminance differences were −0.295 and +0.229.
  Expert 3 favored smoother patches (edge correlation −0.299). Expert 2 selected 76.62% of CLS tokens.
- M3 expert 1 received every CLS and register token and 3.91% of patches.
  Expert 2 preferred smooth patches (−0.576), while experts 0 and 3 favored edges (+0.267 and +0.262).
  Expert 2 received 48.7% of airplane patches and 14.8% of frog patches. Class differences can reflect
  backgrounds, location or texture. They do not prove object specialization.
- The orientation and smoothness associations persist after subtracting position means instead of image
  means. The property files report point-biserial correlations with selection on unnormalized RGB
  patches. Edge strength is the mean absolute first difference across both axes. Chroma is the mean
  channel range. The class files give selection rates and extrema over grid positions.

## Dense controls and interpretation

Bypassing the MLP leaves attention and all subsequent blocks intact. Rows 1–6 in the control files
identify physical blocks. Row 0 is intact. Removing E or F removes its update on all four visits.

| Checkpoint | Block 3 loss (pp) | Block 4 loss (pp) | Block 4 loss at exit 1 (pp) | Block 4 patch update / input norm |
|---|---:|---:|---:|---:|
| [Dense J](j-control.csv) | 0.28 | 0.36 | 2.52 | 23.62% |
| [Expert choice](choice-control.csv) | 0.32 | 0.08 | 0.24 | 12.16% |
| [M3](m3-control.csv) | 0.32 | 0.10 | 0.80 | 20.05% |

The update ratio averages per-image Frobenius norm ratios after LayerScale. Expert choice has the
smallest fourth-block update. M3's update is closer to J's, so scale alone is an incomplete explanation.
The drop at exit one is larger than at exit four in all three models. Later processing may compensate.
This comparison uses independently trained checkpoints. A training-time control with the fourth MLP
disabled from initialization would test whether the bank contributes during learning.

## Protocol and reproduction

Use the study environment at mjepa-cifar10 1d18c18, ViT a47e153 and MJEPA 8cd62e6.
The original train-only ridge probes, validation labels and checkpoint hashes are in [the manifest](sha256.txt).
The official test set was untouched. GPU 1 ran expert choice and dense J, GPU 2 ran M3, both at 250 W.
Use the existing CIFAR10_ROOT, CUDA toolchain and cached split from deploy-v1. Run from the study root
with about 13 GiB of scratch storage. Copy scripts to scratch so the outputs go there.

```bash
d=$(mktemp -d /mnt/data/moe-replay.XXXXXX)
cp research/diagnostics/moe-diversity-v1/*.py "$d/"
sha256sum -c research/diagnostics/moe-diversity-v1/sha256.txt
base=$PWD/research/diagnostics
export PYTHONPATH="$base/moe-routing-v2:$PWD:$base/deploy-v1:$base/j-label-free-exits-v1:$base/compass-drop-v2:$base/token-align-v1:$base/prefix-moe-v1"
export OMP_NUM_THREADS=3 TORCHDYNAMO_DISABLE=0
for arm in choice m3; do
  export CUDA_VISIBLE_DEVICES=1
  if [ "$arm" = m3 ]; then export CUDA_VISIBLE_DEVICES=2; fi
  for script in cache diversity intervene control; do
    uv run python "$d/$script.py" J "$arm"
  done
  uv run python "$d/intervene.py" J "$arm" extra
done
CUDA_VISIBLE_DEVICES=1 uv run python "$d/control.py" J j
uv run python "$d/summary.py"
```

The J argument selects the common split. Native replay matched every saved final prediction for the
combined, visual and CLS probes. Independent full-forward bypass matched cached bypass predictions.
Maximum relative reconstruction error across batches was 0.000525 for expert choice and zero for M3.
BF16 rounding changed reconstructed mirror retrieval by less than 0.002 points.

Visual shuffling preserves each image's expert loads, assignment multiplicities as a distribution,
and all global assignments. Balanced random routing gives each expert 18 of 72 tokens and changes
coverage in expert choice. Random permutations are reflected across flipped inputs. Relabeling uses
all nine permutations without fixed points and preserves each token's number of assignments. Dropping
an expert renormalizes survivors. Substitution preserves slot multiplicity. Pair merges average weights
and biases without neuron alignment and retain the original slots. The dense merge routes every token
through one averaged MLP. The all_mean condition averages outputs instead of parameters.

Mirror retrieval is top-1 cosine matching at the expected flipped patch location. Margin subtracts
the similarity to an unrelated image at that location. Intervals use 2,000 paired image bootstraps
after averaging conditions per image. They are conditional on these weights, probes and permutations.
No inference latency was inferred from replay.
