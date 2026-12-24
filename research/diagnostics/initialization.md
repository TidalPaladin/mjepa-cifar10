# Compass initialization diagnostics

These are forward and backward measurements at initialization. No optimizer steps, labels, validation
images or test images are used. The two inputs are 16 fixed CIFAR-10 training images (split seed 0,
selection seed 42) and 16 synthetic multiscale Gaussian textures at native resolution. Bilinear resizing
to 224 pixels cannot recover fine detail from the CIFAR-10 inputs. The textures check sensitivity to
higher frequencies. Neither input establishes generalization to other datasets.

Run from the CIFAR-10 checkout with its frozen environment and the sibling ViT checkout on
`e3c26cc66517225ceb129329b32add6b2d1cf03f`. The original CIFAR-10 lock still points to the baseline ViT.
Use the directory containing `cifar-10-batches-py` as `CIFAR_ROOT`.

```bash
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 TORCHDYNAMO_DISABLE=1 PYTHONPATH=../vit:.
uv run --frozen python research/diagnostics/initialization.py > textures.jsonl
uv run --frozen python research/diagnostics/initialization.py --cifar-root "$CIFAR_ROOT" > images.jsonl
```

The [results](initialization-summary.csv) average model seeds 0, 1 and 2. Each case starts from the
Compass ViT-S configuration with 12 blocks, 384 channels and 12 heads. The 8×8 grid uses 32-pixel inputs
and 4-pixel patches. The 14×14 and 16×16 grids use 224-pixel inputs with 16- and 14-pixel patches.

| Case | Output weights | LayerScale | Patch projection | Q and K |
| --- | --- | ---: | --- | --- |
| baseline | Zero | 0.00001 | Standard | Independent |
| scale | Zero | 0.1 | Standard | Independent |
| depth | Depth-scaled | 0.00001 | Standard | Independent |
| both | Depth-scaled | 0.1 | Standard | Independent |
| orthogonal | Depth-scaled | 0.1 | Orthogonal | Independent |
| correlated | Depth-scaled | 0.1 | Standard | Correlation 0.5 |
| combined | Depth-scaled | 0.1 | Orthogonal | Correlation 0.5 |

## Measurements

- FP32 evaluation uses the eager trace with all patches visible. CLS fraction is the norm of centered
  CLS features divided by their original norm. Visual change is the relative norm of the change from the
  patch projection to the final residual stream before output normalization.
- Attention uses visual queries and keys, with probabilities renormalized after prefix removal. Entropy
  is divided by the log of the number of patches. Distances use a unit square and divide by its diagonal.
  Off-diagonal distance excludes self-attention and renormalizes again. Self mass is the mean diagonal.
- Attention and MLP residual ratios divide each branch update norm by its input norm. The table averages
  layers equally. Effective rank is the exponential of the entropy of normalized eigenvalues of the
  centered feature covariance. Target standard deviation averages across channels.
- Training-mode JEPA uses BF16 autocast, a fixed mask and dropout seed of 314, and the original context
  and target fractions. Each backward pass sums the patch and CLS-conditioned prediction losses alone.
  SIGReg and the detached probe are excluded to isolate the prediction path. Gradient norms are L2
  norms across each block's parameters. The CSV averages blocks and the JSONL preserves each block.
- The original cross-attention predictor inherits the configured LayerScale with zero residual outputs.
  The separate scaled predictor control uses bounded random outputs divided by the square root of twice
  the one-based predictor block index, seed 999 and LayerScale 0.1. It only changes the disposable
  predictor. The training configuration and the teacher are unchanged.

## Interpretation

All 126 cases produced finite measurements. The original predictor gave zero first-step prediction
gradients to every encoder block. Every block received a nonzero gradient with the scaled predictor.
This only measures the first backward pass. It does not establish a delay over multiple updates.

Depth scaling with LayerScale 0.1 made CLS image-dependent on all grids. Correlated Q and K reduced
off-diagonal attention distance on both inputs, but also increased the fraction of attention on the
query's own patch. Orthogonal projection raised effective rank most clearly on native 224-pixel textures.
A training comparison should isolate predictor initialization before attributing convergence changes
to the encoder.
