# Token-type specialization in looped J

Keep J. Neither split met the screen criteria. Each ran 400 epochs from scratch with seed 0 and no MoE. J uses ABCD [EF] × 4 with separate iteration norms and LayerScale, separate global and visual norms, and separate QKV in ABCD. The MLP arm splits both SwiGLU projections in all blocks. The MHSA arm splits QKV and output projections in all blocks with one joint attention operation. CLS and registers form one group. Clones preserve initial weights. Both arms omit J's inactive Gram snapshot, which can affect memory comparisons. Gram loss would start at epoch 600.

| Encoder | M params | Peak / final validation % | Minutes to 87.685% | Frozen combined % | Visual % | Mirror % |
|---|---:|---:|---:|---:|---:|---:|
| J | 30.21 | 93.40 / 93.38 | 80.54 | 93.04 | 93.04 | 80.01 |
| MLP | 55.03 | 92.94 / 92.62 | 90.30 | 92.44 | 92.34 | 77.18 |
| MHSA | 31.98 | 93.10 / 92.46 | 89.00 | 92.92 | 92.56 | 64.87 |

Validation occurred every ten epochs. Both arms first passed the target at epoch 150 versus 140 for J. Both restored at update 17,400 with finite checkpoint tensors and exact fixed-seed replay. Optimizer state occupied 261,255,856 bytes for MLP and 168,717,952 for MHSA.

Frozen probes use the final EMA encoder, 40,000 training examples and 5,000 validation images. Each exit has its own ridge readout on CLS, visual mean or their average. Fixed applies the last combined readout across exits. Mirror measures cosine nearest-neighbor patch retrieval after horizontal reflection. Margin subtracts similarity to the corresponding patch in an unrelated image. MHSA retrieval fell from 70.17% at exit two to 64.87% at exit four while combined accuracy rose. The paired intervals resample images 2,000 times conditional on one seed. They exclude training variance. No official test data were used.

Latency reports synchronized BF16 wall time per batch on GPU 1 at 250 W. Rotate model order across ten rounds of six calls and discard two warmup rounds. Larger grids use resized images for timing only.

From the study repository root with CIFAR10_DATA and CIFAR10_ROOT set, use the study environment with one idle capped GPU. Copy the diagnostics to a writable artifact directory to keep probe tensors local.

```sh
export PYTHONPATH="$PWD:$PWD/research/diagnostics/deploy-v1"
out=$(mktemp -d)
cp research/diagnostics/compass-stream-v1/*.py "$out/"
uv run python "$out/verify.py" compass-stream-v1
uv run python "$out/summary.py"
uv run python "$out/evaluate.py" J j mlp mhsa
uv run python "$out/compare.py"
uv run python "$out/latency.py" J
```

The deployment helpers require the saved J split and labels under /mnt/data/deploy-v1/J. Checkpoints remain under logs/research. The rerun of J reproduced all archived exit metrics exactly.
