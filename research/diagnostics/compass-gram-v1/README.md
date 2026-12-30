# Gram anchoring on the J encoder

See the compass-gram-v1 plan in research/LOG.md and the three corresponding study files. All comparisons use J's frozen checkpoint as a reference. The lightweight runs remove the snapshot encoder. The AB snapshot control restores the omitted reference update and checkpoint state in the CIFAR trainer. All runs use the same final EMA features for the online probe and unchanged JEPA prediction targets.

## Measurements before launch

Run bench.py with one RTX 3090 at 250 W, PyTorch 2.15.0+cu132, Dynamo enabled. Each measurement uses random resident FP32 inputs, 384 features, half of each grid visible, seed 0, 8 warmups and 40 CUDA events. The batch varies by grid and stays constant across methods within a grid. The backward rows include the forward pass and gradient with respect to student features. Memory is the peak increase over resident tensors. The reference is the existing compiled signed Gram MSE. The dual row forces eager feature-space products. The ema_first row is the common kernel for AC, AD and AE. The compiled kernel uses feature products above 768 visible tokens. CKA has a corresponding centered feature-space path. The local loss averages over undirected visible eight-neighbor edges per image. No encoder timing is included.

bench.csv reports compiled variants. bench-eager.csv records the first run with the online kernels in eager mode and the same compiled reference. To reproduce the latter import geometry instead of compiled_geometry. Direct and feature-space values and input gradients must agree for random inputs. The identity is valid for signed similarities. It can lose precision at very small errors. The training grid uses token-space products.

grad.py uses the same 64 training images and resets the RNG for two forwards so each backward can release its buffers. It compares the norm and cosine of encoder gradients from each Gram term with the remaining pretraining objective. AB synchronizes the initial weights and exercises its active loss. This diagnostic checks the code path, and cannot predict the gradient scale after 200 epochs.

verify.py reads each retained checkpoint, restores all model components, optimizer and scheduler, compares weights, checks finiteness and repeats a seeded prediction. Use the complete study identifier as the first argument.
