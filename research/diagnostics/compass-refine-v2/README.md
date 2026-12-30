# Recurrent refinement of A, second wave

## Decision

Keep R0. Neither variant met the registered +0.30 percentage point online improvement. R2's terminal repeat gave the strongest online curve of the refinement runs. Its 12-block exit had the highest localized-signal accuracy in this comparison. R4's third middle pass gave no additional online accuracy. Stop here for review.

## Results

All values below are percentages on the same 5,000 validation images, seed 0. The official test set was unused. Each row evaluates the EMA backbone at the specified depth. Online uses the trained probe. Frozen probes use independent ridge fits on 40,000 images. Combined uses the mean of CLS and the average visual embedding. Mirror measures exact flipped patch retrieval. H0 uses a separate linear patch readout trained on 10,000 synthetic pairs, calibrated on 2,500 and evaluated on 5,000. Localization counts hits on the affected patches. These signals do not establish performance on clinical images.

| Run | Blocks | Online | Combined | Visual | Mirror | H0 AUROC | Localization |
|---|---:|---:|---:|---:|---:|---:|---:|
| R0 | 12 | 92.82 | 93.04 | 92.90 | 34.94 | 64.61 | 45.76 |
| R2 | 12 | 92.54 | 92.84 | 92.78 | 36.22 | 65.57 | 47.42 |
| R2 | 16 | 92.84 | 92.68 | 92.68 | 35.08 | 63.08 | 44.04 |
| R3 | 12 | 91.92 | 92.18 | 92.12 | 29.39 | 64.37 | 45.84 |
| R3 | 16 | 92.46 | 92.80 | 92.64 | 33.05 | 64.80 | 46.44 |
| R4 | 12 | 91.10 | 91.38 | 91.56 | 28.87 | 64.15 | 45.82 |
| R4 | 16 | 92.14 | 92.42 | 92.30 | 29.09 | 64.86 | 45.98 |
| R4 | 20 | 92.14 | 92.66 | 92.22 | 32.99 | 64.81 | 46.24 |

R2 repeated blocks 9–12. Its final online difference from R0 was +0.02 points (paired 95% interval −0.36 to +0.40). Its 12-block score stayed within 0.30 points of original A (92.56%) and R0. Its full visual probe stayed within 0.50 points of R0. The repeat gained 0.30 points on its own online probe but lost 3.38 points of localization (−4.27 to −2.49). The early exit beat R0 by 1.66 localization points (+0.90 to +2.42). This exploratory result suggests a possible benefit from reading dense features before the final refinement.

R4 executed blocks 5–8 three times before blocks 9–12. Full online accuracy fell 0.68 points versus R0 (−1.08 to −0.28), with a 0.68-point visual loss. Its short path lost 1.46 points versus A. R3 used the same middle group twice. R0 continued A without repeats. Intervals in paired.csv estimate validation sampling uncertainty, without adjustment for multiple comparisons or run-to-run variation.

## Cost and recovery

| Run | Peak % | Active min | At R0 time % | Shared time mean % | Images/s | Peak MiB | Optimizer MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| R0 | 92.90 | 23.75 | 92.82 | 92.60 | 1563 | 8837 | 154.14 |
| R2 | 93.06 | 29.06 | 93.06 | 92.73 | 1277 | 10344 | 154.29 |
| R3 | 92.68 | 27.31 | 92.48 | 92.32 | 1359 | 10338 | 154.29 |
| R4 | 92.14 | 32.51 | 92.01 | 91.82 | 1142 | 11840 | 154.43 |

The matched-time point linearly interpolates the validation curve at R0's final active second. It is sensitive to the restart and coincides with R2's peak. Only R0 and R3 were uninterrupted. The host reboot interrupted R2 after epoch 35 and R4 after epoch 31. Both checkpoints passed archive checks and resumed with the same tracker IDs. No cause for the reboot was established. Elapsed active time includes a second warm-up and excludes downtime and unsaved work. Replacing each resumed epoch duration with the median of its other warm epochs gives estimated totals of 27.42 and 30.93 minutes. At R0 time the estimates become 92.91% and 92.01%. These estimates are a sensitivity check. Primary times remain unadjusted.

Both saved epochs ended midway through a two-microbatch update. Checkpoints retain step counters and optimizer state but omit pending gradients. The first resumed update used only the new microbatch. These runs cannot establish exact uninterrupted equivalence. Each completed 50 epochs and 2,175 updates. R2 regained A at 7.71 active minutes. R4 never regained it. Both started above 87.685%.

## Verification and reproduction

The committed study and smoke study fix the recipe, source checkpoint, controls and identity of the two new arms. Both used GPUs 1 and 2 capped at 250 W. The ten-epoch gain ramp applied to extra passes. Gram was disabled. Checkpoint verification restored student, EMA, predictor, NorMuon and schedulers, checked finite tensors, replay and zero Gram bytes. Use the previous wave's verify.py with compass-refine-v2, then eval_model.py A followed by each terminal run directory. Reuse the saved R0/R3 evaluation directories from the first wave. Run report.py then restart.py with the study checkout as the working directory. Keep the deployment helpers on PYTHONPATH. The original data, checkpoint and evaluation paths are local to the experiment host.

Timing uses GPU 1 at 250 W, BF16 autocast, resident inputs, full gain and no heads. Each cell is the median of 20 CUDA event measurements. Eager and CUDA graph replay timings are separate. The base suffix denotes 12 blocks and r4-mid denotes 16. The script checks forward and backward on dense and half-sparse inputs at all three grids, verifies zero-gain equivalence and checks replay equality. Latency at larger grids measures execution only. Training and accuracy use 8×8.

### CUDA graph replay, milliseconds per batch

| Grid | Batch | R0 | R2 full | R3 full | R4 full |
|---|---:|---:|---:|---:|---:|
| 8×8 | 1 | 1.099 | 1.432 | 1.558 | 1.920 |
| 8×8 | 32 | 4.464 | 5.954 | 5.950 | 7.356 |
| 8×8 | 512 | 60.712 | 80.263 | 80.751 | 100.301 |
| 14×14 | 1 | 1.360 | 1.853 | 1.777 | 2.289 |
| 14×14 | 32 | 11.424 | 14.987 | 15.047 | 19.241 |
| 14×14 | 512 | 170.730 | 226.565 | 226.123 | 282.045 |
| 16×16 | 1 | 1.356 | 1.775 | 1.970 | 2.432 |
| 16×16 | 32 | 15.521 | 21.033 | 21.211 | 25.957 |
| 16×16 | 512 | 229.912 | 305.356 | 305.013 | 380.546 |
