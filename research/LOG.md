# JEPA Research Log

Append one entry per completed or terminated study. Record the hypothesis, mechanism, exact code changes and SHAs, W&B URLs, convergence and downstream metrics, conclusion, follow-up, and checkpoint disposition. Do not rewrite historical entries.

<!-- study:harness-smoke:phase:no-promotion -->
## harness-smoke

- Question: Can a managed one-epoch baseline recover its config, metrics, provenance, checkpoint, resume state, and summary from the study ID?
- Hypothesis: The research harness will complete one offline baseline run and recover every required artifact after process exit.
- Mechanisms and exact changes:
  - `baseline`: Mechanism: Run the standard JEPA path for one epoch through the managed supervisor. Changes: Use the committed small smoke model and W&B offline mode.
- Launch code provenance:
  - `pretrain-baseline-seed0`: parent=`6b1dc433ac45d40bc95fd3e7fce434646fa3bd22` (`codex/research/harness-smoke`), mjepa=`04b33f8e938ab5fea6d863a7871a57aee05e94c7` (`codex/research/harness-smoke`), vit=`2723d319cdacb0462956bd07cb526683183f625c` (`master`)
- Phase: no-promotion
- Winner: none
- Conclusion: The baseline smoke run completed; no candidates were configured for promotion.
- Follow-up: record interpretation and the next falsifiable hypothesis after metric review.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-baseline-seed0`: status=completed; decision=baseline; W&B=offline/unlinked (`6a727eca`); checkpoint=retained; metrics=peak_accuracy=0.161200, final_accuracy=0.161200, step_to_90=87, step_to_95=87, active_seconds_to_90=50.932, active_seconds_to_95=50.932, step_auc=0.161200, active_time_auc=0.161200

<!-- study:vit-small-baseline-v1:phase:no-promotion -->
## vit-small-baseline-v1

- Question: What convergence and online-probe performance does the current ViT-S/4 MJEPA configuration achieve on the fixed CIFAR-10 validation split?
- Hypothesis: The current configuration will complete 400 epochs within 24 active GPU hours and produce a valid online-probe trajectory from which fixed 90% and 95% convergence targets can be derived.
- Mechanisms and exact changes:
  - `baseline`: Mechanism: Predict teacher targets from masked student context with Gram anchoring and SigReg enabled by the current configuration. Changes: none beyond the committed baseline configuration.
- Launch code provenance:
  - `pretrain-baseline-seed0`: parent=`de591f950ec9ff1163c1cafe32849fb3dee07bd3` (`codex/research/vit-small-baseline-v1`), mjepa=`04b33f8e938ab5fea6d863a7871a57aee05e94c7` (`codex/research/vit-small-baseline-v1`), vit=`2723d319cdacb0462956bd07cb526683183f625c` (`master`)
- Phase: no-promotion
- Winner: none
- Conclusion: The 400-epoch baseline completed successfully with a 90.58% peak validation probe accuracy and 90.00% final accuracy; no candidates were configured for promotion.
- Follow-up: use the baseline peak to define fixed convergence targets for any future ablation, then launch only a falsifiable seed-0 variant under the eight-trial limit.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-baseline-seed0`: status=completed; decision=baseline; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/29291984); checkpoint=retained; metrics=peak_accuracy=0.905800, final_accuracy=0.900000, step_to_90=6090, step_to_95=8265, active_seconds_to_90=3922.749, active_seconds_to_95=5307.830, step_auc=0.795948, active_time_auc=0.794192
<!-- autoresearch-operation:{"content_sha256":"394262ddee9a63b561332f18d9f8ff0c3b27c4dd59107c4bb567934ed2b8e69d","operation_id":"22d88455298fc953e230c7f01d3f7859"} -->

<!-- study:muon-optimizer-v1-smoke:phase:no-promotion -->
## muon-optimizer-v1-smoke

- Question: Can the managed harness train, checkpoint, recover, and summarize one hybrid Muon epoch on GPU?
- Hypothesis: The hybrid Muon smoke run will complete with valid local metrics and recoverable optimizer and scheduler state.
- Mechanisms and exact changes:
  - `muon-smoke`: Mechanism: Route eligible 2-D hidden weights to Muon and all other trainable parameters to AdamW. Changes: Use the small one-epoch smoke model with hybrid Muon and local-only W&B.
- Launch code provenance:
  - `pretrain-muon-smoke-seed0`: parent=`7b23e21c0d4cd722fa313699b57bd4dea7838648` (`codex/research/muon-optimizer-v1`), mjepa=`04b33f8e938ab5fea6d863a7871a57aee05e94c7` (`codex/research/vit-small-baseline-v1`), vit=`2723d319cdacb0462956bd07cb526683183f625c` (`master`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=False; approved_data_classes=none
- Detail location: local summary and raw metrics under `/home/tidal/Documents/mjepa-cifar10/logs/research/muon-optimizer-v1-smoke/summary.json`; external_detail=False
- Conclusion: The baseline smoke run completed; no candidates were configured for promotion.
- Follow-up: record interpretation and the next falsifiable hypothesis after metric review.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-muon-smoke-seed0`: attempt=1; status=completed; decision=baseline; started=2026-07-22T01:41:04.663319+00:00; finished=2026-07-22T01:41:29.698237+00:00; terminal_event=a8b04c98-b7d4-4f83-8581-f6f04b8d39be; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/muon-optimizer-v1-smoke/runs/pretrain-muon-smoke-seed0`; W&B=offline/unlinked (`2d1ab94f`); checkpoint=retained; metrics=peak_accuracy=0.100000, final_accuracy=0.100000, step_to_90=87, step_to_95=87, active_seconds_to_90=14.283, active_seconds_to_95=14.283, step_auc=0.100000, active_time_auc=0.100000; error=none
<!-- autoresearch-operation:{"content_sha256":"09f3f74fe119e0b63a377994a290f17d76948cb2ba134f9cc41a2ba6e17c63b5","operation_id":"dacda8260add93832e3333cf942839e4"} -->

<!-- study:muon-optimizer-v1:phase:exploration -->
## muon-optimizer-v1

- Question: Does hybrid Muon improve ViT-S/4 MJEPA pretraining convergence or online-probe validation accuracy relative to AdamW on the fixed CIFAR-10 split?
- Hypothesis: A Muon configuration will meet a preregistered promotion threshold and rank above the AdamW configurations by common-horizon active-time AUC, peak validation accuracy, then active time to the fixed 95% target.
- Mechanisms and exact changes:
  - `adamw-baseline`: Mechanism: Apply AdamW to all trainable student, predictor, and classifier-head parameters. Changes: not recorded.
  - `muon-matched`: Mechanism: Apply Newton-Schulz-orthogonalized momentum updates to 2-D hidden weights, with AdamW-RMS learning-rate adjustment; retain AdamW for the probe head, token-like parameters, and non-2-D parameters. Changes: Replace AdamW with hybrid Muon for eligible 2-D hidden weights.; Use match_rms_adamw scaling with Muon learning rate 0.002, momentum 0.95, and weight decay 0.2.; Keep the auxiliary AdamW learning rate at 0.002.
  - `muon-lr-half`: Mechanism: Use the same hybrid routing and RMS adjustment as muon-matched while reducing only the Muon branch learning rate. Changes: Set the Muon learning rate to 0.001.; Keep the auxiliary AdamW learning rate at 0.002 and weight decay at 0.2.
  - `adamw-lr-half`: Mechanism: Preserve the formal AdamW optimizer and reduce its global learning rate. Changes: Set the AdamW learning rate to 0.001.; Keep AdamW weight decay at 0.2 and betas at [0.85, 0.95].
  - `muon-wd-half`: Mechanism: Preserve matched-rate hybrid Muon and reduce optimizer weight decay. Changes: Set the Muon and auxiliary AdamW weight decay to 0.1.; Keep the Muon and auxiliary AdamW learning rates at 0.002.
  - `adamw-wd-half`: Mechanism: Preserve the formal AdamW optimizer and reduce its global weight decay. Changes: Set the AdamW weight decay to 0.1.; Keep the AdamW learning rate at 0.002.
  - `muon-lr-wd-half`: Mechanism: Use hybrid Muon with the lower preregistered learning rate and weight decay. Changes: Set the Muon learning rate to 0.001 and optimizer weight decay to 0.1.; Keep the auxiliary AdamW learning rate at 0.002.
  - `adamw-lr-wd-half`: Mechanism: Preserve AdamW while using the lower preregistered learning rate and weight decay. Changes: Set the AdamW learning rate to 0.001 and weight decay to 0.1.
- Launch code provenance:
  - `pretrain-adamw-baseline-seed0`: parent=`0e4cb08d0e765af18029186eede61d0bd0bab2cc` (`codex/research/muon-optimizer-v1`), mjepa=`04b33f8e938ab5fea6d863a7871a57aee05e94c7` (`codex/research/vit-small-baseline-v1`), vit=`2723d319cdacb0462956bd07cb526683183f625c` (`master`)
  - `pretrain-adamw-lr-half-seed0`: parent=`b7eeb4ad40b546cd7a089c949bc0d76a2c47760c` (`codex/research/muon-optimizer-v1`), mjepa=`04b33f8e938ab5fea6d863a7871a57aee05e94c7` (`codex/research/vit-small-baseline-v1`), vit=`2723d319cdacb0462956bd07cb526683183f625c` (`master`)
  - `pretrain-muon-lr-half-seed0`: parent=`b7eeb4ad40b546cd7a089c949bc0d76a2c47760c` (`codex/research/muon-optimizer-v1`), mjepa=`04b33f8e938ab5fea6d863a7871a57aee05e94c7` (`codex/research/vit-small-baseline-v1`), vit=`2723d319cdacb0462956bd07cb526683183f625c` (`master`)
  - `pretrain-muon-matched-seed0`: parent=`0e4cb08d0e765af18029186eede61d0bd0bab2cc` (`codex/research/muon-optimizer-v1`), mjepa=`04b33f8e938ab5fea6d863a7871a57aee05e94c7` (`codex/research/vit-small-baseline-v1`), vit=`2723d319cdacb0462956bd07cb526683183f625c` (`master`)
- Phase: exploration
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/mjepa-cifar10/logs/research/muon-optimizer-v1/summary.json`; external_detail=True
- Conclusion: No initial seed-0 candidate met a promotion threshold; bounded seed-0 exploration is still running.
- Follow-up: run the preregistered exploration trials.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-adamw-baseline-seed0`: attempt=2; status=completed; decision=baseline; started=2026-07-22T01:55:03.116159+00:00; finished=2026-07-22T04:59:39.527157+00:00; terminal_event=fe452302-8a7a-405b-b987-02e7af197fb1; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/muon-optimizer-v1/runs/pretrain-adamw-baseline-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/deccdb23); checkpoint=retained; metrics=peak_accuracy=0.905800, final_accuracy=0.900000, step_to_90=6090, step_to_95=8265, active_seconds_to_90=3874.688, active_seconds_to_95=5255.814, step_auc=0.795948, active_time_auc=0.795831; error=none
- `pretrain-adamw-lr-half-seed0`: attempt=2; status=completed; decision=rejected; started=2026-07-22T05:05:56.197964+00:00; finished=2026-07-22T08:11:48.874266+00:00; terminal_event=c5ca5c2d-ed96-4720-98dc-9b505096607a; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/muon-optimizer-v1/runs/pretrain-adamw-lr-half-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/7d02118f); checkpoint=retained; metrics=peak_accuracy=0.891000, final_accuracy=0.889000, step_to_90=7830, step_to_95=11310, active_seconds_to_90=5012.789, active_seconds_to_95=7239.140, step_auc=0.759115, active_time_auc=0.758020; error=none
- `pretrain-adamw-lr-wd-half-seed0`: attempt=1; status=pending; decision=pending; started=unknown; finished=unknown; terminal_event=unknown; artifacts=`unavailable`; W&B=unavailable; checkpoint=retained; metrics=unavailable; error=none
- `pretrain-adamw-wd-half-seed0`: attempt=1; status=pending; decision=pending; started=unknown; finished=unknown; terminal_event=unknown; artifacts=`unavailable`; W&B=unavailable; checkpoint=retained; metrics=unavailable; error=none
- `pretrain-muon-lr-half-seed0`: attempt=2; status=completed; decision=rejected; started=2026-07-22T04:59:43.087824+00:00; finished=2026-07-22T08:09:41.711690+00:00; terminal_event=5ffd7b9e-4507-4dff-90cf-b79da5333b2d; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/muon-optimizer-v1/runs/pretrain-muon-lr-half-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/c066da97); checkpoint=retained; metrics=peak_accuracy=0.860600, final_accuracy=0.859000, step_to_90=7395, step_to_95=16965, active_seconds_to_90=4839.683, active_seconds_to_95=11100.181, step_auc=0.773257, active_time_auc=0.770529; error=none
- `pretrain-muon-lr-wd-half-seed0`: attempt=1; status=pending; decision=pending; started=unknown; finished=unknown; terminal_event=unknown; artifacts=`unavailable`; W&B=unavailable; checkpoint=retained; metrics=unavailable; error=none
- `pretrain-muon-matched-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-22T01:53:54.219194+00:00; finished=2026-07-22T05:05:46.873716+00:00; terminal_event=2895f963-0ce2-4443-9a9d-d17338f51b14; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/muon-optimizer-v1/runs/pretrain-muon-matched-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/8f64f96c); checkpoint=retained; metrics=peak_accuracy=0.869600, final_accuracy=0.865400, step_to_90=6090, step_to_95=14790, active_seconds_to_90=4029.018, active_seconds_to_95=9774.713, step_auc=0.786880, active_time_auc=0.783454; error=none
- `pretrain-muon-wd-half-seed0`: attempt=1; status=pending; decision=pending; started=unknown; finished=unknown; terminal_event=unknown; artifacts=`unavailable`; W&B=unavailable; checkpoint=retained; metrics=unavailable; error=none
<!-- autoresearch-operation:{"content_sha256":"66f8e7cf9a698933c3257e80d4c65d06eb38c88958ab25fc2381abfd1bf85d38","operation_id":"3e92bf8710fac868bd488ccd1c5151f1"} -->

<!-- study:muon-optimizer-v1:phase:no-promotion -->
## muon-optimizer-v1

- Question: Does hybrid Muon improve ViT-S/4 MJEPA pretraining convergence or online-probe validation accuracy relative to AdamW on the fixed CIFAR-10 split?
- Hypothesis: A Muon configuration will meet a preregistered promotion threshold and rank above the AdamW configurations by common-horizon active-time AUC, peak validation accuracy, then active time to the fixed 95% target.
- Mechanisms and exact changes:
  - `adamw-baseline`: Mechanism: Apply AdamW to all trainable student, predictor, and classifier-head parameters. Changes: not recorded.
  - `muon-matched`: Mechanism: Apply Newton-Schulz-orthogonalized momentum updates to 2-D hidden weights, with AdamW-RMS learning-rate adjustment; retain AdamW for the probe head, token-like parameters, and non-2-D parameters. Changes: Replace AdamW with hybrid Muon for eligible 2-D hidden weights.; Use match_rms_adamw scaling with Muon learning rate 0.002, momentum 0.95, and weight decay 0.2.; Keep the auxiliary AdamW learning rate at 0.002.
  - `muon-lr-half`: Mechanism: Use the same hybrid routing and RMS adjustment as muon-matched while reducing only the Muon branch learning rate. Changes: Set the Muon learning rate to 0.001.; Keep the auxiliary AdamW learning rate at 0.002 and weight decay at 0.2.
  - `adamw-lr-half`: Mechanism: Preserve the formal AdamW optimizer and reduce its global learning rate. Changes: Set the AdamW learning rate to 0.001.; Keep AdamW weight decay at 0.2 and betas at [0.85, 0.95].
  - `muon-wd-half`: Mechanism: Preserve matched-rate hybrid Muon and reduce optimizer weight decay. Changes: Set the Muon and auxiliary AdamW weight decay to 0.1.; Keep the Muon and auxiliary AdamW learning rates at 0.002.
  - `adamw-wd-half`: Mechanism: Preserve the formal AdamW optimizer and reduce its global weight decay. Changes: Set the AdamW weight decay to 0.1.; Keep the AdamW learning rate at 0.002.
  - `muon-lr-wd-half`: Mechanism: Use hybrid Muon with the lower preregistered learning rate and weight decay. Changes: Set the Muon learning rate to 0.001 and optimizer weight decay to 0.1.; Keep the auxiliary AdamW learning rate at 0.002.
  - `adamw-lr-wd-half`: Mechanism: Preserve AdamW while using the lower preregistered learning rate and weight decay. Changes: Set the AdamW learning rate to 0.001 and weight decay to 0.1.
- Launch code provenance:
  - `pretrain-adamw-baseline-seed0`: parent=`0e4cb08d0e765af18029186eede61d0bd0bab2cc` (`codex/research/muon-optimizer-v1`), mjepa=`04b33f8e938ab5fea6d863a7871a57aee05e94c7` (`codex/research/vit-small-baseline-v1`), vit=`2723d319cdacb0462956bd07cb526683183f625c` (`master`)
  - `pretrain-adamw-lr-half-seed0`: parent=`b7eeb4ad40b546cd7a089c949bc0d76a2c47760c` (`codex/research/muon-optimizer-v1`), mjepa=`04b33f8e938ab5fea6d863a7871a57aee05e94c7` (`codex/research/vit-small-baseline-v1`), vit=`2723d319cdacb0462956bd07cb526683183f625c` (`master`)
  - `pretrain-adamw-lr-wd-half-seed0`: parent=`6d6d8b0ab5ff71a820563d500a4c7b02c01166ec` (`codex/research/muon-optimizer-v1`), mjepa=`04b33f8e938ab5fea6d863a7871a57aee05e94c7` (`codex/research/vit-small-baseline-v1`), vit=`2723d319cdacb0462956bd07cb526683183f625c` (`master`)
  - `pretrain-adamw-wd-half-seed0`: parent=`6d6d8b0ab5ff71a820563d500a4c7b02c01166ec` (`codex/research/muon-optimizer-v1`), mjepa=`04b33f8e938ab5fea6d863a7871a57aee05e94c7` (`codex/research/vit-small-baseline-v1`), vit=`2723d319cdacb0462956bd07cb526683183f625c` (`master`)
  - `pretrain-muon-lr-half-seed0`: parent=`b7eeb4ad40b546cd7a089c949bc0d76a2c47760c` (`codex/research/muon-optimizer-v1`), mjepa=`04b33f8e938ab5fea6d863a7871a57aee05e94c7` (`codex/research/vit-small-baseline-v1`), vit=`2723d319cdacb0462956bd07cb526683183f625c` (`master`)
  - `pretrain-muon-lr-wd-half-seed0`: parent=`6d6d8b0ab5ff71a820563d500a4c7b02c01166ec` (`codex/research/muon-optimizer-v1`), mjepa=`04b33f8e938ab5fea6d863a7871a57aee05e94c7` (`codex/research/vit-small-baseline-v1`), vit=`2723d319cdacb0462956bd07cb526683183f625c` (`master`)
  - `pretrain-muon-matched-seed0`: parent=`0e4cb08d0e765af18029186eede61d0bd0bab2cc` (`codex/research/muon-optimizer-v1`), mjepa=`04b33f8e938ab5fea6d863a7871a57aee05e94c7` (`codex/research/vit-small-baseline-v1`), vit=`2723d319cdacb0462956bd07cb526683183f625c` (`master`)
  - `pretrain-muon-wd-half-seed0`: parent=`6d6d8b0ab5ff71a820563d500a4c7b02c01166ec` (`codex/research/muon-optimizer-v1`), mjepa=`04b33f8e938ab5fea6d863a7871a57aee05e94c7` (`codex/research/vit-small-baseline-v1`), vit=`2723d319cdacb0462956bd07cb526683183f625c` (`master`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/mjepa-cifar10/logs/research/muon-optimizer-v1/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-adamw-baseline-seed0`: attempt=2; status=completed; decision=baseline; started=2026-07-22T01:55:03.116159+00:00; finished=2026-07-22T04:59:39.527157+00:00; terminal_event=fe452302-8a7a-405b-b987-02e7af197fb1; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/muon-optimizer-v1/runs/pretrain-adamw-baseline-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/deccdb23); checkpoint=retained; metrics=peak_accuracy=0.905800, final_accuracy=0.900000, step_to_90=6090, step_to_95=8265, active_seconds_to_90=3874.688, active_seconds_to_95=5255.814, step_auc=0.795948, active_time_auc=0.795831; error=none
- `pretrain-adamw-lr-half-seed0`: attempt=2; status=completed; decision=rejected; started=2026-07-22T05:05:56.197964+00:00; finished=2026-07-22T08:11:48.874266+00:00; terminal_event=c5ca5c2d-ed96-4720-98dc-9b505096607a; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/muon-optimizer-v1/runs/pretrain-adamw-lr-half-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/7d02118f); checkpoint=deleted-not-recoverable; metrics=peak_accuracy=0.891000, final_accuracy=0.889000, step_to_90=7830, step_to_95=11310, active_seconds_to_90=5012.789, active_seconds_to_95=7239.140, step_auc=0.759115, active_time_auc=0.758020; error=none
- `pretrain-adamw-lr-wd-half-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-22T11:36:52.197817+00:00; finished=2026-07-22T14:42:41.103998+00:00; terminal_event=4ebfe3ab-5f0c-49a8-a72c-bf5643a0b3a3; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/muon-optimizer-v1/runs/pretrain-adamw-lr-wd-half-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/7fbe0299); checkpoint=retained; metrics=peak_accuracy=0.885400, final_accuracy=0.884000, step_to_90=8265, step_to_95=11310, active_seconds_to_90=5288.659, active_seconds_to_95=7235.340, step_auc=0.759802, active_time_auc=0.758810; error=none
- `pretrain-adamw-wd-half-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-22T08:23:12.402424+00:00; finished=2026-07-22T11:28:03.572249+00:00; terminal_event=7ba8e6a0-8099-4ad2-863e-a98501ed2cc0; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/muon-optimizer-v1/runs/pretrain-adamw-wd-half-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/dbfde7b9); checkpoint=retained; metrics=peak_accuracy=0.902000, final_accuracy=0.891000, step_to_90=6525, step_to_95=8700, active_seconds_to_90=4150.806, active_seconds_to_95=5534.018, step_auc=0.788175, active_time_auc=0.788027; error=none
- `pretrain-muon-lr-half-seed0`: attempt=2; status=completed; decision=rejected; started=2026-07-22T04:59:43.087824+00:00; finished=2026-07-22T08:09:41.711690+00:00; terminal_event=5ffd7b9e-4507-4dff-90cf-b79da5333b2d; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/muon-optimizer-v1/runs/pretrain-muon-lr-half-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/c066da97); checkpoint=deleted-not-recoverable; metrics=peak_accuracy=0.860600, final_accuracy=0.859000, step_to_90=7395, step_to_95=16965, active_seconds_to_90=4839.683, active_seconds_to_95=11100.181, step_auc=0.773257, active_time_auc=0.770529; error=none
- `pretrain-muon-lr-wd-half-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-22T11:28:08.540709+00:00; finished=2026-07-22T14:38:34.709819+00:00; terminal_event=b0791876-240d-49c9-a785-e1b9143d9618; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/muon-optimizer-v1/runs/pretrain-muon-lr-wd-half-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/e7b8523c); checkpoint=retained; metrics=peak_accuracy=0.852400, final_accuracy=0.844600, step_to_90=8265, step_to_95=censored, active_seconds_to_90=5422.712, active_seconds_to_95=censored, step_auc=0.768155, active_time_auc=0.765400; error=none
- `pretrain-muon-matched-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-22T01:53:54.219194+00:00; finished=2026-07-22T05:05:46.873716+00:00; terminal_event=2895f963-0ce2-4443-9a9d-d17338f51b14; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/muon-optimizer-v1/runs/pretrain-muon-matched-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/8f64f96c); checkpoint=deleted-not-recoverable; metrics=peak_accuracy=0.869600, final_accuracy=0.865400, step_to_90=6090, step_to_95=14790, active_seconds_to_90=4029.018, active_seconds_to_95=9774.713, step_auc=0.786880, active_time_auc=0.783454; error=none
- `pretrain-muon-wd-half-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-22T08:23:12.343155+00:00; finished=2026-07-22T11:36:47.485089+00:00; terminal_event=e9eb8e6b-5702-44fa-b587-dbebd46b65d0; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/muon-optimizer-v1/runs/pretrain-muon-wd-half-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/23faccc1); checkpoint=retained; metrics=peak_accuracy=0.879800, final_accuracy=0.879600, step_to_90=6090, step_to_95=9570, active_seconds_to_90=4033.613, active_seconds_to_95=6337.274, step_auc=0.792865, active_time_auc=0.789115; error=none
<!-- autoresearch-operation:{"content_sha256":"55d714f6533e2a57cb5ebe307a96c235b052abfa94f7982103b219767985f63a","operation_id":"muon-optimizer-v1-final-closeout-v1"} -->

## muon-optimizer-v1 final closeout

- Scope: This result applies to hybrid Muon with PyTorch `match_rms_adamw` adjustment at nominal Muon learning rates 0.001 and 0.002. It does not test the original Muon adjustment at a raw learning rate near 0.02 or a higher matched-RMS rate.
- Learning-rate verification: For the exact ViT-S/4 model, `match_rms_adamw` scales the nominal 0.002 Muon rate to 0.007838-0.022170 across the five eligible matrix shapes; nominal 0.001 scales to 0.003919-0.011085. The study therefore did exercise order-of-magnitude Muon matrix-update scales while keeping the auxiliary AdamW branch at 0.002.
- Result: The AdamW baseline remained best (peak validation accuracy 0.905800; common-horizon active-time AUC 0.795831). The strongest Muon variant was `muon-wd-half` (peak 0.879800; active-time AUC 0.789115), so no candidate met a preregistered promotion threshold.
- Gate resolution: The study ended at `no-promotion`. Replication of an unqualified candidate was forbidden by the preregistered rule, and no winner existed for supervised fine-tuning evaluation; neither stage was launched.
- External telemetry: The final post-retention summary was published to the authorized W&B destination `tidalpaladin/mjepa-cifar10` with metrics and provenance only; no publish errors were recorded.
- Retention: The formal baseline full checkpoint and backbone are retained. All seven rejected variants are `deleted-not-recoverable`; the managed retention ledger records 14 weight files removed across 10 atomic operations, freeing 4,183,031,527 bytes.
- Next falsifiable hypothesis: A separately authorized bounded follow-up can compare original-scaling Muon at raw rates around 0.01-0.02, or matched-RMS Muon above nominal 0.002, against the retained AdamW baseline.
<!-- autoresearch-operation:{"content_sha256":"dcdac5749536918727cc1f52908c0ae395e4b2711a665b88f0718f1d14d33e7f","operation_id":"8b29ae6379a75f87623cf6baca7b22a3"} -->

<!-- study:muon-optimizer-v2:phase:no-promotion -->
## muon-optimizer-v2

- Question: Can a focused sweep of correctly routed Muon learning-rate scaling and weight decay beat the fixed AdamW seed-0 baseline on ViT-S/4 MJEPA pretraining?
- Hypothesis: At least one higher-rate Muon configuration will meet a preregistered accuracy or convergence promotion threshold against the immutable AdamW baseline curve from muon-optimizer-v1.
- Mechanisms and exact changes:
  - `adamw-fixed-v1`: Mechanism: Reuse the committed validation curve from the completed formal baseline to preserve its exact 90% and 95% convergence targets. Changes: not recorded.
  - `muon-match-lr3e3-wd1e1`: Mechanism: Apply Moonshot-style RMS matching to hidden 2-D matrices while increasing only the Muon branch rate above the best prior setting. Changes: Set nominal Muon learning rate to 0.003 with match_rms_adamw scaling.; Set Muon weight decay to 0.1 while holding auxiliary AdamW at learning rate 0.002 and weight decay 0.2.
  - `muon-original-lr1e2-wd1e1`: Mechanism: Use Keller Jordan's original per-matrix adjustment with a raw 0.01 Muon rate and unchanged auxiliary AdamW controls. Changes: Set nominal Muon learning rate to 0.01 with original scaling.; Set Muon weight decay to 0.1 while holding auxiliary AdamW at learning rate 0.002 and weight decay 0.2.
  - `muon-match-lr4e3-wd1e1`: Mechanism: Double the prior matched-RMS rate on hidden matrices without changing routing, momentum, Newton-Schulz iterations, or auxiliary AdamW. Changes: Set nominal Muon learning rate to 0.004 with match_rms_adamw scaling.; Set Muon weight decay to 0.1 while holding auxiliary AdamW at learning rate 0.002 and weight decay 0.2.
  - `muon-original-lr2e2-wd1e1`: Mechanism: Use the original Muon adjustment and its commonly documented raw rate while preserving all non-Muon controls. Changes: Set nominal Muon learning rate to 0.02 with original scaling.; Set Muon weight decay to 0.1 while holding auxiliary AdamW at learning rate 0.002 and weight decay 0.2.
  - `muon-match-lr3e3-wd5e2`: Mechanism: Reduce only hidden-matrix Muon weight decay, leaving the probe and other auxiliary AdamW parameters at the formal baseline decay. Changes: Set nominal Muon learning rate to 0.003 with match_rms_adamw scaling and Muon weight decay to 0.05.; Hold auxiliary AdamW at learning rate 0.002 and weight decay 0.2.
  - `muon-original-lr1e2-wd5e2`: Mechanism: Combine the less aggressive original rate with reduced hidden-matrix decay while preserving auxiliary AdamW controls. Changes: Set nominal Muon learning rate to 0.01 with original scaling and Muon weight decay to 0.05.; Hold auxiliary AdamW at learning rate 0.002 and weight decay 0.2.
- Launch code provenance:
  - `pretrain-muon-match-lr3e3-wd1e1-seed0`: parent=`8ec36b11574d726dcb365eddd1b329a30bb92c85` (`codex/research/muon-optimizer-v2`), mjepa=`35934d979078a0f26a83921e2d80821338f41375` (`codex/research/muon-optimizer-v2`), vit=`2723d319cdacb0462956bd07cb526683183f625c` (`master`)
  - `pretrain-muon-match-lr3e3-wd5e2-seed0`: parent=`7179deed244852e84b8982180760c895a9126447` (`codex/research/muon-optimizer-v2`), mjepa=`35934d979078a0f26a83921e2d80821338f41375` (`codex/research/muon-optimizer-v2`), vit=`2723d319cdacb0462956bd07cb526683183f625c` (`master`)
  - `pretrain-muon-match-lr4e3-wd1e1-seed0`: parent=`7179deed244852e84b8982180760c895a9126447` (`codex/research/muon-optimizer-v2`), mjepa=`35934d979078a0f26a83921e2d80821338f41375` (`codex/research/muon-optimizer-v2`), vit=`2723d319cdacb0462956bd07cb526683183f625c` (`master`)
  - `pretrain-muon-original-lr1e2-wd1e1-seed0`: parent=`8ec36b11574d726dcb365eddd1b329a30bb92c85` (`codex/research/muon-optimizer-v2`), mjepa=`35934d979078a0f26a83921e2d80821338f41375` (`codex/research/muon-optimizer-v2`), vit=`2723d319cdacb0462956bd07cb526683183f625c` (`master`)
  - `pretrain-muon-original-lr1e2-wd5e2-seed0`: parent=`7179deed244852e84b8982180760c895a9126447` (`codex/research/muon-optimizer-v2`), mjepa=`35934d979078a0f26a83921e2d80821338f41375` (`codex/research/muon-optimizer-v2`), vit=`2723d319cdacb0462956bd07cb526683183f625c` (`master`)
  - `pretrain-muon-original-lr2e2-wd1e1-seed0`: parent=`7179deed244852e84b8982180760c895a9126447` (`codex/research/muon-optimizer-v2`), mjepa=`35934d979078a0f26a83921e2d80821338f41375` (`codex/research/muon-optimizer-v2`), vit=`2723d319cdacb0462956bd07cb526683183f625c` (`master`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/mjepa-cifar10/logs/research/muon-optimizer-v2/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-muon-match-lr3e3-wd1e1-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-22T16:08:35.381219+00:00; finished=2026-07-22T19:20:28.316252+00:00; terminal_event=e4359c1d-6261-4794-9f75-157b766609ac; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/muon-optimizer-v2/runs/pretrain-muon-match-lr3e3-wd1e1-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/bb370825); checkpoint=retained; metrics=peak_accuracy=0.878000, final_accuracy=0.878000, step_to_90=6525, step_to_95=9570, active_seconds_to_90=4317.355, active_seconds_to_95=6326.194, step_auc=0.795288, active_time_auc=0.791830; error=none
- `pretrain-muon-match-lr3e3-wd5e2-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-23T01:15:08.721803+00:00; finished=2026-07-23T04:27:24.399329+00:00; terminal_event=3ffbb39f-5418-4fdd-9b58-bcff6c21a743; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/muon-optimizer-v2/runs/pretrain-muon-match-lr3e3-wd5e2-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/5f7d8425); checkpoint=retained; metrics=peak_accuracy=0.841600, final_accuracy=0.837000, step_to_90=6090, step_to_95=censored, active_seconds_to_90=4036.431, active_seconds_to_95=censored, step_auc=0.779555, active_time_auc=0.777080; error=none
- `pretrain-muon-match-lr4e3-wd1e1-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-22T19:51:05.613389+00:00; finished=2026-07-22T23:03:49.607606+00:00; terminal_event=61add10f-37bc-4bae-85c2-265333de2a69; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/muon-optimizer-v2/runs/pretrain-muon-match-lr4e3-wd1e1-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/b03bfb3c); checkpoint=retained; metrics=peak_accuracy=0.904800, final_accuracy=0.901200, step_to_90=5220, step_to_95=7395, active_seconds_to_90=3452.352, active_seconds_to_95=4889.339, step_auc=0.819675, active_time_auc=0.816248; error=none
- `pretrain-muon-original-lr1e2-wd1e1-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-22T16:08:35.437671+00:00; finished=2026-07-22T19:18:34.319659+00:00; terminal_event=f5f5fba0-a9dd-4f5d-aec0-185c5dabb1cf; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/muon-optimizer-v2/runs/pretrain-muon-original-lr1e2-wd1e1-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/8f0284c6); checkpoint=retained; metrics=peak_accuracy=0.894000, final_accuracy=0.894000, step_to_90=6090, step_to_95=8700, active_seconds_to_90=3987.879, active_seconds_to_95=5694.501, step_auc=0.802528, active_time_auc=0.799690; error=none
- `pretrain-muon-original-lr1e2-wd5e2-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-23T01:15:08.783230+00:00; finished=2026-07-23T04:25:40.723823+00:00; terminal_event=1d1d05af-2490-4160-8add-5bd3f7a16eed; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/muon-optimizer-v2/runs/pretrain-muon-original-lr1e2-wd5e2-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/2a929768); checkpoint=retained; metrics=peak_accuracy=0.896200, final_accuracy=0.892400, step_to_90=6090, step_to_95=7395, active_seconds_to_90=3997.947, active_seconds_to_95=4854.229, step_auc=0.806077, active_time_auc=0.803208; error=none
- `pretrain-muon-original-lr2e2-wd1e1-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-22T19:51:05.670987+00:00; finished=2026-07-22T23:01:36.745914+00:00; terminal_event=410157de-0a78-4163-8fe6-c34058d30e4a; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/muon-optimizer-v2/runs/pretrain-muon-original-lr2e2-wd1e1-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/c9716b07); checkpoint=retained; metrics=peak_accuracy=0.891000, final_accuracy=0.889800, step_to_90=5655, step_to_95=8700, active_seconds_to_90=3712.623, active_seconds_to_95=5709.995, step_auc=0.804285, active_time_auc=0.801428; error=none

<!-- autoresearch-operation:{"content_sha256":"e015e21d1efa3cb539fdd3058c8e4d87a6ea6bfa82baacba658d289f109bef40","operation_id":"muon-optimizer-v2-final-closeout-v1"} -->

## muon-optimizer-v2 final closeout

- Scope: Six seed-0 Muon candidates were compared with the immutable AdamW seed-0 reference curve. Muon was limited to eligible internal 2-D weights; the auxiliary AdamW branch remained at learning rate 0.002 and weight decay 0.2.
- Learning-rate interpretation: Matched-RMS nominal rates 0.003 and 0.004 produced shape-adjusted Muon rates of approximately 0.011757-0.033255 and 0.015676-0.044340. Original-scaling nominal rates 0.01 and 0.02 produced shape-adjusted rates of approximately 0.010000-0.028284 and 0.020000-0.056569.
- Best result: `muon-match-lr4e3-wd1e1` nearly matched the AdamW peak (0.904800 versus 0.905800), improved final accuracy (0.901200 versus 0.900000), reached the fixed 95% target in 4,889.339 active seconds versus 5,255.814 (6.97% faster), and improved common-horizon active-time AUC from 0.795831 to 0.816248 (2.57%).
- Gate resolution: No candidate met the preregistered 15% convergence or 10% AUC threshold, and none improved peak accuracy by 0.01. The study ended at `no-promotion`; fixed-reference promotion, replication, and supervised fine-tuning were not authorized by the observed result.
- Cost: The six candidates spanned 44,329 seconds (12:18:49) of wall time and summed to 68,875 run-seconds (19:07:55) across two GPUs.
- External telemetry: The final post-retention summary was published to the authorized W&B destination `tidalpaladin/mjepa-cifar10` with metrics and provenance only; no publish errors were recorded.
- Retention: All six rejected full checkpoints and backbones are `deleted-not-recoverable`. The managed retention ledger records 12 weight files removed across 12 completed deletion operations, freeing 3,195,562,290 bytes. The immutable AdamW metric reference and all legacy artifacts remain untouched.
- Lifecycle: All six terminal notifications were accepted. The final event also verified automatic blocked-goal reactivation and direct app-server wake delivery.
<!-- autoresearch-operation:{"content_sha256":"111438c84a34b25112256c57ce109a7e66bb38ca881f67f29b165edbee39b23e","operation_id":"dbda69f0b75ef540e524097ddb2cf581"} -->

<!-- study:srelu-mlp-v1-smoke:phase:no-promotion -->
## srelu-mlp-v1-smoke

- Question: Can the pinned SReLU study environment train, validate, checkpoint, resume, summarize, and notify through one managed GPU epoch?
- Hypothesis: The one-epoch SReLU smoke run will complete with valid local metrics, isolated MLP dropout, recoverable optimizer state, and accepted lifecycle notifications.
- Mechanisms and exact changes:
  - `srelu-smoke`: Mechanism: Exercise the same activation and configuration path used by the formal ablations at smoke scale. Changes: Replace SwiGLU with Squared ReLU.; Set the explicit MLP-only dropout override to 0.0 while retaining the smoke attention dropout.
- Launch code provenance:
  - `pretrain-srelu-smoke-seed0`: parent=`698b1fac94c38203172308c86e669ed26e0138e4` (`codex/research/srelu-mlp-v1`), mjepa=`35934d979078a0f26a83921e2d80821338f41375` (`codex/research/muon-optimizer-v2`), vit=`52a4a676575bde0e756376a59b001aa55d5d6eaa` (`codex/research/srelu-mlp-v1`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=False; approved_data_classes=none
- Detail location: local summary and raw metrics under `/home/tidal/Documents/mjepa-cifar10/logs/research/srelu-mlp-v1-smoke/summary.json`; external_detail=False
- Conclusion: Mechanical validation passed. The one-epoch blinded AdaLN run completed with finite gradients, a positive shuffled-minus-true CLS auxiliary loss gap of 0.476268, a 0.788000 ms isolated-path median, accepted lifecycle notifications, and a checkpoint that restored successfully in an isolated local resume run.
- Follow-up: Proceed to the preregistered four-run seed-0 screening without changing variants or promotion thresholds.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-srelu-smoke-seed0`: attempt=1; status=completed; decision=baseline; started=2026-07-23T16:15:51.664519+00:00; finished=2026-07-23T16:18:40.794367+00:00; terminal_event=d2dcd34f-e07f-440a-ab3e-78a1473c9534; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/srelu-mlp-v1-smoke/runs/pretrain-srelu-smoke-seed0`; W&B=offline/unlinked (`6c883963`); checkpoint=retained; metrics=peak_accuracy=0.214000, final_accuracy=0.214000, step_to_90=2812, step_to_95=2812, active_seconds_to_90=157.743, active_seconds_to_95=157.743, step_auc=0.214000, active_time_auc=0.214000; error=none
<!-- autoresearch-operation:{"content_sha256":"1b637dcec023e93f998b82135a7d6304300c2ab7cf6b818cf19b984f86e26cdd","operation_id":"a991918b771dda6e3f73583307fd106c"} -->

<!-- study:srelu-mlp-baseline-v1:phase:no-promotion -->
## srelu-mlp-baseline-v1

- Question: What validation-probe convergence, endpoint quality, and wall-clock cost does the current SwiGLU ViT-S/4 MJEPA baseline achieve in the SReLU study environment?
- Hypothesis: The fresh SwiGLU seed-0 run will complete within 24 hours and yield a recoverable curve suitable as the immutable comparator for adaptive SReLU waves.
- Mechanisms and exact changes:
  - `swiglu-baseline`: Mechanism: Use the existing gated SwiGLU MLP at width 1536 with the unchanged attention stack, optimizer, and training protocol. Changes: not recorded.
- Launch code provenance:
  - `pretrain-swiglu-baseline-seed0`: parent=`aac8d3ce34fe66eb3dc60ae2c55213901c81638b` (`codex/research/srelu-mlp-v1`), mjepa=`35934d979078a0f26a83921e2d80821338f41375` (`codex/research/muon-optimizer-v2`), vit=`52a4a676575bde0e756376a59b001aa55d5d6eaa` (`codex/research/srelu-mlp-v1`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/mjepa-cifar10/logs/research/srelu-mlp-baseline-v1/summary.json`; external_detail=True
- Conclusion: The residual MLP path completed one full train-validation-checkpoint cycle at step 2,812 with a readable checkpoint, online W&B telemetry, a 1.843 ms isolated-path median, and first-cycle plus terminal notifications accepted on their first delivery attempts. Its positive CLS auxiliary shuffle gap (0.487) confirms that the predictor output depends on the learned one-CLS representation. This smoke establishes mechanical validity only; its one-epoch accuracy is not a scientific comparison.
- Follow-up: launch the preregistered residual affine and residual MLP seed-0 candidates in `cls-register-residual-v1` and compare both against the immutable four-CLS reference using the fixed conjunctive equivalence gate.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-swiglu-baseline-seed0`: attempt=1; status=completed; decision=baseline; started=2026-07-23T16:23:58.118059+00:00; finished=2026-07-23T19:29:13.382002+00:00; terminal_event=d89931c4-6f0f-4eac-b6da-c693108d263c; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/srelu-mlp-baseline-v1/runs/pretrain-swiglu-baseline-seed0`; W&B=offline/unlinked (`d0d4e93f`); checkpoint=retained; metrics=peak_accuracy=0.905800, final_accuracy=0.900000, step_to_90=6090, step_to_95=8265, active_seconds_to_90=3889.974, active_seconds_to_95=5278.718, step_auc=0.795948, active_time_auc=0.795738; error=none
<!-- autoresearch-operation:{"content_sha256":"bd2137604675b2e1c8d6f7b5152a442ae60a5be9612135e80c25b5a45430e314","operation_id":"5cc3b18310614f1eda368b23ed797625"} -->

<!-- study:srelu-mlp-width-v1:phase:screening -->
## srelu-mlp-width-v1

- Question: Which Squared ReLU FFN width best matches or improves the SwiGLU seed-0 baseline under nominal-width, compute-equivalent, and parameter-equivalent workloads?
- Hypothesis: The tensor-core-aligned SReLU width 2304 will preserve baseline peak accuracy within 0.005 while improving active-time AUC or time to the fixed 95 percent target enough to qualify for directional tuning.
- Mechanisms and exact changes:
  - `swiglu-fixed-v1`: Mechanism: Reuse the exact validation curve from srelu-mlp-baseline-v1 without scheduling another baseline run. Changes: not recorded.
  - `srelu-h1536`: Mechanism: Replace gated SwiGLU with Squared ReLU while retaining FFN width 1536, all attention shapes, depth, optimizer settings, and dropout. Changes: Set activation to srelu at FFN width 1536.; Preserve attention, depth, AdamW learning rate 0.002, weight decay 0.2, and MLP dropout 0.1.
  - `srelu-h2304`: Mechanism: Replace gated SwiGLU with Squared ReLU and expand the up-projection to the aligned compute-equivalent width 2304. Changes: Set activation to srelu and FFN width to 2304.; Preserve attention, depth, AdamW learning rate 0.002, weight decay 0.2, and MLP dropout 0.1.
  - `srelu-h2305`: Mechanism: Replace gated SwiGLU with Squared ReLU and expand the up-projection to exact parameter-equivalent width 2305. Changes: Set activation to srelu and FFN width to 2305.; Preserve attention, depth, AdamW learning rate 0.002, weight decay 0.2, and MLP dropout 0.1.
- Launch code provenance:
  - `pretrain-srelu-h1536-seed0`: parent=`939dd4482d35e4b4a50a9decb00404d57af07caa` (`codex/research/srelu-mlp-v1`), mjepa=`35934d979078a0f26a83921e2d80821338f41375` (`codex/research/muon-optimizer-v2`), vit=`52a4a676575bde0e756376a59b001aa55d5d6eaa` (`codex/research/srelu-mlp-v1`)
  - `pretrain-srelu-h2304-seed0`: parent=`939dd4482d35e4b4a50a9decb00404d57af07caa` (`codex/research/srelu-mlp-v1`), mjepa=`35934d979078a0f26a83921e2d80821338f41375` (`codex/research/muon-optimizer-v2`), vit=`52a4a676575bde0e756376a59b001aa55d5d6eaa` (`codex/research/srelu-mlp-v1`)
  - `pretrain-srelu-h2305-seed0`: parent=`939dd4482d35e4b4a50a9decb00404d57af07caa` (`codex/research/srelu-mlp-v1`), mjepa=`35934d979078a0f26a83921e2d80821338f41375` (`codex/research/muon-optimizer-v2`), vit=`52a4a676575bde0e756376a59b001aa55d5d6eaa` (`codex/research/srelu-mlp-v1`)
- Phase: screening
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/mjepa-cifar10/logs/research/srelu-mlp-width-v1/summary.json`; external_detail=True
- Conclusion: Seed-0 screening is still running.
- Follow-up: complete the preregistered seed-0 screening trials.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-srelu-h1536-seed0`: attempt=1; status=completed; decision=pending; started=2026-07-23T21:29:10.330041+00:00; finished=2026-07-24T00:08:24.852090+00:00; terminal_event=db036c5d-483f-4604-8f9a-571d8c96a90d; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/srelu-mlp-width-v1/runs/pretrain-srelu-h1536-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/bb3b4dd7); checkpoint=retained; metrics=peak_accuracy=0.889800, final_accuracy=0.888000, step_to_90=9570, step_to_95=13050, active_seconds_to_90=5218.638, active_seconds_to_95=7110.204, step_auc=0.743127, active_time_auc=0.742593; error=none
- `pretrain-srelu-h2304-seed0`: attempt=1; status=running; decision=pending; started=2026-07-23T21:29:10.226972+00:00; finished=unknown; terminal_event=unknown; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/srelu-mlp-width-v1/runs/pretrain-srelu-h2304-seed0`; W&B=offline/unlinked (`0418f32e`); checkpoint=retained; metrics=unavailable; error=none
- `pretrain-srelu-h2305-seed0`: attempt=1; status=running; decision=pending; started=2026-07-24T00:09:43.882483+00:00; finished=unknown; terminal_event=unknown; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/srelu-mlp-width-v1/runs/pretrain-srelu-h2305-seed0`; W&B=offline/unlinked (`5b8fd9d6`); checkpoint=retained; metrics=unavailable; error=none
<!-- autoresearch-operation:{"content_sha256":"54fd1968d7096d62ce561bef7dbf67f8749d5f523c9eab213564d4eeb104bbd2","operation_id":"01c6d8f22d1a77f19c6a1fe30760ea1e"} -->

<!-- study:srelu-mlp-width-v1:phase:screening -->
## srelu-mlp-width-v1

- Question: Which Squared ReLU FFN width best matches or improves the SwiGLU seed-0 baseline under nominal-width, compute-equivalent, and parameter-equivalent workloads?
- Hypothesis: The tensor-core-aligned SReLU width 2304 will preserve baseline peak accuracy within 0.005 while improving active-time AUC or time to the fixed 95 percent target enough to qualify for directional tuning.
- Mechanisms and exact changes:
  - `swiglu-fixed-v1`: Mechanism: Reuse the exact validation curve from srelu-mlp-baseline-v1 without scheduling another baseline run. Changes: not recorded.
  - `srelu-h1536`: Mechanism: Replace gated SwiGLU with Squared ReLU while retaining FFN width 1536, all attention shapes, depth, optimizer settings, and dropout. Changes: Set activation to srelu at FFN width 1536.; Preserve attention, depth, AdamW learning rate 0.002, weight decay 0.2, and MLP dropout 0.1.
  - `srelu-h2304`: Mechanism: Replace gated SwiGLU with Squared ReLU and expand the up-projection to the aligned compute-equivalent width 2304. Changes: Set activation to srelu and FFN width to 2304.; Preserve attention, depth, AdamW learning rate 0.002, weight decay 0.2, and MLP dropout 0.1.
  - `srelu-h2305`: Mechanism: Replace gated SwiGLU with Squared ReLU and expand the up-projection to exact parameter-equivalent width 2305. Changes: Set activation to srelu and FFN width to 2305.; Preserve attention, depth, AdamW learning rate 0.002, weight decay 0.2, and MLP dropout 0.1.
- Launch code provenance:
  - `pretrain-srelu-h1536-seed0`: parent=`939dd4482d35e4b4a50a9decb00404d57af07caa` (`codex/research/srelu-mlp-v1`), mjepa=`35934d979078a0f26a83921e2d80821338f41375` (`codex/research/muon-optimizer-v2`), vit=`52a4a676575bde0e756376a59b001aa55d5d6eaa` (`codex/research/srelu-mlp-v1`)
  - `pretrain-srelu-h2304-seed0`: parent=`939dd4482d35e4b4a50a9decb00404d57af07caa` (`codex/research/srelu-mlp-v1`), mjepa=`35934d979078a0f26a83921e2d80821338f41375` (`codex/research/muon-optimizer-v2`), vit=`52a4a676575bde0e756376a59b001aa55d5d6eaa` (`codex/research/srelu-mlp-v1`)
  - `pretrain-srelu-h2305-seed0`: parent=`939dd4482d35e4b4a50a9decb00404d57af07caa` (`codex/research/srelu-mlp-v1`), mjepa=`35934d979078a0f26a83921e2d80821338f41375` (`codex/research/muon-optimizer-v2`), vit=`52a4a676575bde0e756376a59b001aa55d5d6eaa` (`codex/research/srelu-mlp-v1`)
- Phase: screening
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/mjepa-cifar10/logs/research/srelu-mlp-width-v1/summary.json`; external_detail=True
- Conclusion: Seed-0 screening is still running.
- Follow-up: complete the preregistered seed-0 screening trials.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-srelu-h1536-seed0`: attempt=1; status=completed; decision=pending; started=2026-07-23T21:29:10.330041+00:00; finished=2026-07-24T00:08:24.852090+00:00; terminal_event=db036c5d-483f-4604-8f9a-571d8c96a90d; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/srelu-mlp-width-v1/runs/pretrain-srelu-h1536-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/bb3b4dd7); checkpoint=retained; metrics=peak_accuracy=0.889800, final_accuracy=0.888000, step_to_90=9570, step_to_95=13050, active_seconds_to_90=5218.638, active_seconds_to_95=7110.204, step_auc=0.743127, active_time_auc=0.742593; error=none
- `pretrain-srelu-h2304-seed0`: attempt=1; status=completed; decision=pending; started=2026-07-23T21:29:10.391299+00:00; finished=2026-07-24T00:28:50.599391+00:00; terminal_event=d1116df4-4255-464e-a57b-5697c75a2840; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/srelu-mlp-width-v1/runs/pretrain-srelu-h2304-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/0418f32e); checkpoint=retained; metrics=peak_accuracy=0.882200, final_accuracy=0.882200, step_to_90=9135, step_to_95=13485, active_seconds_to_90=5650.130, active_seconds_to_95=8332.038, step_auc=0.752030, active_time_auc=0.734660; error=none
- `pretrain-srelu-h2305-seed0`: attempt=1; status=running; decision=pending; started=2026-07-24T00:09:43.882483+00:00; finished=unknown; terminal_event=unknown; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/srelu-mlp-width-v1/runs/pretrain-srelu-h2305-seed0`; W&B=offline/unlinked (`5b8fd9d6`); checkpoint=retained; metrics=unavailable; error=none

## srelu-mlp-width-v1 final-checkpoint signal diagnostic

- Scope: Read-only CPU analysis of the completed SwiGLU seed-0, SReLU-1536 seed-0, and SReLU-2304 seed-0 checkpoints. The in-flight SReLU-2305 run was not read, queried, paused, or modified.
- Protocol: The primary comparison used 32 fixed validation-holdout images, four batches of eight, eval mode, mask seed 1, CPU float32, checkpoint step 17,400, and epoch 399. An eight-image train-mode replication included the trained dropout behavior.
- Gate occupancy: Mean negative-gate fractions were 0.8036 for SwiGLU, 0.9151 for SReLU-1536, and 0.9310 for SReLU-2304. Mean sampled-never-positive channel fractions were 0.0777, 0.3857, and 0.4659, respectively.
- Gradient flow: Negative gates contained 0.7012 of SwiGLU upstream gate-gradient energy, 0.8480 for SReLU-1536, and 0.8632 for SReLU-2304. SwiGLU retained nonzero preactivation gradients at 0.9917 of negative-gate positions on average; SReLU retained none because its derivative is exactly zero there.
- Depth: At layer 11, negative-gate fractions reached 0.9783, 0.9906, and 0.9954, while sampled-never-positive channel fractions reached 0.6335, 0.6237, and 0.7682. Wider SReLU increased rather than relieved inactive-channel burden.
- Replication: Train-mode mean negative-gate fractions were 0.8018, 0.9147, and 0.9303; sampled-never-positive channel fractions were 0.0986, 0.4216, and 0.5141. The direction therefore persisted with dropout enabled.
- Interpretation: The result supports negative-side gradient loss as a plausible contributor to SReLU's weaker convergence. It does not prove causality or when the distribution emerged. Prefer a bounded negative-gradient-preserving activation intervention before broad AdamW tuning; dropout-only tuning is unlikely to fix the eval-mode mechanism.
- Structured result: `research/diagnostics/srelu-mlp-final-checkpoint-signals-v1.json`; full local layer records remain under `logs/research/srelu-mlp-width-v1/diagnostics/final-checkpoints/`.
<!-- autoresearch-operation:{"content_sha256":"5cfd0ecb51204cff238c497ee7c1c2f3435d69e3707f350af4f0b56fb099bb0d","operation_id":"95c7bc8be3c357cc8cae8f239f25c837"} -->

<!-- study:srelu-mlp-bias-v1:phase:no-promotion -->
## srelu-mlp-bias-v1

- Question: Can a positive trainable SReLU up-projection bias reduce early gate starvation and improve convergence without changing the Squared ReLU activation?
- Hypothesis: Initializing the h1536 SReLU MLP up-projection bias to 0.1 or 0.2 will improve common-horizon active-time AUC or time to the fixed 95 percent target while preserving peak validation accuracy within 0.005 of the zero-bias h1536 result.
- Mechanisms and exact changes:
  - `swiglu-fixed-v1`: Mechanism: Reuse the exact validation curve from srelu-mlp-baseline-v1 without scheduling another baseline run. Changes: not recorded.
  - `srelu-h1536-bias0p1`: Mechanism: Initialize every trainable MLP fc1 bias to 0.1 while retaining exact relu(x)^2 activation, h1536 width, dropout, optimizer settings, attention shapes, and depth. Changes: Set mlp_fc1_bias_init to 0.1.; Preserve exact Squared ReLU with no negative-side leakage.
  - `srelu-h1536-bias0p2`: Mechanism: Initialize every trainable MLP fc1 bias to 0.2 while retaining exact relu(x)^2 activation, h1536 width, dropout, optimizer settings, attention shapes, and depth. Changes: Set mlp_fc1_bias_init to 0.2.; Preserve exact Squared ReLU with no negative-side leakage.
- Launch code provenance:
  - `pretrain-srelu-h1536-bias0p1-seed0`: parent=`6a8e265e2a4ed2e9ea72630a53ad3027ff1aafc3` (`codex/research/srelu-mlp-v1`), mjepa=`35934d979078a0f26a83921e2d80821338f41375` (`codex/research/muon-optimizer-v2`), vit=`06d6cee3a1872e2b70bc236dd7e85a2435a71b67` (`codex/research/srelu-mlp-v1`)
  - `pretrain-srelu-h1536-bias0p2-seed0`: parent=`6a8e265e2a4ed2e9ea72630a53ad3027ff1aafc3` (`codex/research/srelu-mlp-v1`), mjepa=`35934d979078a0f26a83921e2d80821338f41375` (`codex/research/muon-optimizer-v2`), vit=`06d6cee3a1872e2b70bc236dd7e85a2435a71b67` (`codex/research/srelu-mlp-v1`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/mjepa-cifar10/logs/research/srelu-mlp-bias-v1/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-srelu-h1536-bias0p1-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-24T12:31:50.814145+00:00; finished=2026-07-24T15:09:59.722875+00:00; terminal_event=383e5c5b-d2f3-442a-9827-55da570751f5; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/srelu-mlp-bias-v1/runs/pretrain-srelu-h1536-bias0p1-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/7dc1708e); checkpoint=retained; metrics=peak_accuracy=0.873000, final_accuracy=0.873000, step_to_90=10005, step_to_95=14355, active_seconds_to_90=5449.873, active_seconds_to_95=7814.483, step_auc=0.736805, active_time_auc=0.735754; error=none
- `pretrain-srelu-h1536-bias0p2-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-24T12:31:50.867969+00:00; finished=2026-07-24T15:09:05.275993+00:00; terminal_event=5f1f29cb-6572-4e1b-a0aa-0854dff04065; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/srelu-mlp-bias-v1/runs/pretrain-srelu-h1536-bias0p2-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/79ee8e38); checkpoint=retained; metrics=peak_accuracy=0.868400, final_accuracy=0.868400, step_to_90=11310, step_to_95=17400, active_seconds_to_90=6123.305, active_seconds_to_95=9419.533, step_auc=0.721837, active_time_auc=0.721663; error=none
<!-- autoresearch-operation:{"content_sha256":"45adc0ab16eb0bcd0273d3505f80a82b3a1652fdab16f3250e679eae926164d6","operation_id":"srelu-mlp-bias-v1-final-checkpoint-signals-v1"} -->
## srelu-mlp-bias-v1 final-checkpoint signal diagnostic

- Scope: CPU analysis of the completed SReLU-1536 checkpoints initialized with FC1 biases of 0.1 and 0.2, compared with the completed zero-bias SReLU-1536 checkpoint.
- Protocol: The primary comparison used 32 fixed validation-holdout images, four batches of eight, eval mode, mask seed 1, CPU float32, checkpoint step 17,400, and epoch 399. An eight-image train-mode replication included the trained dropout behavior.
- Outcome: The 0.1 and 0.2 candidates peaked at 0.8730 and 0.8684, respectively, versus 0.8898 for zero-bias SReLU. Their active times to the fixed 95 percent target were 9.9 percent and 32.5 percent slower. Wall times were only 0.7 percent and 1.3 percent shorter, so neither candidate improved quality or convergence per unit time.
- Learned biases: Mean final FC1 biases were -0.0864 and -0.0112 for the 0.1 and 0.2 initializations, versus -0.1647 for zero-bias SReLU. The positive initialization therefore shifted the learned bias but did not preserve a positive final offset.
- Gate occupancy: Mean negative-gate fractions were 0.9146 and 0.9140, nearly unchanged from 0.9151 for zero-bias SReLU. Mean sampled-never-positive channel fractions fell modestly from 0.3857 to 0.3613 and 0.3680.
- Gradient flow: Negative gates contained 0.8605 and 0.8754 of upstream gate-gradient energy, higher than 0.8480 for zero-bias SReLU. Both biased runs retained zero preactivation gradients at every sampled negative-gate position.
- Replication: Train-mode mean negative-gate fractions were 0.9147 and 0.9136; sampled-never-positive channel fractions were 0.4085 and 0.4103. Dropout did not change the direction.
- Interpretation: Positive initialization alone is rejected. The surrounding model adapted so final gate means became more negative even though learned biases remained less negative than the zero-bias reference. A future bias intervention would need to preserve its operating-point shift during training rather than only change initialization.
- Notification recovery: Both terminal events were durable and the controller remained alive, but automatic delivery failed because launch captured a null permission-profile identity while the restarted app reported `:danger-full-access` on resume. Training status was unaffected. The user manually surfaced completion, and the coordinator recovered from the persisted terminal states without live polling.
- Structured result: `research/diagnostics/srelu-mlp-bias-final-checkpoint-signals-v1.json`; full local layer records remain under `logs/research/srelu-mlp-bias-v1/diagnostics/final-checkpoints/`.
<!-- autoresearch-operation:{"content_sha256":"b234b9192d650983dee1e03c5e92c203d2d0990d6509f3ce072d9dbc26054359","operation_id":"beb857959c0fae38e0c7e2869c0c0e8a"} -->

<!-- study:srelu-mlp-width-v1:phase:no-promotion -->
## srelu-mlp-width-v1

- Question: Which Squared ReLU FFN width best matches or improves the SwiGLU seed-0 baseline under nominal-width, compute-equivalent, and parameter-equivalent workloads?
- Hypothesis: The tensor-core-aligned SReLU width 2304 will preserve baseline peak accuracy within 0.005 while improving active-time AUC or time to the fixed 95 percent target enough to qualify for directional tuning.
- Mechanisms and exact changes:
  - `swiglu-fixed-v1`: Mechanism: Reuse the exact validation curve from srelu-mlp-baseline-v1 without scheduling another baseline run. Changes: not recorded.
  - `srelu-h1536`: Mechanism: Replace gated SwiGLU with Squared ReLU while retaining FFN width 1536, all attention shapes, depth, optimizer settings, and dropout. Changes: Set activation to srelu at FFN width 1536.; Preserve attention, depth, AdamW learning rate 0.002, weight decay 0.2, and MLP dropout 0.1.
  - `srelu-h2304`: Mechanism: Replace gated SwiGLU with Squared ReLU and expand the up-projection to the aligned compute-equivalent width 2304. Changes: Set activation to srelu and FFN width to 2304.; Preserve attention, depth, AdamW learning rate 0.002, weight decay 0.2, and MLP dropout 0.1.
  - `srelu-h2305`: Mechanism: Replace gated SwiGLU with Squared ReLU and expand the up-projection to exact parameter-equivalent width 2305. Changes: Set activation to srelu and FFN width to 2305.; Preserve attention, depth, AdamW learning rate 0.002, weight decay 0.2, and MLP dropout 0.1.
- Launch code provenance:
  - `pretrain-srelu-h1536-seed0`: parent=`939dd4482d35e4b4a50a9decb00404d57af07caa` (`codex/research/srelu-mlp-v1`), mjepa=`35934d979078a0f26a83921e2d80821338f41375` (`codex/research/muon-optimizer-v2`), vit=`52a4a676575bde0e756376a59b001aa55d5d6eaa` (`codex/research/srelu-mlp-v1`)
  - `pretrain-srelu-h2304-seed0`: parent=`939dd4482d35e4b4a50a9decb00404d57af07caa` (`codex/research/srelu-mlp-v1`), mjepa=`35934d979078a0f26a83921e2d80821338f41375` (`codex/research/muon-optimizer-v2`), vit=`52a4a676575bde0e756376a59b001aa55d5d6eaa` (`codex/research/srelu-mlp-v1`)
  - `pretrain-srelu-h2305-seed0`: parent=`939dd4482d35e4b4a50a9decb00404d57af07caa` (`codex/research/srelu-mlp-v1`), mjepa=`35934d979078a0f26a83921e2d80821338f41375` (`codex/research/muon-optimizer-v2`), vit=`52a4a676575bde0e756376a59b001aa55d5d6eaa` (`codex/research/srelu-mlp-v1`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/mjepa-cifar10/logs/research/srelu-mlp-width-v1/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-srelu-h1536-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-23T21:29:10.330041+00:00; finished=2026-07-24T00:08:24.852090+00:00; terminal_event=db036c5d-483f-4604-8f9a-571d8c96a90d; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/srelu-mlp-width-v1/runs/pretrain-srelu-h1536-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/bb3b4dd7); checkpoint=retained; metrics=peak_accuracy=0.889800, final_accuracy=0.888000, step_to_90=9570, step_to_95=13050, active_seconds_to_90=5218.638, active_seconds_to_95=7110.204, step_auc=0.743127, active_time_auc=0.742593; error=none
- `pretrain-srelu-h2304-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-23T21:29:10.391299+00:00; finished=2026-07-24T00:28:50.599391+00:00; terminal_event=d1116df4-4255-464e-a57b-5697c75a2840; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/srelu-mlp-width-v1/runs/pretrain-srelu-h2304-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/0418f32e); checkpoint=retained; metrics=peak_accuracy=0.882200, final_accuracy=0.882200, step_to_90=9135, step_to_95=13485, active_seconds_to_90=5650.130, active_seconds_to_95=8332.038, step_auc=0.752030, active_time_auc=0.734660; error=none
- `pretrain-srelu-h2305-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-24T00:09:44.049225+00:00; finished=2026-07-24T03:24:35.880637+00:00; terminal_event=411c5780-7b20-4216-8c48-21ec2ffae9a8; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/srelu-mlp-width-v1/runs/pretrain-srelu-h2305-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/5b8fd9d6); checkpoint=retained; metrics=peak_accuracy=0.873200, final_accuracy=0.873200, step_to_90=10440, step_to_95=14790, active_seconds_to_90=7012.789, active_seconds_to_95=9926.468, step_auc=0.736975, active_time_auc=0.706266; error=none
<!-- autoresearch-operation:{"content_sha256":"1dd50f5c0fde6140aee5946e0df4175111d8cb784a408edf7e4ad4c21d7c6942","operation_id":"srelu-mlp-v1-program-closeout-v1"} -->
## srelu-mlp-v1 program closeout

- Decision: Close the linked SReLU program at no-promotion. Do not spend the remaining budget on dropout, AdamW, replication, or supervised evaluation.
- Baseline comparison: SwiGLU reached 0.9058 peak validation accuracy and the fixed 95 percent target in 5,278.718 active seconds. The best SReLU result, h1536, reached 0.8898 and required 7,110.204 active seconds. Its 1,560.742-second wall-time saving did not offset the 34.7 percent slower target convergence or 0.0160 accuracy loss.
- Same-workload comparison: Compute-equivalent h2304 peaked at 0.8822 and reached the target in 8,332.038 active seconds. Parameter-equivalent h2305 peaked at 0.8732 and required 9,926.468 active seconds; its 11,691.831-second wall time was also slower than the 11,115.264-second baseline.
- Bias comparison: Positive FC1 initializations of 0.1 and 0.2 peaked at 0.8730 and 0.8684. Neither preserved the zero-bias SReLU result or improved convergence per unit time.
- Signal evidence: Final-checkpoint analysis found mean negative-gate fractions of 0.8036 for SwiGLU, 0.9151 for SReLU h1536, and 0.9310 for SReLU h2304. SwiGLU retained nonzero preactivation gradients at 0.9917 of sampled negative-gate positions; every sampled SReLU negative-gate gradient was zero. Positive initial bias did not change that result.
- Scope: Six scientific seed-0 runs completed, plus one excluded mechanical smoke run. Ten authorized scientific runs remain unused.
- Timing: The scientific program spanned 81,961.605 wall seconds. Summed run wall time was 62,065.142 seconds.
- Structured result: `research/diagnostics/srelu-mlp-program-closeout-v1.json`.
<!-- autoresearch-operation:{"content_sha256":"52d7db3432aade190ed2313b1c6a80ddbd235a05ef63ff2302d476cd3b61d990","operation_id":"srelu-mlp-v1-review-vit-pin-67eae237"} -->


## srelu-mlp-v1 review dependency amendment

- Recorded: 2026-07-24T19:03:25Z.
- Execution provenance: Width runs used local `vit` commit `52a4a676575bde0e756376a59b001aa55d5d6eaa`; bias runs used local `vit` commit `06d6cee3a1872e2b70bc236dd7e85a2435a71b67`.
- Review dependency: The adopted branch now pins landed `vit` master commit `67eae23786b8e458334b695be8f8a879d6994a43`, which provides graph-connected MLP tracing.
- Equivalence: The local independent MLP dropout setting equaled `hidden_dropout`, so the landed pin preserves that effective dropout configuration.
- Limitation: The landed pin does not apply the local FC1 bias-initialization extension. A fresh biased run would therefore not exactly reproduce its initialization. Completed checkpoints, run-local configurations, execution SHAs, W&B records, and committed diagnostics remain the canonical evidence. The user accepted this approximation for review.
<!-- autoresearch-operation:{"content_sha256":"6386a34dc0b4246e2669e0235d4112fc4d8ae5004d416910144c166501c8826f","operation_id":"20035a070b52725a4933205f9de426a1"} -->

<!-- study:cls-token-adaln-v1-smoke:phase:no-promotion -->
## cls-token-adaln-v1-smoke

- Question: Can the single-CLS AdaLN path train, validate, benchmark, checkpoint, resume, summarize, and notify through one managed GPU epoch?
- Hypothesis: The one-epoch adaln-blind smoke run will complete with the isolated path benchmark, true and shuffled CLS diagnostics, valid gradients, recoverable checkpoint metadata, and accepted lifecycle notifications.
- Mechanisms and exact changes:
  - `cls-adaln-smoke`: Mechanism: Exercise the same blinded shared-MLP path, diagnostics, checkpoint metadata, and startup benchmark used by the formal candidates at smoke scale. Changes: Use one CLS token and adaln_blind mode.; Use a one-block, one-epoch mechanical configuration.
- Launch code provenance:
  - `pretrain-cls-adaln-smoke-seed0`: parent=`4527116791c02a9431c2a12d1264dcd46e2753d4` (`codex/research/cls-token-adaln-v1`), mjepa=`c63b014aacc1860e18b0f45aca65fad88396b95e` (`codex/research/cls-token-adaln-v1`), vit=`67eae23786b8e458334b695be8f8a879d6994a43` (`codex/research/cls-token-adaln-v1`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=False; approved_data_classes=none
- Detail location: local summary and raw metrics under `/home/tidal/Documents/mjepa-cifar10/logs/research/cls-token-adaln-v1-smoke/summary.json`; external_detail=False
- Conclusion: The baseline smoke run completed; no candidates were configured for promotion.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-cls-adaln-smoke-seed0`: attempt=1; status=completed; decision=baseline; started=2026-07-24T20:17:00.639725+00:00; finished=2026-07-24T20:19:27.925032+00:00; terminal_event=4e0dbbd0-fe20-4bd3-91e9-753d5306da08; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-token-adaln-v1-smoke/runs/pretrain-cls-adaln-smoke-seed0`; W&B=offline/unlinked (`63fee026`); checkpoint=retained; metrics=peak_accuracy=0.221600, final_accuracy=0.221600, step_to_90=2812, step_to_95=2812, active_seconds_to_90=133.375, active_seconds_to_95=133.375, step_auc=0.221600, active_time_auc=0.221600, active_seconds_at_step_horizon=133.375, cls_path_latency_median_ms=0.788000, cls_path_latency_p90_ms=0.796672; error=none
<!-- autoresearch-operation:{"content_sha256":"8e6ca4b5f103bf840a5a10de3766c006ad5f0442fb697d9cf33b2aa9bf7a5f3d","operation_id":"53ded8a23abcd54b80e814de2f3aaf0c"} -->

<!-- study:cls-token-adaln-v1:phase:no-promotion -->
## cls-token-adaln-v1

- Question: Can a single CLS token trained through a visually blinded, shared AdaLN predictor path preserve representation quality while reducing end-to-end and isolated CLS-prediction cost?
- Hypothesis: A single CLS token optimized against masked teacher patch targets through a visually blinded AdaLN MLP path will preserve baseline peak validation-probe accuracy within 0.005, reduce active training time at the common final optimizer-step horizon by at least 5 percent, and reduce isolated CLS-path latency.
- Mechanisms and exact changes:
  - `four-cls-legacy`: Mechanism: Run the current predictor twice, using student visual tokens for the main pass and all four student CLS tokens for the auxiliary pass. Changes: not recorded.
  - `single-cls-legacy`: Mechanism: Retain the full auxiliary cross-attention replay while supplying exactly one student CLS token. Changes: Set num_cls_tokens to 1.; Preserve the legacy auxiliary predictor replay and all other training settings.
  - `single-cls-adaln-blind`: Mechanism: Reuse each main predictor block's AdaLN-Zero MLP and output projection for target-position queries, skip all attention and visual tokens in the auxiliary path, and condition the main path on a constant zero embedding. Changes: Set num_cls_tokens to 1.; Replace the auxiliary full predictor replay with the shared visually blinded AdaLN MLP path.; Use a constant zero embedding for main-predictor AdaLN conditioning.
  - `single-cls-adaln-shared`: Mechanism: Use the same visually blinded AdaLN MLP auxiliary path as adaln-blind and condition the main predictor's shared AdaLN MLPs on the actual student CLS embedding. Changes: Set num_cls_tokens to 1.; Replace the auxiliary full predictor replay with the shared visually blinded AdaLN MLP path.; Condition the main predictor on the actual single CLS embedding.
- Launch code provenance:
  - `pretrain-four-cls-legacy-seed0`: parent=`dbc4dcce577f1291307b8db1947fb3d26cd0bc33` (`codex/research/cls-token-adaln-v1`), mjepa=`c63b014aacc1860e18b0f45aca65fad88396b95e` (`codex/research/cls-token-adaln-v1`), vit=`67eae23786b8e458334b695be8f8a879d6994a43` (`codex/research/cls-token-adaln-v1`)
  - `pretrain-single-cls-adaln-blind-seed0`: parent=`dbc4dcce577f1291307b8db1947fb3d26cd0bc33` (`codex/research/cls-token-adaln-v1`), mjepa=`c63b014aacc1860e18b0f45aca65fad88396b95e` (`codex/research/cls-token-adaln-v1`), vit=`67eae23786b8e458334b695be8f8a879d6994a43` (`codex/research/cls-token-adaln-v1`)
  - `pretrain-single-cls-adaln-shared-seed0`: parent=`dbc4dcce577f1291307b8db1947fb3d26cd0bc33` (`codex/research/cls-token-adaln-v1`), mjepa=`c63b014aacc1860e18b0f45aca65fad88396b95e` (`codex/research/cls-token-adaln-v1`), vit=`67eae23786b8e458334b695be8f8a879d6994a43` (`codex/research/cls-token-adaln-v1`)
  - `pretrain-single-cls-legacy-seed0`: parent=`dbc4dcce577f1291307b8db1947fb3d26cd0bc33` (`codex/research/cls-token-adaln-v1`), mjepa=`c63b014aacc1860e18b0f45aca65fad88396b95e` (`codex/research/cls-token-adaln-v1`), vit=`67eae23786b8e458334b695be8f8a879d6994a43` (`codex/research/cls-token-adaln-v1`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/mjepa-cifar10/logs/research/cls-token-adaln-v1/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-four-cls-legacy-seed0`: attempt=1; status=completed; decision=baseline; started=2026-07-24T20:23:07.112490+00:00; finished=2026-07-24T23:30:05.862877+00:00; terminal_event=aeda81a4-527d-4833-a8a5-318f85d43f30; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-token-adaln-v1/runs/pretrain-four-cls-legacy-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/c72c92c8); checkpoint=retained; metrics=peak_accuracy=0.910000, final_accuracy=0.908800, step_to_90=6090, step_to_95=7830, active_seconds_to_90=3936.280, active_seconds_to_95=5053.621, step_auc=0.801230, active_time_auc=0.791184, active_seconds_at_step_horizon=11197.841, cls_path_latency_median_ms=14.198784, cls_path_latency_p90_ms=14.665728; error=none
- `pretrain-single-cls-adaln-blind-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-24T23:22:09.062282+00:00; finished=2026-07-25T02:14:45.550856+00:00; terminal_event=bd409c9f-ef6d-488d-b9b4-40b1faceb122; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-token-adaln-v1/runs/pretrain-single-cls-adaln-blind-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/0ba4f419); checkpoint=retained; metrics=peak_accuracy=0.833400, final_accuracy=0.827200, step_to_90=11310, step_to_95=censored, active_seconds_to_90=6724.570, active_seconds_to_95=censored, step_auc=0.747240, active_time_auc=0.746737, active_seconds_at_step_horizon=10338.643, cls_path_latency_median_ms=10.262528, cls_path_latency_p90_ms=11.228160; error=none
- `pretrain-single-cls-adaln-shared-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-24T23:30:21.987160+00:00; finished=2026-07-25T02:24:05.263455+00:00; terminal_event=dc57c87f-775f-4fdc-81df-f4483e44478b; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-token-adaln-v1/runs/pretrain-single-cls-adaln-shared-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/e8337169); checkpoint=retained; metrics=peak_accuracy=0.767200, final_accuracy=0.756000, step_to_90=censored, step_to_95=censored, active_seconds_to_90=censored, active_seconds_to_95=censored, step_auc=0.695840, active_time_auc=0.695153, active_seconds_at_step_horizon=10407.015, cls_path_latency_median_ms=10.270192, cls_path_latency_p90_ms=10.858496; error=none
- `pretrain-single-cls-legacy-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-24T20:23:07.168827+00:00; finished=2026-07-24T23:21:38.088043+00:00; terminal_event=6fdc2a5a-d5ee-445a-904c-ade27b5a356d; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-token-adaln-v1/runs/pretrain-single-cls-legacy-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/1e9fbdfe); checkpoint=retained; metrics=peak_accuracy=0.828600, final_accuracy=0.822800, step_to_90=9135, step_to_95=censored, active_seconds_to_90=5630.461, active_seconds_to_95=censored, step_auc=0.737138, active_time_auc=0.732708, active_seconds_at_step_horizon=10690.491, cls_path_latency_median_ms=13.760000, cls_path_latency_p90_ms=13.969408; error=none
<!-- autoresearch-operation:{"content_sha256":"977ba6fc67fdb78bc146286c14de677e26d3c484299e47df6d07340badd956f2","operation_id":"cls-token-adaln-v1-interpretation-2026-07-25-v1"} -->

## cls-token-adaln-v1 interpretation (2026-07-25)

- Outcome: The blinded AdaLN path reduced active time at step 17,400 by 7.67% and isolated median latency by 27.72%, but lost 0.0766 absolute peak validation accuracy and 0.0444 active-time AUC versus the four-CLS baseline. Shared AdaLN reduced active time by 7.06% and isolated latency by 27.67%, but lost 0.1428 peak accuracy.
- Mechanism evidence: Reducing the legacy model from four CLS tokens to one lost 0.0814 peak accuracy. Blinded AdaLN recovered only 0.0048 over that single-CLS control, while sharing CLS conditioning with the main predictor lost 0.0662 relative to blinded AdaLN. Positive final shuffled-minus-true auxiliary loss gaps for both AdaLN variants show that predictions remained sensitive to CLS identity, but this dependence did not preserve online-probe quality.
- Decision: Reject all three candidates. Do not run paired confirmation, supervised fine-tuning, or the official test set.
- Next falsifiable hypothesis: In a separate preregistered study, add a direct loss from one student CLS token to a pooled teacher-global target alongside the blinded patch-target loss. Require at least 0.05 absolute peak-accuracy recovery over blinded AdaLN while retaining at least a 5% common-step active-time gain and keeping student visual tokens unavailable to the auxiliary predictor.
<!-- autoresearch-operation:{"content_sha256":"854694eea42ba52ec80b767a22ff28343c0e4fe3d3621bf221c038ec933f87e4","operation_id":"cls-token-adaln-v1-retention-2026-07-25-v1"} -->

## cls-token-adaln-v1 retention (2026-07-25)

- Baseline protection: Retained `checkpoint.pt` and `backbone.safetensors` for `pretrain-four-cls-legacy-seed0`.
- Rejected candidates: Deleted `checkpoint.pt` and `backbone.safetensors` for `pretrain-single-cls-legacy-seed0`, `pretrain-single-cls-adaln-blind-seed0`, and `pretrain-single-cls-adaln-shared-seed0`.
- Storage: Freed 2,095,186,459 bytes. The deleted weights are not recoverable; metrics, configuration, provenance, and terminal records remain.
- External record: Republished the study summary to W&B after retention with each rejected run marked `deleted-not-recoverable`.
<!-- autoresearch-operation:{"content_sha256":"c8ac40381d001e121cf97c382bb20d88f85b8213b2b0e3607072baa4ab0528ad","operation_id":"cls-global-target-v1-preregistration-2026-07-25-v1"} -->

## cls-global-target-v1 preregistration (2026-07-25)

- Question: Does direct regression from one student CLS token to a pooled teacher-global target recover representation quality while the blinded AdaLN patch predictor preserves its cost advantage?
- Mechanism: Compute float32 MSE directly between the only student CLS token and the arithmetic mean of all full-image EMA-teacher visual tokens. Keep the existing unit-weight blinded patch-target loss. Do not add a projector, predictor, normalization step, or access from the blinded predictor to student visual tokens.
- Seed-0 screen: Run a fresh four-CLS legacy baseline, a fresh single-CLS blinded-AdaLN control, and direct-global-loss weights 0.1 and 0.5. Do not add fallback variants.
- Promotion: Require at least 0.05 peak validation-accuracy gain over the fresh blinded control. Also require at least 5 percent lower active time at the common final optimizer step, lower isolated median CLS-path latency, and no more than 0.0266 peak-accuracy loss versus the fresh four-CLS baseline. Disable the accuracy-only, time-to-95-only, and AUC-only routes.
- Confirmation: If one candidate qualifies, run fresh baseline and winner trials at seeds 1 and 2. Require the three-seed cost gate and at least two paired active-time and latency improvements. Do not fine-tune or inspect the official test set without confirmation.
- Metrics: Record peak and final online-probe validation accuracy, fixed-target convergence, common-horizon step and active-time AUC, active seconds at the common step, isolated-path latency, CLS-patch alignment, true and shuffled patch-target loss, true and shuffled global-target loss, and student/teacher target norms.
- Data and leakage control: Use the fixed 45,000/5,000 stratified CIFAR-10 training split. The teacher remains detached under inference mode. Reserve the official test set for a confirmed baseline and winner.
- Resources: At most eight scientific pretraining trials, two concurrent jobs, physical GPUs 1 and 2, and 24 hours per job. Require the repository storage reserve before every launch.
- Provenance and tracking: Use `codex/research/cls-global-target-v1`, parent SHA captured at launch, mjepa `c63b014aacc1860e18b0f45aca65fad88396b95e`, vit `67eae23786b8e458334b695be8f8a879d6994a43`, and online W&B destination `tidalpaladin/mjepa-cifar10`. Launch emits metrics, configs, and provenance; summary emits metrics and provenance.
- Managed paths: Specification `research/studies/cls-global-target-v1.yaml`; state and run artifacts under `logs/research/cls-global-target-v1`.
- Stopping and retention: Stop without replication if neither candidate passes both controls. Retain every managed checkpoint and backbone because destructive retention is not authorized.
<!-- autoresearch-operation:{"content_sha256":"d1472600ae60a06601ef879f0e75803669494ed611a2de758a5c9b6271c5bb12","operation_id":"cls-global-target-v1-smoke-preregistration-2026-07-25-v1"} -->

## cls-global-target-v1-smoke preregistration (2026-07-25)

- Purpose: Exercise one online-W&B GPU epoch with global-loss weight 0.1 before the scientific screen. Require finite raw and weighted losses, global and patch shuffle diagnostics, student gradients, isolated-path benchmark output, progress and first-cycle events, checkpoint and backbone files, resume, summary, accepted notification, and retained weights.
- Managed paths: Specification `research/studies/cls-global-target-v1-smoke.yaml`; state and run artifacts under `logs/research/cls-global-target-v1-smoke`.
- Rejection: Do not launch the formal study if any required metric, recovery artifact, or lifecycle transition is missing.
<!-- autoresearch-operation:{"content_sha256":"364c0d164e5b1602709b2c9cca49c55563051debdd68cc1efdb2047f321378fc","operation_id":"40182e799fde5e51e1a19014232d2dc3"} -->

<!-- study:cls-global-target-v1-smoke:phase:no-promotion -->
## cls-global-target-v1-smoke

- Question: Can direct CLS-to-teacher-global regression train, validate, checkpoint, resume, summarize, and notify through one managed GPU epoch?
- Hypothesis: The one-epoch smoke run will produce finite raw and weighted global losses, identity-sensitive global and patch diagnostics, valid student gradients, a recoverable checkpoint, an isolated-path benchmark, and accepted lifecycle notifications.
- Mechanisms and exact changes:
  - `cls-global-target-smoke`: Mechanism: Exercise the direct student-CLS to pooled-teacher MSE alongside the blinded AdaLN patch-target path. Changes: Use one CLS token and adaln_blind mode.; Add cls_global_target_loss_weight 0.1.; Use a one-block, one-epoch mechanical configuration.
- Launch code provenance:
  - `pretrain-cls-global-target-smoke-seed0`: parent=`12c0abd72ae78f0002bfe6e16afe8bd5197afbf6` (`codex/research/cls-global-target-v1`), mjepa=`c63b014aacc1860e18b0f45aca65fad88396b95e` (`codex/research/cls-token-adaln-v1`), vit=`67eae23786b8e458334b695be8f8a879d6994a43` (`codex/research/cls-token-adaln-v1`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/mjepa-cifar10/logs/research/cls-global-target-v1-smoke/summary.json`; external_detail=True
- Conclusion: The baseline smoke run completed; no candidates were configured for promotion.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-cls-global-target-smoke-seed0`: attempt=1; status=completed; decision=baseline; started=2026-07-25T11:19:38.393621+00:00; finished=2026-07-25T11:21:53.149084+00:00; terminal_event=67663664-0250-4f6c-8de5-b8787444e410; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-global-target-v1-smoke/runs/pretrain-cls-global-target-smoke-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/fce11404); checkpoint=retained; metrics=peak_accuracy=0.217200, final_accuracy=0.217200, step_to_90=2812, step_to_95=2812, active_seconds_to_90=121.405, active_seconds_to_95=121.405, step_auc=0.217200, active_time_auc=0.217200, active_seconds_at_step_horizon=121.405, cls_path_latency_median_ms=0.775168, cls_path_latency_p90_ms=0.790528; error=none
<!-- autoresearch-operation:{"content_sha256":"2bc884140a2406d2e198d62f564fb2233ff7fa9fa455032b16b234aa2d655dbc","operation_id":"cls-global-target-v1-smoke-interpretation-2026-07-25-v1"} -->

## cls-global-target-v1-smoke interpretation (2026-07-25)

- Outcome: Mechanical validation passed. The one-epoch online run completed at optimizer step 2,812 in 121.405 active seconds with peak validation-probe accuracy 0.2172 and isolated-path median latency 0.775168 ms.
- Loss evidence: W&B contains 56 paired raw and weighted global-loss records. Every value is finite, the weighted value equals 0.1 times the raw value exactly, and raw loss declined from 0.591156 to 0.027604 across the recorded history.
- Identity evidence: On the deterministic validation batch, global shuffled-minus-true loss was 0.203268 and blinded patch shuffled-minus-true loss was 0.130524. Both positive gaps show sensitivity to the paired CLS representation.
- Recovery evidence: The first-cycle and terminal notifications were accepted; terminal status is completed with exit code 0; checkpoint.pt and backbone.safetensors are retained. The exact checkpoint restored and exited without another epoch. The first resume attempt exposed a recomputed-benchmark W&B config collision; a regression-tested fix now preserves the launch benchmark on resume.
- Decision: Proceed to the preregistered four-run seed-0 screen after committing and pushing the resume fix, then passing formal preflight and dry-run checks.
<!-- autoresearch-operation:{"content_sha256":"90dc5e0467d05759e1566c4f8aa76654c870a0c3d1089bb06d126da7ed8235ae","operation_id":"61204f8114416cf7e016f770ab00dc30"} -->

<!-- study:cls-global-target-v1:phase:no-promotion -->
## cls-global-target-v1

- Question: Does direct regression from one student CLS token to a pooled teacher-global target recover representation quality while the blinded AdaLN patch predictor preserves its cost advantage?
- Hypothesis: Adding a direct MSE loss from the single student CLS token to the mean of the full teacher visual-token sequence will improve peak validation-probe accuracy by at least 0.05 over a fresh blinded-AdaLN control. A qualifying candidate must also remain within 0.0266 peak accuracy of a fresh four-CLS baseline, reduce common-step active time by at least 5 percent, and reduce isolated CLS-path latency.
- Mechanisms and exact changes:
  - `four-cls-legacy`: Mechanism: Run the current predictor twice, using student visual tokens for the main pass and four student CLS tokens for the auxiliary pass. Changes: not recorded.
  - `single-cls-adaln-blind-control`: Mechanism: Predict masked teacher patches from one CLS-conditioned, attention-free AdaLN MLP path while keeping the main predictor conditioned on zero. Changes: Set num_cls_tokens to 1.; Keep the blinded patch-target loss at unit weight.; Do not add a direct CLS global-target loss.
  - `cls-global-mse-w0p1`: Mechanism: Add projector-free MSE from the single student CLS token to the arithmetic mean of all full-image teacher visual tokens, while retaining the blinded patch-target objective. Changes: Preserve the single-CLS adaln_blind architecture and unit-weight patch losses.; Add cls_global_target_loss_weight 0.1.
  - `cls-global-mse-w0p5`: Mechanism: Add the same projector-free CLS-to-pooled-teacher MSE at five times the lower candidate weight, with no other training change. Changes: Preserve the single-CLS adaln_blind architecture and unit-weight patch losses.; Add cls_global_target_loss_weight 0.5.
- Launch code provenance:
  - `pretrain-cls-global-mse-w0p1-seed0`: parent=`7728a962318b6f5f5135f701675c99f724fab884` (`codex/research/cls-global-target-v1`), mjepa=`c63b014aacc1860e18b0f45aca65fad88396b95e` (`codex/research/cls-token-adaln-v1`), vit=`67eae23786b8e458334b695be8f8a879d6994a43` (`codex/research/cls-token-adaln-v1`)
  - `pretrain-cls-global-mse-w0p5-seed0`: parent=`7728a962318b6f5f5135f701675c99f724fab884` (`codex/research/cls-global-target-v1`), mjepa=`c63b014aacc1860e18b0f45aca65fad88396b95e` (`codex/research/cls-token-adaln-v1`), vit=`67eae23786b8e458334b695be8f8a879d6994a43` (`codex/research/cls-token-adaln-v1`)
  - `pretrain-four-cls-legacy-seed0`: parent=`7728a962318b6f5f5135f701675c99f724fab884` (`codex/research/cls-global-target-v1`), mjepa=`c63b014aacc1860e18b0f45aca65fad88396b95e` (`codex/research/cls-token-adaln-v1`), vit=`67eae23786b8e458334b695be8f8a879d6994a43` (`codex/research/cls-token-adaln-v1`)
  - `pretrain-single-cls-adaln-blind-control-seed0`: parent=`7728a962318b6f5f5135f701675c99f724fab884` (`codex/research/cls-global-target-v1`), mjepa=`c63b014aacc1860e18b0f45aca65fad88396b95e` (`codex/research/cls-token-adaln-v1`), vit=`67eae23786b8e458334b695be8f8a879d6994a43` (`codex/research/cls-token-adaln-v1`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/mjepa-cifar10/logs/research/cls-global-target-v1/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-cls-global-mse-w0p1-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-25T14:25:29.913731+00:00; finished=2026-07-25T17:18:37.462011+00:00; terminal_event=61255dbd-f0d8-442d-8f4f-cb0862ab6fef; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-global-target-v1/runs/pretrain-cls-global-mse-w0p1-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/88db23b1); checkpoint=retained; metrics=peak_accuracy=0.752400, final_accuracy=0.746400, step_to_90=censored, step_to_95=censored, active_seconds_to_90=censored, active_seconds_to_95=censored, step_auc=0.676905, active_time_auc=0.676617, active_seconds_at_step_horizon=10370.936, cls_path_latency_median_ms=10.264576, cls_path_latency_p90_ms=11.107328; error=none
- `pretrain-cls-global-mse-w0p5-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-25T14:39:08.926694+00:00; finished=2026-07-25T17:32:44.451689+00:00; terminal_event=83a885bc-1d4a-46ee-b7ef-2c20f9f478c9; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-global-target-v1/runs/pretrain-cls-global-mse-w0p5-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/c226c536); checkpoint=retained; metrics=peak_accuracy=0.689000, final_accuracy=0.679400, step_to_90=censored, step_to_95=censored, active_seconds_to_90=censored, active_seconds_to_95=censored, step_auc=0.620068, active_time_auc=0.619684, active_seconds_at_step_horizon=10399.280, cls_path_latency_median_ms=10.273792, cls_path_latency_p90_ms=10.939392; error=none
- `pretrain-four-cls-legacy-seed0`: attempt=1; status=completed; decision=baseline; started=2026-07-25T11:31:57.220139+00:00; finished=2026-07-25T14:38:42.300528+00:00; terminal_event=fd6c54d0-b83d-40bc-9322-89e613371234; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-global-target-v1/runs/pretrain-four-cls-legacy-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/e1b25eec); checkpoint=retained; metrics=peak_accuracy=0.910000, final_accuracy=0.908800, step_to_90=6090, step_to_95=7830, active_seconds_to_90=3920.513, active_seconds_to_95=5038.554, step_auc=0.801230, active_time_auc=0.792308, active_seconds_at_step_horizon=11188.104, cls_path_latency_median_ms=14.180352, cls_path_latency_p90_ms=14.379008; error=none
- `pretrain-single-cls-adaln-blind-control-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-25T11:31:57.281440+00:00; finished=2026-07-25T14:24:51.577541+00:00; terminal_event=36818c8f-a743-4799-a443-deeecc3f829b; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-global-target-v1/runs/pretrain-single-cls-adaln-blind-control-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/f8bcfa68); checkpoint=retained; metrics=peak_accuracy=0.833400, final_accuracy=0.827200, step_to_90=11310, step_to_95=censored, active_seconds_to_90=6734.122, active_seconds_to_95=censored, step_auc=0.747240, active_time_auc=0.747036, active_seconds_at_step_horizon=10357.517, cls_path_latency_median_ms=10.071552, cls_path_latency_p90_ms=11.057152; error=none
<!-- autoresearch-operation:{"content_sha256":"f6129d6f288ae97f24d3cd10c11591f629fe25e24148de9be480e9b2886c4771","operation_id":"cls-global-target-v1-interpretation-2026-07-25-v1"} -->

## cls-global-target-v1 interpretation (2026-07-25)

- Outcome: Reject projector-free raw-space MSE from one student CLS token to the mean EMA-teacher visual token. Neither weight recovered representation quality, so the study stops at the four-run seed-0 screen.
- Gate results: Weight 0.1 reduced common-step active time by 7.30 percent and isolated median latency by 27.61 percent versus the four-CLS baseline, but its 0.7524 peak accuracy was 0.0810 below the blinded control and 0.1576 below baseline. Weight 0.5 reduced active time by 7.05 percent and latency by 27.55 percent, but its 0.6890 peak accuracy was 0.1444 below the control and 0.2210 below baseline. Both missed the required 0.8834 peak threshold.
- Dose response: Increasing the loss weight from 0.1 to 0.5 reduced peak accuracy by another 0.0634 and active-time AUC by another 0.0569. The direct objective therefore degraded probe quality more as its influence increased.
- Mechanism evidence: Weight 0.1 ended with true global loss 0.0518, global shuffle gap 0.3657, and patch shuffle gap 0.3699, yet probe quality remained poor. Identity sensitivity alone was not sufficient. Weight 0.5 drove true global loss to 0.00547 while final student and teacher target norms fell to 3.97 and 3.84, and its global and patch shuffle gaps fell to 0.0550 and 0.0580. The coupled norm and gap reductions are consistent with an easy low-scale EMA solution rather than richer global compression.
- Decision: Do not launch confirmation, supervised fine-tuning, or official-test evaluation. The blinded control and both candidates are rejected; the fresh four-CLS run remains the baseline.
- Tracking and timing: All four W&B runs finished, every lifecycle notification was accepted, and summary publication reported no errors. The study spanned 21,647.232 wall seconds; summed run wall time was 42,382.450 seconds.
- Retention: Retain every checkpoint and backbone as preregistered. No destructive retention action is authorized or applied.
- Next falsifiable hypothesis: In a separate preregistered study, replace raw-space regression with a disposable projected global objective that centers and unit-normalizes the pooled teacher target and enforces a batch variance floor on the student projection. Test whether removing scale as an optimization shortcut recovers at least 0.05 peak accuracy over the blinded control while preserving the same active-time and latency gates. Do not treat this as a fallback variant of the closed study.
<!-- autoresearch-operation:{"content_sha256":"02325521a8849efd17eab73e029f56e48c37c11d3c12982024abc06ec6920847","operation_id":"cls-up-project-v1-preregistration-2026-07-25-v1"} -->

## cls-up-project-v1 preregistration (2026-07-25)

- Question: Can one backbone CLS token preserve the strong four-CLS baseline quality when a learned affine map expands it to four context tokens for the unchanged legacy predictor replay?
- Mechanism: Encode one student CLS token, apply a trainable affine map from D to 4D, reshape it to four D-dimensional slots, and use those slots only as context for the auxiliary legacy cross-attention predictor pass. Keep the main visual-token predictor pass unchanged.
- Information bottleneck: The auxiliary path receives no student visual tokens, teacher features, nonlinearity, normalization, or slot embeddings. All four context slots are learned views of the same D-dimensional student CLS state.
- Fixed reference: Reuse `cls-global-target-v1/pretrain-four-cls-legacy-seed0`. Its exact 40-point validation curve is committed at `research/baselines/cls-global-target-v1-four-cls-legacy-seed0.metrics.jsonl` with SHA-256 `81a387a429495ed52cd03f97b646e32f288cccac23bcb063611f975f2b1d35a9`.
- Run plan: Launch only `pretrain-single-cls-projected-seed0`. This candidate-only follow-up uses one scientific pretraining trial, physical GPU 1 or 2, one concurrent job, and a 24-hour timeout. Do not add fallback variants or launch paired confirmation.
- Primary hypothesis gate: Peak online-probe validation accuracy must be at least 0.9050, no more than 0.005 below the fixed baseline peak of 0.9100. The repository’s stricter standard promotion routes remain unchanged; passing only this equivalence gate supports the mechanism hypothesis but is not a reference promotion or confirmation.
- Secondary metrics: Record final accuracy, fixed-target convergence, common-horizon AUC and active time, true and shuffled auxiliary CLS losses, CLS-patch alignment, isolated path latency, and executed parameter count.
- Data and leakage control: Use the fixed 45,000/5,000 stratified CIFAR-10 training split. The teacher remains detached under inference mode. Do not inspect the official test set or launch supervised evaluation.
- Tracking and provenance: Use online W&B at `tidalpaladin/mjepa-cifar10`, group `cls-up-project-v1`. Launch emits metrics, configs, and provenance; summary emits metrics and provenance. The parent and local tandem SHAs are fixed before launch.
- Retention: Retain the candidate checkpoint and backbone because destructive retention is not authorized.
<!-- autoresearch-operation:{"content_sha256":"ef380213c42b5dd3bcff7bb4b3bad7c5068889b22ab4047a0a78f07fbdf30cb0","operation_id":"cls-up-project-v1-smoke-preregistration-2026-07-25-v1"} -->

## cls-up-project-v1-smoke preregistration (2026-07-25)

- Purpose: Exercise one online-W&B GPU epoch with the projected single-CLS path before the scientific candidate.
- Required evidence: Four-token projected auxiliary context, projection gradients, isolated-path latency and parameter count that include the projection, finite training and validation metrics, progress and first-cycle events, checkpoint and backbone files, summary recovery, and accepted lifecycle notifications.
- Managed paths: Specification `research/studies/cls-up-project-v1-smoke.yaml`; state and run artifacts under `logs/research/cls-up-project-v1-smoke`.
- Resources: One mechanical pretraining run, one concurrent job on physical GPU 1 or 2, and a one-hour timeout.
- Rejection: Do not launch the scientific candidate if any required gradient, metric, benchmark, recovery artifact, or lifecycle transition is missing.
- Retention: Retain the smoke checkpoint through formal launch validation.
<!-- autoresearch-operation:{"content_sha256":"dbf48a9f29c7c63aca0e3739516c9ef86ff4f6926a76fbfd81db8929cfc70e25","operation_id":"86725410dea38c713e9ea6b75e280ee7"} -->

<!-- study:cls-up-project-v1-smoke:phase:no-promotion -->
## cls-up-project-v1-smoke

- Question: Can the projected single-CLS path train, validate, benchmark, checkpoint, summarize, and notify through one managed GPU epoch?
- Hypothesis: The one-epoch smoke run will complete with a four-token projected auxiliary context, projection gradients, online W&B telemetry, isolated-path benchmark, first-cycle checkpoint, and accepted lifecycle notifications.
- Mechanisms and exact changes:
  - `cls-projected-smoke`: Mechanism: Exercise the learned one-to-four CLS projection and unchanged legacy predictor replay at smoke scale. Changes: Use one CLS token and projected_cross_attention mode.; Use a one-block, one-epoch mechanical configuration.
- Launch code provenance:
  - `pretrain-cls-projected-smoke-seed0`: parent=`b28eaf683f44f58c313f342cc94bcc4c0143317d` (`codex/research/cls-up-project-v1`), mjepa=`2b2ed73bdc53c13790c49b3e8bd1c6462b691120` (`codex/research/cls-up-project-v1`), vit=`67eae23786b8e458334b695be8f8a879d6994a43` (`codex/research/cls-token-adaln-v1`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/mjepa-cifar10/logs/research/cls-up-project-v1-smoke/summary.json`; external_detail=True
- Conclusion: The baseline smoke run completed; no candidates were configured for promotion.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-cls-projected-smoke-seed0`: attempt=1; status=completed; decision=baseline; started=2026-07-25T18:57:47.488922+00:00; finished=2026-07-25T19:00:36.869067+00:00; terminal_event=34411b30-5fc8-42a1-a80b-4427eb8d3b8a; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-up-project-v1-smoke/runs/pretrain-cls-projected-smoke-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/774fcc78); checkpoint=retained; metrics=peak_accuracy=0.226200, final_accuracy=0.226200, step_to_90=2812, step_to_95=2812, active_seconds_to_90=152.945, active_seconds_to_95=152.945, step_auc=0.226200, active_time_auc=0.226200, active_seconds_at_step_horizon=152.945, cls_path_latency_median_ms=1.784352, cls_path_latency_p90_ms=1.804288; error=none
<!-- autoresearch-operation:{"content_sha256":"cd59bd9fd9a48d2412b09f7723bc639ae01b47cd261b52c4c474f6bdc04eef19","operation_id":"513ce505f641e947d531ec0f3f2e8a07"} -->

<!-- study:cls-up-project-v1:phase:no-promotion -->
## cls-up-project-v1

- Question: Can one backbone CLS token preserve the strong four-CLS baseline quality when a learned affine map expands it to four context tokens for the unchanged legacy predictor replay?
- Hypothesis: The projected single-CLS candidate will reach at least 0.9050 peak online-probe validation accuracy, no more than 0.005 below the fixed seed-0 four-CLS baseline peak of 0.9100.
- Mechanisms and exact changes:
  - `four-cls-legacy`: Mechanism: Run the predictor twice, using student visual tokens for the main pass and four student CLS tokens for the auxiliary legacy cross-attention pass. Changes: not recorded.
  - `single-cls-projected`: Mechanism: Encode one student CLS token, apply one trainable affine map from D to 4D, reshape it to four D-dimensional context tokens, and use those tokens only in the auxiliary legacy cross-attention predictor pass. Changes: Set backbone num_cls_tokens from 4 to 1.; Set cls_prediction_mode to projected_cross_attention.; Add one affine D-to-4D projection with truncated-normal weight initialization at standard deviation 0.02 and zero bias.
- Launch code provenance:
  - `pretrain-single-cls-projected-seed0`: parent=`9e598eee12b1200258a5e77b3bc72b362a2b3a81` (`codex/research/cls-up-project-v1`), mjepa=`2b2ed73bdc53c13790c49b3e8bd1c6462b691120` (`codex/research/cls-up-project-v1`), vit=`67eae23786b8e458334b695be8f8a879d6994a43` (`codex/research/cls-token-adaln-v1`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/mjepa-cifar10/logs/research/cls-up-project-v1/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-single-cls-projected-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-25T19:05:47.036135+00:00; finished=2026-07-25T22:05:15.121547+00:00; terminal_event=b59d9ae3-443a-44bb-95ad-a8f0ecc24578; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-up-project-v1/runs/pretrain-single-cls-projected-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/bad73acf); checkpoint=retained; metrics=peak_accuracy=0.872400, final_accuracy=0.872400, step_to_90=7395, step_to_95=14355, active_seconds_to_90=4576.421, active_seconds_to_95=8872.851, step_auc=0.775052, active_time_auc=0.774680, active_seconds_at_step_horizon=10751.296, cls_path_latency_median_ms=14.311936, cls_path_latency_p90_ms=14.539776; error=none
<!-- autoresearch-operation:{"content_sha256":"4e5a2f4453ddb9fb54ce1747396088bbfee199be9a5333d962db377214989e55","operation_id":"cls-register-slots-v1-preregistration-2026-07-26-v1"} -->
## cls-register-slots-v1 preregistration (2026-07-26)

- Question: Can a backbone with exactly one CLS readout match the four-CLS reference when the removed CLS tokens are reclassified as registers and the auxiliary predictor still receives only the one CLS embedding?
- Prior evidence: The raw single-CLS legacy path peaked at 0.8286 and the D-to-4D projected path peaked at 0.8724 versus 0.9100 for four CLS tokens. The final main JEPA loss was also worse for the projected candidate (0.7080 versus 0.5017), which identifies lost backbone prefix capacity as a separate mechanism from predictor context capacity.
- Fixed reference: Reuse `cls-global-target-v1/pretrain-four-cls-legacy-seed0`. Its 40-point validation curve is committed at `research/baselines/cls-global-target-v1-four-cls-legacy-seed0.metrics.jsonl` with SHA-256 `81a387a429495ed52cd03f97b646e32f288cccac23bcb063611f975f2b1d35a9`.
- Initial screen: Run seed 0 for `single-cls-register-legacy`, `single-cls-register-slot-bias`, and `single-cls-register-projected`. Every candidate has one CLS plus seven registers, preserving the baseline prefix length of eight. The auxiliary path and online probe can access only the one CLS token; register and visual tokens remain hidden from the auxiliary replay.
- Predictor factors: Legacy uses the raw CLS. Slot bias broadcasts the CLS to four contexts and adds four learned D-dimensional slot identities. Projected uses the prior dense D-to-4D map. This orders candidates from no expansion parameters, to 4D parameters, to 4D-squared plus 4D parameters.
- Equivalence gate: Require peak accuracy at least 0.9050, step to the fixed 95-percent target no greater than 8,613, active seconds to that target no greater than 5,542.4093, step AUC at least 0.79623, and active-time AUC at least 0.791583. Every threshold must pass. This is a seed-0 equivalence result, not confirmation or a standard reference promotion.
- Selection: Among equivalence-qualified candidates, prefer fewer learned expansion parameters, then active-time AUC, peak accuracy, and time to the 95-percent target. Do not rerun the known 0.8724 four-register projector control.
- Resources and stopping: Launch three candidate-only scientific trials at seed 0, at most two concurrently on physical GPUs 1 and 2, with a 24-hour timeout per run. Four study trials remain reserved, but require a dated amendment before use. Do not launch confirmation or supervised evaluation without a separately authorized linked allocation.
- Data and tracking: Use the fixed 45,000/5,000 stratified CIFAR-10 split and keep the official test set untouched. Use online W&B at `tidalpaladin/mjepa-cifar10`, group `cls-register-slots-v1`; launch emits metrics, configs, and provenance, and summary emits metrics and provenance.
- Retention: Retain every new checkpoint and backbone because destructive retention is not authorized.
<!-- autoresearch-operation:{"content_sha256":"11ead2c247e52a0bb44af5d9a67e71e1d09fd8e396f3eba5b9eca49fc365fa39","operation_id":"cls-register-slots-v1-smoke-preregistration-2026-07-26-v1"} -->
## cls-register-slots-v1-smoke preregistration (2026-07-26)

- Purpose: Exercise one managed online-W&B GPU epoch for the new additive-slot mode and exact-path CLS diagnostic before scientific launch.
- Required evidence: Exactly one backbone CLS token; four predictor contexts equal to the CLS plus learned slot biases; gradients for every slot-bias parameter; no visual or register tokens in the auxiliary path; exact-path shuffled-CLS diagnostics; isolated-path latency and parameter count; finite train and validation metrics; progress and first-cycle events; checkpoint and backbone files; resumable metadata; summary recovery; and accepted lifecycle notifications.
- Managed paths: Specification `research/studies/cls-register-slots-v1-smoke.yaml`; state and run artifacts under `logs/research/cls-register-slots-v1-smoke`.
- Resources: One mechanical pretraining run, one concurrent job on physical GPU 1 or 2, and a one-hour timeout.
- Rejection: Do not launch the scientific screen if any required gradient, metric, benchmark, recovery artifact, or lifecycle transition is missing.
- Retention: Retain the smoke checkpoint through scientific launch validation.
<!-- autoresearch-operation:{"content_sha256":"64d1d66127a190440b847945dd4bf2511dbc536a36ee87dcaaf51be310a11205","operation_id":"f5d177a06408d8e0e79b916feaf673e6"} -->

<!-- study:cls-register-slots-v1-smoke:phase:no-promotion -->
## cls-register-slots-v1-smoke

- Question: Can the one-CLS register and additive-slot path train, validate, benchmark, checkpoint, recover, summarize, and notify through one managed GPU epoch?
- Hypothesis: The smoke run will complete with exactly one backbone CLS token, learned additive slot gradients, online W&B telemetry, an exact-path auxiliary diagnostic, an isolated-path benchmark, a first-cycle checkpoint, and accepted lifecycle notifications.
- Mechanisms and exact changes:
  - `cls-register-slot-bias-smoke`: Mechanism: Run one CLS token plus four registers and expand only the CLS as four additive predictor contexts. Changes: Use one CLS token and four register tokens.; Use slot_bias_cross_attention for the auxiliary predictor.
- Launch code provenance:
  - `pretrain-cls-register-slot-bias-smoke-seed0`: parent=`5dfe4689d26df650a457b2639cb2e19f19eaaffd` (`codex/research/cls-register-slots-v1`), mjepa=`836e740f43d7d21fc93a39ae351a2157125eebcf` (`codex/research/cls-register-slots-v1`), vit=`67eae23786b8e458334b695be8f8a879d6994a43` (`codex/research/cls-token-adaln-v1`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/mjepa-cifar10/logs/research/cls-register-slots-v1-smoke/summary.json`; external_detail=True
- Conclusion: The baseline smoke run completed; no candidates were configured for promotion.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-cls-register-slot-bias-smoke-seed0`: attempt=1; status=completed; decision=baseline; started=2026-07-26T16:19:52.545753+00:00; finished=2026-07-26T16:22:25.632496+00:00; terminal_event=bfeaac10-5322-4112-8ab2-0f58f9b92246; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-register-slots-v1-smoke/runs/pretrain-cls-register-slot-bias-smoke-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/25a8121e); checkpoint=retained; metrics=peak_accuracy=0.209600, final_accuracy=0.209600, step_to_90=2812, step_to_95=2812, active_seconds_to_90=139.046, active_seconds_to_95=139.046, step_auc=0.209600, active_time_auc=0.209600, active_seconds_at_step_horizon=139.046, cls_path_latency_median_ms=1.754112, cls_path_latency_p90_ms=1.766400; error=none
<!-- autoresearch-operation:{"content_sha256":"f0f743a69f907da84076eb137b7310747e4c43c103b413e5d2bb3dc94451ff79","operation_id":"d7695adbdb67759228c1aab5a6ddb9e2"} -->

<!-- study:cls-register-slots-v1:phase:no-promotion -->
## cls-register-slots-v1

- Question: Can a backbone with one CLS readout recover four-CLS quality and convergence by retaining the same eight-token prefix as one CLS plus seven registers, while the auxiliary predictor receives only that CLS?
- Hypothesis: At least one candidate will remain within 0.005 peak validation accuracy and 10 percent convergence time of the fixed four-CLS reference because the three reclassified register tokens preserve backbone scratch capacity while the single CLS remains the only global readout and auxiliary context source.
- Mechanisms and exact changes:
  - `four-cls-legacy`: Mechanism: Use four CLS tokens as the auxiliary legacy predictor context and mean them for the online probe. Changes: not recorded.
  - `single-cls-register-legacy`: Mechanism: Preserve eight backbone prefix tokens as one CLS plus seven registers; expose only the one CLS token to the unchanged auxiliary legacy predictor. Changes: Set backbone num_cls_tokens from 4 to 1.; Set backbone num_register_tokens from 4 to 7.
  - `single-cls-register-slot-bias`: Mechanism: Preserve one CLS plus seven registers, then add four learned D-dimensional predictor-owned slot biases to four broadcast views of the one CLS token. Changes: Reclassify three CLS tokens as registers.; Expand the only CLS token as CLS plus four learned slot biases for the auxiliary predictor.
  - `single-cls-register-projected`: Mechanism: Preserve one CLS plus seven registers, then apply the previously validated D-to-4D affine expansion only for the auxiliary predictor. Changes: Reclassify three CLS tokens as registers.; Expand the only CLS token with one learned D-to-4D affine map for the auxiliary predictor.
- Launch code provenance:
  - `pretrain-single-cls-register-legacy-seed0`: parent=`fd3f86cd89e7dbe45ace74263db1f52149220616` (`codex/research/cls-register-slots-v1`), mjepa=`836e740f43d7d21fc93a39ae351a2157125eebcf` (`codex/research/cls-register-slots-v1`), vit=`67eae23786b8e458334b695be8f8a879d6994a43` (`codex/research/cls-token-adaln-v1`)
  - `pretrain-single-cls-register-projected-seed0`: parent=`fd3f86cd89e7dbe45ace74263db1f52149220616` (`codex/research/cls-register-slots-v1`), mjepa=`836e740f43d7d21fc93a39ae351a2157125eebcf` (`codex/research/cls-register-slots-v1`), vit=`67eae23786b8e458334b695be8f8a879d6994a43` (`codex/research/cls-token-adaln-v1`)
  - `pretrain-single-cls-register-slot-bias-seed0`: parent=`fd3f86cd89e7dbe45ace74263db1f52149220616` (`codex/research/cls-register-slots-v1`), mjepa=`836e740f43d7d21fc93a39ae351a2157125eebcf` (`codex/research/cls-register-slots-v1`), vit=`67eae23786b8e458334b695be8f8a879d6994a43` (`codex/research/cls-token-adaln-v1`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/mjepa-cifar10/logs/research/cls-register-slots-v1/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-single-cls-register-legacy-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-26T16:25:26.969161+00:00; finished=2026-07-26T19:31:12.390004+00:00; terminal_event=78ba46d3-32ab-4c34-862f-6555bc0b4a46; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-register-slots-v1/runs/pretrain-single-cls-register-legacy-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/9431ca29); checkpoint=retained; metrics=peak_accuracy=0.842200, final_accuracy=0.833000, step_to_90=8265, step_to_95=censored, active_seconds_to_90=5291.221, active_seconds_to_95=censored, step_auc=0.746893, active_time_auc=0.746012, active_seconds_at_step_horizon=11127.988, cls_path_latency_median_ms=14.040064, cls_path_latency_p90_ms=14.292992; error=none
- `pretrain-single-cls-register-projected-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-26T22:43:46.267423+00:00; finished=2026-07-27T01:48:51.221673+00:00; terminal_event=313f43d9-d741-4149-97bc-f9fff41264e7; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-register-slots-v1/runs/pretrain-single-cls-register-projected-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/54e660f4); checkpoint=retained; metrics=peak_accuracy=0.886200, final_accuracy=0.886200, step_to_90=6960, step_to_95=10875, active_seconds_to_90=4440.698, active_seconds_to_95=6934.328, step_auc=0.784188, active_time_auc=0.783739, active_seconds_at_step_horizon=11087.592, cls_path_latency_median_ms=14.216192, cls_path_latency_p90_ms=14.586880; error=none
- `pretrain-single-cls-register-slot-bias-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-26T16:25:27.031300+00:00; finished=2026-07-26T19:30:16.558073+00:00; terminal_event=adc4518c-2dae-4dde-8ca3-a2a987251fd4; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-register-slots-v1/runs/pretrain-single-cls-register-slot-bias-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/838db696); checkpoint=retained; metrics=peak_accuracy=0.837400, final_accuracy=0.827600, step_to_90=8700, step_to_95=censored, active_seconds_to_90=5541.973, active_seconds_to_95=censored, step_auc=0.744620, active_time_auc=0.744265, active_seconds_at_step_horizon=11072.491, cls_path_latency_median_ms=14.126592, cls_path_latency_p90_ms=14.414848; error=none
<!-- autoresearch-operation:{"content_sha256":"f5cc709a4a8a4bc243921f5ac1a588ae8a70d3ca2700f99b8f96839ed9f75850","operation_id":"cls-register-slots-v1-residual-expansion-fallback-v1"} -->
## 2026-07-27 amendment: cls-register-slots-v1 residual expansion fallback

- Operation: `cls-register-slots-v1-residual-expansion-fallback-v1`
- Trigger: all three initial candidates failed the conjunctive seed-0 equivalence gate. The best candidate, `single-cls-register-projected`, peaked at 0.8862 against the 0.9050 floor, reached the 95% target at step 10,875 and 6,934.3 active seconds against ceilings of 8,613 and 5,542.4, and recorded step/active-time AUC of 0.784188/0.783739 against floors of 0.796230/0.791583.
- Interpretation: register reclassification recovered about 0.014 peak accuracy and direct affine expansion recovered another 0.044, while static slot identities, blinded AdaLN, and direct global-target losses did not help.
- New hypothesis: preserving the raw CLS embedding while learning four content-dependent residual views can close the remaining quality and convergence gap.
- Added trials: `single-cls-register-residual-projected` and `single-cls-register-residual-mlp`, both at seed 0 under the unchanged data, baseline reference, metrics, and equivalence thresholds.
- Budget: commit two of four reserved fallback trials, increasing the study cap from three to five. The final two trials remain unavailable without another dated amendment.
- Stopping rule: select the simpler residual affine expansion if it qualifies; otherwise select the residual MLP only if it satisfies every existing threshold. Do not replicate an unqualified result.
- Retention: retain all checkpoints and backbones; destructive retention remains unauthorized.
<!-- autoresearch-operation:{"content_sha256":"fc6c1cd980523456ef36fa5c2f63ac4d1a0dc40a5866c37f29c220a968dfc3da","operation_id":"cls-register-slots-v1-residual-expansion-linked-study-v1"} -->
## 2026-07-27 correction: linked residual expansion study

- Operation: `cls-register-slots-v1-residual-expansion-linked-study-v1`
- Corrects: `cls-register-slots-v1-residual-expansion-fallback-v1` execution packaging only.
- Reason: `launch --dry-run` confirmed that the terminal source study's atomic run registry remains fixed to its original three trials and does not schedule variants added after state creation.
- Resolution: restore `cls-register-slots-v1` to its three-run cap and execute the unchanged two residual candidates in linked study `cls-register-residual-v1` against the same hash-verified four-CLS reference, metrics, thresholds, data split, seed, and retention policy.
- Budget: the linked study consumes the same two reserved trials. Two reserved trials remain unavailable without another dated amendment.
- Scientific effect: none. No run launched before this correction, and the hypotheses, candidate configs, equivalence gate, and stopping rule are unchanged.
<!-- autoresearch-operation:{"content_sha256":"b9b1bf73012755a06f7473c2ffcad36bca792a92c2b588cd4ac2d4766164f007","operation_id":"089236daf9c8ae5f48cba47d48b7d023"} -->

<!-- study:cls-register-residual-v1-smoke:phase:no-promotion -->
## cls-register-residual-v1-smoke

- Question: Can the one-CLS register and residual nonlinear expansion path train, validate, benchmark, checkpoint, recover, summarize, and notify through one managed GPU epoch?
- Hypothesis: The smoke run will complete with exactly one backbone CLS token, seven registers, residual MLP gradients, online W&B telemetry, exact-path diagnostics, an isolated-path benchmark, a first-cycle checkpoint, and accepted lifecycle notifications.
- Mechanisms and exact changes:
  - `cls-register-residual-mlp-smoke`: Mechanism: Run one CLS token plus seven registers and expand only the CLS as four broadcast residual MLP contexts. Changes: Use one CLS token and seven register tokens.; Use residual_mlp_cross_attention for the auxiliary predictor.
- Launch code provenance:
  - `pretrain-cls-register-residual-mlp-smoke-seed0`: parent=`8ab3058a9d3b23d4e8cf2659d1e2279725297d50` (`codex/research/cls-register-slots-v1`), mjepa=`4d1c577fb57e0883544c908de9bf60d6bcfd909e` (`codex/research/cls-register-slots-v1`), vit=`67eae23786b8e458334b695be8f8a879d6994a43` (`codex/research/cls-token-adaln-v1`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/mjepa-cifar10/logs/research/cls-register-residual-v1-smoke/summary.json`; external_detail=True
- Conclusion: The baseline smoke run completed; no candidates were configured for promotion.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-cls-register-residual-mlp-smoke-seed0`: attempt=1; status=completed; decision=baseline; started=2026-07-27T02:13:08.871921+00:00; finished=2026-07-27T02:15:48.913636+00:00; terminal_event=47afc129-ad41-483c-b834-4d9adfb01cf4; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-register-residual-v1-smoke/runs/pretrain-cls-register-residual-mlp-smoke-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/8554eda1); checkpoint=retained; metrics=peak_accuracy=0.201600, final_accuracy=0.201600, step_to_90=2812, step_to_95=2812, active_seconds_to_90=145.795, active_seconds_to_95=145.795, step_auc=0.201600, active_time_auc=0.201600, active_seconds_at_step_horizon=145.795, cls_path_latency_median_ms=1.843168, cls_path_latency_p90_ms=1.857536; error=none
<!-- autoresearch-operation:{"content_sha256":"a02ed8f90dd4590c25be9a9fb97555da6cef0ccd2342c47d0d7036272eb32f22","operation_id":"06a41123ebc895195c0d2ef598a9f87e"} -->

<!-- study:cls-register-residual-v1:phase:no-promotion -->
## cls-register-residual-v1

- Question: Can a residual decoder of one final CLS embedding recover four-CLS quality and convergence while preserving a one-CLS backbone and excluding all visual and register tokens from the auxiliary path?
- Hypothesis: At least one residual expansion will satisfy every existing seed-0 equivalence threshold because broadcasting the raw CLS preserves its global signal while learned content-dependent residuals provide the four slot-specific views used by the strong legacy predictor.
- Mechanisms and exact changes:
  - `four-cls-legacy`: Mechanism: Use four CLS tokens as the auxiliary legacy predictor context and mean them for the online probe. Changes: not recorded.
  - `single-cls-register-residual-projected`: Mechanism: Preserve one CLS plus seven registers, broadcast the only CLS token to four predictor slots, and add one learned D-to-4D affine residual before the legacy auxiliary predictor. Changes: Reuse the one-CLS plus seven-register backbone.; Replace the direct affine expansion with broadcast CLS plus a learned affine residual.
  - `single-cls-register-residual-mlp`: Mechanism: Preserve one CLS plus seven registers, broadcast the only CLS token to four predictor slots, and add a learned D-to-D-to-4D GELU residual before the legacy auxiliary predictor. Changes: Reuse the one-CLS plus seven-register backbone.; Expand the only CLS token with a residual two-layer GELU MLP.
- Launch code provenance:
  - `pretrain-single-cls-register-residual-mlp-seed0`: parent=`e793e5fe76e69622708226d7b5c50f0ebeda180d` (`codex/research/cls-register-slots-v1`), mjepa=`4d1c577fb57e0883544c908de9bf60d6bcfd909e` (`codex/research/cls-register-slots-v1`), vit=`67eae23786b8e458334b695be8f8a879d6994a43` (`codex/research/cls-token-adaln-v1`)
  - `pretrain-single-cls-register-residual-projected-seed0`: parent=`e793e5fe76e69622708226d7b5c50f0ebeda180d` (`codex/research/cls-register-slots-v1`), mjepa=`4d1c577fb57e0883544c908de9bf60d6bcfd909e` (`codex/research/cls-register-slots-v1`), vit=`67eae23786b8e458334b695be8f8a879d6994a43` (`codex/research/cls-token-adaln-v1`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/mjepa-cifar10/logs/research/cls-register-residual-v1/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-single-cls-register-residual-mlp-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-27T02:20:53.948092+00:00; finished=2026-07-27T05:25:28.315405+00:00; terminal_event=87742c8a-fec6-4c5a-9c33-befbc3321f1d; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-register-residual-v1/runs/pretrain-single-cls-register-residual-mlp-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/b6b12721); checkpoint=retained; metrics=peak_accuracy=0.832200, final_accuracy=0.823200, step_to_90=13920, step_to_95=censored, active_seconds_to_90=8847.064, active_seconds_to_95=censored, step_auc=0.737163, active_time_auc=0.736982, active_seconds_at_step_horizon=11057.602, cls_path_latency_median_ms=14.049280, cls_path_latency_p90_ms=14.243808; error=none
- `pretrain-single-cls-register-residual-projected-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-27T02:20:53.876883+00:00; finished=2026-07-27T05:27:01.550128+00:00; terminal_event=bc4fc416-d250-4b58-9a7a-0b00930d4381; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-register-residual-v1/runs/pretrain-single-cls-register-residual-projected-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/75196036); checkpoint=retained; metrics=peak_accuracy=0.859600, final_accuracy=0.859600, step_to_90=10875, step_to_95=censored, active_seconds_to_90=6973.450, active_seconds_to_95=censored, step_auc=0.752210, active_time_auc=0.751053, active_seconds_at_step_horizon=11150.760, cls_path_latency_median_ms=14.268928, cls_path_latency_p90_ms=14.453728; error=none

<!-- autoresearch-operation:{"content_sha256":"1cfe85030b45d822fc42859a0b0b7d3020db7e118a5d0c9d6016fcc8caa76ebb","operation_id":"research-log-residual-smoke-interpretation-correction-v1"} -->
## 2026-07-27 correction: misplaced residual smoke interpretation

- Operation: `research-log-residual-smoke-interpretation-correction-v1`
- Corrects: the `Conclusion` and `Follow-up` bullets under `srelu-mlp-baseline-v1` that were accidentally replaced in commit `e793e5fe76e69622708226d7b5c50f0ebeda180d`.
- Cause: the patch used generic conclusion text without anchoring the target study header.
- Authoritative `srelu-mlp-baseline-v1` conclusion: the baseline smoke run completed; no candidates were configured for promotion.
- Authoritative `srelu-mlp-baseline-v1` follow-up: record interpretation and the next falsifiable hypothesis.
- Authoritative `cls-register-residual-v1-smoke` conclusion: the residual MLP path completed one full train-validation-checkpoint cycle at step 2,812 with a readable checkpoint, online W&B telemetry, a 1.843 ms isolated-path median, and first-cycle plus terminal notifications accepted on their first delivery attempts. Its positive CLS auxiliary shuffle gap (0.487) confirms that the predictor output depends on the learned one-CLS representation. This smoke establishes mechanical validity only; its one-epoch accuracy is not a scientific comparison.
- Authoritative `cls-register-residual-v1-smoke` follow-up: launch the preregistered residual affine and residual MLP seed-0 candidates in `cls-register-residual-v1` and compare both against the immutable four-CLS reference using the fixed conjunctive equivalence gate.
- Scientific effect: none. This correction changes only the placement of prose interpretation and does not alter any specification, run, metric, decision, artifact, or retention disposition.

<!-- autoresearch-operation:{"content_sha256":"c7dde5bdcec93378eef783344138ecba9a5dbb2d621070d931b56aca446ef5a9","operation_id":"cls-register-slots-v1-partitioned-expansion-fallback-v1"} -->
## 2026-07-27 amendment: channel-partitioned CLS expansion fallback

- Operation: `cls-register-slots-v1-partitioned-expansion-fallback-v1`
- Trigger: both residual candidates failed every fixed seed-0 equivalence threshold. Residual affine peaked at 0.8596 with 0.752210 step AUC; residual MLP peaked at 0.8322 with 0.737163 step AUC. Neither reached the fixed 95-percent convergence target.
- Cross-study evidence: the unrestricted direct D-to-4D affine expansion remains the strongest one-CLS candidate at 0.8862 peak and 0.784188 step AUC. Adding a broadcast raw-CLS residual reduced peak accuracy by 0.0266 and step AUC by 0.031978; adding a nonlinear residual reduced them by 0.0540 and 0.047025.
- Diagnostic evidence: on the same 256-example masked validation batch with seed 0, post-normalization predictor-context pairwise cosine was 0.407 for four backbone CLS tokens, 0.327 for direct dense expansion, 0.423 for residual affine expansion, and 0.580 for residual MLP expansion. This diagnostic informs mechanism selection but is not a promotion metric.
- Interpretation: raw broadcast does not preserve a useful advantage. It makes the four auxiliary contexts more alike and weakens the gradient pressure for the backbone to organize one CLS embedding into distinct predictive components. An unrestricted dense decoder creates diverse contexts but allows every output slot to reuse the full CLS vector.
- New hypothesis: partitioning the only 384-dimensional CLS embedding into four disjoint 96-dimensional channel groups and lifting each group into one predictor token will force slot-specialized information to reside inside the compressed CLS representation. At least one partitioned expansion will improve over unrestricted direct affine expansion and satisfy every unchanged equivalence threshold.
- Added trials:
  - `single-cls-register-partitioned-shared`: split the only CLS into four channel groups, apply one shared learned 96-to-384 lift to every group, and add a learned slot identity. This is the preferred simpler candidate.
  - `single-cls-register-partitioned-independent`: split the only CLS into four channel groups and apply one independent learned 96-to-384 lift per group. This tests whether slot-specific decoding capacity is required.
- Information boundary: the auxiliary path may see only four deterministic channel-partitioned views of the final student CLS. Student visual tokens, register tokens, teacher features, intermediate features, and other samples remain excluded.
- Budget: allocate the final two reserved seed-0 trials. No additional scientific pretraining trial is authorized by this program without a new user-approved budget.
- Gate: reuse the same hash-verified four-CLS reference, fixed data split, seed, metrics, and conjunctive thresholds: peak at least 0.9050, step-to-95 at most 8,613, active-seconds-to-95 at most 5,542.409, step AUC at least 0.796230, and active-time AUC at least 0.791583.
- Stopping rule: select the shared lift if it satisfies every threshold. Otherwise select the independent lift only if it satisfies every threshold. Do not replicate or fine-tune an unqualified result.
- Retention: retain all checkpoints and backbones; destructive retention remains unauthorized.
<!-- autoresearch-operation:{"content_sha256":"985a612a5d8efa35c2d75f781e11b99f261ddf2a3e73a7bb6bed40ce94a1be2b","operation_id":"c330664811986aabe25d55dc2f9eaa2d"} -->

<!-- study:cls-partitioned-slots-v1-smoke:phase:no-promotion -->
## cls-partitioned-slots-v1-smoke

- Question: Can the one-CLS independent channel-partitioned expansion path train, validate, benchmark, checkpoint, recover, summarize, and notify through one managed GPU epoch?
- Hypothesis: The smoke run will complete with exactly one backbone CLS token, seven registers, isolated channel-group gradients, online W&B telemetry, exact-path diagnostics, an isolated-path benchmark, a first-cycle checkpoint, and accepted lifecycle notifications.
- Mechanisms and exact changes:
  - `cls-register-partitioned-independent-smoke`: Mechanism: Run one CLS token plus seven registers, split only the CLS into four disjoint channel groups, and independently lift the four groups into auxiliary predictor contexts. Changes: Use one CLS token and seven register tokens.; Use partitioned_independent_cross_attention for the auxiliary predictor.
- Launch code provenance:
  - `pretrain-cls-register-partitioned-independent-smoke-seed0`: parent=`d4ed5a724dc38b1a2cbf77b17db15de5ec5fe9ea` (`codex/research/cls-register-slots-v1`), mjepa=`29b359e9b28289a60eb00271d4f9a8d3d8db2a6f` (`codex/research/cls-register-slots-v1`), vit=`67eae23786b8e458334b695be8f8a879d6994a43` (`codex/research/cls-token-adaln-v1`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/mjepa-cifar10/logs/research/cls-partitioned-slots-v1-smoke/summary.json`; external_detail=True
- Conclusion: The baseline smoke run completed; no candidates were configured for promotion.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-cls-register-partitioned-independent-smoke-seed0`: attempt=1; status=completed; decision=baseline; started=2026-07-27T05:46:04.336281+00:00; finished=2026-07-27T05:48:40.579632+00:00; terminal_event=64925bb5-3974-46b2-aa9b-7b4591423c3d; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-partitioned-slots-v1-smoke/runs/pretrain-cls-register-partitioned-independent-smoke-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/4195c0aa); checkpoint=retained; metrics=peak_accuracy=0.224400, final_accuracy=0.224400, step_to_90=2812, step_to_95=2812, active_seconds_to_90=140.412, active_seconds_to_95=140.412, step_auc=0.224400, active_time_auc=0.224400, active_seconds_at_step_horizon=140.412, cls_path_latency_median_ms=1.896960, cls_path_latency_p90_ms=1.910784; error=none
<!-- autoresearch-operation:{"content_sha256":"9d00f40dfc51c159ab4ab16255569e18c7bbb46d5a54546b78c0e7e071eaa35b","operation_id":"bdd761af92b1207161add2d6ee00ad78"} -->

<!-- study:cls-partitioned-slots-v1:phase:no-promotion -->
## cls-partitioned-slots-v1

- Question: Can channel-partitioning one final CLS embedding recover four-CLS quality and convergence while preserving a one-CLS backbone and excluding all visual and register tokens from the auxiliary path?
- Hypothesis: At least one partitioned expansion will satisfy every existing seed-0 equivalence threshold because disjoint channel groups force slot-specialized predictive information into the one-CLS bottleneck instead of allowing every decoder slot to reuse the full embedding.
- Mechanisms and exact changes:
  - `four-cls-legacy`: Mechanism: Use four CLS tokens as the auxiliary legacy predictor context and mean them for the online probe. Changes: not recorded.
  - `single-cls-register-partitioned-shared`: Mechanism: Preserve one CLS plus seven registers, split the only CLS into four 96-dimensional channel groups, apply one shared learned 96-to-384 lift, add learned slot identities, and pass the resulting four contexts to the legacy auxiliary predictor. Changes: Reuse the one-CLS plus seven-register backbone.; Expand four disjoint CLS channel groups with one shared lift and four learned biases.
  - `single-cls-register-partitioned-independent`: Mechanism: Preserve one CLS plus seven registers, split the only CLS into four 96-dimensional channel groups, and apply one independent learned 96-to-384 lift per group before the legacy auxiliary predictor. Changes: Reuse the one-CLS plus seven-register backbone.; Expand four disjoint CLS channel groups with four independent learned lifts.
- Launch code provenance:
  - `pretrain-single-cls-register-partitioned-independent-seed0`: parent=`2148ee5d823a06b6d1760f7df874d2adc3049bd6` (`codex/research/cls-register-slots-v1`), mjepa=`29b359e9b28289a60eb00271d4f9a8d3d8db2a6f` (`codex/research/cls-register-slots-v1`), vit=`67eae23786b8e458334b695be8f8a879d6994a43` (`codex/research/cls-token-adaln-v1`)
  - `pretrain-single-cls-register-partitioned-shared-seed0`: parent=`2148ee5d823a06b6d1760f7df874d2adc3049bd6` (`codex/research/cls-register-slots-v1`), mjepa=`29b359e9b28289a60eb00271d4f9a8d3d8db2a6f` (`codex/research/cls-register-slots-v1`), vit=`67eae23786b8e458334b695be8f8a879d6994a43` (`codex/research/cls-token-adaln-v1`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/mjepa-cifar10/logs/research/cls-partitioned-slots-v1/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-single-cls-register-partitioned-independent-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-27T05:51:51.550172+00:00; finished=2026-07-27T08:56:44.472049+00:00; terminal_event=5cd41b0c-fca5-4998-99ce-b59b23ec5289; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-partitioned-slots-v1/runs/pretrain-single-cls-register-partitioned-independent-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/62c51cd8); checkpoint=retained; metrics=peak_accuracy=0.898000, final_accuracy=0.893200, step_to_90=6960, step_to_95=10005, active_seconds_to_90=4435.171, active_seconds_to_95=6369.559, step_auc=0.787907, active_time_auc=0.787593, active_seconds_at_step_horizon=11073.317, cls_path_latency_median_ms=14.086144, cls_path_latency_p90_ms=14.476288; error=none
- `pretrain-single-cls-register-partitioned-shared-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-27T05:51:51.481739+00:00; finished=2026-07-27T08:58:16.530314+00:00; terminal_event=b5409bc5-0bfb-411e-a2dc-17a36dbc5a59; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-partitioned-slots-v1/runs/pretrain-single-cls-register-partitioned-shared-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/3df535e6); checkpoint=retained; metrics=peak_accuracy=0.889600, final_accuracy=0.886400, step_to_90=7830, step_to_95=11310, active_seconds_to_90=5027.586, active_seconds_to_95=7261.677, step_auc=0.777645, active_time_auc=0.776469, active_seconds_at_step_horizon=11167.929, cls_path_latency_median_ms=14.247936, cls_path_latency_p90_ms=14.576640; error=none
<!-- autoresearch-operation:{"content_sha256":"0381434c69b41e4526b52b9ca23efb65284bf39bd869d25b0a877eb10cbd532b","operation_id":"cls-partitioned-slots-v1-final-interpretation-v1"} -->
## 2026-07-27 interpretation: partitioned CLS expansion result

- Operation: `cls-partitioned-slots-v1-final-interpretation-v1`
- Gate authority: apply the fixed thresholds preregistered in `research/studies/cls-partitioned-slots-v1.yaml`. A candidate must satisfy all five thresholds: peak accuracy at least 0.905000, step-to-95 at most 8,613, active-seconds-to-95 at most 5,542.409, step AUC at least 0.796230, and active-time AUC at least 0.791583. The active-time AUC floor is the fixed preregistered value, not the summary harness's baseline value recomputed at the candidate common horizon.
- Gate results:

  | Candidate | Peak vs floor | Step-to-95 vs ceiling | Active seconds vs ceiling | Step AUC vs floor | Active AUC vs floor |
  |---|---:|---:|---:|---:|---:|
  | Independent partitioned lift | 0.898000 (-0.007000) | 10,005 (+1,392) | 6,369.559 (+827.150) | 0.787907 (-0.008323) | 0.787593 (-0.003990) |
  | Shared partitioned lift | 0.889600 (-0.015400) | 11,310 (+2,697) | 7,261.677 (+1,719.267) | 0.777645 (-0.018585) | 0.776469 (-0.015115) |

- Cross-design evidence: independent partitioning improved the strongest prior one-CLS direct dense expansion from 0.8862 to 0.8980 peak accuracy and from 0.784188 to 0.787907 step AUC. The independent lift exceeded the shared lift by 0.0084 peak accuracy and 0.010262 step AUC. At seed 0, this ordering is consistent with complementary channel subspaces and slot-specific readouts helping, but neither mechanism recovered four-CLS quality or convergence.
- Decision: reject both candidates. Do not replicate, fine-tune, or evaluate either candidate on the official test set. Retain every checkpoint and backbone as specified.
- Budget: these runs consumed the final two authorized scientific pretraining trials. The program now has zero remaining trials; any further scientific pretraining requires a new user-approved budget.
- Next falsifiable hypothesis, pending authorization: replace the fixed contiguous channel split with one learned orthogonal 384-to-384 analysis rotation, then apply four independent 96-to-384 lifts to the rotated disjoint groups. This preserves one final 384-dimensional CLS token and four complementary rank-96 views while allowing the subspace boundaries to align with the learned representation. A candidate must satisfy the same five fixed equivalence gates.
<!-- autoresearch-operation:{"content_sha256":"aeedf7dc06ddb0c75aa5b62d879a1bea64ec821d966fe7a530d0e7c7264659aa","operation_id":"cls-partition-count-v1-preregistration"} -->
## 2026-07-27 preregistration: independent CLS partition-count ablation

- Operation: `cls-partition-count-v1-preregistration`
- Authorization: the user explicitly authorized a bounded follow-up comparing two and eight independent partition contexts. Allocate two scientific seed-0 pretraining trials; one mechanical smoke run is excluded from this budget.
- Updated interpretation: treat the completed four-partition independent design as a practically successful backbone simplification while continuing to report the original strict four-CLS equivalence gate.
- Controlled mechanism: retain one 384-dimensional backbone CLS token, seven registers, the visually blinded auxiliary path, and the existing cross-attention predictor. Change only the number of fixed disjoint CLS channel groups and matching independent lifts.
- Capacity control: for hidden size D and S partitions, the independent lift weights contain S times D times (D / S), or D squared, parameters. Two, four, and eight partitions therefore each use 147,456 projection weights. Including slot biases, the adapters contain 148,224, 148,992, and 150,528 parameters, respectively. Predictor context length is the intended remaining difference.
- Candidates:
  - `single-cls-register-partitioned-independent-2`: split the CLS into two 192-dimensional groups and independently lift them into two predictor contexts. Hypothesis: four groups over-fragment the compressed embedding; two broader groups will preserve practical parity with less context complexity.
  - `single-cls-register-partitioned-independent-8`: split the CLS into eight 48-dimensional groups and independently lift them into eight predictor contexts. Hypothesis: finer specialization will close the residual four-CLS quality and convergence gap despite the longer context sequence.
- Fixed four-CLS reference: peak=0.910000, step-to-95=7,830, active-seconds-to-95=5,038.554, step AUC=0.801230, active-time AUC=0.796583.
- Strict equivalence gate: peak at least 0.905000, step-to-95 at most 8,613, active-seconds-to-95 at most 5,542.409, step AUC at least 0.796230, and active-time AUC at least 0.791583. A candidate must satisfy every threshold.
- Fixed four-partition single-CLS control: peak=0.898000, step-to-95=10,005, active-seconds-to-95=6,369.559, step AUC=0.787907, active-time AUC=0.787593.
- Practical-parity gate: peak at least 0.893000, step-to-95 at most 11,006, active-seconds-to-95 at most 7,006.515, step AUC at least 0.782907, and active-time AUC at least 0.782593. A candidate must satisfy every threshold.
- Selection: prefer two partitions if it satisfies practical parity. Retain four partitions over eight unless the eight-partition candidate satisfies the strict equivalence gate. Report all metric and isolated-path latency deltas regardless of selection.
- Stopping rule: do not replicate, fine-tune, or evaluate an unqualified result on the official test set. Any confirmation round requires separate authorization.
- Retention: retain all checkpoints and backbones; destructive retention is not authorized.
<!-- autoresearch-operation:{"content_sha256":"5b217f1ff6d19d55690a014a11c7b64dc8005ae63b49186e3090318974a25e62","operation_id":"cls-partition-count-v1-smoke-result"} -->
## 2026-07-27 mechanical validation: eight independent CLS partitions

- Operation: `cls-partition-count-v1-smoke-result`
- Scope: excluded one-epoch mechanical run `pretrain-cls-register-partitioned-independent-8-smoke-seed0`; this run does not consume either authorized scientific trial.
- Outcome: completed attempt 1 with exit code 0 at optimizer step 2,812 after 141.474 active seconds. Online W&B run `a0230c54` synchronized successfully.
- Architecture: the persisted config and checkpoint contain one backbone CLS token, seven registers, `partitioned_independent_cross_attention`, and `cls_context_tokens=8`. The saved independent projection has shape 8 by 32 by 4 with eight 32-dimensional biases, and all values are finite.
- Gradient and bottleneck validation: training completed with the model's all-trainable-parameter gradient assertion active on every step. The auxiliary path received only eight learned lifts of disjoint groups from the final student CLS; it did not receive visual or register tokens.
- Validation signal: peak and final online-probe validation accuracy were 0.221400. The CLS auxiliary loss was 0.928148 versus 1.430648 after cross-sample CLS shuffling, for a positive 0.502500 shuffle gap.
- Exact-path benchmark: median latency was 1.884160 ms, p90 latency was 1.899520 ms, and the isolated path contained 13,472 parameters on the miniature model.
- Recovery: CPU restoration recovered backbone, predictor, teacher, optimizer, scheduler, step 2,812, epoch 0, and `cls_context_tokens=8`; the restored partition weight shape was 8 by 32 by 4.
- Lifecycle: first-cycle event `c72ba9c8-f5f7-50cb-af58-4216821d9c03` and terminal event `13048145-c64f-408c-945e-ef228b4a7fc1` were each accepted once by the study-scoped controller under the captured permission and approval context.
- Retention: retained `checkpoint.pt` and `backbone.safetensors`; no weights were deleted.
- Decision: pass the mechanical gate and proceed with the preregistered two- and eight-partition scientific seed-0 trials.
<!-- autoresearch-operation:{"content_sha256":"d93e3b75868790381bf2c4ac451de0341680eaa90418a2ca298d0e17b7844b3d","operation_id":"ed09ae2d929e58471276a743d13a7e62"} -->

<!-- study:cls-partition-count-v1:phase:no-promotion -->
## cls-partition-count-v1

- Question: Does splitting one final CLS embedding into two or eight independently lifted channel partitions improve the practical quality and convergence of the successful four-partition single-CLS design?
- Hypothesis: Two broader partitions will preserve practical parity with less predictor context complexity, while eight finer partitions will reveal whether the residual gap to four backbone CLS tokens comes from insufficient slot specialization.
- Mechanisms and exact changes:
  - `four-cls-legacy`: Mechanism: Use four CLS tokens as the auxiliary legacy predictor context and mean them for the online probe. Changes: not recorded.
  - `single-cls-register-partitioned-independent-2`: Mechanism: Preserve one CLS plus seven registers, split the only CLS into two 192-dimensional channel groups, and independently lift them into two auxiliary predictor contexts. Changes: Reuse the one-CLS plus seven-register backbone.; Change only the independent partition count from four to two.
  - `single-cls-register-partitioned-independent-8`: Mechanism: Preserve one CLS plus seven registers, split the only CLS into eight 48-dimensional channel groups, and independently lift them into eight auxiliary predictor contexts. Changes: Reuse the one-CLS plus seven-register backbone.; Change only the independent partition count from four to eight.
- Launch code provenance:
  - `pretrain-single-cls-register-partitioned-independent-2-seed0`: parent=`9d1d7749cc843bc70e31ef7cc68c9d359fc0d574` (`codex/research/cls-partition-count-v1`), mjepa=`4c6f6f43ab0734c65f2a78aca9a21682bd7bff66` (`codex/research/cls-partition-count-v1`), vit=`67eae23786b8e458334b695be8f8a879d6994a43` (`codex/research/cls-token-adaln-v1`)
  - `pretrain-single-cls-register-partitioned-independent-8-seed0`: parent=`9d1d7749cc843bc70e31ef7cc68c9d359fc0d574` (`codex/research/cls-partition-count-v1`), mjepa=`4c6f6f43ab0734c65f2a78aca9a21682bd7bff66` (`codex/research/cls-partition-count-v1`), vit=`67eae23786b8e458334b695be8f8a879d6994a43` (`codex/research/cls-token-adaln-v1`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/mjepa-cifar10/logs/research/cls-partition-count-v1/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-single-cls-register-partitioned-independent-2-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-27T15:01:18.838270+00:00; finished=2026-07-27T18:07:04.706143+00:00; terminal_event=ff09b89b-ca7a-4c60-8bdf-fa1e8763e399; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-partition-count-v1/runs/pretrain-single-cls-register-partitioned-independent-2-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/59b70484); checkpoint=retained; metrics=peak_accuracy=0.896200, final_accuracy=0.896200, step_to_90=6960, step_to_95=11745, active_seconds_to_90=4454.896, active_seconds_to_95=7511.390, step_auc=0.781475, active_time_auc=0.780721, active_seconds_at_step_horizon=11127.080, cls_path_latency_median_ms=14.138880, cls_path_latency_p90_ms=14.414848; error=none
- `pretrain-single-cls-register-partitioned-independent-8-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-27T15:01:18.903156+00:00; finished=2026-07-27T18:06:27.822171+00:00; terminal_event=0b58f6ee-8fd0-4eb5-a9b4-40548f68f1bf; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-partition-count-v1/runs/pretrain-single-cls-register-partitioned-independent-8-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/5263f07e); checkpoint=retained; metrics=peak_accuracy=0.842600, final_accuracy=0.842600, step_to_90=13485, step_to_95=censored, active_seconds_to_90=8596.788, active_seconds_to_95=censored, step_auc=0.734497, active_time_auc=0.734240, active_seconds_at_step_horizon=11089.894, cls_path_latency_median_ms=14.358528, cls_path_latency_p90_ms=14.642176; error=none
<!-- autoresearch-operation:{"content_sha256":"d9e2ed31bd51e8c6c8a4c8a9993c2779cb700445911de4bfd7737fb404883b3f","operation_id":"cls-partition-count-v1-final-interpretation-v1"} -->
## 2026-07-27 interpretation: independent CLS partition-count result

- Operation: `cls-partition-count-v1-final-interpretation-v1`
- Gate authority: apply both conjunctive gates preregistered in `research/studies/cls-partition-count-v1.yaml`. Strict equivalence compares with four backbone CLS tokens. Practical parity compares with the accepted four-partition single-CLS control. A candidate must satisfy all five thresholds in the applicable gate.
- Strict four-CLS equivalence:

  | Candidate | Peak vs 0.905 floor | Step-to-95 vs 8,613 ceiling | Active seconds vs 5,542.409 ceiling | Step AUC vs 0.796230 floor | Active AUC vs 0.791583 floor |
  |---|---:|---:|---:|---:|---:|
  | Two partitions | 0.896200 (-0.008800) | 11,745 (+3,132) | 7,511.390 (+1,968.981) | 0.781475 (-0.014755) | 0.780721 (-0.010872) |
  | Eight partitions | 0.842600 (-0.062400) | censored | censored | 0.734497 (-0.061732) | 0.734240 (-0.057344) |

- Practical parity with four partitions:

  | Candidate | Peak vs 0.893 floor | Step-to-95 vs 11,006 ceiling | Active seconds vs 7,006.515 ceiling | Step AUC vs 0.782907 floor | Active AUC vs 0.782593 floor |
  |---|---:|---:|---:|---:|---:|
  | Two partitions | 0.896200 (+0.003200, pass) | 11,745 (+739, fail) | 7,511.390 (+504.875, fail) | 0.781475 (-0.001432, fail) | 0.780721 (-0.001872, fail) |
  | Eight partitions | 0.842600 (-0.050400, fail) | censored | censored | 0.734497 (-0.048410, fail) | 0.734240 (-0.048353, fail) |

- Controlled comparison with four partitions: two partitions changed peak accuracy by -0.001800, step-to-95 by +1,740, active-seconds-to-95 by +1,141.831, step AUC by -0.006432, and active-time AUC by -0.006872. Eight partitions changed peak accuracy by -0.055400 and AUC by -0.053410 step / -0.053353 active time; it never reached the 95-percent target.
- Isolated predictor path: the two-, four-, and eight-partition medians were 14.138880, 14.086144, and 14.358528 ms. Relative to four partitions, two was 0.052736 ms (0.374 percent) slower at the median but 0.061440 ms (0.424 percent) faster at p90; eight was 0.272384 ms (1.934 percent) slower at the median and 0.165888 ms (1.146 percent) slower at p90. Parameter counts were 9,781,376, 9,782,144, and 9,783,680, respectively.
- Interpretation: seed 0 shows a strong intermediate optimum at four partitions, not a monotonic benefit from fewer contexts or finer specialization. Two partitions preserve final quality but provide too few specialized predictor views to match four-partition convergence. Eight 48-dimensional groups over-fragment the single embedding and sharply degrade both quality and convergence.
- Recovery and lifecycle: both final checkpoints restored the backbone, teacher, predictor, optimizer, scheduler, step 17,400, and epoch 399 on CPU. Restored projection shapes were 2 by 384 by 192 and 8 by 384 by 48. Both first-cycle and terminal notifications were accepted once, and the study-scoped event controller was stopped after reconciliation.
- Decision: reject both candidates and retain the four-partition independent single-CLS design. Do not replicate, fine-tune, or use the official test set for either candidate. Retain all checkpoints and backbones; no weights were deleted.
- Cost: the two runs overlapped for a total study span of 3 hours 5 minutes 45.868 seconds. Summed run wall time was 6 hours 10 minutes 54.787 seconds, and summed active training time at the final step was 6 hours 10 minutes 16.974 seconds.
- Budget: the two candidates consumed both authorized scientific trials; zero trials remain.
- Next falsifiable hypothesis, pending authorization: keep four contexts and improve the channel assignment rather than changing the count. A learned orthogonal 384-to-384 analysis rotation before the four independent 96-to-384 lifts would preserve one backbone CLS token and complementary rank-96 views while allowing the partitions to align with learned features. It must satisfy the same strict five-metric gate to replace the current design.
<!-- autoresearch-operation:{"content_sha256":"1b1c9f99e009e879727071d6cbc748268fe2c2c31949b845e8f4a88491120679","operation_id":"cls-context-routing-v1-preregistration"} -->
## 2026-07-27 preregistration: single-pass CLS and visual context routing

- Operation: `cls-context-routing-v1-preregistration`
- Authorization: the user authorized a new goal and execution of a bounded study combining one final backbone CLS token with visible visual context in one predictor forward. Allocate one fresh seed-0 baseline, three seed-0 candidates, and at most four paired seed-1/2 confirmation runs if one candidate qualifies. One mechanical smoke run is excluded from the scientific budget.
- Corrected architecture fact: the active `cross_attention` predictor already uses `CrossAttentionTransformer` blocks containing cross-attention and an MLP, with no target-query self-attention. The earlier leakage concern applied only to decoder-style predictor blocks. The study therefore does not remove a block; it propagates source-visibility masks through the existing cross-attention layers.
- Question: can one raw final CLS token and the visible student visual tokens share one predictor forward while structured source masking preserves the quality and convergence of the successful four-partition single-CLS design and reduces predictor workload?
- Hypothesis: per-token routing will provide the lowest-variance pressure for every image to encode globally predictive information in one CLS token while preserving visual-token prediction. It will meet the cost promotion route against a fresh four-partition baseline: at least 5 percent lower active time at the common final optimizer step, lower isolated predictor-workload latency, and no more than 0.005 peak-accuracy loss.
- Backbone and information boundary: every run uses exactly one backbone CLS token and seven registers. Candidate predictor context contains only visible student visual tokens followed by the one final student CLS token. Registers, teacher features, masked visual tokens, intermediate features, and other samples are excluded. Visual contexts retain their spatial RoPE coordinates; the CLS suffix receives identity/no rotary position.
- Fresh baseline: `single-cls-register-partitioned-independent` retains the accepted four independent 96-to-384 CLS lifts and the existing two predictor forwards, one visual-context pass plus one CLS-context pass.
- Candidates:
  - `single-cls-joint-context-unmasked`: concatenate visible visual tokens and the raw CLS token; every target query sees both sources in one predictor forward.
  - `single-cls-joint-context-sample-routed`: use the same joint context and one predictor forward; route each example as 50 percent joint, 25 percent CLS-only, and 25 percent visual-only, with one visibility pattern shared by all target queries in that example.
  - `single-cls-joint-context-token-routed`: use the same joint context and one predictor forward; independently balance target queries across 50 percent joint, 25 percent CLS-only, and 25 percent visual-only visibility.
- Loss control: candidates produce one prediction tensor and no auxiliary CLS prediction. Multiply their JEPA prediction loss by 2.0 so its coefficient matches the baseline sum of one visual loss plus one CLS loss. Keep every other optimizer, regularizer, data, masking, probe, and training setting fixed.
- Mask integrity: apply the boolean key-visibility mask in every predictor cross-attention layer. Never hide both sources from a query. A routed query must be invariant to perturbations of its hidden source. The training forward must call the predictor exactly once for every candidate and twice for the baseline.
- Primary metrics: peak and final online-probe validation accuracy, step and active seconds to fixed 90/95-percent baseline targets, common-step and common-active-time AUC, and active seconds at the common final optimizer step.
- Mechanism diagnostics: deterministic joint, CLS-only, and visual-only validation losses; joint and CLS-only cross-sample CLS-shuffle gaps; candidate predictor-forward count; CLS and visual gradient coverage; and the complete isolated predictor-workload CUDA-event median, p90, and executed parameter count.
- Promotion: reuse the repository routes relative to the fresh four-partition baseline. Qualify on at least +0.01 peak accuracy, at least 15 percent faster active time to the fixed 95-percent target with no more than 0.005 peak loss, at least 10 percent higher active-time AUC with the same accuracy constraint, or the cost route of at least 5 percent lower common-final-step active time plus lower isolated workload latency with the same accuracy constraint. Rank qualifying candidates by active-time AUC, peak accuracy, then time to the 95-percent target.
- Strict reference: continue to report the immutable four-backbone-CLS seed-0 values: peak 0.910000, step-to-95 7,830, active-seconds-to-95 5,038.554, step AUC 0.801230, and preregistered active-time AUC 0.796583. Strict equivalence still requires peak at least 0.905000, step-to-95 at most 8,613, active-seconds-to-95 at most 5,542.409, step AUC at least 0.796230, and active-time AUC at least 0.791583.
- Mechanistic selection rule: a promoted candidate must use exactly one predictor forward and have a positive deterministic CLS-only shuffle gap. Prefer the unmasked candidate if tied, then sample routing, then token routing, because each step adds masking complexity.
- Confirmation: if one seed-0 candidate qualifies, run fresh paired baseline and winner seeds 1 and 2 under the same protocol. Require the normal three-seed mean gate and at least two paired seeds moving in the qualifying direction. Do not claim statistical significance from three pairs. No supervised fine-tuning or official-test evaluation is authorized in this goal.
- Rejection and stopping: reject a candidate that fails every promotion route, violates the information boundary or mask invariants, performs more than one predictor forward, has a nonpositive CLS-only shuffle gap, or fails gradient, latency, checkpoint, recovery, or notification validation. If no candidate qualifies, stop without replication. Do not add routing probabilities or architectural variants after seeing results without a dated amendment and new authorization.
- Resources: physical GPUs 1 and 2, at most two concurrent jobs, 24 hours per job, eight scientific pretraining trials maximum, and the repository free-space reserve. The current launch estimate is approximately two three-hour rounds for screening.
- Tracking and retention: use online W&B project `tidalpaladin/mjepa-cifar10`, group `cls-context-routing-v1`, emitting declared metrics, configs, and provenance. Retain every checkpoint and backbone because destructive retention is not authorized.
<!-- autoresearch-operation:{"content_sha256":"516d4c9dffe51455d85d0d12db878e07353cf8352d81f9e55de9319315010a44","operation_id":"bed4e65eed883a5af148710b13328fac"} -->

<!-- study:cls-context-routing-v1-smoke:phase:no-promotion -->
## cls-context-routing-v1-smoke

- Question: Can per-query CLS and visual source routing train, validate, benchmark, checkpoint, recover, summarize, and notify through one managed GPU epoch with one predictor forward?
- Hypothesis: The maximum-granularity routed design will complete with one backbone CLS token, seven registers, one predictor forward, valid per-query masks in every predictor layer, complete predictor-workload telemetry, deterministic source diagnostics, and accepted lifecycle notifications.
- Mechanisms and exact changes:
  - `cls-joint-context-token-routed-smoke`: Mechanism: Concatenate visible visual tokens and the raw CLS token, then balance target queries across joint, CLS-only, and visual-only visibility in one predictor forward. Changes: Use one CLS token and seven register tokens.; Use joint_context_token_routed with a JEPA loss coefficient of 2.0.
- Launch code provenance:
  - `pretrain-cls-joint-context-token-routed-smoke-seed0`: parent=`cf2fbc86cb0a901fa20eea177957837969cc9094` (`codex/research/cls-context-routing-v1`), mjepa=`4d95ebac24a18b17a13406cafc404602c5d9e260` (`codex/research/cls-context-routing-v1`), vit=`bf15705454975f04912538cdc790d399eea69e67` (`codex/research/cls-context-routing-v1`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/mjepa-cifar10/logs/research/cls-context-routing-v1-smoke/summary.json`; external_detail=True
- Conclusion: The baseline smoke run completed; no candidates were configured for promotion.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-cls-joint-context-token-routed-smoke-seed0`: attempt=1; status=completed; decision=baseline; started=2026-07-27T19:24:12.437192+00:00; finished=2026-07-27T19:26:32.852056+00:00; terminal_event=3464b074-e902-4c49-ad0a-fe4ab62f6754; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-context-routing-v1-smoke/runs/pretrain-cls-joint-context-token-routed-smoke-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/f4f4312d); checkpoint=retained; metrics=peak_accuracy=0.201800, final_accuracy=0.201800, step_to_90=2812, step_to_95=2812, active_seconds_to_90=123.899, active_seconds_to_95=123.899, step_auc=0.201800, active_time_auc=0.201800, active_seconds_at_step_horizon=123.899, cls_path_latency_median_ms=2.567680, cls_path_latency_p90_ms=2.591744; error=none
<!-- autoresearch-operation:{"content_sha256":"a1108e59f801b4ac84e173c12fa97ba01ac68e2a9e6aad5eb4b122fee85a88f8","operation_id":"cls-context-routing-v1-smoke-result"} -->
## 2026-07-27 mechanical validation: single-pass per-query CLS routing

- Operation: `cls-context-routing-v1-smoke-result`
- Scope: excluded one-epoch mechanical run `pretrain-cls-joint-context-token-routed-smoke-seed0`; it does not consume the eight-trial scientific budget.
- Outcome: completed attempt 1 with exit code 0 at optimizer step 2,812 after 123.927 active seconds. Online W&B run `f4f4312d` synchronized successfully.
- Architecture: the persisted config and restored checkpoint contain one backbone CLS token, seven registers, `joint_context_token_routed`, and `jepa_loss_weight=2.0`. The restored predictor contains one `CrossAttentionTransformer` block with cross-attention and an MLP, no query self-attention, and returns one prediction tensor with `pred_with_cls=None`.
- Mask and gradient validation: regression tests prove that every image's four smoke queries receive an exact 2/1/1 joint, CLS-only, and visual-only split; all routed queries are invariant to perturbations of their hidden source; the same boolean mask reaches every cross-attention layer. Training completed with the all-trainable-parameter gradient assertions active for both the backbone and predictor.
- Source diagnostics: deterministic CLS-only loss was 0.782043 versus 1.314513 after cross-sample CLS shuffling, a positive 0.532470 gap. Joint-context loss was 0.651362 versus 0.653949 after CLS shuffling, a positive 0.002587 gap; visual-only loss was 0.648854.
- Complete predictor-workload benchmark: one predictor forward at batch 512, eight visible visual contexts, and 16 target queries took 2.567680 ms median and 2.591744 ms p90 on the RTX 3090; the miniature predictor contained 12,192 parameters.
- Recovery: CPU restoration recovered finite backbone, teacher, and predictor states plus saved optimizer and scheduler states, step 2,812, epoch 0, and W&B ID `f4f4312d`. A restored synthetic forward produced shape 2 by 4 by 32 with no auxiliary CLS prediction.
- Lifecycle: first-cycle event `6d1014ff-3020-50a9-8084-40f85a564fb2` and terminal event `3464b074-e902-4c49-ad0a-fe4ab62f6754` were each accepted once by the study-scoped controller under the captured permission and approval context.
- Retention: retained `checkpoint.pt` and `backbone.safetensors`; no weights were deleted.
- Decision: pass the mechanical gate and proceed with the preregistered fresh baseline and three seed-0 scientific candidates.
<!-- autoresearch-operation:{"content_sha256":"83c68b531b39f67bd2503e2a5b1d1e657531bb6dae02c970ee53ac03847057de","operation_id":"e05a5bcc2000386a344c25370a1ecebc"} -->

<!-- study:cls-context-routing-v1:phase:no-promotion -->
## cls-context-routing-v1

- Question: Can one raw final CLS token and the visible student visual tokens share one predictor forward while structured source masking preserves the quality and convergence of the four-partition single-CLS design and reduces predictor workload?
- Hypothesis: Per-token routing will provide the lowest-variance pressure for every image to encode globally predictive information in one CLS token while preserving visual-token prediction, and will satisfy the preregistered cost route against a fresh four-partition baseline.
- Mechanisms and exact changes:
  - `single-cls-register-partitioned-independent`: Mechanism: Preserve one CLS plus seven registers, independently lift four disjoint CLS channel partitions, and use separate visual-context and CLS-context predictor forwards. Changes: not recorded.
  - `single-cls-joint-context-unmasked`: Mechanism: Concatenate visible student visual tokens with the raw final CLS token and let every target query attend to both sources in one cross-attention predictor pass. Changes: Remove the learned four-way CLS expansion and auxiliary predictor forward.; Append the raw final CLS token to visible visual context in one predictor forward.
  - `single-cls-joint-context-sample-routed`: Mechanism: In one predictor pass, balance images across 50 percent joint, 25 percent CLS-only, and 25 percent visual-only source visibility, shared by all target queries in each image. Changes: Use the unmasked candidate's raw joint context and single predictor forward.; Apply one balanced source-visibility route per image in every predictor layer.
  - `single-cls-joint-context-token-routed`: Mechanism: In one predictor pass, balance target queries across 50 percent joint, 25 percent CLS-only, and 25 percent visual-only source visibility. Changes: Use the unmasked candidate's raw joint context and single predictor forward.; Apply a balanced source-visibility route per target query in every predictor layer.
- Launch code provenance:
  - `pretrain-single-cls-joint-context-sample-routed-seed0`: parent=`21bf3b08f564c0bd16e7e6517f977285c042e294` (`codex/research/cls-context-routing-v1`), mjepa=`4d95ebac24a18b17a13406cafc404602c5d9e260` (`codex/research/cls-context-routing-v1`), vit=`bf15705454975f04912538cdc790d399eea69e67` (`codex/research/cls-context-routing-v1`)
  - `pretrain-single-cls-joint-context-token-routed-seed0`: parent=`21bf3b08f564c0bd16e7e6517f977285c042e294` (`codex/research/cls-context-routing-v1`), mjepa=`4d95ebac24a18b17a13406cafc404602c5d9e260` (`codex/research/cls-context-routing-v1`), vit=`bf15705454975f04912538cdc790d399eea69e67` (`codex/research/cls-context-routing-v1`)
  - `pretrain-single-cls-joint-context-unmasked-seed0`: parent=`21bf3b08f564c0bd16e7e6517f977285c042e294` (`codex/research/cls-context-routing-v1`), mjepa=`4d95ebac24a18b17a13406cafc404602c5d9e260` (`codex/research/cls-context-routing-v1`), vit=`bf15705454975f04912538cdc790d399eea69e67` (`codex/research/cls-context-routing-v1`)
  - `pretrain-single-cls-register-partitioned-independent-seed0`: parent=`21bf3b08f564c0bd16e7e6517f977285c042e294` (`codex/research/cls-context-routing-v1`), mjepa=`4d95ebac24a18b17a13406cafc404602c5d9e260` (`codex/research/cls-context-routing-v1`), vit=`bf15705454975f04912538cdc790d399eea69e67` (`codex/research/cls-context-routing-v1`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/mjepa-cifar10/logs/research/cls-context-routing-v1/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-single-cls-joint-context-sample-routed-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-27T22:10:59.437219+00:00; finished=2026-07-28T00:52:16.841532+00:00; terminal_event=67b15480-6086-444e-9683-8995c0293315; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-context-routing-v1/runs/pretrain-single-cls-joint-context-sample-routed-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/a020cc1b); checkpoint=retained; metrics=peak_accuracy=0.848000, final_accuracy=0.848000, step_to_90=8700, step_to_95=censored, active_seconds_to_90=4834.690, active_seconds_to_95=censored, step_auc=0.740760, active_time_auc=0.739762, active_seconds_at_step_horizon=9659.176, cls_path_latency_median_ms=17.975296, cls_path_latency_p90_ms=18.689024; error=none
- `pretrain-single-cls-joint-context-token-routed-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-27T22:36:55.408876+00:00; finished=2026-07-28T01:18:53.503116+00:00; terminal_event=d36fb0f1-b3a0-4c83-aa84-e6cd65170ead; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-context-routing-v1/runs/pretrain-single-cls-joint-context-token-routed-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/c4b41cfc); checkpoint=retained; metrics=peak_accuracy=0.888200, final_accuracy=0.888200, step_to_90=7395, step_to_95=11310, active_seconds_to_90=4131.009, active_seconds_to_95=6313.702, step_auc=0.768193, active_time_auc=0.766745, active_seconds_at_step_horizon=9701.281, cls_path_latency_median_ms=18.276352, cls_path_latency_p90_ms=18.989056; error=none
- `pretrain-single-cls-joint-context-unmasked-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-27T19:29:56.614625+00:00; finished=2026-07-27T22:10:32.672473+00:00; terminal_event=f8de470a-9f38-4107-bf84-5495ec171984; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-context-routing-v1/runs/pretrain-single-cls-joint-context-unmasked-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/6ddb6777); checkpoint=retained; metrics=peak_accuracy=0.871200, final_accuracy=0.871200, step_to_90=11745, step_to_95=15225, active_seconds_to_90=6496.279, active_seconds_to_95=8416.594, step_auc=0.696790, active_time_auc=0.696237, active_seconds_at_step_horizon=9616.191, cls_path_latency_median_ms=17.468384, cls_path_latency_p90_ms=18.031616; error=none
- `pretrain-single-cls-register-partitioned-independent-seed0`: attempt=1; status=completed; decision=baseline; started=2026-07-27T19:29:56.546891+00:00; finished=2026-07-27T22:36:23.237042+00:00; terminal_event=04b641b3-5cae-4fed-969c-f906f5173719; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-context-routing-v1/runs/pretrain-single-cls-register-partitioned-independent-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/426eb965); checkpoint=retained; metrics=peak_accuracy=0.898800, final_accuracy=0.898200, step_to_90=6090, step_to_95=7830, active_seconds_to_90=3916.467, active_seconds_to_95=5031.586, step_auc=0.794415, active_time_auc=0.777298, active_seconds_at_step_horizon=11162.096, cls_path_latency_median_ms=31.555584, cls_path_latency_p90_ms=32.106495; error=none
<!-- autoresearch-operation:{"content_sha256":"9043e8115a44d6f1308c5f9b61292655c8235585163422d8bff1675f357ff972","operation_id":"cls-context-routing-v1-final-interpretation-v1"} -->
## 2026-07-28 interpretation: single-pass CLS context routing

- Operation: `cls-context-routing-v1-final-interpretation-v1`
- Gate authority: apply the four promotion routes preregistered in `research/studies/cls-context-routing-v1.yaml`. The cost route requires at least 5 percent less active time at step 17,400, lower isolated predictor-workload latency, and no more than 0.005 peak-accuracy loss. A qualifying candidate must also use one predictor forward and retain a positive deterministic CLS-only shuffle gap.
- Controlled seed-0 comparison:

  | Design | Peak accuracy | Step to 95% target | Active seconds to 95% target | Step AUC | Active-time AUC | Active-time gain at step 17,400 | Predictor median | Final CLS-only shuffle gap | Final joint CLS shuffle gap |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Four-partition baseline | 0.898800 | 7,830 | 5,031.586 | 0.794415 | 0.777298 | reference | 31.555584 ms | 0.956971 | not applicable |
  | Unmasked joint context | 0.871200 (-0.027600) | 15,225 (+7,395) | 8,416.594 (+67.275%) | 0.696790 (-0.097625) | 0.696237 (-0.081061) | 13.850% | 17.468384 ms | 0.289860 | 0.001499 |
  | Sample-routed context | 0.848000 (-0.050800) | censored | censored | 0.740760 (-0.053655) | 0.739762 (-0.037536) | 13.465% | 17.975296 ms | 1.801448 | 0.004990 |
  | Token-routed context | 0.888200 (-0.010600) | 11,310 (+3,480) | 6,313.702 (+25.481%) | 0.768193 (-0.026222) | 0.766745 (-0.010553) | 13.087% | 18.276352 ms | 2.392409 | 0.003704 |

- Promotion decision: token routing was the strongest one-pass candidate, but its 0.010600 peak-accuracy loss exceeded the 0.005 cost-route tolerance. It also reached the 95-percent target 25.481 percent later than the baseline and reduced both AUC measures. Unmasked and sample routing lost 0.027600 and 0.050800 peak accuracy, respectively. No candidate satisfied any quality, convergence, AUC, or cost route.
- Predictor cost: all candidates used one predictor forward instead of two and reduced the executed predictor parameter count from 9,782,144 to 9,633,152. Median isolated workload latency fell by 44.642 percent for unmasked, 43.036 percent for sample routing, and 42.082 percent for token routing. Final-step active training time fell by 13.850, 13.465, and 13.087 percent, respectively.
- Mechanism result: routing did force the final CLS token to carry predictive information. Relative to the unmasked design's 0.289860 CLS-only shuffle gap, sample routing reached 1.801448 and token routing reached 2.392409. Token routing outperformed sample routing because every image contributed joint, CLS-only, and visual-only queries instead of assigning one source pattern to the whole image. The joint shuffle gaps remained between 0.001499 and 0.004990, so queries with visual context still drew little incremental predictive information from the CLS token.
- Interpretation: the experiment succeeded mechanically and reduced predictor cost, but the raw one-CLS joint-context objective did not preserve representation quality. The positive CLS-only gaps rule out failure to compress information into the CLS token. The remaining evidence is consistent with interference between visual-context and CLS-context prediction inside the shared pass, especially under hard source removal. This is a seed-0 mechanistic interpretation, not a statistical claim.
- Recovery and lifecycle: all four runs completed at step 17,400 and epoch 399 with online W&B synchronization. Both newly terminal checkpoints restored finite student, teacher, and predictor states plus optimizer and scheduler state on CPU. All first-cycle and terminal events were accepted once under the captured permission and approval context.
- Retention: retained every `checkpoint.pt` and `backbone.safetensors`; no weights were deleted.
- Cost: the four screening runs spanned 5 hours 48 minutes 56.956 seconds. Summed run wall time was 11 hours 10 minutes 18.247 seconds, and summed active training time at step 17,400 was 11 hours 8 minutes 58.744 seconds.
- Decision: reject all one-pass candidates, retain the four-partition independent single-CLS design, and stop without confirmation, supervised fine-tuning, or official-test evaluation.
- Follow-up: do not tune routing probabilities inside this completed study. A future authorized study could test whether separate visual and CLS query groups or output heads inside one batched predictor call preserve objective separation while retaining most of the single-pass cost reduction.
<!-- autoresearch-operation:{"content_sha256":"e536ad95eabda2d12f7e8c5f09cae18c3e16d7392191d4ef89f33349aadcefbf","operation_id":"cls-routing-objective-v1-preregistration"} -->
## 2026-07-28 preregistration: routed CLS objective recovery

- Operation: `cls-routing-objective-v1-preregistration`
- Authorization: the user approved a bounded follow-up in goal mode. Allocate one fresh seed-0 four-partition baseline, three seed-0 candidates, and at most four fresh paired seed-1/2 confirmation runs if one candidate qualifies. One packed mechanical smoke run is excluded from the eight-trial scientific budget.
- Prior diagnosis: the accepted baseline optimizes every teacher target once from visual context and once from CLS context, `L_visual + L_cls`. With a global coefficient of 2.0, the prior 50/25/25 token-routed objective has expected weighting `L_joint + 0.5 L_cls + 0.5 L_visual`. Its 0.010600 peak loss and 44 percent slower step-to-95 therefore confound one-call sharing with changed per-source target coverage and joint-context competition.
- Shared boundary: candidates use one backbone CLS token, seven registers, one cross-attention predictor forward, visible final student visual tokens followed by the raw final student CLS token, identity RoPE for the CLS suffix, and no register, teacher, masked-visual, intermediate, or cross-sample context. The predictor has no query self-attention, so each source mask remains query-local through all layers.
- Fresh baseline: `single-cls-register-partitioned-independent` uses four independent 96-to-384 lifts of the one CLS embedding and separate visual and CLS predictor forwards.
- Candidate 1, budget dual: `single-cls-joint-context-dual-routed` randomly assigns half of each image's 16 targets to visual-only context and half to CLS-only context. It separately normalizes the two route means and sums them. This retains 16 executed queries and one call while restoring equal source-level loss weight.
- Candidate 2, packed dual: `single-cls-joint-context-packed-dual-routed` duplicates every spatial target query inside one call. The first 16 copies are visual-only and the second 16 are CLS-only. It separately normalizes and sums both route means, exactly restoring two-source target coverage with 32 executed queries but no learned CLS expansion or second call.
- Candidate 3, source-balanced token routing: `single-cls-joint-context-token-routed-source-balanced` retains the prior 50/25/25 routes, 16 queries, and coefficient 2.0. On joint queries only, add `log(N_visual)` to the CLS attention logit so one CLS key has source-level prior mass comparable to the visual-key set. Preserve negative-infinity masking for blinded sources.
- Controlled settings: keep backbone, optimizer, augmentations, data split, teacher, mask ratios, regularizers, probe, epochs, and checkpoint behavior fixed. Dual routes use `jepa_loss_weight=1.0` because their visual and CLS means are explicit; source-balanced routing retains 2.0.
- Primary metrics: peak and final online-probe validation accuracy, step and active seconds to fixed 90/95-percent baseline targets, common-step and common-active-time AUC, and active seconds at the common final step.
- Mechanism and cost metrics: deterministic joint, CLS-only, and visual-only losses; joint and CLS-only shuffle gaps; source-invariance tests; student and predictor gradient coverage; predictor-forward count; spatial and executed query counts; and complete isolated predictor-workload CUDA-event median, p90, and parameter count.
- Promotion: apply the repository's four routes relative to the fresh baseline. Qualify on at least +0.01 peak accuracy, at least 15 percent faster active time to the 95-percent target with no more than 0.005 peak loss, at least 10 percent higher active-time AUC with the same accuracy constraint, or at least 5 percent lower active time at the common final step plus lower isolated predictor latency with the same accuracy constraint.
- Practical recovery diagnostic: additionally report whether peak is at least 0.893800, step-to-95 is at most 8,613, active-seconds-to-95 is at most 5,534.744, and isolated predictor latency is at most 29.977805 ms, based on the completed baseline's 0.898800 peak, 7,830 steps, 5,031.586 active seconds, and 31.555584 ms median. This diagnostic does not replace promotion.
- Mechanistic gate: a promoted candidate must execute exactly one predictor forward, maintain the declared query count, pass hard blindness and gradient checks, and have a positive deterministic CLS-only shuffle gap.
- Selection: rank qualifiers by peak accuracy, active time to the 95-percent target, active-time AUC, then isolated latency. On a complete tie prefer budget dual, then source-balanced routing, then packed dual because that order minimizes executed queries and added mechanism.
- Confirmation: if a seed-0 candidate qualifies, run fresh paired baseline and winner seeds 1 and 2. Require the standard three-seed mean gate and at least two paired seeds moving in the qualifying direction. Do not claim statistical significance from three pairs. No supervised fine-tuning or official-test evaluation is authorized.
- Rejection and stopping: reject a candidate that fails every promotion route or any information-boundary, one-call, mask, gradient, latency, checkpoint, recovery, or lifecycle invariant. If no candidate qualifies, stop without confirmation. Do not add variants or tune routing probabilities after observing outcomes without a dated amendment and new authorization.
- Resources and tracking: use physical GPUs 1 and 2, at most two concurrent jobs, 24 hours per job, the repository free-space reserve, and online W&B project `tidalpaladin/mjepa-cifar10` group `cls-routing-objective-v1` with declared metrics, configs, and provenance.
- Retention: retain every checkpoint and backbone because destructive retention is not authorized.
<!-- autoresearch-operation:{"content_sha256":"22a4b318d5598c269a3f32a891e599aaa8f0ae4acb947e3d20584fa026ef6735","operation_id":"589b1dc5702e69816399e38e893f8be8"} -->

<!-- study:cls-routing-objective-v1-smoke:phase:no-promotion -->
## cls-routing-objective-v1-smoke

- Question: Can packed dual routing duplicate every spatial query, blind each copy to one source, normalize both source losses, and complete one managed GPU epoch through a single predictor forward?
- Hypothesis: The packed full-coverage design will train without source leakage or nonfinite values, preserve gradients through the visual and CLS routes, emit exact-path diagnostics and executed-query benchmark metadata, checkpoint, recover, summarize, and notify.
- Mechanisms and exact changes:
  - `cls-joint-context-packed-dual-routed-smoke`: Mechanism: Duplicate each target query inside one predictor call, expose one copy only to visual context and the other only to the raw CLS token, and sum separately normalized route losses. Changes: Use one CLS token and seven register tokens.; Execute two predictor queries per spatial target in one packed cross-attention call.; Use a JEPA loss coefficient of 1.0 because the two route means are summed explicitly.
- Launch code provenance:
  - `pretrain-cls-joint-context-packed-dual-routed-smoke-seed0`: parent=`cafa65331fb68b74656d84bcd67425c7648b706f` (`codex/research/cls-routing-objective-v1`), mjepa=`09fedcbb63b6959f3ec6db414faccd0c46a865dc` (`codex/research/cls-routing-objective-v1`), vit=`bf15705454975f04912538cdc790d399eea69e67` (`codex/research/cls-context-routing-v1`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/mjepa-cifar10/logs/research/cls-routing-objective-v1-smoke/summary.json`; external_detail=True
- Conclusion: The baseline smoke run completed; no candidates were configured for promotion.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-cls-joint-context-packed-dual-routed-smoke-seed0`: attempt=1; status=completed; decision=baseline; started=2026-07-28T02:38:40.092359+00:00; finished=2026-07-28T02:40:57.351111+00:00; terminal_event=2ec7931a-f26b-4f77-a017-f4df3014c5d7; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-routing-objective-v1-smoke/runs/pretrain-cls-joint-context-packed-dual-routed-smoke-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/e698fc8f); checkpoint=retained; metrics=peak_accuracy=0.213600, final_accuracy=0.213600, step_to_90=2812, step_to_95=2812, active_seconds_to_90=120.597, active_seconds_to_95=120.597, step_auc=0.213600, active_time_auc=0.213600, active_seconds_at_step_horizon=120.597, cls_path_latency_median_ms=2.422784, cls_path_latency_p90_ms=2.458592; error=none
<!-- autoresearch-operation:{"content_sha256":"61f80a71aebd1b42218086301f295f7848b1b6208b333309509871fc153c3652","operation_id":"cls-routing-objective-v1-smoke-result"} -->
## 2026-07-28 mechanical validation: packed dual-route CLS objective

- Operation: `cls-routing-objective-v1-smoke-result`
- Scope: excluded one-epoch mechanical run `pretrain-cls-joint-context-packed-dual-routed-smoke-seed0`; it does not consume the eight-trial scientific budget.
- Outcome: completed attempt 1 with exit code 0 at optimizer step 2,812 after 120.597 active seconds. Online W&B run `e698fc8f` synchronized successfully.
- Architecture and objective: the persisted config and restored checkpoint contain one backbone CLS token, seven registers, `joint_context_packed_dual_routed`, and `jepa_loss_weight=1.0`. Every four spatial targets produce eight predictor queries in one forward: four visual-only copies followed by four CLS-only copies. The two route means are separately normalized and summed; `pred_with_cls` remains absent.
- Mask and gradient validation: regression tests prove exact visual-only and CLS-only visibility, no joint routes, hidden-source invariance, and alignment of each duplicated query with its teacher target. The smoke run completed with all-trainable-parameter gradient assertions active for both student and predictor. Final W&B losses were finite, with visual-route JEPA loss 0.841172 and CLS-route JEPA loss 1.000114.
- Mechanism diagnostics: deterministic CLS-only loss was 1.073118 versus 1.482925 after cross-sample CLS shuffling, a positive 0.409807 gap. Joint-context loss was 0.795509 versus 0.856548 after CLS shuffling, a positive 0.061039 gap; visual-only loss was 0.797122.
- Complete predictor-workload benchmark: one packed predictor forward at batch 512, eight visible visual contexts, 16 spatial targets, and 32 executed queries took 2.422784 ms median and 2.458592 ms p90 on the RTX 3090. The miniature predictor contained 12,192 parameters.
- Recovery: CPU restoration recovered finite student, teacher, predictor, optimizer, and scheduler state at step 2,812 and epoch 0 with cumulative elapsed time 120.608 seconds and W&B ID `e698fc8f`. A restored synthetic forward returned shape 2 by 8 by 32 with one attention mask of shape 2 by 1 by 8 by 9 and no auxiliary prediction tensor.
- Lifecycle: first-cycle event `88ce14e8-ced4-5213-bbe6-7ccef65ad164` and terminal event `2ec7931a-f26b-4f77-a017-f4df3014c5d7` were each accepted once through `turn/steer` under the captured `:danger-full-access` permission profile and `never` approval policy.
- Retention: retained `checkpoint.pt` and `backbone.safetensors`; no weights were deleted.
- Decision: pass the mechanical gate and proceed with the preregistered fresh four-partition baseline plus the budget-dual, packed-dual, and source-balanced seed-0 scientific candidates.
- Validation limitation: the vendored skills do not contain the protocol-referenced `quick_validate.py`; repository skill instructions were read in full and the repository quality/test gates remain the executable validation source.
<!-- autoresearch-operation:{"content_sha256":"a2a91db7f7fe05a73d2f6180f7ccecf81ffe6ba6c1afc3df9ced1ab29bbba00d","operation_id":"162a220747eca5c2d11ac52cfb970ad5"} -->

<!-- study:cls-routing-objective-v1:phase:screening -->
## cls-routing-objective-v1

- Question: Can a one-CLS, one-predictor-forward routed design recover the accepted four-partition baseline's accuracy or convergence while retaining a material predictor-cost advantage?
- Hypothesis: Separately normalizing CLS-only and visual-only routes will remove the current objective dilution; packed full coverage will best recover accuracy, while budget-preserving dual routing will retain the strongest latency advantage.
- Mechanisms and exact changes:
  - `single-cls-register-partitioned-independent`: Mechanism: Preserve one CLS plus seven registers, independently lift four disjoint CLS channel partitions, and use separate visual-context and CLS-context predictor forwards. Changes: not recorded.
  - `single-cls-joint-context-dual-routed`: Mechanism: Randomly split each image's target queries equally between visual-only and CLS-only visibility, compute one route mean per source, and sum the two means from one predictor tensor. Changes: Replace the 50/25/25 joint, CLS-only, and visual-only route mix with a 50/50 CLS-only and visual-only mix.; Replace the global coefficient of 2.0 with separately normalized visual and CLS route losses summed at coefficient 1.0.
  - `single-cls-joint-context-packed-dual-routed`: Mechanism: Duplicate all target queries inside one predictor call, blind the first copy to CLS and the second copy to visual context, and sum separately normalized route losses. Changes: Execute two predictor queries per spatial target but only one predictor forward.; Preserve exact baseline-like visual and CLS target coverage without a learned CLS expansion.
  - `single-cls-joint-context-token-routed-source-balanced`: Mechanism: Retain 50 percent joint, 25 percent CLS-only, and 25 percent visual-only routing, then add log of the visible-visual-key count to the CLS attention logit only on joint queries. Changes: Preserve the prior token-routed query budget and loss coefficient.; Apply a dynamic log visual-context-count bias to the CLS key on joint routes while preserving hard negative-infinity source blindness.
- Launch code provenance:
  - `pretrain-single-cls-joint-context-dual-routed-seed0`: parent=`e9ea4d0eb35f9c9b20051d2f040d1f6751fc0abd` (`codex/research/cls-routing-objective-v1`), mjepa=`09fedcbb63b6959f3ec6db414faccd0c46a865dc` (`codex/research/cls-routing-objective-v1`), vit=`bf15705454975f04912538cdc790d399eea69e67` (`codex/research/cls-context-routing-v1`)
  - `pretrain-single-cls-joint-context-packed-dual-routed-seed0`: parent=`e9ea4d0eb35f9c9b20051d2f040d1f6751fc0abd` (`codex/research/cls-routing-objective-v1`), mjepa=`09fedcbb63b6959f3ec6db414faccd0c46a865dc` (`codex/research/cls-routing-objective-v1`), vit=`bf15705454975f04912538cdc790d399eea69e67` (`codex/research/cls-context-routing-v1`)
  - `pretrain-single-cls-register-partitioned-independent-seed0`: parent=`e9ea4d0eb35f9c9b20051d2f040d1f6751fc0abd` (`codex/research/cls-routing-objective-v1`), mjepa=`09fedcbb63b6959f3ec6db414faccd0c46a865dc` (`codex/research/cls-routing-objective-v1`), vit=`bf15705454975f04912538cdc790d399eea69e67` (`codex/research/cls-context-routing-v1`)
- Phase: screening
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/mjepa-cifar10/logs/research/cls-routing-objective-v1/summary.json`; external_detail=True
- Conclusion: Seed-0 screening is still running.
- Follow-up: complete the preregistered seed-0 screening trials.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-single-cls-joint-context-dual-routed-seed0`: attempt=1; status=completed; decision=pending; started=2026-07-28T02:50:23.609113+00:00; finished=2026-07-28T05:31:48.591380+00:00; terminal_event=93f53914-87c3-4b59-a9ea-21843765a78c; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-routing-objective-v1/runs/pretrain-single-cls-joint-context-dual-routed-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/00b899eb); checkpoint=retained; metrics=unavailable; error=none
- `pretrain-single-cls-joint-context-packed-dual-routed-seed0`: attempt=1; status=running; decision=pending; started=2026-07-28T05:32:31.929243+00:00; finished=unknown; terminal_event=unknown; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-routing-objective-v1/runs/pretrain-single-cls-joint-context-packed-dual-routed-seed0`; W&B=offline/unlinked (`bbe667e8`); checkpoint=retained; metrics=unavailable; error=none
- `pretrain-single-cls-joint-context-token-routed-source-balanced-seed0`: attempt=1; status=pending; decision=pending; started=unknown; finished=unknown; terminal_event=unknown; artifacts=`unavailable`; W&B=unavailable; checkpoint=retained; metrics=unavailable; error=none
- `pretrain-single-cls-register-partitioned-independent-seed0`: attempt=1; status=running; decision=pending; started=2026-07-28T02:50:23.371172+00:00; finished=unknown; terminal_event=unknown; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-routing-objective-v1/runs/pretrain-single-cls-register-partitioned-independent-seed0`; W&B=offline/unlinked (`07ae3a53`); checkpoint=retained; metrics=unavailable; error=none
<!-- autoresearch-operation:{"content_sha256":"ca52b5b5bd5cebd01feb8831391bd8ea4955f508271ee8a117d46131f9e8e0d5","operation_id":"cls-routing-objective-v1-dual-routed-seed0-terminal"} -->

## 2026-07-28 terminal result: route-normalized budget-preserving dual routing

- Operation: `cls-routing-objective-v1-dual-routed-seed0-terminal`
- Run: `pretrain-single-cls-joint-context-dual-routed-seed0`, attempt 1, seed 0, candidate role.
- Terminal outcome: completed with exit code 0 at 2026-07-28T05:31:48.591380+00:00; terminal event `93f53914-87c3-4b59-a9ea-21843765a78c` was accepted once through `turn/steer`.
- Endpoint quality: peak online-probe validation accuracy 0.845200 and final accuracy 0.836800 at optimizer step 17,400. Baseline-relative convergence targets, AUC values, and promotion status remain unavailable until the fresh baseline is terminal.
- Cost: cumulative active time at the final step was 9,667.947 seconds. The isolated one-forward predictor path executed 16 target queries with 9,633,152 parameters at 17.862656 ms median and 18.526209 ms p90 on an RTX 3090.
- CLS diagnostics: final CLS auxiliary shuffle gap was 1.752893 and the global CLS shuffle gap was 1.624766, confirming that the CLS representation carried cross-sample-specific information. The joint-context CLS shuffle gap was only 0.001310, so visual tokens still dominated when both sources were exposed in the diagnostic joint path.
- Provenance: parent `e9ea4d0eb35f9c9b20051d2f040d1f6751fc0abd`, mjepa `09fedcbb63b6959f3ec6db414faccd0c46a865dc`, vit `bf15705454975f04912538cdc790d399eea69e67`; online W&B run `00b899eb`.
- Artifacts: retained `checkpoint.pt` and `backbone.safetensors` under the exact managed run directory; no weights were deleted.
- Decision: keep pending until the fresh baseline and remaining seed-0 candidates complete.
<!-- autoresearch-operation:{"content_sha256":"e580f37c347d2bed7645942a67abc58d48ab382069525efbaf622037f53d03c6","operation_id":"65ffbaef9734cddf3f8a74126634f7f1"} -->

<!-- study:cls-routing-objective-v1:phase:screening -->
## cls-routing-objective-v1

- Question: Can a one-CLS, one-predictor-forward routed design recover the accepted four-partition baseline's accuracy or convergence while retaining a material predictor-cost advantage?
- Hypothesis: Separately normalizing CLS-only and visual-only routes will remove the current objective dilution; packed full coverage will best recover accuracy, while budget-preserving dual routing will retain the strongest latency advantage.
- Mechanisms and exact changes:
  - `single-cls-register-partitioned-independent`: Mechanism: Preserve one CLS plus seven registers, independently lift four disjoint CLS channel partitions, and use separate visual-context and CLS-context predictor forwards. Changes: not recorded.
  - `single-cls-joint-context-dual-routed`: Mechanism: Randomly split each image's target queries equally between visual-only and CLS-only visibility, compute one route mean per source, and sum the two means from one predictor tensor. Changes: Replace the 50/25/25 joint, CLS-only, and visual-only route mix with a 50/50 CLS-only and visual-only mix.; Replace the global coefficient of 2.0 with separately normalized visual and CLS route losses summed at coefficient 1.0.
  - `single-cls-joint-context-packed-dual-routed`: Mechanism: Duplicate all target queries inside one predictor call, blind the first copy to CLS and the second copy to visual context, and sum separately normalized route losses. Changes: Execute two predictor queries per spatial target but only one predictor forward.; Preserve exact baseline-like visual and CLS target coverage without a learned CLS expansion.
  - `single-cls-joint-context-token-routed-source-balanced`: Mechanism: Retain 50 percent joint, 25 percent CLS-only, and 25 percent visual-only routing, then add log of the visible-visual-key count to the CLS attention logit only on joint queries. Changes: Preserve the prior token-routed query budget and loss coefficient.; Apply a dynamic log visual-context-count bias to the CLS key on joint routes while preserving hard negative-infinity source blindness.
- Launch code provenance:
  - `pretrain-single-cls-joint-context-dual-routed-seed0`: parent=`e9ea4d0eb35f9c9b20051d2f040d1f6751fc0abd` (`codex/research/cls-routing-objective-v1`), mjepa=`09fedcbb63b6959f3ec6db414faccd0c46a865dc` (`codex/research/cls-routing-objective-v1`), vit=`bf15705454975f04912538cdc790d399eea69e67` (`codex/research/cls-context-routing-v1`)
  - `pretrain-single-cls-joint-context-packed-dual-routed-seed0`: parent=`e9ea4d0eb35f9c9b20051d2f040d1f6751fc0abd` (`codex/research/cls-routing-objective-v1`), mjepa=`09fedcbb63b6959f3ec6db414faccd0c46a865dc` (`codex/research/cls-routing-objective-v1`), vit=`bf15705454975f04912538cdc790d399eea69e67` (`codex/research/cls-context-routing-v1`)
  - `pretrain-single-cls-joint-context-token-routed-source-balanced-seed0`: parent=`744358964b46e8a5d2f2c0340d5de63352b3d943` (`codex/research/cls-routing-objective-v1`), mjepa=`09fedcbb63b6959f3ec6db414faccd0c46a865dc` (`codex/research/cls-routing-objective-v1`), vit=`bf15705454975f04912538cdc790d399eea69e67` (`codex/research/cls-context-routing-v1`)
  - `pretrain-single-cls-register-partitioned-independent-seed0`: parent=`e9ea4d0eb35f9c9b20051d2f040d1f6751fc0abd` (`codex/research/cls-routing-objective-v1`), mjepa=`09fedcbb63b6959f3ec6db414faccd0c46a865dc` (`codex/research/cls-routing-objective-v1`), vit=`bf15705454975f04912538cdc790d399eea69e67` (`codex/research/cls-context-routing-v1`)
- Phase: screening
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/mjepa-cifar10/logs/research/cls-routing-objective-v1/summary.json`; external_detail=True
- Conclusion: Seed-0 screening is still running.
- Follow-up: complete the preregistered seed-0 screening trials.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-single-cls-joint-context-dual-routed-seed0`: attempt=1; status=completed; decision=pending; started=2026-07-28T02:50:23.609113+00:00; finished=2026-07-28T05:31:48.591380+00:00; terminal_event=93f53914-87c3-4b59-a9ea-21843765a78c; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-routing-objective-v1/runs/pretrain-single-cls-joint-context-dual-routed-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/00b899eb); checkpoint=retained; metrics=peak_accuracy=0.845200, final_accuracy=0.836800, step_to_90=8700, step_to_95=censored, active_seconds_to_90=4836.308, active_seconds_to_95=censored, step_auc=0.744367, active_time_auc=0.744120, active_seconds_at_step_horizon=9667.947, cls_path_latency_median_ms=17.862656, cls_path_latency_p90_ms=18.526209; error=none
- `pretrain-single-cls-joint-context-packed-dual-routed-seed0`: attempt=1; status=running; decision=pending; started=2026-07-28T05:32:31.929243+00:00; finished=unknown; terminal_event=unknown; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-routing-objective-v1/runs/pretrain-single-cls-joint-context-packed-dual-routed-seed0`; W&B=offline/unlinked (`bbe667e8`); checkpoint=retained; metrics=unavailable; error=none
- `pretrain-single-cls-joint-context-token-routed-source-balanced-seed0`: attempt=1; status=running; decision=pending; started=2026-07-28T05:57:05.199475+00:00; finished=unknown; terminal_event=unknown; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-routing-objective-v1/runs/pretrain-single-cls-joint-context-token-routed-source-balanced-seed0`; W&B=offline/unlinked (`e2893098`); checkpoint=retained; metrics=unavailable; error=none
- `pretrain-single-cls-register-partitioned-independent-seed0`: attempt=1; status=completed; decision=pending; started=2026-07-28T02:50:23.538126+00:00; finished=2026-07-28T05:56:26.741387+00:00; terminal_event=9e2716b1-aca9-4fe0-8a41-3441f676ad8c; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-routing-objective-v1/runs/pretrain-single-cls-register-partitioned-independent-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/07ae3a53); checkpoint=retained; metrics=peak_accuracy=0.898800, final_accuracy=0.898200, step_to_90=6090, step_to_95=7830, active_seconds_to_90=3906.090, active_seconds_to_95=5018.652, step_auc=0.794415, active_time_auc=0.778385, active_seconds_at_step_horizon=11143.876, cls_path_latency_median_ms=31.421951, cls_path_latency_p90_ms=32.291840; error=none
<!-- autoresearch-operation:{"content_sha256":"840d3b66cb5892c4a1834a76b30327cb3c7bba79b3be5d8d473d1ea151daa54c","operation_id":"de609e21cd6bc3b5a58193abaf79522e"} -->

<!-- study:cls-routing-objective-v1:phase:no-promotion -->
## cls-routing-objective-v1

- Question: Can a one-CLS, one-predictor-forward routed design recover the accepted four-partition baseline's accuracy or convergence while retaining a material predictor-cost advantage?
- Hypothesis: Separately normalizing CLS-only and visual-only routes will remove the current objective dilution; packed full coverage will best recover accuracy, while budget-preserving dual routing will retain the strongest latency advantage.
- Mechanisms and exact changes:
  - `single-cls-register-partitioned-independent`: Mechanism: Preserve one CLS plus seven registers, independently lift four disjoint CLS channel partitions, and use separate visual-context and CLS-context predictor forwards. Changes: not recorded.
  - `single-cls-joint-context-dual-routed`: Mechanism: Randomly split each image's target queries equally between visual-only and CLS-only visibility, compute one route mean per source, and sum the two means from one predictor tensor. Changes: Replace the 50/25/25 joint, CLS-only, and visual-only route mix with a 50/50 CLS-only and visual-only mix.; Replace the global coefficient of 2.0 with separately normalized visual and CLS route losses summed at coefficient 1.0.
  - `single-cls-joint-context-packed-dual-routed`: Mechanism: Duplicate all target queries inside one predictor call, blind the first copy to CLS and the second copy to visual context, and sum separately normalized route losses. Changes: Execute two predictor queries per spatial target but only one predictor forward.; Preserve exact baseline-like visual and CLS target coverage without a learned CLS expansion.
  - `single-cls-joint-context-token-routed-source-balanced`: Mechanism: Retain 50 percent joint, 25 percent CLS-only, and 25 percent visual-only routing, then add log of the visible-visual-key count to the CLS attention logit only on joint queries. Changes: Preserve the prior token-routed query budget and loss coefficient.; Apply a dynamic log visual-context-count bias to the CLS key on joint routes while preserving hard negative-infinity source blindness.
- Launch code provenance:
  - `pretrain-single-cls-joint-context-dual-routed-seed0`: parent=`e9ea4d0eb35f9c9b20051d2f040d1f6751fc0abd` (`codex/research/cls-routing-objective-v1`), mjepa=`09fedcbb63b6959f3ec6db414faccd0c46a865dc` (`codex/research/cls-routing-objective-v1`), vit=`bf15705454975f04912538cdc790d399eea69e67` (`codex/research/cls-context-routing-v1`)
  - `pretrain-single-cls-joint-context-packed-dual-routed-seed0`: parent=`e9ea4d0eb35f9c9b20051d2f040d1f6751fc0abd` (`codex/research/cls-routing-objective-v1`), mjepa=`09fedcbb63b6959f3ec6db414faccd0c46a865dc` (`codex/research/cls-routing-objective-v1`), vit=`bf15705454975f04912538cdc790d399eea69e67` (`codex/research/cls-context-routing-v1`)
  - `pretrain-single-cls-joint-context-token-routed-source-balanced-seed0`: parent=`744358964b46e8a5d2f2c0340d5de63352b3d943` (`codex/research/cls-routing-objective-v1`), mjepa=`09fedcbb63b6959f3ec6db414faccd0c46a865dc` (`codex/research/cls-routing-objective-v1`), vit=`bf15705454975f04912538cdc790d399eea69e67` (`codex/research/cls-context-routing-v1`)
  - `pretrain-single-cls-register-partitioned-independent-seed0`: parent=`e9ea4d0eb35f9c9b20051d2f040d1f6751fc0abd` (`codex/research/cls-routing-objective-v1`), mjepa=`09fedcbb63b6959f3ec6db414faccd0c46a865dc` (`codex/research/cls-routing-objective-v1`), vit=`bf15705454975f04912538cdc790d399eea69e67` (`codex/research/cls-context-routing-v1`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/mjepa-cifar10/logs/research/cls-routing-objective-v1/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-single-cls-joint-context-dual-routed-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-28T02:50:23.609113+00:00; finished=2026-07-28T05:31:48.591380+00:00; terminal_event=93f53914-87c3-4b59-a9ea-21843765a78c; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-routing-objective-v1/runs/pretrain-single-cls-joint-context-dual-routed-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/00b899eb); checkpoint=retained; metrics=peak_accuracy=0.845200, final_accuracy=0.836800, step_to_90=8700, step_to_95=censored, active_seconds_to_90=4836.308, active_seconds_to_95=censored, step_auc=0.744367, active_time_auc=0.744120, active_seconds_at_step_horizon=9667.947, cls_path_latency_median_ms=17.862656, cls_path_latency_p90_ms=18.526209; error=none
- `pretrain-single-cls-joint-context-packed-dual-routed-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-28T05:32:32.098157+00:00; finished=2026-07-28T08:31:37.746160+00:00; terminal_event=eaa86d3c-2f8d-424a-8620-e4506171a62a; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-routing-objective-v1/runs/pretrain-single-cls-joint-context-packed-dual-routed-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/bbe667e8); checkpoint=retained; metrics=peak_accuracy=0.852400, final_accuracy=0.846000, step_to_90=7830, step_to_95=censored, active_seconds_to_90=4834.880, active_seconds_to_95=censored, step_auc=0.748325, active_time_auc=0.737120, active_seconds_at_step_horizon=10723.606, cls_path_latency_median_ms=28.362752, cls_path_latency_p90_ms=29.802431; error=none
- `pretrain-single-cls-joint-context-token-routed-source-balanced-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-28T05:57:05.366276+00:00; finished=2026-07-28T08:39:48.652541+00:00; terminal_event=30b0f958-fbfe-4c72-8968-c856d963b1d3; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-routing-objective-v1/runs/pretrain-single-cls-joint-context-token-routed-source-balanced-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/e2893098); checkpoint=retained; metrics=peak_accuracy=0.869600, final_accuracy=0.866800, step_to_90=6960, step_to_95=10440, active_seconds_to_90=3906.250, active_seconds_to_95=5851.776, step_auc=0.763940, active_time_auc=0.762500, active_seconds_at_step_horizon=9743.723, cls_path_latency_median_ms=18.356736, cls_path_latency_p90_ms=18.955263; error=none
- `pretrain-single-cls-register-partitioned-independent-seed0`: attempt=1; status=completed; decision=baseline; started=2026-07-28T02:50:23.538126+00:00; finished=2026-07-28T05:56:26.741387+00:00; terminal_event=9e2716b1-aca9-4fe0-8a41-3441f676ad8c; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-routing-objective-v1/runs/pretrain-single-cls-register-partitioned-independent-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/07ae3a53); checkpoint=retained; metrics=peak_accuracy=0.898800, final_accuracy=0.898200, step_to_90=6090, step_to_95=7830, active_seconds_to_90=3906.090, active_seconds_to_95=5018.652, step_auc=0.794415, active_time_auc=0.778385, active_seconds_at_step_horizon=11143.876, cls_path_latency_median_ms=31.421951, cls_path_latency_p90_ms=32.291840; error=none
<!-- autoresearch-operation:{"content_sha256":"fbdd23772fea60837f71058b6813974e9e16548582f775a947f3c4f19a61d913","operation_id":"3c9dbb70bd819df9922c06e0cfd145aa"} -->

<!-- study:cls-adaln-hard-blind-v2-smoke:phase:no-promotion -->
## cls-adaln-hard-blind-v2-smoke

- Question: Can packed hard-blind AdaLN predict every teacher target once from visual context and once from one CLS token in one managed predictor forward without source leakage?
- Hypothesis: The one-epoch shared-core path will produce two predictions per target, keep blind-query gradients independent of student visual tokens, give nonzero CLS gradients, emit finite route-normalized losses and diagnostics, checkpoint, recover, summarize, and notify.
- Mechanisms and exact changes:
  - `cls-packed-adaln-hard-blind-smoke`: Mechanism: For every target position, run one query through visual cross-attention with null conditioning and a duplicate query through the same AdaLN MLP with one student CLS embedding while skipping the blind cross-attention residual exactly. Changes: Preserve one backbone CLS token plus seven register tokens.; Execute one predictor forward with one visual and one blind prediction per spatial target.; Initialize AdaLN modulation weights at standard deviation 0.001 and its residual gate at 1.0.; Sum separately normalized visual-route and blind-route prediction losses.
- Launch code provenance:
  - `pretrain-cls-packed-adaln-hard-blind-smoke-seed0`: parent=`da0bb15823659ea3b1ff02a79277452b6aab40cc` (`codex/research/cls-adaln-hard-blind-v2`), mjepa=`d17ec9e937a61022b9bc6d8676082226bfda7f94` (`codex/research/cls-adaln-hard-blind-v2`), vit=`bf15705454975f04912538cdc790d399eea69e67` (`codex/research/cls-context-routing-v1`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/mjepa-cifar10/logs/research/cls-adaln-hard-blind-v2-smoke/summary.json`; external_detail=True
- Conclusion: The baseline smoke run completed; no candidates were configured for promotion.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-cls-packed-adaln-hard-blind-smoke-seed0`: attempt=1; status=completed; decision=baseline; started=2026-07-28T14:36:35.343506+00:00; finished=2026-07-28T14:39:04.593056+00:00; terminal_event=48cae450-9ce5-4b2b-a8bc-1ec258635dd5; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-adaln-hard-blind-v2-smoke/runs/pretrain-cls-packed-adaln-hard-blind-smoke-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/6b57965f); checkpoint=retained; metrics=peak_accuracy=0.220800, final_accuracy=0.220800, step_to_90=2812, step_to_95=2812, active_seconds_to_90=133.048, active_seconds_to_95=133.048, step_auc=0.220800, active_time_auc=0.220800, active_seconds_at_step_horizon=133.048, cls_path_latency_median_ms=2.638848, cls_path_latency_p90_ms=2.664448; error=none
<!-- autoresearch-operation:{"content_sha256":"acb2472ee1a363fac3a1bc5d6f6d54ea8f9fce54ee053ea7c3efd8f4a1e3e645","operation_id":"eaccf09ef270d230907f4762d3c0c797"} -->

<!-- study:cls-adaln-hard-blind-v2:phase:no-promotion -->
## cls-adaln-hard-blind-v2

- Question: Can a one-CLS, one-predictor-forward hard-blind AdaLN interface match the accepted independent four-partition baseline's accuracy or convergence while reducing predictor cost?
- Hypothesis: Packing full visual and blind target coverage into a hard-separated AdaLN predictor will recover accuracy lost by routed cross-attention; a blind-only low-rank adapter or one-layer token mixer will recover any remaining decoder-interface deficit without exposing student visual tokens to CLS optimization.
- Mechanisms and exact changes:
  - `single-cls-register-partitioned-independent`: Mechanism: Preserve one CLS plus seven registers, independently lift four disjoint CLS channel partitions, and use separate visual-context and CLS-context predictor forwards. Changes: not recorded.
  - `single-cls-packed-adaln-hard-blind`: Mechanism: Run visual query copies through ordinary cross-attention with null AdaLN conditioning and blind copies through the same predictor MLPs conditioned on one CLS token while exactly skipping blind cross-attention. Changes: Replace the separate four-partition CLS predictor replay with packed visual and blind target copies.; Initialize AdaLN modulation weights at standard deviation 0.001 and its residual gate at 1.0 rather than AdaLN-Zero.; Sum separately normalized visual and blind losses.
  - `single-cls-packed-adaln-hard-blind-adapter`: Mechanism: Preserve the shared hard-blind path and add one RMS-normalized low-rank residual adapter per predictor block only to blind queries. Changes: Add blind-only 384-to-96-to-384 residual adapters after the shared MLP blocks.; Preserve exact visual-token blindness, route coverage, AdaLN initialization, and one predictor forward.
  - `single-cls-packed-adaln-hard-blind-mixer`: Mechanism: Preserve the shared hard-blind path and apply one positional self-attention token-mixing block only to blind target queries before the shared output projection. Changes: Add one blind-only target-query transformer encoder block.; Preserve exact visual-token blindness, route coverage, AdaLN initialization, and one predictor forward.
- Launch code provenance:
  - `pretrain-single-cls-packed-adaln-hard-blind-adapter-seed0`: parent=`02e2b06c5f00c10099fd067259d5da3ffe8ec3f8` (`codex/research/cls-adaln-hard-blind-v2`), mjepa=`d17ec9e937a61022b9bc6d8676082226bfda7f94` (`codex/research/cls-adaln-hard-blind-v2`), vit=`bf15705454975f04912538cdc790d399eea69e67` (`codex/research/cls-context-routing-v1`)
  - `pretrain-single-cls-packed-adaln-hard-blind-mixer-seed0`: parent=`02e2b06c5f00c10099fd067259d5da3ffe8ec3f8` (`codex/research/cls-adaln-hard-blind-v2`), mjepa=`d17ec9e937a61022b9bc6d8676082226bfda7f94` (`codex/research/cls-adaln-hard-blind-v2`), vit=`bf15705454975f04912538cdc790d399eea69e67` (`codex/research/cls-context-routing-v1`)
  - `pretrain-single-cls-packed-adaln-hard-blind-seed0`: parent=`02e2b06c5f00c10099fd067259d5da3ffe8ec3f8` (`codex/research/cls-adaln-hard-blind-v2`), mjepa=`d17ec9e937a61022b9bc6d8676082226bfda7f94` (`codex/research/cls-adaln-hard-blind-v2`), vit=`bf15705454975f04912538cdc790d399eea69e67` (`codex/research/cls-context-routing-v1`)
  - `pretrain-single-cls-register-partitioned-independent-seed0`: parent=`02e2b06c5f00c10099fd067259d5da3ffe8ec3f8` (`codex/research/cls-adaln-hard-blind-v2`), mjepa=`d17ec9e937a61022b9bc6d8676082226bfda7f94` (`codex/research/cls-adaln-hard-blind-v2`), vit=`bf15705454975f04912538cdc790d399eea69e67` (`codex/research/cls-context-routing-v1`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/mjepa-cifar10/logs/research/cls-adaln-hard-blind-v2/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-single-cls-packed-adaln-hard-blind-adapter-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-28T17:44:50.555002+00:00; finished=2026-07-28T20:44:56.274664+00:00; terminal_event=bc388bf0-e5db-42d6-a8dd-816f7ff04b1b; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-adaln-hard-blind-v2/runs/pretrain-single-cls-packed-adaln-hard-blind-adapter-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/aa3604db); checkpoint=retained; metrics=peak_accuracy=0.798200, final_accuracy=0.797200, step_to_90=censored, step_to_95=censored, active_seconds_to_90=censored, active_seconds_to_95=censored, step_auc=0.718728, active_time_auc=0.717628, active_seconds_at_step_horizon=10786.345, cls_path_latency_median_ms=28.273664, cls_path_latency_p90_ms=29.798401; error=none
- `pretrain-single-cls-packed-adaln-hard-blind-mixer-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-28T17:52:08.106346+00:00; finished=2026-07-28T20:58:46.930892+00:00; terminal_event=7dd5f5fd-ab7c-4d40-b0f9-defc71ccff0b; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-adaln-hard-blind-v2/runs/pretrain-single-cls-packed-adaln-hard-blind-mixer-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/519aa786); checkpoint=retained; metrics=peak_accuracy=0.804600, final_accuracy=0.797800, step_to_90=censored, step_to_95=censored, active_seconds_to_90=censored, active_seconds_to_95=censored, step_auc=0.728073, active_time_auc=0.723798, active_seconds_at_step_horizon=11168.953, cls_path_latency_median_ms=31.689728, cls_path_latency_p90_ms=32.854015; error=none
- `pretrain-single-cls-packed-adaln-hard-blind-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-28T14:43:52.632183+00:00; finished=2026-07-28T17:41:59.029695+00:00; terminal_event=7517901a-73da-4730-a821-eaed1f3525bd; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-adaln-hard-blind-v2/runs/pretrain-single-cls-packed-adaln-hard-blind-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/f0c83c79); checkpoint=retained; metrics=peak_accuracy=0.789000, final_accuracy=0.786000, step_to_90=censored, step_to_95=censored, active_seconds_to_90=censored, active_seconds_to_95=censored, step_auc=0.723185, active_time_auc=0.722919, active_seconds_at_step_horizon=10667.464, cls_path_latency_median_ms=27.139584, cls_path_latency_p90_ms=28.783615; error=none
- `pretrain-single-cls-register-partitioned-independent-seed0`: attempt=1; status=completed; decision=baseline; started=2026-07-28T14:43:52.565708+00:00; finished=2026-07-28T17:50:22.965504+00:00; terminal_event=a1059d75-6547-4aca-af2c-a645c3606aa1; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-adaln-hard-blind-v2/runs/pretrain-single-cls-register-partitioned-independent-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/994d9d19); checkpoint=retained; metrics=peak_accuracy=0.898800, final_accuracy=0.898200, step_to_90=6090, step_to_95=7830, active_seconds_to_90=3905.239, active_seconds_to_95=5019.054, step_auc=0.794415, active_time_auc=0.789581, active_seconds_at_step_horizon=11149.680, cls_path_latency_median_ms=31.489536, cls_path_latency_p90_ms=32.279552; error=none
<!-- autoresearch-operation:{"content_sha256":"6ac799610b406294678c15b93739ceedd8741f1c6bbe233ab04c0b040868bd5a","operation_id":"f7d210f601b5f84947e063794aaaaa40"} -->

<!-- study:cls-teacher-global-v2-smoke:phase:no-promotion -->
## cls-teacher-global-v2-smoke

- Question: Can a centered normalized EMA-attention teacher-global target train one CLS token without leaking teacher or student visual features into its direct optimization path?
- Hypothesis: The one-epoch smoke run will give gradients to the student CLS and online attention pooler, keep the teacher backbone and target pooler stopped, update the target pooler by EMA, emit finite direct and visible-pool losses plus noncollapsed target diagnostics, checkpoint, recover, summarize, and notify.
- Mechanisms and exact changes:
  - `cls-global-ema-attention-smoke`: Mechanism: Center and normalize a one-query EMA attention pool of all teacher visual tokens, regress both the student CLS and an online attention pool of visible student tokens to that stopped target, and retain packed hard-blind AdaLN patch prediction. Changes: Preserve one backbone CLS token plus seven register tokens and one patch-predictor forward.; Add direct CLS and visible-pool squared-L2 losses at weight 0.1 each.; Update the target attention pooler with the same EMA momentum as the backbone teacher.
- Launch code provenance:
  - `pretrain-cls-global-ema-attention-smoke-seed0`: parent=`c7fd7da6532a208e3afdeadb46f15255aa40c0b5` (`codex/research/cls-teacher-global-v2`), mjepa=`d17ec9e937a61022b9bc6d8676082226bfda7f94` (`codex/research/cls-adaln-hard-blind-v2`), vit=`bf15705454975f04912538cdc790d399eea69e67` (`codex/research/cls-context-routing-v1`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/mjepa-cifar10/logs/research/cls-teacher-global-v2-smoke/summary.json`; external_detail=True
- Conclusion: The baseline smoke run completed; no candidates were configured for promotion.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-cls-global-ema-attention-smoke-seed0`: attempt=1; status=completed; decision=baseline; started=2026-07-28T21:24:13.457745+00:00; finished=2026-07-28T21:27:44.058521+00:00; terminal_event=5d86fc9d-2679-4d08-a955-bc554e601eb8; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-teacher-global-v2-smoke/runs/pretrain-cls-global-ema-attention-smoke-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/5421bf8f); checkpoint=retained; metrics=peak_accuracy=0.198000, final_accuracy=0.198000, step_to_90=2812, step_to_95=2812, active_seconds_to_90=152.399, active_seconds_to_95=152.399, step_auc=0.198000, active_time_auc=0.198000, active_seconds_at_step_horizon=152.399, cls_path_latency_median_ms=2.617856, cls_path_latency_p90_ms=2.647040; error=none
- Mechanical interpretation: Training, checkpointing, EMA updates, online-pooler gradients, lifecycle delivery, and both information boundaries were valid, but the learned target collapsed across samples. The final target channel standard deviation was `0.000237`, the CLS shuffle gap was `0.000028`, and a 128-sample checkpoint audit measured mean pairwise target cosine `1.000000`. The online and target poolers differed by total parameter L2 distance `0.257141`, so failure was not caused by a missing optimizer or EMA update.
- Counterfactual audit: Centered normalized fixed-mean targets from the same teacher features retained channel standard deviation `0.088919` and mean pairwise cosine `0.715758`. The scientific study was not launched. The follow-up will constrain learned attention to produce a convex weighted mean of raw teacher visual tokens, removing the learned value/output transform that created a sample-independent target.
<!-- autoresearch-operation:{"content_sha256":"35e7026e29037d198e8be619b889ba66c460bf092fee647bb94f35711f5a2330","operation_id":"8213ee2391b9393cf22c5b5be3d7b1bd"} -->

<!-- study:cls-teacher-global-v2-convex-smoke:phase:no-promotion -->
## cls-teacher-global-v2-convex-smoke

- Question: Does convex attention-weight pooling prevent the sample-independent collapse of the centered normalized EMA teacher-global target while preserving one CLS token and one patch-predictor forward?
- Hypothesis: Replacing learned value and output projections with learned query/key weights applied directly to raw visual tokens will raise final target channel standard deviation from 0.000237 to at least 0.005, reduce mean pairwise target cosine below 0.99, retain positive CLS and patch shuffle gaps, update every online pooler parameter and its EMA target, checkpoint, recover, summarize, and notify.
- Mechanisms and exact changes:
  - `cls-global-ema-attention-convex-smoke`: Mechanism: Center and normalize a convex attention-weighted mean of all teacher visual tokens, regress both the student CLS and a convex online pool of visible student tokens to that stopped target, and retain packed hard-blind AdaLN patch prediction. Changes: Preserve one backbone CLS token plus seven register tokens and one patch-predictor forward.; Learn one query, one key projection, and per-head QK normalization without learned value or output projections.; Average per-head softmax weights and apply them directly to raw visual tokens.; Add direct CLS and visible-pool squared-L2 losses at weight 0.1 each.; Update the target weight pooler with the same EMA momentum as the backbone teacher.
- Launch code provenance:
  - `pretrain-cls-global-ema-attention-convex-smoke-seed0`: parent=`35758fc8adf2ce75fd4d6adf772d4743a818b5e0` (`codex/research/cls-teacher-global-v2`), mjepa=`d17ec9e937a61022b9bc6d8676082226bfda7f94` (`codex/research/cls-adaln-hard-blind-v2`), vit=`bf15705454975f04912538cdc790d399eea69e67` (`codex/research/cls-context-routing-v1`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/mjepa-cifar10/logs/research/cls-teacher-global-v2-convex-smoke/summary.json`; external_detail=True
- Conclusion: The baseline smoke run completed; no candidates were configured for promotion.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-cls-global-ema-attention-convex-smoke-seed0`: attempt=1; status=completed; decision=baseline; started=2026-07-28T21:37:46.041963+00:00; finished=2026-07-28T21:41:58.480914+00:00; terminal_event=aa173043-6a92-4db6-b63f-ce23bd1c0222; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-teacher-global-v2-convex-smoke/runs/pretrain-cls-global-ema-attention-convex-smoke-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/d2a65c16); checkpoint=retained; metrics=peak_accuracy=0.211600, final_accuracy=0.211600, step_to_90=2812, step_to_95=2812, active_seconds_to_90=135.614, active_seconds_to_95=135.614, step_auc=0.211600, active_time_auc=0.211600, active_seconds_at_step_horizon=135.614, cls_path_latency_median_ms=2.673664, cls_path_latency_p90_ms=2.707456; error=none
- Mechanical interpretation: The convex repair passed every preregistered smoke gate. The final target channel standard deviation was `0.065640`, mean pairwise target cosine was `0.840899`, the CLS true-versus-shuffled loss gap was `+0.240344`, and the hard-blind patch gap was `+0.488445`. These values preserve sample diversity and show that both prediction paths depend on their intended representations.
- Pooler audit: All six trainable online-pooler tensors moved relative to their EMA targets. The final normalized attention entropy was `0.685961`, maximum token weight was `0.299075`, and the direct convex weights remained nonnegative and unit-sum by construction and test. The preregistered four-run `cls-teacher-global-v2` scientific screen is approved to launch.
<!-- autoresearch-operation:{"content_sha256":"3cae77340e823ee552d137d2e83dffbb118dbd0f867e94871b885f00dbd45b91","operation_id":"3c2e9946b1f7bbc501fc035c3cb313ad"} -->

<!-- study:cls-teacher-global-v2:phase:no-promotion -->
## cls-teacher-global-v2

- Question: Can a centered normalized full-teacher target make one hard-blind CLS token match the accepted independent four-partition predictor while preserving one backbone CLS token and one predictor forward?
- Hypothesis: Removing raw target norm and common-mode information will avoid the representation shrinkage seen with direct raw-mean MSE. Fixed-mean or learned EMA-attention pooling will improve seed-0 peak validation accuracy by at least 0.05 over a fresh packed hard-blind control; a qualifying candidate will trail a fresh independent-partition baseline by no more than 0.005 while reducing common-step active time and isolated CLS-path latency by at least 5 percent.
- Mechanisms and exact changes:
  - `single-cls-register-partitioned-independent`: Mechanism: Preserve one CLS plus seven registers, independently lift four disjoint CLS channel partitions, and use separate visual-context and CLS-context predictor forwards. Changes: not recorded.
  - `single-cls-packed-adaln-hard-blind-control`: Mechanism: Use packed visual and hard-blind CLS-conditioned target copies without any teacher-global objective. Changes: Preserve one CLS plus seven registers and one predictor forward.; Add no teacher-global target or pooling module.
  - `cls-global-centered-mean`: Mechanism: Regress the centered normalized student CLS and visible-token mean to the stopped centered normalized mean of all full-image teacher visual tokens. Changes: Preserve the packed hard-blind architecture and patch losses.; Add direct CLS and visible-pool squared-L2 losses at weight 0.1 each.; Add no trainable pooling parameters.
  - `cls-global-centered-ema-attention`: Mechanism: Regress the centered normalized student CLS and an online attention-weighted mean of visible student tokens to a stopped centered normalized EMA attention-weighted mean of every full-image teacher visual token. Changes: Preserve the packed hard-blind architecture and patch losses.; Add direct CLS and visible-pool squared-L2 losses at weight 0.1 each.; Learn only multi-head query/key attention weights, apply their head average directly to raw visual tokens, and update the target copy with the backbone teacher momentum.
- Launch code provenance:
  - `pretrain-cls-global-centered-ema-attention-seed0`: parent=`8e980b01e53247c900db3528fd6d4732d616e2fc` (`codex/research/cls-teacher-global-v2`), mjepa=`d17ec9e937a61022b9bc6d8676082226bfda7f94` (`codex/research/cls-adaln-hard-blind-v2`), vit=`bf15705454975f04912538cdc790d399eea69e67` (`codex/research/cls-context-routing-v1`)
  - `pretrain-cls-global-centered-mean-seed0`: parent=`e60300ebbce5ae75a9314927225f35e8e60a78cb` (`codex/research/cls-teacher-global-v2`), mjepa=`d17ec9e937a61022b9bc6d8676082226bfda7f94` (`codex/research/cls-adaln-hard-blind-v2`), vit=`bf15705454975f04912538cdc790d399eea69e67` (`codex/research/cls-context-routing-v1`)
  - `pretrain-single-cls-packed-adaln-hard-blind-control-seed0`: parent=`e60300ebbce5ae75a9314927225f35e8e60a78cb` (`codex/research/cls-teacher-global-v2`), mjepa=`d17ec9e937a61022b9bc6d8676082226bfda7f94` (`codex/research/cls-adaln-hard-blind-v2`), vit=`bf15705454975f04912538cdc790d399eea69e67` (`codex/research/cls-context-routing-v1`)
  - `pretrain-single-cls-register-partitioned-independent-seed0`: parent=`e60300ebbce5ae75a9314927225f35e8e60a78cb` (`codex/research/cls-teacher-global-v2`), mjepa=`d17ec9e937a61022b9bc6d8676082226bfda7f94` (`codex/research/cls-adaln-hard-blind-v2`), vit=`bf15705454975f04912538cdc790d399eea69e67` (`codex/research/cls-context-routing-v1`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/mjepa-cifar10/logs/research/cls-teacher-global-v2/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-cls-global-centered-ema-attention-seed0`: attempt=2; status=completed; decision=rejected; started=2026-07-29T00:58:42.405080+00:00; finished=2026-07-29T04:02:34.296266+00:00; terminal_event=982aa343-3b00-4e07-9553-7939ca39a423; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-teacher-global-v2/runs/pretrain-cls-global-centered-ema-attention-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/ce3e90a2); checkpoint=retained; metrics=peak_accuracy=0.753200, final_accuracy=0.753200, step_to_90=censored, step_to_95=censored, active_seconds_to_90=censored, active_seconds_to_95=censored, step_auc=0.627650, active_time_auc=0.623481, active_seconds_at_step_horizon=11013.451, cls_path_latency_median_ms=27.815424, cls_path_latency_p90_ms=29.106176; error=none
- `pretrain-cls-global-centered-mean-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-29T00:43:52.878867+00:00; finished=2026-07-29T03:42:56.918261+00:00; terminal_event=f945b87b-bf98-404b-b081-b94084aeef2a; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-teacher-global-v2/runs/pretrain-cls-global-centered-mean-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/ad143833); checkpoint=retained; metrics=peak_accuracy=0.749600, final_accuracy=0.749600, step_to_90=censored, step_to_95=censored, active_seconds_to_90=censored, active_seconds_to_95=censored, step_auc=0.609355, active_time_auc=0.608318, active_seconds_at_step_horizon=10725.078, cls_path_latency_median_ms=27.402752, cls_path_latency_p90_ms=28.691456; error=none
- `pretrain-single-cls-packed-adaln-hard-blind-control-seed0`: attempt=1; status=completed; decision=rejected; started=2026-07-28T21:45:21.253099+00:00; finished=2026-07-29T00:43:24.197328+00:00; terminal_event=b67ab5be-a7e9-4ab4-854d-e8341f0fd9e0; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-teacher-global-v2/runs/pretrain-single-cls-packed-adaln-hard-blind-control-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/a86d6def); checkpoint=retained; metrics=peak_accuracy=0.789000, final_accuracy=0.786000, step_to_90=censored, step_to_95=censored, active_seconds_to_90=censored, active_seconds_to_95=censored, step_auc=0.723185, active_time_auc=0.723019, active_seconds_at_step_horizon=10664.064, cls_path_latency_median_ms=27.000833, cls_path_latency_p90_ms=28.887039; error=none
- `pretrain-single-cls-register-partitioned-independent-seed0`: attempt=1; status=completed; decision=baseline; started=2026-07-28T21:45:21.177663+00:00; finished=2026-07-29T00:52:03.183807+00:00; terminal_event=fd58a496-24da-4378-ba07-5bb82be30ed6; artifacts=`/home/tidal/Documents/mjepa-cifar10/logs/research/cls-teacher-global-v2/runs/pretrain-single-cls-register-partitioned-independent-seed0`; W&B=[run](https://wandb.ai/tidalpaladin/mjepa-cifar10/runs/c03c5a38); checkpoint=retained; metrics=peak_accuracy=0.898800, final_accuracy=0.898200, step_to_90=6090, step_to_95=7830, active_seconds_to_90=3914.960, active_seconds_to_95=5032.607, step_auc=0.794415, active_time_auc=0.789285, active_seconds_at_step_horizon=11180.176, cls_path_latency_median_ms=31.500800, cls_path_latency_p90_ms=32.129089; error=none
- Gate interpretation: Both teacher-global candidates passed the one-CLS, seven-register, one-forward, stopped-target, target-diversity, and positive-shuffle mechanical gates. Neither passed the required `+0.05` peak-accuracy gain over the `0.7890` hard-blind control: fixed mean reached `0.7496` (`-0.0394`) and convex EMA attention reached `0.7532` (`-0.0358`). They also missed the baseline quality floor by `0.1492` and `0.1456`, respectively. Fixed mean improved common-step active time by only `4.07%` and convex attention by `1.49%`, below the `5%` cost gate, although their isolated median latency gains were `13.01%` and `11.70%`.
- Mechanism interpretation: The objectives successfully forced sample identity through the blinded CLS path, but the resulting information was not useful enough for the online classifier. Final target standard deviations were `0.015653` and `0.015159`, pairwise target cosines were `0.034937` and `0.022283`, and CLS shuffle gaps were `+1.727306` and `+1.718045` for mean and convex pooling. At the same time, final visual-only loss rose from `0.080432` in the hard-blind control to `0.268799` and `0.228470`, while true hard-blind patch loss rose from `0.092011` to `0.293578` and `0.250083`. This indicates objective interference with the shared backbone and patch-prediction task rather than target collapse or information-boundary leakage.
- Pooler interpretation: Convex EMA attention produced only a `+0.0036` peak-accuracy gain over fixed mean while costing more active time and latency. Its final normalized attention entropy was `0.850361` and maximum token weight was `0.067447`, so it remained broadly distributed rather than isolating a small set of globally useful patches. The learned weighting did not change the scientific conclusion.
- Recovery note: The convex run's first managed attempt stopped before W&B initialization or any optimizer step because its config-derived tag exceeded W&B's 64-character limit. The bounded-tag repair and immutable-authority retry repair were regression-tested and pushed before attempt 2 reused the same W&B ID and original wake context. This infrastructure-only retry did not alter the scientific configuration.
- Decision: Reject centered normalized full-teacher pooling as the next route for closing the independent-partition gap at the tested weights and interfaces. Do not launch confirmation or supervised evaluation. Retain all four checkpoints and the archived failed-attempt artifacts.

<!-- autoresearch-operation:{"operation_id":"cls-token-line-closeout-default-adoption-v1"} -->
## 2026-07-29 closeout: adopt four independent CLS partitions

- Scope: close the CLS-token experiment line and select the repository default. This is an engineering adoption decision authorized by the user, not a retrospective claim that the candidate passed the preregistered strict four-CLS promotion gate.
- Selected architecture: one backbone CLS token, seven register tokens, `partitioned_independent_cross_attention`, and four 96-to-384 independent lifts from disjoint CLS channel partitions. The visual-context and blinded CLS-context predictor passes remain separate.
- Selection evidence:

  | Design | Peak accuracy | Step to 95% target | Step AUC | Active-time AUC | Decision |
  |---|---:|---:|---:|---:|---|
  | Four backbone CLS tokens, fixed reference | 0.910000 | 7,830 | 0.801230 | 0.796583 | Historical reference |
  | Two independent partitions | 0.896200 | 11,745 | 0.781475 | 0.780721 | Reject |
  | Four independent partitions | 0.898000 | 10,005 | 0.787907 | 0.787593 | Adopt as default |
  | Eight independent partitions | 0.842600 | censored | 0.734497 | 0.734240 | Reject |

- Robustness evidence: fresh four-partition controls in the routing, hard-blind AdaLN, and teacher-global follow-ups reached `0.898800` peak and `0.898200` final accuracy. Their step-to-95 value was `7,830`; common-step active time ranged from `11,143.876` to `11,180.176` seconds. These repeated seed-0 controls support the practical stability of the selected design but do not replace paired multi-seed confirmation.
- Rationale: four partitions preserve most of the four-CLS quality while simplifying the backbone to the standard single-CLS layout. Two partitions retained endpoint quality but converged more slowly, and eight partitions over-fragmented the embedding. Every tested one-forward routed or AdaLN alternative lost substantially more accuracy.
- Configuration migration: `config/pretrain/vit-small.yaml` and `config/finetune/vit-small.yaml` now select the one-CLS, seven-register layout. Completed studies retain the former defaults through explicit `vit-small-four-cls-legacy.yaml` configs.
- Limitations: all architecture selection evidence is seed 0, the selected design did not pass the original strict equivalence thresholds, and no new supervised or official-test evaluation was run for this closeout.
- Retention: preserve all previously retained checkpoints and backbones. No artifact deletion is authorized by this closeout.

<!-- autoresearch-operation:{"operation_id":"ijepa-token-specialization-default-adoption-v1"} -->
## 2026-08-08 closeout: adopt token-specialized encoder paths

- Scope: make token-specialized global and visual pathways the production default. This is a user-authorized engineering decision, not a retrospective claim that the seed-0 screen passed its preregistered mechanism-support gate.
- Selected architecture: retain one CLS token, seven register tokens, and four independent CLS predictor partitions. Add separate global/visual pre-attention and pre-MLP normalization plus LayerScale in every encoder block, and separate QKV projections in the first four blocks.
- Selection evidence:

  | Design | Peak accuracy | Final accuracy | Step to 95% target | CLS-patch alignment | Patch-mean centroid accuracy | Common-step active time |
  |---|---:|---:|---:|---:|---:|---:|
  | Shared global/visual paths | 0.898800 | 0.898200 | 7,830 | 0.562338 | 0.841400 | 11,176.521 s |
  | Token-specialized paths | 0.902000 | 0.901200 | 9,570 | -0.002497 | 0.847600 | 12,495.243 s |

- Rationale: specialization raised peak accuracy by 0.0032 and final accuracy by 0.0030 while reducing CLS-patch alignment by 0.5648 and within-image patch cosine by 0.0993. It preserved the model input/output contract and increased final patch-mean centroid accuracy by 0.0062.
- Tradeoffs: the candidate added 1,797,120 backbone parameters, increased common-step active time by 11.80%, and reached the 95% convergence target 1,740 steps later. Its final patch-mean gain missed the preregistered 0.01 threshold, so the mechanism-support gate did not pass.
- Configuration migration: `config/pretrain/vit-small.yaml`, `config/finetune/vit-small.yaml`, and `config/pretrain/smoke.yaml` enable token specialization. Explicit `vit-small-shared-path-legacy.yaml` configs preserve shared-path checkpoint compatibility.
- Evidence: `research/diagnostics/ijepa-token-specialization-v1-result-v1.json` records the fixed 45,000/5,000 split, exact provenance, W&B runs, convergence curves, layerwise diagnostics, compute, and retained artifacts.
- Limitations: the comparison is paired seed 0 only. It did not include multi-seed confirmation, supervised fine-tuning, the official CIFAR-10 test set, detection, segmentation, or correspondence evaluation.
<!-- autoresearch-operation:{"content_sha256":"394da10b2c05169a16fc396b5041911a10e8b97199c33cfcef769d768753e3e9","operation_id":"rotary-context-v1-header"} -->

## rotary-context-v1 — CIFAR-10 cumulative ablation

Run corrected axial ViT-S/4, then add Compass, Dual PatchNorm and adaptive context in sequence.
Each variant uses seed 0 for 400 epochs with identical augmentation and optimizer settings on the
stratified 45,000/5,000 split. The detached teacher probe uses validation data for scoring. Keep
the official test set sealed. A one-epoch mechanical smoke test exercises the cumulative configuration.
Compare adjacent stages and the baseline on peak and final accuracy, time and steps to 90% and 95%
of baseline peak, common-horizon AUC, throughput and peak allocation. Test whether compression saves
visual tokens with at most 0.005 peak accuracy loss against Dual. Sum observed counts over all training
intervals before computing the reduction. Record merged examples. This screen cannot estimate seed variance.

The study YAML records the tandem SHAs, configs and thresholds. The lockfile pins dependencies.
Each job records the parent SHA and data provenance. Use physical GPUs 1 and 2 at 250 W each,
at most two jobs and 24 hours per job, with the managed storage margin. Previous ViT-S/4 studies took
about three hours per trial, so use lifecycle notifications. Retain all checkpoints. Track metrics,
configs and provenance in tidalpaladin/mjepa-cifar10 on W&B with the study ID as group. Keep local
artifacts under logs/research/rotary-context-v1 and logs/research/rotary-context-v1-smoke.
<!-- autoresearch-operation:{"content_sha256":"6ad30327871737da43c32f33a0d5e665ad8ee27e9b170c67683d0b3bcb11f471","operation_id":"1d2f467edd2dbe7c53370b270cd9592c"} -->

<!-- study:rotary-context-v1:phase:screened -->
## rotary-context-v1

- Question: How do Compass, Dual PatchNorm and adaptive context change ViT-S/4 online accuracy, convergence and compute when added in order?
- Hypothesis: All stages produce valid probe measurements. Adaptive merging reduces student visual tokens and preserves peak accuracy within 0.005 of the preceding stage.
- Mechanisms and exact changes:
  - `axial`: Mechanism: Use corrected axial coordinates and the original patch stem. Changes: not recorded.
  - `compass`: Mechanism: Learn Compass rotations in both encoder and predictor. Changes: Learn Compass rotations in both encoder and predictor.
  - `dual`: Mechanism: Keep Compass and add LayerNorm before and after disjoint patch projection. Changes: Keep Compass and add LayerNorm before and after disjoint patch projection.
  - `adaptive`: Mechanism: Keep Compass and Dual PatchNorm and enable the unchanged 0.25 adaptive context budget. Changes: Keep Compass and Dual PatchNorm and enable the unchanged 0.25 adaptive context budget.
- Launch code provenance:
  - `pretrain-adaptive-seed0`: parent=`e1885e8de7a1d822f7cc99173eead406bcd41dac` (`codex/research/rotary-context-v1`), mjepa=`da3a90b54503ae00ea20e2d3146ba20c6a8de046` (`codex/research/rotary-context-v1`), vit=`3d8ddde8f8d700e3191c4853fa384ad599fccad8` (`codex/research/rotary-context-v1`)
  - `pretrain-axial-seed0`: parent=`e1885e8de7a1d822f7cc99173eead406bcd41dac` (`codex/research/rotary-context-v1`), mjepa=`da3a90b54503ae00ea20e2d3146ba20c6a8de046` (`codex/research/rotary-context-v1`), vit=`3d8ddde8f8d700e3191c4853fa384ad599fccad8` (`codex/research/rotary-context-v1`)
  - `pretrain-compass-seed0`: parent=`e1885e8de7a1d822f7cc99173eead406bcd41dac` (`codex/research/rotary-context-v1`), mjepa=`da3a90b54503ae00ea20e2d3146ba20c6a8de046` (`codex/research/rotary-context-v1`), vit=`3d8ddde8f8d700e3191c4853fa384ad599fccad8` (`codex/research/rotary-context-v1`)
  - `pretrain-dual-seed0`: parent=`e1885e8de7a1d822f7cc99173eead406bcd41dac` (`codex/research/rotary-context-v1`), mjepa=`da3a90b54503ae00ea20e2d3146ba20c6a8de046` (`codex/research/rotary-context-v1`), vit=`3d8ddde8f8d700e3191c4853fa384ad599fccad8` (`codex/research/rotary-context-v1`)
- Phase: screened
- Winner: compass
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-rotary-study/mjepa-cifar10/logs/research/rotary-context-v1/summary.json`; external_detail=True
- Conclusion: compass qualified at seed 0. No replication or supervised evaluation was scheduled.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-adaptive-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-22T11:45:59.034140+00:00; finished=2026-12-22T15:13:13.279241+00:00; terminal_event=18bc8ad4-d1d3-444f-a4a4-1ad53d873cb6; artifacts=`/home/tidal/Documents/cifar-rotary-study/mjepa-cifar10/logs/research/rotary-context-v1/runs/pretrain-adaptive-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/5793a714); checkpoint=retained; metrics=peak_accuracy=0.886800, final_accuracy=0.886800, step_to_90=11310, step_to_95=14355, active_seconds_to_90=8081.887, active_seconds_to_95=10245.262, step_auc=0.747862, active_time_auc=0.733544, active_seconds_at_step_horizon=12413.155, cls_path_latency_median_ms=33.995264, cls_path_latency_p90_ms=34.695168; error=none
- `pretrain-axial-seed0`: attempt=1; status=completed; decision=baseline; started=2026-12-22T00:05:30.599608+00:00; finished=2026-12-22T03:14:03.618402+00:00; terminal_event=e1365043-530d-4d15-8da7-29b298159c5f; artifacts=`/home/tidal/Documents/cifar-rotary-study/mjepa-cifar10/logs/research/rotary-context-v1/runs/pretrain-axial-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/62e4e6ae); checkpoint=retained; metrics=peak_accuracy=0.903000, final_accuracy=0.903000, step_to_90=7830, step_to_95=10440, active_seconds_to_90=5111.195, active_seconds_to_95=6786.477, step_auc=0.779245, active_time_auc=0.776851, active_seconds_at_step_horizon=11289.231, cls_path_latency_median_ms=31.234048, cls_path_latency_p90_ms=32.221119; error=none
- `pretrain-compass-seed0`: attempt=1; status=completed; decision=promoted; started=2026-12-22T00:05:30.610320+00:00; finished=2026-12-22T03:35:03.833871+00:00; terminal_event=70477bb0-56f0-46a5-85d3-fec0084785bd; artifacts=`/home/tidal/Documents/cifar-rotary-study/mjepa-cifar10/logs/research/rotary-context-v1/runs/pretrain-compass-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/1669d7c2); checkpoint=retained; metrics=peak_accuracy=0.921600, final_accuracy=0.919400, step_to_90=6525, step_to_95=8700, active_seconds_to_90=4737.344, active_seconds_to_95=6300.364, step_auc=0.802238, active_time_auc=0.787821, active_seconds_at_step_horizon=12552.522, cls_path_latency_median_ms=34.021887, cls_path_latency_p90_ms=34.957314; error=none
- `pretrain-dual-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-22T11:45:59.024603+00:00; finished=2026-12-22T15:16:42.989913+00:00; terminal_event=b3778fe1-3637-4e9f-b153-fb6f8fb7d3a0; artifacts=`/home/tidal/Documents/cifar-rotary-study/mjepa-cifar10/logs/research/rotary-context-v1/runs/pretrain-dual-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/00c03955); checkpoint=retained; metrics=peak_accuracy=0.856000, final_accuracy=0.853800, step_to_90=11310, step_to_95=censored, active_seconds_to_90=8219.093, active_seconds_to_95=censored, step_auc=0.737475, active_time_auc=0.722999, active_seconds_at_step_horizon=12623.451, cls_path_latency_median_ms=34.523136, cls_path_latency_p90_ms=35.491810; error=none
<!-- autoresearch-operation:{"content_sha256":"9894fd23a0bee50b0f1fd649a723d880bf9b4287675f0b1eadc321ed6bcf44a9","operation_id":"rotary-context-v1-results-interpretation-seed0"} -->

### Rotary context results for seed 0

Each row adds one change to the previous row. Accuracy is the online probe result on the same 5,000 validation images. The 85% column gives the first observed epoch at or above 85% accuracy. Validation ran every 10 epochs.

| Model | Peak | Final | 85% | Images per active second | Peak allocated GiB | Student visual tokens saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Axial baseline | 90.30% | 90.30% | 230 | 1,578 | 9.45 | 0% |
| + Compass | 92.16% | 91.94% | 180 | 1,419 | 11.30 | 0% |
| + Dual PatchNorm | 85.60% | 85.38% | 370 | 1,411 | 11.38 | 0% |
| + Adaptive context | 88.68% | 88.68% | 310 | 1,435 | 11.40 | 4.71% |

Compass gave the highest accuracy. Dual PatchNorm reduced final accuracy by 6.56 percentage points. Adaptive context recovered 3.30 points and encoded 543,280,128 of 570,163,200 visible student tokens. Counts exclude prefix tokens and validation. The throughput difference between the last two runs was 1.7% on different GPUs. This single seed cannot establish a repeatable speedup.

The first pair completed before the second pair started. A failed wake left both GPUs idle for about eight hours between pairs. All four runs completed on the first attempt. All checkpoints remain local. A future comparison could test whether adaptive context preserves Compass accuracy within 0.5 percentage points when Dual PatchNorm is disabled.
<!-- autoresearch-operation:{"content_sha256":"ced3b3e07eff2c4b0a86ecf17443af66c0fdf43ae01f795536c972af4c9ca724","operation_id":"compass-kernels-v1-header"} -->

## compass-kernels-v1 — optimized Compass and adaptive context

Compare the original seed-0 Compass run (rotary-context-v1, W&B 1669d7c2, GPU 2,
metrics SHA-256 4a7a14a1fc440f77cebf0e9bd6b715cbddcaabdba148af76670dd4a6565fa489) with the same config on optimized ViT c7be12d3d0415a4cd43d4b7c9a81114fe52740eb.
Require lower active time at equal steps and at most 0.5 percentage points of peak probe loss.
Compare a second fresh run enabling only adaptive context against optimized Compass. Require fewer
actual student visual tokens with the same loss limit. Sum visible, encoded and merged counts.
Report peak and final accuracy, common-horizon AUC, target times and steps, throughput and memory.

Use the same 400 epochs, seed 0, 45,000/5,000 stratified split and online probe. No Dual PatchNorm,
confirmation or official test. Run one mechanical adaptive epoch first. Limit jobs to GPUs 1 and 2 at
250 W and 24 hours each. Retain all checkpoints. The study YAML defines configs, locks, thresholds
and online W&B manifests for tidalpaladin/mjepa-cifar10. Preserve artifacts under logs/research/compass-kernels-v1
and its -smoke sibling. Use the study event controller for lifecycle notifications. CircleCI is skipped
on provisional research commits on codex/research/compass-kernels-v1 after local validation.
<!-- autoresearch-operation:{"content_sha256":"5c085253503637d7c36589f9acff5c922e522b666ac25bfb7c5e9643541b37df","operation_id":"b213114c4f275dff1386fa2f508de3ff"} -->

<!-- study:compass-kernels-v1:phase:no-promotion -->
## compass-kernels-v1

- Question: Does optimized Compass preserve accuracy and train faster than the prior Compass run? What does adaptive context add?
- Hypothesis: Optimized Compass reduces active time with at most 0.005 peak accuracy loss. Adaptive context saves tokens within the same accuracy margin versus optimized Compass.
- Mechanisms and exact changes:
  - `compass`: Mechanism: Use the optimized Compass, MLP and stochastic depth kernels with the original Compass config. Changes: not recorded.
  - `adaptive`: Mechanism: Merge fully visible context groups with the unchanged 0.25 budget. Changes: Enable adaptive context only.
- Launch code provenance:
  - `pretrain-adaptive-seed0`: parent=`f016eb622b1a44fb1217e37482e8da43e2374284` (`codex/research/compass-kernels-v1`), mjepa=`da3a90b54503ae00ea20e2d3146ba20c6a8de046` (`codex/research/rotary-context-v1`), vit=`c7be12d3d0415a4cd43d4b7c9a81114fe52740eb` (`codex/research/compass-kernels-v1`)
  - `pretrain-compass-seed0`: parent=`f016eb622b1a44fb1217e37482e8da43e2374284` (`codex/research/compass-kernels-v1`), mjepa=`da3a90b54503ae00ea20e2d3146ba20c6a8de046` (`codex/research/rotary-context-v1`), vit=`c7be12d3d0415a4cd43d4b7c9a81114fe52740eb` (`codex/research/compass-kernels-v1`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-rotary-study/mjepa-cifar10/logs/research/compass-kernels-v1/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-adaptive-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-22T17:12:28.475859+00:00; finished=2026-12-22T20:13:02.178178+00:00; terminal_event=0deed871-2467-4889-9860-566f4a206eb1; artifacts=`/home/tidal/Documents/cifar-rotary-study/mjepa-cifar10/logs/research/compass-kernels-v1/runs/pretrain-adaptive-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/f5473cd8); checkpoint=retained; metrics=peak_accuracy=0.907800, final_accuracy=0.907800, step_to_90=8265, step_to_95=12615, active_seconds_to_90=5169.844, active_seconds_to_95=7856.283, step_auc=0.775920, active_time_auc=0.766298, active_seconds_at_step_horizon=10812.184, cls_path_latency_median_ms=34.687489, cls_path_latency_p90_ms=35.486721; error=none
- `pretrain-compass-seed0`: attempt=1; status=completed; decision=baseline; started=2026-12-22T17:12:26.761668+00:00; finished=2026-12-22T20:02:21.116271+00:00; terminal_event=38de6a2a-2df5-4fcf-b224-a5aaaafa7170; artifacts=`/home/tidal/Documents/cifar-rotary-study/mjepa-cifar10/logs/research/compass-kernels-v1/runs/pretrain-compass-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/6233ed1e); checkpoint=retained; metrics=peak_accuracy=0.912600, final_accuracy=0.912600, step_to_90=7395, step_to_95=10875, active_seconds_to_90=4355.420, active_seconds_to_95=6378.960, step_auc=0.786320, active_time_auc=0.784770, active_seconds_at_step_horizon=10171.603, cls_path_latency_median_ms=34.076159, cls_path_latency_p90_ms=35.040257; error=none
<!-- autoresearch-operation:{"content_sha256":"9d4e869b7400f537014071005df20e785ac4656814b0739113f701b3591a4a87","operation_id":"compass-kernels-v1-results-interpretation-seed0"} -->

### Compass kernel and adaptive context results for seed 0

The one-epoch adaptive smoke run (6106126b) completed 44 optimizer steps, validation and checkpointing.
The two scientific runs then completed 400 epochs and 17,400 steps on their first attempt. All three
checkpoints remain local. Both new runs used the historical Compass split and config, with only
adaptive_context enabled in the second. Neither used Dual PatchNorm or the official test set.

| Model | GPU | Peak | Final | Active seconds | Images/s | Peak GiB | Visual tokens saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical Compass (1669d7c2) | 2 | 92.16% | 91.94% | 12,552.5 | 1,419 | 11.30 | 0% |
| Optimized Compass (6233ed1e) | 2 | 91.26% | 91.26% | 10,171.6 | 1,752 | 8.91 | 0% |
| Optimized + adaptive (f5473cd8) | 1 | 90.78% | 90.78% | 10,812.2 | 1,648 | 9.98 | 4.71% |

Throughput divides 17,817,600 training examples by active seconds through the last validation.
Optimized Compass improved throughput by 23.4% and saved 39.7 minutes. Peak accuracy fell 0.90
percentage points, outside the 0.50-point tolerance. Final accuracy fell 0.68 points.
Adaptive context encoded 543,280,128 of 570,163,200 visible student tokens. It merged context for
8,961,024 examples. Peak loss of 0.48 points met the tolerance versus optimized Compass. Throughput
fell 5.9% and allocation increased by 1.08 GiB on a different 250 W RTX 3090. No promotion.

For comparison across studies, the following thresholds use the historical peak. The automatic
two-run summary above uses the new Compass peak. Each target column gives first observed optimizer
step and active seconds. AUC uses common horizons of 17,400 steps and 10,171.6 seconds.

| Model | 82.944% | 87.552% | Step AUC | Time AUC |
| --- | ---: | ---: | ---: | ---: |
| Historical Compass | 7,395 / 5,362 | 9,570 / 6,926 | 0.80224 | 0.77404 |
| Optimized Compass | 7,830 / 4,608 | 11,745 / 6,886 | 0.78632 | 0.78477 |
| Optimized + adaptive | 9,570 / 5,975 | 13,050 / 8,125 | 0.77592 | 0.76630 |

A diagnostic on GPU 0 at 250 W replayed one intermediate optimized backbone on 64 training images
with 32 visible patches, fixed output gradients and no updates. Relative L2 differences across the
two compiled BF16 encoders were 37.17% for outputs and 75.56% for parameter gradients with the same
seed. Disabling only MLP dropout reduced these to 0.45% and 1.50%. With matched MLP masks and
compilation disabled, the BF16 kernels gave 0.60% and 2.05%. Changing only the seed in the original
compiled encoder gave 61.21% and 116.66%. The local replay directory holds the weights and results.
This implicates sampling in the single-batch difference. One seed cannot establish the cause of
the accuracy loss. A follow-up could test whether matching masks across implementations reduces
the peak accuracy gap over paired seeds. No additional training trials were run.
<!-- autoresearch-operation:{"content_sha256":"8f71c052659117106159108d93c4525a5cb83a7765b937857345c3546a901a06","operation_id":"compass-patch-v1-header"} -->

## compass-patch-v1 — compiled patch embedding

Compare one new 400-epoch seed-0 run against compass-kernels-v1/pretrain-compass-seed0 (6233ed1e).
The study pins ViT c141edd4ad169922fe98d7b6d981b0314d8e37f3 and the unchanged JEPA commit.
The saved metric curve has SHA-256 d5f74e0fd74ddb236c318feb2441804d5578290b8f54deb0a2e5339333d8f049.
Use the same optimizer, Compass config, 45,000/5,000 stratified split, detached online probe
and GPU 2 at 250 W. Dual PatchNorm and adaptive context remain disabled. Keep the official
test set sealed. Run one mechanical epoch first. Limit each job to 24 hours. Keep all weights.

Measure active seconds and images/s through step 17,400, peak allocation, peak and final accuracy,
target times and steps, common-horizon AUC and visible versus encoded student tokens. Require lower
active time and at most 0.50 percentage points of peak accuracy loss. Account for the change from
paired to solo host load. This single seed cannot confirm an effect. Study YAML files declare the
online W&B destination and manifests. Store artifacts under logs/research/compass-patch-v1 and its -smoke
sibling. Use lifecycle events and interruptible waits. Skip CircleCI on provisional commits to
codex/research/compass-patch-v1 after local checks.
<!-- autoresearch-operation:{"content_sha256":"5de4e9d246ff58cacb834ffa199b2335a3e8ae91ecf80a2c66ba626d551b21b0","operation_id":"18d6060486b7b72d49023a5e5553bb21"} -->

<!-- study:compass-patch-v1:phase:no-promotion -->
## compass-patch-v1

- Question: Does compiled patch projection improve CIFAR-10 throughput while preserving the optimized Compass validation accuracy?
- Hypothesis: The run takes less active time at 17,400 steps with at most 0.005 loss in peak probe accuracy.
- Mechanisms and exact changes:
  - `compass`: Mechanism: Project all patches with Conv2d before applying the context mask. Changes: not recorded.
  - `patch`: Mechanism: Compile linear patch projection and gather visible student patches before projection. Reuse indices for Compass. Changes: Use the automatic CUDA BF16 patch projection path for the student and teacher.
- Launch code provenance:
  - `pretrain-patch-seed0`: parent=`651da208bf093f79478bc72310b808d598477447` (`codex/research/compass-patch-v1`), mjepa=`da3a90b54503ae00ea20e2d3146ba20c6a8de046` (`codex/research/rotary-context-v1`), vit=`c141edd4ad169922fe98d7b6d981b0314d8e37f3` (`codex/research/compass-patch-v1`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-rotary-study/mjepa-cifar10/logs/research/compass-patch-v1/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-patch-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-22T21:11:29.283950+00:00; finished=2026-12-22T23:58:47.565068+00:00; terminal_event=98628370-8e4c-4884-bbcc-ccc432fe120e; artifacts=`/home/tidal/Documents/cifar-rotary-study/mjepa-cifar10/logs/research/compass-patch-v1/runs/pretrain-patch-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/f2ff64c7); checkpoint=retained; metrics=peak_accuracy=0.911800, final_accuracy=0.911400, step_to_90=7395, step_to_95=9570, active_seconds_to_90=4274.337, active_seconds_to_95=5524.275, step_auc=0.786765, active_time_auc=0.785295, active_seconds_at_step_horizon=10016.350, cls_path_latency_median_ms=34.030592, cls_path_latency_p90_ms=35.013634; error=none
<!-- autoresearch-operation:{"content_sha256":"d2e14ed5e1536eee14b28f6a14ca51e872fec26ff6b7bfdd219aa1bd7f645460","operation_id":"compass-patch-v1-results-interpretation-seed0"} -->

### Compiled patch embedding results for seed 0

The mechanical smoke run (8dcfb493) completed 44 steps and saved both checkpoints. The scientific
run (f2ff64c7) completed 400 epochs and 17,400 optimizer steps on its first attempt. Its config
matched the saved reference byte for byte. Both used physical GPU 2 at 250 W and the same stratified
split. The student encoded all 570,163,200 visible tokens. No official test or additional training
trial ran. Both new checkpoints and backbones remain local. All 279 final backbone tensors were
finite and matched the training checkpoint.

| Model | Peak probe | Final probe | Active seconds | Images/s | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Optimized Compass (6233ed1e) | 91.26% | 91.26% | 10,171.60 | 1,751.70 | 8.905 |
| Plus compiled patch embedding | 91.18% | 91.14% | 10,016.35 | 1,778.85 | 8.880 |

Throughput increased 1.55% over 17,817,600 training examples. Active time fell by 155 seconds.
Excluding the first ten epochs, throughput increased from 1,759 to 1,785 images/s. Peak loss
of 0.08 percentage points met the 0.50-point tolerance. Time to 95% of reference peak fell
13.4%, short of the 15% promotion threshold. The measured speed and accuracy met the engineering
hypothesis. One seed and different host loads limit attribution. The reference shared the host
with another training run. The new run shared it briefly with the diagnostic below.

A separate GPU 0 benchmark at 250 W used 128 synthetic 224×224 images, 16×16 patches, a 14×14
grid and 100 visible student patches after block masking. It included mask generation, teacher
and student encoders, predictor, probe, losses and backward. It excluded data loading, optimizer
and EMA updates. Six paired trials alternated order, each with 20 microbatches per method after
warmup. Median microbatch latency fell from 192.52 to 186.90 ms. All six pairs improved by
2.5–3.2%. Throughput calculated from the medians increased from 665 to 685 images/s. Peak
allocation fell from 6.107 to 6.071 GiB. The script and raw timings are in the local study's
benchmark-14 directory. A future paired test could measure whether passing precomputed patch
indices reduces host synchronization enough to improve full-step throughput further.
<!-- autoresearch-operation:{"content_sha256":"fe7daa27ad1c10c75ecbfdfbf5859ecc57909b23453cc95ab629ee2ea8207c97","operation_id":"compass-optimizers-v1-header"} -->

## compass-optimizers-v1 — optimizer screen

Can an alternative matrix optimizer reach the AdamW probe targets sooner with less state and stable training? At least one hybrid reduces time to 95% of AdamW peak by 15% with at most 0.005 peak loss and finite training. Reject the time hypothesis if no hybrid meets both thresholds with finite training.
Use merged Compass ViT-S/4 1c3fc34397fc75edc1904917e7c77f38eae9d53f and local MJEPA ccecadaf61712d3548eb9166d51bc2c6d36e2992.
Keep the compiled disjoint stem, detached teacher probe and unchanged 45,000/5,000 split.
Use seed 0 and 400 epochs for each optimizer. Reserve the official test and any confirmation.
AdamW uses 0.002 LR and 0.2 decay. Keep it for auxiliary parameters in all variants.
Muon and NorMuon use 0.004 and 0.1. Lion uses 0.0004 and 1.0. Compare recipes at one setting each.
Two 250 W RTX 3090 GPUs. Measure active time and steps to 90% and 95% of AdamW peak, common AUC, peak/final accuracy, examples/s, CUDA step median and p90, peak allocation and state bytes. Count nonfinite metrics and checkpoint tensors, recorded maximum and p99 gradient norms, JEPA loss spikes above twice the preceding 20-sample median, and maximum validation drawdown. Sample every 50 updates, validate every 10 epochs.
Rank by common-time AUC, peak accuracy and time to 95%. Flag a 1-point peak gain or
10% time-AUC gain as secondary promotion routes, with the same peak-loss limit for AUC.
No statistical inference from one seed. Record missing targets as censored.
Run one mechanical epoch each for NorMuon and Lion first. Cap jobs at 24 h on GPUs 1 and 2.
Retain all artifacts in logs/research/compass-optimizers-v1 and its -smoke sibling. Use online W&B
tidalpaladin/mjepa-cifar10 and study-specific groups. Record parent revision and lock in provenance.
Use [skip ci] for provisional CircleCI pushes on codex/research/compass-optimizers-v1 after local gates.
<!-- autoresearch-operation:{"content_sha256":"d7f0685b3a0bf8342af48513c6e3c13ae625f054d7c29542db6321841d6e0c00","operation_id":"bf1564ed9c21b551cb539360c1c4a6fc"} -->

<!-- study:compass-optimizers-v1:phase:screening -->
## compass-optimizers-v1

- Question: Can an alternative matrix optimizer reach the AdamW probe targets sooner with less state and stable training?
- Hypothesis: At least one hybrid reduces time to 95% of AdamW peak by 15% with at most 0.005 peak loss and finite training.
- Mechanisms and exact changes:
  - `adamw`: Mechanism: Fused AdamW for all trainable parameters. Changes: not recorded.
  - `muon`: Mechanism: Nesterov Muon with five Newton-Schulz iterations and matched RMS scaling. Changes: Use muon on hidden matrices at LR 0.004 and decay 0.1. Keep the auxiliary AdamW branch.
  - `normuon`: Mechanism: NorMuon with first and row second moment decay 0.95, no Nesterov, update RMS 0.2. Changes: Use normuon on hidden matrices at LR 0.004 and decay 0.1. Keep the auxiliary AdamW branch.
  - `lion`: Mechanism: Lion sign updates with beta values 0.9 and 0.99. Changes: Use lion on hidden matrices at LR 0.0004 and decay 1.0. Keep the auxiliary AdamW branch.
- Launch code provenance:
  - `pretrain-adamw-seed0`: parent=`796da7cca5824411492b3002e7979499f94d43f4` (`codex/research/compass-optimizers-v1`), mjepa=`ccecadaf61712d3548eb9166d51bc2c6d36e2992` (`codex/research/compass-optimizers-v1`), vit=`1c3fc34397fc75edc1904917e7c77f38eae9d53f` (`codex/research/compass-optimizers-v1`)
  - `pretrain-muon-seed0`: parent=`796da7cca5824411492b3002e7979499f94d43f4` (`codex/research/compass-optimizers-v1`), mjepa=`ccecadaf61712d3548eb9166d51bc2c6d36e2992` (`codex/research/compass-optimizers-v1`), vit=`1c3fc34397fc75edc1904917e7c77f38eae9d53f` (`codex/research/compass-optimizers-v1`)
- Phase: screening
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-rotary-study/mjepa-cifar10/logs/research/compass-optimizers-v1/summary.json`; external_detail=True
- Conclusion: Seed-0 screening is still running.
- Follow-up: complete the preregistered seed-0 screening trials.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-adamw-seed0`: attempt=1; status=failed; decision=retryable; started=2026-12-23T16:47:26.250883+00:00; finished=2026-12-23T16:56:26.475058+00:00; terminal_event=ea833798-bdc3-43b4-9643-4e1f4279a37e; artifacts=`/home/tidal/Documents/cifar-rotary-study/mjepa-cifar10/logs/research/compass-optimizers-v1/runs/pretrain-adamw-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/2586b65f); checkpoint=retained; metrics=unavailable; error=training process terminated by SIGTERM
- `pretrain-lion-seed0`: attempt=1; status=pending; decision=pending; started=unknown; finished=unknown; terminal_event=unknown; artifacts=`unavailable`; W&B=unavailable; checkpoint=retained; metrics=unavailable; error=none
- `pretrain-muon-seed0`: attempt=1; status=failed; decision=retryable; started=2026-12-23T16:47:26.268949+00:00; finished=2026-12-23T16:56:26.246141+00:00; terminal_event=6490a127-83d1-4c5e-9ea3-f475e0ea75ff; artifacts=`/home/tidal/Documents/cifar-rotary-study/mjepa-cifar10/logs/research/compass-optimizers-v1/runs/pretrain-muon-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/03af1c38); checkpoint=retained; metrics=unavailable; error=training process terminated by SIGTERM
- `pretrain-normuon-seed0`: attempt=1; status=pending; decision=pending; started=unknown; finished=unknown; terminal_event=unknown; artifacts=`unavailable`; W&B=unavailable; checkpoint=retained; metrics=unavailable; error=none
<!-- autoresearch-operation:{"content_sha256":"f78ee943fbf331bf125840f2beaea84cb985ed604f52ebf03b3276a0ffc28123","operation_id":"compass-optimizers-v2-header"} -->

## compass-optimizers-v2 — restart with aligned gradient accumulation

The user authorized stopping both early v1 runs after the first validation exposed missing timing and
gradient samples. Both trainers exited by requested SIGTERM. Keep all v1 artifacts. Exclude both
partial trajectories. Do not launch pending v1 jobs. The v1 trainer incremented the microbatch
index twice before testing the accumulation boundary. It stepped after the first batch and left the
last batch unused. The v2 trainer steps after each pair and logs on that same boundary.

Repeat the four recipes, split, seed, code pins, tracking policy, resource limits, retention plan and
decision rules specified above for v1. Run fresh AdamW and Muon, then NorMuon and Lion. Use
compass-optimizers-v2 and its -smoke sibling for online groups and local run directories.
Verify one epoch each for NorMuon and Lion. Expect 43 complete pairs from 87 microbatches in
the smoke run and 17,400 pairs over 400 epochs. Sample step 10 to check telemetry, then use only
multiples of 50 for the final comparison. This correction also limits comparability with old studies.
<!-- autoresearch-operation:{"content_sha256":"05bdf97082326435f47f5381d6c58988c4091d69e8a539b0780dc0b498ca15fc","operation_id":"0e1c4bf4faed501f75ed7e941323fa91"} -->

<!-- study:compass-optimizers-v2:phase:screened -->
## compass-optimizers-v2

- Question: Can an alternative matrix optimizer reach the AdamW probe targets sooner with less state and stable training?
- Hypothesis: At least one hybrid reduces time to 95% of AdamW peak by 15% with at most 0.005 peak loss and finite training.
- Mechanisms and exact changes:
  - `adamw`: Mechanism: Fused AdamW for all trainable parameters. Changes: not recorded.
  - `muon`: Mechanism: Nesterov Muon with five Newton-Schulz iterations and matched RMS scaling. Changes: Use muon on hidden matrices at LR 0.004 and decay 0.1. Keep the auxiliary AdamW branch.
  - `normuon`: Mechanism: NorMuon with first and row second moment decay 0.95, no Nesterov, update RMS 0.2. Changes: Use normuon on hidden matrices at LR 0.004 and decay 0.1. Keep the auxiliary AdamW branch.
  - `lion`: Mechanism: Lion sign updates with beta values 0.9 and 0.99. Changes: Use lion on hidden matrices at LR 0.0004 and decay 1.0. Keep the auxiliary AdamW branch.
- Launch code provenance:
  - `pretrain-adamw-seed0`: parent=`5fbe7efc3df538322d09f7f00363c15b31d57c8c` (`codex/research/compass-optimizers-v1`), mjepa=`ccecadaf61712d3548eb9166d51bc2c6d36e2992` (`codex/research/compass-optimizers-v1`), vit=`1c3fc34397fc75edc1904917e7c77f38eae9d53f` (`codex/research/compass-optimizers-v1`)
  - `pretrain-lion-seed0`: parent=`5fbe7efc3df538322d09f7f00363c15b31d57c8c` (`codex/research/compass-optimizers-v1`), mjepa=`ccecadaf61712d3548eb9166d51bc2c6d36e2992` (`codex/research/compass-optimizers-v1`), vit=`1c3fc34397fc75edc1904917e7c77f38eae9d53f` (`codex/research/compass-optimizers-v1`)
  - `pretrain-muon-seed0`: parent=`5fbe7efc3df538322d09f7f00363c15b31d57c8c` (`codex/research/compass-optimizers-v1`), mjepa=`ccecadaf61712d3548eb9166d51bc2c6d36e2992` (`codex/research/compass-optimizers-v1`), vit=`1c3fc34397fc75edc1904917e7c77f38eae9d53f` (`codex/research/compass-optimizers-v1`)
  - `pretrain-normuon-seed0`: parent=`5fbe7efc3df538322d09f7f00363c15b31d57c8c` (`codex/research/compass-optimizers-v1`), mjepa=`ccecadaf61712d3548eb9166d51bc2c6d36e2992` (`codex/research/compass-optimizers-v1`), vit=`1c3fc34397fc75edc1904917e7c77f38eae9d53f` (`codex/research/compass-optimizers-v1`)
- Phase: screened
- Winner: normuon
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-rotary-study/mjepa-cifar10/logs/research/compass-optimizers-v2/summary.json`; external_detail=True
- Conclusion: normuon qualified at seed 0. No replication or supervised evaluation was scheduled.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-adamw-seed0`: attempt=1; status=completed; decision=baseline; started=2026-12-23T16:59:20.522954+00:00; finished=2026-12-23T19:49:31.972005+00:00; terminal_event=6940674b-99ea-4666-be3a-5dfb88f3f42c; artifacts=`/home/tidal/Documents/cifar-rotary-study/mjepa-cifar10/logs/research/compass-optimizers-v2/runs/pretrain-adamw-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/1ed56874); checkpoint=retained; metrics=peak_accuracy=0.906200, final_accuracy=0.906200, step_to_90=7830, step_to_95=10440, active_seconds_to_90=4609.527, active_seconds_to_95=6129.225, step_auc=0.780763, active_time_auc=0.777259, active_seconds_at_step_horizon=10189.723, cls_path_latency_median_ms=34.706432, cls_path_latency_p90_ms=35.724289; error=none
- `pretrain-lion-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-23T19:52:44.129484+00:00; finished=2026-12-23T22:40:39.183431+00:00; terminal_event=81613137-ff6b-427d-aab4-cfacb830235b; artifacts=`/home/tidal/Documents/cifar-rotary-study/mjepa-cifar10/logs/research/compass-optimizers-v2/runs/pretrain-lion-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/1fa2551b); checkpoint=retained; metrics=peak_accuracy=0.902400, final_accuracy=0.902400, step_to_90=7830, step_to_95=10875, active_seconds_to_90=4547.361, active_seconds_to_95=6296.628, step_auc=0.767402, active_time_auc=0.765594, active_seconds_at_step_horizon=10053.984, cls_path_latency_median_ms=34.353664, cls_path_latency_p90_ms=35.339264; error=none
- `pretrain-muon-seed0`: attempt=1; status=completed; decision=promoted; started=2026-12-23T16:59:20.546360+00:00; finished=2026-12-23T19:52:33.337451+00:00; terminal_event=06303233-72a2-46ac-9554-fe61a6a26f47; artifacts=`/home/tidal/Documents/cifar-rotary-study/mjepa-cifar10/logs/research/compass-optimizers-v2/runs/pretrain-muon-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/766dfd87); checkpoint=retained; metrics=peak_accuracy=0.913800, final_accuracy=0.913600, step_to_90=5220, step_to_95=7830, active_seconds_to_90=3141.801, active_seconds_to_95=4690.284, step_auc=0.818515, active_time_auc=0.813869, active_seconds_at_step_horizon=10371.835, cls_path_latency_median_ms=34.201599, cls_path_latency_p90_ms=34.886658; error=none
- `pretrain-normuon-seed0`: attempt=1; status=completed; decision=promoted; started=2026-12-23T19:49:42.679207+00:00; finished=2026-12-23T22:48:39.730743+00:00; terminal_event=4e0b97cf-7cae-4026-8316-41dcfa6f559c; artifacts=`/home/tidal/Documents/cifar-rotary-study/mjepa-cifar10/logs/research/compass-optimizers-v2/runs/pretrain-normuon-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/997ae600); checkpoint=retained; metrics=peak_accuracy=0.915400, final_accuracy=0.915400, step_to_90=5220, step_to_95=7830, active_seconds_to_90=3245.162, active_seconds_to_95=4844.598, step_auc=0.824225, active_time_auc=0.816851, active_seconds_at_step_horizon=10716.260, cls_path_latency_median_ms=35.008512, cls_path_latency_p90_ms=35.696640; error=none
<!-- autoresearch-operation:{"content_sha256":"bfafe0bd55f12020e660ecc6b3fc1e6135edc312e5329880e040dd3a08a2c0b9","operation_id":"compass-optimizers-v2-results-seed0"} -->

### Compass optimizer results for seed 0

All four corrected runs completed 400 epochs and 17,400 updates on the same stratified split.
Each encoded 570,163,200 visible tokens. All 279 saved backbone tensors per run matched the
checkpoint. No official test or extra scientific trial ran. Keep all checkpoints. The two stopped
v1 trajectories are excluded. The v2 mechanical checks passed 43 updates each and restored
the optimizer and scheduler. Their W&B IDs were 87a3efdb (Lion) and c38c9e3b (NorMuon).

Targets are 81.558% and 86.089% validation probe accuracy. Each cell shows the first observed
step and active seconds. Validation runs every ten epochs. AUC is normalized over the first
17,400 steps or 10,053.98 active seconds. The 90% absolute threshold is descriptive.

| Recipe | Peak | Final | 81.558% | 86.089% | 90% absolute | Step AUC | Time AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AdamW | 90.62% | 90.62% | 7830 / 4610 | 10440 / 6129 | 16530 / 9683 | .78076 | .77726 |
| Muon | 91.38% | 91.36% | 5220 / 3142 | 7830 / 4690 | 12615 / 7534 | .81851 | .81387 |
| NorMuon | 91.54% | 91.54% | 5220 / 3245 | 7830 / 4845 | 13485 / 8311 | .82422 | .81685 |
| Lion | 90.24% | 90.24% | 7830 / 4547 | 10875 / 6297 | 16965 / 9804 | .76740 | .76559 |

| Recipe | GPU | Active s | Images/s | Peak GiB | State MiB | Update median / p90 ms | Gradient p99 / max | Drawdown (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AdamW | 1 | 10189.7 | 1749 | 8.886 | 305.13 | 3.47 / 3.72 | 2.14 / 3.26 | 0.10 |
| Muon | 2 | 10371.8 | 1718 | 8.725 | 153.82 | 37.27 / 38.76 | 1.46 / 2.14 | 0.56 |
| NorMuon | 1 | 10716.3 | 1663 | 8.729 | 154.14 | 50.43 / 54.86 | 1.51 / 3.54 | 0.24 |
| Lion | 2 | 10054.0 | 1772 | 8.727 | 153.82 | 5.55 / 5.90 | 1.92 / 2.25 | 0.12 |

For each run, 348 samples at multiples of 50 measured optimizer.step alone by CUDA events and
the largest parameter gradient L2 norm. No recorded metric or checkpoint tensor was nonfinite.
No sampled running JEPA loss exceeded twice its preceding 20-sample median. Sampling can miss
short transients. Drawdown measures the largest validation decline from any prior peak.

Muon and NorMuon reached the 95% target 23.48% and 20.96% sooner than AdamW and both met
the convergence gate. NorMuon wins the screen by common-time AUC. Muon reached 90% absolute
accuracy first and finished the fixed budget sooner than NorMuon. Lion had the highest throughput
but reached the target later than AdamW. Each hybrid used about half the state and 1.8% less peak
GPU allocation. Hardware assignment, one seed and one recipe per optimizer limit attribution.
Confirm NorMuon against AdamW on paired seeds 1 and 2 before changing defaults.
<!-- autoresearch-operation:{"content_sha256":"e1a629ad99c9c56c8add823c176358ba7cb23b970d22cbad5bc152495dd34e6e","operation_id":"compass-replay-v1-header"} -->

## compass-replay-v1 — CUDA graph replay

Compare NorMuon on GPU 1 and Muon on GPU 2 with their own compass-optimizers-v2
seed-0 results. Replay reduces launch overhead in Newton–Schulz and NorMuon row normalization.
Require lower active time at 17,400 updates, finite training and at most 0.5 percentage
points of peak probe accuracy loss per optimizer. Retain the previous AdamW convergence
targets and compare AUC, latency, stability and memory. The harness also compares the
two new runs internally. No confirmation, official test use or weight deletion.
Use the original split, schedule and initialization. See research/studies/compass-replay-v1.yaml
for the complete design. Run one mechanical epoch per optimizer first. Keep both GPUs at
250 W and stop at 24 h per run. Retain logs/research/compass-replay-v1 and its -smoke sibling.
Track both groups online in tidalpaladin/mjepa-cifar10. Record exact revisions and lock
in run provenance. Skip CircleCI with [skip ci] on codex/research/compass-replay-v1
after local checks. One seed cannot establish statistical equivalence.
<!-- autoresearch-operation:{"content_sha256":"d6b07a60025176d7b937fceff5849846536669984a7298b411677dee1ddad80f","operation_id":"0a73f0999ab027eb2559762138df36b7"} -->

<!-- study:compass-replay-v1:phase:no-promotion -->
## compass-replay-v1

- Question: Does CUDA graph replay reduce active time for each optimizer without a material accuracy loss?
- Hypothesis: Each replay run finishes 17400 steps faster than its own compass-optimizers-v2 reference with finite training and at most 0.005 peak accuracy loss.
- Mechanisms and exact changes:
  - `normuon`: Mechanism: NorMuon with first and row second moment decay 0.95, no Nesterov, update RMS 0.2. Changes: Enable CUDA graph replay for the existing matrix projection and any row normalization.
  - `muon`: Mechanism: Nesterov Muon with five Newton-Schulz iterations and matched RMS scaling. Changes: Enable CUDA graph replay for the existing matrix projection and any row normalization.
- Launch code provenance:
  - `pretrain-muon-seed0`: parent=`675ac5c7c6e71e6456886226a3f9e01cee294f6f` (`codex/research/compass-replay-v1`), mjepa=`bf10be90f7242a2206381be7299472de6673afd3` (`codex/research/compass-replay-v1`), vit=`1c3fc34397fc75edc1904917e7c77f38eae9d53f` (`codex/research/compass-optimizers-v1`)
  - `pretrain-normuon-seed0`: parent=`675ac5c7c6e71e6456886226a3f9e01cee294f6f` (`codex/research/compass-replay-v1`), mjepa=`bf10be90f7242a2206381be7299472de6673afd3` (`codex/research/compass-replay-v1`), vit=`1c3fc34397fc75edc1904917e7c77f38eae9d53f` (`codex/research/compass-optimizers-v1`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-rotary-study/mjepa-cifar10/logs/research/compass-replay-v1/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-muon-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-23T23:46:44.524502+00:00; finished=2026-12-24T02:37:45.795317+00:00; terminal_event=9eb89b20-0520-4cc1-950a-a7eef1c6536a; artifacts=`/home/tidal/Documents/cifar-rotary-study/mjepa-cifar10/logs/research/compass-replay-v1/runs/pretrain-muon-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/2f8dbf64); checkpoint=retained; metrics=peak_accuracy=0.918200, final_accuracy=0.918200, step_to_90=5220, step_to_95=8700, active_seconds_to_90=3092.795, active_seconds_to_95=5150.598, step_auc=0.825765, active_time_auc=0.824338, active_seconds_at_step_horizon=10240.259, cls_path_latency_median_ms=34.107391, cls_path_latency_p90_ms=34.883583; error=none
- `pretrain-normuon-seed0`: attempt=1; status=completed; decision=baseline; started=2026-12-23T23:46:44.506779+00:00; finished=2026-12-24T02:40:36.021153+00:00; terminal_event=519989bf-e96c-4e04-98f2-223cdcdead67; artifacts=`/home/tidal/Documents/cifar-rotary-study/mjepa-cifar10/logs/research/compass-replay-v1/runs/pretrain-normuon-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/9c46d369); checkpoint=retained; metrics=peak_accuracy=0.923000, final_accuracy=0.920200, step_to_90=6090, step_to_95=9135, active_seconds_to_90=3664.232, active_seconds_to_95=5495.537, step_auc=0.831650, active_time_auc=0.828753, active_seconds_at_step_horizon=10410.490, cls_path_latency_median_ms=34.647039, cls_path_latency_p90_ms=35.706848; error=none
<!-- autoresearch-operation:{"content_sha256":"fa57023165fe1756841cbc06e7e5e40da062fdc52c0f2b8be714d274bc273dc1","operation_id":"compass-replay-v1-results-seed0"} -->

### Replay compared with each original optimizer

Both implementations met the study criterion against their own compass-optimizers-v2
reference. The automatic no-promotion decision above compares replay Muon with replay
NorMuon. It does not measure the effect of replay. Keep both options and all artifacts.
The one-epoch checks (Muon 2ce157ea and NorMuon af0e2dea) each completed 43 updates and
restored the checkpoint including optimizer and scheduler.

Each full run processed 17,817,600 examples in 17,400 updates. Each target cell gives
the first observed step and active seconds at the original AdamW thresholds and at 90%
absolute accuracy. Validation ran every ten epochs. Normalized trapezoidal AUC uses the
original horizons of 17,400 steps and 10,053.984 active seconds.

| Run | Peak | Final | 81.558% | 86.089% | 90% absolute | Step AUC | Time AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Muon | 91.38% | 91.36% | 5220 / 3142 | 7830 / 4690 | 12615 / 7534 | .81851 | .81387 |
| Muon replay | 91.82% | 91.82% | 4785 / 2837 | 6960 / 4109 | 12615 / 7443 | .82576 | .82263 |
| NorMuon | 91.54% | 91.54% | 5220 / 3245 | 7830 / 4845 | 13485 / 8311 | .82422 | .81685 |
| NorMuon replay | 92.30% | 92.02% | 5220 / 3145 | 7395 / 4439 | 11310 / 6790 | .83165 | .82701 |

| Run | GPU | Active s | Images/s | Peak GiB | State MiB | Update median / p90 ms | Gradient p99 / max | Drawdown (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Muon | 2 | 10371.8 | 1718 | 8.725 | 153.82 | 37.27 / 38.76 | 1.46 / 2.14 | 0.56 |
| Muon replay | 2 | 10240.3 | 1740 | 8.739 | 153.82 | 15.20 / 15.37 | 1.45 / 2.14 | 0.40 |
| NorMuon | 1 | 10716.3 | 1663 | 8.729 | 154.14 | 50.42 / 54.86 | 1.51 / 3.54 | 0.24 |
| NorMuon replay | 1 | 10410.5 | 1712 | 8.740 | 154.14 | 18.37 / 18.59 | 1.39 / 1.63 | 0.28 |

All recorded metrics and checkpoint tensors were finite. Across 348 samples per run
at multiples of 50 updates, no JEPA loss exceeded twice the preceding 20-sample median.
Brief transients may escape sampling. The measured optimizer savings translated to
1.27% and 2.85% lower active time. One seed and different concurrent workloads limit
attribution. Repeat with paired seeds before attributing accuracy gains to replay.
No official test evaluation or confirmation ran.
<!-- autoresearch-operation:{"content_sha256":"fa89cc20ec0cc9bb14d7987679dcd925392d6bf91236214c4131575f5e8a9cbd","operation_id":"compass-init-v1-header"} -->

## compass-init-v1 — independent residual initialization

Compare six 400-epoch seed-0 variants with the immutable compass-replay-v1 NorMuon curve.
A opens the predictor, B the encoder, C both. D adds orthogonal patches to C, E adds
correlated QK to C, and F adds both. Nonzero predictor outputs permit first-step
prediction gradients to reach the student. Require finite training and a 15% gain in
time to 95% of baseline peak with at most 0.5 percentage points of peak loss. Also
report the standard peak and common-time AUC gates. See research/studies/compass-init-v1.yaml
for the split, SHA-256, code, metrics and resource limits. One mechanical F smoke epoch
precedes the six scientific runs. No confirmation, test-set evaluation or weight deletion.
Track online under tidalpaladin/mjepa-cifar10 and retain logs/research/compass-init-v1
and its -smoke sibling. Use [skip ci] on provisional CircleCI commits after local checks.
Record exact parent and environment revisions in provenance. One seed limits attribution.
<!-- autoresearch-operation:{"content_sha256":"741b468a0d43ea3a8ff5405fdbee727b7e15429270f645c989b286dc742695dc","operation_id":"95e9ac059a9d87261c80833028bd3b66"} -->

<!-- study:compass-init-v1:phase:reference-promotion -->
## compass-init-v1

- Question: Can independently scaled predictor and encoder outputs improve early JEPA convergence without losing peak probe accuracy?
- Hypothesis: At least one initialization reaches 95% of the previous NorMuon peak 15% sooner with finite training and no more than 0.005 peak loss.
- Mechanisms and exact changes:
  - `normuon`: Mechanism: Zero residual outputs and LayerScale 1e-5 on both paths. Changes: not recorded.
  - `a-predictor`: Mechanism: Depth-scale predictor outputs with LayerScale 0.1. Changes: Depth-scale predictor outputs with LayerScale 0.1.
  - `b-encoder`: Mechanism: Depth-scale encoder outputs with LayerScale 0.1. Changes: Depth-scale encoder outputs with LayerScale 0.1.
  - `c-both`: Mechanism: Depth-scale encoder and predictor outputs with LayerScale 0.1. Changes: Depth-scale encoder and predictor outputs with LayerScale 0.1.
  - `d-orthogonal`: Mechanism: Depth-scale encoder and predictor outputs with LayerScale 0.1. Orthogonalize patch weights. Changes: Depth-scale encoder and predictor outputs with LayerScale 0.1. Orthogonalize patch weights.
  - `e-correlated`: Mechanism: Depth-scale encoder and predictor outputs with LayerScale 0.1. Correlate Q and K at 0.5. Changes: Depth-scale encoder and predictor outputs with LayerScale 0.1. Correlate Q and K at 0.5.
  - `f-combined`: Mechanism: Depth-scale encoder and predictor outputs with LayerScale 0.1. Orthogonalize patch weights. Correlate Q and K at 0.5. Changes: Depth-scale encoder and predictor outputs with LayerScale 0.1. Orthogonalize patch weights. Correlate Q and K at 0.5.
- Launch code provenance:
  - `pretrain-a-predictor-seed0`: parent=`333b5f3d6eb0b70a9d112686adb3b9b1e8f9d0d9` (`codex/research/compass-init-v1`), mjepa=`eb3dd0781143fe7e698c64a03e0043a5f8c936f3` (`codex/research/compass-init-v1`), vit=`e3c26cc66517225ceb129329b32add6b2d1cf03f` (`codex/research/compass-init-v1`)
  - `pretrain-b-encoder-seed0`: parent=`333b5f3d6eb0b70a9d112686adb3b9b1e8f9d0d9` (`codex/research/compass-init-v1`), mjepa=`eb3dd0781143fe7e698c64a03e0043a5f8c936f3` (`codex/research/compass-init-v1`), vit=`e3c26cc66517225ceb129329b32add6b2d1cf03f` (`codex/research/compass-init-v1`)
  - `pretrain-c-both-seed0`: parent=`333b5f3d6eb0b70a9d112686adb3b9b1e8f9d0d9` (`codex/research/compass-init-v1`), mjepa=`eb3dd0781143fe7e698c64a03e0043a5f8c936f3` (`codex/research/compass-init-v1`), vit=`e3c26cc66517225ceb129329b32add6b2d1cf03f` (`codex/research/compass-init-v1`)
  - `pretrain-d-orthogonal-seed0`: parent=`333b5f3d6eb0b70a9d112686adb3b9b1e8f9d0d9` (`codex/research/compass-init-v1`), mjepa=`eb3dd0781143fe7e698c64a03e0043a5f8c936f3` (`codex/research/compass-init-v1`), vit=`e3c26cc66517225ceb129329b32add6b2d1cf03f` (`codex/research/compass-init-v1`)
  - `pretrain-e-correlated-seed0`: parent=`333b5f3d6eb0b70a9d112686adb3b9b1e8f9d0d9` (`codex/research/compass-init-v1`), mjepa=`eb3dd0781143fe7e698c64a03e0043a5f8c936f3` (`codex/research/compass-init-v1`), vit=`e3c26cc66517225ceb129329b32add6b2d1cf03f` (`codex/research/compass-init-v1`)
  - `pretrain-f-combined-seed0`: parent=`333b5f3d6eb0b70a9d112686adb3b9b1e8f9d0d9` (`codex/research/compass-init-v1`), mjepa=`eb3dd0781143fe7e698c64a03e0043a5f8c936f3` (`codex/research/compass-init-v1`), vit=`e3c26cc66517225ceb129329b32add6b2d1cf03f` (`codex/research/compass-init-v1`)
- Phase: reference-promotion
- Winner: d-orthogonal
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-rotary-study/mjepa-cifar10/logs/research/compass-init-v1/summary.json`; external_detail=True
- Conclusion: d-orthogonal met a promotion threshold against the fixed seed-0 baseline reference; paired AdamW confirmation was outside this Muon-only sweep.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-a-predictor-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-24T10:26:02.609127+00:00; finished=2026-12-24T13:19:49.030219+00:00; terminal_event=915b3d8b-e2b7-4c5a-8b95-c031940ac525; artifacts=`/home/tidal/Documents/cifar-rotary-study/mjepa-cifar10/logs/research/compass-init-v1/runs/pretrain-a-predictor-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/db463d2b); checkpoint=retained; metrics=peak_accuracy=0.902000, final_accuracy=0.901800, step_to_90=5655, step_to_95=13485, active_seconds_to_90=3400.274, active_seconds_to_95=8079.973, step_auc=0.818700, active_time_auc=0.816351, active_seconds_at_step_horizon=10405.723, cls_path_latency_median_ms=35.203585, cls_path_latency_p90_ms=35.994625; error=none
- `pretrain-b-encoder-seed0`: attempt=1; status=completed; decision=promoted; started=2026-12-24T10:26:02.626724+00:00; finished=2026-12-24T13:17:47.393170+00:00; terminal_event=f00c3173-d6f8-4429-a7a8-9b88d5123f68; artifacts=`/home/tidal/Documents/cifar-rotary-study/mjepa-cifar10/logs/research/compass-init-v1/runs/pretrain-b-encoder-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/14b1462e); checkpoint=retained; metrics=peak_accuracy=0.922000, final_accuracy=0.914800, step_to_90=3915, step_to_95=6090, active_seconds_to_90=2332.029, active_seconds_to_95=3621.671, step_auc=0.851295, active_time_auc=0.849896, active_seconds_at_step_horizon=10283.806, cls_path_latency_median_ms=33.779696, cls_path_latency_p90_ms=34.834431; error=none
- `pretrain-c-both-seed0`: attempt=1; status=completed; decision=promoted; started=2026-12-24T13:17:53.954197+00:00; finished=2026-12-24T16:09:06.881147+00:00; terminal_event=ae42183a-5169-4023-8187-793190a6d6ea; artifacts=`/home/tidal/Documents/cifar-rotary-study/mjepa-cifar10/logs/research/compass-init-v1/runs/pretrain-c-both-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/e7a761b6); checkpoint=retained; metrics=peak_accuracy=0.923400, final_accuracy=0.917600, step_to_90=4350, step_to_95=6090, active_seconds_to_90=2589.054, active_seconds_to_95=3609.644, step_auc=0.850690, active_time_auc=0.849346, active_seconds_at_step_horizon=10251.490, cls_path_latency_median_ms=34.823679, cls_path_latency_p90_ms=35.718143; error=none
- `pretrain-d-orthogonal-seed0`: attempt=1; status=completed; decision=promoted; started=2026-12-24T13:19:55.324552+00:00; finished=2026-12-24T16:12:54.547700+00:00; terminal_event=4b170216-1db8-483d-be36-3a4b3fed5bc8; artifacts=`/home/tidal/Documents/cifar-rotary-study/mjepa-cifar10/logs/research/compass-init-v1/runs/pretrain-d-orthogonal-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/9127e3c7); checkpoint=retained; metrics=peak_accuracy=0.928600, final_accuracy=0.925600, step_to_90=3915, step_to_95=5220, active_seconds_to_90=2360.201, active_seconds_to_95=3134.897, step_auc=0.858725, active_time_auc=0.856578, active_seconds_at_step_horizon=10357.416, cls_path_latency_median_ms=35.419680, cls_path_latency_p90_ms=36.272129; error=none
- `pretrain-e-correlated-seed0`: attempt=1; status=completed; decision=promoted; started=2026-12-24T16:09:13.439698+00:00; finished=2026-12-24T19:01:03.549756+00:00; terminal_event=6c3790bf-efd4-4ef3-909c-9d36e211d75f; artifacts=`/home/tidal/Documents/cifar-rotary-study/mjepa-cifar10/logs/research/compass-init-v1/runs/pretrain-e-correlated-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/292457d0); checkpoint=retained; metrics=peak_accuracy=0.926400, final_accuracy=0.922000, step_to_90=4785, step_to_95=6525, active_seconds_to_90=2860.651, active_seconds_to_95=3891.334, step_auc=0.847517, active_time_auc=0.845973, active_seconds_at_step_horizon=10288.686, cls_path_latency_median_ms=34.933249, cls_path_latency_p90_ms=35.934208; error=none
- `pretrain-f-combined-seed0`: attempt=1; status=completed; decision=promoted; started=2026-12-24T16:13:03.413701+00:00; finished=2026-12-24T19:06:26.802047+00:00; terminal_event=71972b82-fbab-4898-96e2-76089614b190; artifacts=`/home/tidal/Documents/cifar-rotary-study/mjepa-cifar10/logs/research/compass-init-v1/runs/pretrain-f-combined-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/eb61a73c); checkpoint=retained; metrics=peak_accuracy=0.930000, final_accuracy=0.930000, step_to_90=3915, step_to_95=5220, active_seconds_to_90=2367.371, active_seconds_to_95=3145.644, step_auc=0.857405, active_time_auc=0.855080, active_seconds_at_step_horizon=10382.167, cls_path_latency_median_ms=35.425280, cls_path_latency_p90_ms=36.463615; error=none
<!-- autoresearch-operation:{"content_sha256":"8a7436e06636d6ffcd24eb2d463e46449188121287959bbc2d0e43a7da1c324d","operation_id":"compass-init-v1-results-seed0"} -->

### Initialization results at seed 0

All six 400-epoch runs completed 17,400 updates and encoded 570,163,200 visible tokens
each. The combined smoke test completed 43 updates and restored the checkpoint including
optimizer and scheduler (W&B 0979400b). The fixed reference is the previous optimized
NorMuon run 9c46d369. Times below are active minutes at first observed target crossing.
Validation occurs every ten epochs. Common-time AUC uses 10,251.49 seconds.

| Variant | Peak % | Final % | 87.685% | 90% | Time AUC | Active min | Peak GiB | Grad p99 / max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 92.30 | 92.02 | 91.6 | 113.2 | 0.82885 | 173.5 | 8.740 | 1.39 / 1.63 |
| a-predictor | 90.20 | 90.18 | 134.7 | 169.1 | 0.81635 | 173.4 | 8.740 | 1.32 / 1.76 |
| b-encoder | 92.20 | 91.48 | 60.4 | 77.4 | 0.84990 | 171.4 | 8.740 | 1.47 / 4.41 |
| c-both | 92.34 | 91.76 | 60.2 | 77.1 | 0.84935 | 170.9 | 8.740 | 1.40 / 4.47 |
| d-orthogonal | 92.86 | 92.56 | 52.2 | 69.4 | 0.85658 | 172.6 | 8.742 | 1.37 / 1.61 |
| e-correlated | 92.64 | 92.20 | 64.9 | 86.3 | 0.84597 | 171.5 | 8.740 | 1.36 / 1.61 |
| f-combined | 93.00 | 93.00 | 52.4 | 73.9 | 0.85508 | 173.0 | 8.742 | 1.31 / 1.49 |

B through F passed the convergence criterion. D ranks first by common-time AUC.
D and F reached 87.685% at the same first observed step, 5,220 versus 9,135 for
the reference. F finished highest. Its 0.14 point peak advantage over D represents
seven validation examples. C finished 0.28 points above B, whereas A finished
1.84 points below the reference. The predictor effect depends on the encoder in
this screen. These runs do not isolate implicit regularization. No regularizers changed.

No nonfinite metrics or checkpoint tensors appeared. Of 348 samples per run at
multiples of 50 steps, none had JEPA loss above twice its preceding 20-sample median.
The larger maximum gradient norms in B and C did not persist at p99. Brief spikes may
go unobserved. Peak allocation differed by less than 3 MiB. Hardware assignment and
one seed limit inference. Retain all weights. Repeat the reference, D and F with
matched additional seeds before changing defaults. No confirmation or official test ran.
<!-- autoresearch-operation:{"content_sha256":"bc09561072e75f73cbb651278761f3fc567f49fd5d6a08c048d9a68632109afe","operation_id":"compass-init-confirm-v1-header"} -->

## compass-init-confirm-v1 — paired confirmation of D and F

The user authorized confirmation for both qualifying initialization variants. D uses
depth-scaled encoder and predictor outputs with LayerScale 0.1 and orthogonal patches.
F also initializes Q and K with correlation 0.5. Both aim to improve early signal
propagation. Compare with original initialization under replay NorMuon. Use the immutable
seed-0 validation curves from compass-replay-v1 and compass-init-v1. Train each recipe
at seeds 1 and 2 for 400 epochs. Test each separately against the same three baseline seeds.
Require 15% lower mean active time to 87.685%, at least two paired improvements and
no more than 0.5 percentage points of mean peak accuracy loss. Report sample SD, paired
differences, fixed targets, common AUC, resource use and stability. No official test use.
Retain all artifacts. One mechanical smoke epoch precedes the six scientific runs.
Use GPUs 1 and 2 at 250 W each, 24 h timeout per run, online tracking under
tidalpaladin/mjepa-cifar10 and separate groups for smoke and confirmation. See the
study specs for exact configs and hashes. Record code and lock provenance per run.
Use [skip ci] for provisional CircleCI pushes after local checks.
<!-- autoresearch-operation:{"content_sha256":"e2689b7ad587795c677c17ea95123dfbed93ae99ec3b9ed8198204bfbc5b6f81","operation_id":"compass-loop-v1-plan"} -->

## compass-loop-v1 plan

Use saved initialization d-orthogonal as A. Compare five 400-epoch seed-0 cases B through F
with 45,000 training and 5,000 validation images. See research/LOOP.md and the study
YAML for the fixed 87.685% target and all four gates. The classifier, teacher, predictor
and optimizer keep the original training protocol. Each teacher uses the full depth
of its case. Smoke-test E and F for one epoch each before the screen. Use GPUs 1 and 2
at 250 W. Keep all artifacts. No additional seeds, supervised runs or official test.
<!-- autoresearch-operation:{"content_sha256":"7d49fd241098a577c7942e2de52be6039763cc24fb0e372eb2755fc3686ac550","operation_id":"b73d04714d0a0dcc5551c596e92b159d"} -->

<!-- study:compass-loop-v1:phase:no-promotion -->
## compass-loop-v1

- Question: Can six distinct blocks preserve probe quality and time to target at reduced parameter cost?
- Hypothesis: A recurrent encoder saves at least 45% of encoder parameters, loses at most 0.3 peak and 0.5 final percentage points and reaches 87.685% within 105% of the reference time.
- Mechanisms and exact changes:
  - `d-orthogonal`: Mechanism: Twelve independent blocks. Changes: not recorded.
  - `b-shallow`: Mechanism: Six independent blocks once. Changes: Six independent blocks once.
  - `c-repeat`: Mechanism: Repeat all six blocks twice. Changes: Repeat all six blocks twice.
  - `d-fixed`: Mechanism: Four prefix blocks then four passes of two blocks. Changes: Four prefix blocks then four passes of two blocks.
  - `e-random`: Mechanism: Sample one to four passes per training microbatch with four teacher passes. Changes: Sample one to four passes per training microbatch with four teacher passes.
  - `f-all`: Mechanism: Average the shared predictor losses from all four exits with four teacher passes. Changes: Average the shared predictor losses from all four exits with four teacher passes.
- Launch code provenance:
  - `pretrain-b-shallow-seed0`: parent=`4a85c99480ee3bc39c4f282bf2ac31dab83f0ccd` (`codex/research/compass-loop-v1`), mjepa=`821a7b3acdc5205efa35fbd48cbeb251f4e5e857` (`codex/research/compass-loop-v1`), vit=`86c1b0f342ecebdfd61fad9af2627d3464c3ae74` (`codex/research/compass-loop-v1`)
  - `pretrain-c-repeat-seed0`: parent=`4a85c99480ee3bc39c4f282bf2ac31dab83f0ccd` (`codex/research/compass-loop-v1`), mjepa=`821a7b3acdc5205efa35fbd48cbeb251f4e5e857` (`codex/research/compass-loop-v1`), vit=`86c1b0f342ecebdfd61fad9af2627d3464c3ae74` (`codex/research/compass-loop-v1`)
  - `pretrain-d-fixed-seed0`: parent=`4a85c99480ee3bc39c4f282bf2ac31dab83f0ccd` (`codex/research/compass-loop-v1`), mjepa=`821a7b3acdc5205efa35fbd48cbeb251f4e5e857` (`codex/research/compass-loop-v1`), vit=`86c1b0f342ecebdfd61fad9af2627d3464c3ae74` (`codex/research/compass-loop-v1`)
  - `pretrain-e-random-seed0`: parent=`4a85c99480ee3bc39c4f282bf2ac31dab83f0ccd` (`codex/research/compass-loop-v1`), mjepa=`821a7b3acdc5205efa35fbd48cbeb251f4e5e857` (`codex/research/compass-loop-v1`), vit=`86c1b0f342ecebdfd61fad9af2627d3464c3ae74` (`codex/research/compass-loop-v1`)
  - `pretrain-f-all-seed0`: parent=`4a85c99480ee3bc39c4f282bf2ac31dab83f0ccd` (`codex/research/compass-loop-v1`), mjepa=`821a7b3acdc5205efa35fbd48cbeb251f4e5e857` (`codex/research/compass-loop-v1`), vit=`86c1b0f342ecebdfd61fad9af2627d3464c3ae74` (`codex/research/compass-loop-v1`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-loop-v1/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-b-shallow-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-25T20:21:02.456412+00:00; finished=2026-12-25T22:26:20.419179+00:00; terminal_event=f678a59c-229c-432c-adc1-df1389a3055e; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-loop-v1/runs/pretrain-b-shallow-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/949b0806); checkpoint=retained; metrics=peak_accuracy=0.791600, final_accuracy=0.788200, step_to_90=censored, step_to_95=censored, active_seconds_to_90=censored, active_seconds_to_95=censored, step_auc=0.740885, active_time_auc=0.739444, active_seconds_at_step_horizon=7497.067, cls_path_latency_median_ms=35.287552, cls_path_latency_p90_ms=36.257793; error=none
- `pretrain-c-repeat-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-25T20:21:02.466674+00:00; finished=2026-12-25T23:11:15.462263+00:00; terminal_event=8b1c6d37-0196-44a9-810f-395ef48f55fd; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-loop-v1/runs/pretrain-c-repeat-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/9be3f32c); checkpoint=retained; metrics=peak_accuracy=0.842400, final_accuracy=0.831400, step_to_90=9570, step_to_95=censored, active_seconds_to_90=5629.584, active_seconds_to_95=censored, step_auc=0.772430, active_time_auc=0.755262, active_seconds_at_step_horizon=10192.629, cls_path_latency_median_ms=34.720257, cls_path_latency_p90_ms=35.643391; error=none
- `pretrain-d-fixed-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-25T22:26:33.926732+00:00; finished=2026-12-26T01:16:59.957070+00:00; terminal_event=6ce619d8-6565-4720-900e-a97e49ebd1dc; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-loop-v1/runs/pretrain-d-fixed-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/918b1ea9); checkpoint=retained; metrics=peak_accuracy=0.915000, final_accuracy=0.911400, step_to_90=5655, step_to_95=8265, active_seconds_to_90=3340.916, active_seconds_to_95=4864.035, step_auc=0.829600, active_time_auc=0.798753, active_seconds_at_step_horizon=10205.811, cls_path_latency_median_ms=35.394049, cls_path_latency_p90_ms=36.176895; error=none
- `pretrain-e-random-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-25T23:11:20.965993+00:00; finished=2026-12-26T01:46:19.793124+00:00; terminal_event=c0dd32f2-32cc-4d43-89f5-5b49dcef4cf7; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-loop-v1/runs/pretrain-e-random-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/e64ec16c); checkpoint=retained; metrics=peak_accuracy=0.881200, final_accuracy=0.872600, step_to_90=6525, step_to_95=15225, active_seconds_to_90=3503.672, active_seconds_to_95=8122.898, step_auc=0.801783, active_time_auc=0.782284, active_seconds_at_step_horizon=9277.424, cls_path_latency_median_ms=34.915329, cls_path_latency_p90_ms=35.688450; error=none
- `pretrain-f-all-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-26T01:17:08.619774+00:00; finished=2026-12-26T07:16:15.512837+00:00; terminal_event=f67b66e9-016f-42ff-ab3b-849dab0a61f9; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-loop-v1/runs/pretrain-f-all-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/f25790a9); checkpoint=retained; metrics=peak_accuracy=0.907000, final_accuracy=0.905200, step_to_90=6960, step_to_95=10440, active_seconds_to_90=8644.325, active_seconds_to_95=12940.924, step_auc=0.817467, active_time_auc=0.702046, active_seconds_at_step_horizon=21526.436, cls_path_latency_median_ms=35.686911, cls_path_latency_p90_ms=37.323776; error=none
<!-- autoresearch-operation:{"content_sha256":"0ae34a587af043c2144fec2219a5bf48c61b6b6269df2d98b1481bb72c376a9c","operation_id":"compass-loop-v1-interpretation"} -->

### compass-loop-v1 interpretation

No case met all screening criteria. The control used initialization D.
There was one seed and no official test evaluation. All 40 validation cycles
per case completed. All final training tensors and metrics were finite.
No sampled JEPA loss exceeded twice its preceding 20-sample median.

| Case | Peak % | Final % | Minutes to 87.685% | Active min | Peak GiB | Images/s | Median optimizer ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 92.86 | 92.56 | 52.25 | 172.6 | 8.74 | 1720 | 18.27 |
| B | 79.16 | 78.82 | Unreached | 125.0 | 6.27 | 2377 | 12.27 |
| C | 84.24 | 83.14 | Unreached | 169.9 | 8.47 | 1748 | 12.08 |
| D | 91.50 | 91.14 | 81.07 | 170.1 | 8.47 | 1746 | 12.31 |
| E | 88.12 | 87.26 | 135.38 | 154.6 | 8.47 | 1921 | 12.09 |
| F | 90.70 | 90.52 | 215.68 | 358.8 | 18.38 | 828 | 12.43 |

All B through F checkpoints used 104,475,904 optimizer bytes versus 161,630,896
for A. D reduced encoder parameters by 47.0% and optimizer latency by 32.6%.
Its time to target increased by 55.2%. E averaged 2.504 passes and 9.008 blocks.
F improved final accuracy over E by 3.26 points at 2.32 times the active duration.

On GPU 2 at 250 W, evaluate the EMA encoder with the student probe, BF16 autocast,
and the same 5,000 validation images. Time three synchronized passes over
device-resident batches of 512, including the classifier and active batch
compaction. Report median microseconds per image. The replay differed from
the online result by at most one image at the training budget.

| Case | One pass | Two | Three | Four | Five | Six |
| --- | --- | --- | --- | --- | --- | --- |
| D accuracy % | 65.58 | 84.70 | 90.26 | 91.14 | — | — |
| E accuracy % | 85.24 | 86.84 | 87.18 | 87.28 | 87.32 | 87.36 |
| F accuracy % | 87.06 | 89.38 | 90.10 | 90.54 | 90.50 | 90.60 |
| F µs/image | 58.34 | 76.91 | 96.44 | 114.90 | 134.07 | 152.50 |

A reached 92.54% at 112.26 µs. F CLS distance averaged 0.02839, 0.00491
and 0.00159 between successive passes. Sweep the 5th, 25th, 50th, 75th and 95th
percentiles of the first two distance distributions for CLS, patch mean and
patch p95. At a CLS threshold of 0.004675, half exited after three passes and
half after four. Accuracy was 90.42% at 108.59 µs. Three fixed D passes gave
90.26% at 96.15 µs. Thresholds were selected on validation data. These results
do not establish an adaptive speedup at A's accuracy.

Keep A. A separate hypothesis is that increasing the recurrent encoder to
512 channels, 16 heads and 2240 SwiGLU units can outperform A at matched
encoder parameter count. This also widens the predictor under the current
factory and increases block compute. No extra training was launched.
<!-- autoresearch-operation:{"content_sha256":"ed69f01498550e36b179c57de1f32fd764c9cc1f9c5941b959e18fea6a603de6","operation_id":"compass-loop-v2-plan"} -->

## compass-loop-v2 plan

Compare the matched encoder sizes H and G with saved A on seed 0. Test I against
the shared-norm D from compass-loop-v1. Require both peak and final accuracy to
improve for each comparison. Report fixed time to 87.685% and costs separately.
Keep the selected D initialization. Use one smoke epoch for each path and 400
epochs for each full run. Retain artifacts. See the study YAML for the protocol.
<!-- autoresearch-operation:{"content_sha256":"fade2dcb8f5ff5c7d03ff6d1f91309d0914c6592fbc429307ae7961425330e10","operation_id":"3d40e75885ca4cc9b2e69bc14180f240"} -->

<!-- study:compass-loop-v2:phase:reference-promotion -->
## compass-loop-v2

- Question: Can a recurrent encoder outperform A at matched encoder size, or improve over D with pass-specific normalization?
- Hypothesis: H or G improves both peak and final accuracy over A. Independently, I improves both metrics over the shared-norm D control.
- Mechanisms and exact changes:
  - `d-orthogonal`: Mechanism: Twelve independent blocks. Changes: not recorded.
  - `h-ffn`: Mechanism: Keep 384 channels and a 1536-wide predictor MLP. Widen only the encoder MLP to 3584. Changes: Keep 384 channels and a 1536-wide predictor MLP. Widen only the encoder MLP to 3584.
  - `g-wide`: Mechanism: Use 512 channels, 16 heads and a 2240-wide MLP for encoder and predictor. Changes: Use 512 channels, 16 heads and a 2240-wide MLP for encoder and predictor.
  - `i-norms`: Mechanism: Use D with separate global and visual pre-norms, Q/K norms and LayerScale per pass. Share projections. Changes: Use D with separate global and visual pre-norms, Q/K norms and LayerScale per pass. Share projections.
- Launch code provenance:
  - `pretrain-g-wide-seed0`: parent=`718c7809b0935a11f584d286918c9b6561986ff9` (`codex/research/compass-loop-v2`), mjepa=`ce88fa2cf681361c9a92d8fd721e439108a76928` (`codex/research/compass-loop-v2`), vit=`08088f0a60e3ac12e7c1d7a0a41790a28a761b6f` (`codex/research/compass-loop-v2`)
  - `pretrain-h-ffn-seed0`: parent=`718c7809b0935a11f584d286918c9b6561986ff9` (`codex/research/compass-loop-v2`), mjepa=`ce88fa2cf681361c9a92d8fd721e439108a76928` (`codex/research/compass-loop-v2`), vit=`08088f0a60e3ac12e7c1d7a0a41790a28a761b6f` (`codex/research/compass-loop-v2`)
  - `pretrain-i-norms-seed0`: parent=`718c7809b0935a11f584d286918c9b6561986ff9` (`codex/research/compass-loop-v2`), mjepa=`ce88fa2cf681361c9a92d8fd721e439108a76928` (`codex/research/compass-loop-v2`), vit=`08088f0a60e3ac12e7c1d7a0a41790a28a761b6f` (`codex/research/compass-loop-v2`)
- Phase: reference-promotion
- Winner: h-ffn
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-loop-v2/summary.json`; external_detail=True
- Conclusion: h-ffn met a promotion threshold against the fixed seed-0 baseline reference; paired AdamW confirmation was outside this Muon-only sweep.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-g-wide-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-26T11:45:38.025978+00:00; finished=2026-12-26T16:00:17.800314+00:00; terminal_event=e5b9c901-0f9b-4866-9b93-3e4c63393466; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-loop-v2/runs/pretrain-g-wide-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/4f4be0c5); checkpoint=retained; metrics=peak_accuracy=0.927200, final_accuracy=0.926200, step_to_90=4350, step_to_95=6525, active_seconds_to_90=3841.052, active_seconds_to_95=5745.462, step_auc=0.850763, active_time_auc=0.815329, active_seconds_at_step_horizon=15256.486, cls_path_latency_median_ms=58.680319, cls_path_latency_p90_ms=59.758591; error=none
- `pretrain-h-ffn-seed0`: attempt=1; status=completed; decision=promoted; started=2026-12-26T11:45:38.007220+00:00; finished=2026-12-26T15:34:02.605123+00:00; terminal_event=ebc7975f-3e7b-472c-86ee-a0e0ad80b237; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-loop-v2/runs/pretrain-h-ffn-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/1683f761); checkpoint=retained; metrics=peak_accuracy=0.933400, final_accuracy=0.931600, step_to_90=4785, step_to_95=6525, active_seconds_to_90=3791.453, active_seconds_to_95=5155.115, step_auc=0.848418, active_time_auc=0.819751, active_seconds_at_step_horizon=13683.848, cls_path_latency_median_ms=35.263487, cls_path_latency_p90_ms=36.153343; error=none
- `pretrain-i-norms-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-26T15:34:14.664096+00:00; finished=2026-12-26T18:23:56.012448+00:00; terminal_event=b885c067-4b48-4c74-b176-e83633634f8d; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-loop-v2/runs/pretrain-i-norms-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/83b4761a); checkpoint=retained; metrics=peak_accuracy=0.917600, final_accuracy=0.917600, step_to_90=5220, step_to_95=7395, active_seconds_to_90=3080.377, active_seconds_to_95=4346.807, step_auc=0.838412, active_time_auc=0.836866, active_seconds_at_step_horizon=10160.979, cls_path_latency_median_ms=35.489792, cls_path_latency_p90_ms=36.183041; error=none
<!-- autoresearch-operation:{"content_sha256":"dc1461500fc5312a74c5740445270efab08f4cd49813846e22f0e29030ac563a","operation_id":"compass-loop-v2-results"} -->

### compass-loop-v2 results

H cleared the two accuracy gates against A. I cleared them against D only.
All models used initialization D and four independent predictor layers.
A and D are saved controls. Seed 0 is a screen. No official test or extra seeds.

| Case | Encoder M | Predictor M | Peak % | Final % | Time to 87.685%, min | Full min | Peak GiB | Optimizer ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 30.207 | 9.784 | 92.86 | 92.56 | 52.25 | 172.62 | 8.74 | 18.27 |
| D | 15.999 | 9.784 | 91.50 | 91.14 | 81.07 | 170.10 | 8.47 | 12.31 |
| H | 30.180 | 9.784 | 93.34 | 93.16 | 85.92 | 228.06 | 11.34 | 16.53 |
| G | 30.182 | 18.551 | 92.72 | 92.62 | 95.76 | 254.27 | 11.91 | 19.31 |
| I | 16.028 | 9.784 | 91.76 | 91.76 | 72.45 | 169.35 | 8.47 | 12.25 |

All training checkpoints and sampled metrics were finite. There were no sampled
JEPA loss spikes. Optimizer states used 161393920, 197015296 and 104703616 bytes
for H, G and I respectively. H improved final accuracy by 0.60 points at 32.1%
more active time. I improved by 0.62 points over D with 28416 extra parameters.

On the 5000 validation images with the EMA encoder and frozen online classifier,
three H passes scored 92.58% at 155.21 µs/image. Four scored 93.16% at 185.78 µs.
The saved A replay scored 92.54% at 112.26 µs. I lost early-exit quality at one
pass, scoring 48.38% versus D at 65.58%. Full-depth replays varied from the training
measurements by at most two images. Timings are median over three synchronized
GPU 2 sweeps at 250 W, BF16 autocast and batches of 512 already on device.

Keep A for efficiency. A further hypothesis is that progressive training of H,
with one extra pass every 100 epochs and a gradual increase in residual gain,
can preserve the accuracy improvement while reducing training time.
<!-- autoresearch-operation:{"content_sha256":"c0a7830e8fbc51aed3dd4428bee7512f66013b9d853a9781b279b2d3e309c3e1","operation_id":"compass-loop-v3-plan"} -->

## compass-loop-v3 plan

Compare J with H, K with H and L with J and K. Retain A as the independent
control. Use initialization D, NorMuon and the original predictor. Train each
case for 400 epochs on seed 0. For K and L add a pass at epochs 100, 200 and
300 (zero-based). Ramp each new pass over ten epochs on both encoders.
Evaluate training time, accuracy, fixed time to 87.685% and inference costs.
Keep all artifacts. Do not use the official test.
<!-- autoresearch-operation:{"content_sha256":"ac65bde23df538740eede64a5e52093a7f9f02d98c8572020897a87b09f772e1","operation_id":"5fe75ba77216f00ea555a00b4515843d"} -->

<!-- study:compass-loop-v3:phase:reference-promotion -->
## compass-loop-v3

- Question: Can progressive training reduce the cost of H while retaining its accuracy? Do pass-specific norms help?
- Hypothesis: J improves peak and final accuracy over H. K and L reduce active training time versus H and J respectively while losing at most 0.3 points peak and 0.5 points final.
- Mechanisms and exact changes:
  - `d-orthogonal`: Mechanism: Twelve independent blocks. Changes: not recorded.
  - `j-norms`: Mechanism: H with separate pass norms and LayerScale at fixed depth. Changes: H with separate pass norms and LayerScale at fixed depth.
  - `k-progressive`: Mechanism: H with shared norms. Add a pass every 100 epochs and ramp its residual gain from zero to one over 10 epochs. Changes: H with shared norms. Add a pass every 100 epochs and ramp its residual gain from zero to one over 10 epochs.
  - `l-combined`: Mechanism: J with the same progressive schedule as K. Changes: J with the same progressive schedule as K.
- Launch code provenance:
  - `pretrain-j-norms-seed0`: parent=`78b0c33197a9157d46aafe7a95fa34f1e146e520` (`codex/research/compass-loop-v3`), mjepa=`aed5dd4f51273dfbfea4e6df002b627c4b8dc665` (`codex/research/compass-loop-v3`), vit=`b019e6529bd7548e88871975739da5e3a792e1fc` (`codex/research/compass-loop-v3`)
  - `pretrain-k-progressive-seed0`: parent=`78b0c33197a9157d46aafe7a95fa34f1e146e520` (`codex/research/compass-loop-v3`), mjepa=`aed5dd4f51273dfbfea4e6df002b627c4b8dc665` (`codex/research/compass-loop-v3`), vit=`b019e6529bd7548e88871975739da5e3a792e1fc` (`codex/research/compass-loop-v3`)
  - `pretrain-l-combined-seed0`: parent=`78b0c33197a9157d46aafe7a95fa34f1e146e520` (`codex/research/compass-loop-v3`), mjepa=`aed5dd4f51273dfbfea4e6df002b627c4b8dc665` (`codex/research/compass-loop-v3`), vit=`b019e6529bd7548e88871975739da5e3a792e1fc` (`codex/research/compass-loop-v3`)
- Phase: reference-promotion
- Winner: j-norms
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-loop-v3/summary.json`; external_detail=True
- Conclusion: j-norms met a promotion threshold against the fixed seed-0 baseline reference; paired AdamW confirmation was outside this Muon-only sweep.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-j-norms-seed0`: attempt=1; status=completed; decision=promoted; started=2026-12-26T18:38:32.688670+00:00; finished=2026-12-26T22:27:44.108907+00:00; terminal_event=81dae9dd-4268-44ec-b3c2-0245191ff972; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-loop-v3/runs/pretrain-j-norms-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/f49c25ff); checkpoint=retained; metrics=peak_accuracy=0.934000, final_accuracy=0.933800, step_to_90=4350, step_to_95=6090, active_seconds_to_90=3463.450, active_seconds_to_95=4832.198, step_auc=0.854398, active_time_auc=0.828438, active_seconds_at_step_horizon=13730.327, cls_path_latency_median_ms=35.350529, cls_path_latency_p90_ms=36.131840; error=none
- `pretrain-k-progressive-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-26T18:38:32.702325+00:00; finished=2026-12-26T21:49:39.213648+00:00; terminal_event=d72e0d29-511b-4a4b-9b34-888a64829272; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-loop-v3/runs/pretrain-k-progressive-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/d401e009); checkpoint=retained; metrics=peak_accuracy=0.910600, final_accuracy=0.907600, step_to_90=6090, step_to_95=10005, active_seconds_to_90=3402.653, active_seconds_to_95=5911.623, step_auc=0.820862, active_time_auc=0.824671, active_seconds_at_step_horizon=11445.938, cls_path_latency_median_ms=34.727936, cls_path_latency_p90_ms=35.468288; error=none
- `pretrain-l-combined-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-26T21:49:46.329081+00:00; finished=2026-12-27T01:00:03.775722+00:00; terminal_event=9e631af7-6e23-4f1e-9f9d-93062ca36d04; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-loop-v3/runs/pretrain-l-combined-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/5d506e00); checkpoint=retained; metrics=peak_accuracy=0.919400, final_accuracy=0.913600, step_to_90=5655, step_to_95=8265, active_seconds_to_90=3141.273, active_seconds_to_95=4728.286, step_auc=0.827125, active_time_auc=0.830958, active_seconds_at_step_horizon=11396.675, cls_path_latency_median_ms=34.989056, cls_path_latency_p90_ms=35.779583; error=none
<!-- autoresearch-operation:{"content_sha256":"ead8f7dabb8f3ee231290597e8dcebd71d24eac9e4009aa7bc78bc2ef422385d","operation_id":"compass-loop-v3-interpretation"} -->

### Interpretation of compass-loop-v3

All runs used NorMuon and initialization D. The automatic optimizer comparison
wording above is generic. This study varied depth and normalization only.
All 40 validations and 348 optimizer samples per run were finite. No sampled
JEPA loss exceeded twice its preceding 20-sample median after warmup. The
official test was unused. GPUs 1 and 2 were capped at 250 W.

| Seed 0 | Peak % | Final % | Minutes to 87.685% | Active minutes | Mean blocks |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 92.86 | 92.56 | 52.25 | 172.62 | 12 |
| H | 93.34 | 93.16 | 85.92 | 228.06 | 12 |
| J | 93.40 | 93.38 | 80.54 | 228.84 | 12 |
| K | 91.06 | 90.76 | 98.53 | 190.77 | 9 |
| L | 91.94 | 91.36 | 78.80 | 189.94 | 9 |

J improved peak and final accuracy over H on this seed. K and L saved 16.4%
and 17.0% versus H and J but lost 2.40 and 2.02 final points. L dipped below
target at epoch 200 after first crossing at epoch 190. All three used about
11.34 GiB peak allocation. Optimizer state used 161621632 bytes for J and L
and 161393920 for K. No checkpoints were deleted.

The EMA replay used the frozen final probe on 5000 validation images with
BF16 autocast. Median over three synchronized GPU 2 sweeps with batches of 512
gave about 91, 124, 155 and 185 microseconds per image for passes 1 through 4.
J scored 39.14, 85.30, 92.38 and 93.40 percent. K scored 79.70, 88.58, 90.30
and 90.74. L scored 79.62, 89.02, 90.76 and 91.38. The existing probe can
underestimate early representation quality. A separate H replay on GPU 1
scored 93.16, 93.26 and 93.22 at four, five and six passes.

Next hypothesis for a separate study. A frozen four-pass teacher can improve
two-pass accuracy over matched continuation by supervising visible tokens and
CLS at early exits. Compare final and next-pass targets with fresh exit probes.
<!-- autoresearch-operation:{"content_sha256":"a5306e2a47a6f2313c8632ba555d5e4c8654875b488809d0fb9dacd21b293a9e","operation_id":"compass-loop-v4-plan"} -->

## compass-loop-v4 plan

Use a two-pass student and evaluate the two-pass EMA exit on all runs.
M predicts T2 from S2. N, O and P predict (T4,T4), (T2,T3) and (T2,T4)
from (S1,S2) with equal weights. Require a final gain over M and at least
92.58% final validation to meet the scientific target. Use the standard
promotion rules separately. Retain all artifacts. No official test.
<!-- autoresearch-operation:{"content_sha256":"b2e1b4293cad7c258a5a71068e91a5321e1208a576bd7b81c271f062a13d1419","operation_id":"be6d28823a5c8d07fa268c638ae6fb47"} -->

<!-- study:compass-loop-v4:phase:screened -->
## compass-loop-v4

- Question: Can deeper online EMA targets improve two-pass inference from scratch?
- Hypothesis: At least one cross-depth variant improves final two-pass validation over M and reaches 92.58% final accuracy.
- Mechanisms and exact changes:
  - `m-control`: Mechanism: Predict T2 from S2 only. Changes: Predict T2 from S2 only.
  - `n-final`: Mechanism: Predict T4 from S1 and S2. Changes: Predict T4 from S1 and S2.
  - `o-next`: Mechanism: Predict T2 from S1 and T3 from S2. Changes: Predict T2 from S1 and T3 from S2.
  - `p-hybrid`: Mechanism: Predict T2 from S1 and T4 from S2. Changes: Predict T2 from S1 and T4 from S2.
- Launch code provenance:
  - `pretrain-m-control-seed0`: parent=`9dee30ba7d4d6ce58443bf9209f9560627a94cd5` (`codex/research/compass-loop-v4`), mjepa=`08d6c2a148b18a3f56052a43b442df899b7268a6` (`codex/research/compass-loop-v4`), vit=`b019e6529bd7548e88871975739da5e3a792e1fc` (`codex/research/compass-loop-v4`)
  - `pretrain-n-final-seed0`: parent=`9dee30ba7d4d6ce58443bf9209f9560627a94cd5` (`codex/research/compass-loop-v4`), mjepa=`08d6c2a148b18a3f56052a43b442df899b7268a6` (`codex/research/compass-loop-v4`), vit=`b019e6529bd7548e88871975739da5e3a792e1fc` (`codex/research/compass-loop-v4`)
  - `pretrain-o-next-seed0`: parent=`9dee30ba7d4d6ce58443bf9209f9560627a94cd5` (`codex/research/compass-loop-v4`), mjepa=`08d6c2a148b18a3f56052a43b442df899b7268a6` (`codex/research/compass-loop-v4`), vit=`b019e6529bd7548e88871975739da5e3a792e1fc` (`codex/research/compass-loop-v4`)
  - `pretrain-p-hybrid-seed0`: parent=`9dee30ba7d4d6ce58443bf9209f9560627a94cd5` (`codex/research/compass-loop-v4`), mjepa=`08d6c2a148b18a3f56052a43b442df899b7268a6` (`codex/research/compass-loop-v4`), vit=`b019e6529bd7548e88871975739da5e3a792e1fc` (`codex/research/compass-loop-v4`)
- Phase: screened
- Winner: p-hybrid
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-loop-v4/summary.json`; external_detail=True
- Conclusion: p-hybrid qualified at seed 0. No replication or supervised evaluation was scheduled.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-m-control-seed0`: attempt=3; status=completed; decision=baseline; started=2026-12-27T14:03:28.650782+00:00; finished=2026-12-27T15:14:47.886977+00:00; terminal_event=a8b0ecc6-d53d-4dd2-ba29-ba849ef651b5; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-loop-v4/runs/pretrain-m-control-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/83edd9ed); checkpoint=retained; metrics=peak_accuracy=0.889600, final_accuracy=0.889600, step_to_90=4785, step_to_95=10875, active_seconds_to_90=2995.210, active_seconds_to_95=6841.463, step_auc=0.799755, active_time_auc=0.798802, active_seconds_at_step_horizon=10830.899, cls_path_latency_median_ms=35.270144, cls_path_latency_p90_ms=36.165630; error=none
- `pretrain-n-final-seed0`: attempt=3; status=completed; decision=promoted; started=2026-12-27T14:03:28.673952+00:00; finished=2026-12-27T16:35:31.082687+00:00; terminal_event=ad557b9b-a73e-4e4c-899b-5e9d74ca40c5; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-loop-v4/runs/pretrain-n-final-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/dcf9cd91); checkpoint=retained; metrics=peak_accuracy=0.909200, final_accuracy=0.906200, step_to_90=3480, step_to_95=4785, active_seconds_to_90=3152.611, active_seconds_to_95=4319.466, step_auc=0.841092, active_time_auc=0.812088, active_seconds_at_step_horizon=15641.451, cls_path_latency_median_ms=34.614784, cls_path_latency_p90_ms=35.465218; error=none
- `pretrain-o-next-seed0`: attempt=1; status=completed; decision=promoted; started=2026-12-27T15:15:05.086168+00:00; finished=2026-12-27T19:28:06.150643+00:00; terminal_event=222e3274-eaa4-4d1a-840c-16e80d719af1; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-loop-v4/runs/pretrain-o-next-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/f9948bd4); checkpoint=retained; metrics=peak_accuracy=0.904400, final_accuracy=0.900400, step_to_90=3915, step_to_95=5220, active_seconds_to_90=3448.837, active_seconds_to_95=4579.907, step_auc=0.833772, active_time_auc=0.806029, active_seconds_at_step_horizon=15160.071, cls_path_latency_median_ms=35.415039, cls_path_latency_p90_ms=36.278271; error=none
- `pretrain-p-hybrid-seed0`: attempt=1; status=completed; decision=promoted; started=2026-12-27T16:35:40.020045+00:00; finished=2026-12-27T20:54:30.300001+00:00; terminal_event=9e74a541-b3e6-487f-8327-3555b23cde05; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-loop-v4/runs/pretrain-p-hybrid-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/8a8516b0); checkpoint=retained; metrics=peak_accuracy=0.910400, final_accuracy=0.910400, step_to_90=3480, step_to_95=4785, active_seconds_to_90=3134.314, active_seconds_to_95=4297.341, step_auc=0.842433, active_time_auc=0.814663, active_seconds_at_step_horizon=15510.071, cls_path_latency_median_ms=34.802689, cls_path_latency_p90_ms=35.546112; error=none
<!-- autoresearch-operation:{"content_sha256":"5bf5ac79a0255582a2eaf4fbdc8c8e9ca65b2c73345c2242e70f6c68d5b9758d","operation_id":"compass-loop-v4-interpretation"} -->

### Online cross-depth interpretation

| Seed 0 | Peak % | Final % | Minutes to 87.685% | Active min | Peak GiB | Ridge 1 / 2 passes % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H | 93.34 | 93.16 | 85.92 | 228.06 | 11.34 | 83.38 / 90.18 |
| J | 93.40 | 93.38 | 80.54 | 228.84 | 11.34 | 83.08 / 90.14 |
| M | 88.96 | 88.96 | 162.74 | 180.51 | 9.47 | 87.36 / 89.32 |
| N | 90.92 | 90.62 | 97.92 | 260.69 | 13.08 | 90.22 / 90.78 |
| O | 90.44 | 90.04 | 114.00 | 252.67 | 13.06 | 90.06 / 90.44 |
| P | 91.04 | 91.04 | 110.37 | 258.50 | 13.22 | 90.52 / 90.64 |

H and J used four passes for their online scores, M through P used two.
P won the screen but missed 92.58% by 1.54 points. No paired confirmation
or official test. All checkpoints retained. M and N resumed after the outage
at steps 10570 and 7264. Exclude the interrupted N sample at 7300 in favor
of its replay. Clocks include restart overhead after restoration but exclude
the outage and discarded steps. The failed launcher attempt performed no
updates. All four final checkpoints were finite. Each run had 40 validations,
348 unique 50-step samples and no sampled JEPA loss spikes. Each optimizer
state occupied 161393920 bytes.

Frozen CLS ridge probes used 45000 training images and a penalty of 0.01
times mean feature variance, evaluated on 5000 validation images. For P,
effective rank changed from 111.2 to 110.2 across the first two passes.
Successive mean cosine distances were 0.0304, 0.0055 and 0.0021. GPU 1
median BF16 inference at batch 512 took 92.3 and 125.8 microseconds per
image at one and two passes. Hitting the early-exit target may require
more capacity. The next screen tests sparse recurrent experts.
<!-- autoresearch-operation:{"content_sha256":"3791e53c0c88216e477b2a96c985d4f81e7e59e3c41179e1ffe8f9ba5576d2fc","operation_id":"compass-loop-v5-plan"} -->

## compass-loop-v5 plan

S combines J’s independent pass norms and LayerScale with P’s online cross-depth training from scratch.
Average visual and CLS prediction losses for S1→T2, S2→T4 and S4→T4. S3 receives gradients through S4.
Keep SIGReg and the online probe at pass two. Verify gradient coverage before optimizer updates.
Compare final two-pass validation against P (91.04%) and report the separate 92.58% target and training cost.
Use J as a four-pass reference. The extra objective precludes isolating normalization alone.
Run a one-epoch smoke check then 400 epochs at seed 0, one GPU at 250 W. Retain all artifacts. No official test.
<!-- autoresearch-operation:{"content_sha256":"24b30bb5ccdead5f443cb0e18e7377af5635fa1bdc368da556881ffe51178aeb","operation_id":"cad11320279e14d560f8a48c4c56b686"} -->

<!-- study:compass-loop-v5:phase:no-promotion -->
## compass-loop-v5

- Question: Can independently normalized passes with full-depth supervision improve the two-pass probe over P?
- Hypothesis: S improves final two-pass validation above P (91.04%). Track the 92.58% target separately.
- Mechanisms and exact changes:
  - `p-hybrid`: Mechanism: Predict T2 from S1 and T4 from S2. Changes: Predict T2 from S1 and T4 from S2.
  - `s-norms`: Mechanism: Give each recurrent pass independent norms and LayerScale. S4 trains S3 through the shared core. Changes: Use J normalization and LayerScale on four passes.; Average S1 to T2, S2 to T4 and S4 to T4. Keep the probe and SIGReg on pass two.
- Launch code provenance:
  - `pretrain-s-norms-seed0`: parent=`7b71610250b02f830a2d698451dcbe113eb425ae` (`codex/research/compass-loop-v5`), mjepa=`1231af45586417275e0668f2fa256ee740c81229` (`codex/research/compass-loop-v5`), vit=`b019e6529bd7548e88871975739da5e3a792e1fc` (`codex/research/compass-loop-v5`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-loop-v5/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-s-norms-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-28T01:37:33.179333+00:00; finished=2026-12-28T07:33:18.372060+00:00; terminal_event=280c2193-6173-4480-9e86-737c09676018; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-loop-v5/runs/pretrain-s-norms-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/fce16896); checkpoint=retained; metrics=peak_accuracy=0.901400, final_accuracy=0.892800, step_to_90=4350, step_to_95=7395, active_seconds_to_90=5366.056, active_seconds_to_95=9089.661, step_auc=0.833000, active_time_auc=0.809366, active_seconds_at_step_horizon=21324.423, cls_path_latency_median_ms=35.244032, cls_path_latency_p90_ms=36.239361; error=none
<!-- autoresearch-operation:{"content_sha256":"5317226d437d6978b0d53bb0ab530f99efb9ba82c193ad205936437a08953319","operation_id":"compass-loop-v5-conclusion"} -->

## S interpretation

Reject S at seed 0. The two-pass online probe peaked at 90.14% at epoch 280
and finished at 89.28%, below P by 1.76 points. J finished at 93.38% at four passes.
S reached 87.685% at 169.22 active minutes versus 110.37 for P. It took 355.41
minutes versus 258.50 and used 18.94 GiB versus 13.22. No sampled JEPA spikes
met the specified threshold. Maximum validation drawdown was 1.56 points.
All 194 student and 40 predictor normalization and LayerScale tensors had finite
nonzero gradient norms in the synthetic check and all 349 sampled updates.
The checkpoint restored at update 17400. Retain all artifacts. No official test.

Separate frozen EMA ridge probes trained on 45000 training images scored
88.42%, 89.36%, 89.70% and 89.86% on 5000 validation images. P scored
90.64% at two passes and J scored 93.00% at four. S took 125.3 and 186.6
microseconds per image at two and four passes on GPU 1 with BF16 and batch 512.
The extra passes recover only 0.50 points with separate readouts. Both the
extra S4 loss and independent norms changed. A matched shared-norm control
with the same three losses could test whether the training objective alone
reduces two-pass accuracy below P. No further run started.
<!-- autoresearch-operation:{"content_sha256":"9b5f114b47622b51fd76a69f88c2b9a795a0d07359e107afcf00c051bb9e623a","operation_id":"masked-jepa-v1-plan"} -->

## masked-jepa-v1 plan

Run the eight single-image seed-0 screens in research/MASKED.md in two linked
groups of four after eight one-epoch checks. A is a fresh EMA control. E–H use
the same A curve. Reject candidates that miss the frozen semantic, spatial,
stability or cost gates. Retain all artifacts. Stop for review after 40 epochs.
<!-- autoresearch-operation:{"content_sha256":"df0b89751e39d763c7d79e492cf423f146ced23f5567d3302bbb2d15e9bf529e","operation_id":"92fca576a5ef86e0b5a09791efae8b4e"} -->

<!-- study:masked-jepa-v1:phase:no-promotion -->
## masked-jepa-v1

- Question: Can a shared encoder preserve global and dense semantics without EMA or additional crops?
- Hypothesis: A teacher-free method meets the registered semantic and resource criteria in research/MASKED.md.
- Mechanisms and exact changes:
  - `a-ema`: Mechanism: EMA and partitioned prediction. Changes: EMA and partitioned prediction.
  - `b-shared`: Mechanism: Stopped online targets and partitioned prediction. Changes: Stopped online targets and partitioned prediction.
  - `c-align`: Mechanism: Align full and masked CLS instead of predicting from CLS. Changes: Align full and masked CLS instead of predicting from CLS.
  - `d-residual`: Mechanism: Center full visual targets. Changes: Center full visual targets.
- Launch code provenance:
  - `pretrain-a-ema-seed0`: parent=`b6774fd69e15370054a80af267d9ec4ddbaea01a` (`codex/research/masked-jepa-v1`), mjepa=`fe069592f62e95932ec665436895f33eb53a52d5` (`codex/research/masked-jepa-v1`), vit=`b019e6529bd7548e88871975739da5e3a792e1fc` (`codex/research/masked-jepa-v1`)
  - `pretrain-b-shared-seed0`: parent=`b6774fd69e15370054a80af267d9ec4ddbaea01a` (`codex/research/masked-jepa-v1`), mjepa=`fe069592f62e95932ec665436895f33eb53a52d5` (`codex/research/masked-jepa-v1`), vit=`b019e6529bd7548e88871975739da5e3a792e1fc` (`codex/research/masked-jepa-v1`)
  - `pretrain-c-align-seed0`: parent=`b6774fd69e15370054a80af267d9ec4ddbaea01a` (`codex/research/masked-jepa-v1`), mjepa=`fe069592f62e95932ec665436895f33eb53a52d5` (`codex/research/masked-jepa-v1`), vit=`b019e6529bd7548e88871975739da5e3a792e1fc` (`codex/research/masked-jepa-v1`)
  - `pretrain-d-residual-seed0`: parent=`b6774fd69e15370054a80af267d9ec4ddbaea01a` (`codex/research/masked-jepa-v1`), mjepa=`fe069592f62e95932ec665436895f33eb53a52d5` (`codex/research/masked-jepa-v1`), vit=`b019e6529bd7548e88871975739da5e3a792e1fc` (`codex/research/masked-jepa-v1`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/masked-jepa-v1/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-a-ema-seed0`: attempt=1; status=completed; decision=baseline; started=2026-12-28T10:34:54.346622+00:00; finished=2026-12-28T10:52:59.034523+00:00; terminal_event=06750006-e2bf-495d-94e4-f2885a773046; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/masked-jepa-v1/runs/pretrain-a-ema-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/a960bed1); checkpoint=retained; metrics=peak_accuracy=0.689400, final_accuracy=0.689400, step_to_90=1305, step_to_95=1740, active_seconds_to_90=812.422, active_seconds_to_95=1069.542, step_auc=0.574600, active_time_auc=0.552500, active_seconds_at_step_horizon=1069.542, cls_path_latency_median_ms=censored, cls_path_latency_p90_ms=censored; error=none
- `pretrain-b-shared-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-28T10:34:54.364118+00:00; finished=2026-12-28T10:52:41.155597+00:00; terminal_event=c709844f-3e00-45d6-8847-a9aee677eeb0; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/masked-jepa-v1/runs/pretrain-b-shared-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/dd2edc23); checkpoint=retained; metrics=peak_accuracy=0.484400, final_accuracy=0.484400, step_to_90=censored, step_to_95=censored, active_seconds_to_90=censored, active_seconds_to_95=censored, step_auc=0.400550, active_time_auc=0.386286, active_seconds_at_step_horizon=1051.887, cls_path_latency_median_ms=censored, cls_path_latency_p90_ms=censored; error=none
- `pretrain-c-align-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-28T10:52:47.909761+00:00; finished=2026-12-28T11:08:00.637686+00:00; terminal_event=8c239db6-37cc-4f3b-a097-5ff96cfe8285; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/masked-jepa-v1/runs/pretrain-c-align-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/862272c5); checkpoint=retained; metrics=peak_accuracy=0.216000, final_accuracy=0.100000, step_to_90=censored, step_to_95=censored, active_seconds_to_90=censored, active_seconds_to_95=censored, step_auc=0.172425, active_time_auc=0.174469, active_seconds_at_step_horizon=898.029, cls_path_latency_median_ms=censored, cls_path_latency_p90_ms=censored; error=none
- `pretrain-d-residual-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-28T10:53:06.708607+00:00; finished=2026-12-28T11:08:28.191676+00:00; terminal_event=3fa32354-c450-4fe3-b9ae-177c5b1c25ab; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/masked-jepa-v1/runs/pretrain-d-residual-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/be00addb); checkpoint=retained; metrics=peak_accuracy=0.141600, final_accuracy=0.100000, step_to_90=censored, step_to_95=censored, active_seconds_to_90=censored, active_seconds_to_95=censored, step_auc=0.112800, active_time_auc=0.112654, active_seconds_at_step_horizon=906.446, cls_path_latency_median_ms=censored, cls_path_latency_p90_ms=censored; error=none
<!-- autoresearch-operation:{"content_sha256":"f0e867b4bb4801a6511b5eca92c68ed48f21f7dd5ba478671d6e76545640b9ed","operation_id":"709ec06293819133c7b053ac1f278e70"} -->

<!-- study:masked-jepa-v1-pair:phase:no-promotion -->
## masked-jepa-v1-pair

- Question: Can a shared encoder preserve global and dense semantics without EMA or additional crops?
- Hypothesis: A teacher-free method meets the registered semantic and resource criteria in research/MASKED.md.
- Mechanisms and exact changes:
  - `a-ema`: Mechanism: EMA and partitioned prediction. Changes: EMA and partitioned prediction.
  - `e-pair`: Mechanism: Align disjoint views with stopped targets. Changes: Align disjoint views with stopped targets.
  - `f-centered`: Mechanism: Center opposite-view targets. Changes: Center opposite-view targets.
  - `g-grad`: Mechanism: Differentiate both sides of prediction. Changes: Differentiate both sides of prediction.
  - `h-fixed`: Mechanism: Predict fixed local signed gradients. Changes: Predict fixed local signed gradients.
- Launch code provenance:
  - `pretrain-e-pair-seed0`: parent=`a1abe7f696926f29518975b2ae540366b7b1f009` (`codex/research/masked-jepa-v1`), mjepa=`fe069592f62e95932ec665436895f33eb53a52d5` (`codex/research/masked-jepa-v1`), vit=`b019e6529bd7548e88871975739da5e3a792e1fc` (`codex/research/masked-jepa-v1`)
  - `pretrain-f-centered-seed0`: parent=`a1abe7f696926f29518975b2ae540366b7b1f009` (`codex/research/masked-jepa-v1`), mjepa=`fe069592f62e95932ec665436895f33eb53a52d5` (`codex/research/masked-jepa-v1`), vit=`b019e6529bd7548e88871975739da5e3a792e1fc` (`codex/research/masked-jepa-v1`)
  - `pretrain-g-grad-seed0`: parent=`a1abe7f696926f29518975b2ae540366b7b1f009` (`codex/research/masked-jepa-v1`), mjepa=`fe069592f62e95932ec665436895f33eb53a52d5` (`codex/research/masked-jepa-v1`), vit=`b019e6529bd7548e88871975739da5e3a792e1fc` (`codex/research/masked-jepa-v1`)
  - `pretrain-h-fixed-seed0`: parent=`a1abe7f696926f29518975b2ae540366b7b1f009` (`codex/research/masked-jepa-v1`), mjepa=`fe069592f62e95932ec665436895f33eb53a52d5` (`codex/research/masked-jepa-v1`), vit=`b019e6529bd7548e88871975739da5e3a792e1fc` (`codex/research/masked-jepa-v1`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/masked-jepa-v1-pair/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-e-pair-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-28T11:08:56.518833+00:00; finished=2026-12-28T11:27:06.964958+00:00; terminal_event=1f752100-061c-49ac-b903-f188c20a9a87; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/masked-jepa-v1-pair/runs/pretrain-e-pair-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/98eb2e76); checkpoint=retained; metrics=peak_accuracy=0.262400, final_accuracy=0.157800, step_to_90=censored, step_to_95=censored, active_seconds_to_90=censored, active_seconds_to_95=censored, step_auc=0.233025, active_time_auc=0.234772, active_seconds_at_step_horizon=1075.601, cls_path_latency_median_ms=censored, cls_path_latency_p90_ms=censored; error=none
- `pretrain-f-centered-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-28T11:08:56.538357+00:00; finished=2026-12-28T11:27:00.003555+00:00; terminal_event=b116006a-6e19-4990-afd6-be1a36585fa0; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/masked-jepa-v1-pair/runs/pretrain-f-centered-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/db9a5266); checkpoint=retained; metrics=peak_accuracy=0.267000, final_accuracy=0.126000, step_to_90=censored, step_to_95=censored, active_seconds_to_90=censored, active_seconds_to_95=censored, step_auc=0.206175, active_time_auc=0.208522, active_seconds_at_step_horizon=1068.366, cls_path_latency_median_ms=censored, cls_path_latency_p90_ms=censored; error=none
- `pretrain-g-grad-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-28T11:27:08.421076+00:00; finished=2026-12-28T11:45:22.767980+00:00; terminal_event=bbef3456-5c81-4eea-9a85-2572580d971a; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/masked-jepa-v1-pair/runs/pretrain-g-grad-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/c11fd57a); checkpoint=retained; metrics=peak_accuracy=0.234200, final_accuracy=0.204400, step_to_90=censored, step_to_95=censored, active_seconds_to_90=censored, active_seconds_to_95=censored, step_auc=0.220525, active_time_auc=0.221221, active_seconds_at_step_horizon=1079.381, cls_path_latency_median_ms=censored, cls_path_latency_p90_ms=censored; error=none
- `pretrain-h-fixed-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-28T11:27:08.453868+00:00; finished=2026-12-28T11:45:11.491657+00:00; terminal_event=09107a0b-1df5-4384-b42e-4ae7cdbcddec; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/masked-jepa-v1-pair/runs/pretrain-h-fixed-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/01b64961); checkpoint=retained; metrics=peak_accuracy=0.338600, final_accuracy=0.326600, step_to_90=censored, step_to_95=censored, active_seconds_to_90=censored, active_seconds_to_95=censored, step_auc=0.310575, active_time_auc=0.309866, active_seconds_at_step_horizon=1067.424, cls_path_latency_median_ms=censored, cls_path_latency_p90_ms=censored; error=none
<!-- autoresearch-operation:{"content_sha256":"e0160ca82f9c991d79ce671b70a0ee678ad2e4fd7d2ce8c1c8cda699fb18da8d","operation_id":"masked-jepa-v1-final"} -->

## Masked JEPA screening decision

Retain A. No candidate passes the preregistered gates. All eight seed-0
runs completed 1740 updates. All checkpoints restored. Retain the weights
and diagnostics. No official test, replication or longer run.

| Case | Online % | Frozen CLS % | Frozen visual % | Flip retrieval % | Active min | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 68.94 | 74.14 | 75.32 | 19.32 | 17.83 | 8.69 |
| B | 48.44 | 54.14 | 57.20 | 19.26 | 17.53 | 8.42 |
| C | 10.00 | 50.76 | 52.16 | 4.93 | 14.97 | 7.17 |
| D | 10.00 | 42.14 | 43.22 | 7.05 | 15.11 | 7.16 |
| E | 15.78 | 32.58 | 48.50 | 0.08 | 17.93 | 12.26 |
| F | 12.60 | 34.70 | 50.24 | 0.03 | 17.81 | 12.26 |
| G | 20.44 | 24.50 | 43.74 | 16.78 | 17.99 | 12.30 |
| H | 32.66 | 37.94 | 64.26 | 16.19 | 17.79 | 12.22 |

A's EMA scored 70.12% online, 73.80% frozen CLS and 74.90% frozen visual.
Only A reached 62.046% and 65.493%, at steps 1305 and 1740. The common
time horizon was 898.03 seconds. See research/diagnostics/masked-jepa-v1
for paired differences, timings and layerwise diagnostics.

B saved 17.66 seconds at a loss of 20.00 points in frozen CLS. C and D
had chance online performance and very low feature scale. Their frozen
probes still recovered information. Complementary E saved 29.5 ms of encoder
forward time but added 43.1 ms of backward time per microbatch versus A.
E and F favored absolute position after flipping. Their matched-minus-
unrelated cosine gaps were 0.0165 and 0.0052 versus 0.3343 for A. G
collapsed spatially. H improved frozen visual accuracy over E by 15.76
points but remained 11.06 points behind A. A future test could isolate
alignment from removal of partitioned prediction with the same stopped
full-image online targets as B. T–V remain deferred.
<!-- autoresearch-operation:{"content_sha256":"8bec4557bc3dc39f6c8c517d704688bf99b75ae22c7cd782a807c1232d32f41f","operation_id":"compass-loop-v6-plan"} -->

## compass-loop-v6 plan

Run U and V together, then T, after three single-epoch checks. All three
use initialization D, EMA JEPA, Compass, the 1536-wide four-block predictor,
hybrid NorMuon, 400 epochs, seed 0 and two GPUs at 250 W. No official test.
T tests whether independent blocks improve over J at matched arithmetic.
U and V each use eight unique blocks and twelve executions. V moves two
independent blocks from the prefix to the output stage. Compare V to U
on final and frozen visual accuracy. Check if either finishes within 0.5
points of A, and report I as the smaller reference. Evaluate frozen EMA
and online encoders at effective blocks 8 and 12 with the masked-study
ridge, nearest-centroid and horizontal-flip diagnostics. Retain all artifacts.
<!-- autoresearch-operation:{"content_sha256":"bf5e9acccfe1075c493650924cc5f560a67487c76d9768f305e791e48baa038e","operation_id":"b734d669fde7ef5986cb57d7e487dcbc"} -->

<!-- study:compass-loop-v6:phase:no-promotion -->
## compass-loop-v6

- Question: At matched encoder arithmetic, what does sharing cost versus T? Does placing two independent blocks after the core improve on U?
- Hypothesis: T improves final accuracy over J. V improves final and frozen visual accuracy over U. At least one of U and V finishes within 0.5 points of A.
- Mechanisms and exact changes:
  - `d-orthogonal`: Mechanism: Twelve independent blocks. Changes: not recorded.
  - `u-prefix`: Mechanism: Six prefix blocks followed by a two-block core repeated three times. Changes: Six prefix blocks followed by a two-block core repeated three times.
  - `v-suffix`: Mechanism: Four prefix blocks, a two-block core repeated three times and two independent output blocks. Changes: Four prefix blocks, a two-block core repeated three times and two independent output blocks.
  - `t-wide`: Mechanism: Twelve independent blocks with FFN 3584 and predictor FFN 1536. Changes: Twelve independent blocks with FFN 3584 and predictor FFN 1536.
- Launch code provenance:
  - `pretrain-t-wide-seed0`: parent=`d86e4b1ec31603c9fd4f34db0918462f5f47fc9c` (`codex/research/compass-loop-v6`), mjepa=`fe069592f62e95932ec665436895f33eb53a52d5` (`codex/research/compass-loop-v6`), vit=`bec2549c8c0f9f43fbf257623b9e8b0ce631d173` (`codex/research/compass-loop-v6`)
  - `pretrain-u-prefix-seed0`: parent=`d86e4b1ec31603c9fd4f34db0918462f5f47fc9c` (`codex/research/compass-loop-v6`), mjepa=`fe069592f62e95932ec665436895f33eb53a52d5` (`codex/research/compass-loop-v6`), vit=`bec2549c8c0f9f43fbf257623b9e8b0ce631d173` (`codex/research/compass-loop-v6`)
  - `pretrain-v-suffix-seed0`: parent=`d86e4b1ec31603c9fd4f34db0918462f5f47fc9c` (`codex/research/compass-loop-v6`), mjepa=`fe069592f62e95932ec665436895f33eb53a52d5` (`codex/research/compass-loop-v6`), vit=`bec2549c8c0f9f43fbf257623b9e8b0ce631d173` (`codex/research/compass-loop-v6`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-loop-v6/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-t-wide-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-28T16:10:46.584955+00:00; finished=2026-12-28T20:03:12.490217+00:00; terminal_event=3d301178-6ae7-4ae7-9345-3a27f0934655; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-loop-v6/runs/pretrain-t-wide-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/7b8425e9); checkpoint=retained; metrics=peak_accuracy=0.925400, final_accuracy=0.920200, step_to_90=3915, step_to_95=5655, active_seconds_to_90=3177.449, active_seconds_to_95=4560.964, step_auc=0.859900, active_time_auc=0.835137, active_seconds_at_step_horizon=13924.138, cls_path_latency_median_ms=34.830336, cls_path_latency_p90_ms=35.789825; error=none
- `pretrain-u-prefix-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-28T13:20:29.764188+00:00; finished=2026-12-28T16:12:09.960226+00:00; terminal_event=12aa140b-9bcc-4f95-9b3d-d2af501efe48; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-loop-v6/runs/pretrain-u-prefix-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/90843e3c); checkpoint=retained; metrics=peak_accuracy=0.918400, final_accuracy=0.917600, step_to_90=4785, step_to_95=7830, active_seconds_to_90=2850.841, active_seconds_to_95=4641.690, step_auc=0.840202, active_time_auc=0.838251, active_seconds_at_step_horizon=10279.550, cls_path_latency_median_ms=35.218927, cls_path_latency_p90_ms=36.009983; error=none
- `pretrain-v-suffix-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-28T13:20:29.783750+00:00; finished=2026-12-28T16:10:39.474781+00:00; terminal_event=4d628f6e-f74d-4834-be07-9ee329aa787d; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-loop-v6/runs/pretrain-v-suffix-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/d72c2571); checkpoint=retained; metrics=peak_accuracy=0.913800, final_accuracy=0.913800, step_to_90=4350, step_to_95=6960, active_seconds_to_90=2571.702, active_seconds_to_95=4091.575, step_auc=0.839040, active_time_auc=0.837731, active_seconds_at_step_horizon=10189.402, cls_path_latency_median_ms=34.622976, cls_path_latency_p90_ms=35.395584; error=none
<!-- autoresearch-operation:{"content_sha256":"51b1cfe911387e322b5e2f589e4d202e34164754f8e2cfc65cc3d869b5a7af3d","operation_id":"compass-loop-v6-conclusion"} -->

## compass-loop-v6 interpretation

[Results and paired diagnostics](diagnostics/compass-loop-v6/README.md). Reject all three seed-0 hypotheses.
T lost 1.36 final points to compute-matched J at essentially equal inference time.
V gained 0.30 EMA visual points over U but lost 0.38 final points and 12.01 flip retrieval points.
U and V missed A by 0.80 and 1.18 final points. All three failed the generic promotion rule.
The layer-12 EMA visual gap between J and A was only 0.04 points, despite a 43.89-point
flip advantage. Keep A for fast convergence. A future test could check whether J retains
its correspondence advantage over A on additional seeds with comparable frozen visual accuracy.
No extension or official test was run. All checkpoints were retained.
<!-- autoresearch-operation:{"content_sha256":"e563f463650267d0152125691e862c79ab0ed99e5c13063742506f1e524db74d","operation_id":"j-label-free-exits-v1-conclusion"} -->

## Frozen J label-free exits v1

[Protocol, findings and paired results](diagnostics/j-label-free-exits-v1/README.md). Post-hoc analysis of J seed 0 on 2026-12-28, 21:41–21:47 UTC. Parent base 06fba42, cache 40253e0, fitting a5c3a49, timing f45fb21, evaluation 372c2c6, adapter controls 6a31ea7. Original locked ViT bec2549 and MJEPA fe06959. GPUs 1 and 2 at 250 W. Training read cached features only. No new pretraining, official test or extension. Retain all files under /mnt/data/j-label-free-exits-v1.

All 27 main operating points and eight matched adapter controls completed. Reject the G/H matching hypothesis and promote none. I reached 91.70% versus 93.22% for supervised confidence near 2.29 loops, a paired difference of −1.52 points (approximate 95% interval −2.03 to −1.01). G returned stronger flip correspondence but routed 99.32% of inputs to loops two and three. H did not improve on G. S with identical adapters reached 92.82% fixed CLS, 92.64% visual and 79.80% flip correspondence at 140.34 µs/image. A future test could train a label-free estimator of the marginal reduction in feature error from one additional iteration and compare it with E at matched time.
<!-- autoresearch-operation:{"content_sha256":"46b9ae5009c51eeaafd428132ac8075e17b1cd7474a615d238e86f29fee97ee6","operation_id":"j-label-free-exits-v2-conclusion"} -->
## Frozen J label-free exits v2

[Protocol and measurements](diagnostics/j-label-free-exits-v2/README.md). Frozen seed-0 J, 2026-12-28 UTC. All four policies completed with the original adapters. No policy met all promotion criteria. At the 2.29-loop target J achieved 91.68% classification and 85.11% flip matching in 141.2 µs per image. Supervised confidence achieved 93.22% and 79.80% in 139.9 µs. Retain J for spatial evaluation. Larger grids measure timing only.
<!-- autoresearch-operation:{"content_sha256":"cadfde68771e764f2b5cdc34026c6edca9ad62c929b49a86d5c37a9c01b66cc0","operation_id":"fc7f847ad6700aa704d5040fc66db8c9"} -->

<!-- study:compass-exits-v1-smoke:phase:no-promotion -->
## compass-exits-v1-smoke

- Question: Does direct same-view alignment improve the first two exits without harming the fourth?
- Hypothesis: Both variants complete a finite cycle with positive alignment loss and restorable checkpoints.
- Mechanisms and exact changes:
  - `cls`: Mechanism: Average cosine distance from exits 1-3 to detached exit 4 on the same context. CLS weight 0.1 and patch weight 0.0. Changes: Average cosine distance from exits 1-3 to detached exit 4 on the same context. CLS weight 0.1 and patch weight 0.0.
  - `dense`: Mechanism: Average cosine distance from exits 1-3 to detached exit 4 on the same context. CLS weight 0.1 and patch weight 0.1. Changes: Average cosine distance from exits 1-3 to detached exit 4 on the same context. CLS weight 0.1 and patch weight 0.1.
- Launch code provenance:
  - `pretrain-cls-seed0`: parent=`4220b49fd40daa6157eceaff96e1c3c13f82c220` (`codex/research/compass-exits-v1`), mjepa=`5326fe60da4e91df4ba3ca47cf572e7cfda29b42` (`codex/research/compass-exits-v1`), vit=`bec2549c8c0f9f43fbf257623b9e8b0ce631d173` (`codex/research/compass-loop-v6`)
  - `pretrain-dense-seed0`: parent=`4220b49fd40daa6157eceaff96e1c3c13f82c220` (`codex/research/compass-exits-v1`), mjepa=`5326fe60da4e91df4ba3ca47cf572e7cfda29b42` (`codex/research/compass-exits-v1`), vit=`bec2549c8c0f9f43fbf257623b9e8b0ce631d173` (`codex/research/compass-loop-v6`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-exits-v1-smoke/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-cls-seed0`: attempt=1; status=completed; decision=baseline; started=2026-12-28T22:50:42.064965+00:00; finished=2026-12-28T22:52:01.498742+00:00; terminal_event=94298cce-80b1-406b-b6ac-4d47a4270175; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-exits-v1-smoke/runs/pretrain-cls-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/628b3624); checkpoint=retained; metrics=peak_accuracy=0.245600, final_accuracy=0.245600, step_to_90=43, step_to_95=43, active_seconds_to_90=59.525, active_seconds_to_95=59.525, step_auc=0.245600, active_time_auc=0.245600, active_seconds_at_step_horizon=59.525, cls_path_latency_median_ms=35.214336, cls_path_latency_p90_ms=35.970047; error=none
- `pretrain-dense-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-28T22:50:42.087619+00:00; finished=2026-12-28T22:52:02.198468+00:00; terminal_event=24012706-d38e-45fb-8f57-526d6e088cf8; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-exits-v1-smoke/runs/pretrain-dense-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/8ba2cffe); checkpoint=retained; metrics=peak_accuracy=0.253400, final_accuracy=0.253400, step_to_90=43, step_to_95=43, active_seconds_to_90=59.912, active_seconds_to_95=59.912, step_auc=0.253400, active_time_auc=0.253400, active_seconds_at_step_horizon=59.912, cls_path_latency_median_ms=34.567680, cls_path_latency_p90_ms=35.787777; error=none
<!-- autoresearch-operation:{"content_sha256":"1c7c00de311542cc8e4e1a38890c4195b1bdce16238983fc6e58058db82c86b7","operation_id":"1eb5a9830884b4f436e589d2020c3a05"} -->

<!-- study:compass-exits-v1:phase:no-promotion -->
## compass-exits-v1

- Question: Does direct same-view alignment improve the first two exits without harming the fourth?
- Hypothesis: Mean frozen linear accuracy over exits one and two improves by at least one percentage point versus J. Exit four loses at most 0.5 points.
- Mechanisms and exact changes:
  - `j-norms`: Mechanism: H with separate pass norms and LayerScale at fixed depth. Changes: H with separate pass norms and LayerScale at fixed depth.
  - `cls`: Mechanism: Average cosine distance from exits 1-3 to detached exit 4 on the same context. CLS weight 0.1 and patch weight 0.0. Changes: Average cosine distance from exits 1-3 to detached exit 4 on the same context. CLS weight 0.1 and patch weight 0.0.
  - `dense`: Mechanism: Average cosine distance from exits 1-3 to detached exit 4 on the same context. CLS weight 0.1 and patch weight 0.1. Changes: Average cosine distance from exits 1-3 to detached exit 4 on the same context. CLS weight 0.1 and patch weight 0.1.
- Launch code provenance:
  - `pretrain-cls-seed0`: parent=`40c6d4736539e1ff0b9b4049ca62def47cee0861` (`codex/research/compass-exits-v1`), mjepa=`5326fe60da4e91df4ba3ca47cf572e7cfda29b42` (`codex/research/compass-exits-v1`), vit=`bec2549c8c0f9f43fbf257623b9e8b0ce631d173` (`codex/research/compass-loop-v6`)
  - `pretrain-dense-seed0`: parent=`40c6d4736539e1ff0b9b4049ca62def47cee0861` (`codex/research/compass-exits-v1`), mjepa=`5326fe60da4e91df4ba3ca47cf572e7cfda29b42` (`codex/research/compass-exits-v1`), vit=`bec2549c8c0f9f43fbf257623b9e8b0ce631d173` (`codex/research/compass-loop-v6`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-exits-v1/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-cls-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-28T22:52:51.225848+00:00; finished=2026-12-29T02:43:40.854350+00:00; terminal_event=8c738993-5cb3-4be4-9704-19faef9a2e4d; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-exits-v1/runs/pretrain-cls-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/62232730); checkpoint=retained; metrics=peak_accuracy=0.929200, final_accuracy=0.924400, step_to_90=3915, step_to_95=5655, active_seconds_to_90=3140.923, active_seconds_to_95=4517.474, step_auc=0.857708, active_time_auc=0.856113, active_seconds_at_step_horizon=13828.586, cls_path_latency_median_ms=35.087358, cls_path_latency_p90_ms=36.201473; error=none
- `pretrain-dense-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-28T22:52:51.254634+00:00; finished=2026-12-29T02:44:41.527071+00:00; terminal_event=00429869-756b-4049-81ca-b5f1ee3eeb58; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-exits-v1/runs/pretrain-dense-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/81e9a7bb); checkpoint=retained; metrics=peak_accuracy=0.922000, final_accuracy=0.919600, step_to_90=3480, step_to_95=6090, active_seconds_to_90=2812.840, active_seconds_to_95=4890.908, step_auc=0.858307, active_time_auc=0.856422, active_seconds_at_step_horizon=13889.855, cls_path_latency_median_ms=34.681856, cls_path_latency_p90_ms=35.395584; error=none
<!-- autoresearch-operation:{"content_sha256":"f809acea327abf0d65c5681686562d815c13130f59f971cbc0e5047e3e2dda78","operation_id":"compass-exits-v1-frozen-conclusion"} -->
## Direct exit alignment conclusion

[Matched frozen probes, spatial controls and inference timings](diagnostics/compass-exits-v1/README.md). Both candidates improved mean early CLS accuracy but failed the fourth-exit and spatial criteria. Dense at one pass reached 90.08% in 94.7 µs versus J at two passes with 90.10% in 125.3 µs. The corresponding flip scores were 29.71% and 76.52%. Keep J. Retain checkpoints and stop at seed 0. Future work could isolate alignment gradients in an exit readout.
<!-- autoresearch-operation:{"content_sha256":"a1ed6bb407fd7ac253ba562d1aff3e8b2bb1c4b6566272d85a06a2cbdda5037b","operation_id":"j-readout-v1-conclusion"} -->
## Frozen J exit readouts

[Plan, implementation and results](diagnostics/j-readout-v1/README.md). On 2026-12-29 the seed-0 frozen J study compared nonlinear readouts with locked prototype entropy and supervised confidence. At 2.336 loops the pooled adapter reached 92.12% with label-free routing versus 91.50% for linear. No candidate met all transfer and overhead criteria. A post-hoc 768-wide CLS plus patch mean probe reached 92.70% versus 93.08% with supervised confidence. Repeat that comparison before adoption. No backbone changes or official test use. Retain results under /mnt/data/j-readout-v1.
<!-- autoresearch-operation:{"content_sha256":"9288c032a86ec981e4a1306bcee16f5ffecd7861bf61ccb17e54eeb5bf0c1a63","operation_id":"j-compress-v1-conclusion"} -->
## Frozen J global compression

[Methods and results](diagnostics/j-compress-v1/README.md). Seed 0, 2026-12-29. At 2.336 loops averaging CLS and the patch mean gave 92.50% against 92.70% for concatenation and 92.90% for supervised confidence with averaging. A frozen final CLS probe instead favored ridge to final CLS at 92.14%. All projections used unlabeled cached features. Retain results locally. No extension or default changes.
<!-- autoresearch-operation:{"content_sha256":"c3a50bb6106e5ee7189935304059d59b49eece705c216b6725999f57427371ca","operation_id":"compass-loop-v7-plan"} -->
## compass-loop-v7 and compass-loop-v7-core plan

Compare W and X (asymmetric FFNs) and Y, Z and AA (visual injection, Q/V adapters and reordered execution) with the retained J checkpoint. Use the linked study specifications for thresholds. Each variant gets one smoke cycle and one 400-epoch seed-0 trial on GPUs 1 and 2 at 250 W. Measure exits after 6, 8, 10 and 12 blocks, including AA. Separate the label-free policy from supervised reference calibration. Keep all checkpoints for analysis.
<!-- autoresearch-operation:{"content_sha256":"91dbc341db47fb8e4bb5947fd0d89a20e99c29cf1c16950d4a86b630855636bf","operation_id":"compass-loop-v7-smoke-results"} -->
## compass-loop-v7 smoke results

All five one-epoch jobs completed 43 updates and restored the model, EMA, optimizer and schedule. Y changed all three gains. Z changed all 16 output factors. Smoke validation was W 24.80%, X 26.18%, Y 25.62%, Z 26.26% and AA 25.70%. These are mechanical checks only. Retain all five. J re-evaluation reproduced 92.50% at 2.336 passes with label-free routing and the averaged readout.
<!-- autoresearch-operation:{"content_sha256":"bb0b3f3789dee6ce94a9c4de81ed15e2fbc124aa46e267d167da01ed1641b0f1","operation_id":"compass-loop-v7-conclusion"} -->
## compass-loop-v7 and compass-loop-v7-core conclusions

[Results and diagnostics](diagnostics/compass-loop-v7/README.md). Five seed-0 candidates completed 400 epochs. Keep J. X finished 13% sooner but lost 1.22 final points. Y reached 93.50% frozen full-depth accuracy but lost 9.26 points of adaptive mirrored patch retrieval. W, Z and AA missed the quality thresholds. No promotion, official test, further trials or deletion. Retain all checkpoints.
<!-- autoresearch-operation:{"content_sha256":"e2c8371e210992b75a247caf190f0998ad8a0b4e1da26c70e9ef2df749646286","operation_id":"deploy-v1-conclusion"} -->
## deploy-v1 frozen A/J/T, shared heads and localized signal screen

[Report and evidence](diagnostics/deploy-v1/README.md). J3 reached 92.88% versus 92.92% for full A. Batch-32 fixed graph replay took 179 versus 135 µs/image. Only J H4 at exits 2–4 met both shared-head point margins. Localized sensitivity and localization bounds missed the safeguards. Retain A as the deployment baseline. Defer scaling and automatic exit. No new pretraining or fine-tuning.
<!-- autoresearch-operation:{"content_sha256":"2ea93e5b554ce8a7aa57d2f3852b972e7b45f447c5121a222c01c664415e33da","operation_id":"compass-gram-v1-plan"} -->

## compass-gram-v1, -control and -spatial

Test whether depth or time anchors improve J's local feature retention. Keep all J settings except Gram.
Seven 400-epoch seed-0 comparisons with saved J, no confirmation or official test. AD, AE and AF first,
then AB and AC, then AG and AH. Use corresponding -smoke studies before scientific execution.
AB freezes EMA at zero-based epoch 100, starts at 200 and refreshes at 300. Its two-epoch smoke
synchronizes and activates at index 1. Other smoke runs use one epoch. AC uses final EMA. AD uses
first EMA. AE uses first student. AF centers before normalization. AG uses the eight-connected visible
neighborhood. AH uses CKA. AF–AH use first EMA. Match final student context tokens only, detach targets,
unit weight throughout, no extra reference on AC–AH. No changes based on validation accuracy.
Use the saved deploy-v1 40k fit and 5k calibration order and disjoint 5k validation. Repeat independent
frozen CLS, mean and average probes, mirrored retrieval and H0 signal tests including weak and boundary
strata, matched sham negatives, sensitivity at calibrated 95% specificity, localization and perturbation
energy in mask. Use paired source-image intervals conditional on one seed. Seek at least +2 AUROC,
+3 sensitivity, +3 localization and +5 response concentration points at final exit with global loss at
most 0.3 points and visual loss at most 0.5. Require at most 5% active time overhead for lightweight
deployment candidates. Report harness reference promotion separately. Track time to 87.685%, active
time, memory and instability. J retained an inactive snapshot. Compare isolated overhead against a
disabled snapshot too. Protocol, dependencies, GPU 1/2 limits of 250 W and W&B manifests in linked
study specs. Retain all checkpoints. Stop on instability or recovery faults. No clinical inference.
<!-- autoresearch-operation:{"content_sha256":"38951982fe9b888b2d9e6f87a72f1229204abddcb73097def7b213a02e2b1490","operation_id":"d0e26643dcd246a123132cb6d11aa25c"} -->

<!-- study:compass-gram-v1-smoke:phase:no-promotion -->
## compass-gram-v1-smoke

- Question: Can patch geometry constraints retain localized information in J with minimal overhead?
- Hypothesis: Finite gradients, successful validation and exact restoration.
- Mechanisms and exact changes:
  - `ad-early`: Mechanism: Match final masked geometry to first-pass EMA features. Changes: Match final masked geometry to first-pass EMA features.
  - `ae-student`: Mechanism: Use detached first-pass masked student features. Changes: Use detached first-pass masked student features.
  - `af-centered`: Mechanism: Subtract the visible patch centroid on both branches before normalization. Changes: Subtract the visible patch centroid on both branches before normalization.
- Launch code provenance:
  - `pretrain-ad-early-seed0`: parent=`0fd7142b5c6b2f25b675aaf366e826d4c84c04c4` (`codex/research/compass-gram-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-ae-student-seed0`: parent=`0fd7142b5c6b2f25b675aaf366e826d4c84c04c4` (`codex/research/compass-gram-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-af-centered-seed0`: parent=`0fd7142b5c6b2f25b675aaf366e826d4c84c04c4` (`codex/research/compass-gram-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-gram-v1-smoke/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-ad-early-seed0`: attempt=1; status=completed; decision=baseline; started=2026-12-30T01:01:22.843842+00:00; finished=2026-12-30T01:02:45.536863+00:00; terminal_event=bd677e1e-e925-48c7-bc63-592b5303ed5d; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-gram-v1-smoke/runs/pretrain-ad-early-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/f4481708); checkpoint=retained; metrics=peak_accuracy=0.267400, final_accuracy=0.267400, step_to_90=43, step_to_95=43, active_seconds_to_90=62.529, active_seconds_to_95=62.529, step_auc=0.267400, active_time_auc=0.267400, active_seconds_at_step_horizon=62.529, cls_path_latency_median_ms=35.209728, cls_path_latency_p90_ms=36.178944; error=none
- `pretrain-ae-student-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-30T01:01:22.860142+00:00; finished=2026-12-30T01:02:45.687116+00:00; terminal_event=96adfa9d-456e-45ca-b1ea-b5d4b45a85a3; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-gram-v1-smoke/runs/pretrain-ae-student-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/27e43e09); checkpoint=retained; metrics=peak_accuracy=0.250800, final_accuracy=0.250800, step_to_90=43, step_to_95=censored, active_seconds_to_90=62.414, active_seconds_to_95=censored, step_auc=0.250800, active_time_auc=0.250800, active_seconds_at_step_horizon=62.414, cls_path_latency_median_ms=34.656256, cls_path_latency_p90_ms=35.580929; error=none
- `pretrain-af-centered-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-30T01:03:00.655816+00:00; finished=2026-12-30T01:04:23.787123+00:00; terminal_event=3cc68917-5d8f-4a98-b7bd-3e72b5cbfe5a; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-gram-v1-smoke/runs/pretrain-af-centered-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/6a8a3b13); checkpoint=retained; metrics=peak_accuracy=0.262000, final_accuracy=0.262000, step_to_90=43, step_to_95=43, active_seconds_to_90=63.374, active_seconds_to_95=63.374, step_auc=0.262000, active_time_auc=0.262000, active_seconds_at_step_horizon=63.374, cls_path_latency_median_ms=35.291649, cls_path_latency_p90_ms=36.107265; error=none
<!-- autoresearch-operation:{"content_sha256":"c88e4bdacdb79b4ced4a1bf48191d764be3d28a7eaff22388638608c93ce7c6c","operation_id":"6ffa2d8a4c512844605ef413114b9976"} -->

<!-- study:compass-gram-v1-control-smoke:phase:no-promotion -->
## compass-gram-v1-control-smoke

- Question: Can patch geometry constraints retain localized information in J with minimal overhead?
- Hypothesis: Finite gradients, successful validation and exact restoration.
- Mechanisms and exact changes:
  - `ab-snapshot`: Mechanism: Synchronize and activate the reference at epoch index one. Changes: Synchronize and activate the reference at epoch index one.
  - `ac-final`: Mechanism: Use the existing full-depth EMA features. Changes: Use the existing full-depth EMA features.
- Launch code provenance:
  - `pretrain-ab-snapshot-seed0`: parent=`1c4f9ac1540f75a89274ac629e226c1c088f27ed` (`codex/research/compass-gram-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-ac-final-seed0`: parent=`1c4f9ac1540f75a89274ac629e226c1c088f27ed` (`codex/research/compass-gram-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-gram-v1-control-smoke/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-ab-snapshot-seed0`: attempt=1; status=completed; decision=baseline; started=2026-12-30T01:05:01.200078+00:00; finished=2026-12-30T01:07:05.899990+00:00; terminal_event=d1074698-40ed-4081-a5bd-8f70071756e4; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-gram-v1-control-smoke/runs/pretrain-ab-snapshot-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/bf73e148); checkpoint=retained; metrics=peak_accuracy=0.330600, final_accuracy=0.330600, step_to_90=87, step_to_95=87, active_seconds_to_90=104.672, active_seconds_to_95=104.672, step_auc=0.266800, active_time_auc=0.266800, active_seconds_at_step_horizon=59.954, cls_path_latency_median_ms=35.230719, cls_path_latency_p90_ms=36.271103; error=none
- `pretrain-ac-final-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-30T01:05:01.233490+00:00; finished=2026-12-30T01:06:22.145057+00:00; terminal_event=e58f7f1e-f121-4a8a-af47-da2ec133dfd2; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-gram-v1-control-smoke/runs/pretrain-ac-final-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/8f6aa862); checkpoint=retained; metrics=peak_accuracy=0.263600, final_accuracy=0.263600, step_to_90=censored, step_to_95=censored, active_seconds_to_90=censored, active_seconds_to_95=censored, step_auc=0.263600, active_time_auc=0.263600, active_seconds_at_step_horizon=59.923, cls_path_latency_median_ms=34.708479, cls_path_latency_p90_ms=35.603455; error=none
<!-- autoresearch-operation:{"content_sha256":"f31ab3052807dd66aee982eabe8179dc3aee4c716f66b1894cec9a00a0e140a5","operation_id":"81d67251cd7000eb0cf1bb32d37177cc"} -->

<!-- study:compass-gram-v1-spatial-smoke:phase:no-promotion -->
## compass-gram-v1-spatial-smoke

- Question: Can patch geometry constraints retain localized information in J with minimal overhead?
- Hypothesis: Finite gradients, successful validation and exact restoration.
- Mechanisms and exact changes:
  - `ag-local`: Mechanism: Match first EMA pass on visible eight-neighbor edges. Changes: Match first EMA pass on visible eight-neighbor edges.
  - `ah-cka`: Mechanism: Match centered normalized Gram matrices by cosine against the first EMA pass. Changes: Match centered normalized Gram matrices by cosine against the first EMA pass.
- Launch code provenance:
  - `pretrain-ag-local-seed0`: parent=`82bab4f3762698cad8a6709b8ba5971e526ef6da` (`codex/research/compass-gram-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-ah-cka-seed0`: parent=`82bab4f3762698cad8a6709b8ba5971e526ef6da` (`codex/research/compass-gram-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-gram-v1-spatial-smoke/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-ag-local-seed0`: attempt=1; status=completed; decision=baseline; started=2026-12-30T01:07:42.722247+00:00; finished=2026-12-30T01:09:06.055370+00:00; terminal_event=c5df0799-3f29-4dd9-b33d-6978c603d02d; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-gram-v1-spatial-smoke/runs/pretrain-ag-local-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/0d7744a2); checkpoint=retained; metrics=peak_accuracy=0.255800, final_accuracy=0.255800, step_to_90=43, step_to_95=43, active_seconds_to_90=62.423, active_seconds_to_95=62.423, step_auc=0.255800, active_time_auc=0.255800, active_seconds_at_step_horizon=62.423, cls_path_latency_median_ms=35.363840, cls_path_latency_p90_ms=36.115456; error=none
- `pretrain-ah-cka-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-30T01:07:42.770235+00:00; finished=2026-12-30T01:09:06.379832+00:00; terminal_event=005ad36d-2ee7-4bdb-8e55-58c2dc538060; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-gram-v1-spatial-smoke/runs/pretrain-ah-cka-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/00e4e3ae); checkpoint=retained; metrics=peak_accuracy=0.255800, final_accuracy=0.255800, step_to_90=43, step_to_95=43, active_seconds_to_90=63.302, active_seconds_to_95=63.302, step_auc=0.255800, active_time_auc=0.255800, active_seconds_at_step_horizon=63.302, cls_path_latency_median_ms=34.831360, cls_path_latency_p90_ms=35.781631; error=none
<!-- autoresearch-operation:{"content_sha256":"63cececc67aac965a0ba64be35acb23237ed47f162aaa6ae1d2846eec0295d36","operation_id":"86951a57361f53be11ca262ee09f8bb4"} -->

<!-- study:compass-gram-v1:phase:no-promotion -->
## compass-gram-v1

- Question: Can patch geometry constraints retain localized information in J with minimal overhead?
- Hypothesis: At least one objective improves localized signal AUROC by 2 points without degrading frozen global accuracy by more than 0.3 points.
- Mechanisms and exact changes:
  - `j-norms`: Mechanism: H with separate pass norms and LayerScale at fixed depth. Changes: H with separate pass norms and LayerScale at fixed depth.
  - `ad-early`: Mechanism: Match final masked geometry to first-pass EMA features. Changes: Match final masked geometry to first-pass EMA features.
  - `ae-student`: Mechanism: Use detached first-pass masked student features. Changes: Use detached first-pass masked student features.
  - `af-centered`: Mechanism: Subtract the visible patch centroid on both branches before normalization. Changes: Subtract the visible patch centroid on both branches before normalization.
- Launch code provenance:
  - `pretrain-ad-early-seed0`: parent=`a1b6fdd1999f85b857c8bf9d528da77fd5f6d02a` (`codex/research/compass-gram-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-ae-student-seed0`: parent=`a1b6fdd1999f85b857c8bf9d528da77fd5f6d02a` (`codex/research/compass-gram-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-af-centered-seed0`: parent=`a1b6fdd1999f85b857c8bf9d528da77fd5f6d02a` (`codex/research/compass-gram-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-gram-v1/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-ad-early-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-30T01:09:46.339612+00:00; finished=2026-12-30T05:01:37.618559+00:00; terminal_event=7a360af5-2909-4f46-91d5-03bb70d36d36; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-gram-v1/runs/pretrain-ad-early-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/e94e2854); checkpoint=retained; metrics=peak_accuracy=0.897200, final_accuracy=0.868000, step_to_90=6960, step_to_95=9135, active_seconds_to_90=5579.693, active_seconds_to_95=7314.933, step_auc=0.806195, active_time_auc=0.804353, active_seconds_at_step_horizon=13890.303, cls_path_latency_median_ms=35.281408, cls_path_latency_p90_ms=36.160511; error=none
- `pretrain-ae-student-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-30T01:09:46.381207+00:00; finished=2026-12-30T05:00:23.672183+00:00; terminal_event=263240ef-1328-48e7-a767-b22caa3afdd0; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-gram-v1/runs/pretrain-ae-student-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/b5e2048a); checkpoint=retained; metrics=peak_accuracy=0.710800, final_accuracy=0.449800, step_to_90=censored, step_to_95=censored, active_seconds_to_90=censored, active_seconds_to_95=censored, step_auc=0.592493, active_time_auc=0.593063, active_seconds_at_step_horizon=13815.688, cls_path_latency_median_ms=34.696672, cls_path_latency_p90_ms=35.626976; error=none
- `pretrain-af-centered-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-30T05:00:35.224003+00:00; finished=2026-12-30T08:51:30.902983+00:00; terminal_event=fbfac2f3-de56-4efd-9170-a0738c952bac; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-gram-v1/runs/pretrain-af-centered-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/99204e18); checkpoint=retained; metrics=peak_accuracy=0.621400, final_accuracy=0.510600, step_to_90=censored, step_to_95=censored, active_seconds_to_90=censored, active_seconds_to_95=censored, step_auc=0.545118, active_time_auc=0.545085, active_seconds_at_step_horizon=13834.459, cls_path_latency_median_ms=34.807295, cls_path_latency_p90_ms=35.710976; error=none
<!-- autoresearch-operation:{"content_sha256":"c76f73f2ccc423c2729d059546a9dcf8cac329d5b2c7d49be88f91e89206d80b","operation_id":"253c6749eacdaa7c95f22d105e89853d"} -->

<!-- study:compass-gram-v1-control:phase:no-promotion -->
## compass-gram-v1-control

- Question: Can patch geometry constraints retain localized information in J with minimal overhead?
- Hypothesis: At least one objective improves localized signal AUROC by 2 points without degrading frozen global accuracy by more than 0.3 points.
- Mechanisms and exact changes:
  - `j-norms`: Mechanism: H with separate pass norms and LayerScale at fixed depth. Changes: H with separate pass norms and LayerScale at fixed depth.
  - `ab-snapshot`: Mechanism: Freeze the EMA at index 100, activate at 200 and refresh at 300. Changes: Freeze the EMA at index 100, activate at 200 and refresh at 300.
  - `ac-final`: Mechanism: Use the existing full-depth EMA features. Changes: Use the existing full-depth EMA features.
- Launch code provenance:
  - `pretrain-ab-snapshot-seed0`: parent=`a1b6fdd1999f85b857c8bf9d528da77fd5f6d02a` (`codex/research/compass-gram-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-ac-final-seed0`: parent=`94b0eb825d7acbdb9553ff1ce7ea1f2b378add1b` (`codex/research/compass-gram-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-gram-v1-control/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-ab-snapshot-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-30T05:03:41.922382+00:00; finished=2026-12-30T09:23:40.977303+00:00; terminal_event=4df6a259-f820-43dc-ab6e-f3c50a04cee5; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-gram-v1-control/runs/pretrain-ab-snapshot-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/c982111b); checkpoint=retained; metrics=peak_accuracy=0.923800, final_accuracy=0.923800, step_to_90=4785, step_to_95=6525, active_seconds_to_90=3841.700, active_seconds_to_95=5225.261, step_auc=0.851312, active_time_auc=0.848871, active_seconds_at_step_horizon=15577.636, cls_path_latency_median_ms=35.523582, cls_path_latency_p90_ms=36.383743; error=none
- `pretrain-ac-final-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-30T08:52:41.868323+00:00; finished=2026-12-30T12:43:44.153100+00:00; terminal_event=cb2b50ad-e8d5-46fc-a4be-dc722aaf5597; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-gram-v1-control/runs/pretrain-ac-final-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/c67a54e1); checkpoint=retained; metrics=peak_accuracy=0.735200, final_accuracy=0.735200, step_to_90=censored, step_to_95=censored, active_seconds_to_90=censored, active_seconds_to_95=censored, step_auc=0.615195, active_time_auc=0.613689, active_seconds_at_step_horizon=13841.457, cls_path_latency_median_ms=34.872831, cls_path_latency_p90_ms=35.913727; error=none
<!-- autoresearch-operation:{"content_sha256":"4f16881bc423fd48c8ed78dfcf93ef4d5a6e1e91533026634c2971888bdc8bde","operation_id":"c270e210ecea6bf56fa492c51bb49771"} -->

<!-- study:compass-gram-v1-spatial:phase:no-promotion -->
## compass-gram-v1-spatial

- Question: Can patch geometry constraints retain localized information in J with minimal overhead?
- Hypothesis: At least one objective improves localized signal AUROC by 2 points without degrading frozen global accuracy by more than 0.3 points.
- Mechanisms and exact changes:
  - `j-norms`: Mechanism: H with separate pass norms and LayerScale at fixed depth. Changes: H with separate pass norms and LayerScale at fixed depth.
  - `ag-local`: Mechanism: Match first EMA pass on visible eight-neighbor edges. Changes: Match first EMA pass on visible eight-neighbor edges.
  - `ah-cka`: Mechanism: Match centered normalized Gram matrices by cosine against the first EMA pass. Changes: Match centered normalized Gram matrices by cosine against the first EMA pass.
- Launch code provenance:
  - `pretrain-ag-local-seed0`: parent=`94b0eb825d7acbdb9553ff1ce7ea1f2b378add1b` (`codex/research/compass-gram-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-ah-cka-seed0`: parent=`12c5a1ded01ba7be0de23a1a71680afe2cfd42d8` (`codex/research/compass-gram-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-gram-v1-spatial/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-ag-local-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-30T09:24:52.029790+00:00; finished=2026-12-30T13:16:48.713161+00:00; terminal_event=4ec27ed6-27d1-469f-9cc4-42822c2a4fdc; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-gram-v1-spatial/runs/pretrain-ag-local-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/cd5a168d); checkpoint=retained; metrics=peak_accuracy=0.899400, final_accuracy=0.899400, step_to_90=8700, step_to_95=13050, active_seconds_to_90=6966.255, active_seconds_to_95=10429.368, step_auc=0.799803, active_time_auc=0.797475, active_seconds_at_step_horizon=13896.173, cls_path_latency_median_ms=35.536896, cls_path_latency_p90_ms=36.363262; error=none
- `pretrain-ah-cka-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-30T12:44:59.537097+00:00; finished=2026-12-30T16:35:24.426929+00:00; terminal_event=41b578e3-fac3-4fb8-bd78-05fcb6ab2c83; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-gram-v1-spatial/runs/pretrain-ah-cka-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/ce29c4c6); checkpoint=retained; metrics=peak_accuracy=0.597600, final_accuracy=0.534200, step_to_90=censored, step_to_95=censored, active_seconds_to_90=censored, active_seconds_to_95=censored, step_auc=0.545365, active_time_auc=0.545134, active_seconds_at_step_horizon=13803.933, cls_path_latency_median_ms=34.919937, cls_path_latency_p90_ms=35.806210; error=none
<!-- autoresearch-operation:{"content_sha256":"cc0512d39b8531ac29e5ac70d3398fb5e7b8f05058ab8a296b16a4ae116dedf6","operation_id":"compass-gram-v1-conclusion"} -->

## Gram anchoring on J, final decision

Retain J. No AB–AH run met all registered gates. AG improved synthetic AUROC by 7.10 points and localization by 10.16 at 1.2% extra active time, with losses of 3.02 global and 2.78 visual points. AB lost 1.02 global points and cost 13.5% extra. All seven final states restored. These are paired validation results at seed 0. See the [report and measurements](diagnostics/compass-gram-v1/README.md).
<!-- autoresearch-operation:{"content_sha256":"5b46176297dcfb05fb2cdd5571bc387b1d3f061262c7f712c150f5071ac8631e","operation_id":"refine-v1-plan"} -->

## compass-refine-v1 plan

Authorize nine scientific seed-0 trials. The P0–P3 and P4–P6 screens run 20 epochs with frozen encoder projections. Compare all six AN configurations to P0. P4 is the second group's scheduling reference only. The matched R0/R3 study runs 50 epochs with all weights trainable. No extensions or test data. Retain all checkpoints. Use separate one-epoch mechanical studies before scientific execution.

Load A student, EMA and predictor at step 17400, remove inactive Gram, retain active optimizer moments and restart only the schedule. Compare 5% and 10% of A's rates on conventional R0 for one epoch. Use the higher rate if finite and within 0.3 points of 92.56%, otherwise the lower if stable. Revisit before launch if neither qualifies. Use 5% warmup then cosine to 1% of peak. Fix schedule and data ordering across each comparison. Ramp whole-pass gain in ten equal increments from zero before training. P5 learns initially closed gates instead. P6 uses open gates and absolute Fourier features. Only one additional pass is present, so P6 cannot establish generalization across pass indices.

Seek +0.3 points final online accuracy, original budget loss at most 0.3 points, visual loss at most 0.5 points, no instability, and inspect spatial signals. Compare frozen probes and localization at both budgets. Report paired validation uncertainty separately from seed uncertainty. Use common step and time AUC and recovery time. Separate harness promotion from this decision.
<!-- autoresearch-operation:{"content_sha256":"c11a25773d0fbcb7d1e7bc13566fc73d5ffcca36091978c796ced82e143b2467","operation_id":"1cb3467e59263049393261ac07219939"} -->

<!-- study:compass-refine-v1-rate-smoke:phase:no-promotion -->
## compass-refine-v1-rate-smoke

- Question: Can pretrained A gain useful depth by reusing blocks five through eight without changing its original path at conversion?
- Hypothesis: All weights restore and gradients stay finite.
- Mechanisms and exact changes:
  - `low`: Mechanism: Continue all pretrained A parameters. Peak rate fraction 0.05. Changes: Continue all pretrained A parameters. Peak rate fraction 0.05.
  - `high`: Mechanism: Continue all pretrained A parameters. Peak rate fraction 0.1. Changes: Continue all pretrained A parameters. Peak rate fraction 0.1.
- Launch code provenance:
  - `pretrain-high-seed0`: parent=`f68884d17e1e0b165e667556a4d89c5dba659c2c` (`codex/research/compass-refine-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-low-seed0`: parent=`f68884d17e1e0b165e667556a4d89c5dba659c2c` (`codex/research/compass-refine-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-refine-v1-rate-smoke/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-high-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-30T16:48:35.622129+00:00; finished=2026-12-30T16:50:03.750525+00:00; terminal_event=4e4a0f9c-ae60-4767-9808-9bfc9fc131f0; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-refine-v1-rate-smoke/runs/pretrain-high-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/27dcd9f2); checkpoint=retained; metrics=peak_accuracy=0.921000, final_accuracy=0.921000, step_to_90=43, step_to_95=43, active_seconds_to_90=66.054, active_seconds_to_95=66.054, step_auc=0.921000, active_time_auc=0.921000, active_seconds_at_step_horizon=66.054, cls_path_latency_median_ms=35.135489, cls_path_latency_p90_ms=36.201473; error=none
- `pretrain-low-seed0`: attempt=1; status=completed; decision=baseline; started=2026-12-30T16:48:35.564061+00:00; finished=2026-12-30T16:50:04.472253+00:00; terminal_event=73a760cf-e0f0-4b9b-b57a-0f4b4cdf9e0f; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-refine-v1-rate-smoke/runs/pretrain-low-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/b374d74a); checkpoint=retained; metrics=peak_accuracy=0.922200, final_accuracy=0.922200, step_to_90=43, step_to_95=43, active_seconds_to_90=66.540, active_seconds_to_95=66.540, step_auc=0.922200, active_time_auc=0.922200, active_seconds_at_step_horizon=66.540, cls_path_latency_median_ms=35.646976, cls_path_latency_p90_ms=36.435966; error=none
<!-- autoresearch-operation:{"content_sha256":"6edf37a338ef469ede9c0420c467b52fff2b062d6d79a961fbf4ec7a7343bfc0","operation_id":"refine-v1-rate2"} -->

## Refinement control-only rate check

The 10% and 5% rate controls finished at 92.10% and 92.22%, both below 92.26%. Test 2.5% and 1% on the conventional control only, using the same one-epoch procedure. Prefer the largest rate within 0.3 points of A. If neither qualifies, inspect the zero-rate EMA drift before setting the schedule. No candidate results enter the choice.
<!-- autoresearch-operation:{"content_sha256":"0f3349eda65a1f8983f209bbc7b80564462e0a9c560c4dec02402b233df72c1e","operation_id":"0d4a95cf9167874fe31d07c76c83c756"} -->

<!-- study:compass-refine-v1-rate2-smoke:phase:no-promotion -->
## compass-refine-v1-rate2-smoke

- Question: Can pretrained A gain useful depth by reusing blocks five through eight without changing its original path at conversion?
- Hypothesis: All weights restore and gradients stay finite.
- Mechanisms and exact changes:
  - `low`: Mechanism: Continue all pretrained A parameters. Peak rate fraction 0.01. Changes: Continue all pretrained A parameters. Peak rate fraction 0.01.
  - `high`: Mechanism: Continue all pretrained A parameters. Peak rate fraction 0.025. Changes: Continue all pretrained A parameters. Peak rate fraction 0.025.
- Launch code provenance:
  - `pretrain-high-seed0`: parent=`045974b1c2437eeed2a696bf1c27478ee53bad72` (`codex/research/compass-refine-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-low-seed0`: parent=`045974b1c2437eeed2a696bf1c27478ee53bad72` (`codex/research/compass-refine-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-refine-v1-rate2-smoke/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-high-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-30T16:50:53.006940+00:00; finished=2026-12-30T16:52:23.057655+00:00; terminal_event=fe96d771-3693-4a7a-960d-20f10ff974e7; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-refine-v1-rate2-smoke/runs/pretrain-high-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/db4d377f); checkpoint=retained; metrics=peak_accuracy=0.921600, final_accuracy=0.921600, step_to_90=43, step_to_95=43, active_seconds_to_90=66.329, active_seconds_to_95=66.329, step_auc=0.921600, active_time_auc=0.921600, active_seconds_at_step_horizon=66.329, cls_path_latency_median_ms=34.992640, cls_path_latency_p90_ms=36.362240; error=none
- `pretrain-low-seed0`: attempt=1; status=completed; decision=baseline; started=2026-12-30T16:50:52.970328+00:00; finished=2026-12-30T16:52:22.136961+00:00; terminal_event=dd991d3f-4906-489e-a42c-710924a23fbf; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-refine-v1-rate2-smoke/runs/pretrain-low-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/5a46fb20); checkpoint=retained; metrics=peak_accuracy=0.920600, final_accuracy=0.920600, step_to_90=43, step_to_95=43, active_seconds_to_90=66.488, active_seconds_to_95=66.488, step_auc=0.920600, active_time_auc=0.920600, active_seconds_at_step_horizon=66.488, cls_path_latency_median_ms=35.631104, cls_path_latency_p90_ms=36.601856; error=none
<!-- autoresearch-operation:{"content_sha256":"3e8f1f90887bbc9f0ab687ebc92ba9b5925147e9b67c3265eac585ef2fd0b586","operation_id":"refine-schedule"} -->

## Locked schedule before candidate execution

The 2.5% and 1% controls reached 92.16% and 92.06%. Holding the student and head fixed while applying 43 EMA updates alone changed validation accuracy from 92.56% to 91.98% (student 91.24%). No rate met the original absolute cutoff. Use the best control-only result, 92.22% at 5%, as a documented exception to the smoke gate. Lock peak rates 0.0002 NorMuon and 0.0001 AdamW across all arms. Recovery and final gates remain unchanged. Preserve every artifact. Effective optimizer steps start at 17400 with the continuation offset. P0 through P6 and R0/R3 will receive matched mechanical checks first.
<!-- autoresearch-operation:{"content_sha256":"0f0580514c37f60cd05a46eda95aa67fa611fc3b2df9ed503eb1eb7349944bd3","operation_id":"e502c32a688555eabb0d4695049131b5"} -->

<!-- study:compass-refine-v1-smoke:phase:no-promotion -->
## compass-refine-v1-smoke

- Question: Can pretrained A gain useful depth by reusing blocks five through eight without changing its original path at conversion?
- Hypothesis: All weights restore and gradients stay finite.
- Mechanisms and exact changes:
  - `p0`: Mechanism: Train original A norms and LayerScale only in the backbone. Peak rate fraction 0.05. Changes: Train original A norms and LayerScale only in the backbone. Peak rate fraction 0.05.
  - `p1`: Mechanism: Train new AN normalization including Q and K. Peak rate fraction 0.05. Changes: Train new AN normalization including Q and K. Peak rate fraction 0.05.
  - `p2`: Mechanism: Train new AN LayerScale. Peak rate fraction 0.05. Changes: Train new AN LayerScale. Peak rate fraction 0.05.
  - `p3`: Mechanism: Train new AN norms and LayerScale. Peak rate fraction 0.05. Changes: Train new AN norms and LayerScale. Peak rate fraction 0.05.
- Launch code provenance:
  - `pretrain-p0-seed0`: parent=`c9267e05e8dd31954d896150eb7b32aba3f0e83f` (`codex/research/compass-refine-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-p1-seed0`: parent=`c9267e05e8dd31954d896150eb7b32aba3f0e83f` (`codex/research/compass-refine-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-p2-seed0`: parent=`c9267e05e8dd31954d896150eb7b32aba3f0e83f` (`codex/research/compass-refine-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-p3-seed0`: parent=`c9267e05e8dd31954d896150eb7b32aba3f0e83f` (`codex/research/compass-refine-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-refine-v1-smoke/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-p0-seed0`: attempt=1; status=completed; decision=baseline; started=2026-12-30T16:53:34.876349+00:00; finished=2026-12-30T16:55:15.460220+00:00; terminal_event=7d6de871-412d-4f4d-a636-08e7a0181d18; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-refine-v1-smoke/runs/pretrain-p0-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/5203f6fa); checkpoint=retained; metrics=peak_accuracy=0.920600, final_accuracy=0.920600, step_to_90=43, step_to_95=43, active_seconds_to_90=78.287, active_seconds_to_95=78.287, step_auc=0.920600, active_time_auc=0.920600, active_seconds_at_step_horizon=78.287, cls_path_latency_median_ms=35.613184, cls_path_latency_p90_ms=36.455425; error=none
- `pretrain-p1-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-30T16:53:34.932904+00:00; finished=2026-12-30T16:55:17.933844+00:00; terminal_event=c999df8d-bfef-4194-b652-3cc008b633c3; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-refine-v1-smoke/runs/pretrain-p1-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/c5162e54); checkpoint=retained; metrics=peak_accuracy=0.920200, final_accuracy=0.920200, step_to_90=43, step_to_95=43, active_seconds_to_90=80.865, active_seconds_to_95=80.865, step_auc=0.920200, active_time_auc=0.920200, active_seconds_at_step_horizon=80.865, cls_path_latency_median_ms=35.131392, cls_path_latency_p90_ms=36.533249; error=none
- `pretrain-p2-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-30T16:55:21.033533+00:00; finished=2026-12-30T16:56:50.019083+00:00; terminal_event=cfcc7117-a4e9-4094-8e2c-0222f137c5ff; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-refine-v1-smoke/runs/pretrain-p2-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/2a0afab4); checkpoint=retained; metrics=peak_accuracy=0.920400, final_accuracy=0.920400, step_to_90=43, step_to_95=43, active_seconds_to_90=66.803, active_seconds_to_95=66.803, step_auc=0.920400, active_time_auc=0.920400, active_seconds_at_step_horizon=66.803, cls_path_latency_median_ms=35.665920, cls_path_latency_p90_ms=36.571136; error=none
- `pretrain-p3-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-30T16:55:21.141732+00:00; finished=2026-12-30T16:56:55.039313+00:00; terminal_event=1bf1b327-c671-46bd-a141-5a942a8c021f; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-refine-v1-smoke/runs/pretrain-p3-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/6bb8cc4c); checkpoint=retained; metrics=peak_accuracy=0.920600, final_accuracy=0.920600, step_to_90=43, step_to_95=43, active_seconds_to_90=72.072, active_seconds_to_95=72.072, step_auc=0.920600, active_time_auc=0.920600, active_seconds_at_step_horizon=72.072, cls_path_latency_median_ms=35.060225, cls_path_latency_p90_ms=36.551682; error=none
<!-- autoresearch-operation:{"content_sha256":"8400c03e0de472c7dbe4884d260f976121ffe66281dd62e9abb216015a51c1a4","operation_id":"d284efbbc79bf22515ee52cc2fc82db4"} -->

<!-- study:compass-refine-v1-mod-smoke:phase:no-promotion -->
## compass-refine-v1-mod-smoke

- Question: Can pretrained A gain useful depth by reusing blocks five through eight without changing its original path at conversion?
- Hypothesis: All weights restore and gradients stay finite.
- Mechanisms and exact changes:
  - `p4`: Mechanism: Train an additive pass embedding at the second core input. Peak rate fraction 0.05. Changes: Train an additive pass embedding at the second core input. Peak rate fraction 0.05.
  - `p5`: Mechanism: Train scale shift and initially closed residual gates. Peak rate fraction 0.05. Changes: Train scale shift and initially closed residual gates. Peak rate fraction 0.05.
  - `p6`: Mechanism: Train modulation from absolute pass Fourier features with initially open gates. Peak rate fraction 0.05. Changes: Train modulation from absolute pass Fourier features with initially open gates. Peak rate fraction 0.05.
- Launch code provenance:
  - `pretrain-p4-seed0`: parent=`653d8f6cceac79ce91b827dd93f5ed61cac029ad` (`codex/research/compass-refine-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-p5-seed0`: parent=`653d8f6cceac79ce91b827dd93f5ed61cac029ad` (`codex/research/compass-refine-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-p6-seed0`: parent=`653d8f6cceac79ce91b827dd93f5ed61cac029ad` (`codex/research/compass-refine-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-refine-v1-mod-smoke/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-p4-seed0`: attempt=1; status=completed; decision=baseline; started=2026-12-30T16:57:39.083546+00:00; finished=2026-12-30T16:59:05.978491+00:00; terminal_event=e2d0801b-4c91-4b69-9116-95acc6f0985c; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-refine-v1-mod-smoke/runs/pretrain-p4-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/099873c7); checkpoint=retained; metrics=peak_accuracy=0.920200, final_accuracy=0.920200, step_to_90=43, step_to_95=43, active_seconds_to_90=64.501, active_seconds_to_95=64.501, step_auc=0.920200, active_time_auc=0.920200, active_seconds_at_step_horizon=64.501, cls_path_latency_median_ms=35.678207, cls_path_latency_p90_ms=36.444160; error=none
- `pretrain-p5-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-30T16:57:39.120076+00:00; finished=2026-12-30T16:59:22.552681+00:00; terminal_event=08eac760-1a73-4246-ac0d-e4ac2d20f719; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-refine-v1-mod-smoke/runs/pretrain-p5-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/5759c5ff); checkpoint=retained; metrics=peak_accuracy=0.920400, final_accuracy=0.920400, step_to_90=43, step_to_95=43, active_seconds_to_90=80.879, active_seconds_to_95=80.879, step_auc=0.920400, active_time_auc=0.920400, active_seconds_at_step_horizon=80.879, cls_path_latency_median_ms=35.184128, cls_path_latency_p90_ms=36.383743; error=none
- `pretrain-p6-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-30T16:59:14.338916+00:00; finished=2026-12-30T17:00:48.500445+00:00; terminal_event=db388edd-893e-46e6-85e9-94c959c14631; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-refine-v1-mod-smoke/runs/pretrain-p6-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/acfd663f); checkpoint=retained; metrics=peak_accuracy=0.920600, final_accuracy=0.920600, step_to_90=43, step_to_95=43, active_seconds_to_90=72.074, active_seconds_to_95=72.074, step_auc=0.920600, active_time_auc=0.920600, active_seconds_at_step_horizon=72.074, cls_path_latency_median_ms=35.711489, cls_path_latency_p90_ms=36.747265; error=none
<!-- autoresearch-operation:{"content_sha256":"7006a2e92fb730071a2d3b9bc2c3bce71567800d9549f527a6a0845889590623","operation_id":"2f14649a8da077c7a1c69a542838e138"} -->

<!-- study:compass-refine-v1-full-smoke:phase:no-promotion -->
## compass-refine-v1-full-smoke

- Question: Can pretrained A gain useful depth by reusing blocks five through eight without changing its original path at conversion?
- Hypothesis: All weights restore and gradients stay finite.
- Mechanisms and exact changes:
  - `r0`: Mechanism: Continue all pretrained A parameters. Peak rate fraction 0.05. Changes: Continue all pretrained A parameters. Peak rate fraction 0.05.
  - `r3`: Mechanism: Continue all AN parameters including cloned extra norms and scales. Peak rate fraction 0.05. Changes: Continue all AN parameters including cloned extra norms and scales. Peak rate fraction 0.05.
- Launch code provenance:
  - `pretrain-r0-seed0`: parent=`83b6230f91177c3b71fe21ae8d38668788081985` (`codex/research/compass-refine-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-r3-seed0`: parent=`83b6230f91177c3b71fe21ae8d38668788081985` (`codex/research/compass-refine-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-refine-v1-full-smoke/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-r0-seed0`: attempt=1; status=completed; decision=baseline; started=2026-12-30T17:01:26.532968+00:00; finished=2026-12-30T17:02:55.930027+00:00; terminal_event=56f815d8-771b-4fd2-a821-08d020625060; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-refine-v1-full-smoke/runs/pretrain-r0-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/30c31380); checkpoint=retained; metrics=peak_accuracy=0.921800, final_accuracy=0.921800, step_to_90=43, step_to_95=43, active_seconds_to_90=66.859, active_seconds_to_95=66.859, step_auc=0.921800, active_time_auc=0.921800, active_seconds_at_step_horizon=66.859, cls_path_latency_median_ms=35.755520, cls_path_latency_p90_ms=36.337666; error=none
- `pretrain-r3-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-30T17:01:26.590581+00:00; finished=2026-12-30T17:02:59.795756+00:00; terminal_event=20f77232-1a00-4bce-9c30-4f79c6056604; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-refine-v1-full-smoke/runs/pretrain-r3-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/66719b7b); checkpoint=retained; metrics=peak_accuracy=0.921000, final_accuracy=0.921000, step_to_90=43, step_to_95=43, active_seconds_to_90=71.399, active_seconds_to_95=71.399, step_auc=0.921000, active_time_auc=0.921000, active_seconds_at_step_horizon=71.399, cls_path_latency_median_ms=34.961409, cls_path_latency_p90_ms=36.077568; error=none
<!-- autoresearch-operation:{"content_sha256":"1b8cf89f5ca0ed8c26dd4cae294bb9d61cdb49f3727ad8a13cbbcac5dbb828ad","operation_id":"19091a84fd10a18ba02ef4f162b5fe53"} -->

<!-- study:compass-refine-v1:phase:no-promotion -->
## compass-refine-v1

- Question: Can pretrained A gain useful depth by reusing blocks five through eight without changing its original path at conversion?
- Hypothesis: Conditioned recurrence improves the final validation probe by at least 0.3 points versus matched conventional continuation.
- Mechanisms and exact changes:
  - `p0`: Mechanism: Train original A norms and LayerScale only in the backbone. Peak rate fraction 0.05. Changes: Train original A norms and LayerScale only in the backbone. Peak rate fraction 0.05.
  - `p1`: Mechanism: Train new AN normalization including Q and K. Peak rate fraction 0.05. Changes: Train new AN normalization including Q and K. Peak rate fraction 0.05.
  - `p2`: Mechanism: Train new AN LayerScale. Peak rate fraction 0.05. Changes: Train new AN LayerScale. Peak rate fraction 0.05.
  - `p3`: Mechanism: Train new AN norms and LayerScale. Peak rate fraction 0.05. Changes: Train new AN norms and LayerScale. Peak rate fraction 0.05.
- Launch code provenance:
  - `pretrain-p0-seed0`: parent=`9ff0a127571e9e6b8b7203fa43d38561487737df` (`codex/research/compass-refine-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-p1-seed0`: parent=`9ff0a127571e9e6b8b7203fa43d38561487737df` (`codex/research/compass-refine-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-p2-seed0`: parent=`9ff0a127571e9e6b8b7203fa43d38561487737df` (`codex/research/compass-refine-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-p3-seed0`: parent=`9ff0a127571e9e6b8b7203fa43d38561487737df` (`codex/research/compass-refine-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-refine-v1/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-p0-seed0`: attempt=1; status=completed; decision=baseline; started=2026-12-30T17:03:38.894931+00:00; finished=2026-12-30T17:13:19.230344+00:00; terminal_event=415b5180-e7bf-4003-9ee9-dde026df4395; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-refine-v1/runs/pretrain-p0-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/f24c5194); checkpoint=retained; metrics=peak_accuracy=0.920600, final_accuracy=0.918600, step_to_90=43, step_to_95=43, active_seconds_to_90=67.480, active_seconds_to_95=67.480, step_auc=0.918809, active_time_auc=0.918945, active_seconds_at_step_horizon=557.750, cls_path_latency_median_ms=35.680767, cls_path_latency_p90_ms=36.767742; error=none
- `pretrain-p1-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-30T17:03:38.954917+00:00; finished=2026-12-30T17:13:31.584729+00:00; terminal_event=8799f6b6-d267-4ec0-af07-5d5c173ef67a; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-refine-v1/runs/pretrain-p1-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/20df9e7a); checkpoint=retained; metrics=peak_accuracy=0.920800, final_accuracy=0.911200, step_to_90=43, step_to_95=43, active_seconds_to_90=71.036, active_seconds_to_95=71.036, step_auc=0.912777, active_time_auc=0.913460, active_seconds_at_step_horizon=568.821, cls_path_latency_median_ms=35.051521, cls_path_latency_p90_ms=36.252670; error=none
- `pretrain-p2-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-30T17:13:27.786754+00:00; finished=2026-12-30T17:23:19.674401+00:00; terminal_event=1b71edfb-9571-44ca-8d65-2ed41055390b; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-refine-v1/runs/pretrain-p2-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/a1808574); checkpoint=retained; metrics=peak_accuracy=0.920800, final_accuracy=0.910000, step_to_90=43, step_to_95=43, active_seconds_to_90=65.864, active_seconds_to_95=65.864, step_auc=0.912677, active_time_auc=0.913303, active_seconds_at_step_horizon=568.770, cls_path_latency_median_ms=36.492800, cls_path_latency_p90_ms=37.473282; error=none
- `pretrain-p3-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-30T17:13:40.015065+00:00; finished=2026-12-30T17:23:38.042669+00:00; terminal_event=f3eb9d3c-773b-4a20-8b7c-89d91d7d687d; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-refine-v1/runs/pretrain-p3-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/934ba098); checkpoint=retained; metrics=peak_accuracy=0.920200, final_accuracy=0.911400, step_to_90=43, step_to_95=43, active_seconds_to_90=72.813, active_seconds_to_95=72.813, step_auc=0.912797, active_time_auc=0.913464, active_seconds_at_step_horizon=575.761, cls_path_latency_median_ms=35.244034, cls_path_latency_p90_ms=36.384769; error=none
<!-- autoresearch-operation:{"content_sha256":"3e19168333f30afb7e07cd49b44e37c604681009104cf68727cdaff4ef1859eb","operation_id":"5ad5e80064dfe5e652147099711c9dec"} -->

<!-- study:compass-refine-v1-mod:phase:no-promotion -->
## compass-refine-v1-mod

- Question: Can pretrained A gain useful depth by reusing blocks five through eight without changing its original path at conversion?
- Hypothesis: Conditioned recurrence improves the final validation probe by at least 0.3 points versus matched conventional continuation.
- Mechanisms and exact changes:
  - `p4`: Mechanism: Train an additive pass embedding at the second core input. Peak rate fraction 0.05. Changes: Train an additive pass embedding at the second core input. Peak rate fraction 0.05.
  - `p5`: Mechanism: Train scale shift and initially closed residual gates. Peak rate fraction 0.05. Changes: Train scale shift and initially closed residual gates. Peak rate fraction 0.05.
  - `p6`: Mechanism: Train modulation from absolute pass Fourier features with initially open gates. Peak rate fraction 0.05. Changes: Train modulation from absolute pass Fourier features with initially open gates. Peak rate fraction 0.05.
- Launch code provenance:
  - `pretrain-p4-seed0`: parent=`435330d02a1b473ebc43d776bde3f6a8864c0bec` (`codex/research/compass-refine-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-p5-seed0`: parent=`435330d02a1b473ebc43d776bde3f6a8864c0bec` (`codex/research/compass-refine-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-p6-seed0`: parent=`435330d02a1b473ebc43d776bde3f6a8864c0bec` (`codex/research/compass-refine-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-refine-v1-mod/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-p4-seed0`: attempt=1; status=completed; decision=baseline; started=2026-12-30T17:26:08.698983+00:00; finished=2026-12-30T17:35:59.562668+00:00; terminal_event=9e415881-f59c-4872-a4af-4cdbeb7cacb3; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-refine-v1-mod/runs/pretrain-p4-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/e6d77c56); checkpoint=retained; metrics=peak_accuracy=0.920400, final_accuracy=0.911000, step_to_90=43, step_to_95=43, active_seconds_to_90=65.043, active_seconds_to_95=65.043, step_auc=0.913262, active_time_auc=0.913746, active_seconds_at_step_horizon=568.272, cls_path_latency_median_ms=35.776001, cls_path_latency_p90_ms=36.511745; error=none
- `pretrain-p5-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-30T17:26:08.823515+00:00; finished=2026-12-30T17:36:18.556865+00:00; terminal_event=4abfb949-8355-4422-a55d-cdd3e860a6bf; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-refine-v1-mod/runs/pretrain-p5-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/aceeaf33); checkpoint=retained; metrics=peak_accuracy=0.919800, final_accuracy=0.917800, step_to_90=43, step_to_95=43, active_seconds_to_90=74.373, active_seconds_to_95=74.373, step_auc=0.917399, active_time_auc=0.917588, active_seconds_at_step_horizon=586.904, cls_path_latency_median_ms=35.259903, cls_path_latency_p90_ms=36.135937; error=none
- `pretrain-p6-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-30T17:36:07.879677+00:00; finished=2026-12-30T17:46:15.344201+00:00; terminal_event=254dc70b-ca40-4cb9-a71a-da62a55d52cd; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-refine-v1-mod/runs/pretrain-p6-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/357d2c9f); checkpoint=retained; metrics=peak_accuracy=0.920600, final_accuracy=0.912000, step_to_90=43, step_to_95=43, active_seconds_to_90=72.309, active_seconds_to_95=72.309, step_auc=0.912783, active_time_auc=0.913431, active_seconds_at_step_horizon=584.817, cls_path_latency_median_ms=36.061695, cls_path_latency_p90_ms=37.049343; error=none
<!-- autoresearch-operation:{"content_sha256":"b9d73fc6d6dad4b339b2fcbff6ebdb1678d6b61c163c5b1ffb20fb8909a0f9ba","operation_id":"f7f4799cdde761471b60b264aa4d7482"} -->

<!-- study:compass-refine-v1-full:phase:no-promotion -->
## compass-refine-v1-full

- Question: Can pretrained A gain useful depth by reusing blocks five through eight without changing its original path at conversion?
- Hypothesis: Conditioned recurrence improves the final validation probe by at least 0.3 points versus matched conventional continuation.
- Mechanisms and exact changes:
  - `r0`: Mechanism: Continue all pretrained A parameters. Peak rate fraction 0.05. Changes: Continue all pretrained A parameters. Peak rate fraction 0.05.
  - `r3`: Mechanism: Continue all AN parameters including cloned extra norms and scales. Peak rate fraction 0.05. Changes: Continue all AN parameters including cloned extra norms and scales. Peak rate fraction 0.05.
- Launch code provenance:
  - `pretrain-r0-seed0`: parent=`f556acc363b03b797aed066a8e308efdb994f101` (`codex/research/compass-refine-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-r3-seed0`: parent=`f556acc363b03b797aed066a8e308efdb994f101` (`codex/research/compass-refine-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-refine-v1-full/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-r0-seed0`: attempt=1; status=completed; decision=baseline; started=2026-12-30T17:47:50.353910+00:00; finished=2026-12-30T18:11:58.634356+00:00; terminal_event=49a3c326-ac11-4294-b39c-c23153eaea69; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-refine-v1-full/runs/pretrain-r0-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/beb9f154); checkpoint=retained; metrics=peak_accuracy=0.929000, final_accuracy=0.928200, step_to_90=43, step_to_95=43, active_seconds_to_90=67.421, active_seconds_to_95=67.421, step_auc=0.925873, active_time_auc=0.925751, active_seconds_at_step_horizon=1424.729, cls_path_latency_median_ms=35.759615, cls_path_latency_p90_ms=36.567039; error=none
- `pretrain-r3-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-30T17:47:50.420035+00:00; finished=2026-12-30T18:15:31.969242+00:00; terminal_event=21d776e7-8bdf-4dfb-83a5-a75b923a05d6; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-refine-v1-full/runs/pretrain-r3-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/7998ec70); checkpoint=retained; metrics=peak_accuracy=0.926800, final_accuracy=0.924600, step_to_90=43, step_to_95=43, active_seconds_to_90=73.764, active_seconds_to_95=73.764, step_auc=0.923374, active_time_auc=0.923071, active_seconds_at_step_horizon=1638.376, cls_path_latency_median_ms=35.104256, cls_path_latency_p90_ms=36.315105; error=none
<!-- autoresearch-operation:{"content_sha256":"c6de65702692c5d637bb46017329f4b6c4e7dc801a502912780c93ced43abec6","operation_id":"refine-v1-conclusion"} -->

## Pretrained A refinement decision

Keep R0. The seven 20-epoch frozen-projection trials and two 50-epoch full continuations completed at seed 0. All checkpoints restored. R3 improved its own original path by 0.54 online points, but finished at 92.46% versus 92.82% for R0 and took 15.0% longer. Its original budget fell to 91.92%. No candidate met the registered gates. Frozen-projection EMA drift limits interpretation. No additional trials, official test evaluation or deletion. See [methods, timing, paired results and diagnostics](diagnostics/compass-refine-v1/README.md).
<!-- autoresearch-operation:{"content_sha256":"ffce2b1bd2c9f8aafbcda196abdff5e98b1349424eef9751060aee31bf310c6e","operation_id":"refine-v2-plan"} -->

## compass-refine-v2

Only R2 and R4 are authorized for Phase 2 wave 2. Reuse verified R0 and R3 checkpoints and the exact R0 metrics. Compare R2 terminal repetition to R3 at 16 blocks, and R4 middle repetition at depths 12, 16 and 20 to R3 and R0. Retain the locked 50-epoch schedule, seed 0, no Gram, independent norm and scale parameters per additional visit, whole-pass ramp and untouched suffix scaling. Before training, run one-epoch smoke checks for each. Retain artifacts. Stop for review.

Require a 0.30 point final online gain over R0 without more than 0.30 points of original-path loss or 0.50 visual points of loss. Report baseline time-matched accuracy by interpolation over common active time only. Refit all probes and use the same localized signals with paired intervals. No extrapolation, new control training, additional seeds or test set use.
<!-- autoresearch-operation:{"content_sha256":"9f6cd3a77fc9320c725195612bacff4398ce30e0ac237fb4e3da06237e5486ef","operation_id":"6466acda97f447f0a4d021f93e23b022"} -->

<!-- study:compass-refine-v2-smoke:phase:no-promotion -->
## compass-refine-v2-smoke

- Question: Does repeating the terminal four blocks or adding a third middle pass outperform matched 12-block continuation?
- Hypothesis: All weights restore and gradients stay finite.
- Mechanisms and exact changes:
  - `r2`: Mechanism: Repeat blocks 9 through 12 twice total, giving depth 16. Changes: Repeat blocks 9 through 12 twice total, giving depth 16.
  - `r4`: Mechanism: Execute blocks 5 through 8 three times total before the original suffix, giving depth 20. Changes: Execute blocks 5 through 8 three times total before the original suffix, giving depth 20.
- Launch code provenance:
  - `pretrain-r2-seed0`: parent=`dab0a1e14dfcbf234670bcf83bc6369b0ad46bb1` (`codex/research/compass-refine-v2`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-r4-seed0`: parent=`dab0a1e14dfcbf234670bcf83bc6369b0ad46bb1` (`codex/research/compass-refine-v2`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-refine-v2-smoke/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-r2-seed0`: attempt=1; status=completed; decision=baseline; started=2026-12-30T18:23:33.840984+00:00; finished=2026-12-30T18:25:09.521057+00:00; terminal_event=9fe63238-e82f-4b58-b00f-b9ac1d797ae1; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-refine-v2-smoke/runs/pretrain-r2-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/cd0dc19a); checkpoint=retained; metrics=peak_accuracy=0.922400, final_accuracy=0.922400, step_to_90=43, step_to_95=43, active_seconds_to_90=72.236, active_seconds_to_95=72.236, step_auc=0.922400, active_time_auc=0.922400, active_seconds_at_step_horizon=72.236, cls_path_latency_median_ms=35.744768, cls_path_latency_p90_ms=36.513790; error=none
- `pretrain-r4-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-30T18:23:33.911126+00:00; finished=2026-12-30T18:25:14.830592+00:00; terminal_event=5bc33910-2acf-4d1a-91c2-971e37975c24; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-refine-v2-smoke/runs/pretrain-r4-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/08fe1292); checkpoint=retained; metrics=peak_accuracy=0.922200, final_accuracy=0.922200, step_to_90=43, step_to_95=43, active_seconds_to_90=77.590, active_seconds_to_95=77.590, step_auc=0.922200, active_time_auc=0.922200, active_seconds_at_step_horizon=77.590, cls_path_latency_median_ms=35.127296, cls_path_latency_p90_ms=36.124672; error=none
<!-- autoresearch-operation:{"content_sha256":"736d75f89d8b1f24df20d6f1ea26f06a8f65c5466b45fd4a8423885ff5aad7eb","operation_id":"6e93ecc8d0c3c60afe8d6635b237d2d9"} -->

<!-- study:compass-refine-v2:phase:no-promotion -->
## compass-refine-v2

- Question: Does repeating the terminal four blocks or adding a third middle pass outperform matched 12-block continuation?
- Hypothesis: Conditioned recurrence improves the final validation probe by at least 0.3 points versus matched conventional continuation.
- Mechanisms and exact changes:
  - `r0`: Mechanism: Continue all pretrained A parameters. Peak rate fraction 0.05. Changes: Continue all pretrained A parameters. Peak rate fraction 0.05.
  - `r2`: Mechanism: Repeat blocks 9 through 12 twice total, giving depth 16. Changes: Repeat blocks 9 through 12 twice total, giving depth 16.
  - `r4`: Mechanism: Execute blocks 5 through 8 three times total before the original suffix, giving depth 20. Changes: Execute blocks 5 through 8 three times total before the original suffix, giving depth 20.
- Launch code provenance:
  - `pretrain-r2-seed0`: parent=`cb4b97649c284806d515aff1b1372a3ff7e7b653` (`codex/research/compass-refine-v2`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-r4-seed0`: parent=`cb4b97649c284806d515aff1b1372a3ff7e7b653` (`codex/research/compass-refine-v2`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-refine-v2/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-r2-seed0`: attempt=2; status=completed; decision=rejected; started=2026-12-30T18:49:36.387512+00:00; finished=2026-12-30T18:59:22.277578+00:00; terminal_event=c7908efe-aaf2-4185-92f7-35fc73f62f5d; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-refine-v2/runs/pretrain-r2-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/cab8f191); checkpoint=retained; metrics=peak_accuracy=0.930600, final_accuracy=0.928400, step_to_90=43, step_to_95=43, active_seconds_to_90=72.307, active_seconds_to_95=72.307, step_auc=0.927421, active_time_auc=0.926962, active_seconds_at_step_horizon=1743.570, cls_path_latency_median_ms=35.727360, cls_path_latency_p90_ms=36.447231; error=none
- `pretrain-r4-seed0`: attempt=2; status=completed; decision=rejected; started=2026-12-30T18:49:36.420912+00:00; finished=2026-12-30T19:02:43.630807+00:00; terminal_event=fc85f9bd-e068-49f7-9354-885614a2b30b; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-refine-v2/runs/pretrain-r4-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/7d254089); checkpoint=retained; metrics=peak_accuracy=0.921400, final_accuracy=0.921400, step_to_90=43, step_to_95=43, active_seconds_to_90=78.116, active_seconds_to_95=78.116, step_auc=0.918882, active_time_auc=0.918361, active_seconds_at_step_horizon=1950.495, cls_path_latency_median_ms=35.173855, cls_path_latency_p90_ms=36.264961; error=none
<!-- autoresearch-operation:{"content_sha256":"0a02c1e1d7f1d67b02d72289dc0038d86474f0fc37dff98df9ba3f1317908276","operation_id":"compass-refine-v2-and-token-depth-interpretation"} -->

## Recurrent refinement wave 2 and frozen J token routing

[Refinement data and interpretation](diagnostics/compass-refine-v2/README.md). Stop for review. R2 reached 92.84% versus 92.82% for R0. R4 reached 92.14%. Both missed the required gain. Each resumed after a host restart with one incomplete accumulation window. See the restart sensitivity estimates. R2's 12-block exit localized 47.42% of synthetic signals versus 44.04% at depth 16. A future test could isolate an early dense readout from the final global readout.

[Per-patch routing on frozen J](diagnostics/token-depth-v1/README.md). The affine 64/32/16/8 schedule gave 92.86% combined accuracy, versus 92.02% random, 92.88% uniform three and 93.02% uniform four. All eight global tokens remained active. Only batch 512 showed a latency advantage over three passes among tested batches. Mirror retrieval fell to 66.38% versus 79.90% for three uniform passes. A future test could align features across exit depths before dense prediction. No further training authorized by this study. Retain checkpoints and omit the official test.
<!-- autoresearch-operation:{"content_sha256":"af9161a11eea1a2f33e3daa8392ec333d1fc675ccfb72675622eaaf624b145c4","operation_id":"token-depth-v2-frozen-screen"} -->

## Frozen J inference budgets A–E

[Results, methods and timing frontiers](diagnostics/token-depth-v2/README.md). Retained the frozen affine router. Tested 21 learned policies and matched random selections plus four uniform controls. Use uniform three for single images. Four visits at 50% retention cut 16×16 batch-32 latency by 24.0% versus uniform four. It scored 92.90% versus 93.02% on the 8×8 combined probe but reduced mirror retrieval by 13.64 points. The larger grids measure latency only. Before deployment, test whether native higher-resolution inputs preserve the classification tradeoff and whether aligning exit features improves spatial retrieval. No pretraining or official test use. GPU 1 evaluated quality and GPU 2 measured latency, each at 250 W.
<!-- autoresearch-operation:{"content_sha256":"7ff5910fe597339b9152f3ea24c8f6c4ea3bcf56914863769e89a032572d81ea","operation_id":"token-depth-v3-screen"} -->

## Frozen J budget transfer

[Results and methods](diagnostics/token-depth-v3/README.md). Tested 53 paths with one fixed downstream head, lightweight alternatives, and two dense extrapolation strategies through 32 visits. Three visits using slots 1, 2 and 4 reached 92.76% versus 93.04% at four. Preserving the ending stayed within 0.50 points through 13 visits by point estimate but spatial quality fell. Last-slot maps fitted on dense traces raised routed coverage from 6/39 to 12/39 at the same limit. Recommended next study isolates depth and retention sampling in one student forward. No new pretraining, official test use or default changes. GPUs 1 and 2 ran at 250 W. High-resolution timings measure cost only.
<!-- autoresearch-operation:{"content_sha256":"80c6e109efd34d8c86ceecfbbafd70c1dbf451f8d88590a827827f7a3c3428b0","operation_id":"compass-drop-v1-plan"} -->

## Structured depth on J, compass-drop-v1 and linked mixed group

Run six matched seed-0 continuations from J for 50 epochs after one-epoch restore checks. Retain every checkpoint. The teacher always runs four iterations. Only student core stochastic depth changes. Keep expected core branch work near 90 percent.
- A uses Independent 10 percent residual drop as in J.
- B uses Drop 10 percent of whole blocks with inverse keep scaling.
- C uses Skip 10 percent of iterations independently with no scaling.
- D uses Skip 20 percent independently on visits two and three only without scaling.
- E uses Nested prefix truncation with 1/15 each for one through three visits and 80 percent full depth, no scaling.
- F uses Drop 5 percent of residuals plus unscaled middle iteration skips at 2/19 each.

Fit one four-visit ridge readout per checkpoint on 40k training examples. Freeze it across all budgets. Require at least one point gain over A in mean validation accuracy for natural prefixes 1 and 12, with at most half a point lost at 1234. Inspect 123, alternate visits, extra iterations, token budgets, mirror correspondence, throughput and peak memory. Report coverage within 0.25, 0.5 and 1 point of A at full depth. No automatic promotion from online metrics. No official test evaluation.
<!-- autoresearch-operation:{"content_sha256":"a13068898d1b99ecbe52b8977c51e58524b395fd3dc5bc432cec462091c71210","operation_id":"e62f5068cb686417f65d53a77020e278"} -->

<!-- study:compass-drop-v1-smoke:phase:screened -->
## compass-drop-v1-smoke

- Question: Can structured residual skipping improve short-prefix accuracy at similar cost after continuation of J?
- Hypothesis: All weights restore and gradients stay finite.
- Mechanisms and exact changes:
  - `a`: Mechanism: Independent 10 percent residual drop as in J. Changes: Independent 10 percent residual drop as in J.
  - `b`: Mechanism: Drop 10 percent of whole blocks with inverse keep scaling. Changes: Drop 10 percent of whole blocks with inverse keep scaling.
  - `c`: Mechanism: Skip 10 percent of iterations independently with no scaling. Changes: Skip 10 percent of iterations independently with no scaling.
  - `d`: Mechanism: Skip 20 percent independently on visits two and three only without scaling. Changes: Skip 20 percent independently on visits two and three only without scaling.
- Launch code provenance:
  - `pretrain-a-seed0`: parent=`e2b01041ec07ab421fe96f229eb6317c7187882d` (`codex/research/compass-drop-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-b-seed0`: parent=`e2b01041ec07ab421fe96f229eb6317c7187882d` (`codex/research/compass-drop-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-c-seed0`: parent=`e2b01041ec07ab421fe96f229eb6317c7187882d` (`codex/research/compass-drop-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-d-seed0`: parent=`e2b01041ec07ab421fe96f229eb6317c7187882d` (`codex/research/compass-drop-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
- Phase: screened
- Winner: c
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-drop-v1-smoke/summary.json`; external_detail=True
- Conclusion: c qualified at seed 0. No replication or supervised evaluation was scheduled.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-a-seed0`: attempt=1; status=completed; decision=baseline; started=2026-12-30T20:44:38.082603+00:00; finished=2026-12-30T20:46:39.526395+00:00; terminal_event=542dd600-ea02-482c-b712-7818a231d980; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-drop-v1-smoke/runs/pretrain-a-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/ebf9c44c); checkpoint=retained; metrics=peak_accuracy=0.930600, final_accuracy=0.930600, step_to_90=43, step_to_95=43, active_seconds_to_90=95.466, active_seconds_to_95=95.466, step_auc=0.930600, active_time_auc=0.930600, active_seconds_at_step_horizon=95.466, cls_path_latency_median_ms=35.613697, cls_path_latency_p90_ms=36.364288; error=none
- `pretrain-b-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-30T20:44:38.119304+00:00; finished=2026-12-30T20:46:41.753252+00:00; terminal_event=2278f682-1c6f-42f6-8001-a937ec233534; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-drop-v1-smoke/runs/pretrain-b-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/342f1f1f); checkpoint=retained; metrics=peak_accuracy=0.931000, final_accuracy=0.931000, step_to_90=43, step_to_95=43, active_seconds_to_90=96.396, active_seconds_to_95=96.396, step_auc=0.931000, active_time_auc=0.931000, active_seconds_at_step_horizon=96.396, cls_path_latency_median_ms=34.969088, cls_path_latency_p90_ms=36.298752; error=none
- `pretrain-c-seed0`: attempt=1; status=completed; decision=promoted; started=2026-12-30T20:46:47.220453+00:00; finished=2026-12-30T20:48:26.156742+00:00; terminal_event=ab8911f2-d475-4a28-a732-307e8ed97197; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-drop-v1-smoke/runs/pretrain-c-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/cde0c016); checkpoint=retained; metrics=peak_accuracy=0.931200, final_accuracy=0.931200, step_to_90=43, step_to_95=43, active_seconds_to_90=77.987, active_seconds_to_95=77.987, step_auc=0.931200, active_time_auc=0.931200, active_seconds_at_step_horizon=77.987, cls_path_latency_median_ms=35.711489, cls_path_latency_p90_ms=36.446175; error=none
- `pretrain-d-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-30T20:46:47.260222+00:00; finished=2026-12-30T20:48:38.659649+00:00; terminal_event=21db955d-5fdc-4be6-9c92-76f79b07b760; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-drop-v1-smoke/runs/pretrain-d-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/796a6987); checkpoint=retained; metrics=peak_accuracy=0.932000, final_accuracy=0.932000, step_to_90=43, step_to_95=43, active_seconds_to_90=90.094, active_seconds_to_95=90.094, step_auc=0.932000, active_time_auc=0.932000, active_seconds_at_step_horizon=90.094, cls_path_latency_median_ms=35.192320, cls_path_latency_p90_ms=36.328449; error=none
<!-- autoresearch-operation:{"content_sha256":"796f36f4965fd07d689376bb45ceedf6d8b4ee331748aaf91efde608b3163f4c","operation_id":"a00aec0a94c5fa189d7ab9e26454ca80"} -->

<!-- study:compass-drop-v1-mixed-smoke:phase:no-promotion -->
## compass-drop-v1-mixed-smoke

- Question: Can structured residual skipping improve short-prefix accuracy at similar cost after continuation of J?
- Hypothesis: All weights restore and gradients stay finite.
- Mechanisms and exact changes:
  - `e`: Mechanism: Nested prefix truncation with 1/15 each for one through three visits and 80 percent full depth, no scaling. Changes: Nested prefix truncation with 1/15 each for one through three visits and 80 percent full depth, no scaling.
  - `f`: Mechanism: Drop 5 percent of residuals plus unscaled middle iteration skips at 2/19 each. Changes: Drop 5 percent of residuals plus unscaled middle iteration skips at 2/19 each.
- Launch code provenance:
  - `pretrain-e-seed0`: parent=`e2b01041ec07ab421fe96f229eb6317c7187882d` (`codex/research/compass-drop-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-f-seed0`: parent=`e2b01041ec07ab421fe96f229eb6317c7187882d` (`codex/research/compass-drop-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-drop-v1-mixed-smoke/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-e-seed0`: attempt=1; status=completed; decision=baseline; started=2026-12-30T20:49:21.114964+00:00; finished=2026-12-30T20:51:05.902895+00:00; terminal_event=8b9e6372-4e97-4b7c-85ad-a3934e1ecc5f; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-drop-v1-mixed-smoke/runs/pretrain-e-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/acfd7e39); checkpoint=retained; metrics=peak_accuracy=0.932400, final_accuracy=0.932400, step_to_90=43, step_to_95=43, active_seconds_to_90=83.030, active_seconds_to_95=83.030, step_auc=0.932400, active_time_auc=0.932400, active_seconds_at_step_horizon=83.030, cls_path_latency_median_ms=35.722240, cls_path_latency_p90_ms=36.423679; error=none
- `pretrain-f-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-30T20:49:21.151034+00:00; finished=2026-12-30T20:51:00.919735+00:00; terminal_event=8faa345d-7e0f-4957-a995-9b945d748dd8; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-drop-v1-mixed-smoke/runs/pretrain-f-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/7b1f191e); checkpoint=retained; metrics=peak_accuracy=0.931200, final_accuracy=0.931200, step_to_90=43, step_to_95=43, active_seconds_to_90=78.918, active_seconds_to_95=78.918, step_auc=0.931200, active_time_auc=0.931200, active_seconds_at_step_horizon=78.918, cls_path_latency_median_ms=35.146240, cls_path_latency_p90_ms=36.453377; error=none
<!-- autoresearch-operation:{"content_sha256":"2264796ce1d1d5881b8028238dabc773eca1e733de4dd4001964ef42d07f9689","operation_id":"b4c0d40a3cd6031a6ffb53e811e89e6c"} -->

<!-- study:compass-drop-v1:phase:no-promotion -->
## compass-drop-v1

- Question: Can structured residual skipping improve short-prefix accuracy at similar cost after continuation of J?
- Hypothesis: Improve average fixed-readout accuracy at one and two visits by at least one point against A.
- Mechanisms and exact changes:
  - `a`: Mechanism: Independent 10 percent residual drop as in J. Changes: Independent 10 percent residual drop as in J.
  - `b`: Mechanism: Drop 10 percent of whole blocks with inverse keep scaling. Changes: Drop 10 percent of whole blocks with inverse keep scaling.
  - `c`: Mechanism: Skip 10 percent of iterations independently with no scaling. Changes: Skip 10 percent of iterations independently with no scaling.
  - `d`: Mechanism: Skip 20 percent independently on visits two and three only without scaling. Changes: Skip 20 percent independently on visits two and three only without scaling.
- Launch code provenance:
  - `pretrain-a-seed0`: parent=`8e7c08f6217b122d552f5d8b12579641a6f35b04` (`codex/research/compass-drop-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-b-seed0`: parent=`8e7c08f6217b122d552f5d8b12579641a6f35b04` (`codex/research/compass-drop-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-c-seed0`: parent=`8e7c08f6217b122d552f5d8b12579641a6f35b04` (`codex/research/compass-drop-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-d-seed0`: parent=`8e7c08f6217b122d552f5d8b12579641a6f35b04` (`codex/research/compass-drop-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-drop-v1/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-a-seed0`: attempt=1; status=completed; decision=baseline; started=2026-12-30T20:53:10.735208+00:00; finished=2026-12-30T21:23:43.823811+00:00; terminal_event=d1a38f4e-0365-47f9-b036-a693b7422221; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-drop-v1/runs/pretrain-a-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/2e4e6013); checkpoint=retained; metrics=peak_accuracy=0.936600, final_accuracy=0.936200, step_to_90=43, step_to_95=43, active_seconds_to_90=74.946, active_seconds_to_95=74.946, step_auc=0.934349, active_time_auc=0.934274, active_seconds_at_step_horizon=1811.706, cls_path_latency_median_ms=35.813887, cls_path_latency_p90_ms=36.576256; error=none
- `pretrain-b-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-30T20:53:10.772253+00:00; finished=2026-12-30T21:24:34.953194+00:00; terminal_event=ed4f8f3c-85ec-43e3-81c0-da976de6aac5; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-drop-v1/runs/pretrain-b-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/91680730); checkpoint=retained; metrics=peak_accuracy=0.937400, final_accuracy=0.936000, step_to_90=43, step_to_95=43, active_seconds_to_90=78.280, active_seconds_to_95=78.280, step_auc=0.935169, active_time_auc=0.935052, active_seconds_at_step_horizon=1862.119, cls_path_latency_median_ms=35.096577, cls_path_latency_p90_ms=36.084736; error=none
- `pretrain-c-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-30T21:25:24.765671+00:00; finished=2026-12-30T21:56:30.397178+00:00; terminal_event=11a5ee1b-c263-4646-942a-57e3a1357d6c; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-drop-v1/runs/pretrain-c-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/87459130); checkpoint=retained; metrics=peak_accuracy=0.933600, final_accuracy=0.931200, step_to_90=43, step_to_95=43, active_seconds_to_90=77.817, active_seconds_to_95=77.817, step_auc=0.931412, active_time_auc=0.931410, active_seconds_at_step_horizon=1844.091, cls_path_latency_median_ms=35.864574, cls_path_latency_p90_ms=36.582401; error=none
- `pretrain-d-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-30T21:25:24.803910+00:00; finished=2026-12-30T21:56:12.229044+00:00; terminal_event=6b7fdc57-42f6-4893-800b-2043c6599b97; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-drop-v1/runs/pretrain-d-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/8d033f41); checkpoint=retained; metrics=peak_accuracy=0.935000, final_accuracy=0.934200, step_to_90=43, step_to_95=43, active_seconds_to_90=80.447, active_seconds_to_95=80.447, step_auc=0.932920, active_time_auc=0.932840, active_seconds_at_step_horizon=1825.951, cls_path_latency_median_ms=35.184128, cls_path_latency_p90_ms=35.844097; error=none
<!-- autoresearch-operation:{"content_sha256":"70f173f5761466221162523550542dd67fc922782d7b28e666688d3ba1d46019","operation_id":"96d56cce011743da79816dad98e1a982"} -->

<!-- study:compass-drop-v1-mixed:phase:no-promotion -->
## compass-drop-v1-mixed

- Question: Can structured residual skipping improve short-prefix accuracy at similar cost after continuation of J?
- Hypothesis: Improve average fixed-readout accuracy at one and two visits by at least one point against A.
- Mechanisms and exact changes:
  - `e`: Mechanism: Nested prefix truncation with 1/15 each for one through three visits and 80 percent full depth, no scaling. Changes: Nested prefix truncation with 1/15 each for one through three visits and 80 percent full depth, no scaling.
  - `f`: Mechanism: Drop 5 percent of residuals plus unscaled middle iteration skips at 2/19 each. Changes: Drop 5 percent of residuals plus unscaled middle iteration skips at 2/19 each.
- Launch code provenance:
  - `pretrain-e-seed0`: parent=`8e7c08f6217b122d552f5d8b12579641a6f35b04` (`codex/research/compass-drop-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-f-seed0`: parent=`8e7c08f6217b122d552f5d8b12579641a6f35b04` (`codex/research/compass-drop-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-drop-v1-mixed/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-e-seed0`: attempt=1; status=completed; decision=baseline; started=2026-12-30T21:58:50.093631+00:00; finished=2026-12-30T22:29:55.240745+00:00; terminal_event=cb49240c-a988-4d25-963f-beb497f28715; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-drop-v1-mixed/runs/pretrain-e-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/38134546); checkpoint=retained; metrics=peak_accuracy=0.931400, final_accuracy=0.926000, step_to_90=43, step_to_95=43, active_seconds_to_90=82.614, active_seconds_to_95=82.614, step_auc=0.928097, active_time_auc=0.928215, active_seconds_at_step_horizon=1843.663, cls_path_latency_median_ms=35.878912, cls_path_latency_p90_ms=36.579327; error=none
- `pretrain-f-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-30T21:58:50.134944+00:00; finished=2026-12-30T22:29:16.342979+00:00; terminal_event=148c37a3-7ab8-40ac-8ffd-4ea516fc02fc; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-drop-v1-mixed/runs/pretrain-f-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/acf21a2a); checkpoint=retained; metrics=peak_accuracy=0.937800, final_accuracy=0.935200, step_to_90=43, step_to_95=43, active_seconds_to_90=75.252, active_seconds_to_95=75.252, step_auc=0.935135, active_time_auc=0.935035, active_seconds_at_step_horizon=1804.938, cls_path_latency_median_ms=35.225088, cls_path_latency_p90_ms=36.378624; error=none
<!-- autoresearch-operation:{"content_sha256":"f5bf51e1e32ea1a90d1eb2b49048c40a04f70ce1f7a71e9e00d0512988d3f73a","operation_id":"compass-drop-v1-analysis"} -->

## Structured depth comparison across both groups

All six 50-epoch seed-0 continuations and six smoke runs restored successfully. Relative to A, C/D/E/F pass the fixed four-visit ridge screen on point estimates. E improves one visit by 22.44 points but loses 0.44 at four, with uncertainty extending beyond the loss threshold. F improves the early mean by 2.54 points, gains 0.16 at four and retains 11 of 17 paths within one point of full A. The exploratory single all-depth readout already gives A 82.88% at one visit and 93.04% at four. Prioritize this downstream control before changing pretraining. See research/diagnostics/compass-drop-v1 for validation intervals, timings, spatial diagnostics and caveats. Keep all checkpoints. No automatic promotion.
<!-- autoresearch-operation:{"content_sha256":"4ab4f82940607263b456e60c3c709c1b84b0c037c8dcdc63a58f281b664bee27","operation_id":"compass-drop-v2-plan"} -->

## Combined depth and unlabeled readout, compass-drop-v2

At seed 0, G continues J for 50 epochs against A, E and F. H applies G from initialization for 400 epochs against saved J. No Gram loss. Keep 5% branch drop and split the remaining skip budget evenly between prefix truncations and middle skips, without visit rescaling. In 512 rows, nine each stop after one, two or three visits. From the remaining 485 rows independently omit 27 per middle visit. All 485 execute visit four. No extra trainable backbone parameters. Keep all checkpoints.

Require at least one point mean gain at natural exits one and two with the fixed four-visit ridge head, at most 0.5 points full loss versus A or J. Compare one supervised all-depth head separately. Fit a single unlabeled residual ridge map from balanced visits 1–3 to full pooled features, with identity at four. Use the first 40k training images, no validation tuning. Compare on 5k validation images against raw, exit-specific and shared supervised probes. Aim for at least half the mixed-head early gain with full accuracy unchanged. Check mirror correspondence and training costs. Online probe isolated from the encoder. No official test.
<!-- autoresearch-operation:{"content_sha256":"49bf99be9f2e9693573b4458c6faf849077ed8795b075553066a72285b45f1e6","operation_id":"1cb5294461587c856edc97de4a3a02da"} -->

<!-- study:compass-drop-v2-smoke:phase:no-promotion -->
## compass-drop-v2-smoke

- Question: Does a mixture of prefix and middle skips improve downward flexibility at fixed expected compute?
- Hypothesis: Both configurations train, validate and restore.
- Mechanisms and exact changes:
  - `g`: Mechanism: Hybrid G on a continuation of J. Changes: Hybrid G on a continuation of J.
  - `h`: Mechanism: Hybrid G on a fresh J initialization. Changes: Hybrid G on a fresh J initialization.
- Launch code provenance:
  - `pretrain-g-seed0`: parent=`73bd8cbd17fdc2291ec3753e0fd2ae20605aa7be` (`codex/research/compass-drop-v2`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-h-seed0`: parent=`73bd8cbd17fdc2291ec3753e0fd2ae20605aa7be` (`codex/research/compass-drop-v2`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-drop-v2-smoke/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-g-seed0`: attempt=1; status=completed; decision=baseline; started=2026-12-30T22:42:36.925579+00:00; finished=2026-12-30T22:44:13.193814+00:00; terminal_event=2d758eca-6710-48da-a300-b7034627b668; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-drop-v2-smoke/runs/pretrain-g-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/c507f92a); checkpoint=retained; metrics=peak_accuracy=0.931800, final_accuracy=0.931800, step_to_90=43, step_to_95=43, active_seconds_to_90=75.073, active_seconds_to_95=75.073, step_auc=0.931800, active_time_auc=0.931800, active_seconds_at_step_horizon=75.073, cls_path_latency_median_ms=35.682304, cls_path_latency_p90_ms=36.612095; error=none
- `pretrain-h-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-30T22:42:36.966447+00:00; finished=2026-12-30T22:44:11.974441+00:00; terminal_event=6edbe999-5839-4d42-a575-32b025b0e0bc; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-drop-v2-smoke/runs/pretrain-h-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/7150164d); checkpoint=retained; metrics=peak_accuracy=0.262200, final_accuracy=0.262200, step_to_90=censored, step_to_95=censored, active_seconds_to_90=censored, active_seconds_to_95=censored, step_auc=0.262200, active_time_auc=0.262200, active_seconds_at_step_horizon=74.708, cls_path_latency_median_ms=34.656736, cls_path_latency_p90_ms=35.628033; error=none
<!-- autoresearch-operation:{"content_sha256":"eced6dea97e003872c22094810ce2b4e2c3e694d895e58b5065882624139d221","operation_id":"14c5683850678d714658e5d6a83112c7"} -->

<!-- study:compass-drop-v2:phase:no-promotion -->
## compass-drop-v2

- Question: Does a mixture of prefix and middle skips improve downward flexibility at fixed expected compute?
- Hypothesis: Improve average fixed readout at one and two visits by one point, with at most half a point full loss.
- Mechanisms and exact changes:
  - `a`: Mechanism: Saved A continuation. Changes: Saved A continuation.
  - `g`: Mechanism: Hybrid G on a continuation of J. Changes: Hybrid G on a continuation of J.
- Launch code provenance:
  - `pretrain-g-seed0`: parent=`a23a627bdf83c5516b5c0a80fe805ff303d237ff` (`codex/research/compass-drop-v2`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-drop-v2/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-g-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-30T22:45:34.825620+00:00; finished=2026-12-30T23:16:02.692958+00:00; terminal_event=0302c77b-8a30-4f87-800c-c301bd518ffd; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-drop-v2/runs/pretrain-g-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/899e8b9f); checkpoint=retained; metrics=peak_accuracy=0.935600, final_accuracy=0.933200, step_to_90=43, step_to_95=43, active_seconds_to_90=74.400, active_seconds_to_95=74.400, step_auc=0.932804, active_time_auc=0.932764, active_seconds_at_step_horizon=1806.583, cls_path_latency_median_ms=34.963455, cls_path_latency_p90_ms=36.269054; error=none
<!-- autoresearch-operation:{"content_sha256":"3fa12221833eff1cb378f775c9750b364b9d3e50692d8bd555f4830d8db06890","operation_id":"1dba8d2687266d57aba44059af2431e3"} -->

<!-- study:compass-drop-v2-scratch:phase:no-promotion -->
## compass-drop-v2-scratch

- Question: Does a mixture of prefix and middle skips improve downward flexibility at fixed expected compute?
- Hypothesis: Improve average fixed readout at one and two visits by one point, with at most half a point full loss.
- Mechanisms and exact changes:
  - `j-norms`: Mechanism: H with separate pass norms and LayerScale at fixed depth. Changes: H with separate pass norms and LayerScale at fixed depth.
  - `h`: Mechanism: Hybrid G on a fresh J initialization. Changes: Hybrid G on a fresh J initialization.
- Launch code provenance:
  - `pretrain-h-seed0`: parent=`a23a627bdf83c5516b5c0a80fe805ff303d237ff` (`codex/research/compass-drop-v2`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-drop-v2-scratch/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-h-seed0`: attempt=1; status=completed; decision=rejected; started=2026-12-30T22:45:27.023421+00:00; finished=2026-12-31T02:36:10.612439+00:00; terminal_event=0dcafc72-b9e5-4ba6-a729-95ba495f46e2; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-drop-v2-scratch/runs/pretrain-h-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/f81af0f3); checkpoint=retained; metrics=peak_accuracy=0.927000, final_accuracy=0.924800, step_to_90=5220, step_to_95=7395, active_seconds_to_90=4176.423, active_seconds_to_95=5900.531, step_auc=0.845130, active_time_auc=0.843602, active_seconds_at_step_horizon=13822.905, cls_path_latency_median_ms=35.393538, cls_path_latency_p90_ms=36.324352; error=none
<!-- autoresearch-operation:{"content_sha256":"dab2557413d957b23683e3c452dd21796828ad91bc9eecff19d23d9d5d34f58f","operation_id":"compass-drop-v2-outcome"} -->

## Combined depth outcome

G passed the fixed continuation criterion at +9.31 early points and +0.02 full versus A. H missed the full criterion at −0.62 versus J and lost 10.23 points in full mirror correspondence. Shared unlabeled alignment exceeded half-recovery for both and preserved full predictions exactly. Prefer post-hoc alignment on existing weights before changing the training schedule. See research/diagnostics/compass-drop-v2 for all 102 paths, readout controls, paired intervals, cost and limitations. Keep both checkpoints. No extensions or official test.
<!-- autoresearch-operation:{"content_sha256":"013dfbdcd5b2f0b847949df99af83d73c07e588724ea5254cb8264c0980db93c","operation_id":"token-align-v1-complete"} -->

## Frozen token alignment on J and G

See research/diagnostics/token-align-v1. Completed 17 paths per checkpoint and 912 timing trials on GPUs 1 and 2 at 250 W. All token-only maps missed at least one primary criterion. On eight held-out sparse paths rank 32 improved mean visual accuracy by 19.00 points for J and 13.50 for G, and synthetic localization by 10.27 and 7.18 points. Dense extra visits lost localization. Exploratory separate pooled and rank-32 visual outputs with dense bypass at three or more visits preserved the sparse gains at 0.66% median overhead at batch 32. Keep weights in /mnt/data/token-align-v1. Confirm independently at higher resolution before changing defaults.
<!-- autoresearch-operation:{"content_sha256":"58c2c8dbd08671405b8413c79bb9c10bf2956ba5594beeacfb510167f6ecda7c","operation_id":"token-align-v2-completed"} -->

## Frozen age and strength alignment, token-align-v2

J and G completed 17 paths on CIFAR validation and Oxford Pet test at 14 and 16 grids. Across six unseen sparse paths, age improves mean Oxford foreground IoU by 0.25 points and mirror retrieval by 1.81 points over rank 32. None achieves a one-point IoU gain. Weak spot detection is near chance. Median added age readout cost is 3.15% at batch 32 versus 0.83% for rank 32. Keep rank 32 as the general control. All 600 timing trials and corrected unrestricted pointing measurements are recorded in research/diagnostics/token-align-v2. No new backbone training. Preserve local artifacts under /mnt/data/token-align-v2.
<!-- autoresearch-operation:{"content_sha256":"11be7c7e73d37adc49591a4a785c5f110bce33418364a960908fed0d1e364161","operation_id":"prefix-moe-v1-plan"} -->

## Prefix MoE v1 screening plan

Test a single learned top-one SwiGLU at block four, immediately before four passes through two dense shared blocks. Route every token including global tokens, with unit forward gain, a 0.01 balance penalty, no capacity truncation and no token drops by the router. Keep the existing stochastic-depth policy. M1 uses nine experts on D. M3 and M4 use four and eight experts on J. M6 sums one shared and one of eight routed branches of half width on J. The four-block predictor stays at FFN width 1536. Use the original 400-epoch, seed-0 orthogonal patch and NorMuon recipe without the unused Gram snapshot. Run one epoch per arm in a separate smoke study, then M1/M3 and M4/M6 at 250 W on GPUs 1 and 2.

Use saved A, D, J and recurrent R as references. M1 is the manifest baseline only. Test whether M1 recovers the gap to D and beats R with similar parameters. Compare M3, M4 and M6 with J. Favor gains in final and peak accuracy at similar training throughput (within 5%) and no deterioration in visual probe or correspondence. Record time to 87.685%, training cost, resource use, router load and gradients, masked and mirrored routing consistency, frozen early exits and nested token budgets. Require finite gradients, active experts and repeatable checkpoint restoration. One seed can motivate confirmation only. Do not access the official test split.
<!-- autoresearch-operation:{"content_sha256":"2d08c785bcf037596a876890577dda75191861f1cf5c56c82e42653080e8016b","operation_id":"318ef6bfb9c7d7e9533206c2e6e581b4"} -->

<!-- study:prefix-moe-v1-smoke:phase:no-promotion -->
## prefix-moe-v1-smoke

- Question: Does a single learned top-one prefix MoE improve quality per unit time over D, J and recurrent routing R?
- Hypothesis: M1 beats R at matched capacity. Additional experts improve the quality of J.
- Mechanisms and exact changes:
  - `m1`: Mechanism: Block four only, 9 routed experts on D. Changes: Block four only, 9 routed experts on D.
  - `m3`: Mechanism: Block four only, 4 routed experts on J. Changes: Block four only, 4 routed experts on J.
  - `m4`: Mechanism: Block four only, 8 routed experts on J. Changes: Block four only, 8 routed experts on J.
  - `m6`: Mechanism: Block four only, 8 routed experts on J, shared and routed half-width branches. Changes: Block four only, 8 routed experts on J, shared and routed half-width branches.
- Launch code provenance:
  - `pretrain-m1-seed0`: parent=`6ff99f805fbf31fa7450397f9a158716c0464af5` (`codex/research/prefix-moe-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-m3-seed0`: parent=`6ff99f805fbf31fa7450397f9a158716c0464af5` (`codex/research/prefix-moe-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-m4-seed0`: parent=`6ff99f805fbf31fa7450397f9a158716c0464af5` (`codex/research/prefix-moe-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-m6-seed0`: parent=`6ff99f805fbf31fa7450397f9a158716c0464af5` (`codex/research/prefix-moe-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/prefix-moe-v1-smoke/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-m1-seed0`: attempt=1; status=completed; decision=baseline; started=2027-01-01T11:55:02.793300+00:00; finished=2027-01-01T11:56:30.390832+00:00; terminal_event=24e2bb71-233a-44ae-bac1-572ee02055c9; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/prefix-moe-v1-smoke/runs/pretrain-m1-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/9c7cfb0a); checkpoint=retained; metrics=peak_accuracy=0.250800, final_accuracy=0.250800, step_to_90=43, step_to_95=43, active_seconds_to_90=67.063, active_seconds_to_95=67.063, step_auc=0.250800, active_time_auc=0.250800, active_seconds_at_step_horizon=67.063, cls_path_latency_median_ms=35.267073, cls_path_latency_p90_ms=36.322304; error=none
- `pretrain-m3-seed0`: attempt=1; status=completed; decision=rejected; started=2027-01-01T11:55:02.836265+00:00; finished=2027-01-01T11:56:39.491677+00:00; terminal_event=7ba34361-9980-4182-88ae-c5970b8b4213; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/prefix-moe-v1-smoke/runs/pretrain-m3-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/e4e78e0a); checkpoint=retained; metrics=peak_accuracy=0.260200, final_accuracy=0.260200, step_to_90=43, step_to_95=43, active_seconds_to_90=75.504, active_seconds_to_95=75.504, step_auc=0.260200, active_time_auc=0.260200, active_seconds_at_step_horizon=75.504, cls_path_latency_median_ms=34.734592, cls_path_latency_p90_ms=35.440639; error=none
- `pretrain-m4-seed0`: attempt=1; status=completed; decision=rejected; started=2027-01-01T11:57:16.457143+00:00; finished=2027-01-01T11:58:53.421768+00:00; terminal_event=67721001-8599-40fd-8b77-6f9cb758870a; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/prefix-moe-v1-smoke/runs/pretrain-m4-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/787ca68f); checkpoint=retained; metrics=peak_accuracy=0.258200, final_accuracy=0.258200, step_to_90=43, step_to_95=43, active_seconds_to_90=76.254, active_seconds_to_95=76.254, step_auc=0.258200, active_time_auc=0.258200, active_seconds_at_step_horizon=76.254, cls_path_latency_median_ms=35.365376, cls_path_latency_p90_ms=36.155392; error=none
- `pretrain-m6-seed0`: attempt=1; status=completed; decision=rejected; started=2027-01-01T11:57:16.503299+00:00; finished=2027-01-01T11:58:52.607414+00:00; terminal_event=15126db9-380c-4d16-808c-836478167c10; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/prefix-moe-v1-smoke/runs/pretrain-m6-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/a47dcd9f); checkpoint=retained; metrics=peak_accuracy=0.252400, final_accuracy=0.252400, step_to_90=43, step_to_95=43, active_seconds_to_90=75.612, active_seconds_to_95=75.612, step_auc=0.252400, active_time_auc=0.252400, active_seconds_at_step_horizon=75.612, cls_path_latency_median_ms=34.748415, cls_path_latency_p90_ms=35.546112; error=none
<!-- autoresearch-operation:{"content_sha256":"dbb7bed42113d3975aa552812117299d6a2a76ae880e08009f9aeea052f7bd26","operation_id":"98dc7c5e013468d7c866ee4beb83bc6d"} -->

<!-- study:prefix-moe-v1:phase:screened -->
## prefix-moe-v1

- Question: Does a single learned top-one prefix MoE improve quality per unit time over D, J and recurrent routing R?
- Hypothesis: M1 beats R at matched capacity. Additional experts improve the quality of J.
- Mechanisms and exact changes:
  - `m1`: Mechanism: Block four only, 9 routed experts on D. Changes: Block four only, 9 routed experts on D.
  - `m3`: Mechanism: Block four only, 4 routed experts on J. Changes: Block four only, 4 routed experts on J.
  - `m4`: Mechanism: Block four only, 8 routed experts on J. Changes: Block four only, 8 routed experts on J.
  - `m6`: Mechanism: Block four only, 8 routed experts on J, shared and routed half-width branches. Changes: Block four only, 8 routed experts on J, shared and routed half-width branches.
- Launch code provenance:
  - `pretrain-m1-seed0`: parent=`f6dbfa91ad112975d33780e357c30e19979f7088` (`codex/research/prefix-moe-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-m3-seed0`: parent=`f6dbfa91ad112975d33780e357c30e19979f7088` (`codex/research/prefix-moe-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-m4-seed0`: parent=`f6dbfa91ad112975d33780e357c30e19979f7088` (`codex/research/prefix-moe-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-m6-seed0`: parent=`f6dbfa91ad112975d33780e357c30e19979f7088` (`codex/research/prefix-moe-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
- Phase: screened
- Winner: m6
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/prefix-moe-v1/summary.json`; external_detail=True
- Conclusion: m6 qualified at seed 0. No replication or supervised evaluation was scheduled.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-m1-seed0`: attempt=1; status=completed; decision=baseline; started=2027-01-01T12:00:06.393433+00:00; finished=2027-01-01T14:57:22.487686+00:00; terminal_event=c0bb45ba-0741-4e39-b995-7e6de50c55d5; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/prefix-moe-v1/runs/pretrain-m1-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/b24138dd); checkpoint=retained; metrics=peak_accuracy=0.910800, final_accuracy=0.910800, step_to_90=5220, step_to_95=7395, active_seconds_to_90=3210.487, active_seconds_to_95=4530.548, step_auc=0.826010, active_time_auc=0.824795, active_seconds_at_step_horizon=10615.026, cls_path_latency_median_ms=35.331583, cls_path_latency_p90_ms=36.148224; error=none
- `pretrain-m3-seed0`: attempt=1; status=completed; decision=promoted; started=2027-01-01T12:00:06.463232+00:00; finished=2027-01-01T15:55:56.680459+00:00; terminal_event=24f2d331-3544-430a-840e-7244f4d6f391; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/prefix-moe-v1/runs/pretrain-m3-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/eaa5daac); checkpoint=retained; metrics=peak_accuracy=0.930200, final_accuracy=0.927600, step_to_90=3915, step_to_95=5655, active_seconds_to_90=3204.412, active_seconds_to_95=4613.798, step_auc=0.852112, active_time_auc=0.826457, active_seconds_at_step_horizon=14129.272, cls_path_latency_median_ms=34.734560, cls_path_latency_p90_ms=35.919872; error=none
- `pretrain-m4-seed0`: attempt=1; status=completed; decision=promoted; started=2027-01-01T14:57:44.637647+00:00; finished=2027-01-01T18:58:46.961187+00:00; terminal_event=5102de5c-b623-4dbd-a6ed-77d00bcbe065; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/prefix-moe-v1/runs/pretrain-m4-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/b0795b29); checkpoint=retained; metrics=peak_accuracy=0.926600, final_accuracy=0.925600, step_to_90=4350, step_to_95=5655, active_seconds_to_90=3635.082, active_seconds_to_95=4716.085, step_auc=0.848880, active_time_auc=0.821005, active_seconds_at_step_horizon=14440.129, cls_path_latency_median_ms=35.449856, cls_path_latency_p90_ms=36.355072; error=none
- `pretrain-m6-seed0`: attempt=1; status=completed; decision=promoted; started=2027-01-01T15:56:15.262375+00:00; finished=2027-01-01T19:51:08.280340+00:00; terminal_event=03a69bb6-1026-4209-9c11-255231995356; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/prefix-moe-v1/runs/pretrain-m6-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/358c0e29); checkpoint=retained; metrics=peak_accuracy=0.929800, final_accuracy=0.929600, step_to_90=3915, step_to_95=5220, active_seconds_to_90=3204.124, active_seconds_to_95=4258.948, step_auc=0.855032, active_time_auc=0.830493, active_seconds_at_step_horizon=14072.028, cls_path_latency_median_ms=34.961920, cls_path_latency_p90_ms=35.855358; error=none
<!-- autoresearch-operation:{"content_sha256":"3c94e3b9b3a1672ca48c3f015ea58a9db8b280ea636642807bcc32c6a87f9e47","operation_id":"prefix-moe-v1-conclusion"} -->

## Prefix MoE v1 interpretation

[Results and benchmarks](diagnostics/prefix-moe-v1/README.md). Retain J. M1 recovered 4.04 final points over recurrent R but finished 0.06 below D. M6 led the new arms at 92.96%, 0.42 below J. It matched J's visual probe and lost 2.89 points on mirror retrieval. All four missed their dense controls on time to 87.685%. Keep all checkpoints. Defer expert choice and recurrent assignment reuse. No replication or official test.
<!-- autoresearch-operation:{"content_sha256":"2b100388ec99f4461a1deea1805c08ef9dc4d3d0a9efe966de0cb7598070105b","operation_id":"moe-routing-v2-plan"} -->

## MoE routing v2 preregistration

Run two independent 400-epoch seed-0 screens, each after a one-epoch smoke test. Use the existing data split and recipe on GPUs 1 and 2 at 250 W. Keep all checkpoints. Do not evaluate the official test split.

* Choice versus saved M3. Each of four prefix experts takes the highest quarter of its softmax scores per image. Average duplicate outputs and keep the shortcut when no expert selects a token. Keep unit forward gain with a straight-through gradient. The fixed quota removes the need for a balancing loss. Test batch-level selection separately on frozen weights. Record assignment coverage and duplication by token type, agreement between the masked online and full EMA model, and visual and mirrored feature quality.
* Reuse versus saved R. Cache a top-one choice per token for each five-expert core bank on its first visit, before stochastic-depth row selection. Average the two balance penalties at 0.01. Use each bank's first gate for all four visits. Rebuild permutations on changing training subsets. Reuse them at inference. Measure fresh versus reused routing on both checkpoints, including churn, selection, permutation, projection and total latency. Historical R used host dispatch. Use the current GPU kernels for both inference controls.
* The manifest baseline is administrative. Require final accuracy within 0.3 points of each matched reference, stable gradients, and a spatial or latency improvement without a material regression in the other. Compare frozen visual probes, first-to-last exits, 87.685% time, peak memory, and 14×14 and 16×16 latency. No combined run or automatic extension.
<!-- autoresearch-operation:{"content_sha256":"c69f504cc57228d01b0934a103bb3cc5dd2299cd19049429607b52290e11f640","operation_id":"4f8e3f524e55d02ad8174aba65a0fa15"} -->

<!-- study:moe-routing-v2-smoke:phase:screened -->
## moe-routing-v2-smoke

- Question: Can per-image expert choice improve on M3, and can first-visit routing reuse improve on R?
- Hypothesis: Fixed-capacity selection improves dense quality or routing reuse reduces latency without loss of quality.
- Mechanisms and exact changes:
  - `choice`: Mechanism: Four prefix experts each choose one quarter of the tokens within each image. Changes: Four prefix experts each choose one quarter of the tokens within each image.
  - `reuse`: Mechanism: Cache assignments for each of two five-expert D core banks at visit one. Changes: Cache assignments for each of two five-expert D core banks at visit one.
- Launch code provenance:
  - `pretrain-choice-seed0`: parent=`2746e9fb3ee396ef9a679459dbbfa5ab0ae2db13` (`codex/research/moe-routing-v2`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-reuse-seed0`: parent=`2746e9fb3ee396ef9a679459dbbfa5ab0ae2db13` (`codex/research/moe-routing-v2`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
- Phase: screened
- Winner: reuse
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/moe-routing-v2-smoke/summary.json`; external_detail=True
- Conclusion: reuse qualified at seed 0. No replication or supervised evaluation was scheduled.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-choice-seed0`: attempt=1; status=completed; decision=baseline; started=2027-01-01T19:59:28.844193+00:00; finished=2027-01-01T20:01:06.001301+00:00; terminal_event=7d989d01-1984-4a44-821d-39a9d9fd81ca; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/moe-routing-v2-smoke/runs/pretrain-choice-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/1f4bdf35); checkpoint=retained; metrics=peak_accuracy=0.248200, final_accuracy=0.248200, step_to_90=43, step_to_95=43, active_seconds_to_90=76.384, active_seconds_to_95=76.384, step_auc=0.248200, active_time_auc=0.248200, active_seconds_at_step_horizon=76.384, cls_path_latency_median_ms=35.223553, cls_path_latency_p90_ms=36.169727; error=none
- `pretrain-reuse-seed0`: attempt=1; status=completed; decision=promoted; started=2027-01-01T19:59:28.894714+00:00; finished=2027-01-01T20:00:59.626969+00:00; terminal_event=b04b9f7b-b513-4707-b674-0648ae07ba88; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/moe-routing-v2-smoke/runs/pretrain-reuse-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/dcaa4311); checkpoint=retained; metrics=peak_accuracy=0.266000, final_accuracy=0.266000, step_to_90=43, step_to_95=43, active_seconds_to_90=70.414, active_seconds_to_95=70.414, step_auc=0.266000, active_time_auc=0.266000, active_seconds_at_step_horizon=70.414, cls_path_latency_median_ms=34.728447, cls_path_latency_p90_ms=35.725311; error=none
<!-- autoresearch-operation:{"content_sha256":"ecd1f9848a4ad09fff936df00b49d35212c82a46faf8b2d1d2c11b24560b3dd8","operation_id":"dcf1e2f3d22c199eb215ac0d7fd6b321"} -->

<!-- study:moe-routing-v2:phase:no-promotion -->
## moe-routing-v2

- Question: Can per-image expert choice improve on M3, and can first-visit routing reuse improve on R?
- Hypothesis: Fixed-capacity selection improves dense quality or routing reuse reduces latency without loss of quality.
- Mechanisms and exact changes:
  - `choice`: Mechanism: Four prefix experts each choose one quarter of the tokens within each image. Changes: Four prefix experts each choose one quarter of the tokens within each image.
  - `reuse`: Mechanism: Cache assignments for each of two five-expert D core banks at visit one. Changes: Cache assignments for each of two five-expert D core banks at visit one.
- Launch code provenance:
  - `pretrain-choice-seed0`: parent=`c5c917e69563bc687b53f4a56b0c8505a3b2cb26` (`codex/research/moe-routing-v2`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-reuse-seed0`: parent=`c5c917e69563bc687b53f4a56b0c8505a3b2cb26` (`codex/research/moe-routing-v2`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/moe-routing-v2/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-choice-seed0`: attempt=1; status=completed; decision=baseline; started=2027-01-01T20:02:13.421432+00:00; finished=2027-01-01T23:59:47.732378+00:00; terminal_event=0b5a8f32-5f74-41e8-87d6-feca2b19a5c8; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/moe-routing-v2/runs/pretrain-choice-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/a4037643); checkpoint=retained; metrics=peak_accuracy=0.931600, final_accuracy=0.927800, step_to_90=4785, step_to_95=6525, active_seconds_to_90=3950.951, active_seconds_to_95=5372.803, step_auc=0.852657, active_time_auc=0.835370, active_seconds_at_step_horizon=14233.307, cls_path_latency_median_ms=35.407360, cls_path_latency_p90_ms=36.153343; error=none
- `pretrain-reuse-seed0`: attempt=1; status=completed; decision=rejected; started=2027-01-01T20:02:13.468723+00:00; finished=2027-01-01T23:17:56.920493+00:00; terminal_event=86e2912d-f35c-47c9-8082-4b33462bb2aa; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/moe-routing-v2/runs/pretrain-reuse-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/992b32df); checkpoint=retained; metrics=peak_accuracy=0.871200, final_accuracy=0.860800, step_to_90=6525, step_to_95=censored, active_seconds_to_90=4421.491, active_seconds_to_95=censored, step_auc=0.807463, active_time_auc=0.806347, active_seconds_at_step_horizon=11721.015, cls_path_latency_median_ms=34.775040, cls_path_latency_p90_ms=35.649536; error=none
<!-- autoresearch-operation:{"content_sha256":"5e54c967e8d3bd07d28cde5a5b7851557e2dd4bdcb32899b4d0dc619d818bc3d","operation_id":"moe-routing-v2-result"} -->

## Routing v2 interpretation

[Matched comparisons and frozen diagnostics](diagnostics/moe-routing-v2/README.md). Choice finished at 92.78% versus 92.76% for M3. Frozen mirror retrieval increased 3.68 points with a 0.20-point visual probe loss. Retain per-image expert choice for higher-resolution spatial tests. Reuse finished at 86.08% versus R at 87.04%. It saved 5.8–10.2% at batch 32 on 14×14 and 16×16 with identical GPU dispatch but missed the accuracy criterion. Neither recurrent arm reached 87.685%. Keep J and retain all checkpoints. No additional training or official test.
<!-- autoresearch-operation:{"content_sha256":"377fff0f02851d4a5762e726cdb0c352d784e11da286fcadfd59f59c31e432da","operation_id":"moe-placement-v1-plan"} -->

## Expert-choice placement v1 plan

Compare two new 400-epoch seed-0 screens with the previous prefix choice and dense J. Core runs ABCD [E F-MoE] × 4 with independent selections on each visit. Suffix runs ABC [D E] × 4 F-MoE. Keep four per-image experts at width 3584 with equal quotas and residual bypass, six physical blocks, twelve effective blocks, independent per-visit norms and LayerScale, and the same 1536-wide predictor, optimizer, initialization and data. Keep specialized QKV on physical blocks one to four. D therefore executes four times in the suffix schedule. This comparison changes loop placement along with expert location. Each new encoder has 42,618,624 parameters excluding heads. Gram remains off.

Smoke and restore both checkpoints first. Use GPUs 1 and 2 at 250 W. Compare final accuracy within 0.3 points and frozen visual within 0.5 of prefix choice. Look for a classification or spatial gain without a material latency regression. Measure time to 87.685%, training cost, routing coverage and churn, independent probes at the four matched depths, mirror retrieval with unrelated-position control, and 14×14 and 16×16 inference. Suffix exits include the final block. The manifest baseline is administrative. Retain artifacts and do not use the official test split or launch extensions.
<!-- autoresearch-operation:{"content_sha256":"5239b6ecda6c3bedf24085b40422919c171336598ad73c16507359a6bb96f0b2","operation_id":"ec928d98f1c00f2723e928960c893ca8"} -->

<!-- study:moe-placement-v1-smoke:phase:no-promotion -->
## moe-placement-v1-smoke

- Question: Where does per-image expert choice best preserve global and spatial representations at twelve effective blocks?
- Hypothesis: Repeated expert selection or one post-loop bank improves on the saved prefix placement.
- Mechanisms and exact changes:
  - `core`: Mechanism: ABCD [E F-MoE] x4 with fresh selections each visit. Changes: ABCD [E F-MoE] x4 with fresh selections each visit.
  - `suffix`: Mechanism: ABC [D E] x4 F-MoE with one bank after the loop. Changes: ABC [D E] x4 F-MoE with one bank after the loop.
- Launch code provenance:
  - `pretrain-core-seed0`: parent=`16c15e6fb7ee1867e0061a9a77d367c02c544cdb` (`codex/research/moe-placement-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-suffix-seed0`: parent=`16c15e6fb7ee1867e0061a9a77d367c02c544cdb` (`codex/research/moe-placement-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/moe-placement-v1-smoke/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-core-seed0`: attempt=1; status=completed; decision=baseline; started=2027-01-02T00:14:32.229776+00:00; finished=2027-01-02T00:16:12.199131+00:00; terminal_event=28344fad-06c0-487f-bca9-2972494b18f7; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/moe-placement-v1-smoke/runs/pretrain-core-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/5987b799); checkpoint=retained; metrics=peak_accuracy=0.253000, final_accuracy=0.253000, step_to_90=43, step_to_95=43, active_seconds_to_90=78.418, active_seconds_to_95=78.418, step_auc=0.253000, active_time_auc=0.253000, active_seconds_at_step_horizon=78.418, cls_path_latency_median_ms=35.109375, cls_path_latency_p90_ms=36.036610; error=none
- `pretrain-suffix-seed0`: attempt=1; status=completed; decision=rejected; started=2027-01-02T00:14:32.278101+00:00; finished=2027-01-02T00:16:09.144709+00:00; terminal_event=bbc50ac3-a3c2-4b27-909b-9fd833713f4d; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/moe-placement-v1-smoke/runs/pretrain-suffix-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/d61fe695); checkpoint=retained; metrics=peak_accuracy=0.260000, final_accuracy=0.260000, step_to_90=43, step_to_95=43, active_seconds_to_90=76.345, active_seconds_to_95=76.345, step_auc=0.260000, active_time_auc=0.260000, active_seconds_at_step_horizon=76.345, cls_path_latency_median_ms=34.610687, cls_path_latency_p90_ms=35.645439; error=none
<!-- autoresearch-operation:{"content_sha256":"e27c1defedf37ed6dbd8e4edc7480293a66adbf1cd00f37813cb9b90bdd3043f","operation_id":"f4a360b93614f011a4e66c56ecf1b1ad"} -->

<!-- study:moe-placement-v1:phase:no-promotion -->
## moe-placement-v1

- Question: Where does per-image expert choice best preserve global and spatial representations at twelve effective blocks?
- Hypothesis: Repeated expert selection or one post-loop bank improves on the saved prefix placement.
- Mechanisms and exact changes:
  - `core`: Mechanism: ABCD [E F-MoE] x4 with fresh selections each visit. Changes: ABCD [E F-MoE] x4 with fresh selections each visit.
  - `suffix`: Mechanism: ABC [D E] x4 F-MoE with one bank after the loop. Changes: ABC [D E] x4 F-MoE with one bank after the loop.
- Launch code provenance:
  - `pretrain-core-seed0`: parent=`293cd5d61f6dcfb8af4c69b1c5ea4f8514c2fa42` (`codex/research/moe-placement-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-suffix-seed0`: parent=`293cd5d61f6dcfb8af4c69b1c5ea4f8514c2fa42` (`codex/research/moe-placement-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/moe-placement-v1/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-core-seed0`: attempt=1; status=completed; decision=baseline; started=2027-01-02T00:17:18.846016+00:00; finished=2027-01-02T04:28:37.023253+00:00; terminal_event=cd7bfff6-6081-4d32-8b11-cf588a7f6ee4; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/moe-placement-v1/runs/pretrain-core-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/b660d1ed); checkpoint=retained; metrics=peak_accuracy=0.921200, final_accuracy=0.915600, step_to_90=4350, step_to_95=6090, active_seconds_to_90=3798.708, active_seconds_to_95=5301.503, step_auc=0.847710, active_time_auc=0.842575, active_seconds_at_step_horizon=15056.500, cls_path_latency_median_ms=35.232256, cls_path_latency_p90_ms=36.024319; error=none
- `pretrain-suffix-seed0`: attempt=1; status=completed; decision=rejected; started=2027-01-02T00:17:18.895196+00:00; finished=2027-01-02T04:15:03.570203+00:00; terminal_event=41fed9bf-50d2-45e7-824a-4e2194e1eddb; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/moe-placement-v1/runs/pretrain-suffix-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/65f1f2fc); checkpoint=retained; metrics=peak_accuracy=0.863000, final_accuracy=0.856600, step_to_90=5220, step_to_95=censored, active_seconds_to_90=4297.066, active_seconds_to_95=censored, step_auc=0.806410, active_time_auc=0.805592, active_seconds_at_step_horizon=14243.591, cls_path_latency_median_ms=34.690048, cls_path_latency_p90_ms=35.801086; error=none
<!-- autoresearch-operation:{"content_sha256":"56f2d1f125dc7d09cd7d9ff986e1012d615f4e35daa2c51a2bd1d8b45b50842c","operation_id":"moe-placement-v1-result"} -->

## Expert-choice placement v1 interpretation

[Matched placement results and diagnostics](diagnostics/moe-placement-v1/README.md).
Keep dense J as the reference. Prefix led the expert models. Core and suffix lost 1.22
and 7.12 final validation points versus prefix. Both lost spatial correspondence.
A dense ABC [D E] × 4 F control would isolate the suffix schedule from expert routing.
<!-- autoresearch-operation:{"content_sha256":"8829316aac40957df34ab0b74e14ef3b084f8cdeafc9bc2b8dad79b58a2ea363","operation_id":"moe-diversity-v1-result"} -->

## Frozen prefix MoE diversity

[Diagnostics and paired results](diagnostics/moe-diversity-v1/README.md). Both seed-0 banks
showed distinct patch responses and appearance preferences. Bypassing block four's MLP cost
0.08 points for expert choice, 0.10 for M3 and 0.36 for dense J. The first two changes are
within paired uncertainty. No retraining or test evaluation. A matched training control without
the fourth MLP would distinguish training utility from inference dependence.
<!-- autoresearch-operation:{"content_sha256":"f85227abf1651971fa47af332ff44c70784c89660907b1f36ab509835f139de5","operation_id":"a69409520df41fe5d44ca74bf3e27191"} -->

<!-- study:compass-stream-v1-smoke:phase:no-promotion -->
## compass-stream-v1-smoke

- Question: Does separating CLS and registers from visual tokens in projection layers improve looped J without routing?
- Hypothesis: Token-type projections improve semantic or spatial accuracy at fixed active matrix FLOPs.
- Mechanisms and exact changes:
  - `mlp`: Mechanism: Split both SwiGLU projections in all blocks. Keep J attention. Changes: Split both SwiGLU projections in all blocks. Keep J attention.
  - `mhsa`: Mechanism: Split QKV and attention output in all blocks. Keep joint attention and shared MLP. Changes: Split QKV and attention output in all blocks. Keep joint attention and shared MLP.
- Launch code provenance:
  - `pretrain-mhsa-seed0`: parent=`c976171948c365ccc6365b2bcfdd06657d93864d` (`codex/research/compass-stream-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-mlp-seed0`: parent=`c976171948c365ccc6365b2bcfdd06657d93864d` (`codex/research/compass-stream-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-stream-v1-smoke/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-mhsa-seed0`: attempt=1; status=completed; decision=rejected; started=2027-01-02T14:25:50.580960+00:00; finished=2027-01-02T14:27:36.783354+00:00; terminal_event=62073a28-3002-459b-94d6-3e32a0e7e864; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-stream-v1-smoke/runs/pretrain-mhsa-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/ce29c75a); checkpoint=retained; metrics=peak_accuracy=0.260000, final_accuracy=0.260000, step_to_90=43, step_to_95=43, active_seconds_to_90=84.653, active_seconds_to_95=84.653, step_auc=0.260000, active_time_auc=0.260000, active_seconds_at_step_horizon=84.653, cls_path_latency_median_ms=34.573824, cls_path_latency_p90_ms=35.667969; error=none
- `pretrain-mlp-seed0`: attempt=1; status=completed; decision=baseline; started=2027-01-02T14:25:50.501776+00:00; finished=2027-01-02T14:27:37.351884+00:00; terminal_event=5dd2bf31-9e9c-46f3-981e-7507d36c5bbd; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-stream-v1-smoke/runs/pretrain-mlp-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/0e9d4f00); checkpoint=retained; metrics=peak_accuracy=0.257600, final_accuracy=0.257600, step_to_90=43, step_to_95=43, active_seconds_to_90=82.026, active_seconds_to_95=82.026, step_auc=0.257600, active_time_auc=0.257600, active_seconds_at_step_horizon=82.026, cls_path_latency_median_ms=35.217920, cls_path_latency_p90_ms=36.055038; error=none
<!-- autoresearch-operation:{"content_sha256":"8200296cee6b6954f02b80b2fa06de1a30d5605b6e66987222116ef816f406c0","operation_id":"a2fe8747e55e18065782cc5849efdb1d"} -->

<!-- study:compass-stream-v1:phase:no-promotion -->
## compass-stream-v1

- Question: Does separating CLS and registers from visual tokens in projection layers improve looped J without routing?
- Hypothesis: Token-type projections improve semantic or spatial accuracy at fixed active matrix FLOPs.
- Mechanisms and exact changes:
  - `j-norms`: Mechanism: H with separate pass norms and LayerScale at fixed depth. Changes: H with separate pass norms and LayerScale at fixed depth.
  - `mlp`: Mechanism: Split both SwiGLU projections in all blocks. Keep J attention. Changes: Split both SwiGLU projections in all blocks. Keep J attention.
  - `mhsa`: Mechanism: Split QKV and attention output in all blocks. Keep joint attention and shared MLP. Changes: Split QKV and attention output in all blocks. Keep joint attention and shared MLP.
- Launch code provenance:
  - `pretrain-mhsa-seed0`: parent=`8df8e6c784baf9a4842ebcb999f016793d1e4422` (`codex/research/compass-stream-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
  - `pretrain-mlp-seed0`: parent=`8df8e6c784baf9a4842ebcb999f016793d1e4422` (`codex/research/compass-stream-v1`), mjepa=`8cd62e633355b3a390742dd398517340cfd1176b` (`codex/research/compass-gram-v1`), vit=`a47e1536e303173bfd5f6b6736db6c0f97223eed` (`codex/research/compass-loop-v7`)
- Phase: no-promotion
- Winner: none
- External tracker: provider=W&B; account=tidalpaladin; project=mjepa-cifar10; authorized=True; approved_data_classes=metrics, configs, provenance
- Detail location: local summary and raw metrics under `/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-stream-v1/summary.json`; external_detail=True
- Conclusion: No seed-0 candidate met a promotion threshold.
- Follow-up: record interpretation and the next falsifiable hypothesis.
- Checkpoint disposition: see each run below; deleted weights are not recoverable.

- `pretrain-mhsa-seed0`: attempt=1; status=completed; decision=rejected; started=2027-01-02T14:28:53.282321+00:00; finished=2027-01-02T18:25:56.972826+00:00; terminal_event=caf64235-fe4d-4844-96f6-5227e7bbc221; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-stream-v1/runs/pretrain-mhsa-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/aba484af); checkpoint=retained; metrics=peak_accuracy=0.931000, final_accuracy=0.924600, step_to_90=4785, step_to_95=7395, active_seconds_to_90=3921.455, active_seconds_to_95=6048.321, step_auc=0.851092, active_time_auc=0.847880, active_seconds_at_step_horizon=14202.118, cls_path_latency_median_ms=34.676735, cls_path_latency_p90_ms=35.321857; error=none
- `pretrain-mlp-seed0`: attempt=1; status=completed; decision=rejected; started=2027-01-02T14:28:53.229455+00:00; finished=2027-01-02T18:29:04.614549+00:00; terminal_event=71634d7e-b0ad-4c0f-8be6-944670f361c3; artifacts=`/home/tidal/Documents/cifar-loop-study/mjepa-cifar10/logs/research/compass-stream-v1/runs/pretrain-mlp-seed0`; W&B=[run](https://forge.coreweave.com/wandb/tidalpaladin/mjepa-cifar10/runs/40f370fe); checkpoint=retained; metrics=peak_accuracy=0.929400, final_accuracy=0.926200, step_to_90=4785, step_to_95=6525, active_seconds_to_90=3981.231, active_seconds_to_95=5417.706, step_auc=0.853532, active_time_auc=0.849212, active_seconds_at_step_horizon=14389.450, cls_path_latency_median_ms=35.246592, cls_path_latency_p90_ms=36.111359; error=none
<!-- autoresearch-operation:{"content_sha256":"840be0af3497f25eeaca2b7b5944514fa7abd907c4bd65115691792a9c8bf60f","operation_id":"compass-stream-v1-result"} -->

### Projection streams against J

Keep J. Both variants finished 17,400 updates and passed checkpoint replay. MLP and MHSA lost 0.76 and 0.92 points of final validation accuracy and 2.83 and 15.15 points of mirrored retrieval respectively. Neither met the prespecified screen. See [probes, costs and paired comparisons](diagnostics/compass-stream-v1/README.md). The controller could not deliver all notifications to the active thread. Local terminal records and metrics confirmed completion.
