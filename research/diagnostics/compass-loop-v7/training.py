import json
import math
import statistics
from pathlib import Path


out = {}
for name, study, run in [
    ("reference", "compass-loop-v3", "j-norms"),
    *((k, "compass-loop-v7", k) for k in ("w-moderate", "x-strong")),
    *((k, "compass-loop-v7-core", k) for k in ("y-anchor", "z-rank", "aa-staged")),
]:
    d = Path("logs/research") / study / "runs" / f"pretrain-{run}-seed0"
    rows = list(map(json.loads, (d / "metrics.jsonl").read_text().splitlines()))
    assert all(math.isfinite(x) for r in rows for x in r.values() if isinstance(x, float))
    v = [r for r in rows if "probe/validation_accuracy" in r]
    assert len(v) == 40 and v[-1]["_step"] == 17400
    a = [100 * r["probe/validation_accuracy"] for r in v]
    times = [r["convergence/active_seconds"] for r in v]
    grads = [r["pretrain/grad_norm_max"] for r in rows if "pretrain/grad_norm_max" in r]
    loss = [r["pretrain/loss_jepa"] for r in rows if "pretrain/loss_jepa" in r]
    exits = [r["pretrain/loss_exit"] for r in rows if "pretrain/loss_exit" in r]
    target = next((i for i, x in enumerate(a) if x >= 87.685), None)
    out[name] = dict(
        peak=max(a),
        final=a[-1],
        peak_epoch=10 * (a.index(max(a)) + 1),
        active_minutes=times[-1] / 60,
        target_minutes=times[target] / 60 if target is not None else None,
        target_epoch=(target + 1) * 10 if target is not None else None,
        throughput=v[-1]["context/examples_per_active_second"],
        peak_gib=max(r["context/peak_allocated_bytes"] for r in v) / 2**30,
        grad_max=max(grads),
        grad_p99=statistics.quantiles(grads, n=100)[-1],
        spikes=sum(x > 2 * statistics.median(loss[i - 20 : i]) for i, x in enumerate(loss) if i >= 20),
        drawdown=max(max(a[: i + 1]) - x for i, x in enumerate(a)),
        optimizer_ms=statistics.median(
            [r["diagnostics/optimizer_ms"] for r in rows if "diagnostics/optimizer_ms" in r]
        ),
        exit_loss_final=exits[-1] if exits else None,
    )
    print(name, {k: round(v, 4) if v is not None else None for k, v in out[name].items()})
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=2))
