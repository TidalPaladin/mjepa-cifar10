"""Run synthetic encoder checks without starting a training study."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter

import mjepa  # noqa: F401
import torch
import yaml
from vit.recurrent import adaptive_inference, convergence


RECIPES = {"d": "d-orthogonal", "f": "f-combined"}
# Unique blocks, repeated suffix length, passes, and student policy.
CASES = {
    "a": (12, 0, 1, "fixed"),
    "b": (6, 0, 1, "fixed"),
    "c": (6, 6, 2, "fixed"),
    "d": (6, 2, 4, "fixed"),
    "e": (6, 2, 4, "random"),
    "f": (6, 2, 4, "all"),
}


def configuration(recipe: str, case: str) -> str:
    path = Path(__file__).resolve().parents[1] / "config/pretrain" / f"vit-small-compass-init-v1-{RECIPES[recipe]}.yaml"
    text = path.read_text()
    depth, core, passes, policy = CASES[case]
    if case == "a":
        return text
    settings = f"  depth: {depth}"
    if core:
        settings += f"\n  recurrent_blocks: {core}\n  recurrent_iterations: {passes}"
    text = text.replace("  depth: 12\n", settings + "\n", 1)
    if policy != "fixed":
        text = text.replace("  momentum: 0.98\n", f"  momentum: 0.98\n  student_iterations: {policy}\n", 1)
    return text


def measure(fn, device, repeats):
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(2):
        fn()
    sync()
    elapsed = []
    for _ in range(repeats):
        start = perf_counter()
        fn()
        sync()
        elapsed.append(1000 * (perf_counter() - start))
    return median(elapsed)


def run(args, case, grid):
    torch.manual_seed(0)
    device = torch.device(args.device)
    cfg = yaml.full_load(configuration(args.recipe, case))["backbone"]
    model = replace(cfg, img_size=[grid * 4] * 2, heads={}).instantiate(device=device)
    x = torch.randn(args.batch, 3, grid * 4, grid * 4, device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.bfloat16):
        exits = model.forward_iterations(x, collect_all=case == "f")
        loss = torch.stack(
            [(z.dense_features.float() * torch.randn_like(z.dense_features)).mean() for z in exits]
        ).mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    if any(g is None or not g.isfinite().all() for g in grads):
        raise RuntimeError("Missing or nonfinite encoder gradient")
    result: dict[str, object] = dict(
        case=case,
        grid=grid,
        recipe=args.recipe,
        batch=args.batch,
        device=args.device,
        parameters=sum(p.numel() for p in model.parameters()),
        grad_norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)),
        core_grad=float(model.get_block(-1).self_attention.out_proj.weight.grad.norm()),
        peak_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
    )
    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.inference_mode(), torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.bfloat16):
        states = model.forward_iterations(x, output_norm=False)
        result["rms"] = [float(s.dense_features.float().square().mean().sqrt()) for s in states]
        result["latency_ms"] = measure(lambda: model(x), device, args.repeats)
        if case == "d":
            normalized = model.forward_iterations(x, iterations=6)
            result["cls_distance"] = [
                float(convergence(a, b, "cls").mean()) for a, b in zip(normalized, normalized[1:])
            ]
            result["fixed_ms"] = [
                measure(lambda k=k: model(x, iterations=k), device, args.repeats) for k in range(1, 7)
            ]
            threshold = float(convergence(normalized[0], normalized[1], "cls").median().clamp_min(0))

            def compact():
                return adaptive_inference(model, x, threshold=threshold, maximum=4)

            out, counts = compact()
            result["compact_counts"] = counts.tolist()
            result["compact_ms"] = measure(compact, device, args.repeats)
            expected = torch.stack([normalized[k - 1].dense_features[i] for i, k in enumerate(counts.tolist())])
            result["max_exit_error"] = float((out.dense_features - expected).abs().max())
            torch.testing.assert_close(
                out.dense_features,
                expected,
                atol=0.05 if device.type == "cuda" else 1e-4,
                rtol=0.05 if device.type == "cuda" else 1e-4,
            )
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", required=True, choices=RECIPES)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--write-configs", type=Path, help="Write B through F instead of running diagnostics")
    args = parser.parse_args()
    if args.write_configs:
        args.write_configs.mkdir(parents=True, exist_ok=True)
        for name in args.cases:
            if name != "a":
                path = args.write_configs / f"vit-small-compass-loop-v1-{name}.yaml"
                with path.open("x") as file:
                    file.write(configuration(args.recipe, name))
        raise SystemExit(0)
    for grid in (8, 14, 16):
        for case in args.cases:
            run(args, case, grid)
