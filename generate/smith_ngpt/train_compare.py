"""Matched nGPT versus Smith-chart-inspired residual experiment.

Only the residual geometry changes:

* nGPT: normalized linear interpolation on a hypersphere
* smith: pair hidden dimensions as complex unit-disk coordinates and use
  Mobius geodesic interpolation before the same global L2 retraction

The corpus, initialization seed, minibatch starts, optimizer, schedule, and
evaluation windows are held fixed.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
sys.path.insert(0, str(LAB / "generate"))

import charlm  # noqa: E402

ngpt_module = importlib.import_module("nGPT_pytorch.nGPT")
from nGPT_pytorch import nGPT  # noqa: E402


for module_name, module in list(sys.modules.items()):
    if module_name and module_name.startswith("nGPT_pytorch") and module:
        for name in dir(module):
            obj = getattr(module, name, None)
            if isinstance(obj, type) and issubclass(obj, nn.Module) and obj.__hash__ is None:
                obj.__hash__ = object.__hash__


OriginalResidual = ngpt_module.Residual
L2Norm = ngpt_module.L2Norm
Scale = ngpt_module.Scale


def as_complex(x: torch.Tensor) -> torch.Tensor:
    return torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))


def as_real(z: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return torch.view_as_real(z).flatten(-2).to(dtype=dtype)


def mobius_add(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Complex unit-disk Mobius addition, applied independently per pair."""
    numerator = x + y
    denominator = 1.0 + x.conj() * y
    denominator = torch.where(
        denominator.abs() < eps,
        denominator + torch.complex(
            torch.full_like(denominator.real, eps),
            torch.zeros_like(denominator.real),
        ),
        denominator,
    )
    out = numerator / denominator
    radius = out.abs().clamp_min(eps)
    return torch.where(radius > 1.0 - eps, out * ((1.0 - eps) / radius), out)


def mobius_scalar_mul(scale: torch.Tensor, x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    radius = x.abs().clamp(max=1.0 - eps)
    target_radius = torch.tanh(scale * torch.atanh(radius))
    return x * (target_radius / radius.clamp_min(eps))


class SmithResidual(nn.Module):
    """Poincare-disk geodesic interpolation followed by nGPT's retraction."""

    def __init__(
        self,
        fn: nn.Module,
        dim: int,
        init: float,
        scale: float | None = None,
        groups: int = 1,
        norm_eps: float = 0.0,
    ):
        super().__init__()
        if dim % 2:
            raise ValueError("Smith residual requires an even hidden dimension")
        self.fn = fn
        self.branch_scale = Scale(dim, init, scale if scale is not None else dim**-0.5)
        self.l2norm = L2Norm(dim=-1, norm_eps=norm_eps, groups=groups)

    def forward(self, x: torch.Tensor, **kwargs):
        residual = x
        out = self.fn(x, **kwargs)
        tuple_output = isinstance(out, tuple)
        if tuple_output:
            out, *rest = out

        out = self.l2norm(out)
        dtype = residual.dtype
        z0 = as_complex(residual)
        z1 = as_complex(out)
        delta = mobius_add(-z0, z1)
        pair_scale = self.branch_scale().reshape(-1, 2).mean(-1).float()
        while pair_scale.ndim < delta.ndim:
            pair_scale = pair_scale.unsqueeze(0)
        step = mobius_scalar_mul(pair_scale, delta)
        moved = mobius_add(z0, step)
        out = self.l2norm(as_real(moved, dtype))

        if tuple_output:
            return (out, *rest)
        return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE / "artifacts")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--block", type=int, default=576)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dim-head", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=40)
    parser.add_argument("--sample-every", type=int, default=250)
    parser.add_argument("--sample-max-new", type=int, default=320)
    parser.add_argument("--seed", type=int, default=20260614)
    parser.add_argument("--variants", nargs="+", choices=("ngpt", "smith"), default=("ngpt", "smith"))
    return parser.parse_args()


def model_config(args: argparse.Namespace, vocab: int) -> dict:
    return {
        "num_tokens": vocab,
        "dim": args.dim,
        "depth": args.depth,
        "heads": args.heads,
        "dim_head": args.dim_head,
        "causal": True,
        "tied_embedding": True,
        "attn_flash_kwargs": {
            "enable_flash": False,
            "enable_math": True,
            "enable_mem_efficient": False,
            "enable_cudnn": False,
        },
    }


def make_model(config: dict, variant: str, device: str) -> nGPT:
    ngpt_module.Residual = OriginalResidual if variant == "ngpt" else SmithResidual
    model = nGPT(**config).to(device)
    ngpt_module.Residual = OriginalResidual
    return model


def fixed_starts(length: int, block: int, shape: tuple[int, ...], seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, length - block - 1, shape, generator=generator)


def batch_at(data: torch.Tensor, starts: torch.Tensor, block: int, device: str) -> torch.Tensor:
    offsets = torch.arange(block + 1)
    return data[starts[:, None] + offsets[None, :]].to(device)


@torch.no_grad()
def evaluate(
    model: nGPT,
    data: torch.Tensor,
    starts: torch.Tensor,
    block: int,
    device: str,
) -> float:
    was_training = model.training
    model.eval()
    losses = [
        model(batch_at(data, row, block, device), return_loss=True).item()
        for row in starts
    ]
    model.train(was_training)
    return sum(losses) / len(losses)


def disk_diagnostics(hiddens: torch.Tensor) -> dict:
    z = as_complex(hiddens.detach())
    radii = z.abs()
    adjacent = mobius_add(-z[:-1], z[1:]).abs().clamp(max=1.0 - 1e-6)
    hyperbolic_steps = 2.0 * torch.atanh(adjacent)
    phase_delta = torch.angle(z[1:] * z[:-1].conj()).abs()
    return {
        "pair_radius_mean": radii.mean().item(),
        "pair_radius_p95": torch.quantile(radii, 0.95).item(),
        "pair_radius_max": radii.max().item(),
        "boundary_fraction_gt_0_9": (radii > 0.9).float().mean().item(),
        "mean_hyperbolic_layer_step": hyperbolic_steps.mean().item(),
        "mean_abs_phase_step": phase_delta.mean().item(),
    }


@torch.no_grad()
def sample_from(
    model: nGPT,
    stoi: dict,
    itos: dict,
    device: str,
    label: str,
    block: int,
    max_new: int,
    seed: int,
) -> str:
    was_training = model.training
    model.eval()
    devices = [torch.cuda.current_device()] if device == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        prefix = charlm.SOL + label[: charlm.MAXLABEL] + charlm.SEP
        ids = [stoi[char] for char in prefix if char in stoi]
        tokens = torch.tensor([ids], dtype=torch.long, device=device)
        eoa = stoi.get(charlm.EOA)
        for _ in range(max_new):
            logits = model(tokens[:, -block:])[:, -1] / 0.8
            values, _ = torch.topk(logits, min(40, logits.size(-1)))
            logits[logits < values[:, [-1]]] = -float("inf")
            next_token = torch.multinomial(F.softmax(logits, dim=-1), 1)
            if eoa is not None and next_token.item() == eoa:
                break
            tokens = torch.cat((tokens, next_token), dim=1)
    text = "".join(itos[int(index)] for index in tokens[0])
    model.train(was_training)
    return text.split(charlm.SEP, 1)[1] if charlm.SEP in text else text


def train_variant(
    args: argparse.Namespace,
    variant: str,
    config: dict,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    train_starts: torch.Tensor,
    eval_starts: torch.Tensor,
    stoi: dict,
    itos: dict,
    metadata: dict,
    device: str,
) -> dict:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model = make_model(config, variant, device)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.95))
    if hasattr(model, "register_step_post_hook"):
        model.register_step_post_hook(optimizer)

    variant_dir = args.out / variant
    variant_dir.mkdir(parents=True, exist_ok=True)
    history = []
    milestones = []
    started = time.time()
    model.train()

    for step_index in range(args.steps):
        step = step_index + 1
        warmup = min(100, max(1, args.steps // 10))
        if step_index < warmup:
            current_lr = args.lr * step / warmup
        else:
            progress = (step_index - warmup) / max(1, args.steps - warmup)
            current_lr = args.lr * 0.5 * (1.0 + math.cos(math.pi * progress))
        for group in optimizer.param_groups:
            group["lr"] = current_lr

        tokens = batch_at(train_data, train_starts[step_index], args.block, device)
        loss = model(tokens, return_loss=True)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            val_loss = evaluate(model, val_data, eval_starts, args.block, device)
            point = {
                "step": step,
                "train_loss": loss.item(),
                "val_loss": val_loss,
                "lr": current_lr,
                "seconds": time.time() - started,
            }
            history.append(point)
            print(
                f"{variant:5s} step {step:4d}/{args.steps} | "
                f"train {loss.item():.4f} | val {val_loss:.4f} | {point['seconds']:.1f}s",
                flush=True,
            )

        if step % args.sample_every == 0 or step == args.steps:
            samples = {
                label: sample_from(
                    model,
                    stoi,
                    itos,
                    device,
                    label,
                    args.block,
                    args.sample_max_new,
                    10_000 + index,
                )
                for index, label in enumerate(("a cat", "a dragon", "a castle", "a robot"))
            }
            diagnostic_tokens = batch_at(val_data, eval_starts[0][:2], args.block, device)
            _, hiddens = model(diagnostic_tokens[:, :-1], return_hiddens=True)
            record = {
                **metadata,
                "variant": variant,
                "step": step,
                "seconds": time.time() - started,
                "parameters": parameters,
                "peak_lr": args.lr,
                "batch_size": args.batch_size,
                "block": args.block,
                "dim": args.dim,
                "depth": args.depth,
                "heads": args.heads,
                "dim_head": args.dim_head,
                "diagnostics": disk_diagnostics(hiddens),
                "samples": samples,
            }
            milestones.append(record)
            print(f"{variant:5s} sampled milestone {step}", flush=True)

    final_val = evaluate(model, val_data, eval_starts, args.block, device)
    checkpoint = {
        "model": model.state_dict(),
        "config": config,
        "variant": variant,
        "stoi": stoi,
        "itos": itos,
        "history": history,
        "final_val_loss": final_val,
        "parameters": parameters,
    }
    torch.save(checkpoint, variant_dir / "model.pt")
    (variant_dir / "history.json").write_text(json.dumps(history, indent=2))
    (variant_dir / "milestones.json").write_text(json.dumps(milestones, indent=2))
    return {
        "variant": variant,
        "final_val_loss": final_val,
        "parameters": parameters,
        "seconds": time.time() - started,
        "history": history,
        "milestones": milestones,
    }


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This comparison requires CUDA")
    if args.dim % 2:
        raise ValueError("--dim must be even")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    torch.backends.cudnn.benchmark = True
    device = "cuda"

    examples = charlm.load_examples()
    data, stoi, itos = charlm.build_stream(examples)
    split = int(len(data) * 0.95)
    train_data, val_data = data[:split], data[split:]
    config = model_config(args, len(stoi))
    train_starts = fixed_starts(
        len(train_data), args.block, (args.steps, args.batch_size), args.seed + 1
    )
    eval_starts = fixed_starts(
        len(val_data),
        args.block,
        (args.eval_batches, args.batch_size),
        args.seed + 2,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    metadata = {
        "examples": len(examples),
        "characters": len(data),
        "vocab": len(stoi),
        "seed": args.seed,
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "geometry": {
            "ngpt": "unit-hypersphere normalized linear interpolation",
            "smith": "pairwise complex unit-disk Mobius geodesic interpolation plus L2 retraction",
        },
    }
    (args.out / "experiment.json").write_text(
        json.dumps(
            {
                **metadata,
                "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                "config": config,
            },
            indent=2,
        )
    )

    results = []
    for variant in args.variants:
        results.append(
            train_variant(
                args,
                variant,
                config,
                train_data,
                val_data,
                train_starts,
                eval_starts,
                stoi,
                itos,
                metadata,
                device,
            )
        )

    summary = {
        "matched_conditions": {
            "same_initialization_seed": True,
            "same_training_minibatch_starts": True,
            "same_validation_minibatch_starts": True,
            "same_architecture_except_residual_geometry": True,
        },
        "results": [
            {key: value for key, value in result.items() if key not in ("history", "milestones")}
            for result in results
        ],
    }
    if len(results) == 2:
        by_name = {result["variant"]: result for result in results}
        summary["smith_minus_ngpt_val_loss"] = (
            by_name["smith"]["final_val_loss"] - by_name["ngpt"]["final_val_loss"]
        )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
