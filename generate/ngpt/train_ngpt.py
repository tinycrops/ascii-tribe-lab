"""Train lucidrains nGPT on the existing label -> ASCII character stream.

The framing and corpus filters come directly from generate/charlm.py, so this is
an architecture comparison rather than a data change:

    <SOL> label <SEP> art <EOA>
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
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
from nGPT_pytorch import nGPT  # noqa: E402


# lucidrains modules define structural __eq__, which removes identity hashing
# and breaks traversal in some PyTorch releases.
for module_name, module in list(sys.modules.items()):
    if module_name and module_name.startswith("nGPT_pytorch") and module:
        for name in dir(module):
            obj = getattr(module, name, None)
            if isinstance(obj, type) and issubclass(obj, nn.Module) and obj.__hash__ is None:
                obj.__hash__ = object.__hash__


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("train", "sample"))
    parser.add_argument("--out", type=Path, default=HERE / "artifacts")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--label", default="a cat")
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--max-minutes", type=float, default=30.0)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--block", type=int, default=576)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dim-head", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=12)
    parser.add_argument("--sample-every", type=int, default=250)
    parser.add_argument("--sample-max-new", type=int, default=320)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--max-new", type=int, default=520)
    return parser.parse_args()


def package_revision() -> str:
    try:
        import nGPT_pytorch

        package_dir = Path(nGPT_pytorch.__file__).resolve().parent
        result = subprocess.run(
            ["git", "-C", str(package_dir.parent), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        return result.stdout.strip() or "installed-package"
    except Exception:
        return "unknown"


def model_config(args: argparse.Namespace, vocab: int) -> dict:
    return {
        "num_tokens": vocab,
        "dim": args.dim,
        "depth": args.depth,
        "heads": args.heads,
        "dim_head": args.dim_head,
        "causal": True,
        "tied_embedding": True,
        # Pascal GPUs use the math SDPA backend.
        "attn_flash_kwargs": {
            "enable_flash": False,
            "enable_math": True,
            "enable_mem_efficient": False,
            "enable_cudnn": False,
        },
    }


def make_model(config: dict, device: str) -> nGPT:
    return nGPT(**config).to(device)


def split_stream(data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    split = int(len(data) * 0.95)
    return data[:split], data[split:]


def get_batch(data: torch.Tensor, block: int, batch_size: int, device: str) -> torch.Tensor:
    starts = torch.randint(0, len(data) - block - 1, (batch_size,))
    return torch.stack([data[i : i + block + 1] for i in starts]).to(device)


@torch.no_grad()
def validation_loss(
    model: nGPT,
    data: torch.Tensor,
    block: int,
    batch_size: int,
    batches: int,
    device: str,
) -> float:
    model.eval()
    losses = [
        model(get_batch(data, block, batch_size, device), return_loss=True).item()
        for _ in range(batches)
    ]
    model.train()
    return sum(losses) / len(losses)


def train(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("This training run requires CUDA")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    device = "cuda"

    examples = charlm.load_examples()
    data, stoi, itos = charlm.build_stream(examples)
    train_data, val_data = split_stream(data)
    config = model_config(args, len(stoi))
    model = make_model(config, device)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.95))
    if hasattr(model, "register_step_post_hook"):
        model.register_step_post_hook(optimizer)

    args.out.mkdir(parents=True, exist_ok=True)
    milestones_dir = args.out / "milestones"
    milestones_dir.mkdir(exist_ok=True)
    progress_path = args.out / "progress_samples.jsonl"
    progress_path.write_text("")
    history = []
    started = time.time()
    completed_steps = 0
    model.train()

    print(
        f"{len(examples)} examples | {len(data):,} chars | vocab {len(stoi)} | "
        f"{parameters / 1e6:.2f}M params | {torch.cuda.get_device_name(0)}",
        flush=True,
    )

    for step in range(args.steps):
        warmup = min(100, max(1, args.steps // 10))
        if step < warmup:
            current_lr = args.lr * (step + 1) / warmup
        else:
            progress = (step - warmup) / max(1, args.steps - warmup)
            current_lr = args.lr * 0.5 * (1.0 + math.cos(math.pi * progress))
        for group in optimizer.param_groups:
            group["lr"] = current_lr

        tokens = get_batch(train_data, args.block, args.batch_size, device)
        loss = model(tokens, return_loss=True)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        completed_steps = step + 1

        should_eval = step == 0 or completed_steps % args.eval_every == 0
        if should_eval or completed_steps == args.steps:
            val_loss = validation_loss(
                model,
                val_data,
                args.block,
                args.batch_size,
                args.eval_batches,
                device,
            )
            elapsed = time.time() - started
            point = {
                "step": completed_steps,
                "train_loss": round(loss.item(), 5),
                "val_loss": round(val_loss, 5),
                "lr": current_lr,
                "seconds": round(elapsed, 2),
            }
            history.append(point)
            print(
                f"step {completed_steps:5d}/{args.steps} | train {loss.item():.4f} | "
                f"val {val_loss:.4f} | lr {current_lr:.2e} | {elapsed:.1f}s",
                flush=True,
            )

        should_sample = completed_steps % args.sample_every == 0
        if should_sample or completed_steps == args.steps:
            samples = {}
            for index, label in enumerate(("a cat", "a dragon", "a castle", "a robot")):
                samples[label] = sample_from(
                    model,
                    stoi,
                    itos,
                    device,
                    label,
                    max_new=args.sample_max_new,
                    seed=10_000 + index,
                )
            record = {
                "step": completed_steps,
                "seconds": round(time.time() - started, 2),
                "parameters": parameters,
                "examples": len(examples),
                "characters": len(data),
                "vocab": len(stoi),
                "block": args.block,
                "batch_size": args.batch_size,
                "peak_lr": args.lr,
                "depth": args.depth,
                "dim": args.dim,
                "heads": args.heads,
                "dim_head": args.dim_head,
                "gpu": torch.cuda.get_device_name(0),
                "ngpt_revision": package_revision()[:8],
                "samples": samples,
            }
            with progress_path.open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": config,
                    "stoi": stoi,
                    "itos": itos,
                    "step": completed_steps,
                },
                milestones_dir / f"step_{completed_steps:05d}.pt",
            )
            print(f"sampled milestone {completed_steps}", flush=True)

        if (time.time() - started) / 60 >= args.max_minutes:
            print(f"time limit reached after step {completed_steps}", flush=True)
            break

    checkpoint = {
        "model": model.state_dict(),
        "config": config,
        "stoi": stoi,
        "itos": itos,
        "training": {
            "steps": completed_steps,
            "requested_steps": args.steps,
            "batch_size": args.batch_size,
            "block": args.block,
            "lr": args.lr,
            "seed": args.seed,
            "examples": len(examples),
            "characters": len(data),
            "parameters": parameters,
            "seconds": time.time() - started,
            "ngpt_revision": package_revision(),
            "torch_version": torch.__version__,
            "gpu": torch.cuda.get_device_name(0),
        },
        "history": history,
    }
    checkpoint_path = args.out / "ngpt_charlm.pt"
    torch.save(checkpoint, checkpoint_path)
    (args.out / "training_history.json").write_text(
        json.dumps({key: value for key, value in checkpoint.items() if key != "model"}, indent=2)
    )

    labels = ["a cat", "a dragon", "a castle", "a robot", "a tree"]
    with (args.out / "samples.txt").open("w") as stream:
        for index, label in enumerate(labels):
            art = sample_from(model, stoi, itos, device, label, seed=args.seed + index)
            stream.write(f"===== {label} =====\n{art}\n\n")
    print(f"saved {checkpoint_path}", flush=True)


def sample_from(
    model: nGPT,
    stoi: dict,
    itos: dict,
    device: str,
    label: str,
    *,
    temperature: float = 0.8,
    top_k: int = 40,
    max_new: int = 520,
    seed: int = 0,
) -> str:
    was_training = model.training
    model.eval()
    torch.manual_seed(seed)
    prefix = charlm.SOL + label[: charlm.MAXLABEL] + charlm.SEP
    ids = [stoi[char] for char in prefix if char in stoi]
    tokens = torch.tensor([ids], dtype=torch.long, device=device)
    eoa = stoi.get(charlm.EOA)

    with torch.no_grad():
        for _ in range(max_new):
            logits = model(tokens[:, -576:])[:, -1] / max(temperature, 1e-5)
            if top_k:
                values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < values[:, [-1]]] = -float("inf")
            next_token = torch.multinomial(F.softmax(logits, dim=-1), 1)
            if eoa is not None and next_token.item() == eoa:
                break
            tokens = torch.cat((tokens, next_token), dim=1)

    text = "".join(itos[int(index)] for index in tokens[0])
    result = text.split(charlm.SEP, 1)[1] if charlm.SEP in text else text
    model.train(was_training)
    return result


def sample_checkpoint(args: argparse.Namespace) -> None:
    checkpoint_path = args.checkpoint or args.out / "ngpt_charlm.pt"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = make_model(checkpoint["config"], device)
    model.load_state_dict(checkpoint["model"])
    print(
        sample_from(
            model,
            checkpoint["stoi"],
            checkpoint["itos"],
            device,
            args.label,
            temperature=args.temperature,
            top_k=args.top_k,
            max_new=args.max_new,
            seed=args.seed,
        )
    )


if __name__ == "__main__":
    arguments = parse_args()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if arguments.command == "train":
        train(arguments)
    else:
        sample_checkpoint(arguments)
