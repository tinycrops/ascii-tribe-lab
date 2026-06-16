"""Frequency and factorization sweep for spatially aligned ASCII nGPT.

This tests two concrete interpretations of "factorial resolution":

1. Factorized normalization through nGPT's num_hyperspheres parameter.
2. Rotary frequencies built from harmonics and subharmonics of a candidate
   ASCII row stride.

Model selection uses a tune split. The confirmation split is reported only
after selecting the best configuration.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from rotary_embedding_torch import RotaryEmbedding

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
sys.path.insert(0, str(LAB / "generate"))

import charlm  # noqa: E402
import train_compare as common  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE / "resonance-artifacts")
    parser.add_argument("--steps", type=int, default=350)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--block", type=int, default=576)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dim-head", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--eval-examples", type=int, default=400)
    parser.add_argument("--seed", type=int, default=20260616)
    parser.add_argument("--profiles", nargs="*", default=None)
    return parser.parse_args()


def profiles() -> list[dict]:
    return [
        {"name": "standard_g1", "period": None, "groups": 1},
        {"name": "standard_g4", "period": None, "groups": 4},
        {"name": "standard_g8", "period": None, "groups": 8},
        {"name": "harmonic24_g1", "period": 24, "groups": 1},
        {"name": "harmonic30_g1", "period": 30, "groups": 1},
        {"name": "harmonic32_g1", "period": 32, "groups": 1},
        {"name": "harmonic36_g1", "period": 36, "groups": 1},
        {"name": "harmonic40_g1", "period": 40, "groups": 1},
    ]


def harmonic_frequencies(base_period: int, dim_head: int) -> torch.Tensor:
    count = dim_head // 2
    harmonics = min(8, count // 2)
    periods = [base_period / k for k in range(1, harmonics + 1)]
    periods += [base_period * k for k in range(1, count - harmonics + 1)]
    periods = periods[:count]
    return 2.0 * math.pi / torch.tensor(periods, dtype=torch.float32)


def make_model(config: dict, profile: dict, device: str):
    model = common.make_model(config, "ngpt", device)
    if profile["period"] is not None:
        frequencies = harmonic_frequencies(profile["period"], config["dim_head"]).to(device)
        model.rotary_embed = RotaryEmbedding(
            config["dim_head"],
            custom_freqs=frequencies,
            cache_if_possible=True,
        ).to(device)
    return model


def encode_examples(examples: list[str], stoi: dict) -> list[torch.Tensor]:
    return [
        torch.tensor([stoi[char] for char in example], dtype=torch.long)
        for example in examples
    ]


@torch.no_grad()
def structured_metrics(
    model,
    encoded: list[torch.Tensor],
    stoi: dict,
    device: str,
    batch_size: int = 16,
) -> dict:
    model.eval()
    sep, newline, eoa = stoi[charlm.SEP], stoi["\n"], stoi[charlm.EOA]
    totals = {
        "all": [0.0, 0],
        "label": [0.0, 0],
        "art": [0.0, 0],
        "glyph": [0.0, 0],
        "newline": [0.0, 0],
        "eoa": [0.0, 0],
    }
    column_loss: dict[int, list[float | int]] = {}

    for offset in range(0, len(encoded), batch_size):
        rows = encoded[offset : offset + batch_size]
        length = max(len(row) for row in rows)
        ids = torch.full((len(rows), length), stoi[" "], dtype=torch.long)
        valid = torch.zeros((len(rows), length - 1), dtype=torch.bool)
        regions = torch.zeros((len(rows), length - 1), dtype=torch.long)
        columns = torch.full((len(rows), length - 1), -1, dtype=torch.long)

        for row_index, row in enumerate(rows):
            ids[row_index, : len(row)] = row
            valid[row_index, : len(row) - 1] = True
            sep_index = int((row == sep).nonzero()[0])
            column = 0
            for target_index in range(1, len(row)):
                source_index = target_index - 1
                token = int(row[target_index])
                if target_index <= sep_index:
                    regions[row_index, source_index] = 1
                else:
                    regions[row_index, source_index] = 2
                    if token == newline:
                        regions[row_index, source_index] = 4
                        column = 0
                    elif token == eoa:
                        regions[row_index, source_index] = 5
                    else:
                        regions[row_index, source_index] = 3
                        columns[row_index, source_index] = column
                        column += 1

        ids = ids.to(device)
        logits = model(ids[:, :-1])
        losses = F.cross_entropy(
            logits.transpose(1, 2),
            ids[:, 1:],
            reduction="none",
        ).cpu()
        for name, region in (("label", 1), ("art", 2), ("glyph", 3), ("newline", 4), ("eoa", 5)):
            mask = valid & (regions == region if name != "art" else regions >= 2)
            totals[name][0] += losses[mask].sum().item()
            totals[name][1] += mask.sum().item()
        totals["all"][0] += losses[valid].sum().item()
        totals["all"][1] += valid.sum().item()
        for column in columns[columns >= 0].unique().tolist():
            mask = valid & (columns == column)
            entry = column_loss.setdefault(int(column), [0.0, 0])
            entry[0] += losses[mask].sum().item()
            entry[1] += mask.sum().item()

    result = {
        f"{name}_loss": total / count for name, (total, count) in totals.items()
    }
    result["column_loss"] = {
        str(column): total / count for column, (total, count) in column_loss.items()
    }
    return result


def train_profile(
    args: argparse.Namespace,
    profile: dict,
    config: dict,
    train_data: torch.Tensor,
    train_starts: torch.Tensor,
    tune_examples: list[torch.Tensor],
    stoi: dict,
    device: str,
) -> dict:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model = make_model(config, profile, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.95))
    if hasattr(model, "register_step_post_hook"):
        model.register_step_post_hook(optimizer)
    history = []
    started = time.time()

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

        tokens = common.batch_at(train_data, train_starts[step_index], args.block, device)
        loss = model(tokens, return_loss=True)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            metrics = structured_metrics(model, tune_examples, stoi, device)
            point = {
                "step": step,
                "train_loss": loss.item(),
                "seconds": time.time() - started,
                **{key: value for key, value in metrics.items() if key != "column_loss"},
            }
            history.append(point)
            print(
                f"{profile['name']:14s} {step:4d}/{args.steps} | "
                f"art {metrics['art_loss']:.4f} glyph {metrics['glyph_loss']:.4f} "
                f"newline {metrics['newline_loss']:.4f} | {point['seconds']:.1f}s",
                flush=True,
            )

    final_metrics = structured_metrics(model, tune_examples, stoi, device)
    result = {
        **profile,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "seconds": time.time() - started,
        "tune": final_metrics,
        "history": history,
    }
    profile_dir = args.out / profile["name"]
    profile_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "config": config,
            "profile": profile,
            "stoi": stoi,
        },
        profile_dir / "model.pt",
    )
    (profile_dir / "result.json").write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = "cuda"
    examples = charlm.load_examples()
    train_end = int(len(examples) * 0.90)
    tune_end = int(len(examples) * 0.95)
    train_examples = examples[:train_end]
    tune_raw = examples[train_end:tune_end][: args.eval_examples]
    confirm_raw = examples[tune_end:][: args.eval_examples]
    train_data, stoi, itos = charlm.build_stream(train_examples)
    tune_examples = encode_examples(tune_raw, stoi)
    confirm_examples = encode_examples(confirm_raw, stoi)
    chosen_profiles = profiles()
    if args.profiles:
        chosen_profiles = [row for row in chosen_profiles if row["name"] in args.profiles]

    args.out.mkdir(parents=True, exist_ok=True)
    train_starts = common.fixed_starts(
        len(train_data),
        args.block,
        (args.steps, args.batch_size),
        args.seed + 1,
    )
    base_config = common.model_config(args, len(stoi))
    results = []
    for profile in chosen_profiles:
        config = {**base_config, "num_hyperspheres": profile["groups"]}
        results.append(
            train_profile(
                args,
                profile,
                config,
                train_data,
                train_starts,
                tune_examples,
                stoi,
                device,
            )
        )

    ranked = sorted(results, key=lambda row: row["tune"]["art_loss"])
    best = ranked[0]
    baseline = next(row for row in results if row["name"] == "standard_g1")
    confirmation = {}
    for row in (baseline, best):
        checkpoint = torch.load(
            args.out / row["name"] / "model.pt",
            map_location=device,
            weights_only=False,
        )
        model = make_model(checkpoint["config"], checkpoint["profile"], device)
        model.load_state_dict(checkpoint["model"])
        confirmation[row["name"]] = structured_metrics(
            model, confirm_examples, stoi, device
        )

    report = {
        "protocol": {
            "train_examples": len(train_examples),
            "tune_examples": len(tune_examples),
            "confirm_examples": len(confirm_examples),
            "selection_metric": "tune art_loss",
            "same_initialization_and_training_batches": True,
        },
        "ranking": [
            {
                "name": row["name"],
                "period": row["period"],
                "groups": row["groups"],
                "parameters": row["parameters"],
                "seconds": row["seconds"],
                "tune": row["tune"],
            }
            for row in ranked
        ],
        "selected": best["name"],
        "confirmation": confirmation,
    }
    if best["name"] != baseline["name"]:
        report["confirm_selected_minus_baseline_art_loss"] = (
            confirmation[best["name"]]["art_loss"]
            - confirmation[baseline["name"]]["art_loss"]
        )
    else:
        report["confirm_selected_minus_baseline_art_loss"] = 0.0
    (args.out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
