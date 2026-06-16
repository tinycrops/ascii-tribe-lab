"""Provenance-carrying cat canvases for the behavioral legibility assay."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

import torch

from generate import charlm
from world.canvas import Canvas
from world.touch_cat.apehex_assets import benchmark_assets


ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class CatVariant:
    name: str
    family: str
    canvas: Canvas
    provenance: dict


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def apehex_variants() -> list[CatVariant]:
    asset = benchmark_assets()["cat"]
    out = [
        CatVariant("apehex_native", "apehex", asset.canvas, asset.provenance()),
    ]
    for cols in (24, 16, 10, 6):
        canvas = asset.canvas.at(cols)
        provenance = {
            **asset.provenance(),
            "transform": "grid_area_downsample",
            "bottleneck_cols": cols,
            "derived_content_sha256": _sha(canvas.to_text().encode("utf-8")),
        }
        out.append(CatVariant(f"apehex_bottleneck_{cols}", "apehex_degraded", canvas, provenance))
    return out


def generated_variant(
    checkpoint: Path,
    seed: int,
    temperature: float = 0.9,
    max_new: int = 420,
) -> CatVariant:
    checkpoint = checkpoint.resolve()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = charlm.CharGPT(**payload["cfg"])
    model.load_state_dict(payload["model"])
    model.eval()
    torch.manual_seed(seed)
    art = charlm.generate(
        model,
        payload["stoi"],
        payload["itos"],
        "cpu",
        "a cat",
        temperature=temperature,
        max_new=max_new,
    )
    canvas = Canvas.from_text(art)
    return CatVariant(
        name=f"{checkpoint.stem}_seed_{seed}",
        family="generated",
        canvas=canvas,
        provenance={
            "generator": "conditional_char_gpt",
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": _sha(checkpoint.read_bytes()),
            "prompt": "a cat",
            "seed": seed,
            "temperature": temperature,
            "max_new": max_new,
            "content_sha256": _sha(art.encode("utf-8")),
            "width": canvas.w,
            "height": canvas.h,
        },
    )


def assay_variants() -> list[CatVariant]:
    variants = apehex_variants()
    for checkpoint, seed in (
        (ROOT / "generate" / "ckpt.pt", 102),
        (ROOT / "generate" / "ckpt_rft_confusion.pt", 102),
    ):
        if checkpoint.exists():
            variants.append(generated_variant(checkpoint, seed))
    return variants

