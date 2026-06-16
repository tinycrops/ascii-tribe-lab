"""Provenance-carrying Apehex assets for the touch-the-cat benchmark."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

from world.canvas import Canvas
from world.amoeba import parse as parse_amoeba


ANIMALS = Path(
    "/media/ath/video/ascii-datasets/apehex-ascii-art/"
    "asciiart/train/animals.parquet"
)


@dataclass(frozen=True)
class ApehexAsset:
    source_id: str
    canvas: Canvas
    caption: str
    labels: str
    sha256: str

    def provenance(self) -> dict:
        return {
            "dataset": "apehex-ascii-art",
            "source_id": self.source_id,
            "path": str(ANIMALS),
            "caption": self.caption,
            "labels": self.labels,
            "content_sha256": self.sha256,
            "width": self.canvas.w,
            "height": self.canvas.h,
        }


def _row(index: int) -> tuple[object, str]:
    import pandas as pd

    row = pd.read_parquet(ANIMALS).iloc[index]
    return row, str(row["content"]).replace("\r\n", "\n").replace("\r", "\n")


def artwork(index: int) -> ApehexAsset:
    row, content = _row(index)
    return ApehexAsset(
        source_id=f"apehex:animals/{index}",
        canvas=Canvas.from_text(content),
        caption=str(row["caption"]),
        labels=str(row["labels"]),
        sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
    )


def amoeba_skateboarding() -> ApehexAsset:
    row, content = _row(7)
    entry = next(
        item for item in parse_amoeba(content)
        if "skateboard" in item["caption"].lower()
    )
    art = entry["figure"]
    return ApehexAsset(
        source_id="apehex:animals/7#skateboarding",
        canvas=Canvas.from_text(art),
        caption=entry["caption"],
        labels=str(row["labels"]),
        sha256=hashlib.sha256(art.encode("utf-8")).hexdigest(),
    )


def benchmark_assets() -> dict[str, ApehexAsset]:
    """Fixed, inspectable hand-drawn starting set.

    The row choices are intentionally explicit so a benchmark rerun cannot
    silently change because a retrieval model or embedding index changed.
    """
    return {
        "cat": artwork(232),
        "dog": artwork(331),
        "amoeba on skateboard": amoeba_skateboarding(),
    }

