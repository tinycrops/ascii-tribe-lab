"""Render resonance replication results and fixed-seed samples."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


WIDTH, HEIGHT = 1500, 1000
BG, PANEL, INK, MUTED = "#0b0d11", "#030509", "#e7ebf0", "#9199a5"
BLUE, GOLD, GREEN, RED = "#72c7ff", "#ffc66d", "#77d6a2", "#ff8585"


def font(size: int, bold: bool = False):
    name = "DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size)


TITLE, BODY, SMALL, ASCII = font(25, True), font(15), font(13), font(10)


def fit_art(art: str, cols: int = 46, rows: int = 17) -> str:
    return "\n".join(line[:cols] for line in art.replace("\t", "    ").splitlines()[:rows])


def sample_panel(draw, model: dict, box, color: str, title: str):
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, radius=10, fill=PANEL, outline="#29313c", width=2)
    profile = model["profile"]
    frequency = "standard logarithmic RoPE" if profile["period"] is None else "period 30 harmonics + subharmonics"
    draw.text((x0 + 18, y0 + 14), title, font=BODY, fill=color)
    draw.text(
        (x0 + 18, y0 + 43),
        f"{model['parameters'] / 1e6:.3f}M params | {frequency} | hyperspheres {profile['groups']}",
        font=SMALL,
        fill=MUTED,
    )
    positions = [(x0 + 18, y0 + 83), (x0 + 365, y0 + 83),
                 (x0 + 18, y0 + 378), (x0 + 365, y0 + 378)]
    for (label, art), (x, y) in zip(model["samples"].items(), positions):
        draw.text((x, y), label.upper(), font=SMALL, fill=color)
        draw.multiline_text((x, y + 23), fit_art(art), font=ASCII, fill=INK, spacing=1)


def render(record: dict, run_result: dict, index: int, count: int) -> Image.Image:
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(image)
    delta = run_result["deltas"]
    draw.text((42, 25), "HARMONIC POSITIONAL FREQUENCIES: REPLICATION", font=TITLE, fill=INK)
    draw.text(
        (42, 63),
        f"fixed samples | independent training run {index + 1}/{count} | 350 updates",
        font=BODY,
        fill=MUTED,
    )
    draw.text(
        (42, 89),
        "negative loss delta favors period-30 RoPE; all other architecture and training settings matched",
        font=BODY,
        fill=MUTED,
    )
    sample_panel(
        draw, record["models"]["standard_g1"], (30, 128, 740, 846), BLUE, "STANDARD nGPT"
    )
    sample_panel(
        draw, record["models"]["harmonic30_g1"], (760, 128, 1470, 846), GOLD, "PERIOD-30 HARMONIC nGPT"
    )
    metrics = [
        ("art", delta["art_loss"]),
        ("glyph", delta["glyph_loss"]),
        ("newline", delta["newline_loss"]),
        ("end-of-art", delta["eoa_loss"]),
    ]
    x = 42
    for name, value in metrics:
        color = GREEN if value < 0 else RED
        draw.text((x, 875), f"{name}: {value:+.4f}", font=BODY, fill=color)
        x += 330
    draw.text(
        (42, 913),
        "Across 3 seeds: art wins 1/3 | glyph wins 2/3 | newline wins 1/3 | end-of-art wins 3/3",
        font=BODY,
        fill=INK,
    )
    draw.text(
        (42, 940),
        "Interpretation: boundary/extent cadence is promising; broad cymatic improvement is not established.",
        font=BODY,
        fill=MUTED,
    )
    x0, x1, y = 42, WIDTH - 42, 981
    draw.line((x0, y, x1, y), fill="#29313c", width=5)
    marker = x0 + (x1 - x0) * index / max(1, count - 1)
    draw.line((x0, y, marker, y), fill=GOLD, width=5)
    draw.ellipse((marker - 7, y - 7, marker + 7, y + 7), fill=GOLD)
    return image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--replicates", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    samples = json.loads(args.samples.read_text())
    replicates = json.loads(args.replicates.read_text())
    by_run = {row["run"]: row for row in replicates["runs"]}
    args.out.mkdir(parents=True, exist_ok=True)
    frames = []
    for index, record in enumerate(samples):
        frame = render(record, by_run[record["run"]], index, len(samples))
        frame.save(args.out / f"replicate_{index + 1}.png")
        frames.append(frame)
    animation = []
    for frame in frames:
        animation.extend([frame] * 12)
    animation.extend([frames[-1]] * 20)
    gif = args.out / "resonance_replicates.gif"
    animation[0].save(
        gif,
        save_all=True,
        append_images=animation[1:],
        duration=150,
        loop=0,
        optimize=True,
        disposal=2,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(gif),
            "-movflags", "+faststart", "-pix_fmt", "yuv420p",
            str(args.out / "resonance_replicates.mp4"),
        ],
        check=True,
    )
    sheet = Image.new("RGB", (750 * len(frames), 500), BG)
    for index, frame in enumerate(frames):
        sheet.paste(frame.resize((750, 500)), (index * 750, 0))
    sheet.save(args.out / "resonance_replicates_contact_sheet.png")
    print(f"rendered {len(frames)} replication frames")


if __name__ == "__main__":
    main()
