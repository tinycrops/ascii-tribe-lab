"""Render fixed-seed milestone samples into an animated training gallery."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


WIDTH, HEIGHT = 1280, 980
BG, PANEL, INK, MUTED, ACCENT = "#0c0d10", "#020304", "#dce1e8", "#7f8793", "#7fd0ff"


def font(size: int, bold: bool = False):
    name = "DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size)


TITLE, BODY, ASCII = font(25, True), font(15), font(11)


def fit_art(art: str, cols: int = 48, rows: int = 23) -> str:
    lines = art.replace("\t", "    ").splitlines()[:rows]
    return "\n".join(line[:cols] for line in lines)


def render(record: dict, ordinal: int, count: int) -> Image.Image:
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(image)
    step = record["step"]
    draw.text((46, 34), "nGPT LEARNS TO DRAW IN CHARACTERS", font=TITLE, fill=INK)
    draw.text(
        (46, 73),
        f"fixed prompts + fixed random seeds | training step {step:,}",
        font=BODY,
        fill=MUTED,
    )
    elapsed = record["seconds"]
    notes = (
        f"lucidrains nGPT {record['ngpt_revision']} | "
        f"{record['parameters'] / 1e6:.2f}M params | "
        f"d{record['depth']} x {record['dim']} | "
        f"{record['heads']} heads x {record['dim_head']} | context {record['block']}\n"
        f"{record['examples']:,} labeled artworks | {record['characters']:,} chars | "
        f"vocab {record['vocab']} | batch {record['batch_size']} | "
        f"Adam peak lr {record['peak_lr']:.0e} + warmup/cosine | "
        f"{record['gpu']} | elapsed {elapsed / 60:.1f} min"
    )
    draw.multiline_text((46, 98), notes, font=BODY, fill="#aab1bc", spacing=6)

    entries = list(record["samples"].items())
    boxes = [(40, 170, 625, 515), (655, 170, 1240, 515),
             (40, 545, 625, 890), (655, 545, 1240, 890)]
    for (label, art), box in zip(entries, boxes):
        draw.rounded_rectangle(box, radius=10, fill=PANEL, outline="#252a32", width=2)
        draw.text((box[0] + 20, box[1] + 17), label.upper(), font=BODY, fill=ACCENT)
        draw.multiline_text(
            (box[0] + 20, box[1] + 52),
            fit_art(art),
            font=ASCII,
            fill=INK,
            spacing=1,
        )

    x0, x1, y = 46, WIDTH - 46, 947
    draw.line((x0, y, x1, y), fill="#28303a", width=5)
    x = x0 + (x1 - x0) * ordinal / max(1, count - 1)
    draw.line((x0, y, x, y), fill=ACCENT, width=5)
    draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=ACCENT)
    return image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, default=Path(__file__).parent / "artifacts-progress")
    args = parser.parse_args()
    records = [
        json.loads(line)
        for line in (args.artifacts / "progress_samples.jsonl").read_text().splitlines()
        if line.strip()
    ]
    frames_dir = args.artifacts / "progress_frames"
    frames_dir.mkdir(exist_ok=True)
    frames = []
    for index, record in enumerate(records):
        frame = render(record, index, len(records))
        frame.save(frames_dir / f"step_{record['step']:05d}.png")
        frames.append(frame)

    animation_frames = []
    for frame in frames:
        animation_frames.extend([frame] * 5)
    animation_frames.extend([frames[-1]] * 15)
    animation_frames[0].save(
        args.artifacts / "ngpt_training_progress.gif",
        save_all=True,
        append_images=animation_frames[1:],
        duration=180,
        loop=0,
        optimize=True,
        disposal=2,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(args.artifacts / "ngpt_training_progress.gif"),
            "-movflags", "+faststart",
            "-pix_fmt", "yuv420p",
            str(args.artifacts / "ngpt_training_progress.mp4"),
        ],
        check=True,
    )

    sheet = Image.new("RGB", (640 * min(4, len(frames)), 490), BG)
    picks = frames[-4:]
    for index, frame in enumerate(picks):
        sheet.paste(frame.resize((640, 490)), (index * 640, 0))
    sheet.save(args.artifacts / "ngpt_progress_contact_sheet.png")
    print(f"rendered {len(frames)} milestones")


if __name__ == "__main__":
    main()
