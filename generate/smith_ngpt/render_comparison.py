"""Render matched nGPT and Smith-residual milestones as a shareable animation."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


WIDTH, HEIGHT = 1500, 1000
BG, PANEL, INK, MUTED = "#0b0d11", "#030509", "#e5e9ef", "#929aa7"
BLUE, GOLD = "#72c7ff", "#ffc66d"


def font(size: int, bold: bool = False):
    name = "DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size)


TITLE, BODY, SMALL, ASCII = font(25, True), font(15), font(13), font(11)


def fit_art(art: str, cols: int = 47, rows: int = 18) -> str:
    return "\n".join(line[:cols] for line in art.replace("\t", "    ").splitlines()[:rows])


def panel(draw: ImageDraw.ImageDraw, record: dict, box: tuple[int, int, int, int], color: str):
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, radius=10, fill=PANEL, outline="#29313c", width=2)
    name = "STANDARD nGPT" if record["variant"] == "ngpt" else "SMITH / MOBIUS nGPT"
    draw.text((x0 + 18, y0 + 14), name, font=BODY, fill=color)
    diagnostic = record["diagnostics"]
    note = (
        f"{record['parameters'] / 1e6:.3f}M params | d{record['depth']} x {record['dim']} | "
        f"{record['heads']} heads | context {record['block']}\n"
        f"pair radius mean {diagnostic['pair_radius_mean']:.3f}, p95 {diagnostic['pair_radius_p95']:.3f}, "
        f"max {diagnostic['pair_radius_max']:.3f}\n"
        f"boundary >.9 {100 * diagnostic['boundary_fraction_gt_0_9']:.3f}% | "
        f"hyperbolic layer step {diagnostic['mean_hyperbolic_layer_step']:.3f} | "
        f"phase step {diagnostic['mean_abs_phase_step']:.3f} rad"
    )
    draw.multiline_text((x0 + 18, y0 + 42), note, font=SMALL, fill=MUTED, spacing=4)

    positions = [(x0 + 18, y0 + 112), (x0 + 365, y0 + 112),
                 (x0 + 18, y0 + 405), (x0 + 365, y0 + 405)]
    for (label, art), (x, y) in zip(record["samples"].items(), positions):
        draw.text((x, y), label.upper(), font=SMALL, fill=color)
        draw.multiline_text((x, y + 25), fit_art(art), font=ASCII, fill=INK, spacing=1)


def render(ngpt: dict, smith: dict, index: int, count: int, final_losses: dict) -> Image.Image:
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(image)
    step = ngpt["step"]
    draw.text((42, 27), "DOES SMITH-CHART GEOMETRY HELP nGPT DRAW?", font=TITLE, fill=INK)
    draw.text(
        (42, 65),
        f"matched data, initialization, minibatches and optimizer | training step {step:,}",
        font=BODY,
        fill=MUTED,
    )
    draw.text(
        (42, 91),
        "left: spherical normalized interpolation | right: complex-pair Mobius disk interpolation",
        font=BODY,
        fill=MUTED,
    )
    panel(draw, ngpt, (30, 130, 740, 914), BLUE)
    panel(draw, smith, (760, 130, 1470, 914), GOLD)

    loss_note = (
        f"final fixed validation loss: nGPT {final_losses['ngpt']:.4f} | "
        f"Smith {final_losses['smith']:.4f} | "
        f"Smith - nGPT {final_losses['smith'] - final_losses['ngpt']:+.4f}"
    )
    draw.text((42, 935), loss_note, font=BODY, fill=INK)
    x0, x1, y = 42, WIDTH - 42, 978
    draw.line((x0, y, x1, y), fill="#29313c", width=5)
    x = x0 + (x1 - x0) * index / max(1, count - 1)
    draw.line((x0, y, x, y), fill=GOLD, width=5)
    draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=GOLD)
    return image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, default=Path(__file__).parent / "artifacts")
    args = parser.parse_args()
    records = {
        variant: json.loads((args.artifacts / variant / "milestones.json").read_text())
        for variant in ("ngpt", "smith")
    }
    paired_path = args.artifacts / "paired_evaluation.json"
    if paired_path.exists():
        paired = json.loads(paired_path.read_text())
        final_losses = {
            "ngpt": paired["ngpt_mean_loss"],
            "smith": paired["smith_mean_loss"],
        }
    else:
        summary = json.loads((args.artifacts / "summary.json").read_text())
        final_losses = {
            row["variant"]: row["final_val_loss"] for row in summary["results"]
        }
    pairs = list(zip(records["ngpt"], records["smith"]))
    frames_dir = args.artifacts / "comparison_frames"
    frames_dir.mkdir(exist_ok=True)
    frames = []
    for index, (ngpt, smith) in enumerate(pairs):
        frame = render(ngpt, smith, index, len(pairs), final_losses)
        frame.save(frames_dir / f"step_{ngpt['step']:05d}.png")
        frames.append(frame)

    animation = []
    for frame in frames:
        animation.extend([frame] * 7)
    animation.extend([frames[-1]] * 18)
    gif_path = args.artifacts / "smith_vs_ngpt.gif"
    animation[0].save(
        gif_path,
        save_all=True,
        append_images=animation[1:],
        duration=160,
        loop=0,
        optimize=True,
        disposal=2,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(gif_path),
            "-movflags", "+faststart", "-pix_fmt", "yuv420p",
            str(args.artifacts / "smith_vs_ngpt.mp4"),
        ],
        check=True,
    )
    sheet = Image.new("RGB", (750 * len(frames), 500), BG)
    for index, frame in enumerate(frames):
        sheet.paste(frame.resize((750, 500)), (index * 750, 0))
    sheet.save(args.artifacts / "smith_vs_ngpt_contact_sheet.png")
    print(f"rendered {len(frames)} matched milestones")


if __name__ == "__main__":
    main()
