"""Render the existing cat walk as shareable GIF, MP4, and contact sheet.

This is a derived export only. It imports world.walk and does not modify the
source HTML, avatar, measurements, or renderer.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from world.walk import render_walk  # noqa: E402


HERE = Path(__file__).resolve().parent
FRAMES_DIR = HERE / "frames"
W, H = 1080, 820
FPS = 10
COLORS = {
    "alive": "#3ddc84",
    "uncanny": "#f0a330",
    "dissolved": "#e0524d",
}


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"
    candidates = [
        Path("/usr/share/fonts/truetype/dejavu") / name,
        Path("/usr/share/fonts/dejavu") / name,
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.truetype(name, size=size)


TITLE = font(27, bold=True)
BODY = font(17)
SMALL = font(14)
ASCII = font(7)


def draw_frame(frame: dict, source_index: int, total: int) -> Image.Image:
    image = Image.new("RGB", (W, H), "#0c0d10")
    draw = ImageDraw.Draw(image)
    band = frame["band"]
    accent = COLORS[band]

    draw.text((52, 38), "A CAT CROSSES THE RECOGNITION HORIZON", font=TITLE, fill="#e8ecf2")
    draw.text(
        (52, 80),
        "depth becomes resolution; recognition becomes world state",
        font=BODY,
        fill="#89909c",
    )

    stage = (48, 124, W - 48, 690)
    draw.rounded_rectangle(stage, radius=12, fill="#000000", outline=accent, width=3)
    draw.multiline_text(
        (stage[0] + 15, stage[1] + 15),
        frame["ascii"],
        font=ASCII,
        fill="#d7dce4",
        spacing=0,
    )

    pill = (52, 714, 190, 757)
    draw.rounded_rectangle(pill, radius=20, fill=accent)
    label = band.upper()
    box = draw.textbbox((0, 0), label, font=BODY)
    tw = box[2] - box[0]
    draw.text((pill[0] + (pill[2] - pill[0] - tw) / 2, 724), label, font=BODY, fill="#08090b")

    stats = (
        f"depth z {frame['z']:>5}   detail {frame['cols']:>3} cols   "
        f"TRIBE {frame['tribe']:+.3f}   Gemini {frame['gemini']:+.3f}"
    )
    draw.text((218, 724), stats, font=SMALL, fill="#c6cbd3")

    x0, x1, y = 52, W - 52, 785
    segment = (x1 - x0) / total
    for i in range(total):
        x = x0 + i * segment
        segment_color = COLORS["alive"] if i >= 52 else COLORS["uncanny"]
        draw.rectangle((x, y, x + segment + 1, y + 8), fill=segment_color)
    cursor = x0 + source_index * segment
    draw.rectangle((cursor - 2, y - 4, cursor + segment + 2, y + 12), outline="#ffffff", width=2)

    return image


def main() -> None:
    HERE.mkdir(parents=True, exist_ok=True)
    if FRAMES_DIR.exists():
        shutil.rmtree(FRAMES_DIR)
    FRAMES_DIR.mkdir()

    _, source = render_walk("cat", n=56)
    # Hold the close encounter, then walk backward for a naturally looping clip.
    timeline = list(range(56)) + [55] * 10 + list(range(54, 0, -1))
    rendered = []
    for output_index, source_index in enumerate(timeline):
        image = draw_frame(source[source_index], source_index, len(source))
        image.save(FRAMES_DIR / f"frame_{output_index:04d}.png")
        rendered.append(image)

    rendered[0].save(
        HERE / "walk_cat_share.gif",
        save_all=True,
        append_images=rendered[1:],
        duration=round(1000 / FPS),
        loop=0,
        optimize=True,
        disposal=2,
    )

    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-framerate", str(FPS),
            "-i", str(FRAMES_DIR / "frame_%04d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(HERE / "walk_cat_share.mp4"),
        ],
        check=True,
    )

    picks = [0, 18, 36, 51, 55, 36]
    thumbs = [draw_frame(source[i], i, len(source)).resize((540, 410)) for i in picks]
    sheet = Image.new("RGB", (1620, 820), "#0c0d10")
    for n, thumb in enumerate(thumbs):
        sheet.paste(thumb, ((n % 3) * 540, (n // 3) * 410))
    sheet.save(HERE / "walk_cat_contact_sheet.png")

    print(f"wrote {HERE / 'walk_cat_share.gif'}")
    print(f"wrote {HERE / 'walk_cat_share.mp4'}")
    print(f"wrote {HERE / 'walk_cat_contact_sheet.png'}")


if __name__ == "__main__":
    main()
