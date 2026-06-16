#!/usr/bin/env python3
"""Generate every input artifact for one subject run: rendered drawing, squared
photo, the img2ascii resolution ladder, and 6s silent videos for each.

This is the committed version of what was done inline during the cat/elephant
runs. Run from the lab root.

  python3 scripts/make_artifacts.py \
      --out elephant/tribe \
      --drawing-parquet .../animals.parquet --drawing-index 367 \
      --photo-url "https://upload.wikimedia.org/.../500px-...jpg" \
      --control-from tribe        # copies ascii_house.png/photo_house.png as the control

Outputs into --out: ascii_<subject>.png, photo_<subject>.png (+ _full.png),
ladder_{500,200,100,50,23}.png, and a .mp4 loop for each (512x512, 6s).
"""
import argparse, io, subprocess, shutil
from pathlib import Path
import requests, pandas as pd
from PIL import Image, ImageDraw, ImageFont

MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
UA = {"User-Agent": "ascii-tribe-lab/1.0 (mhendricks1290@gmail.com)"}
import sys; sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from transforms import image_to_ascii


def render_fit(art, path, size=512):
    lines = art.split("\n"); cols = max(len(l) for l in lines); rows = len(lines)
    fs = size
    for cand in range(40, 6, -1):
        f = ImageFont.truetype(MONO, cand); d0 = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        bb = d0.textbbox((0, 0), "M", font=f); cw = bb[2] - bb[0]; ch = int(cand * 1.05)
        if cols * cw <= size - 16 and rows * ch <= size - 16:
            fs = cand; break
    font = ImageFont.truetype(MONO, fs); d0 = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    bb = d0.textbbox((0, 0), "M", font=font); cw = bb[2] - bb[0]; ch = int(fs * 1.05)
    img = Image.new("RGB", (size, size), "black"); dr = ImageDraw.Draw(img)
    x0 = (size - cols * cw) // 2; y0 = (size - rows * ch) // 2
    for i, l in enumerate(lines):
        dr.text((x0, y0 + i * ch), l, font=font, fill="white")
    img.save(path)


def render_ladder(asc, path, fs=10):
    font = ImageFont.truetype(MONO, fs); lines = asc.split("\n")
    d0 = ImageDraw.Draw(Image.new("RGB", (1, 1))); bb = d0.textbbox((0, 0), "M", font=font)
    cw = bb[2] - bb[0]; ch = int(fs * 1.1)
    img = Image.new("RGB", (max(len(l) for l in lines) * cw, len(lines) * ch), "black")
    dr = ImageDraw.Draw(img)
    for i, l in enumerate(lines):
        dr.text((0, i * ch), l, font=font, fill="white")
    img.save(path)


def photo_square(img, path, size=512):
    w, h = img.size; s = min(w, h)
    img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)) \
        .resize((size, size), Image.LANCZOS).convert("RGB").save(path)


def loop(png, mp4, dur=6):
    subprocess.run(["ffmpeg", "-y", "-loop", "1", "-i", str(png), "-t", str(dur),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-vf", "scale=512:512", str(mp4)],
                   check=True, capture_output=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--subject", required=True)
    ap.add_argument("--drawing-parquet", required=True)
    ap.add_argument("--drawing-index", required=True, type=int)
    ap.add_argument("--photo-url", required=True)
    ap.add_argument("--control-from", help="dir to copy ascii_house.png/photo_house.png from")
    ap.add_argument("--cols", default="500,200,100,50,23")
    a = ap.parse_args()
    out = a.out; out.mkdir(parents=True, exist_ok=True); sub = a.subject

    art = pd.read_parquet(a.drawing_parquet).loc[a.drawing_index]["content"]
    (out.parent / f"ascii_{sub}.txt").write_text(art)
    render_fit(art, out / f"ascii_{sub}.png")

    raw = requests.get(a.photo_url, headers=UA, timeout=30).content
    (out / f"photo_{sub}_full.png").write_bytes(raw)
    photo = Image.open(io.BytesIO(raw))
    photo_square(photo, out / f"photo_{sub}.png")

    cols = [int(c) for c in a.cols.split(",")]
    for c in cols:
        render_ladder(image_to_ascii(photo, cols=c), out / f"ladder_{c}.png")

    if a.control_from:
        for f in ("ascii_house.png", "photo_house.png"):
            shutil.copy(Path(a.control_from) / f, out / f)

    names = [f"ascii_{sub}", f"photo_{sub}"] + [f"ladder_{c}" for c in cols]
    for n in names:
        loop(out / f"{n}.png", out / f"{n}.mp4")
    print("artifacts + videos in", out, "—", len(names), "videos")


if __name__ == "__main__":
    main()
