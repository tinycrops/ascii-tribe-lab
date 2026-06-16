"""world/oscillon_blender.py — orchestrate the Blender Oscillon render.

Everything the lab learned, brought together for a gift: the SAME 3-D Oscillon
space-curves the ASCII gallery draws (oscillon.py), rendered as glowing neon tubes
in a dark Blender studio over an oscilloscope graticule, with the long-exposure
bloom added in post here (so it is independent of Blender's shifting compositor
API). Honors Ben Laposky's photographed cathode-ray beam.

  python3 world/oscillon_blender.py still     # quick hero frame
  python3 world/oscillon_blender.py anim       # 96-frame orbit -> mp4 + gif
"""
from __future__ import annotations
import os, shutil, subprocess, sys
from pathlib import Path
from PIL import Image, ImageFilter, ImageChops

_HERE = Path(os.path.dirname(os.path.abspath(__file__)))
SCENE = _HERE / "oscillon_blender_scene.py"
HERO_RAW = _HERE / "oscillon_render_hero_raw.png"
HERO = _HERE / "oscillon_render_hero.png"
BL_FRAMES = _HERE / "oscillon_blender_frames"
BLOOM_FRAMES = _HERE / "oscillon_bloom_frames"
MP4 = _HERE / "oscillon_blender.mp4"
GIF = _HERE / "oscillon_blender.gif"


def bloom(img: Image.Image, threshold=140, gain=1.5) -> Image.Image:
    """Photographic glow: blur a bright-pass at several radii and screen it back,
    the way Laposky's long exposures haloed the beam."""
    img = img.convert("RGB")
    gray = img.convert("L")
    mask = gray.point(lambda v: 255 if v >= threshold else 0)
    bright = Image.composite(img, Image.new("RGB", img.size, (0, 0, 0)), mask)
    out = img
    for radius, w in ((4, 0.6), (10, 0.5), (22, 0.4), (44, 0.3)):
        glow = bright.filter(ImageFilter.GaussianBlur(radius))
        glow = Image.eval(glow, lambda v: min(255, int(v * w * gain)))
        out = ImageChops.screen(out, glow)
    return out


def run_blender(mode: str):
    cmd = ["blender", "--background", "--python", str(SCENE), "--", mode]
    print("·", " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if "[oscillon]" in line or "Saved:" in line:
            print("  ", line.strip())
    if r.returncode != 0:
        print(r.stdout[-1500:]); print(r.stderr[-1500:])
        sys.exit("blender failed")


def do_still():
    run_blender("still")
    bloom(Image.open(HERO_RAW)).save(HERO)
    print(f"wrote {HERO.relative_to(_HERE.parent)}  ({HERO.stat().st_size//1024} KB)")


def do_anim():
    run_blender("anim")
    frames = sorted(BL_FRAMES.glob("f*.png"))
    if not frames:
        sys.exit("no frames rendered")
    if BLOOM_FRAMES.exists():
        shutil.rmtree(BLOOM_FRAMES)
    BLOOM_FRAMES.mkdir()
    for i, fp in enumerate(frames):
        bloom(Image.open(fp)).save(BLOOM_FRAMES / f"b{i:04d}.png")
    fps = 24
    subprocess.run(["ffmpeg", "-y", "-framerate", str(fps), "-i", str(BLOOM_FRAMES / "b%04d.png"),
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p",
                    "-c:v", "libx264", "-crf", "18", str(MP4)], check=True, capture_output=True)
    subprocess.run(["ffmpeg", "-y", "-framerate", str(fps), "-i", str(BLOOM_FRAMES / "b%04d.png"),
                    "-vf", "scale=iw*0.5:-1:flags=lanczos", str(GIF)], check=True, capture_output=True)
    print(f"wrote {MP4.relative_to(_HERE.parent)}  ({MP4.stat().st_size//1024} KB)")
    print(f"wrote {GIF.relative_to(_HERE.parent)}  ({GIF.stat().st_size//1024} KB)")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "still"
    # ensure the curve points exist / are current
    subprocess.run([sys.executable, str(_HERE / "oscillon_blender_export.py")],
                   check=True, capture_output=True, env={**os.environ, "HF_HUB_OFFLINE": "1"})
    (do_anim if mode == "anim" else do_still)()


if __name__ == "__main__":
    main()
