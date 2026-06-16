"""world/explore_footage.py — render the exploration trace to shareable footage.

Reads world/explore_trace.json (written by explore.py) and paints each frame as a
green-on-black terminal image (first-person view + top-down minimap + a status
bar), then muxes them into an MP4 with ffmpeg. Pure replay of the recorded trace —
no world logic here, so the footage is exactly what the agent saw.

  python3 world/explore.py && python3 world/explore_footage.py
"""
from __future__ import annotations
import json, os, shutil, subprocess, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

_HERE = Path(os.path.dirname(os.path.abspath(__file__)))
TRACE = _HERE / "explore_trace.json"
FRAMES = _HERE / "explore_frames"
MP4 = _HERE / "explore_walkthrough.mp4"
GIF = _HERE / "explore_walkthrough.gif"
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"

CW, CH = 8, 14            # cell size px (fpv)
MW, MH = 9, 15           # cell size px (minimap, a touch bigger)
PAD = 16
BG = (8, 9, 12)
FG = (150, 235, 165)     # phosphor green
MAP_FG = (120, 205, 255) # cyan
DIM = (110, 116, 126)
HOT = (245, 196, 80)
OK = (130, 230, 150)


def _font(sz):
    return ImageFont.truetype(FONT_PATH, sz)


def render_frame(f, W, H, fpv_rows, fpv_cols, map_rows, map_cols):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    mono = _font(12)
    monomap = _font(13)
    big = _font(20)
    small = _font(13)

    # title
    d.text((PAD, 10), "ASCII WORLD — first-person exploration", font=big, fill=FG)

    # first-person view
    fy0 = 44
    for i, line in enumerate(f["fpv"].split("\n")):
        d.text((PAD, fy0 + i * CH), line, font=mono, fill=FG)

    # crosshair tint already in text ('+'); divider
    map_x = PAD + fpv_cols * CW + 22
    d.line([(map_x - 11, fy0), (map_x - 11, fy0 + fpv_rows * CH)], fill=(34, 38, 46))

    # minimap
    d.text((map_x, fy0 - 22), "top-down map", font=small, fill=DIM)
    for i, line in enumerate(f["minimap"].split("\n")):
        d.text((map_x, fy0 + i * MH), line, font=monomap, fill=MAP_FG)

    # side info
    iy = fy0 + (len(f["minimap"].split("\n")) + 1) * MH
    contact = f["contact"]
    d.text((map_x, iy), f"step {f['step']:>3}", font=small, fill=DIM)
    d.text((map_x, iy + 18), "action", font=small, fill=DIM)
    d.text((map_x + 56, iy + 18), f["action"], font=small, fill=(OK if contact else HOT))
    p = f["pose"]
    d.text((map_x, iy + 38), f"x={p['x']:>5}  z={p['z']:>5}", font=small, fill=FG)
    d.text((map_x, iy + 56), f"yaw={p['yaw_deg']:>5}deg", font=small, fill=FG)
    d.text((map_x, iy + 74), f"goal dist {f['goal_dist']}", font=small, fill=FG)

    # in-view badges
    by = iy + 100
    d.text((map_x, by), "in view:", font=small, fill=DIM)
    for j, v in enumerate(f["visible"][:6]):
        col = OK if v["resolved"] else HOT
        tag = v["label"] if v["resolved"] else "? blob"
        d.text((map_x, by + 18 + j * 17),
               f"{tag:<10} {v['cols']:>3}c  {v['forward']:>5}z", font=small, fill=col)

    # status bar
    sb = H - 34
    d.rectangle([(0, sb - 8), (W, H)], fill=(14, 16, 21))
    scol = OK if contact else MAP_FG
    d.text((PAD, sb), f["status"], font=big, fill=scol)
    return img


def main():
    if not TRACE.exists():
        sys.exit("run world/explore.py first")
    data = json.loads(TRACE.read_text())
    frames = data["frames"]
    fpv_rows = max(len(f["fpv"].split("\n")) for f in frames)
    fpv_cols = max(max(len(l) for l in f["fpv"].split("\n")) for f in frames)
    map_rows = len(frames[0]["minimap"].split("\n"))
    map_cols = max(len(l) for l in frames[0]["minimap"].split("\n"))

    W = PAD + fpv_cols * CW + 40 + map_cols * MW + 80
    H = 44 + fpv_rows * CH + 60
    if FRAMES.exists():
        shutil.rmtree(FRAMES)
    FRAMES.mkdir()

    # hold the final contact frame a beat by repeating it
    seq = list(frames) + [frames[-1]] * 8
    for i, f in enumerate(seq):
        img = render_frame(f, W, H, fpv_rows, fpv_cols, map_rows, map_cols)
        img.save(FRAMES / f"f{i:04d}.png")

    fps = 6
    cmd = ["ffmpeg", "-y", "-framerate", str(fps), "-i", str(FRAMES / "f%04d.png"),
           "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p",
           "-c:v", "libx264", "-crf", "20", str(MP4)]
    subprocess.run(cmd, check=True, capture_output=True)
    # a gif too (smaller, autoplays in any viewer)
    subprocess.run(["ffmpeg", "-y", "-framerate", str(fps), "-i", str(FRAMES / "f%04d.png"),
                    "-vf", "scale=iw*0.7:-1:flags=lanczos", str(GIF)],
                   check=True, capture_output=True)
    print(f"{len(seq)} frames  {W}x{H}")
    print(f"wrote {MP4.relative_to(_HERE.parent)}  ({MP4.stat().st_size//1024} KB)")
    print(f"wrote {GIF.relative_to(_HERE.parent)}  ({GIF.stat().st_size//1024} KB)")


if __name__ == "__main__":
    main()
