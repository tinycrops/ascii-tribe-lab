"""world/ascii_world_blender.py — render the unified ASCII-world flythrough.

Brings the whole lab together: runs the agent's exploration (ascii_world.py) to
get the world + camera path, then renders it in Blender as a 3-D neon flythrough —
oscilloscope-grid floor, Laposky's Oscillons as glowing tubes, creatures as
camera-facing ASCII billboards, camera chasing the agent. Bloom + encode in post.

  python3 world/ascii_world_blender.py
"""
from __future__ import annotations
import os, shutil, subprocess, sys
from pathlib import Path
from PIL import Image

_HERE = Path(os.path.dirname(os.path.abspath(__file__)))
SCENE = _HERE / "ascii_world_blender_scene.py"
BL_FRAMES = _HERE / "ascii_world_frames"
BLOOM_FRAMES = _HERE / "ascii_world_bloom_frames"
MP4 = _HERE / "ascii_world_flythrough.mp4"
GIF = _HERE / "ascii_world_flythrough.gif"

sys.path.insert(0, str(_HERE))
from oscillon_blender import bloom


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def main():
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    if "--no-rebuild" not in sys.argv:
        print("· building world + camera path (ascii_world.py)")
        sh([sys.executable, str(_HERE / "ascii_world.py")], env=env)
    else:
        print("· using existing world_scene.json (e.g. the learned-agent replay)")
    sh([sys.executable, str(_HERE / "oscillon_blender_export.py")], env=env)

    print("· rendering in Blender (Cycles/GPU)")
    if BL_FRAMES.exists():                       # clear stale frames from a prior run
        shutil.rmtree(BL_FRAMES)
    r = sh(["blender", "--background", "--python", str(SCENE), "--", "anim"])
    for ln in r.stdout.splitlines():
        if "[ascii_world]" in ln:
            print("  ", ln.strip())
    frames = sorted(BL_FRAMES.glob("f*.png"))
    if not frames:
        print(r.stdout[-1500:]); print(r.stderr[-1000:]); sys.exit("no frames")

    print(f"· post-bloom {len(frames)} frames")
    if BLOOM_FRAMES.exists():
        shutil.rmtree(BLOOM_FRAMES)
    BLOOM_FRAMES.mkdir()
    for i, fp in enumerate(frames):
        bloom(Image.open(fp)).save(BLOOM_FRAMES / f"b{i:04d}.png")

    fps = 24
    sh(["ffmpeg", "-y", "-framerate", str(fps), "-i", str(BLOOM_FRAMES / "b%04d.png"),
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p",
        "-c:v", "libx264", "-crf", "18", str(MP4)])
    sh(["ffmpeg", "-y", "-framerate", str(fps), "-i", str(BLOOM_FRAMES / "b%04d.png"),
        "-vf", "scale=iw*0.5:-1:flags=lanczos", str(GIF)])
    print(f"wrote {MP4.relative_to(_HERE.parent)}  ({MP4.stat().st_size//1024} KB)")
    print(f"wrote {GIF.relative_to(_HERE.parent)}  ({GIF.stat().st_size//1024} KB)")


if __name__ == "__main__":
    main()
