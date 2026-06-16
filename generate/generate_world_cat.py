"""generate/generate_world_cat.py — mint THE cat that lives in the 3-D world.

Generates a cat from the trained MaskGIT (low/no guidance — guidance blobs it up),
saves the chosen sample as world/generated_cat.txt so the ASCII world / Blender
flythrough can render OUR MODEL'S cat as the entity the agent finds and touches.
Closes the loop: generator → 3-D world → embodied contact.

  python3 generate/generate_world_cat.py --idx 0 --cfg 1.0
"""
from __future__ import annotations
import argparse, os, sys
from pathlib import Path
import numpy as np
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")
LAB = Path(__file__).resolve().parent.parent
for p in ("generate", "world", "corpus"):
    sys.path.insert(0, str(LAB / p))
import grid_data as GD
import maskgit_canvas as MG
import embed_index as EI
from canvas import Canvas
import sample_maskgit as SM

OUT_TXT = LAB / "world" / "generated_cat.txt"
OUT_PNG = LAB / "generate" / "generated_cat.png"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(LAB / "generate" / "maskgit_big.pt"))
    ap.add_argument("--label", default="a cat")
    ap.add_argument("--cfg", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--idx", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    glyphs, *_ = GD.load_vocab()
    model = SM.load_model(a.ckpt, dev)
    vqvae, K = MG.load_vqvae(dev)
    cond = torch.from_numpy(np.stack([EI.embed([a.label])[0]] * a.batch).astype(np.float32)).to(dev)
    torch.manual_seed(a.seed)
    grids = MG.generate(model, vqvae, cond, dev, steps=16, cfg=a.cfg)
    art = GD.from_grid(grids[a.idx].cpu().numpy(), glyphs)
    canvas = Canvas.from_text(art)
    OUT_TXT.write_text(canvas.to_text())
    canvas.to_image(cell_w=10, cell_h=15, pad=10).save(OUT_PNG)
    print(f"wrote {OUT_TXT.relative_to(LAB)} ({canvas.w}x{canvas.h}) and {OUT_PNG.relative_to(LAB)}")
    print(canvas.to_text())


if __name__ == "__main__":
    main()
