"""generate/sample_maskgit.py — sample the trained MaskGIT and montage the results.

Loads a MaskGIT checkpoint (default the big one), generates a set of labels at a
few classifier-free-guidance strengths, decodes each through the VQ to a Canvas,
renders green-on-black, and writes one montage PNG so we can SEE what the model
makes (and how CFG sharpens the class).

  python3 generate/sample_maskgit.py --ckpt generate/maskgit_big.pt
"""
from __future__ import annotations
import argparse, os, sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

os.environ.setdefault("HF_HUB_OFFLINE", "1")
LAB = Path(__file__).resolve().parent.parent
for p in ("generate", "world", "corpus"):
    sys.path.insert(0, str(LAB / p))
import grid_data as GD
import maskgit_canvas as MG
import embed_index as EI
from canvas import Canvas

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"


def load_model(ckpt, dev):
    ck = torch.load(ckpt, map_location=dev)
    m = MG.MaskGIT(ck["K"], cond_dim=ck["cond_dim"], d=ck["d"],
                   heads=ck["heads"], layers=ck["layers"]).to(dev)
    m.load_state_dict(ck["model"]); m.eval()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(LAB / "generate" / "maskgit_big.pt"))
    ap.add_argument("--labels", nargs="*", default=["a cat", "a dog", "a fish", "a bird"])
    ap.add_argument("--cfgs", nargs="*", type=float, default=[1.0, 3.0, 5.0])
    ap.add_argument("--out", default=str(LAB / "generate" / "maskgit_big_samples.png"))
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    glyphs, stoi, gh, gw = GD.load_vocab()
    model = load_model(a.ckpt, dev)
    vqvae, K = MG.load_vqvae(dev)

    cond = torch.from_numpy(np.stack([EI.embed([l])[0] for l in a.labels]).astype(np.float32)).to(dev)
    cell_w, cell_h, pad = 7, 12, 8
    panel_w, panel_h = 360, 300
    head = 26
    W = pad + len(a.cfgs) * (panel_w + pad)
    H = head + len(a.labels) * (panel_h + pad)
    img = Image.new("RGB", (W, H), (8, 9, 12))
    d = ImageDraw.Draw(img)
    big = ImageFont.truetype(FONT, 15); mono = ImageFont.truetype(FONT, 9)
    for ci, cfg in enumerate(a.cfgs):
        torch.manual_seed(0)
        grids = MG.generate(model, vqvae, cond, dev, steps=16, cfg=cfg)
        d.text((pad + ci * (panel_w + pad), 6), f"CFG = {cfg}", font=big, fill=(245, 196, 80))
        for li, g in enumerate(grids):
            art = GD.from_grid(g.cpu().numpy(), glyphs)
            x0 = pad + ci * (panel_w + pad)
            y0 = head + li * (panel_h + pad)
            d.text((x0, y0), a.labels[li], font=mono, fill=(120, 205, 255))
            for r, line in enumerate(art.split("\n")[:23]):
                d.text((x0, y0 + 14 + r * cell_h), line[:50], font=mono, fill=(150, 235, 165))
    img.save(a.out)
    print(f"wrote {Path(a.out).relative_to(LAB)}  ({len(a.labels)} labels × {len(a.cfgs)} cfgs)")


if __name__ == "__main__":
    main()
