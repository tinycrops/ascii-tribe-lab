"""generate/maskgit_canvas.py — label-conditioned masked transformer over VQ codes
(step 3 of the canvas generator).

The VQ (vq_canvas.py) turns a drawing into an 8x20 grid of 160 discrete codes. This
model GENERATES that code grid from a language label, then the VQ decoder turns the
codes back into a Canvas (world/canvas.py) that lives in the 3D world and is judged
by the agent's eye. It is MaskGIT-style: a bidirectional transformer trained to fill
masked code positions, and at sampling time it decodes the whole canvas in parallel
over a few confidence-ranked steps — not a left-to-right char stream.

Conditioning is the MiniLM embedding of the label (reuses corpus/embed_index), so any
text prompt works and it ties into the same semantic space as the critic/agent.

  HF_HUB_OFFLINE=1 python3 generate/maskgit_canvas.py --epochs 30
"""
from __future__ import annotations
import argparse, json, math, os, sys, time, html
from pathlib import Path
import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB / "generate"))
sys.path.insert(0, str(LAB / "world"))
sys.path.insert(0, str(LAB / "corpus"))
import grid_data as GD
import vq_canvas as VQM
import torch, torch.nn as nn, torch.nn.functional as F

CODES = LAB / "generate" / "codes_dataset.npz"
CKPT = LAB / "generate" / "maskgit_canvas.pt"
REPORT = LAB / "generate" / "maskgit_canvas.html"
CH, CW = 8, 20                      # code grid (32x80 / 4)
NCODE = CH * CW                     # 160 tokens


# ── extract VQ codes + label conditioning (cached) ───────────────────────────
def load_vqvae(dev):
    ck = torch.load(VQM.CKPT, map_location=dev)
    m = VQM.VQVAE(ck["cfg"]["vocab"], K=ck["cfg"]["K"]).to(dev)
    m.load_state_dict(ck["model"]); m.eval()
    return m, ck["cfg"]["K"]


@torch.no_grad()
def encode_codes(vqvae, grid):                       # grid (B,32,80) long → (B,8,20)
    z = vqvae.enc(vqvae.emb(grid).permute(0, 3, 1, 2))
    return vqvae.vq(z)[2]


@torch.no_grad()
def decode_codes(vqvae, codes):                      # codes (B,8,20) long → grid (B,32,80)
    zq = vqvae.vq.embed[codes].permute(0, 3, 1, 2)
    return vqvae.dec(zq).argmax(1)


def build_codes(dev):
    if CODES.exists():
        d = np.load(CODES, allow_pickle=True)
        return d["codes"], d["cond"].astype(np.float32), list(d["labels"])
    import embed_index as EI
    glyphs, stoi, gh, gw = GD.load_vocab()
    grids, labels = VQM.build_dataset()              # reuse the 50k grid cache
    vqvae, K = load_vqvae(dev)
    # codes
    codes = []
    X = torch.from_numpy(grids.astype(np.int64))
    for i in range(0, len(X), 512):
        codes.append(encode_codes(vqvae, X[i:i + 512].to(dev)).cpu().numpy().astype(np.int16))
    codes = np.concatenate(codes)
    # condition vectors: MiniLM embedding of each label (unique cached)
    uniq = sorted(set(labels))
    emb = {l: EI.embed([l or "drawing"])[0].astype(np.float32) for l in uniq}
    cond = np.stack([emb[l] for l in labels])
    np.savez_compressed(CODES, codes=codes, cond=cond, labels=np.array(labels, dtype=object))
    return codes, cond.astype(np.float32), labels


# ── model ────────────────────────────────────────────────────────────────────
class MaskGIT(nn.Module):
    def __init__(self, K, cond_dim=384, d=256, heads=8, layers=6):
        super().__init__()
        self.K, self.MASK = K, K                      # extra id = MASK
        self.tok = nn.Embedding(K + 1, d)
        self.pos = nn.Parameter(torch.zeros(1, NCODE, d))
        self.cond = nn.Linear(cond_dim, d)
        enc = nn.TransformerEncoderLayer(d, heads, d * 4, dropout=0.1, batch_first=True, activation="gelu")
        self.tr = nn.TransformerEncoder(enc, layers)
        self.ln = nn.LayerNorm(d); self.head = nn.Linear(d, K)

    def forward(self, codes, cond):                   # codes (B,160) long, cond (B,cond_dim)
        x = self.tok(codes) + self.pos
        c = self.cond(cond).unsqueeze(1)              # (B,1,d) conditioning token
        h = self.tr(torch.cat([c, x], 1))[:, 1:]      # drop cond position
        return self.head(self.ln(h))                  # (B,160,K)


def _cosine_mask_ratio(u):                            # u in [0,1) → ratio in (0,1]
    return math.cos(math.pi / 2 * (1 - u))


def train_step(model, codes, cond, dev, cond_drop=0.1):
    B = codes.shape[0]
    if cond_drop > 0:                        # classifier-free guidance: drop the label
        keep = (torch.rand(B, 1, device=dev) >= cond_drop).float()
        cond = cond * keep                   # zero cond = the learned "null" condition
    r = torch.tensor([_cosine_mask_ratio(np.random.rand()) for _ in range(B)], device=dev)
    n_mask = (r * NCODE).long().clamp(min=1)
    mask = torch.zeros(B, NCODE, dtype=torch.bool, device=dev)
    for i in range(B):
        mask[i, torch.randperm(NCODE, device=dev)[:n_mask[i]]] = True
    inp = codes.clone(); inp[mask] = model.MASK
    logits = model(inp, cond)
    return F.cross_entropy(logits[mask], codes[mask])


@torch.no_grad()
def generate(model, vqvae, cond, dev, steps=16, temp=1.0, cfg=3.0):
    """MaskGIT parallel decode: all-MASK → fill confident codes over `steps`.
    `cfg` = classifier-free guidance strength: logits = uncond + cfg·(cond−uncond),
    which sharpens the class so a label generates an unambiguous figure."""
    B = cond.shape[0]
    null = torch.zeros_like(cond)
    codes = torch.full((B, NCODE), model.MASK, dtype=torch.long, device=dev)
    for t in range(steps):
        if cfg and abs(cfg - 1.0) > 1e-6:
            lc = model(codes, cond); lu = model(codes, null)
            logits = (lu + cfg * (lc - lu)) / max(temp, 1e-3)
        else:
            logits = model(codes, cond) / max(temp, 1e-3)
        prob = logits.softmax(-1)
        samp = torch.multinomial(prob.reshape(-1, model.K), 1).view(B, NCODE)
        conf = prob.gather(-1, samp.unsqueeze(-1)).squeeze(-1)
        masked = codes == model.MASK
        conf = torch.where(masked, conf, torch.full_like(conf, -1.0))   # only fill masked
        cand = torch.where(masked, samp, codes)
        ratio = _cosine_mask_ratio((t + 1) / steps)
        n_keep = max(1, int((1 - ratio) * NCODE)) if t < steps - 1 else NCODE
        for i in range(B):
            still = int((codes[i] == model.MASK).sum())
            if still == 0:
                continue
            k = min(still, max(1, n_keep - (NCODE - still)))
            top = conf[i].topk(k).indices
            codes[i, top] = cand[i, top]
        codes[codes == model.MASK] = cand[codes == model.MASK]          # safety fill
    grid = decode_codes(vqvae, codes.view(B, CH, CW))
    return grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--cond_drop", type=float, default=0.1)   # CFG label dropout
    ap.add_argument("--cfg", type=float, default=3.0)         # CFG strength for the report
    ap.add_argument("--out", default=str(CKPT))
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    glyphs, stoi, gh, gw = GD.load_vocab()
    codes, cond, labels = build_codes(dev)
    vqvae, K = load_vqvae(dev)
    print(f"codes {codes.shape} · cond {cond.shape} · K={K} · device {dev}")
    C = torch.from_numpy(codes.astype(np.int64)).view(len(codes), NCODE)
    Z = torch.from_numpy(cond)
    perm = torch.randperm(len(C)); C, Z = C[perm], Z[perm]

    model = MaskGIT(K, cond_dim=Z.shape[1], d=a.d, heads=a.heads, layers=a.layers).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    print(f"MaskGIT {sum(p.numel() for p in model.parameters())/1e6:.1f}M params · {NCODE} code tokens")
    for ep in range(1, a.epochs + 1):
        model.train(); idx = torch.randperm(len(C)); t0 = time.time(); tot = 0.0; nb = 0
        for i in range(0, len(C), a.bs):
            b = idx[i:i + a.bs]
            loss = train_step(model, C[b].to(dev), Z[b].to(dev), dev, cond_drop=a.cond_drop)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        print(f"ep {ep:2d}  mask-CE {tot/nb:.3f}  | {time.time()-t0:.0f}s", flush=True)

    out = Path(a.out)
    torch.save({"model": model.state_dict(), "cond_dim": Z.shape[1], "K": K,
                "d": a.d, "heads": a.heads, "layers": a.layers, "cfg": a.cfg}, out)
    build_report(model, vqvae, glyphs, dev, cfg=a.cfg)
    print(f"\nsaved {out} · report {REPORT.relative_to(LAB)}")


def build_report(model, vqvae, glyphs, dev, cfg=3.0):
    import embed_index as EI
    model.eval()
    cards = ""
    labels = ["a cat", "a dog", "a fish", "a bird", "a tree", "a heart"]
    cond = torch.from_numpy(np.stack([EI.embed([l])[0] for l in labels]).astype(np.float32)).to(dev)
    grids = generate(model, vqvae, cond, dev, steps=16, cfg=cfg)
    for lab, g in zip(labels, grids):
        art = GD.from_grid(g.cpu().numpy(), glyphs)
        cards += (f"<div class=card><div class=ct>{html.escape(lab)}</div>"
                  f"<pre>{html.escape(art[:1200])}</pre></div>")
    page = f"""<!doctype html><html><head><meta charset=utf-8><title>MaskGIT canvas generation</title><style>
 body{{background:#0c0d10;color:#cdd2da;font:13px/1.5 ui-monospace,Menlo,monospace;margin:0;padding:28px;max-width:1040px}}
 h1{{font-size:18px;margin:0 0 4px}} .sub{{color:#7d828c;max-width:840px;margin-bottom:14px;line-height:1.6}} code{{color:#f5c451}}
 .cards{{display:flex;gap:12px;flex-wrap:wrap}} .card{{background:#14161b;border:1px solid #23262e;border-radius:8px;padding:9px;width:330px}}
 .ct{{color:#7fd0ff;font-size:12px;margin-bottom:5px}} pre{{margin:0;background:#000;padding:7px;border-radius:4px;color:#9fe6c0;font-size:8px;line-height:1.0;white-space:pre;overflow:auto;max-height:260px}}
</style></head><body>
<h1>MaskGIT — canvas generation from a label (via VQ codes)</h1>
<div class=sub>A bidirectional transformer generates an 8x20 grid of VQ codes from the MiniLM embedding of a label,
decoded to a Canvas by <code>vq_canvas.py</code>. Parallel confidence decoding (12 steps), not a char stream.
This is the canvas-native generator; next it is RL-tuned against the agent's confusion reward.</div>
<div class=cards>{cards}</div>
</body></html>"""
    REPORT.write_text(page)


if __name__ == "__main__":
    main()
