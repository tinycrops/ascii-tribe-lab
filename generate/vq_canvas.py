"""generate/vq_canvas.py — VQ-VAE over the 2D ASCII grid (step 2 of the canvas generator).

Compress a 32x80 glyph grid to a small grid of DISCRETE codes and reconstruct it.
This is the 2D prior the flattened char-LM lacks: the model sees ASCII as a spatial
object. A conv encoder downsamples 4x (32x80 -> 8x20 = 160 codes), a vector-quantiser
snaps to a codebook, a conv decoder predicts the glyph at every cell (cross-entropy).

Once trained, an art -> code grid is a discrete 2D token map; step 3 (a masked
transformer) generates THOSE codes from a label, and the decoder turns them back
into a Canvas. So the generator's native unit becomes a spatial code, not a char.

Metric that matters: INK accuracy (non-space cells) and codebook perplexity — overall
accuracy is inflated by the space-dominated background.

  HF_HUB_OFFLINE=1 python3 generate/vq_canvas.py --epochs 20
"""
from __future__ import annotations
import argparse, json, os, sys, time, html
from pathlib import Path
import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB / "generate"))
sys.path.insert(0, str(LAB / "world"))
import grid_data as GD
import torch, torch.nn as nn, torch.nn.functional as F

DATA = LAB / "generate" / "grid_dataset.npz"
CKPT = LAB / "generate" / "vq_canvas.pt"
REPORT = LAB / "generate" / "vq_canvas.html"


# ── dataset (cached) ─────────────────────────────────────────────────────────
def build_dataset(cap=50000):
    if DATA.exists():
        d = np.load(DATA, allow_pickle=True)
        return d["grids"], list(d["labels"])
    glyphs, stoi, gh, gw = GD.load_vocab()
    grids, labels = [], []
    for line in GD.CORPUS.open():
        r = json.loads(line); art = r.get("art", "")
        if not art.strip() or not GD._fits(art):
            continue
        grids.append(GD.to_grid(art, stoi).astype(np.uint8))
        labels.append(r.get("label", ""))
        if len(grids) >= cap:
            break
    grids = np.stack(grids)
    np.savez_compressed(DATA, grids=grids, labels=np.array(labels, dtype=object))
    return grids, labels


# ── model ────────────────────────────────────────────────────────────────────
class VQ(nn.Module):
    """EMA-codebook vector quantiser (stable usage — fixes the collapse the
    gradient-codebook version showed: perplexity 2-4 of 512)."""
    def __init__(self, K, D, beta=0.25, decay=0.99, eps=1e-5):
        super().__init__()
        self.K, self.D, self.beta, self.decay, self.eps = K, D, beta, decay, eps
        e = torch.randn(K, D) * 0.1
        self.register_buffer("embed", e.clone())
        self.register_buffer("cluster_size", torch.zeros(K))
        self.register_buffer("embed_avg", e.clone())

    def forward(self, z):                         # z: (B,D,H,W)
        B, D, H, W = z.shape
        zf = z.permute(0, 2, 3, 1).reshape(-1, D)
        d = (zf ** 2).sum(1, keepdim=True) - 2 * zf @ self.embed.t() + (self.embed ** 2).sum(1)
        idx = d.argmin(1)
        oh = F.one_hot(idx, self.K).type(zf.dtype)
        zq = (oh @ self.embed).view(B, H, W, D).permute(0, 3, 1, 2)
        if self.training:
            with torch.no_grad():
                self.cluster_size.mul_(self.decay).add_(oh.sum(0), alpha=1 - self.decay)
                self.embed_avg.mul_(self.decay).add_(oh.t() @ zf, alpha=1 - self.decay)
                tot = self.cluster_size.sum()
                cs = (self.cluster_size + self.eps) / (tot + self.K * self.eps) * tot
                self.embed.copy_(self.embed_avg / cs.unsqueeze(1))
        loss = self.beta * F.mse_loss(zq.detach(), z)     # commitment only (EMA does the codebook)
        zq = z + (zq - z).detach()                        # straight-through
        om = oh.mean(0); ppl = torch.exp(-(om * (om + 1e-10).log()).sum())
        return zq, loss, idx.view(B, H, W), ppl

    @torch.no_grad()
    def restart_dead(self, zf, thresh=1.0):
        """Revive unused codes to live encoder outputs — breaks EMA's rich-get-richer
        collapse so the codebook actually gets used (high perplexity)."""
        dead = self.cluster_size < thresh
        n = int(dead.sum())
        if n:
            pick = zf[torch.randint(0, zf.shape[0], (n,), device=zf.device)]
            self.embed[dead] = pick
            self.embed_avg[dead] = pick.clone()
            self.cluster_size[dead] = 1.0
        return n


class VQVAE(nn.Module):
    def __init__(self, vocab, E=64, ch=128, D=128, K=512):
        super().__init__()
        self.emb = nn.Embedding(vocab, E)
        self.enc = nn.Sequential(
            nn.Conv2d(E, ch, 4, 2, 1), nn.ReLU(),     # 32x80 -> 16x40
            nn.Conv2d(ch, ch, 4, 2, 1), nn.ReLU(),    # -> 8x20
            nn.Conv2d(ch, D, 3, 1, 1),
        )
        self.vq = VQ(K, D)
        self.dec = nn.Sequential(
            nn.Conv2d(D, ch, 3, 1, 1), nn.ReLU(),
            nn.ConvTranspose2d(ch, ch, 4, 2, 1), nn.ReLU(),   # -> 16x40
            nn.ConvTranspose2d(ch, E, 4, 2, 1), nn.ReLU(),    # -> 32x80
            nn.Conv2d(E, vocab, 3, 1, 1),
        )

    def forward(self, grid):                       # grid: (B,H,W) long
        x = self.emb(grid).permute(0, 3, 1, 2)
        z = self.enc(x)
        zq, vqloss, codes, ppl = self.vq(z)
        logits = self.dec(zq)                      # (B,vocab,H,W)
        return logits, vqloss, codes, ppl


# ── train / eval ──────────────────────────────────────────────────────────────
def ce_weights(vocab, stoi, space_w=0.1):
    w = torch.ones(vocab); w[stoi[GD.SPACE]] = space_w
    return w


def ink_acc(logits, grid, space_idx):
    pred = logits.argmax(1)
    ink = grid != space_idx
    return (pred[ink] == grid[ink]).float().mean().item() if ink.any() else 0.0


@torch.no_grad()
def evaluate(model, X, dev, space_idx, K, bs=128):
    """Batched eval (avoids OOM on the full val set). Returns ink-acc, overall, ppl."""
    model.eval()
    ci = ti = c = t = 0
    counts = torch.zeros(K)
    for i in range(0, len(X), bs):
        b = X[i:i + bs].to(dev)
        logits, _, codes, _ = model(b)
        pred = logits.argmax(1); ink = b != space_idx
        ci += (pred[ink] == b[ink]).sum().item(); ti += int(ink.sum().item())
        c += (pred == b).sum().item(); t += b.numel()
        counts += torch.bincount(codes.reshape(-1).cpu(), minlength=K)
    p = counts / counts.sum(); ppl = float(torch.exp(-(p[p > 0] * p[p > 0].log()).sum()))
    return ci / max(ti, 1), c / t, ppl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--K", type=int, default=512)
    ap.add_argument("--cap", type=int, default=50000)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    glyphs, stoi, gh, gw = GD.load_vocab()
    vocab = len(glyphs); space_idx = stoi[GD.SPACE]

    grids, labels = build_dataset(a.cap)
    print(f"dataset {grids.shape} · vocab {vocab} · grid {gh}x{gw} · device {dev}")
    X = torch.from_numpy(grids.astype(np.int64))
    perm = torch.randperm(len(X)); X = X[perm]
    n_val = 512
    Xtr, Xval = X[:-n_val], X[-n_val:]
    Xval = Xval.to(dev)

    model = VQVAE(vocab, K=a.K).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    w = ce_weights(vocab, stoi).to(dev)
    nparams = sum(p.numel() for p in model.parameters())
    print(f"VQVAE {nparams/1e6:.1f}M params · codebook K={a.K} · code grid {gh//4}x{gw//4}")

    steps = 0
    for ep in range(1, a.epochs + 1):
        model.train(); idx = torch.randperm(len(Xtr)); t0 = time.time()
        for i in range(0, len(Xtr), a.bs):
            b = Xtr[idx[i:i + a.bs]].to(dev)
            logits, vqloss, codes, ppl = model(b)
            rec = F.cross_entropy(logits, b, weight=w)
            loss = rec + vqloss
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); steps += 1
        # revive dead codes from live encoder outputs (anti-collapse)
        with torch.no_grad():
            bb = Xtr[idx[:256]].to(dev)
            zz = model.enc(model.emb(bb).permute(0, 3, 1, 2))
            revived = model.vq.restart_dead(zz.permute(0, 2, 3, 1).reshape(-1, zz.shape[1]))
        ia, oa, vppl = evaluate(model, Xval, dev, space_idx, a.K)
        print(f"ep {ep:2d}  rec {rec.item():.3f} vq {vqloss.item():.3f} | "
              f"val ink-acc {ia*100:5.1f}%  overall {oa*100:5.1f}%  codebook-ppl {vppl:.0f}  revived {revived:3d} | {time.time()-t0:.0f}s")

    torch.save({"model": model.state_dict(), "cfg": {"vocab": vocab, "K": a.K},
                "ink_acc": ia, "ppl": float(vppl)}, CKPT)
    build_report(model, Xval, glyphs, stoi, dev, ia, oa, float(vppl), nparams, a)
    print(f"\nsaved {CKPT.relative_to(LAB)} · report {REPORT.relative_to(LAB)}")


def build_report(model, Xval, glyphs, stoi, dev, ia, oa, ppl, nparams, a):
    import objects
    model.eval()
    samples = []
    # specific animals first, then a few val grids
    for lab in ("a cat", "a dog", "a fish", "a bird"):
        art = objects.load(lab).to_text()
        if GD._fits(art):
            samples.append((lab, GD.to_grid(art, stoi)))
    for k in range(4):
        samples.append((f"corpus #{k}", Xval[k].cpu().numpy()))
    cards = ""
    with torch.no_grad():
        for name, g in samples:
            t = torch.from_numpy(g.astype(np.int64))[None].to(dev)
            rec = model(t)[0].argmax(1)[0].cpu().numpy()
            orig = GD.from_grid(g, glyphs); recon = GD.from_grid(rec, glyphs)
            ia_s = ink_acc(model(t)[0], t, stoi[GD.SPACE])
            cards += (f"<div class=card><div class=ct>{html.escape(name)} · ink-acc {ia_s*100:.0f}%</div>"
                      f"<div class=two><div><div class=cl>original</div><pre>{html.escape(orig[:900])}</pre></div>"
                      f"<div><div class=cl>VQ reconstruction</div><pre>{html.escape(recon[:900])}</pre></div></div></div>")
    ok = ia >= 0.4
    page = f"""<!doctype html><html><head><meta charset=utf-8><title>VQ-VAE canvas reconstruction</title><style>
 body{{background:#0c0d10;color:#cdd2da;font:13px/1.5 ui-monospace,Menlo,monospace;margin:0;padding:28px;max-width:1040px}}
 h1{{font-size:18px;margin:0 0 4px}} .sub{{color:#7d828c;max-width:840px;margin-bottom:14px;line-height:1.6}} code{{color:#f5c451}}
 .verdict{{padding:11px 14px;border-radius:8px;margin:8px 0 16px;font-weight:600;
   background:{'#13301f' if ok else '#2a230f'};border:1px solid {'#2a6b48' if ok else '#6b5a2a'};color:{'#5fd39a' if ok else '#e7c87a'}}}
 .card{{background:#14161b;border:1px solid #23262e;border-radius:8px;padding:10px;margin:0 0 12px}}
 .ct{{color:#7fd0ff;font-size:12px;margin-bottom:6px}} .two{{display:flex;gap:12px}} .two>div{{flex:1}}
 .cl{{color:#7d828c;font-size:10px;margin-bottom:3px}} pre{{margin:0;background:#000;padding:7px;border-radius:4px;color:#9fe6c0;font-size:8px;line-height:1.0;white-space:pre;overflow:auto;max-height:240px}}
</style></head><body>
<h1>VQ-VAE — ASCII as a 2D grid of discrete codes</h1>
<div class=sub>A conv encoder downsamples the 32x80 glyph grid 4x to an 8x20 code map, a vector-quantiser snaps to a
{a.K}-entry codebook, a conv decoder predicts every cell. {nparams/1e6:.1f}M params. This is the spatial prior the
flattened char-LM lacks — the next step generates these codes from a label and decodes to a Canvas.</div>
<div class=verdict>val INK accuracy {ia*100:.1f}% (overall {oa*100:.1f}%, space-inflated) · codebook perplexity {ppl:.0f}/{a.K}
 — {'reconstructions are recognizable; the 2D code prior holds.' if ok else 'reconstructions weak; raise epochs/codebook or lower compression.'}</div>
{cards}
</body></html>"""
    REPORT.write_text(page)


if __name__ == "__main__":
    main()
