"""generate/charlm.py — a tiny conditional char-level transformer: label → ASCII.

The first learnable step of the generation loop. A self-contained nanoGPT-style
decoder (no external model deps) trained on the corpus's small arts as a stream
of framed examples:

    <SOL> label <SEP> art <EOA>

so at inference we prime with `<SOL> label <SEP>` and autoregress the art until
`<EOA>`. Deliberately small — this establishes the loop end-to-end on a 6 GB GPU;
quality is a baseline to beat, and the index-as-critic (critic.py) measures it.

  python3 generate/charlm.py train --max-steps 2500          # → generate/ckpt.pt
  python3 generate/charlm.py sample --label "a cat"
"""
from __future__ import annotations
import argparse, json, math, time, sys
from pathlib import Path
import torch
import torch.nn as nn
from torch.nn import functional as F

LAB = Path(__file__).resolve().parent.parent
CORPUS = LAB / "corpus" / "ascii_corpus.jsonl"
CKPT = LAB / "generate" / "ckpt.pt"
SOL, SEP, EOA = "\x02", "\x03", "\x04"      # frame markers
MAXH, MAXW, MINGLYPH, MAXLABEL = 12, 40, 8, 60


# ── data ─────────────────────────────────────────────────────────────────────
def load_examples(limit=None):
    ex = []
    with CORPUS.open() as f:
        for line in f:
            r = json.loads(line)
            if r["h"] <= MAXH and r["w"] <= MAXW and r["n_glyphs"] >= MINGLYPH and r["label"]:
                ex.append(SOL + r["label"][:MAXLABEL] + SEP + r["art"] + EOA)
                if limit and len(ex) >= limit:
                    break
    return ex


def build_stream(examples):
    text = "".join(examples)
    vocab = sorted(set(text))
    stoi = {c: i for i, c in enumerate(vocab)}
    itos = {i: c for c, i in stoi.items()}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    return data, stoi, itos


# ── model ────────────────────────────────────────────────────────────────────
class Block(nn.Module):
    def __init__(s, n_embd, n_head, block, drop):
        super().__init__()
        s.ln1 = nn.LayerNorm(n_embd); s.ln2 = nn.LayerNorm(n_embd)
        s.attn = nn.MultiheadAttention(n_embd, n_head, dropout=drop, batch_first=True)
        s.mlp = nn.Sequential(nn.Linear(n_embd, 4 * n_embd), nn.GELU(),
                              nn.Linear(4 * n_embd, n_embd), nn.Dropout(drop))
        s.register_buffer("mask", torch.triu(torch.ones(block, block) * float("-inf"), 1))

    def forward(s, x):
        T = x.size(1)
        h = s.ln1(x)
        a, _ = s.attn(h, h, h, attn_mask=s.mask[:T, :T], need_weights=False)
        x = x + a
        x = x + s.mlp(s.ln2(x))
        return x


class CharGPT(nn.Module):
    def __init__(s, vocab, n_embd=256, n_head=4, n_layer=4, block=576, drop=0.1):
        super().__init__()
        s.block = block
        s.tok = nn.Embedding(vocab, n_embd)
        s.pos = nn.Embedding(block, n_embd)
        s.drop = nn.Dropout(drop)
        s.blocks = nn.ModuleList([Block(n_embd, n_head, block, drop) for _ in range(n_layer)])
        s.lnf = nn.LayerNorm(n_embd)
        s.head = nn.Linear(n_embd, vocab, bias=False)
        s.head.weight = s.tok.weight
        s.apply(s._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(s, idx, targets=None):
        T = idx.size(1)
        pos = torch.arange(T, device=idx.device)
        x = s.drop(s.tok(idx) + s.pos(pos))
        for b in s.blocks:
            x = b(x)
        logits = s.head(s.lnf(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


# ── train ────────────────────────────────────────────────────────────────────
def get_batch(data, block, bs, dev):
    ix = torch.randint(len(data) - block - 1, (bs,))
    x = torch.stack([data[i:i + block] for i in ix])
    y = torch.stack([data[i + 1:i + 1 + block] for i in ix])
    return x.to(dev), y.to(dev)


def train(max_steps=2500, max_minutes=20.0, bs=24, lr=3e-4, limit=None, log=100):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ex = load_examples(limit)
    data, stoi, itos = build_stream(ex)
    print(f"{len(ex)} examples · {len(data):,} chars · vocab {len(stoi)} · device {dev}")
    cfg = dict(vocab=len(stoi), n_embd=256, n_head=4, n_layer=4, block=576, drop=0.1)
    model = CharGPT(**cfg).to(dev)
    nparams = sum(p.numel() for p in model.parameters())
    print(f"model {nparams/1e6:.1f}M params")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = torch.cuda.amp.GradScaler(enabled=(dev == "cuda"))
    t0 = time.time()
    model.train()
    for step in range(max_steps):
        lr_now = lr * (0.5 * (1 + math.cos(math.pi * step / max_steps)))   # cosine decay
        for g in opt.param_groups:
            g["lr"] = lr_now
        x, y = get_batch(data, cfg["block"], bs, dev)
        with torch.autocast(dev, dtype=torch.float16, enabled=(dev == "cuda")):
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        if step % log == 0 or step == max_steps - 1:
            dt = time.time() - t0
            print(f"  step {step:5}/{max_steps}  loss {loss.item():.3f}  lr {lr_now:.1e}  {dt:5.0f}s")
        if (time.time() - t0) / 60 > max_minutes:
            print(f"  hit time box at step {step}"); break
    torch.save({"model": model.state_dict(), "cfg": cfg, "stoi": stoi, "itos": itos}, CKPT)
    print(f"saved {CKPT.relative_to(LAB)}  (final loss {loss.item():.3f})")


# ── sample ───────────────────────────────────────────────────────────────────
def load_model(dev=None):
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(CKPT, map_location=dev)
    model = CharGPT(**ck["cfg"]).to(dev); model.load_state_dict(ck["model"]); model.eval()
    return model, ck["stoi"], ck["itos"], dev


@torch.no_grad()
def generate(model, stoi, itos, dev, label, temperature=0.8, top_k=40, max_new=520):
    eoa = stoi.get(EOA)
    ids = [stoi[c] for c in (SOL + label[:MAXLABEL] + SEP) if c in stoi]
    idx = torch.tensor([ids], device=dev)
    for _ in range(max_new):
        ctx = idx[:, -model.block:]
        logits, _ = model(ctx)
        logits = logits[:, -1, :] / max(temperature, 1e-5)
        if top_k:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("inf")
        probs = F.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, 1)
        if eoa is not None and nxt.item() == eoa:
            break
        idx = torch.cat([idx, nxt], 1)
    out = "".join(itos[i] for i in idx[0].tolist())
    return out.split(SEP, 1)[1] if SEP in out else out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--max-steps", type=int, default=2500)
    t.add_argument("--max-minutes", type=float, default=20.0)
    t.add_argument("--bs", type=int, default=24)
    t.add_argument("--limit", type=int, default=None)
    s = sub.add_parser("sample")
    s.add_argument("--label", required=True)
    s.add_argument("--temperature", type=float, default=0.8)
    a = ap.parse_args()
    if a.cmd == "train":
        train(max_steps=a.max_steps, max_minutes=a.max_minutes, bs=a.bs, limit=a.limit)
    else:
        model, stoi, itos, dev = load_model()
        print(generate(model, stoi, itos, dev, a.label, temperature=a.temperature))


if __name__ == "__main__":
    main()
