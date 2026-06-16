"""generate/grid_data.py — the 2D grid substrate for the canvas generator.

Step 1 of the Canvas generator (VQ → masked transformer). Everything downstream
needs ASCII as a fixed-size 2D tensor of glyph indices, not a flattened stream:

  vocab   — the ~40 glyphs that cover ~99.5% of the corpus (+ UNK). Space is a
            real glyph (background); padding uses it too.
  to_grid — center an art onto a GH×GW canvas (pad with space, center-crop if big)
            and map glyphs to indices.
  from_grid — back to text (trailing blank rows/cols trimmed).

GH×GW = 32×64 is divisible by 8 (clean for an 8× conv-VQ downsample → 4×8 codes)
and covers corpus height p95 (24) and width p80 (50). Built once → grid_vocab.json.

  HF_HUB_OFFLINE=1 python3 generate/grid_data.py        # build vocab + stats
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB / "world"))
from canvas import Canvas

CORPUS = LAB / "corpus" / "ascii_corpus.jsonl"
VOCAB_FP = LAB / "generate" / "grid_vocab.json"
GH, GW = 32, 80          # /8 → 4×10 code grid; covers corpus height p95(24), width p95(80)
SPACE = " "
UNK = "\x00"             # out-of-vocab glyph sentinel


def build_vocab(coverage=1.0, cap=256):
    freq = {}
    for line in CORPUS.open():
        art = json.loads(line).get("art", "")
        for ch in art:
            if ch != "\n":
                freq[ch] = freq.get(ch, 0) + 1
    tot = sum(freq.values())
    order = sorted(freq, key=lambda c: -freq[c])
    keep, cum = [], 0
    for c in order:
        keep.append(c); cum += freq[c]
        if cum / tot >= coverage or len(keep) >= cap:
            break
    if SPACE not in keep:
        keep = [SPACE] + keep
    glyphs = [UNK] + keep                       # index 0 = UNK
    stoi = {c: i for i, c in enumerate(glyphs)}
    VOCAB_FP.write_text(json.dumps({"glyphs": glyphs, "GH": GH, "GW": GW,
                                    "coverage": cum / tot}, ensure_ascii=False))
    return glyphs, stoi, cum / tot


def load_vocab():
    d = json.loads(VOCAB_FP.read_text())
    glyphs = d["glyphs"]
    return glyphs, {c: i for i, c in enumerate(glyphs)}, d["GH"], d["GW"]


def to_grid(art: str, stoi: dict, gh=GH, gw=GW) -> np.ndarray:
    """Center an ASCII drawing on a gh×gw canvas of glyph indices (space-padded,
    center-cropped if larger)."""
    rows = Canvas.from_text(art).rows
    h, w = len(rows), (len(rows[0]) if rows else 0)
    sp = stoi[SPACE]
    g = np.full((gh, gw), sp, dtype=np.int64)
    r0 = max((h - gh) // 2, 0); c0 = max((w - gw) // 2, 0)        # crop source if big
    dr = max((gh - h) // 2, 0); dc = max((gw - w) // 2, 0)        # offset on canvas
    for r in range(min(h, gh)):
        line = rows[r0 + r]
        for c in range(min(w, gw)):
            ch = line[c0 + c]
            g[dr + r, dc + c] = stoi.get(ch, 0)
    return g


def from_grid(g: np.ndarray, glyphs: list) -> str:
    import engine as E
    lines = ["".join(glyphs[i] if glyphs[i] != UNK else "?" for i in row) for row in g]
    return "\n".join(E._trim(lines))                # full bounding-box trim (rows+cols)


def canon(text: str) -> str:
    """Bounding-box-trimmed canonical form, for position-invariant comparison."""
    import engine as E
    return "\n".join(E._trim(Canvas.from_text(text).rows))


def _fits(art, gh=GH, gw=GW):
    rows = Canvas.from_text(art).rows
    return len(rows) <= gh and (len(rows[0]) if rows else 0) <= gw


def trim_text(t: str) -> str:
    lines = t.split("\n")
    while lines and lines[0].strip() == "": lines.pop(0)
    while lines and lines[-1].strip() == "": lines.pop()
    return "\n".join(l.rstrip() for l in lines)


def main():
    glyphs, stoi, cov = build_vocab()
    print(f"vocab: {len(glyphs)} glyphs (UNK + {len(glyphs)-1}) covering {cov*100:.2f}% · grid {GH}x{GW}")
    print("glyphs:", "".join(g for g in glyphs if g not in (UNK,)).replace(" ", "·"))
    # stats + roundtrip fidelity over a sample
    arts, fits, exact = [], 0, 0
    for k, line in enumerate(CORPUS.open()):
        if k >= 4000: break
        art = json.loads(line).get("art", "")
        if not art.strip(): continue
        arts.append(art)
        if _fits(art):
            fits += 1
            if from_grid(to_grid(art, stoi), glyphs) == canon(art):       # exact, UNK-free, position-invariant
                exact += 1
    print(f"sample {len(arts)}: {fits/len(arts)*100:.0f}% fit in {GH}x{GW}, "
          f"{exact/max(fits,1)*100:.0f}% exact roundtrip (of those that fit)")
    # show one animal gridded
    sys.path.insert(0, str(LAB / "world")); import objects
    cat = objects.load("a cat").to_text()
    g = to_grid(cat, stoi)
    print(f"\n'a cat' → grid {g.shape} → back:")
    print(from_grid(g, glyphs))
    print(f"\nwrote {VOCAB_FP.relative_to(LAB)}")


if __name__ == "__main__":
    main()
