"""generate/coherence.py — platonic coherence of ASCII art via Gemini Embedding 2.

The MiniLM critic reads ASCII *as text* — a weak direction (the amoeba lesson).
Gemini Embedding 2 is multimodal: render the ASCII to an image and embed the
PIXELS, the same strong perceiver the recognition ladder used. Coherence is then
an image-to-image margin:

  coherence(art, label) = cos_gemini(img(art), img(real art for label))
                        − cos_gemini(img(art), img(real art for a control label))

High = the drawing looks like real art of its concept to a web-scale visual model;
a blob scores low because it doesn't look like anything. This is the anti-blobby
SCORE — the signal a PufferLib search would later climb. We validate it ranks
  real art  >  generator sample  >  random blob.

Gemini vectors are cached under traces/gemini/coherence/ (keyed by content hash)
so re-runs cost no API calls.

  python3 generate/coherence.py
"""
from __future__ import annotations
import hashlib, io, json, os, sys
from pathlib import Path
import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB / "generate"))
import charlm, critic
from PIL import Image, ImageDraw, ImageFont

CACHE = LAB / "traces" / "gemini" / "coherence"
REPORT = LAB / "generate" / "coherence_report.html"
SCORES = LAB / "generate" / "coherence_scores.json"
MODEL = "gemini-embedding-2-preview"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
LABELS = ["a cat", "a heart", "a tree", "a fish"]

# Quota fallback: try GEMINI_API_KEY, then _2, _3 — rotate on 429/RESOURCE_EXHAUSTED.
def _keys():
    ks = [os.environ.get(n) for n in ("GEMINI_API_KEY", "GEMINI_API_KEY_2", "GEMINI_API_KEY_3")]
    return [k for k in ks if k]

_clients = None
_ki = 0
def client():
    global _clients
    if _clients is None:
        from google import genai
        keys = _keys()
        if not keys:
            raise RuntimeError("no GEMINI_API_KEY[_2/_3] in env")
        _clients = [genai.Client(api_key=k) for k in keys]
    return _clients[_ki]

def _is_quota(e) -> bool:
    s = f"{type(e).__name__} {e}".lower()
    return "429" in s or "resource_exhausted" in s or "quota" in s or "exhausted" in s


def render_png(art: str, cell_w=8, cell_h=14, pad=8) -> bytes:
    lines = art.split("\n") or [""]
    w = max((len(l) for l in lines), default=1) * cell_w + 2 * pad
    h = len(lines) * cell_h + 2 * pad
    img = Image.new("RGB", (max(w, 16), max(h, 16)), "black")
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype(FONT, 12)
    except Exception:
        font = ImageFont.load_default()
    for i, line in enumerate(lines):
        d.text((pad, pad + i * cell_h), line, fill="#d7ffd0", font=font)
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return buf.getvalue()


def embed_cached(contents, key: str) -> np.ndarray:
    """The ONE Gemini Embedding 2 call site: read-through content-hash cache +
    key rotation on quota. `contents` is a genai contents list (text strings or
    image Parts); `key` is the cache filename stem (MUST be unique per payload).
    Every vector is stored — re-runs never re-bill (user mandate)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    fp = CACHE / f"{key}.npy"
    if fp.exists():
        return np.load(fp)
    global _ki
    last = None
    for _ in range(len(_keys()) or 1):
        try:
            r = client().models.embed_content(model=MODEL, contents=contents)
            break
        except Exception as e:
            if _is_quota(e) and _ki < len(_keys()) - 1:
                _ki += 1
                print(f"  [gemini] quota on key #{_ki}; switching to GEMINI_API_KEY"
                      f"{'' if _ki == 0 else '_%d' % (_ki + 1)}")
                last = e; continue
            raise
    else:
        raise last
    v = np.asarray(r.embeddings[0].values, dtype=np.float32)
    v = v / (np.linalg.norm(v) + 1e-9)
    np.save(fp, v)
    return v


def gembed(art: str) -> np.ndarray:
    """Gemini-embed the rendered ASCII image; cached by content hash."""
    from google.genai import types
    key = hashlib.sha1(art.encode("utf-8", "replace")).hexdigest()[:16]
    return embed_cached(
        [types.Part.from_bytes(data=render_png(art), mime_type="image/png")], key)


def _cos(a, b):
    return float(a @ b)


def random_blob(rows: int, cols: int, seed: int = 0) -> str:
    rng = np.random.default_rng(seed)
    ramp = " .:-=+*#%@"
    grid = [[ramp[int(rng.integers(len(ramp)))] if rng.random() < 0.4 else " "
             for _ in range(cols)] for _ in range(rows)]
    return "\n".join("".join(r) for r in grid)


def _unit(v):
    return v / (np.linalg.norm(v) + 1e-9)


def build_scorer(labels=LABELS, proto_k=3):
    """A reusable Gemini coherence scorer. A label's prototype is the MEAN Gemini
    image-embedding of k real drawings; the control is the mean of all OTHER
    labels' prototypes. Returns (coh, proto, control, holdout, labels) where
    holdout[label] is a real drawing held OUT of the prototype, and
    coh(art, label) = cos(g(art), proto) − cos(g(art), control)."""
    rb = critic.RetrievalBaseline()
    proto, holdout = {}, {}
    for label in labels:
        ex = rb.exemplars(label, k=proto_k + 1)
        if len(ex) < 2:
            continue
        proto[label] = _unit(np.mean([gembed(e["art"]) for e in ex[:proto_k]], axis=0))
        holdout[label] = ex[-1]["art"]
    labels = [l for l in labels if l in proto]
    control = {l: _unit(np.mean([proto[o] for o in labels if o != l], axis=0)) for l in labels}

    def coh(art, label):
        v = gembed(art)
        return _cos(v, proto[label]) - _cos(v, control[label])

    return coh, proto, control, holdout, labels


def run(labels=LABELS, proto_k=3):
    coh, proto, control, holdout, labels = build_scorer(labels, proto_k)
    model, stoi, itos, dev = charlm.load_model()
    out = {}
    for i, label in enumerate(labels):
        real = holdout[label]
        gen = charlm.generate(model, stoi, itos, dev, label, temperature=0.9, max_new=420)
        rows = max((len(real.split("\n"))), 6)
        cols = max((len(l) for l in real.split("\n")), default=20)
        blob = random_blob(rows, max(cols, 20), seed=i)
        out[label] = {
            "control": "mean of other concepts",
            "real": {"art": real, "coherence": coh(real, label)},
            "generator": {"art": gen, "coherence": coh(gen, label)},
            "blob": {"art": blob, "coherence": coh(blob, label)},
        }
        print(f"  {label:9}  real {out[label]['real']['coherence']:+.3f}  "
              f"generator {out[label]['generator']['coherence']:+.3f}  "
              f"blob {out[label]['blob']['coherence']:+.3f}")
    return out


def verdict(out):
    rr = np.mean([d["real"]["coherence"] for d in out.values()])
    gg = np.mean([d["generator"]["coherence"] for d in out.values()])
    bb = np.mean([d["blob"]["coherence"] for d in out.values()])
    return {"mean_real": float(rr), "mean_generator": float(gg), "mean_blob": float(bb),
            "real_separates": bool(rr > max(gg, bb) and rr > 0),   # the signal is usable as a reward
            "generator_below_blob": bool(gg < bb),                 # the generator is blobbier than noise
            "ranks_real_gt_gen_gt_blob": bool(rr > gg > bb)}


def build_html(out, v):
    import html as H
    def block(d, name):
        return (f"<div class=cond><div class=ch>{name} · <b>{d['coherence']:+.3f}</b></div>"
                f"<pre>{H.escape(d['art'][:700])}</pre></div>")
    cards = ""
    for label, d in out.items():
        cards += (f"<div class=card><div class=lab>{H.escape(label)} "
                  f"<span class=ctrl>(control: {H.escape(d['control'])})</span></div>"
                  f"<div class=conds>{block(d['real'],'real art')}"
                  f"{block(d['generator'],'generator')}{block(d['blob'],'random blob')}</div></div>")
    ok = v["real_separates"]
    page = f"""<!doctype html><html><head><meta charset=utf-8><title>platonic coherence</title><style>
 body{{background:#0c0d10;color:#cdd2da;font:13px/1.5 ui-monospace,Menlo,monospace;margin:0;padding:28px;max-width:1100px}}
 h1{{font-size:18px;margin:0 0 4px}} .sub{{color:#7d828c;max-width:840px;margin-bottom:16px;line-height:1.55}}
 .verdict{{padding:11px 14px;border-radius:8px;margin-bottom:18px;font-weight:600;
           background:{'#13301f' if ok else '#301717'};border:1px solid {'#2a6b48' if ok else '#6b2a2a'};
           color:{'#5fd39a' if ok else '#ef8a8a'}}}
 .card{{background:#14161b;border:1px solid #23262e;border-radius:9px;padding:12px 14px;margin:0 0 14px}}
 .lab{{color:#7fd0ff;font-weight:700;margin-bottom:8px}} .ctrl{{color:#7d828c;font-weight:400;font-size:11px}}
 .conds{{display:flex;gap:10px;flex-wrap:wrap}} .cond{{flex:1;min-width:230px}}
 .ch{{color:#9aa0aa;font-size:11px;margin-bottom:4px}} .ch b{{color:#e6eaf0}}
 pre{{margin:0;background:#000;padding:7px;border-radius:4px;color:#9fe6c0;font-size:9px;line-height:1.05;white-space:pre;overflow:auto;max-height:200px}}
 code{{color:#f5c451}}
</style></head><body>
<h1>platonic coherence — Gemini Embedding 2 scores the pixels</h1>
<div class=sub>Each candidate ASCII is rendered to an image and embedded with <code>{MODEL}</code>; coherence =
image-to-image margin to a real drawing of the concept minus a control concept. This is the anti-blobby
score a search would climb. Validation target: <b>real art &gt; generator &gt; random blob</b>.</div>
<div class=verdict>{'✓' if ok else '✗'} real art {v['mean_real']:+.3f} separates above generator {v['mean_generator']:+.3f}
 and blob {v['mean_blob']:+.3f} — {'coherence is a usable reward' if ok else 'signal too weak'}.
 {'⚠ the generator scores BELOW random noise: measurably blobby.' if v['generator_below_blob'] else ''}</div>
{cards}
</body></html>"""
    REPORT.write_text(page)


def main():
    print(f"platonic coherence via {MODEL} (cached in traces/gemini/coherence/):")
    out = run()
    if not out:
        print("no labels scored"); return
    v = verdict(out)
    SCORES.write_text(json.dumps({"verdict": v,
        "coherence": {k: {c: out[k][c]["coherence"] for c in ("real", "generator", "blob")} for k in out}}, indent=2))
    build_html(out, v)
    print(f"\nverdict: real {v['mean_real']:+.3f} | gen {v['mean_generator']:+.3f} | blob {v['mean_blob']:+.3f}"
          f"  → real {'SEPARATES (usable reward)' if v['real_separates'] else 'does not separate'}"
          f"{'; generator below blob (measurably blobby)' if v['generator_below_blob'] else ''}")
    print(f"wrote {REPORT.relative_to(LAB)} + {SCORES.relative_to(LAB)}")


if __name__ == "__main__":
    main()
