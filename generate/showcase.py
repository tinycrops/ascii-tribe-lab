"""generate/showcase.py — look at what the model makes.

Two views of the trained char-GPT's raw output (no critic, no selection — this is
the model unfiltered, blobs and all):

  gallery    a grid of labels x samples at a couple temperatures
  flipbook   per label, N samples played as animation frames in the browser
             (independent variations on one label = a self-animating ascii morph,
             the seed of the project's "embody + animate itself" goal)

Runs on CPU by default (set --device cuda to use the GPU) so it never contends
with a training/critic job for the 6 GB card. Generation only needs the tiny char
model, so CPU is fine.

  python3 generate/showcase.py                       # default labels -> showcase.html
  python3 generate/showcase.py --ckpt ckpt_rft.pt    # the RFT-tuned model
"""
from __future__ import annotations
import argparse, html, json, sys, time
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB / "generate"))
import charlm

OUT = LAB / "generate" / "showcase.html"

# labels chosen to span the corpus: creatures, objects, symbols, scenes.
GALLERY_LABELS = ["a cat", "a dog", "a dragon", "a fish", "a bird", "a snake",
                  "a sword", "a heart", "a star", "a skull", "a tree", "a flower",
                  "a house", "a boat", "a face", "a robot"]
# labels to animate (more samples each, played as frames)
FLIP_LABELS = ["a dragon", "a cat", "a heart", "a tree", "a skull", "a fish"]


def gen(model, stoi, itos, dev, label, temperature):
    return charlm.generate(model, stoi, itos, dev, label,
                           temperature=temperature, max_new=420)


def build(ckpt_name, device):
    charlm.CKPT = LAB / "generate" / ckpt_name
    model, stoi, itos, dev = charlm.load_model(dev=device)
    print(f"loaded {ckpt_name} on {dev}")

    t0 = time.time()
    # gallery: 3 samples per label, sweeping temperature
    temps = [0.7, 0.9, 1.05]
    gallery = []
    for lab in GALLERY_LABELS:
        cells = [gen(model, stoi, itos, dev, lab, t) for t in temps]
        gallery.append((lab, list(zip(temps, cells))))
        print(f"  gallery {lab:12} ({time.time()-t0:.0f}s)")

    # flipbook: many samples per label = animation frames
    flips = []
    for lab in FLIP_LABELS:
        frames = [gen(model, stoi, itos, dev, lab, 0.95) for _ in range(10)]
        frames = [f for f in frames if f.strip()] or frames
        flips.append((lab, frames))
        print(f"  flipbook {lab:12} {len(frames)} frames ({time.time()-t0:.0f}s)")

    write_html(ckpt_name, gallery, flips)
    print(f"wrote {OUT.relative_to(LAB)}")


def write_html(ckpt_name, gallery, flips):
    gcards = ""
    for lab, cells in gallery:
        panes = "".join(
            f"<div class=pane><div class=t>t={t}</div><pre>{html.escape(art[:900])}</pre></div>"
            for t, art in cells)
        gcards += f"<div class=gcard><div class=lbl>{html.escape(lab)}</div><div class=panes>{panes}</div></div>"

    flip_js = {lab: [f[:900] for f in frames] for lab, frames in flips}
    flip_tabs = "".join(
        f"<button class=tab onclick=\"pick('{html.escape(lab)}')\">{html.escape(lab)}</button>"
        for lab, _ in flips)
    first = flips[0][0] if flips else ""

    page = f"""<!doctype html><html><head><meta charset=utf-8><title>ascii showcase</title><style>
 body{{background:#0c0d10;color:#cdd2da;font:13px/1.4 ui-monospace,Menlo,monospace;margin:0;padding:28px;max-width:1180px}}
 h1{{font-size:19px;margin:0 0 4px}} h2{{font-size:14px;color:#8a90a0;margin:30px 0 12px}}
 .sub{{color:#7d828c;margin-bottom:16px;max-width:840px;line-height:1.55}}
 pre{{margin:0;background:#000;padding:7px;border-radius:4px;color:#9fe6c0;font-size:10px;line-height:1.05;white-space:pre;overflow:auto}}
 .gcard{{background:#14161b;border:1px solid #23262e;border-radius:9px;padding:11px;margin:0 0 12px}}
 .lbl{{color:#7fd0ff;font-weight:700;margin-bottom:8px}}
 .panes{{display:flex;gap:9px;flex-wrap:wrap}} .pane{{flex:1;min-width:200px}}
 .t{{color:#7d828c;font-size:10px;margin-bottom:3px}}
 /* flipbook */
 .stage{{background:#000;border:1px solid #23262e;border-radius:10px;padding:16px;min-height:230px}}
 .stage pre{{font-size:13px;line-height:1.08;color:#7dffb0}}
 .tabs{{display:flex;gap:7px;flex-wrap:wrap;margin:10px 0}}
 .tab{{background:#14161b;border:1px solid #2a2e38;color:#cdd2da;border-radius:7px;padding:6px 11px;cursor:pointer;font:inherit}}
 .tab:hover{{border-color:#3ddc84;color:#fff}}
 .ctl{{display:flex;align-items:center;gap:14px;margin:10px 0;color:#7d828c}}
 .ctl button{{background:#1b3a2a;border:1px solid #2a6b48;color:#9fe6c0;border-radius:7px;padding:6px 14px;cursor:pointer;font:inherit}}
 .frame-n{{color:#7fd0ff}}
</style></head><body>
<h1>ASCII showcase — raw output of the label→art char-GPT</h1>
<div class=sub>Unfiltered samples from the tiny conditional model (no critic, no best-of-n selection — this is
what it actually draws). It is small and briefly trained, so output is loose and glyph-blobby; that texture
is itself a usable aesthetic. Below: a <b>gallery</b> across labels and temperatures, then a <b>flipbook</b> that
plays independent samples of one label as animation frames — a self-morphing ascii creature, the first
twitch of the "embody + animate itself" goal. Source ckpt: <code>{html.escape(ckpt_name)}</code>.</div>

<h2>flipbook — variations on a label, played as frames</h2>
<div class=tabs>{flip_tabs}</div>
<div class=ctl>
  <button onclick="toggle()" id=pp>⏸ pause</button>
  <span>frame <span class=frame-n id=fn>1</span></span>
  <label>speed <input type=range id=spd min=120 max=1200 value=420 step=60></label>
  <span id=cur></span>
</div>
<div class=stage><pre id=anim></pre></div>

<h2>gallery — labels × temperature</h2>
{gcards}

<script>
const FLIP = {json.dumps(flip_js)};
let cur = {json.dumps(first)}, fi = 0, playing = true, timer = null, delay = 420;
function draw() {{
  const frames = FLIP[cur] || [""];
  fi = fi % frames.length;
  document.getElementById('anim').textContent = frames[fi];
  document.getElementById('fn').textContent = (fi+1) + " / " + frames.length;
  document.getElementById('cur').textContent = cur;
}}
function tick() {{ if (!playing) return; fi++; draw(); }}
function loop() {{ clearInterval(timer); timer = setInterval(tick, delay); }}
function pick(l) {{ cur = l; fi = 0; draw(); }}
function toggle() {{ playing = !playing; document.getElementById('pp').textContent = playing ? '⏸ pause' : '▶ play'; }}
document.getElementById('spd').addEventListener('input', e => {{ delay = +e.target.value; loop(); }});
draw(); loop();
</script>
</body></html>"""
    OUT.write_text(page)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt.pt", help="checkpoint filename in generate/")
    ap.add_argument("--device", default="cpu", help="cpu (default, no GPU contention) or cuda")
    a = ap.parse_args()
    build(a.ckpt, a.device)


if __name__ == "__main__":
    main()
