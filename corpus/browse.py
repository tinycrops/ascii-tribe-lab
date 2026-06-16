"""corpus/browse.py — observable window onto the labeled corpus.

Samples the flat depictions tier across all three sources and renders the
animation sequences (the amoeba state-sheet + a few subject clusters) so the
labels and the art can be eyeballed together. Self-contained HTML, no deps.

  python3 corpus/browse.py            # → corpus/index.html
"""
from __future__ import annotations
import json, random, html
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent
CORPUS = LAB / "corpus" / "ascii_corpus.jsonl"
SEQS = LAB / "corpus" / "sequences.jsonl"
MANIFEST = LAB / "corpus" / "manifest.json"
OUT = LAB / "corpus" / "index.html"

PER_SOURCE = 8           # depiction cards sampled per source
VAR_CLUSTERS = 6         # variation clusters to show
FRAMES_PER_CLUSTER = 6


def sample_depictions(seed=14):
    rng = random.Random(seed)
    pools = {}
    with CORPUS.open() as f:
        for line in f:
            r = json.loads(line)
            if 2 <= r["h"] <= 22 and 4 <= r["w"] <= 56 and r["density"] > 0.04:
                pools.setdefault(r["source"], []).append(r)
    out = []
    for src, pool in pools.items():
        out += rng.sample(pool, min(PER_SOURCE, len(pool)))
    rng.shuffle(out)
    return out


def card(art, title, sub, tag):
    return (f"<div class=card><div class=top><span class=tag>{html.escape(tag)}</span>"
            f"<b>{html.escape(title[:60])}</b></div>"
            f"<pre>{html.escape(art)}</pre>"
            f"<div class=sub>{html.escape(sub[:90])}</div></div>")


def main():
    man = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    deps = sample_depictions()
    seqs = [json.loads(l) for l in SEQS.open()] if SEQS.exists() else []
    amoeba = next((s for s in seqs if s["kind"] == "state-sheet"), None)
    variations = [s for s in seqs if s["kind"] == "variation"][:VAR_CLUSTERS]

    dep_cards = "".join(card(r["art"], r["label"], r["prompt"] or r["style"], r["source"])
                        for r in deps)

    # amoeba state-sheet: all frames inline as a labeled strip
    amo = ""
    if amoeba:
        cells = "".join(
            f"<div class=fcell><pre>{html.escape(fr['art']) or '·'}</pre>"
            f"<div class=flabel>{html.escape(fr['label'])}</div></div>"
            for fr in amoeba["frames"])
        amo = f"<div class=seqrow>{cells}</div>"

    var_html = ""
    for s in variations:
        cells = "".join(
            f"<div class=fcell><pre>{html.escape(fr['art'])}</pre></div>"
            for fr in s["frames"][:FRAMES_PER_CLUSTER])
        var_html += (f"<h3>{html.escape(s['subject'])} "
                     f"<span class=muted>· {s['n']} depictions</span></h3>"
                     f"<div class=seqrow>{cells}</div>")

    by = man.get("by_source", {})
    dl = man.get("distinct_labels", {})
    kpis = "".join(
        f"<div><b>{by.get(s,0):,}</b><span>{s} · {dl.get(s,0):,} labels</span></div>"
        for s in ("apehex", "mrzjy", "jdpressman") if s in by)

    page = f"""<!doctype html><html><head><meta charset=utf-8>
<title>labeled ascii corpus</title><style>
 body{{background:#0c0d10;color:#cdd2da;font:13px/1.5 ui-monospace,Menlo,monospace;margin:0;padding:30px;max-width:1180px}}
 h1{{font-size:19px;margin:0 0 4px}} h2{{font-size:14px;color:#8a90a0;margin:30px 0 10px;border-bottom:1px solid #23262e;padding-bottom:6px}}
 h3{{font-size:13px;margin:18px 0 6px;color:#cdd2da}} .muted{{color:#7d828c;font-weight:400}}
 .sub0{{color:#7d828c;margin-bottom:16px;max-width:760px;line-height:1.5}}
 .kpi{{display:flex;gap:18px;flex-wrap:wrap;margin:14px 0}}
 .kpi div{{background:#14161b;border:1px solid #23262e;border-radius:8px;padding:12px 16px}}
 .kpi b{{font-size:20px;color:#e6eaf0;display:block}} .kpi span{{color:#7d828c;font-size:11px}}
 .grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(270px,1fr));gap:12px}}
 .card{{background:#14161b;border:1px solid #23262e;border-radius:8px;padding:10px 12px;overflow:hidden}}
 .top{{display:flex;gap:8px;align-items:baseline;margin-bottom:6px}}
 .tag{{font-size:10px;background:#222631;color:#7fd0ff;padding:1px 6px;border-radius:8px;flex:none}}
 .card b{{font-size:12px;color:#e6eaf0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}}
 pre{{margin:0;background:#000;padding:6px 8px;border-radius:4px;color:#9fe6c0;font-size:10.5px;line-height:1.05;
      white-space:pre;overflow:auto;max-height:230px}}
 .sub{{color:#7d828c;font-size:11px;margin-top:5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
 .seqrow{{display:flex;gap:8px;overflow-x:auto;padding-bottom:8px}}
 .fcell{{flex:none;background:#14161b;border:1px solid #23262e;border-radius:6px;padding:6px}}
 .fcell pre{{max-height:170px}} .flabel{{color:#9aa0aa;font-size:10px;margin-top:4px;max-width:150px}}
</style></head><body>
<h1>labeled ASCII-art corpus</h1>
<div class=sub0>One unified, streamable dataset of (label → ASCII art) pairs, built from three sources so a
model can be trained to generate — and eventually animate — ASCII art. "A lot more than just amoeba":
<b>{man.get('total',0):,}</b> labeled depictions + {len(seqs)} animation-relevant sequences. Schema in
<code>corpus/ascii_corpus.jsonl</code>; build with <code>corpus/build_corpus.py</code>.</div>
<div class=kpi>{kpis}<div><b>{man.get('total',0):,}</b><span>total depictions</span></div></div>

<h2>depictions — sampled across sources</h2>
<div class=grid>{dep_cards}</div>

<h2>animation sequences — labeled states & shape-spaces of one subject</h2>
<div class=sub0>The seed: apehex's amoeba state-sheet — one subject, 25 deliberately labeled states (a true frame
sequence). Beyond it, every apehex subject with ≥4 depictions is a sampled shape-space the model can learn to
move through. These are the bridge from static labels to animation.</div>
<h3>amoeba <span class=muted>· state-sheet · 25 labeled states</span></h3>
{amo}
{var_html}
</body></html>"""
    OUT.write_text(page)
    print(f"wrote {OUT.relative_to(LAB)}  ({len(deps)} depiction cards, "
          f"{1+len(variations)} sequences shown)")


if __name__ == "__main__":
    main()
