"""corpus/retrieve_demo.py — observable proof the index retrieves art by label.

Runs a set of natural-language queries against the embedding index and renders
the top ASCII-art hits, so "conditioned on / retrieved by label" is something you
can see. Each query is exactly the kind of conditioning signal a generator would
get.

  python3 corpus/retrieve_demo.py                       # → corpus/retrieval.html
  python3 corpus/retrieve_demo.py --queries "a wizard" "a skull"
"""
from __future__ import annotations
import argparse, json, html, sys
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB / "corpus"))
import embed_index as E
CORPUS = LAB / "corpus" / "ascii_corpus.jsonl"
OUT = LAB / "corpus" / "retrieval.html"

DEFAULT_QUERIES = [
    "a cat", "a dragon", "a human skull", "a sailing ship", "a heart",
    "a christmas tree", "a guitar", "a smiling face", "a fish", "a castle",
    "a dog", "a flower", "a sword", "a bird in flight",
]
K = 5


def fetch_art(ids: set[str]) -> dict:
    """One streaming pass over the corpus to pull art for the needed ids."""
    want, got = set(ids), {}
    with CORPUS.open() as f:
        for line in f:
            if not want:
                break
            r = json.loads(line)
            if r["id"] in want:
                got[r["id"]] = r["art"]
                want.discard(r["id"])
    return got


def run(queries, k=K, field="key"):
    results = {q: E.search(q, k=k, field=field) for q in queries}
    need = {r["id"] for rs in results.values() for r in rs}
    art = fetch_art(need)
    return results, art


def build_html(results, art, out: Path, field: str):
    blocks = []
    for q, rs in results.items():
        cells = ""
        for r in rs:
            a = html.escape(art.get(r["id"], "")[:1400])
            cells += (f"<div class=hit><div class=meta><span class=score>{r['score']:.2f}</span>"
                      f"<span class=tag>{html.escape(r['source'])}</span>"
                      f"<b>{html.escape(r['label'][:40])}</b></div>"
                      f"<pre>{a or '·'}</pre></div>")
        blocks.append(f"<h2>“{html.escape(q)}”</h2><div class=row>{cells}</div>")
    info = json.loads((LAB / 'corpus' / 'index' / 'info.json').read_text())
    page = f"""<!doctype html><html><head><meta charset=utf-8>
<title>retrieve ascii by label</title><style>
 body{{background:#0c0d10;color:#cdd2da;font:13px/1.5 ui-monospace,Menlo,monospace;margin:0;padding:30px;max-width:1280px}}
 h1{{font-size:19px;margin:0 0 4px}} h2{{font-size:14px;color:#9fe6c0;margin:26px 0 8px}}
 .sub{{color:#7d828c;margin-bottom:14px;max-width:780px;line-height:1.5}}
 .row{{display:flex;gap:10px;overflow-x:auto;padding-bottom:8px}}
 .hit{{flex:none;width:230px;background:#14161b;border:1px solid #23262e;border-radius:8px;padding:8px}}
 .meta{{display:flex;gap:6px;align-items:baseline;margin-bottom:5px}}
 .score{{color:#7fd0ff;font-weight:700;font-size:11px}} .tag{{font-size:9px;background:#222631;color:#8a90a0;padding:1px 5px;border-radius:7px}}
 .meta b{{font-size:11px;color:#e6eaf0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
 pre{{margin:0;background:#000;padding:6px;border-radius:4px;color:#9fe6c0;font-size:9.5px;line-height:1.05;
      white-space:pre;overflow:auto;max-height:240px}}
</style></head><body>
<h1>retrieve ASCII art by label</h1>
<div class=sub>Each query is a natural-language label embedded into the same space as the corpus
({info['n']:,} records, {info['model'].split('/')[-1]}, field=<b>{field}</b>). The nearest art is what a
generator would receive as a conditioning example for that label — proof the {info['n']:,}-record corpus is
addressable by meaning, not just stored.</div>
{''.join(blocks)}
</body></html>"""
    out.write_text(page)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", nargs="+", default=DEFAULT_QUERIES)
    ap.add_argument("--field", default="key", choices=["key", "art"])
    ap.add_argument("-k", type=int, default=K)
    a = ap.parse_args()
    results, art = run(a.queries, k=a.k, field=a.field)
    build_html(results, art, OUT, a.field)
    hit1 = sum(1 for rs in results.values() if rs)
    print(f"wrote {OUT.relative_to(LAB)}  ({len(a.queries)} queries, {hit1} with hits)")
    for q, rs in results.items():
        top = rs[0] if rs else None
        print(f"  {q:26} → {top['label'][:30] if top else '—':30} ({top['score']:.2f})" if top else f"  {q} → none")


if __name__ == "__main__":
    main()
