"""corpus/build_corpus.py — one labeled ASCII-art corpus from three datasets.

Goal: "make ascii art and corresponding labels for a lot more than just amoeba",
so a model can be trained to generate (and eventually animate) ASCII art. The
labels already exist — they are just scattered across three incompatible schemas.
This unifies them into one streamable JSONL with a consistent record:

  {id, source, art, label, prompt, style, w, h, density, charset, n_glyphs}

Sources (see ../CLAUDE.md and the dataset READMEs for provenance):
  apehex      5,293  human-drawn asciiart.eu; 435 subject tags + optional caption.
  mrzjy     138,941  instruction pairs: NL prompt → ASCII art (the bulk signal).
  jdpressman  5,894  ASCII converted from diffusion images; subject+style+prompt.

  python3 corpus/build_corpus.py --sources apehex jdpressman   # fast, file-based
  python3 corpus/build_corpus.py --sources mrzjy --limit 5000  # sample the big one
  python3 corpus/build_corpus.py                               # all of everything
"""
from __future__ import annotations
import argparse, json, sys, os, glob, re
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent
DATA = Path("/media/ath/video/ascii-datasets")
sys.path.insert(0, str(LAB))
import transforms as T

OUT = LAB / "corpus" / "ascii_corpus.jsonl"
MANIFEST = LAB / "corpus" / "manifest.json"


def metrics(art: str) -> dict:
    lines = art.split("\n")
    w = max((len(l) for l in lines), default=0)
    h = len(lines)
    glyphs = [c for c in art if c not in " \n"]
    charset = sorted(set(glyphs))
    return {"w": w, "h": h, "n_glyphs": len(glyphs),
            "charset": "".join(charset), "charset_size": len(charset),
            "density": round(T.density(art), 3) if art.strip() else 0.0}


def rec(source, _id, art, label, prompt="", style=""):
    art = art.rstrip("\n")
    r = {"id": f"{source}:{_id}", "source": source, "art": art,
         "label": label, "prompt": prompt, "style": style}
    r.update(metrics(art))
    return r


# ── normalizers (one per source) ─────────────────────────────────────────────
def from_apehex(limit=None):
    import pandas as pd
    n = 0
    for fp in sorted(glob.glob(str(DATA / "apehex-ascii-art/asciiart/train/*.parquet"))):
        cat = Path(fp).stem
        df = pd.read_parquet(fp)
        for i, row in df.iterrows():
            tags = [t.strip() for t in str(row["labels"]).split(",") if t.strip()]
            subject = tags[1] if len(tags) > 1 else (tags[0] if tags else cat)
            yield rec("apehex", f"{cat}/{i}", str(row["content"]),
                      label=subject, prompt=str(row["caption"]).strip(),
                      style=tags[0] if tags else cat)
            n += 1
            if limit and n >= limit:
                return


def from_jdpressman(limit=None):
    n = 0
    for split in ("train", "val"):
        fp = DATA / "jdpressman-retro-ascii-art-v1" / f"{split}.json"
        if not fp.exists():
            continue
        for i, row in enumerate(json.loads(fp.read_text())):
            art = row.get("art_i2a") or row.get("art_aic") or ""
            yield rec("jdpressman", f"{split}/{i}", art,
                      label=row.get("subject", ""), prompt=row.get("prompt", ""),
                      style=row.get("style", ""))
            n += 1
            if limit and n >= limit:
                return


_FENCE = re.compile(r"```[a-zA-Z]*\n?(.*?)```", re.S)


def from_mrzjy(limit=None):
    from datasets import load_from_disk
    ds = load_from_disk(str(DATA / "mrzjy-ascii-art-generation-140k"))["train"]
    for i, row in enumerate(ds):
        conv = row["conversations"]
        prompt = next((c["content"] for c in conv if c["role"] == "user"), "")
        ans = next((c["content"] for c in conv if c["role"] == "assistant"), "")
        m = _FENCE.search(ans)
        art = m.group(1) if m else ans
        # the subject label is the NL prompt's core; keep prompt, derive a short label
        label = re.sub(r"^(draw|create|make|generate)\s+", "", prompt.strip(), flags=re.I)
        label = re.sub(r"\s+in ascii art.*$", "", label, flags=re.I).strip()
        yield rec("mrzjy", i, art, label=label, prompt=prompt.strip())
        if limit and i + 1 >= limit:
            return


SOURCES = {"apehex": from_apehex, "jdpressman": from_jdpressman, "mrzjy": from_mrzjy}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", default=list(SOURCES), choices=list(SOURCES))
    ap.add_argument("--limit", type=int, default=None, help="cap rows PER source")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)

    counts, labels = {}, {}
    with a.out.open("w") as f:
        for src in a.sources:
            c = 0
            for r in SOURCES[src](limit=a.limit):
                if not r["art"].strip():
                    continue                      # skip empty (e.g. invisible amoeba) here
                f.write(json.dumps(r) + "\n")
                c += 1
                labels.setdefault(src, {})
                labels[src][r["label"]] = labels[src].get(r["label"], 0) + 1
            counts[src] = c
            print(f"  {src:11} {c:>7} records")
    man = {"total": sum(counts.values()), "by_source": counts,
           "distinct_labels": {s: len(labels.get(s, {})) for s in a.sources},
           "out": str(a.out.relative_to(LAB))}
    MANIFEST.write_text(json.dumps(man, indent=2))
    print(f"total {man['total']} records → {a.out.relative_to(LAB)}")
    print(f"distinct labels: {man['distinct_labels']}")


if __name__ == "__main__":
    main()
