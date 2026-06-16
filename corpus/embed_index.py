"""corpus/embed_index.py — a retrieval/conditioning index over the labeled corpus.

Embeds every corpus record into a shared text space so generation can be
*conditioned on* and *retrieved by* label. Two fields per record, both embedded
by the same model into the same space (so a text query reaches both):

  key  = "{label}. {prompt}"   — the semantic label, the retrieval handle
  art  = the raw ASCII         — the drawing itself (as text)

Backend: sentence-transformers/all-MiniLM-L6-v2 (384-d), loaded directly via
transformers (mean-pool + L2-normalize), on GPU. Local, free, fast — the whole
150k corpus embeds in a few minutes, which a Gemini-API index could not.

Index layout (corpus/index/):
  info.json            model, dim, n, fields
  ids.json             record ids in row order
  meta.jsonl           {id, source, label, prompt, w, h} per row (for display)
  emb_key.f16.npy      (N, 384) float16, L2-normalized
  emb_art.f16.npy      (N, 384) float16, L2-normalized

  python3 corpus/embed_index.py                      # build full index
  python3 corpus/embed_index.py --limit 3000         # quick subset
  python3 corpus/embed_index.py --query "a dragon"   # search after building
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

LAB = Path(__file__).resolve().parent.parent
CORPUS = LAB / "corpus" / "ascii_corpus.jsonl"
IDX = LAB / "corpus" / "index"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MAXTOK = 256

_M = {}


def _model():
    if not _M:
        import torch
        from transformers import AutoTokenizer, AutoModel
        tok = AutoTokenizer.from_pretrained(MODEL)
        mdl = AutoModel.from_pretrained(MODEL)
        mdl.eval()
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        mdl.to(dev)
        _M.update(tok=tok, mdl=mdl, dev=dev, torch=torch)
    return _M


def embed(texts: list[str], batch=256) -> np.ndarray:
    """Mean-pooled, L2-normalized MiniLM embeddings (float32 array)."""
    m = _model(); torch = m["torch"]
    out = []
    for i in range(0, len(texts), batch):
        chunk = [t if t.strip() else " " for t in texts[i:i + batch]]
        enc = m["tok"](chunk, padding=True, truncation=True, max_length=MAXTOK,
                       return_tensors="pt").to(m["dev"])
        with torch.no_grad():
            with torch.autocast(m["dev"], dtype=torch.float16, enabled=(m["dev"] == "cuda")):
                hs = m["mdl"](**enc).last_hidden_state          # (B,T,H)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            vec = (hs.float() * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            vec = torch.nn.functional.normalize(vec, dim=1)
        out.append(vec.cpu().numpy().astype("float32"))
    return np.concatenate(out, 0) if out else np.zeros((0, 384), "float32")


# ── build ────────────────────────────────────────────────────────────────────
def build(limit=None):
    IDX.mkdir(parents=True, exist_ok=True)
    ids, keys, arts, meta = [], [], [], []
    with CORPUS.open() as f:
        for n, line in enumerate(f):
            if limit and n >= limit:
                break
            r = json.loads(line)
            ids.append(r["id"])
            keys.append(f"{r['label']}. {r['prompt']}".strip(". ").strip() or r["label"] or "?")
            arts.append(r["art"])
            meta.append({"id": r["id"], "source": r["source"], "label": r["label"],
                         "prompt": r["prompt"][:120], "w": r["w"], "h": r["h"]})
    print(f"embedding {len(ids)} records × 2 fields with {MODEL} ...")
    ek = embed(keys); print(f"  keys done {ek.shape}")
    ea = embed(arts); print(f"  art  done {ea.shape}")
    np.save(IDX / "emb_key.f16.npy", ek.astype("float16"))
    np.save(IDX / "emb_art.f16.npy", ea.astype("float16"))
    (IDX / "ids.json").write_text(json.dumps(ids))
    with (IDX / "meta.jsonl").open("w") as f:
        for m in meta:
            f.write(json.dumps(m) + "\n")
    (IDX / "info.json").write_text(json.dumps(
        {"model": MODEL, "dim": int(ek.shape[1]), "n": len(ids),
         "fields": ["key", "art"]}, indent=2))
    print(f"index → {IDX.relative_to(LAB)}  ({len(ids)} records)")


# ── query ────────────────────────────────────────────────────────────────────
_CACHE = {}


def _load():
    if not _CACHE:
        _CACHE["ids"] = json.loads((IDX / "ids.json").read_text())
        _CACHE["meta"] = [json.loads(l) for l in (IDX / "meta.jsonl").open()]
        _CACHE["key"] = np.load(IDX / "emb_key.f16.npy").astype("float32")
        _CACHE["art"] = np.load(IDX / "emb_art.f16.npy").astype("float32")
    return _CACHE


def search(text: str, k=8, field="key", source=None) -> list[dict]:
    """Top-k records whose `field` embedding is nearest the query text."""
    c = _load()
    q = embed([text])[0]
    sims = c[field] @ q                                   # both L2-normalized → cosine
    order = np.argsort(-sims)
    out = []
    for i in order:
        m = c["meta"][i]
        if source and m["source"] != source:
            continue
        out.append({**m, "score": float(sims[i])})
        if len(out) >= k:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--query", type=str, default=None)
    ap.add_argument("--field", default="key", choices=["key", "art"])
    ap.add_argument("--source", default=None)
    ap.add_argument("-k", type=int, default=8)
    a = ap.parse_args()
    if a.query:
        for r in search(a.query, k=a.k, field=a.field, source=a.source):
            print(f"  {r['score']:.3f}  [{r['source']:10}] {r['label'][:48]:48}  {r['w']}x{r['h']}")
    else:
        build(limit=a.limit)


if __name__ == "__main__":
    main()
