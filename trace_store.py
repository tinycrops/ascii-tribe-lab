"""Content trace store for ascii-tribe-lab.

One place to cache every representation we pay to compute, so future experiments
(probing, alternative readouts, cross-model alignment of V-JEPA2 vs Gemini) can
load them without re-running anything.

Layout (all under traces/):
  manifest.json                       # index of every record
  gemini/<subject>/<artifact>.npy     # 3072-d Gemini Embedding 2 vector
  tribe/<subject>/<artifact>.npz      # keys: pred (T,20484), fused (T,H),
                                      #   feat_<modality> (per-modality features),
                                      #   meta (json string)
  inputs/<subject>/<artifact>.png     # the exact image shown to the encoders

A record = one (subject, artifact) pair with pointers to whatever exists for it.
"""
from __future__ import annotations
import json, hashlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent / "traces"
MANIFEST = ROOT / "manifest.json"


def _load_manifest() -> dict:
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    return {}


def _save_manifest(m: dict):
    ROOT.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(m, indent=2, sort_keys=True))


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def key(subject: str, artifact: str) -> str:
    return f"{subject}/{artifact}"


def register(subject: str, artifact: str, **fields):
    """Create/update a record. fields are merged (e.g. kind, resolution, files, shapes)."""
    m = _load_manifest()
    k = key(subject, artifact)
    rec = m.get(k, {"subject": subject, "artifact": artifact})
    rec.update(fields)
    m[k] = rec
    _save_manifest(m)
    return rec


def put_gemini(subject: str, artifact: str, vec: np.ndarray):
    p = ROOT / "gemini" / subject
    p.mkdir(parents=True, exist_ok=True)
    fp = p / f"{artifact}.npy"
    np.save(fp, vec.astype("float32"))
    register(subject, artifact, gemini=str(fp.relative_to(ROOT)), gemini_dim=int(vec.shape[-1]))
    return fp


def get_gemini(subject: str, artifact: str):
    """Read-through cache lookup — returns the stored vector or None. Pair with
    put_gemini so no Gemini Embedding 2 vector is ever recomputed."""
    fp = ROOT / "gemini" / subject / f"{artifact}.npy"
    return np.load(fp) if fp.exists() else None


def put_tribe(subject: str, artifact: str, pred: np.ndarray,
              fused: np.ndarray | None = None, feats: dict | None = None, meta: dict | None = None):
    p = ROOT / "tribe" / subject
    p.mkdir(parents=True, exist_ok=True)
    fp = p / f"{artifact}.npz"
    arrays = {"pred": pred.astype("float32")}
    if fused is not None:
        arrays["fused"] = fused.astype("float32")
    if feats:
        for mod, a in feats.items():
            arrays[f"feat_{mod}"] = np.asarray(a, dtype="float32")
    if meta is not None:
        arrays["meta"] = np.array(json.dumps(meta))
    np.savez_compressed(fp, **arrays)
    shapes = {k: list(v.shape) for k, v in arrays.items() if k != "meta"}
    register(subject, artifact, tribe=str(fp.relative_to(ROOT)), tribe_shapes=shapes)
    return fp


def put_input(subject: str, artifact: str, png_path):
    p = ROOT / "inputs" / subject
    p.mkdir(parents=True, exist_ok=True)
    fp = p / f"{artifact}.png"
    fp.write_bytes(Path(png_path).read_bytes())
    register(subject, artifact, input=str(fp.relative_to(ROOT)), input_sha=sha256(png_path))
    return fp


# ── loaders ───────────────────────────────────────────────────────────────────
def load_gemini(subject: str, artifact: str) -> np.ndarray:
    return np.load(ROOT / "gemini" / subject / f"{artifact}.npy")


def load_tribe(subject: str, artifact: str) -> dict:
    z = np.load(ROOT / "tribe" / subject / f"{artifact}.npz", allow_pickle=True)
    out = {k: z[k] for k in z.files if k != "meta"}
    if "meta" in z.files:
        out["meta"] = json.loads(str(z["meta"]))
    return out


def manifest() -> dict:
    return _load_manifest()


def summary():
    m = _load_manifest()
    g = sum(1 for r in m.values() if "gemini" in r)
    t = sum(1 for r in m.values() if "tribe" in r)
    tf = sum(1 for r in m.values() if "tribe" in r and any(s.startswith("feat_") for s in r.get("tribe_shapes", {})))
    print(f"{len(m)} records · {g} gemini · {t} tribe ({tf} with modality features)")
    for k, r in sorted(m.items()):
        bits = [b for b in ("input", "gemini", "tribe") if b in r]
        print(f"  {k:28} {'+'.join(bits)}")


if __name__ == "__main__":
    summary()
