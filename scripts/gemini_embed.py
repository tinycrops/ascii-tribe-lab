#!/usr/bin/env python3
"""Embed a subject's ladder + anchors with Gemini Embedding 2, write
<run>/gemini_results.json (d_real, img_margin, txt_margin per point).

Committed version of the inline Gemini step. Requires GEMINI_API_KEY in env and
the google-genai SDK. Images must already exist (run make_artifacts.py first).

  python3 scripts/gemini_embed.py --dir elephant/tribe --subject elephant \
      --out elephant/gemini_results.json
"""
import argparse, os, json
import numpy as np
from pathlib import Path
from google import genai
from google.genai import types

MODEL = "gemini-embedding-2-preview"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, type=Path)
    ap.add_argument("--subject", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--cols", default="500,200,100,50,23")
    a = ap.parse_args()
    cols = [int(c) for c in a.cols.split(",")]
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    imgs = {"REAL photo": f"photo_{a.subject}.png", "HAND apehex": f"ascii_{a.subject}.png",
            "photo_house": "photo_house.png"}
    imgs.update({f"ascii {c}": f"ladder_{c}.png" for c in cols})

    def emb_img(fn):
        r = client.models.embed_content(model=MODEL, contents=[
            types.Part.from_bytes(data=(a.dir / fn).read_bytes(), mime_type="image/png")])
        return np.array(r.embeddings[0].values, dtype=np.float32)

    def emb_txt(t):
        r = client.models.embed_content(model=MODEL, contents=[t])
        return np.array(r.embeddings[0].values, dtype=np.float32)

    vecs = {k: emb_img(v) for k, v in imgs.items()}
    txt = {"sub": emb_txt(f"a photograph of an {a.subject}" if a.subject[0] in "aeiou"
                          else f"a photograph of a {a.subject}"),
           "house": emb_txt("a photograph of a house")}

    def cos(u, v): return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))
    order = ["REAL photo"] + [f"ascii {c}" for c in cols] + ["HAND apehex"]
    out = {}
    for k in order:
        out[k] = {"d_real": 1 - cos(vecs[k], vecs["REAL photo"]),
                  "img_margin": cos(vecs[k], vecs["REAL photo"]) - cos(vecs[k], vecs["photo_house"]),
                  "txt_margin": cos(vecs[k], txt["sub"]) - cos(vecs[k], txt["house"])}
    a.out.write_text(json.dumps(out, indent=2))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
