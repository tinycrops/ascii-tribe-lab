"""Elephant run — brain-space analysis (steps 5,6,7), parameterized.

Produces, in elephant/: tribe_results.json (2x2 cosine + regions),
ladder_results.json + tribe/ladder_journey.png (resolution journey),
compare_results.json + tribe/model_compare.png (TRIBE vs Gemini cat-margin).
Reuses the cat run's house TRIBE vectors as the control.
"""
import json, sys
import numpy as np
from pathlib import Path
sys.path.insert(0, "/media/ath/video/ascii-tribe-lab")
from analyze_tribe import load_atlas, region_vector, cosine

BASE = Path("/media/ath/video/ascii-tribe-lab/elephant"); TR = BASE / "tribe"
SUB = "elephant"
COLS = [500, 200, 100, 50, 23]

def v(fn): return np.load(TR / fn).mean(axis=0)

def main():
    vertex_labels, region_names = load_atlas()

    # ── STEP 5 · 2x2 (subject vs control × ascii vs photo) ────────────────────
    S = [("A ascii_elephant", "ascii_elephant_tribe.npy"),
         ("B photo_elephant", "photo_elephant_tribe.npy"),
         ("C ascii_house",    "ascii_house_tribe.npy"),
         ("D photo_house",    "photo_house_tribe.npy")]
    vecs = {n: v(fn) for n, fn in S}
    regions = {n: region_vector(np.load(TR / fn), vertex_labels, region_names) for n, fn in S}
    labels = [n for n, _ in S]
    cos = {f"{a}|{b}": 1 - cosine_sim(vecs[a], vecs[b]) for a in labels for b in labels}
    (BASE / "tribe_results.json").write_text(json.dumps({"cosine": cos, "regions": regions}, indent=2))
    print("step5 2x2 cosine (d):")
    for a in labels:
        print(f"  {a:18}", "  ".join(f"{1-cosine_sim(vecs[a],vecs[b]):.3f}" for b in labels))

    # ── STEP 6 · resolution journey ───────────────────────────────────────────
    PTS = [("REAL photo", "photo_elephant_tribe.npy")] + \
          [(f"ascii {c}", f"ladder_{c}_tribe.npy") for c in COLS] + \
          [("HAND apehex", "ascii_elephant_tribe.npy")]
    lvecs = {n: v(fn) for n, fn in PTS}
    lreg = {n: region_vector(np.load(TR / fn), vertex_labels, region_names) for n, fn in PTS}
    names = [n for n, _ in PTS]; REAL = "REAL photo"
    traj = [{"name": n, "d_real": 1 - cosine_sim(lvecs[n], lvecs[REAL]),
             "ffa": lreg[n]["face_ffa"], "ppa": lreg[n]["place_ppa"],
             "ventral": lreg[n]["visual_ventral"]} for n in names]
    M = np.stack([lvecs[n] for n in names]); Mc = M - M.mean(0)
    U, Sv, Vt = np.linalg.svd(Mc, full_matrices=False)
    coords = Mc @ Vt[:2].T; var = (Sv[:2] ** 2) / (Sv ** 2).sum()
    _plot_journey(names, coords, lvecs, lreg, COLS, REAL)
    (BASE / "ladder_results.json").write_text(json.dumps(
        {"traj": traj, "pca": {n: coords[i].tolist() for i, n in enumerate(names)},
         "pca_var": var.tolist()}, indent=2))
    print("\nstep6 journey d→REAL:", [f'{t["name"]}:{t["d_real"]:.2f}' for t in traj])

    # ── STEP 7 · TRIBE vs Gemini cat-margin ───────────────────────────────────
    cat = v("photo_elephant_tribe.npy"); house = v("photo_house_tribe.npy")
    def margin(x): return cosine_sim(x, cat) - cosine_sim(x, house)
    order = ["REAL photo", "ascii 500", "ascii 200", "ascii 100", "ascii 50", "ascii 23", "HAND apehex"]
    fnmap = {"REAL photo": "photo_elephant_tribe.npy", "HAND apehex": "ascii_elephant_tribe.npy",
             **{f"ascii {c}": f"ladder_{c}_tribe.npy" for c in COLS}}
    tmargin = {k: margin(v(fnmap[k])) for k in order}
    gem = json.loads((BASE / "gemini_results.json").read_text())
    gmargin = {k: gem[k]["img_margin"] for k in order}
    (BASE / "compare_results.json").write_text(json.dumps(
        {"tribe_margin": tmargin, "gemini_margin": gmargin}, indent=2))
    _plot_compare(order, tmargin, gmargin)
    print("\nstep7 margins (TRIBE / Gemini):")
    for k in order:
        print(f"  {k:13} {tmargin[k]:+.3f} / {gmargin[k]:+.3f}")
    print("\nwrote tribe_results / ladder_results / compare_results + 2 plots")


def cosine_sim(u, v): return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))


def _plot_journey(names, coords, lvecs, lreg, COLS, REAL):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.4), facecolor="#0d0f12")
    for ax in (ax1, ax2):
        ax.set_facecolor("#15181d"); ax.tick_params(colors="#79808b")
        [s.set_color("#23272e") for s in ax.spines.values()]
    idx = {n: i for i, n in enumerate(names)}
    lad = ["REAL photo"] + [f"ascii {c}" for c in COLS]
    ax1.plot([coords[idx[n], 0] for n in lad], [coords[idx[n], 1] for n in lad], "-", color="#7d96d6", lw=1.5)
    for n in lad:
        ax1.scatter(*coords[idx[n]], s=90, color="#00d4ff", zorder=3, edgecolor="#0d0f12")
        ax1.annotate(n, coords[idx[n]], color="#d7dae0", fontsize=9, xytext=(6, 5), textcoords="offset points")
    for a, c in [("REAL photo", "#4ade80"), ("HAND apehex", "#fbbf24")]:
        ax1.scatter(*coords[idx[a]], s=240, marker="*", color=c, zorder=4, edgecolor="#0d0f12")
    ax1.annotate("HAND apehex", coords[idx["HAND apehex"]], color="#fbbf24", fontsize=9, xytext=(6, 5), textcoords="offset points")
    ax1.set_title("journey through brain space (PCA)", color="#d7dae0", fontsize=11)
    ax1.set_xlabel("PC1", color="#79808b"); ax1.set_ylabel("PC2", color="#79808b")
    xr = list(range(len(COLS)))
    ax2.plot(xr, [1 - cosine_sim(lvecs[f"ascii {c}"], lvecs[REAL]) for c in COLS], "-o", color="#00d4ff", label="cosine dist → REAL")
    ax2.plot(xr, [lreg[f"ascii {c}"]["face_ffa"] for c in COLS], "-o", color="#fbbf24", label="FFA activation")
    ax2.axhline(lreg["REAL photo"]["face_ffa"], color="#4ade80", ls=":", lw=1, alpha=.6)
    ax2.set_xticks(xr); ax2.set_xticklabels([str(c) for c in COLS], color="#79808b")
    ax2.set_xlabel("img2ascii resolution (cols) — coarser →", color="#79808b")
    ax2.set_title("leaving the photo as resolution drops", color="#d7dae0", fontsize=11)
    ax2.legend(facecolor="#15181d", edgecolor="#23272e", labelcolor="#d7dae0", fontsize=9)
    plt.tight_layout(); fig.savefig(TR / "ladder_journey.png", dpi=120, facecolor="#0d0f12")


def _plot_compare(order, tm, gm):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = list(range(len(order)))
    fig, ax = plt.subplots(figsize=(11, 6), facecolor="#0d0f12"); ax.set_facecolor("#15181d")
    ax.axhspan(-0.4, 0, color="#f87171", alpha=0.08); ax.axhline(0, color="#f87171", lw=1.2, ls="--", alpha=.7)
    ax.plot(x, [tm[k] for k in order], "-o", color="#00d4ff", lw=2, label="TRIBEv2 (brain encoder)")
    ax.plot(x, [gm[k] for k in order], "-o", color="#fbbf24", lw=2, label="Gemini Embedding 2")
    ax.set_xticks(x); ax.set_xticklabels(order, color="#aeb4be", rotation=20)
    ax.set_ylabel("image cat-margin  sim(·,subject) − sim(·,house)", color="#aeb4be")
    ax.set_title("Which model keeps perceiving the subject as the render degrades?", color="#d7dae0", fontsize=12)
    ax.tick_params(colors="#79808b"); [s.set_color("#23272e") for s in ax.spines.values()]
    ax.legend(facecolor="#15181d", edgecolor="#23272e", labelcolor="#d7dae0", fontsize=10)
    plt.tight_layout(); fig.savefig(TR / "model_compare.png", dpi=120, facecolor="#0d0f12")


if __name__ == "__main__":
    main()
