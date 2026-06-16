"""Map the journey: img2ascii at decreasing resolution, traced in TRIBE brain space.

Anchors:
    REAL = photo_cat        (the real image)
    HAND = hand_cat         (apehex hand-drawn ascii — the 'art' regime)
Ladder (same cat photo, img2ascii at cols=...):
    500 -> 200 -> 100 -> 50 -> 23
Full-res (500) is a halftone of the photo and should sit near REAL; as cols drop
the point should journey away toward the abstract-marks regime. We measure
distance-to-REAL per rung, the per-region trajectory, and a 2D PCA of the path.
"""
import json
import numpy as np
from pathlib import Path
from analyze_tribe import load_atlas, region_vector, cosine

LAB = Path("/media/ath/video/ascii-tribe-lab")
TR = LAB / "tribe"
COLS = [500, 200, 100, 50, 23]

POINTS = [("REAL photo", "photo_cat_tribe.npy")]
POINTS += [(f"ascii {c}", f"ladder_{c}_tribe.npy") for c in COLS]
POINTS += [("HAND apehex", "hand_cat_tribe.npy")]


def main():
    vertex_labels, region_names = load_atlas()
    vecs, regions = {}, {}
    for name, fn in POINTS:
        p = TR / fn
        if not p.exists():
            print("MISSING", p); return
        preds = np.load(p)
        vecs[name] = preds.mean(axis=0)
        regions[name] = region_vector(preds, vertex_labels, region_names)
    names = [n for n, _ in POINTS]
    REAL = "REAL photo"

    # distance from each rung to the real photo
    print("\ncosine distance to REAL photo (the journey away from the image):")
    print(f"{'point':14}{'d→REAL':>9}{'FFA':>9}{'PPA':>9}{'ventral':>9}")
    traj = []
    for n in names:
        d = cosine(vecs[n], vecs[REAL])
        r = regions[n]
        traj.append((n, d, r["face_ffa"], r["place_ppa"], r["visual_ventral"]))
        print(f"{n:14}{d:>9.3f}{r['face_ffa']:>9.3f}{r['place_ppa']:>9.3f}{r['visual_ventral']:>9.3f}")

    # consecutive step sizes along the ladder
    ladder = ["REAL photo"] + [f"ascii {c}" for c in COLS]
    print("\nstep sizes along the ladder (consecutive cosine distance):")
    for a, b in zip(ladder, ladder[1:]):
        print(f"  {a:11} → {b:11}  Δ={cosine(vecs[a], vecs[b]):.3f}")

    # 2D PCA of all points
    M = np.stack([vecs[n] for n in names])
    Mc = M - M.mean(0)
    U, S, Vt = np.linalg.svd(Mc, full_matrices=False)
    coords = Mc @ Vt[:2].T
    var = (S[:2] ** 2) / (S ** 2).sum()

    # plot: PCA trajectory + distance-vs-resolution
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.4), facecolor="#0d0f12")
    for ax in (ax1, ax2):
        ax.set_facecolor("#15181d")
        ax.tick_params(colors="#79808b"); [s.set_color("#23272e") for s in ax.spines.values()]

    idx = {n: i for i, n in enumerate(names)}
    lad = ["REAL photo"] + [f"ascii {c}" for c in COLS]
    xs = [coords[idx[n], 0] for n in lad]; ys = [coords[idx[n], 1] for n in lad]
    ax1.plot(xs, ys, "-", color="#7d96d6", lw=1.5, zorder=1)
    for n in lad:
        i = idx[n]
        ax1.scatter(*coords[i], s=90, color="#00d4ff", zorder=3, edgecolor="#0d0f12")
        ax1.annotate(n, coords[i], color="#d7dae0", fontsize=9, xytext=(6, 5),
                     textcoords="offset points")
    for anchor, col in [("REAL photo", "#4ade80"), ("HAND apehex", "#fbbf24")]:
        i = idx[anchor]
        ax1.scatter(*coords[i], s=240, marker="*", color=col, zorder=4, edgecolor="#0d0f12")
    ax1.annotate("HAND apehex", coords[idx["HAND apehex"]], color="#fbbf24", fontsize=9,
                 xytext=(6, 5), textcoords="offset points")
    ax1.set_title(f"journey through brain space (PCA, {var.sum()*100:.0f}% var)",
                  color="#d7dae0", fontsize=11)
    ax1.set_xlabel("PC1", color="#79808b"); ax1.set_ylabel("PC2", color="#79808b")

    # right: distance to REAL + FFA vs resolution
    xr = list(range(len(COLS)))
    dR = [cosine(vecs[f"ascii {c}"], vecs[REAL]) for c in COLS]
    ffa = [regions[f"ascii {c}"]["face_ffa"] for c in COLS]
    ax2.plot(xr, dR, "-o", color="#00d4ff", label="cosine dist → REAL photo")
    ax2.plot(xr, ffa, "-o", color="#fbbf24", label="FFA activation")
    ax2.axhline(regions["HAND apehex"]["face_ffa"], color="#fbbf24", ls=":", lw=1, alpha=.6)
    ax2.axhline(regions["REAL photo"]["face_ffa"], color="#4ade80", ls=":", lw=1, alpha=.6)
    ax2.set_xticks(xr); ax2.set_xticklabels([str(c) for c in COLS], color="#79808b")
    ax2.set_xlabel("img2ascii resolution (cols) — coarser →", color="#79808b")
    ax2.set_title("leaving the photo as resolution drops", color="#d7dae0", fontsize=11)
    ax2.legend(facecolor="#15181d", edgecolor="#23272e", labelcolor="#d7dae0", fontsize=9)
    plt.tight_layout()
    fig.savefig(TR / "ladder_journey.png", dpi=120, facecolor="#0d0f12")
    print("\nwrote tribe/ladder_journey.png")

    out = {"traj": [{"name": n, "d_real": d, "ffa": f, "ppa": p, "ventral": v}
                    for n, d, f, p, v in traj],
           "pca": {n: coords[idx[n]].tolist() for n in names},
           "pca_var": var.tolist()}
    (LAB / "ladder_results.json").write_text(json.dumps(out, indent=2))
    print("wrote ladder_results.json")


if __name__ == "__main__":
    main()
