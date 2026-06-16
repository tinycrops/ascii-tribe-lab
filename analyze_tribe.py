"""Step 5 analysis: pairwise distance between artifacts in TRIBE brain space.

The 2x2 design (concept x medium):
    A = hand_cat     (ASCII, cat)        B = photo_cat   (photo, cat)
    C = ascii_house  (ASCII, building)   D = photo_house (photo, building)

Thesis: brain space organises by CONCEPT more than by MEDIUM.
Holds iff same-concept distances  <  same-medium distances, i.e.
    d(A,B) and d(C,D)   <   d(A,C) and d(B,D)
A line-drawing cat and a photo cat being close — across the very gap that
defeated pixel overlap — is the whole point of the experiment.
"""
import numpy as np
from pathlib import Path

LAB = Path("/media/ath/video/ascii-tribe-lab/tribe")
ART = {  # label -> (npy, concept, medium)
    "A hand_cat":    ("hand_cat_tribe.npy",    "cat",      "ascii"),
    "B photo_cat":   ("photo_cat_tribe.npy",   "cat",      "photo"),
    "C ascii_house": ("ascii_house_tribe.npy", "building", "ascii"),
    "D photo_house": ("photo_house_tribe.npy", "building", "photo"),
}

# Destrieux functional groupings (from brain_probe_pipeline.py)
FUNCTIONAL_GROUPS = {
    "visual_early":   ["G_and_S_calcarine", "G_cuneus", "S_calcarine"],
    "visual_ventral": ["G_oc-temp_med-Lingual", "G_oc-temp_lat-fusifor", "G_oc-temp_med-Parahip"],
    "visual_dorsal":  ["G_occipital_sup", "G_pariet_inf-Supramar", "G_pariet_inf-Angular"],
    "motion_mt":      ["G_and_S_occipital_inf", "S_oc-temp_med_and_Lingual", "S_oc_middle_and_Lunatus"],
    "face_ffa":       ["G_oc-temp_lat-fusifor"],
    "place_ppa":      ["G_oc-temp_med-Parahip", "G_parahippocampal"],
    "language_sts":   ["S_temporal_sup", "G_temp_sup-Lateral", "G_temp_sup-Plan_tempo"],
    "auditory":       ["G_temp_sup-G_T_transv", "G_temp_sup-Plan_polar"],
    "dmn_precuneus":  ["G_precuneus", "S_subpariet_and_P_trans"],
    "dmn_mpfc":       ["G_front_medial", "G_front_sup"],
    "attention":      ["G_pariet_inf-Angular", "G_pariet_inf-Supramar", "G_front_middle"],
    "broca_language": ["G_front_inf-Triangul", "G_front_inf-Opercular"],
}


def load_atlas():
    from nilearn import datasets
    atlas = datasets.fetch_atlas_surf_destrieux()
    labels = np.concatenate([np.array(atlas.map_left), np.array(atlas.map_right)])
    names = [str(n) for n in atlas.labels]
    return labels, names


def region_vector(preds, vertex_labels, region_names):
    """(T,20484) -> dict of 12 functional-group activations (mean over T & vertices)."""
    name_to_idx = {n: i for i, n in enumerate(region_names)}
    n_r = len(region_names)
    ra = np.zeros((preds.shape[0], n_r), dtype="float32")
    for r in range(n_r):
        m = vertex_labels == r
        if m.sum():
            ra[:, r] = preds[:, m].mean(axis=1)
    out = {}
    for grp, rois in FUNCTIONAL_GROUPS.items():
        idx = [name_to_idx[n] for n in rois if n in name_to_idx]
        if idx:
            out[grp] = float(ra[:, idx].mean())
    return out


def cosine(u, v):
    return 1 - float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))


def main():
    vecs, regions = {}, {}
    vertex_labels, region_names = load_atlas()
    for label, (fn, concept, medium) in ART.items():
        p = LAB / fn
        if not p.exists():
            print(f"MISSING {p}"); return
        preds = np.load(p)                     # (T, 20484)
        vecs[label] = preds.mean(axis=0)       # (20484,) stable estimate
        regions[label] = region_vector(preds, vertex_labels, region_names)
    labels = list(ART)

    # full-vertex cosine distance matrix
    print("\ncosine distance in full 20484-vertex brain space:")
    print(f"{'':14}" + "".join(f"{l.split()[0]:>8}" for l in labels))
    D = {}
    for a in labels:
        row = ""
        for b in labels:
            d = cosine(vecs[a], vecs[b]); D[(a, b)] = d
            row += f"{d:>8.3f}"
        print(f"{a:14}{row}")

    # thesis test
    def d(x, y): return D[(labels[x], labels[y])]
    same_concept = [d(0, 1), d(2, 3)]                 # A-B (cat), C-D (house)
    same_medium  = [d(0, 2), d(1, 3)]                 # A-C (ascii), B-D (photo)
    diff_both    = [d(0, 3), d(1, 2)]                 # A-D, B-C
    print("\nthesis test (cosine distance):")
    print(f"  same CONCEPT, diff medium : A-B={same_concept[0]:.3f}  C-D={same_concept[1]:.3f}  mean={np.mean(same_concept):.3f}")
    print(f"  same MEDIUM,  diff concept: A-C={same_medium[0]:.3f}  B-D={same_medium[1]:.3f}  mean={np.mean(same_medium):.3f}")
    print(f"  diff BOTH                 : A-D={diff_both[0]:.3f}  B-C={diff_both[1]:.3f}  mean={np.mean(diff_both):.3f}")
    verdict = ("CONCEPT dominates — brain space crosses the ascii/photo gap (thesis holds)"
               if np.mean(same_concept) < np.mean(same_medium)
               else "MEDIUM dominates — brain space still separates ascii from photo (thesis fails)")
    print(f"  => {verdict}")

    # region breakdown — cat vs house should split face/ventral vs place
    print("\nfunctional-group activations (key regions):")
    keys = ["visual_ventral", "face_ffa", "place_ppa", "visual_early", "visual_dorsal"]
    print(f"{'':14}" + "".join(f"{k.split('_')[-1]:>10}" for k in keys))
    for l in labels:
        print(f"{l:14}" + "".join(f"{regions[l].get(k,0):>10.3f}" for k in keys))

    import json
    (LAB.parent / "tribe_results.json").write_text(json.dumps(
        {"cosine": {f"{a}|{b}": D[(a, b)] for a in labels for b in labels},
         "regions": regions}, indent=2))
    print("\nwrote tribe_results.json")


if __name__ == "__main__":
    main()
