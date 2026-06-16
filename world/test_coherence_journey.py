"""world/test_coherence_journey.py — journey structure with a fake scorer (no API).
Run: HF_HUB_OFFLINE=1 python3 world/test_coherence_journey.py"""
import os, sys
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import coherence_journey as CJ


def fake_scorer(frame, label):
    # deterministic, resolution-sensitive: denser (more ink) frame scores higher,
    # so the curve has real structure without any Gemini call.
    ink = sum(1 for c in frame if c not in " \n")
    return ink / 5000.0 - 0.05


def test_journey_shape():
    out = CJ.journey(scorer=fake_scorer, with_generator=True)
    assert len(out["distance"]) == len(CJ.COLS_LADDER), "distance ladder wrong length"
    assert len(out["parallax"]) == len(CJ.PARALLAX_X), "parallax sweep wrong length"
    # every distance record is a real rendered frame the agent could see
    for r in out["distance"]:
        assert r["control_frame"].strip(), f"empty frame at cols {r['cols']}"
        assert "generator" in r, "generator world missing"
    # cliff flags align with step6's cols 100..200
    flagged = {r["cols"] for r in out["distance"] if r["in_cliff"]}
    assert flagged == {c for c in CJ.COLS_LADDER if 100 <= c <= 200}, flagged
    s = CJ.summarize(out)
    assert s["control_peak_cols"] in CJ.COLS_LADDER
    assert "mean_gap" in s and "parallax_spread" in s
    # the fake scorer is monotone in ink → control should out-resolve far frames
    print(f"ok  {len(out['distance'])} depths, {len(out['parallax'])} parallax, "
          f"peak cols {s['control_peak_cols']}, gap {s['mean_gap']:+.3f} (fake scorer)")


if __name__ == "__main__":
    test_journey_shape()
    print("coherence_journey tests done")
