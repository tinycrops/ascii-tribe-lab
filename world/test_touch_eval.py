"""world/test_touch_eval.py — touch-the-cat env mechanics + policy ordering.
Uses synthetic recognition curves (no Gemini). Run: python3 world/test_touch_eval.py"""
import os, sys
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import math
import touch_eval as TE

# synthetic resolution-gated curves: cat positive everywhere; dog ambiguous far,
# clearly not-cat near (cols >= 75).
CURVES = {
    TE.TARGET:     {str(c): 0.020 for c in TE.COLS_SAMPLES},
    TE.DISTRACTOR: {str(c): (0.010 if c <= 50 else -0.050) for c in TE.COLS_SAMPLES},
}


def test_scene_geometry():
    sc = TE.TouchScene(CURVES, seed=3)
    (tx, tz), (dx, dz) = sc.pos[TE.TARGET], sc.pos[TE.DISTRACTOR]
    assert math.hypot(tx - dx, tz - dz) >= TE.MIN_SEP, "objects too close"
    d0 = sc.dist(TE.TARGET)
    sc.step_toward(sc.pos[TE.TARGET])
    assert sc.dist(TE.TARGET) < d0, "step_toward did not approach"
    print("ok  scene respects MIN_SEP and step_toward approaches")


def test_touch_detection():
    sc = TE.TouchScene(CURVES, seed=1)
    sc.ax, sc.az = sc.pos[TE.TARGET]            # teleport onto the cat
    assert sc.touched() == TE.TARGET, "touch not detected on target"
    print("ok  touch detected within radius")


def test_resolution_gating():
    # the dog reads LESS cat-like as resolution rises (the horizon at work)
    near = TE._interp_logcols(CURVES[TE.DISTRACTOR], 200)
    far = TE._interp_logcols(CURVES[TE.DISTRACTOR], 35)
    assert near < far, f"dog should resolve as not-cat up close ({near} !< {far})"
    print(f"ok  resolution-gated: dog cat-read {far:+.3f} (far) -> {near:+.3f} (near)")


def test_policy_ordering():
    res = TE.evaluate(CURVES, seeds=40)
    assert res["recognizer"]["success"] > res["nearest"]["success"], "recognizer !> nearest"
    assert res["nearest"]["success"] >= res["random"]["success"], "nearest !>= random"
    assert res["recognizer"]["success"] >= 0.8, res["recognizer"]["success"]
    print(f"ok  recognizer {res['recognizer']['success']*100:.0f}% > nearest "
          f"{res['nearest']['success']*100:.0f}% > random {res['random']['success']*100:.0f}%")


if __name__ == "__main__":
    test_scene_geometry()
    test_touch_detection()
    test_resolution_gating()
    test_policy_ordering()
    print("touch_eval tests done")
