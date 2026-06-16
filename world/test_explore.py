"""Tests for world/explore.py — the walkable first-person ASCII world."""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import explore as X
from canvas import Canvas


def test_camera_relative_geometry():
    p = X.Pose(0, 0, 0.0)                      # looking down +z
    right, forward = X.camera_relative(p, 0, 10)
    assert abs(forward - 10) < 1e-6 and abs(right) < 1e-6
    # a point to the world +x with yaw 0 is to the camera's right
    right, forward = X.camera_relative(p, 5, 10)
    assert right > 0
    # turning +90deg makes world +x become straight ahead
    p2 = X.Pose(0, 0, math.radians(90))
    right, forward = X.camera_relative(p2, 10, 0)
    assert forward > 0 and abs(right) < 1e-6


def test_declutter_strips_captions_keeps_art():
    c = Canvas.from_text("/\\_/\\  I love big carrot!!!\n( o.o )  ;Dog")
    out = X.declutter(c).to_text()
    assert "love" not in out and "carrot" not in out and "Dog" not in out
    assert "/\\_/\\" in out and "( o.o )" in out      # art preserved


def test_native_cap_never_upscales():
    t = X.Thing("a cat", Canvas.from_text("abcd\nefgh"), 0, 5)   # native 4 cols
    assert t.native_w == 4
    assert t.resolve_cols(999) == 4                  # capped, no upscaling
    assert t.resolve_cols(2) == 2


def test_recognition_is_resolution_gated():
    # far high-detail thing is an unnamed blob; same thing close is recognized
    big = Canvas(["x" * 160])
    far = [(X.Thing("a cat", big, 0, 40), 0.0, 40.0, 30)]    # 30c << 0.85*160
    near = [(X.Thing("a cat", big, 0, 4), 0.0, 4.0, 150)]    # 150c >= 136
    assert "a cat" not in X.recognized(far)
    assert "a cat" in X.recognized(near)


def test_run_touches_the_cat_via_recognition():
    frames, meta = X.run_touch_the_cat(seed=0)
    assert meta["contact"] is True
    # the cat must be recognized only after approach, and the last act is TOUCH
    cat_first = next(f["step"] for f in frames if "a cat" in f["recognized"])
    assert cat_first > 0
    assert frames[-1]["action"] == "TOUCH"
    # contact is judged from world state, not perception
    assert frames[-1]["goal_dist"] <= 3.2


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
    print("all explore tests passed")
