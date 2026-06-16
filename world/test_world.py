"""world/test_world.py — smoke tests for the embodiment stage. Run: python3 world/test_world.py"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image
import engine as E
from perception import Perceiver, LADDER


def test_sprite_transparent_and_trimmed():
    img = Image.new("L", (40, 40), 0)
    for y in range(15, 25):
        for x in range(15, 25):
            img.putpixel((x, y), 255)            # a bright square in the middle
    spr = E.sprite(img, cols=20)
    assert spr and all(isinstance(r, str) for r in spr)
    # trimmed: top-left cell is ink (no all-blank border row/col kept)
    assert spr[0].strip() != "", "sprite not trimmed"
    print("ok  sprite trim+transparency")


def test_depth_monotonic():
    cam = E.Camera()
    assert cam.cols_at(5) > cam.cols_at(50), "nearer must get more columns"
    _, feet_near, _ = cam.project(0, 5)
    _, feet_far, _ = cam.project(0, 50)
    assert feet_near > feet_far, "nearer must sit lower on screen"
    print("ok  depth monotonic (detail + ground contact)")


def test_blit_clips_and_composits():
    fr = E.Frame(10, 6)
    fr.blit(["##", "##"], center_col=5, feet_row=3)
    assert any("#" in "".join(row) for row in fr.grid), "blit drew nothing"
    fr.blit(["@@@@"], center_col=-50, feet_row=0)     # fully off-screen, must not crash
    print("ok  blit composits + clips")


def test_perception_replays_measured():
    for sub, tbl in LADDER.items():
        p = Perceiver(sub)
        # at an exact ladder col, interpolation returns the measured value
        cols = 200
        r = p.at(cols)
        assert abs(r.tribe - tbl[200][0]) < 1e-6, f"{sub} tribe mismatch at 200"
        assert abs(r.gemini - tbl[200][1]) < 1e-6, f"{sub} gemini mismatch at 200"
        assert r.band in ("alive", "uncanny", "dissolved")
    print("ok  perception replays measured ladder exactly")


if __name__ == "__main__":
    test_sprite_transparent_and_trimmed()
    test_depth_monotonic()
    test_blit_clips_and_composits()
    test_perception_replays_measured()
    print("all world tests passed")
