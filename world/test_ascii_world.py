"""Tests for world/ascii_world.py — the unified creatures+Oscillons world."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import ascii_world as AW
import explore as EX


def test_world_has_creatures_and_oscillons():
    residents, things = AW.build_world()
    kinds = {r["kind"] for r in residents}
    assert "creature" in kinds and "oscillon" in kinds
    assert any(r.get("goal") for r in residents)          # there is a goal (cat)
    t = things(0.0)
    assert len(t) == len(residents)


def test_navigation_reaches_the_cat():
    residents, things = AW.build_world()
    cam = EX.E.Camera(w=104, h=40, focal=30, horizon=0.40, detail=900.0)
    frames = AW.navigate(residents, things, cam)
    assert frames[-1]["contact"] is True
    assert frames[-1]["action"] == "TOUCH"
    # the cat is only recognized after approach (resolution-gated), not at spawn
    cat_seen = [i for i, f in enumerate(frames) if "a cat" in f["status"].lower()
                or any(v["label"] == "a cat" for v in f["visible"])]
    assert cat_seen and cat_seen[0] > 0


def test_blender_export_contract():
    residents, things = AW.build_world()
    cam = EX.E.Camera(w=104, h=40, focal=30, horizon=0.40, detail=900.0)
    frames = AW.navigate(residents, things, cam)
    ents = AW.export_blender(residents, frames)
    scene = json.loads(AW.SCENE.read_text())
    assert len(scene["camera_path"]) == len(frames)
    assert len(scene["entities"]) == len(residents)
    # every billboard references an image that was actually written
    for e in scene["entities"]:
        if e["type"] == "billboard":
            assert (AW._HERE / e["img"]).exists()
            assert "aspect" in e
        else:
            assert e["name"] in __import__("oscillon").CATALOG_BY_NAME
    # camera path carries the chase offset (camera is behind the look target in z)
    p0 = scene["camera_path"][0]
    assert p0["cam"] != p0["target"]


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
    print("all ascii_world tests passed")
