"""world/test_canvas.py — the 2D Canvas type and its 3D-world integration.
Run: python3 world/test_canvas.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine as E
from canvas import Canvas, resample


def test_rectangular_and_roundtrip():
    c = Canvas.from_text("ab\nc")             # ragged input
    assert all(len(r) == c.w for r in c.rows), "rows not rectangular"
    assert c.w == 2 and c.h == 2, (c.w, c.h)
    print(f"ok  rectangular {c.w}x{c.h}")


def test_native_preserves_glyphs():
    art = " /\\_/\\ \n( o.o )\n > ^ < "
    c = Canvas.from_text(art)
    v = c.at(c.w)                            # native resolution
    assert v.to_text() == c.to_text(), "native resample altered glyphs"
    print("ok  native resolution keeps the artist's glyphs")


def test_downsample_shrinks_and_dissolves():
    c = Canvas.from_text("\n".join(["#" * 20 for _ in range(10)]))
    v = c.at(5)
    assert v.w == 5, f"width not honored ({v.w})"
    assert v.h == round(10 * 5 / 20), f"rows not proportional ({v.h})"
    # a solid ink block stays inky (maps to a dense ramp glyph, not blank)
    assert any(ch not in " ." for row in v.rows for ch in row), "ink lost on merge"
    print(f"ok  downsample 20->5 cols, rows 10->{v.h}, ink retained")


def test_engine_accepts_canvas():
    c = Canvas.from_text(" /\\_/\\ \n( o.o )\n > ^ < ")
    cam = E.Camera(w=60, h=30, detail=200)
    ent = E.Entity("cat", c, x=0.0, z=8.0)   # canvas as avatar (duck-typed)
    spr = ent.sprite_for(cam)
    assert spr and any(s.strip() for s in spr), "canvas entity produced empty sprite"
    frame = E.render(cam, [ent])
    assert frame.count("\n") == cam.h - 1, "frame wrong height"
    print(f"ok  engine renders a Canvas entity (cols {cam.cols_at(8.0)})")


def test_monotone_width():
    c = Canvas.from_text("\n".join(["x" * 30 for _ in range(12)]))
    widths = [c.at(k).w for k in (30, 20, 10, 4)]
    assert widths == sorted(widths, reverse=True), widths
    print(f"ok  width monotone in cols: {widths}")


if __name__ == "__main__":
    test_rectangular_and_roundtrip()
    test_native_preserves_glyphs()
    test_downsample_shrinks_and_dissolves()
    test_engine_accepts_canvas()
    test_monotone_width()
    print("canvas tests done")
