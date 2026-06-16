"""Tests for world/oscillon.py — 3-D ASCII Oscillons."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oscillon as OSC


def test_curve_is_3d_normalised_and_deterministic():
    osc = OSC.CATALOG[0]
    X, Y, Z = osc.curve(0.0)
    assert len(X) == len(Y) == len(Z) == osc.samples
    assert max(np.abs(X).max(), np.abs(Y).max(), np.abs(Z).max()) <= 1.0 + 1e-6
    # genuinely three-dimensional: z must vary, not be flat
    assert np.ptp(Z) > 0.1
    X2, _, _ = osc.curve(0.0)
    assert np.allclose(X, X2)                      # deterministic


def test_canvas_dims_and_ramp_alphabet():
    c = OSC.CATALOG[1].to_canvas(cols=80, rows=30)
    assert c.h == 30 and all(len(r) == 80 for r in c.rows)
    used = set("".join(c.rows))
    assert used <= set(OSC.RAMP)                   # only ramp glyphs
    assert used - {" "}                            # something was actually drawn


def test_phosphor_accumulates_brighter_at_crossings():
    # a point cloud piled on one cell must map to a brighter glyph than a single hit
    import numpy as np
    sx = np.array([10.0] * 50 + [40.0])
    sy = np.array([8.0] * 50 + [8.0])
    w = np.ones_like(sx)
    c = OSC._phosphor(60, 16, sx, sy, w)
    busy = OSC.RAMP.index(c.rows[8][10])
    lone = OSC.RAMP.index(c.rows[8][40])
    assert busy > lone                             # overlap glows hotter


def test_orbit_changes_with_azimuth():
    osc = OSC.CATALOG[2]
    a = osc and OSC.orbit_frame(osc, 0.0).to_text()
    b = OSC.orbit_frame(osc, 1.4).to_text()
    assert a != b                                  # rotation actually changes the view


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
    print("all oscillon tests passed")
