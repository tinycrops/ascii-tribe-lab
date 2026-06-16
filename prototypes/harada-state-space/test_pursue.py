"""test_pursue.py — the closed pursue→measure→reroute loop is well-behaved.
Run: HF_HUB_OFFLINE=1 PYTHONPATH=. python3 test_pursue.py"""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from harada import offset_name
import corpus_ground as CG
import pursue as P

_R = None
def result():
    global _R
    if _R is None:
        loop = P.PursuitLoop(CG.GroundedHaradaVectors())
        hist, order, n = loop.run("starting fresh: intelligent ASCII art that animates itself")
        _R = (loop, hist, order, n)
    return _R


def test_full_coverage():
    loop, hist, order, n = result()
    assert n == 8, f"only {n}/8 subgoals attained"
    assert len(order) == 8 and len({o[0] for o in order}) == 8, "duplicate/missing completions"
    assert len(hist) < loop.max_ticks, "did not finish before the tick cap"
    print(f"ok  full coverage: 8/8 subgoals in {len(hist)} ticks")


def test_crossing_is_above_horizon():
    # every recorded completion must have attainment ≥ τ at its tick (margin ≥ 0)
    loop, hist, order, n = result()
    by_tick = {h["tick"]: h for h in hist}
    for name, tick in order:
        assert by_tick[tick]["atts"][name] >= loop.tau - 1e-9, (name, tick)
    print(f"ok  every completion crossed the achievement horizon τ={loop.tau}")


def test_reroute_happens():
    # the active goal must change over the run (it reroutes, not fixates)
    loop, hist, order, n = result()
    actives = [offset_name(h["active"]) for h in hist]
    assert len(set(actives)) >= 6, f"only pursued {len(set(actives))} distinct goals"
    print(f"ok  reroutes across {len(set(actives))} distinct objectives")


def test_active_attainment_progresses():
    # while a goal stays active, working on it should raise its attainment
    loop, hist, order, n = result()
    runs = 0
    for a, b in zip(hist, hist[1:]):
        if a["active"] == b["active"]:
            assert b["atts"][offset_name(b["active"])] >= a["atts"][offset_name(a["active"])] - 1e-6
            runs += 1
    assert runs > 0
    print(f"ok  attainment rises under sustained pursuit ({runs} same-goal steps)")


if __name__ == "__main__":
    test_full_coverage()
    test_crossing_is_above_horizon()
    test_reroute_happens()
    test_active_attainment_progresses()
    print("pursue tests done")
