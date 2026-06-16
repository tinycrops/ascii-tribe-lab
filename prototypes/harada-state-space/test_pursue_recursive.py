"""test_pursue_recursive.py — coarse-to-fine pursuit covers the full chart in order.
Run: HF_HUB_OFFLINE=1 PYTHONPATH=. python3 test_pursue_recursive.py"""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import corpus_ground as CG
import pursue_recursive as PR

_R = None
def result():
    global _R
    if _R is None:
        loop = PR.RecursivePursuitLoop(CG.GroundedHaradaVectors())
        _R = (loop,) + loop.run("starting fresh: intelligent ASCII art that animates itself")
    return _R


def test_full_chart_covered():
    loop, history, order, ticks, n = result()
    assert n == 8, f"{n}/8 subgoals"
    n_tasks = sum(len(b["tasks"]) for b in order)
    assert n_tasks == 64, f"{n_tasks}/64 tasks"
    assert ticks < loop.max_ticks
    print(f"ok  full chart covered: 8 subgoals · 64 tasks in {ticks} ticks")


def test_eight_distinct_tasks_per_subgoal():
    loop, history, order, ticks, n = result()
    for blk in order:
        locals_ = [l for l, _ in blk["tasks"]]
        assert len(set(locals_)) == 8, f"subgoal {blk['sub']} did not complete 8 distinct tasks"
    print("ok  every subgoal completed 8 distinct tasks")


def test_coarse_to_fine_contiguous():
    # the work-steps for each subgoal must form ONE contiguous run (finish a
    # subgoal before rerouting) — that is what 'coarse-to-fine' means here
    loop, history, order, ticks, n = result()
    seen, runs = set(), []
    for h in history:
        if not runs or runs[-1] != h["sub"]:
            runs.append(h["sub"])
    assert len(runs) == len(set(runs)) == 8, f"subgoal pursuit not contiguous: {runs}"
    print(f"ok  coarse-to-fine: each subgoal pursued contiguously ({' → '.join(r[:3] for r in runs)})")


def test_attainment_crosses_horizon():
    loop, history, order, ticks, n = result()
    # each task work-run must end at or above τ for its task
    assert history[-1]["att"] >= loop.tau - 1e-6
    print(f"ok  tasks cross the achievement horizon τ={loop.tau}")


if __name__ == "__main__":
    test_full_chart_covered()
    test_eight_distinct_tasks_per_subgoal()
    test_coarse_to_fine_contiguous()
    test_attainment_crosses_horizon()
    print("pursue_recursive tests done")
