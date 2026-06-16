"""test_attainment.py — attainment is grounded in real artifact state.
Run: HF_HUB_OFFLINE=1 PYTHONPATH=. python3 test_attainment.py"""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from harada import GoalNode
import attainment as A

# direction offsets (corpus_ground maps these names)
WEST = (1, 0)      # offset_name((1,0)) == 'east'? verify via offset_name; use names instead
from harada import DIRECTIONS, offset_name
NAME2DIR = {offset_name(d): d for d in DIRECTIONS}


def test_overall_in_range():
    rep = A.report()
    assert 0.0 < rep["overall"] < 1.0, rep["overall"]
    # report overall must equal attainment(main)
    assert abs(rep["overall"] - A.attainment(GoalNode("main"))) < 1e-9
    print(f"ok  overall real attainment {rep['overall']:.0%} (= attainment(main))")


def test_done_and_pending_are_real():
    # 'train PPO' → recognition_ppo.pt exists → 1.0
    west = NAME2DIR["west"]
    s_train, ev = A.task_score(GoalNode("task", west, DIRECTIONS[4]))   # idx 4 = train PPO
    assert s_train >= 0.999, (s_train, ev)
    # 'swap learned world model' (idx 7) is genuinely pending → 0.0
    s_swap, _ = A.task_score(GoalNode("task", west, DIRECTIONS[7]))
    assert s_swap == 0.0, s_swap
    print(f"ok  done task = {s_train:.0%} ({ev}); pending task = {s_swap:.0%}")


def test_quality_probe_is_measured():
    score, note = A.ppo_beat_baseline()
    assert score >= 0.999, (score, note)        # PPO did beat greedy
    assert "alive" in note, note                # the note carries the real numbers
    print(f"ok  quality probe measured, not file-existence ({note})")


def test_executor_recommends_relevant_undone():
    rep = A.report()
    recs = A.next_actions("make the ASCII creatures sharper and more legible", rep, topk=3)
    assert recs, "no recommendation"
    phrases = [p for _, _, p in recs]
    # all recommendations must be genuinely undone
    import corpus_ground as CG
    undone = {CG.TASKS[sg["dir"]][t["i"]]
              for sg in rep["subgoals"] for t in sg["tasks"] if t["score"] < 0.999}
    assert all(p in undone for p in phrases), phrases
    assert phrases[0] == "keep the output legible instead of blobby", phrases[0]
    print(f"ok  executor routes a situation to the right UNDONE task ({phrases[0]!r})")


if __name__ == "__main__":
    test_overall_in_range()
    test_done_and_pending_are_real()
    test_quality_probe_is_measured()
    test_executor_recommends_relevant_undone()
    print("attainment tests done")
