"""executor.py — close the loop: reality → plan → ACT → reality.

attainment.py reads real state and recommends; this acts on a recommendation and
re-probes, so the attainment map updates itself from what the action actually did.

  reality   : probe the repo (attainment.report)
  plan      : nearest UNDONE task to a situation (attainment.next_actions)
  act       : run that task's registered command (curated allow-list ONLY)
  reality'  : re-probe; show the delta

Actions are a small curated allow-list — the executor never runs arbitrary
commands. The one wired here addresses the executor's own top recommendation
("keep output legible / less blobby") by building the Gemini coherence measure
(generate/coherence.py), which flips that task's probe from unmeasured → measured.

  HF_HUB_OFFLINE=1 python3 executor.py
"""
from __future__ import annotations
import os, subprocess, sys
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from pathlib import Path

from harada import DIRECTIONS, GoalNode, offset_name
import attainment as A
import corpus_ground as CG

LAB = A.LAB

# curated allow-list: (subgoal dir-name, task index) → exact argv to run from LAB
ACTIONS: dict[tuple[str, int], list[str]] = {
    ("east", 5): ["python3", "generate/coherence.py"],   # 'keep the output legible / less blobby'
}


def _task_index(name: str, phrase: str) -> int:
    return CG.TASKS[name].index(phrase)


def pick_action(query: str, rep: dict):
    """Top recommended UNDONE task that has a registered action."""
    for cos, name, phrase in A.next_actions(query, rep, topk=8):
        idx = _task_index(name, phrase)
        if (name, idx) in ACTIONS:
            return name, idx, phrase, cos, ACTIONS[(name, idx)]
    return None


def act_and_reprobe(query: str, reset=False):
    if reset:  # demo: clear the artifact so the flip is visible
        for f in ("generate/coherence_scores.json", "generate/coherence_report.html"):
            (LAB / f).unlink(missing_ok=True)

    rep0 = A.report()
    choice = pick_action(query, rep0)
    if not choice:
        print("no recommended task has a registered action."); return
    name, idx, phrase, cos, cmd = choice
    before = A.task_score(GoalNode("task", _dir(name), DIRECTIONS[idx]))[0]
    print(f"situation: “{query}”")
    print(f"plan  → {phrase}  ({CG.SUBGOALS[name].split(':')[0]}, relevance {cos:+.3f})")
    print(f"act   → {' '.join(cmd)}   [task at {before:.0%} before]\n")

    env = dict(os.environ); env["HF_HUB_OFFLINE"] = "1"
    r = subprocess.run(cmd, cwd=str(LAB), env=env, timeout=900,
                       capture_output=True, text=True)
    tail = "\n".join(l for l in r.stdout.strip().splitlines()[-4:])
    print("  ── action output ──\n  " + tail.replace("\n", "\n  ") + "\n")

    rep1 = A.report()
    after = A.task_score(GoalNode("task", _dir(name), DIRECTIONS[idx]))[0]
    print(f"reprobe → task {before:.0%} → {after:.0%}   |   overall {rep0['overall']:.1%} → {rep1['overall']:.1%}")
    out = A.render(rep1, A.next_actions(query, rep1))
    print(f"wrote {out}")
    return {"task": phrase, "before": before, "after": after,
            "overall_before": rep0["overall"], "overall_after": rep1["overall"]}


def _dir(name: str):
    return {offset_name(d): d for d in DIRECTIONS}[name]


if __name__ == "__main__":
    reset = "--no-reset" not in sys.argv
    act_and_reprobe("make the ASCII creatures sharper and more lifelike to animate", reset=reset)
