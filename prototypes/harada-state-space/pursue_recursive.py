"""pursue_recursive.py — coarse-to-fine pursuit over the full Harada recursion.

pursue.py closed the loop at the subgoal level (treating a subgoal as atomic).
But the Harada chart's defining property is recursion: a subgoal is itself a chart
whose center is reached by completing its eight tasks. This makes pursuit honour
that structure —

  main → route to nearest unattained SUBGOAL
       → descend: route to nearest unattained TASK of it, work until attained
       → when all 8 tasks attained, the subgoal is attained → ascend, reroute

so the state vector walks the goal graph coarse-to-fine, and the achievement
horizon (attainment ≥ τ) fires at the leaf level. Task vectors use the bare task
phrase (distinct siblings) rather than corpus_ground's subgoal-bundled text, so
each task is a real, separable objective.

  HF_HUB_OFFLINE=1 python3 pursue_recursive.py
"""
from __future__ import annotations
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import html
from pathlib import Path
import numpy as np

from harada import DIRECTIONS, GoalNode, offset_name, unit
import corpus_ground as CG

OUT = Path(__file__).resolve().parent / "artifacts" / "pursuit_recursive.html"


class RecursivePursuitLoop:
    def __init__(self, gv: CG.GroundedHaradaVectors, alpha=0.4, tau=0.85, max_ticks=800):
        self.gv = gv
        self.alpha, self.tau, self.max_ticks = alpha, tau, max_ticks
        self.sub_vec = {d: gv.encode(GoalNode("subgoal", d)) for d in DIRECTIONS}
        # task vectors from the BARE task phrase, batch-embedded (distinct siblings)
        pairs = [(d, l) for d in DIRECTIONS for l in DIRECTIONS]
        phrases = [CG.TASKS[offset_name(d)][DIRECTIONS.index(l)] for d, l in pairs]
        embs = CG.EI.embed(phrases)
        self.task_vec = {pairs[i]: embs[i] for i in range(len(pairs))}
        self.task_phrase = {pairs[i]: phrases[i] for i in range(len(pairs))}

    def run(self, start_text: str):
        S = self.gv.embed_state(start_text)
        tick = 0
        history = []                      # per work-step
        order = []                        # [{sub, tasks:[(local,tick)], done_tick}]
        sub_done = set()
        while len(sub_done) < 8 and tick < self.max_ticks:
            todo_sub = [d for d in DIRECTIONS if d not in sub_done]
            active_sub = max(todo_sub, key=lambda d: float(S @ self.sub_vec[d]))   # route (coarse)
            task_done, task_order = set(), []
            while len(task_done) < 8 and tick < self.max_ticks:
                todo_t = [l for l in DIRECTIONS if l not in task_done]
                active_t = max(todo_t, key=lambda l: float(S @ self.task_vec[(active_sub, l)]))  # route (fine)
                tv = self.task_vec[(active_sub, active_t)]
                # work until this task crosses the achievement horizon
                while float(S @ tv) < self.tau and tick < self.max_ticks:
                    S = unit(S + self.alpha * (tv - S))
                    history.append({"tick": tick, "sub": offset_name(active_sub),
                                    "task": self.task_phrase[(active_sub, active_t)],
                                    "att": float(S @ tv)})
                    tick += 1
                task_done.add(active_t)
                task_order.append((active_t, tick))
            sub_done.add(active_sub)
            order.append({"sub": active_sub, "tasks": task_order, "done_tick": tick})
        return history, order, tick, len(sub_done)


def render(order, total_ticks, tau):
    blocks = ""
    for i, blk in enumerate(order, 1):
        name = offset_name(blk["sub"])
        tasks = ""
        for j, (local, t) in enumerate(blk["tasks"], 1):
            phrase = CG.TASKS[name][DIRECTIONS.index(local)]
            tasks += f"<li>{html.escape(phrase)} <span class=tk>@ tick {t}</span></li>"
        blocks += (f"<div class=sg><div class=sh><b>{i}. {html.escape(CG.SUBGOALS[name].split(':')[0])}</b>"
                   f"<span class=meta>subgoal attained @ tick {blk['done_tick']} · 8 tasks</span></div>"
                   f"<ol>{tasks}</ol></div>")
    page = f"""<!doctype html><html><head><meta charset=utf-8><title>recursive pursuit</title><style>
 body{{background:#0b1020;color:#dce6f7;font:13px/1.5 ui-monospace,Menlo,monospace;margin:0;padding:28px;max-width:920px}}
 h1{{font-size:18px;margin:0 0 4px}} .sub{{color:#8fa0c0;max-width:840px;margin-bottom:18px;line-height:1.55}}
 .sg{{background:#101a30;border:1px solid #26344f;border-radius:9px;padding:11px 15px;margin:0 0 12px}}
 .sh{{display:flex;justify-content:space-between;align-items:baseline}} .sh b{{color:#5fd39a;font-size:14px}}
 .meta{{color:#6f80a0;font-size:11px}} ol{{margin:8px 0 2px;padding-left:26px;color:#aab9d8}}
 li{{margin:2px 0}} .tk{{color:#6f80a0;font-size:11px}} code{{color:#f5c451}} b.k{{color:#f5c451}}
</style></head><body>
<h1>recursive pursuit — coarse-to-fine over the full Harada chart</h1>
<div class=sub>The state vector pursues the goal graph honouring its recursion: route to the nearest unattained
<b>subgoal</b>, descend and complete its eight <b>tasks</b> (each crossing the achievement horizon τ={tau},
attainment = cosine(state, task)), then ascend and reroute. <b class=k>{len(order)} subgoals · {sum(len(b['tasks']) for b in order)} tasks</b>
attained in <b class=k>{total_ticks} ticks</b>. The order within and across blocks is an emergent curriculum
through goal space — the same controller as <code>world/recognition_nav.py</code>, now recursive.</div>
{blocks}
</body></html>"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page)
    return OUT


def main():
    gv = CG.GroundedHaradaVectors()
    loop = RecursivePursuitLoop(gv)
    start = "starting fresh: intelligent ASCII art that can animate itself"
    history, order, ticks, n = loop.run(start)
    n_tasks = sum(len(b["tasks"]) for b in order)
    print(f"recursive pursuit from: “{start}”")
    print(f"horizon τ={loop.tau}  ·  {n}/8 subgoals, {n_tasks}/64 tasks attained in {ticks} ticks\n")
    for i, blk in enumerate(order, 1):
        name = offset_name(blk["sub"])
        print(f"{i}. {CG.SUBGOALS[name].split(':')[0]}  (done @ tick {blk['done_tick']})")
        for j, (local, t) in enumerate(blk["tasks"], 1):
            print(f"     {j}. {CG.TASKS[name][DIRECTIONS.index(local)]:<55} @ {t}")
    out = render(order, ticks, loop.tau)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
