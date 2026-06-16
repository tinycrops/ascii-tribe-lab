"""reason.py — a reasoning engine over the Harada goal graph.

The binding the project has been circling: treat the Harada decomposition the way
world/recognition_nav.py treats the recognition horizon. There, depth z is both a
navigation coordinate AND a position on the Platonic spectrum, and the reward's
ZERO-CONTOUR is the horizon. Here, the active objective is the reference point and
a *decision margin* over the goal graph plays the role of the recognition margin:

  state ──score 8 subgoals──▶ active subgoal (margin = top − runner-up)
        ──score its 8 tasks──▶ next action

The margin > 0 means the chosen objective clears the field — it is "above the
decision horizon", the goal-domain twin of band == 'alive'. This is the dynamic
the static chart lacked: a coarse-to-fine traversal (and the lateral subgoal ring
is exposed as a spectrum across sibling objectives, not just a parent→child tree).

Honest scope: HaradaVectors are still seeded-random (see README), so this
demonstrates the *traversal mechanism and its observability*, not grounded
meaning. Grounding the node vectors in a real critic (the corpus MiniLM index, or
a learned goal-attainment score) is the next step that makes the margin a measured
quantity like recognition_reward.

  python3 reason.py            # prints a reasoning trace, writes artifacts/reasoning_trace.html
"""
from __future__ import annotations
from dataclasses import dataclass
import html
import json
from pathlib import Path

import numpy as np

from harada import (
    DIRECTIONS, GoalNode, HaradaVectors, aliases, children, node_at,
    offset_name, subgoal_outer_label, xy_to_label,
)

HERE = Path(__file__).resolve().parent
OUT = HERE / "artifacts" / "reasoning_trace.html"


@dataclass
class Ranked:
    node: GoalNode
    score: float
    label: str


def _rank(vectors: HaradaVectors, state: np.ndarray, nodes) -> list[Ranked]:
    out = [Ranked(n, float(state @ vectors.encode(n)), aliases(n)[-1]) for n in nodes]
    out.sort(key=lambda r: -r.score)
    return out


def margin(ranked: list[Ranked]) -> float:
    """Decision margin = winner − runner-up. >0 ⇔ the choice clears the field
    (the goal-domain analogue of recognition_reward crossing its horizon)."""
    return ranked[0].score - ranked[1].score if len(ranked) > 1 else ranked[0].score


def reason(vectors: HaradaVectors, state: np.ndarray) -> dict:
    """Coarse-to-fine traversal of the goal graph from a state vector."""
    subgoals = [GoalNode("subgoal", d) for d in DIRECTIONS]
    sg_rank = _rank(vectors, state, subgoals)
    active = sg_rank[0].node
    task_rank = _rank(vectors, state, list(children(active)))
    chosen = task_rank[0].node
    return {
        "subgoals": sg_rank,
        "active": active,
        "subgoal_margin": margin(sg_rank),
        "tasks": task_rank,
        "chosen": chosen,
        "task_margin": margin(task_rank),
        "comparisons": len(sg_rank) + len(task_rank),
        "path": ("E5", subgoal_outer_label(active.parent), aliases(chosen)[-1]),
    }


def demo_state(vectors: HaradaVectors, target: GoalNode, noise: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return vectors.noisy_query(target, noise, rng)


# ── observable render ─────────────────────────────────────────────────────────
def _bars(ranked: list[Ranked], chosen_dir) -> str:
    lo = min(r.score for r in ranked)
    hi = max(r.score for r in ranked)
    span = (hi - lo) or 1.0
    rows = ""
    for r in ranked:
        frac = (r.score - lo) / span
        d = r.node.local if r.node.kind == "task" else r.node.parent
        name = offset_name(d)
        on = (d == chosen_dir)
        rows += (f"<div class=br><div class=bl>{html.escape(r.label)} "
                 f"<span class=nm>{name}</span></div>"
                 f"<div class=tk><div class='fl{' win' if on else ''}' "
                 f"style='width:{8+frac*88:.0f}%'>{r.score:+.3f}</div></div></div>")
    return rows


def render(vectors: HaradaVectors, state: np.ndarray, trace: dict, target: GoalNode, noise: float):
    # 9x9 chart, active block + chosen task highlighted
    active_parent = trace["active"].parent
    chosen = trace["chosen"]
    cells = ""
    for y in range(8, -1, -1):
        cells += "<tr>"
        for x in range(9):
            label = xy_to_label(x, y)
            node = node_at(label)
            cls = "c"
            if node.kind == "main":
                cls += " main"
            elif node == trace["active"]:
                cls += " active"
            elif node.kind == "subgoal":
                cls += " sub"
            if node.parent == active_parent and node.kind in ("subgoal", "task"):
                cls += " blk"
            if node == chosen:
                cls += " chosen"
            cells += f"<td class='{cls}'>{label}</td>"
        cells += "</tr>"

    tgt = aliases(target)[-1]
    path = " → ".join(trace["path"])
    page = f"""<!doctype html><html><head><meta charset=utf-8><title>harada reasoning trace</title><style>
 body{{background:#0b1020;color:#dce6f7;font:13px/1.5 ui-monospace,Menlo,monospace;margin:0;padding:28px;max-width:980px}}
 h1{{font-size:18px;margin:0 0 4px}} .sub{{color:#8fa0c0;max-width:820px;margin-bottom:18px;line-height:1.55}}
 .wrap{{display:flex;gap:26px;flex-wrap:wrap}} table{{border-collapse:collapse}}
 td.c{{width:40px;height:40px;text-align:center;border:1px solid #26344f;color:#6f80a0;font-size:12px}}
 td.blk{{background:#13203a;color:#aab9d8}} td.sub{{color:#dce6f7}}
 td.main{{background:#234047;color:#fff;font-weight:700}}
 td.active{{background:#2a3f5c;color:#f5c451;font-weight:700;outline:2px solid #f5c451;outline-offset:-2px}}
 td.chosen{{background:#3a1f49;color:#ef79b9;font-weight:700;outline:2px solid #ef79b9;outline-offset:-2px}}
 h2{{font-size:13px;color:#8fa0c0;margin:18px 0 8px}}
 .br{{display:flex;align-items:center;gap:10px;margin:4px 0}} .bl{{width:120px;color:#aab9d8;font-size:11px}}
 .nm{{color:#6f80a0}} .tk{{flex:1;background:#101a30;border:1px solid #26344f;border-radius:5px;height:18px}}
 .fl{{height:100%;background:linear-gradient(90deg,#1d2f50,#58d6e7);border-radius:4px;color:#04121a;
      font-size:10px;font-weight:700;display:flex;align-items:center;justify-content:flex-end;padding-right:6px}}
 .fl.win{{background:linear-gradient(90deg,#3a6,#f5c451);color:#1a1400}}
 .kpi{{background:#101a30;border:1px solid #26344f;border-radius:8px;padding:9px 13px;display:inline-block;margin:0 10px 10px 0}}
 .kpi b{{color:#fff;font-size:15px}} .ok{{color:#5fd39a}} .bad{{color:#ef7979}} code{{color:#f5c451}}
</style></head><body>
<h1>Harada reasoning trace — coarse-to-fine goal navigation</h1>
<div class=sub>A state vector (a noisy blend pointing near goal <code>{html.escape(tgt)}</code>, noise {noise}) is reasoned
over the goal graph: rank the 8 subgoals, commit to the strongest (<b>{html.escape(trace['path'][1])}</b>,
the {offset_name(active_parent)} objective), then rank its 8 tasks and choose. The <b>decision margin</b> (winner −
runner-up) is the goal-domain twin of <code>recognition_reward</code>: &gt; 0 means the choice clears the field —
above the decision horizon. The subgoal ring below is a <b>spectrum across sibling objectives</b>, not just a tree.</div>
<div>
 <span class=kpi>path <b>{html.escape(path)}</b></span>
 <span class=kpi>recovered target <b class="{'ok' if trace['chosen']==target else 'bad'}">{ '✓ yes' if trace['chosen']==target else '✗ no'}</b></span>
 <span class=kpi>subgoal margin <b>{trace['subgoal_margin']:+.3f}</b></span>
 <span class=kpi>task margin <b>{trace['task_margin']:+.3f}</b></span>
 <span class=kpi>comparisons <b>{trace['comparisons']}</b> <span class=nm>(flat=64)</span></span>
</div>
<div class=wrap>
 <div><h2>the chart (active block gold, chosen task pink)</h2><table>{cells}</table></div>
 <div style=flex:1;min-width:340px>
  <h2>subgoal ring — spectrum across the 8 objectives</h2>{_bars(trace['subgoals'], active_parent)}
  <h2>tasks under the active subgoal</h2>{_bars(trace['tasks'], chosen.local)}
 </div>
</div>
</body></html>"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page)
    return OUT


def main():
    vectors = HaradaVectors()
    target = GoalNode("task", (1, 0), (0, 1))      # east subgoal, north task
    noise = 1.0
    state = demo_state(vectors, target, noise, seed=7)
    trace = reason(vectors, state)
    print(f"target   {aliases(target)[-1]}  ({offset_name(target.parent)} subgoal / {offset_name(target.local)} task)")
    print(f"path     {' → '.join(trace['path'])}")
    print(f"recovered {'YES' if trace['chosen']==target else 'NO'}  "
          f"| subgoal margin {trace['subgoal_margin']:+.3f}  task margin {trace['task_margin']:+.3f}  "
          f"| {trace['comparisons']} comparisons (flat=64)")
    print("subgoal ring:")
    for r in trace["subgoals"]:
        flag = "  ◀ active" if r.node == trace["active"] else ""
        print(f"  {r.label:>3} {offset_name(r.node.parent):<10} {r.score:+.3f}{flag}")
    out = render(vectors, state, trace, target, noise)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
