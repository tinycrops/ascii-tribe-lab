"""pursue.py — the reasoning engine as a closed pursue→measure→reroute loop.

corpus_ground.py made routing a one-shot, measured decision. This makes it a
*dynamic*, closing the loop the same way world/recognition_nav.py does:

  recognition-nav            pursuit loop (this file)
  --------------------       ------------------------------
  navigate depth z           navigate the goal graph
  reward = recognition       attainment = cosine(state, goal)
  band 'alive' when reward>0 goal 'attained' when attainment ≥ τ  (the horizon)
  hold against drift         reroute when the active goal is attained

Each tick: route to the nearest UNATTAINED subgoal, do work (move the state
vector toward it), measure attainment, mark any goal that crossed the horizon,
reroute. Because the grounded subgoal vectors are semantically correlated, the
order the loop completes them in is an emergent curriculum through goal space —
a greedy nearest-neighbour tour seeded from the starting situation.

  HF_HUB_OFFLINE=1 python3 pursue.py
"""
from __future__ import annotations
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import html
from pathlib import Path
import numpy as np

from harada import DIRECTIONS, GoalNode, offset_name, unit
import corpus_ground as CG

OUT = Path(__file__).resolve().parent / "artifacts" / "pursuit_loop.html"


class PursuitLoop:
    def __init__(self, gv: CG.GroundedHaradaVectors, alpha=0.3, tau=0.9, max_ticks=80):
        self.gv = gv
        self.alpha = alpha          # how much "work" moves the state per tick
        self.tau = tau              # the achievement horizon (attainment threshold)
        self.max_ticks = max_ticks
        self.vec = {d: gv.encode(GoalNode("subgoal", d)) for d in DIRECTIONS}

    def run(self, start_text: str):
        S = self.gv.embed_state(start_text)
        attained: set = set()
        history, order = [], []
        for tick in range(self.max_ticks):
            todo = [d for d in DIRECTIONS if d not in attained]
            if not todo:
                break
            active = max(todo, key=lambda d: float(S @ self.vec[d]))   # route / reroute
            S = unit(S + self.alpha * (self.vec[active] - S))          # do work
            atts = {d: float(S @ self.vec[d]) for d in DIRECTIONS}     # measure all
            newly = []
            for d in todo:
                if atts[d] >= self.tau:                                # crossed the horizon
                    attained.add(d); newly.append(d); order.append((offset_name(d), tick))
            history.append({"tick": tick, "active": active,
                            "attainment": atts[active], "margin": atts[active] - self.tau,
                            "atts": {offset_name(k): v for k, v in atts.items()},
                            "newly": [offset_name(d) for d in newly],
                            "n_attained": len(attained)})
        return history, order, len(attained)


# ── observable render: an attainment heatmap of the whole pursuit ──────────────
def _heat(v, lo=0.2, hi=1.0):
    t = max(0.0, min(1.0, (v - lo) / (hi - lo)))
    r = int(16 + t * (88 - 16)); g = int(26 + t * (214 - 26)); b = int(48 + t * (231 - 48))
    return f"rgb({r},{g},{b})"


def render(history, order, tau):
    names = [offset_name(d) for d in DIRECTIONS]
    cross = {n: t for n, t in order}
    rows = ""
    for n in names:
        cells = ""
        for h in history:
            v = h["atts"][n]
            active = (offset_name(h["active"]) == n)
            crossed = (cross.get(n) == h["tick"])
            style = f"background:{_heat(v)}"
            cls = "cell" + (" act" if active else "") + (" cross" if crossed else "")
            cells += f"<td class='{cls}' style='{style}' title='{v:+.3f}'></td>"
        done = f"✓ tick {cross[n]}" if n in cross else "—"
        short = html.escape(CG.SUBGOALS[n].split(":")[0])
        rows += f"<tr><th>{short}</th>{cells}<td class=done>{done}</td></tr>"
    curriculum = " → ".join(f"{html.escape(CG.SUBGOALS[n].split(':')[0])}" for n, _ in order)
    page = f"""<!doctype html><html><head><meta charset=utf-8><title>pursuit loop</title><style>
 body{{background:#0b1020;color:#dce6f7;font:13px/1.5 ui-monospace,Menlo,monospace;margin:0;padding:28px;max-width:1040px}}
 h1{{font-size:18px;margin:0 0 4px}} .sub{{color:#8fa0c0;max-width:860px;margin-bottom:18px;line-height:1.55}}
 table{{border-collapse:collapse}} th{{text-align:right;padding-right:10px;color:#aab9d8;font-weight:600;font-size:11px;white-space:nowrap}}
 td.cell{{width:13px;height:18px;border:1px solid #0b1020}}
 td.act{{outline:1px solid #f5c451;outline-offset:-1px}} td.cross{{outline:2px solid #ef79b9;outline-offset:-2px}}
 td.done{{padding-left:10px;color:#5fd39a;font-size:11px;white-space:nowrap}}
 .leg{{color:#6f80a0;font-size:11px;margin-top:10px}} code{{color:#f5c451}} b{{color:#5fd39a}}
 .cur{{margin:14px 0;padding:11px 13px;background:#101a30;border:1px solid #26344f;border-radius:8px}}
</style></head><body>
<h1>pursuit loop — the reasoning engine, closed</h1>
<div class=sub>A state vector pursues the goal graph. Each column is a tick; each row a subgoal; cell brightness =
<b>measured attainment</b> cosine(state, goal). The agent routes to the nearest unattained subgoal (gold outline =
active that tick), does work (moves the state toward it), and when attainment crosses the <b>achievement horizon</b>
τ={tau} (pink outline) the goal is done and the agent <b>reroutes</b>. Attainment is the goal-domain twin of
<code>recognition_reward</code>; τ is its zero-contour. The completion order is an emergent curriculum through goal
space — note how pursuing one objective lifts its semantic neighbours.</div>
<div class=cur><b>discovered curriculum:</b> {curriculum}</div>
<table>{rows}</table>
<div class=leg>gold = active this tick · pink = crossed the achievement horizon · brighter = higher attainment</div>
</body></html>"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page)
    return OUT


def main():
    gv = CG.GroundedHaradaVectors()
    loop = PursuitLoop(gv)
    start = "starting fresh: I want intelligent ASCII art that can animate itself"
    history, order, n = loop.run(start)
    print(f"pursuit from: “{start}”")
    print(f"horizon τ={loop.tau}  ·  {n}/8 subgoals attained in {len(history)} ticks\n")
    print("discovered curriculum (completion order):")
    for i, (name, tick) in enumerate(order, 1):
        print(f"  {i}. {CG.SUBGOALS[name].split(':')[0]:<58} attained @ tick {tick}")
    out = render(history, order, loop.tau)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
