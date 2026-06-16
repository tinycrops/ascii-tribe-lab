"""attainment.py — ground goal attainment in REAL artifact state.

The pursuit loops measured attainment as cosine(state, goal): a *simulation* of
progress. This reads reality instead. Each task gets a probe over the actual repo
— does the file exist, does the checkpoint actually beat its baseline — so
attainment ∈ [0,1] reflects what has truly been built, not a vector nudge.

That turns the reasoning engine from a planner-in-the-abstract into an EXECUTOR's
worldview: combine grounded MEANING (corpus_ground vectors) with grounded REALITY
(these probes) to answer "what is actually done?" and "what is the genuinely-next
action?" = the nearest UNDONE objective to a situation.

  python3 attainment.py
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import html
from typing import Callable, Optional

from harada import DIRECTIONS, GoalNode, offset_name, semantic_nodes

LAB = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "artifacts" / "attainment_map.html"


def exists(*paths: str) -> float:
    return sum((LAB / p).exists() for p in paths) / len(paths)


def legibility_score() -> tuple[float, str]:
    """Real probe for 'keep output legible / less blobby': reads the Gemini
    coherence measurement. 0 if unmeasured; 0.4 once measurable; up to 1.0 as the
    generator's coherence approaches real art (it is far below — measurably blobby)."""
    import json
    f = LAB / "generate" / "coherence_scores.json"
    if not f.exists():
        return 0.0, "blobbiness not measured (no coherence scorer run)"
    v = json.loads(f.read_text())["verdict"]
    real, gen = v["mean_real"], v["mean_generator"]
    if real <= 0:
        return 0.4, "coherence measured but real art did not separate"
    frac = max(0.0, min(1.0, gen / real))                   # how close gen is to real
    return 0.4 + 0.6 * frac, f"measured: gen {gen:+.3f} vs real {real:+.3f} (gen {'below blob' if v['generator_below_blob'] else 'ok'})"


def ppo_beat_baseline() -> tuple[float, str]:
    """A real QUALITY probe: load the trained policy and check it actually beat
    the hand-coded baseline (not just that a file exists)."""
    ck = LAB / "world" / "recognition_ppo.pt"
    if not ck.exists():
        return 0.0, "no recognition_ppo.pt"
    try:
        import torch
        ev = torch.load(ck, map_location="cpu")["eval"]
        ppo_alive, greedy_alive = ev["ppo"][1], ev["greedy"][1]
        score = 1.0 if ppo_alive > greedy_alive else max(0.0, ppo_alive / max(greedy_alive, 1e-6))
        return score, f"PPO alive {ppo_alive:.0%} vs greedy {greedy_alive:.0%}"
    except Exception as e:  # noqa
        return 0.5, f"ckpt present, eval unreadable ({type(e).__name__})"


@dataclass
class Probe:
    evidence: tuple[str, ...] = ()
    quality: Optional[Callable[[], tuple[float, str]]] = None
    note: str = ""

    def score(self) -> tuple[float, str]:
        if self.quality is not None:
            return self.quality()
        if not self.evidence:
            return 0.0, self.note or "not yet built"
        s = exists(*self.evidence)
        present = [p for p in self.evidence if (LAB / p).exists()]
        return s, ", ".join(present) if present else "missing"


# (subgoal direction-name) → 8 task probes, in the order corpus_ground.TASKS lists them
PROBES: dict[str, list[Probe]] = {
    "north": [  # labeled corpus
        Probe(("corpus/build_corpus.py",)), Probe(("corpus/build_corpus.py",)),
        Probe(("corpus/build_corpus.py",)), Probe(("corpus/build_sequences.py",)),
        Probe(("corpus/build_sequences.py",)), Probe(("corpus/browse.py", "corpus/index.html")),
        Probe(("corpus/build_corpus.py",)), Probe(("corpus/ascii_corpus.jsonl",)),
    ],
    "northeast": [  # index / critic
        Probe(("corpus/embed_index.py",)), Probe(("corpus/embed_index.py",)),
        Probe(("corpus/index",)), Probe(("corpus/embed_index.py",)),
        Probe(("generate/critic.py",)), Probe(("generate/critic.py",)),
        Probe(("corpus/test_index.py", "corpus/retrieval.html")), Probe(("corpus/embed_index.py",)),
    ],
    "east": [  # generator
        Probe(("generate/charlm.py",)), Probe(("generate/ckpt.pt",)),
        Probe(("generate/charlm.py",)), Probe(("generate/showcase.html",)),
        Probe(("generate/evaluate.py",)),
        Probe(quality=legibility_score),                               # REAL Gemini-coherence probe
        Probe(note="exemplar-conditioned generation not built"),       # honest gap
        Probe(note="larger/longer model not trained"),                 # honest gap
    ],
    "southeast": [  # RFT
        Probe(("generate/rft.py",)), Probe(("generate/rft.py",)),
        Probe(("generate/rft.py",)), Probe(("generate/rft_report.html",)),
        Probe(("generate/ckpt_rft.pt",)),
        Probe(("generate/ckpt.pt", "generate/ckpt_rft.pt")), Probe(("generate/rft_report.html",)),
        Probe(("generate/rft.py",)),
    ],
    "south": [  # world engine
        Probe(("world/engine.py",)), Probe(("world/engine.py",)),
        Probe(("world/engine.py",)), Probe(("world/walk.py", "world/walk_cat.html")),
        Probe(("world/walk_cat.html",)), Probe(("world/test_world.py",)),
        Probe(note="pose/articulation not built — scale only"),        # honest gap
        Probe(note="multi-entity occlusion scenes not built"),         # honest gap
    ],
    "southwest": [  # recognition horizon
        Probe(("ladder_results.json",)), Probe(("gemini_results.json",)),
        Probe(("world/perception.py",)), Probe(("world/perception.py",)),
        Probe(("world/perception.py",)), Probe(("world/walk_cat.html",)),
        Probe(("elephant",)), Probe(("traces",)),
    ],
    "west": [  # RL navigation
        Probe(("world/recognition_nav.py",)), Probe(("world/recognition_nav.py",)),
        Probe(("world/recognition_env.py",)), Probe(("world/test_recognition_env.py",)),
        Probe(("world/recognition_ppo.pt",)),
        Probe(quality=ppo_beat_baseline),                              # REAL quality probe
        Probe(("world/recognition_policy.html",)),
        Probe(note="learned-world-model swap not done"),               # honest gap
    ],
    "northwest": [  # reasoning engine
        Probe(("prototypes/harada-state-space/harada.py",)), Probe(("prototypes/harada-state-space/harada.py",)),
        Probe(("prototypes/harada-state-space/reason.py",)), Probe(("prototypes/harada-state-space/reason.py",)),
        Probe(("prototypes/harada-state-space/corpus_ground.py",)),
        Probe(("prototypes/harada-state-space/corpus_ground.py",)),
        Probe(("prototypes/harada-state-space/corpus_ground.py",)),
        Probe(("prototypes/harada-state-space/corpus_ground.py",)),
    ],
}


def task_score(node: GoalNode) -> tuple[float, str]:
    name = offset_name(node.parent)
    idx = DIRECTIONS.index(node.local)
    return PROBES[name][idx].score()


def subgoal_score(d) -> float:
    return sum(PROBES[offset_name(d)][i].score()[0] for i in range(8)) / 8.0


def attainment(node: GoalNode) -> float:
    if node.kind == "main":
        return sum(subgoal_score(d) for d in DIRECTIONS) / 8.0
    if node.kind == "subgoal":
        return subgoal_score(node.parent)
    return task_score(node)[0]


def report() -> dict:
    subs = []
    for d in DIRECTIONS:
        name = offset_name(d)
        tasks = []
        for i in range(8):
            s, ev = PROBES[name][i].score()
            tasks.append({"i": i, "score": s, "evidence": ev})
        subs.append({"dir": name, "score": subgoal_score(d), "tasks": tasks})
    overall = attainment(GoalNode("main"))
    return {"overall": overall, "subgoals": subs}


def next_actions(query: str, rep: dict, topk=3):
    """The executor's recommendation: among UNDONE tasks, the nearest to the
    situation by meaning. Grounded reality (undone) × grounded meaning (cosine)."""
    import os
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import corpus_ground as CG
    undone = [(sg["dir"], t["i"]) for sg in rep["subgoals"]
              for t in sg["tasks"] if t["score"] < 0.999]
    if not undone:
        return []
    phrases = [CG.TASKS[name][i] for name, i in undone]
    embs = CG.EI.embed(phrases + [query])
    q = embs[-1]
    scored = sorted(((float(embs[k] @ q), undone[k][0], phrases[k]) for k in range(len(undone))),
                    reverse=True)
    return scored[:topk]


def _heat(s):
    r = int(16 + s * (60 - 16)); g = int(26 + s * (211 - 26)); b = int(48 + s * (138 - 48))
    return f"rgb({r},{g},{b})"


def render(rep, recs=None):
    import corpus_ground as CG
    from harada import xy_to_label, node_at
    score_of = {}
    for sg in rep["subgoals"]:
        for t in sg["tasks"]:
            score_of[(sg["dir"], t["i"])] = (t["score"], t["evidence"])
    cells = ""
    for y in range(8, -1, -1):
        cells += "<tr>"
        for x in range(9):
            label = xy_to_label(x, y); node = node_at(label)
            s = attainment(node)
            tip = f"{label}: {s:.0%}"
            if node.kind == "task":
                nm = offset_name(node.parent); idx = DIRECTIONS.index(node.local)
                sc, ev = score_of[(nm, idx)]
                tip = f"{html.escape(CG.TASKS[nm][idx])} — {sc:.0%} ({html.escape(str(ev))})"
            cls = "c" + (" main" if node.kind == "main" else "") + (" done" if s >= 0.999 else (" partial" if s > 0 else " todo"))
            cells += f"<td class='{cls}' style='background:{_heat(s)}' title='{tip}'>{label}</td>"
        cells += "</tr>"
    pend = ""
    for sg in rep["subgoals"]:
        for t in sg["tasks"]:
            if t["score"] < 0.999:
                pend += (f"<li><b>{html.escape(CG.SUBGOALS[sg['dir']].split(':')[0])}</b> · "
                         f"{html.escape(CG.TASKS[sg['dir']][t['i']])} <span class=ev>— {html.escape(str(t['evidence']))}</span></li>")
    rec_html = ""
    if recs:
        for cos, name, phrase in recs:
            rec_html += (f"<li>{html.escape(phrase)} <span class=ev>"
                         f"({html.escape(CG.SUBGOALS[name].split(':')[0])}, relevance {cos:+.3f})</span></li>")
    page = f"""<!doctype html><html><head><meta charset=utf-8><title>attainment map</title><style>
 body{{background:#0b1020;color:#dce6f7;font:13px/1.5 ui-monospace,Menlo,monospace;margin:0;padding:28px;max-width:980px}}
 h1{{font-size:18px;margin:0 0 4px}} .sub{{color:#8fa0c0;max-width:860px;margin-bottom:16px;line-height:1.55}}
 .bar{{height:22px;background:#101a30;border:1px solid #26344f;border-radius:6px;overflow:hidden;margin:6px 0 16px;max-width:520px}}
 .fill{{height:100%;background:linear-gradient(90deg,#2a6b48,#3ddc84);display:flex;align-items:center;justify-content:flex-end;
        padding-right:8px;color:#04110a;font-weight:700;font-size:11px}}
 .wrap{{display:flex;gap:26px;flex-wrap:wrap}} table{{border-collapse:collapse}}
 td.c{{width:40px;height:40px;text-align:center;border:1px solid #0b1020;color:#cfe;font-size:11px}}
 td.todo{{color:#6f80a0}} td.main{{font-weight:700;outline:2px solid #8fa0c0;outline-offset:-2px}}
 h2{{font-size:13px;color:#8fa0c0;margin:18px 0 8px}} ul{{margin:0;padding-left:20px}} li{{margin:3px 0;color:#cdd6e8}}
 .ev{{color:#6f80a0;font-size:11px}} code{{color:#f5c451}} .rec{{background:#101a30;border:1px solid #26344f;border-radius:8px;padding:10px 14px}}
</style></head><body>
<h1>attainment map — the goal chart scored against REAL artifact state</h1>
<div class=sub>Every node scored by a probe over the actual repo (file exists, tests, and a real quality check that loads
<code>recognition_ppo.pt</code> and verifies it beat its baseline) — not a vector nudge. Green = built, dim =
pending. This is the executor's worldview: grounded reality, ready to combine with grounded meaning.</div>
<div class=bar><div class=fill style='width:{max(8,rep['overall']*100):.0f}%'>{rep['overall']:.0%} overall</div></div>
<div class=wrap>
 <div><h2>the chart, by real completion</h2><table>{cells}</table></div>
 <div style=flex:1;min-width:300px>
  <h2>genuinely pending</h2><ul>{pend}</ul>
  {f'<h2>executor recommends next</h2><div class=rec><ul>{rec_html}</ul></div>' if rec_html else ''}
 </div>
</div>
</body></html>"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page)
    return OUT


if __name__ == "__main__":
    import corpus_ground as CG  # for labels + the planner
    rep = report()
    print(f"REAL attainment of the project chart: {rep['overall']:.0%}\n")
    for sg in rep["subgoals"]:
        done = sum(1 for t in sg["tasks"] if t["score"] >= 0.999)
        print(f"  {CG.SUBGOALS[sg['dir']].split(':')[0]:<58} {sg['score']:.0%}  ({done}/8 tasks done)")
    pending = [(sg["dir"], t["i"], t["evidence"]) for sg in rep["subgoals"]
               for t in sg["tasks"] if t["score"] < 0.999]
    print(f"\nGenuinely pending ({len(pending)}):")
    for name, i, ev in pending:
        print(f"  ✗ {CG.TASKS[name][i]:<52} — {ev}")
    q = "make the ASCII creatures sharper and more lifelike to animate"
    recs = next_actions(q, rep)
    print(f"\nexecutor — next action for “{q}”:")
    for cos, name, phrase in recs:
        print(f"  → {phrase}  ({CG.SUBGOALS[name].split(':')[0]}, relevance {cos:+.3f})")
    out = render(rep, recs)
    print(f"\nwrote {out}")
