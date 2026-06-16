"""corpus_ground.py — ground the Harada node vectors in the corpus critic.

reason.py demonstrated the traversal mechanism, but on seeded-RANDOM vectors:
margins were synthetic. Here the node vectors become MEASURED. Each goal node is
given real text and embedded with the SAME local MiniLM space the corpus critic
uses to score ASCII art (corpus/embed_index.py). So:

  * the decision margin is now a real semantic cosine, not a random dot product;
  * a free-text *situation* can be embedded and reasoned to the right objective;
  * goals and ASCII artifacts live in ONE space (the index that retrieves a
    drawing for a label also places a goal) — the unification reason.py promised.

The chart we ground is the project's own goal decomposition (main + 8 workstream
subgoals + 8 tasks each), so the demo reasons about *this* project.

  HF_HUB_OFFLINE=1 python3 corpus_ground.py
"""
from __future__ import annotations
import os, sys
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import html
from pathlib import Path
import numpy as np

LAB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LAB / "corpus"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import embed_index as EI                      # the corpus critic's embedder
from harada import (DIRECTIONS, GoalNode, aliases, offset_name, semantic_nodes,
                    subgoal_outer_label)
import reason as R

OUT = Path(__file__).resolve().parent / "artifacts" / "grounded_reasoning.html"

MAIN = "Build a system that embodies and animates itself through intelligent ASCII drawings in a pseudo-3D world."

# 8 workstream subgoals keyed by compass direction (the 8 cells around E5)
SUBGOALS = {
    "north":     "A labeled ASCII corpus: pair drawings with descriptions at scale.",
    "northeast": "A meaning-addressable embedding index and critic over the corpus.",
    "east":      "A generator that draws ASCII art from a text label.",
    "southeast": "A self-improvement loop that fine-tunes the generator on its own best output.",
    "south":     "A pseudo-3D world engine that embodies a drawing across depth.",
    "southwest": "A measured recognition horizon from brain-encoder and embedder perception.",
    "west":      "A reinforcement-learning agent that navigates to stay recognizable.",
    "northwest": "A reasoning engine that navigates a goal graph to the active objective.",
}

TASKS = {
    "north": ["unify the apehex, mrzjy and jdpressman datasets into one schema",
              "normalize art metrics: width, height, glyph count, density",
              "extract subject labels, captions and drawing prompts",
              "build animation sequences from multi-view subjects",
              "separate real labels from drawing-arrow annotation sheets",
              "browse and sample the corpus observably",
              "regenerate the corpus from sources on demand",
              "grow from one amoeba to 150k labeled depictions"],
    "northeast": ["embed every label key with the local MiniLM model",
                  "embed every drawing as text into the shared space",
                  "store float16 vectors and ids for fast nearest search",
                  "retrieve the nearest real drawing for any description",
                  "score art against a label via its art-prototype",
                  "avoid the weak art-to-text cross direction",
                  "validate retrieval quality per subject",
                  "run the embedder offline on the 6GB GPU"],
    "east": ["frame training examples as label then art",
             "train a small character transformer on the drawings",
             "prime with a label and autoregress the art",
             "sample candidates across several temperatures",
             "select the best of N samples with the critic",
             "keep the output legible instead of blobby",
             "condition generation on retrieved exemplars",
             "scale the model size and training steps"],
    "southeast": ["generate many candidate drawings per label",
                  "score every candidate with the index critic",
                  "keep the top samples above a quality floor",
                  "fine-tune the generator on the accepted set",
                  "evaluate on a held-out label set",
                  "guard against reward hacking by tracking diversity",
                  "iterate rounds of expert iteration",
                  "keep base and tuned checkpoints separate"],
    "south": ["project depth into ASCII character resolution",
              "rasterize a source drawing into a sprite",
              "blit sprites transparently in painter's order",
              "walk an avatar through depth toward the camera",
              "emit self-contained playable HTML pages",
              "keep every rendered frame printable and inspectable",
              "add pose and articulation, not just scaling",
              "compose multi-entity scenes with occlusion"],
    "southwest": ["probe the TRIBE animate signal across resolution",
                  "probe the Gemini subject-margin across resolution",
                  "interpolate both signals over a depth ladder",
                  "label each view alive, uncanny or dissolved",
                  "read thresholds from measured data, not invented",
                  "find where the brain and the embedder disagree",
                  "add new subjects from their measured ladder files",
                  "reuse cached perception traces"],
    "west": ["make depth a navigation coordinate",
             "define a reward whose zero contour is the horizon",
             "build a homeostatic stay-recognizable environment",
             "verify a learnable gradient against random play",
             "train PPO on the puffer reinforcement-learning box",
             "beat the hand-coded baseline policy",
             "render the trained policy as an ASCII animation",
             "swap the analytic dynamics for a learned world model"],
    "northwest": ["treat the Harada chart as a recursive quotient graph",
                  "encode goal nodes compositionally",
                  "retrieve objectives coarse-to-fine",
                  "expose the lateral ring of sibling subgoals",
                  "ground the node vectors in the corpus critic",
                  "make the decision margin a measured quantity",
                  "route a free-text situation to the right objective",
                  "unify goals and artifacts in one embedding space"],
}


def node_text(node: GoalNode) -> str:
    if node.kind == "main":
        return MAIN
    pname = offset_name(node.parent)
    if node.kind == "subgoal":
        return SUBGOALS[pname]
    # task: local offset selects which of the 8 tasks under the subgoal
    idx = DIRECTIONS.index(node.local)
    return f"{SUBGOALS[pname]} Specifically: {TASKS[pname][idx]}"


class GroundedHaradaVectors:
    """Same .encode interface reason.py expects, but vectors are MiniLM
    embeddings of real goal text — measured, not seeded-random."""

    def __init__(self):
        self.nodes = semantic_nodes()
        texts = [node_text(n) for n in self.nodes]
        embs = EI.embed(texts)                          # (73, 384), L2-normalized
        self._vec = {n.key: embs[i] for i, n in enumerate(self.nodes)}

    def encode(self, node: GoalNode) -> np.ndarray:
        return self._vec[node.key]

    def embed_state(self, text: str) -> np.ndarray:
        return EI.embed([text])[0]


# ── observable render ─────────────────────────────────────────────────────────
def _ring_bars(ranked, active_parent) -> str:
    lo = min(r.score for r in ranked); hi = max(r.score for r in ranked)
    span = (hi - lo) or 1.0
    rows = ""
    for r in ranked:
        frac = (r.score - lo) / span
        name = offset_name(r.node.parent)
        on = (r.node.parent == active_parent)
        rows += (f"<div class=br><div class=bl>{html.escape(SUBGOALS[name].split(':')[0])}</div>"
                 f"<div class=tk><div class='fl{' win' if on else ''}' style='width:{8+frac*88:.0f}%'>"
                 f"{r.score:+.3f}</div></div></div>")
    return rows


def render(cards):
    body = ""
    for c in cards:
        body += (f"<div class=card><div class=q>“{html.escape(c['query'])}”</div>"
                 f"<div class=route>→ <b>{html.escape(c['subgoal'])}</b> "
                 f"<span class=m>(cosine {c['sg_score']:+.3f}, margin {c['sg_margin']:+.3f})</span></div>"
                 f"<div class=route2>↳ task: {html.escape(c['task'])} "
                 f"<span class=m>(cosine {c['task_score']:+.3f})</span></div>"
                 f"<div class=ring>{c['ring']}</div></div>")
    page = f"""<!doctype html><html><head><meta charset=utf-8><title>grounded Harada reasoning</title><style>
 body{{background:#0b1020;color:#dce6f7;font:13px/1.5 ui-monospace,Menlo,monospace;margin:0;padding:28px;max-width:940px}}
 h1{{font-size:18px;margin:0 0 4px}} .sub{{color:#8fa0c0;max-width:840px;margin-bottom:20px;line-height:1.55}}
 .card{{background:#101a30;border:1px solid #26344f;border-radius:9px;padding:14px 16px;margin:0 0 14px}}
 .q{{color:#f5c451;font-size:14px;margin-bottom:8px}} .route{{margin:3px 0}} .route2{{color:#aab9d8;margin:3px 0 9px}}
 .route b{{color:#5fd39a}} .m{{color:#6f80a0;font-size:11px}}
 .br{{display:flex;align-items:center;gap:10px;margin:3px 0}} .bl{{width:230px;color:#9eb0cc;font-size:11px}}
 .tk{{flex:1;background:#0b1426;border:1px solid #26344f;border-radius:5px;height:16px}}
 .fl{{height:100%;background:linear-gradient(90deg,#1d2f50,#58d6e7);border-radius:4px;color:#04121a;font-size:10px;
      font-weight:700;display:flex;align-items:center;justify-content:flex-end;padding-right:6px}}
 .fl.win{{background:linear-gradient(90deg,#3a6,#f5c451);color:#1a1400}} code{{color:#f5c451}}
</style></head><body>
<h1>Harada reasoning, grounded in the corpus critic</h1>
<div class=sub>The 73 goal nodes are embedded with the <b>same local MiniLM space the corpus index uses to score
ASCII art</b> (<code>corpus/embed_index.py</code>). A free-text situation is embedded and reasoned over the
goal graph: the decision margin is now a <b>measured semantic cosine</b>, not a random dot product. Each card
shows the routed subgoal + task and the <b>subgoal ring as a spectrum of measured relevance</b> — the
goal-domain twin of the recognition-horizon margin.</div>
{body}
</body></html>"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page)
    return OUT


QUERIES = [
    "the generated cats come out as blurry blobs of dots; make them sharper and more legible",
    "we have 150k drawings but I cannot find the ones matching a description",
    "the creature stops looking alive when it moves far from the camera",
    "train an agent that learns to keep the avatar recognizable",
    "the brain encoder and the embedder disagree about whether the drawing is alive",
    "decide which objective to pursue next given my situation",
]


def main():
    gv = GroundedHaradaVectors()
    cards = []
    print("grounded routing (measured MiniLM cosines):\n")
    for q in QUERIES:
        state = gv.embed_state(q)
        t = R.reason(gv, state)
        pname = offset_name(t["active"].parent)
        idx = DIRECTIONS.index(t["chosen"].local)
        card = {
            "query": q,
            "subgoal": SUBGOALS[pname],
            "sg_score": t["subgoals"][0].score, "sg_margin": t["subgoal_margin"],
            "task": TASKS[pname][idx], "task_score": t["tasks"][0].score,
            "ring": _ring_bars(t["subgoals"], t["active"].parent),
        }
        cards.append(card)
        print(f"  “{q[:54]}…”\n    → {SUBGOALS[pname].split(':')[0]}  "
              f"(cos {t['subgoals'][0].score:+.3f}, margin {t['subgoal_margin']:+.3f})")
        print(f"    ↳ {TASKS[pname][idx]}  (cos {t['tasks'][0].score:+.3f})\n")
    out = render(cards)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
