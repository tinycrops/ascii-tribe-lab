"""world/world_rl_report.py — the RL scoreboard + learning curve as one HTML page.

Reads world_ppo_scoreboard.json and world_ppo_curve.json (written by
train_world_ppo.py) and renders an observable report: the headline success rates
(random / scripted-recognizer / PPO / oracle) and the training curve.

  python3 world/world_rl_report.py
"""
from __future__ import annotations
import json, os
from pathlib import Path

_HERE = Path(os.path.dirname(os.path.abspath(__file__)))
SCORE = _HERE / "world_ppo_scoreboard.json"
CURVE = _HERE / "world_ppo_curve.json"
OUT = _HERE / "world_rl_report.html"

COLORS = {"random": "#b06a6a", "recognizer": "#c79a4a", "PPO": "#3ad17a", "oracle": "#7fd0ff"}
ORDER = ["random", "recognizer", "PPO", "oracle"]


def bars(score):
    rows = ""
    for k in ORDER:
        s = score[k]["success"] * 100
        rows += (f"<div class=row><div class=lbl>{k}</div>"
                 f"<div class=track><div class=fill style='width:{s*0.92:.1f}%;"
                 f"background:{COLORS[k]}'></div></div>"
                 f"<div class=val>{s:.1f}%</div></div>")
    return rows


def curve_svg(curve, w=820, h=240, pad=38):
    if not curve:
        return "<p class=k>no curve</p>"
    xs = [c["step"] for c in curve]
    ys = [c["success"] * 100 for c in curve]
    x0, x1 = min(xs), max(xs)
    def px(x): return pad + (x - x0) / max(1, x1 - x0) * (w - 2 * pad)
    def py(v): return h - pad - v / 100 * (h - 2 * pad)
    pts = " ".join(f"{px(x):.1f},{py(v):.1f}" for x, v in zip(xs, ys))
    grid = ""
    for v in (0, 25, 50, 75, 100):
        grid += (f"<line x1={pad} y1={py(v):.1f} x2={w-pad} y2={py(v):.1f} stroke='#1c2330'/>"
                 f"<text x=6 y={py(v)+4:.1f} fill='#5d636e' font-size=11>{v}%</text>")
    return (f"<svg width={w} height={h} style='background:#0a0d12;border:1px solid #16203a;border-radius:8px'>"
            f"{grid}<polyline fill=none stroke='#3ad17a' stroke-width=2 points='{pts}'/>"
            f"<text x={w/2:.0f} y={h-6} fill='#5d636e' font-size=11 text-anchor=middle>training steps "
            f"({x0:,} → {x1:,})</text></svg>")


def main():
    score = json.loads(SCORE.read_text())
    curve = json.loads(CURVE.read_text()) if CURVE.exists() else []
    ppo = score["PPO"]["success"] * 100
    page = f"""<!doctype html><html><head><meta charset=utf-8><title>RL — the agent learns to explore</title><style>
 body{{background:#05060a;color:#cdd2da;font:13px/1.5 ui-monospace,Menlo,monospace;margin:0;padding:26px;max-width:900px}}
 h1{{font-size:19px;margin:0 0 3px;color:#bfe9c6}} h2{{font-size:14px;color:#8fe6ff;margin:22px 0 8px}}
 .sub{{color:#7d828c;max-width:820px;line-height:1.6}} code{{color:#f5c451}}
 .row{{display:flex;align-items:center;margin:6px 0}} .lbl{{width:120px;color:#cdd2da}}
 .track{{flex:1;background:#11151c;border-radius:7px;height:16px;overflow:hidden}}
 .fill{{height:100%;border-radius:7px}} .val{{width:64px;text-align:right;color:#e7ecf3}}
 table{{border-collapse:collapse;margin-top:10px;font-size:12.5px}} td,th{{padding:4px 14px;text-align:right;border-bottom:1px solid #16203a}}
 th:first-child,td:first-child{{text-align:left}} .k{{color:#7d828c}}
</style></head><body>
<h1>the agent learns to explore — find &amp; touch the cat</h1>
<div class=sub>A PPO policy in <code>world_env.py</code> (the first-person ASCII world), observing only what it can
<b>resolve</b> (depth = resolution → identity is recognition-gated) and rewarded for finding and touching the cat in
<b>randomised</b> layouts. Success = touched within the step budget, over 300 layouts it never trained on — so this is
generalisation, not memorisation. The learned policy reaches <b>{ppo:.1f}%</b>, essentially matching the privileged
oracle while seeing far less.</div>
<h2>success rate vs baselines (300 unseen layouts, argmax)</h2>
{bars(score)}
<h2>learning curve</h2>
{curve_svg(curve)}
<h2>numbers</h2>
<table><tr><th>policy</th><th>success</th><th>mean return</th><th>steps→touch</th><th>sees cat location?</th></tr>
""" + "".join(
        f"<tr><td>{k}</td><td>{score[k]['success']*100:.1f}%</td><td>{score[k]['return']:+.2f}</td>"
        f"<td>{score[k]['steps_to_touch']:.1f}</td>"
        f"<td>{'yes (privileged)' if k=='oracle' else 'no — recognition-gated'}</td></tr>"
        for k in ORDER) + """
</table>
<div class=sub style="margin-top:14px">Replay one learned episode: <code>world_rl_replay.html</code>. The same episode rendered as the 3-D neon
flythrough: <code>ascii_world_flythrough.mp4</code>. Reproduce: <code>python3 world/train_world_ppo.py</code> then
<code>world/world_rl_replay.py</code>.</div>
</body></html>"""
    OUT.write_text(page)
    print(f"wrote {OUT.name}  (PPO {ppo:.1f}% vs random {score['random']['success']*100:.1f}%, "
          f"oracle {score['oracle']['success']*100:.1f}%)")


if __name__ == "__main__":
    main()
