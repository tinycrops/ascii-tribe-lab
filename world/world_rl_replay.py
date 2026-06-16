"""world/world_rl_replay.py — replay the LEARNED agent and export it for the cinematic.

Closes the rewritten goal's loop: load the trained PPO policy (world_ppo.pt), find a
good episode in a fresh random layout, and replay it WITH rendering — producing the
ASCII player (world_rl_replay.html) and the Blender contract (world_scene.json +
billboards) so the neon flythrough now follows the agent that LEARNED to explore,
not a scripted one. The episode is deterministic (argmax), so re-running the same
seed reproduces it exactly while we render each frame.

  python3 world/world_rl_replay.py
  python3 world/ascii_world_blender.py --no-rebuild     # render the learned flythrough
"""
from __future__ import annotations
import json, math, os, sys, html
from pathlib import Path
import numpy as np
import torch

_HERE = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(_HERE))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import world_env as WE
import explore as EX
import oscillon as OSC
import ascii_world as AW
import train_world_ppo as TR

CKPT = _HERE / "world_ppo.pt"
PLAYER = _HERE / "world_rl_replay.html"
OSC_NAMES = ["Oscillon I · Lissajous knot", "Oscillon II · pendulum rose",
             "Oscillon V · decaying spiral star", "Oscillon III · modulated weave"]


def load_policy(dev):
    ck = torch.load(CKPT, map_location=dev)
    pol = TR.Policy(ck["obs_dim"], ck["act_dim"], ck["hidden"]).to(dev)
    pol.load_state_dict(ck["policy"]); pol.eval()
    return pol, ck.get("eval", {})


def canvases_for(core):
    """Attach a renderable Canvas to each thing dict in the env's current layout."""
    cat = EX.hero_cat()
    creatures = {"a dog": None, "a horse": None}
    out, oi = [], 0
    for th in core.things:
        if th["goal"]:
            c, label = cat, "a cat"
        elif th["label"] == "__osc__":
            name = OSC_NAMES[oi % len(OSC_NAMES)]; oi += 1
            c = OSC.CATALOG_BY_NAME[name].to_canvas(cols=88, rows=32)
            label = name
        else:
            if creatures[th["label"]] is None:
                creatures[th["label"]] = EX.load_clean(th["label"])
            c, label = creatures[th["label"]], th["label"]
        out.append({"kind": "oscillon" if label.startswith("Oscillon") else "creature",
                    "label": label, "x": th["x"], "z": th["z"], "canvas": c,
                    "goal": th["goal"]})
    return out


@torch.no_grad()
def replay(pol, dev, core, residents):
    """Re-run the argmax policy on `core` (already reset) while rendering."""
    things = [EX.Thing(r["label"], r["canvas"], r["x"], r["z"]) for r in residents]
    obs = core._obs()
    frames, found = [], False
    while True:
        text, visible = EX.render_fpv(things, core.pose, core.cam)
        recog = EX.recognized(visible)
        if "a cat" in recog and not found:
            found = True
        dist = core._goal_dist()
        a = int(pol(torch.tensor(obs, dtype=torch.float32, device=dev).unsqueeze(0))[0].argmax(-1))
        touched = dist <= WE.CONTACT
        status = ("touched the cat" if touched else
                  "found the cat — closing in" if found else
                  "exploring — searching the glow for the cat")
        frames.append({
            "step": len(frames),
            "pose": {"x": round(core.pose.x, 3), "z": round(core.pose.z, 3),
                     "yaw_deg": round(math.degrees(core.pose.yaw) % 360, 1),
                     "yaw": round(core.pose.yaw, 4)},
            "fpv": text, "minimap": EX.minimap(things, core.pose, span=60.0),
            "visible": [{"label": (t.label if t.label in recog else "? glow"),
                         "cols": c, "forward": round(f, 1), "resolved": t.label in recog}
                        for t, r, f, c in sorted(visible, key=lambda r: r[2])],
            "goal_dist": round(dist, 2), "action": WE.ACTIONS[a],
            "status": status, "contact": touched})
        if touched or core.t >= core.episode_len:
            break
        obs, _, done, info = core.step(a)
        if done and not info["touched"]:
            break
        # if the step reached contact, loop once more so the contact frame renders
    return frames


def find_episode(pol, dev):
    """A cinematic episode: succeeds, cat discovered partway (not instantly), decent length."""
    best = None
    for seed in range(600):
        core = WE.WorldCore(episode_len=70, seed=seed)
        core.reset(seed=seed)
        residents = canvases_for(core)
        # quick check pass (no render) for selection
        c2 = WE.WorldCore(episode_len=70, seed=seed); c2.reset(seed=seed)
        obs = c2._obs(); first_seen = None; t = 0
        while True:
            if c2.goal_recognized() and first_seen is None:
                first_seen = t
            a = int(pol(torch.tensor(obs, dtype=torch.float32, device=dev).unsqueeze(0))[0].argmax(-1))
            obs, _, done, info = c2.step(a); t += 1
            if done:
                break
        if info["touched"] and first_seen and 6 <= first_seen and 22 <= info["steps"] <= 52:
            core2 = WE.WorldCore(episode_len=70, seed=seed); core2.reset(seed=seed)
            return seed, core2, canvases_for(core2)
        if best is None and info["touched"]:
            best = seed
    seed = best if best is not None else 0
    core = WE.WorldCore(episode_len=70, seed=seed); core.reset(seed=seed)
    return seed, core, canvases_for(core)


def build_player(frames, scoreboard):
    blob = json.dumps(frames)
    ppo = scoreboard.get("PPO", {}).get("success", 0) * 100
    rnd = scoreboard.get("random", {}).get("success", 0) * 100
    rec = scoreboard.get("recognizer", {}).get("success", 0) * 100
    orc = scoreboard.get("oracle", {}).get("success", 0) * 100
    page = ("""<!doctype html><html><head><meta charset=utf-8>
<title>the learned agent explores</title><style>
 body{background:#05060a;color:#cdd2da;font:13px/1.4 ui-monospace,Menlo,monospace;margin:0;padding:22px}
 h1{font-size:18px;margin:0 0 2px;color:#bfe9c6} .sub{color:#7d828c;max-width:900px;margin-bottom:12px;line-height:1.6}
 code{color:#f5c451} b{color:#e7ecf3}
 .score{margin:10px 0 14px;font-size:12.5px}
 .bar{display:inline-block;height:12px;border-radius:6px;vertical-align:middle;margin:0 8px}
 .wrap{display:flex;gap:18px;align-items:flex-start;flex-wrap:wrap}
 .fpv{background:#000;border:1px solid #16203a;border-radius:8px;padding:12px}
 pre{margin:0;white-space:pre;font-size:10px;line-height:1.02;color:#79f0a6;text-shadow:0 0 4px #2ad17a66}
 .side{width:360px} .map pre{color:#7fd0ff;font-size:11px;text-shadow:none}
 .panel{background:#0a0d12;border:1px solid #16203a;border-radius:8px;padding:11px;margin-bottom:12px}
 .k{color:#7d828c} .v{color:#e7ecf3} .act{color:#f5c451;font-weight:bold}
 .badge{display:inline-block;padding:1px 7px;border-radius:9px;font-size:11px;margin:2px 4px 2px 0}
 .res{background:#16361f;color:#7fe6a0} .glow{background:#2a1f33;color:#c79be6}
 .controls{margin:12px 0} input[type=range]{width:560px;vertical-align:middle}
 button{background:#101626;color:#cdd2da;border:1px solid #243049;border-radius:6px;padding:5px 12px;cursor:pointer;font:inherit}
 .status{color:#8fe6ff;min-height:18px}
</style></head><body>
<h1>a LEARNED agent explores the ASCII world</h1>
<div class=sub>A PPO policy trained on randomised layouts, observing only what it can resolve (recognition-gated), rewarded
for finding and touching the cat. This is one replay episode in a layout it had never seen. Success across 300 unseen
layouts (argmax):</div>
<div class=score>
 <b>random</b> <span class=bar style="width:__RND__px;background:#7d4a4a"></span>__RNDP__%
 &nbsp; <b>scripted recognizer</b> <span class=bar style="width:__RECW__px;background:#b58a3a"></span>__RECP__%
 &nbsp; <b>PPO (learned)</b> <span class=bar style="width:__PPOW__px;background:#3ad17a"></span>__PPOP__%
 &nbsp; <b>oracle</b> <span class=bar style="width:__ORCW__px;background:#7fd0ff"></span>__ORCP__%
</div>
<div class=controls><button id=play>▶ play</button>
 <input type=range id=slide min=0 value=0> <span class=k>frame </span><span class=v id=fnum>0</span></div>
<div class=wrap>
 <div class=fpv><pre id=fpv></pre></div>
 <div class=side>
  <div class=panel><div class=k>minimap (top-down)</div><pre id=map class=map></pre></div>
  <div class=panel>
   <div><span class=k>action </span><span class=act id=action></span></div>
   <div class=status id=status></div>
   <div><span class=k>pose </span><span class=v id=pose></span></div>
   <div style="margin-top:7px" class=k>in view:</div><div id=vis></div>
  </div>
 </div>
</div>
<script>
const F=__BLOB__;const $=i=>document.getElementById(i);
function show(i){const f=F[i];$('fpv').textContent=f.fpv;$('map').textContent=f.minimap;
 $('action').textContent=f.action;$('status').textContent=f.status;
 $('pose').textContent='x='+f.pose.x+'  z='+f.pose.z+'  yaw='+f.pose.yaw_deg+'°';
 $('fnum').textContent=i;$('slide').value=i;
 $('vis').innerHTML=f.visible.map(v=>'<span class="badge '+(v.resolved?'res':'glow')+'">'+
   v.label+' · '+v.cols+'c · '+v.forward+'z</span>').join('');}
$('slide').max=F.length-1;$('slide').oninput=e=>show(+e.target.value);
let t=null;$('play').onclick=()=>{if(t){clearInterval(t);t=null;$('play').textContent='▶ play';return;}
 $('play').textContent='⏸ pause';let i=+$('slide').value;if(i>=F.length-1)i=0;
 t=setInterval(()=>{if(i>=F.length-1){clearInterval(t);t=null;$('play').textContent='▶ play';return;}show(i++);},170);};
show(0);
</script></body></html>""")
    repl = {"__BLOB__": blob,
            "__RNDP__": f"{rnd:.1f}", "__RECP__": f"{rec:.1f}", "__PPOP__": f"{ppo:.1f}", "__ORCP__": f"{orc:.1f}",
            "__RND__": str(int(rnd * 1.6)), "__RECW__": str(int(rec * 1.6)),
            "__PPOW__": str(int(ppo * 1.6)), "__ORCW__": str(int(orc * 1.6))}
    for k, v in repl.items():
        page = page.replace(k, v)
    PLAYER.write_text(page)


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pol, scoreboard = load_policy(dev)
    seed, core, residents = find_episode(pol, dev)
    frames = replay(pol, dev, core, residents)
    build_player(frames, scoreboard)
    # export the learned episode for the Blender flythrough (chase-cam + entities)
    AW.export_blender(residents, frames)
    touched = frames[-1]["contact"]
    print(f"replay seed={seed}  steps={len(frames)}  touched={touched}")
    print(f"wrote {PLAYER.name} and world_scene.json (+ billboards) for the learned flythrough")


if __name__ == "__main__":
    main()
