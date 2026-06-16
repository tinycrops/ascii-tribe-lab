"""world/render_policy.py — watch the trained agent hold its avatar 'alive'.

Rolls out the PPO policy (world/recognition_ppo.pt) in the homeostatic
recognition-nav env and renders the actual apehex cat avatar at each step, so the
RL result becomes watchable: the agent counters the disturbance to keep the cat
in the 'alive' band. For contrast it renders a RANDOM policy under the *identical*
disturbance (the env draws drift from its own RNG regardless of the action, so the
two tracks are perfectly comparable) — toggle in the page and watch random let the
cat dissolve while PPO holds it.

  python3 world/render_policy.py            # → world/recognition_policy.html
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

_HERE = os.path.dirname(os.path.abspath(__file__))
LAB = Path(_HERE).parent
sys.path.insert(0, _HERE)
import engine as E
import recognition_nav as RN
import recognition_env as RE

CKPT = LAB / "world" / "recognition_ppo.pt"
AVATAR = LAB / "tribe" / "hand_cat.png"
OUT = LAB / "world" / "recognition_policy.html"
# display camera: detail tuned so the avatar grows/shrinks on-screen as it nears.
# (the recognition cols/band still come from recognition_nav's DETAIL — the true
# spectrum coordinate shown in the caption — this is just the viewport.)
CAM = E.Camera(w=120, h=52, focal=24, horizon=0.34, detail=210)


class Policy(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=128):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(),
                                  nn.Linear(hidden, hidden), nn.Tanh())
        self.actor = nn.Linear(hidden, act_dim)
        self.critic = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.body(x)
        return self.actor(h), self.critic(h).squeeze(-1)


def load_policy():
    ck = torch.load(CKPT, map_location="cpu")
    pol = Policy(ck["obs_dim"], ck["act_dim"], ck["hidden"])
    pol.load_state_dict(ck["policy"]); pol.eval()
    return pol, ck.get("eval", {})


def _frame(img, perc, s):
    """Render one labelled frame from a NavState."""
    ent = E.Entity("cat", img, x=s.x, z=s.z)
    txt = E.render(CAM, [ent])
    r = RN.recognition_at(perc, s)
    return txt, r


def rollout(policy_fn, seed, steps, img):
    """policy_fn(obs)->action_idx. Returns frames + final alive fraction."""
    env = RE.RecognitionNavCore(subject="cat", episode_len=steps, seed=seed)
    obs, _ = env.reset(seed=seed)
    frames, alive = [], 0
    done = False
    while not done:
        a = policy_fn(obs)
        # capture the state we are about to be in AFTER acting+drift -> step first
        obs, reward, done, info = env.step(a)
        s = env.s
        txt, r = _frame(img, env.perc, s)
        alive += int(info["alive"])
        frames.append({
            "ascii": txt, "z": round(s.z, 2), "cols": r.cols,
            "tribe": round(r.tribe, 3), "gemini": round(r.gemini, 3),
            "band": r.band, "reward": round(reward, 3),
            "action": RN.ACTIONS[a], "alive_pct": round(100 * alive / len(frames + [0]), 1),
        })
    return frames, alive / steps


def build(steps=96, seed=6):
    pol, evald = load_policy()
    img = Image.open(AVATAR)

    def ppo_fn(obs):
        with torch.no_grad():
            logits, _ = pol(torch.tensor(obs, dtype=torch.float32).unsqueeze(0))
        return int(logits.argmax(-1).item())

    rng = np.random.default_rng(123)
    def rand_fn(obs):
        return int(rng.integers(RE.N_ACTIONS))

    ppo_frames, ppo_alive = rollout(ppo_fn, seed, steps, img)
    rand_frames, rand_alive = rollout(rand_fn, seed, steps, img)
    print(f"PPO alive {ppo_alive:.1%} · random alive {rand_alive:.1%} (same disturbance, seed {seed})")
    write_html(ppo_frames, rand_frames, ppo_alive, rand_alive, evald)
    print(f"wrote {OUT}")


def write_html(ppo, rand, ppo_alive, rand_alive, evald):
    page = PAGE.format(
        ppo=json.dumps(ppo), rand=json.dumps(rand), last=len(ppo) - 1,
        ppo_alive=f"{ppo_alive:.0%}", rand_alive=f"{rand_alive:.0%}",
        greedy=f"{evald.get('greedy', [0,0])[1]:.0%}" if evald else "—")
    OUT.write_text(page)


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>recognition policy · cat</title>
<style>
 :root{{--alive:#3ddc84;--uncanny:#f0a330;--dissolved:#e0524d;--bg:#0c0d10;--fg:#cdd2da;--band:#3ddc84;}}
 body{{background:var(--bg);color:var(--fg);font:13px/1.0 ui-monospace,Menlo,Consolas,monospace;margin:0;padding:24px;}}
 h1{{font-size:15px;margin:0 0 2px}} .sub{{color:#7d828c;font-size:12px;margin-bottom:14px;max-width:780px;line-height:1.5}}
 #stage{{white-space:pre;line-height:1.0;font-size:11px;background:#000;padding:13px;border-radius:6px;
        border:2px solid var(--band);box-shadow:0 0 26px -8px var(--band);min-height:300px}}
 .row{{display:flex;gap:18px;align-items:center;margin:13px 0 6px;flex-wrap:wrap}}
 button{{background:#1b1d22;color:var(--fg);border:1px solid #2c2f37;border-radius:5px;padding:6px 12px;font:inherit;cursor:pointer}}
 button:hover{{border-color:#454a55}} button.on{{border-color:var(--alive);color:#fff}}
 input[type=range]{{width:300px}}
 .pill{{padding:2px 9px;border-radius:10px;font-weight:700;color:#000;background:var(--band)}}
 .stat{{color:#9aa0aa}} .stat b{{color:var(--fg)}}
 #strip{{display:flex;height:11px;border-radius:3px;overflow:hidden;margin:9px 0;width:560px}}
 #strip div{{flex:1}} #strip .cur{{outline:2px solid #fff;outline-offset:-2px}}
 .kpi{{display:inline-block;background:#14161b;border:1px solid #23262e;border-radius:7px;padding:6px 11px;margin-right:10px}}
 .kpi b{{font-size:15px;color:#e6eaf0}} .legend{{font-size:11px;color:#7d828c;margin-top:8px}}
 .legend span{{margin-right:14px}} .dot{{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:4px;vertical-align:middle}}
</style></head><body>
<h1>recognition policy · the agent keeps the cat alive</h1>
<div class="sub">The PPO agent (trained on lil-blue 🐡) acts in the homeostatic recognition-nav world: a disturbance
drifts the avatar in depth/laterally; the agent navigates to hold it in the <b>alive</b> band (both the TRIBE
brain-encoder and Gemini read it as a cat). Border + strip colour = the measured recognition band. Toggle to the
<b>random</b> policy — same disturbance — and watch the cat fall out of recognition.
<span class="kpi">PPO alive <b>{ppo_alive}</b></span><span class="kpi">random alive <b>{rand_alive}</b></span></div>
<div class="row">
 <button id="ppoBtn" class="on">▶ PPO policy</button>
 <button id="randBtn">random policy</button>
 <span class="pill" id="band">—</span>
 <span class="stat">action <b id="act">—</b></span>
</div>
<div id="stage"></div>
<div class="row">
 <button id="play">⏸ pause</button><button id="prev">◀</button><button id="next">▶</button>
 <input type="range" id="seek" min="0" max="{last}" value="0">
</div>
<div class="row stat">
 <span>z <b id="z">—</b></span><span>cols <b id="cols">—</b></span>
 <span>TRIBE <b id="tribe">—</b></span><span>Gemini <b id="gem">—</b></span>
 <span>reward <b id="rew">—</b></span><span>alive so far <b id="ap">—</b>%</span>
</div>
<div id="strip"></div>
<div class="legend">
 <span><i class="dot" style="background:var(--alive)"></i>alive</span>
 <span><i class="dot" style="background:var(--uncanny)"></i>uncanny</span>
 <span><i class="dot" style="background:var(--dissolved)"></i>dissolved</span>
</div>
<script>
const TRACKS={{ppo:{ppo}, rand:{rand}}};
const COL={{alive:'#3ddc84',uncanny:'#f0a330',dissolved:'#e0524d'}};
let which='ppo', F=TRACKS[which], i=0, playing=true;
const stage=document.getElementById('stage'), seek=document.getElementById('seek'), strip=document.getElementById('strip');
function buildStrip(){{strip.innerHTML='';F.forEach((f,k)=>{{const d=document.createElement('div');d.style.background=COL[f.band];d.dataset.k=k;strip.appendChild(d);}});}}
function show(k){{
  i=(k+F.length)%F.length; const f=F[i];
  stage.textContent=f.ascii;
  document.documentElement.style.setProperty('--band',COL[f.band]);
  document.getElementById('band').textContent=f.band;
  document.getElementById('act').textContent=f.action;
  document.getElementById('z').textContent=f.z;
  document.getElementById('cols').textContent=f.cols;
  document.getElementById('tribe').textContent=(f.tribe>=0?'+':'')+f.tribe;
  document.getElementById('gem').textContent=(f.gemini>=0?'+':'')+f.gemini;
  document.getElementById('rew').textContent=(f.reward>=0?'+':'')+f.reward;
  document.getElementById('ap').textContent=f.alive_pct;
  seek.value=i; [...strip.children].forEach((d,k2)=>d.className=(k2==i)?'cur':'');
}}
function setTrack(w){{which=w;F=TRACKS[w];i=Math.min(i,F.length-1);
  document.getElementById('ppoBtn').className=(w=='ppo')?'on':'';
  document.getElementById('randBtn').className=(w=='rand')?'on':'';
  buildStrip();show(i);}}
document.getElementById('ppoBtn').onclick=()=>setTrack('ppo');
document.getElementById('randBtn').onclick=()=>setTrack('rand');
document.getElementById('play').onclick=function(){{playing=!playing;this.textContent=playing?'⏸ pause':'▶ play';}};
document.getElementById('next').onclick=()=>{{playing=false;show(i+1);}};
document.getElementById('prev').onclick=()=>{{playing=false;show(i-1);}};
seek.oninput=()=>{{playing=false;show(+seek.value);}};
strip.onclick=e=>{{if(e.target.dataset.k){{playing=false;show(+e.target.dataset.k);}}}};
buildStrip();show(0);
setInterval(()=>{{if(playing)show(i+1);}},120);
</script></body></html>"""


if __name__ == "__main__":
    build()
