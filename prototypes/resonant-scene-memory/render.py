"""Render an annotated RFSM replay, contact sheet, and HTML report."""
from __future__ import annotations

import html
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from evaluate import ARTIFACTS, evaluate  # noqa: E402


W, H = 1440, 900
FPS = 8
COLORS = {
    "cat": "#42df8b",
    "dog": "#e0a13a",
    "amoeba on skateboard": "#bd7cff",
    "agent": "#70cfff",
}


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"
    path = Path("/usr/share/fonts/truetype/dejavu") / name
    return ImageFont.truetype(str(path), size)


TITLE = font(26, True)
HEAD = font(16, True)
BODY = font(15)
SMALL = font(12)
ASCII = font(8)


def _map_xy(x: float, z: float) -> tuple[float, float]:
    left, top, size = 1010, 142, 330
    return left + size * (x + 14) / 28, top + size * (14 - z) / 28


def _phasor_panel(
    draw: ImageDraw.ImageDraw,
    origin: tuple[int, int],
    phases: list[float],
    label: str,
    color: str,
) -> None:
    x0, y0 = origin
    draw.text((x0, y0), label, font=SMALL, fill=color)
    if not phases:
        draw.text((x0 + 92, y0), "exact/template mode", font=SMALL, fill="#6e7682")
        return
    radius = 15
    for index, phase in enumerate(phases[:12]):
        cx = x0 + 18 + (index % 6) * 48
        cy = y0 + 34 + (index // 6) * 43
        draw.ellipse(
            (cx - radius, cy - radius, cx + radius, cy + radius),
            outline="#343a44",
            width=1,
        )
        draw.line(
            (
                cx,
                cy,
                cx + radius * math.cos(phase),
                cy + radius * math.sin(phase),
            ),
            fill=color,
            width=2,
        )


def draw_frame(
    record: dict,
    belief: dict,
    index: int,
    total: int,
    metrics: dict,
) -> Image.Image:
    image = Image.new("RGB", (W, H), "#0b0d11")
    draw = ImageDraw.Draw(image)
    state = record["privileged_state"]
    success = record["event"] == "touched_target"
    accent = "#42df8b" if success else "#70cfff"

    draw.text((38, 24), "RESONANT FACTORIZED SCENE MEMORY", font=TITLE, fill="#edf2f7")
    draw.text(
        (38, 61),
        "touch the cat · seed 2 recovery · observation-only policy",
        font=BODY,
        fill="#8f98a6",
    )

    stage = (36, 102, 780, 610)
    draw.rounded_rectangle(stage, 10, fill="#000000", outline=accent, width=3)
    draw.multiline_text(
        (stage[0] + 13, stage[1] + 13),
        record["observation"]["frame"],
        font=ASCII,
        fill="#d9dee7",
        spacing=0,
    )

    draw.text((815, 104), "AGENT-SIDE BELIEF", font=HEAD, fill="#aeb7c4")
    mode = (
        "visible resonant evidence"
        if belief.get("visible")
        else "path-integrated memory"
        if belief.get("acting_from_memory")
        else "exact scan"
    )
    belief_lines = [
        f"mode        {mode}",
        f"identity    {belief.get('identity', 'cat')}",
        f"bearing     {belief.get('bearing', 0.0):+.2f}",
        f"proj width  {belief.get('width', 0):02d} cols",
        f"visual      {belief.get('visual_score', 0.0):.3f}",
        f"iterations  {belief.get('iterations', 0)}",
        f"converged   {str(belief.get('converged', False)).lower()}",
        f"next action {belief.get('action', 'done')}",
    ]
    draw.multiline_text((815, 134), "\n".join(belief_lines), font=BODY, fill="#d1d7e0", spacing=6)

    _phasor_panel(
        draw, (815, 340), belief.get("identity_phases", []), "IDENTITY PHASES", "#42df8b"
    )
    _phasor_panel(
        draw, (815, 445), belief.get("bearing_phases", []), "BEARING PHASES", "#70cfff"
    )
    _phasor_panel(
        draw, (815, 550), belief.get("width_phases", []), "DEPTH / WIDTH PHASES", "#bd7cff"
    )

    draw.text((1010, 104), "PRIVILEGED AUDIT MAP", font=HEAD, fill="#aeb7c4")
    draw.text((1010, 125), "never visible to policy", font=SMALL, fill="#69717e")
    map_box = (1010, 142, 1340, 472)
    draw.rectangle(map_box, fill="#080a0d", outline="#303640", width=2)
    for tick in range(-10, 11, 5):
        x, _ = _map_xy(tick, 0)
        _, y = _map_xy(0, tick)
        draw.line((x, map_box[1], x, map_box[3]), fill="#171b21")
        draw.line((map_box[0], y, map_box[2], y), fill="#171b21")
    for entity in state["entities"]:
        x, y = _map_xy(entity["x"], entity["z"])
        color = COLORS[entity["label"]]
        r = max(5, entity["radius"] * 7)
        draw.ellipse((x - r, y - r, x + r, y + r), fill=color)
        draw.text((x + 7, y - 7), entity["label"], font=SMALL, fill=color)
    agent = state["agent"]
    ax, ay = _map_xy(agent["x"], agent["z"])
    dx = 17 * math.sin(agent["heading"])
    dy = -17 * math.cos(agent["heading"])
    draw.ellipse((ax - 6, ay - 6, ax + 6, ay + 6), fill=COLORS["agent"])
    draw.line((ax, ay, ax + dx, ay + dy), fill=COLORS["agent"], width=4)

    held = metrics["splits"]["held_out"]
    bars = [
        ("exact template", held["ascii_template"]["success_rate"], "#77808d"),
        ("explicit filter", held["explicit_filter"]["success_rate"], "#d1a451"),
        ("RFSM", held["resonant_factorized"]["success_rate"], "#42df8b"),
    ]
    draw.text((1010, 500), "HELD-OUT SUCCESS · 40 SEEDS", font=HEAD, fill="#aeb7c4")
    for row, (name, value, color) in enumerate(bars):
        y = 535 + row * 45
        draw.text((1010, y), name, font=SMALL, fill="#c8ced7")
        draw.rectangle((1125, y, 1325, y + 16), fill="#20252d")
        draw.rectangle((1125, y, 1125 + 200 * value, y + 16), fill=color)
        draw.text((1332, y), f"{value * 100:4.1f}%", font=SMALL, fill=color)

    event_color = "#42df8b" if success else "#c7ced8"
    draw.text(
        (38, 644),
        f"step {record['t']:02d}/{total - 1:02d}  "
        f"event {record['event']}  reward {record['reward']:+.2f}  "
        f"exact result {'SUCCESS' if success else ('running' if not state['done'] else 'FAILED')}",
        font=HEAD,
        fill=event_color,
    )
    notes = [
        "Factors: language-clamped identity × bearing × projected width",
        "Recovery activates only after one exact-detector scan fails; exact matches retain baseline behavior",
        "Success truth: first contacted entity has label=cat in authoritative state",
        "Caution: held-out RFSM had 1 wrong contact and longer successful paths than the exact baseline",
    ]
    draw.multiline_text((38, 690), "\n".join(notes), font=SMALL, fill="#89929f", spacing=7)

    x0, x1, y = 38, W - 38, 855
    draw.rectangle((x0, y, x1, y + 8), fill="#242a32")
    cursor = x0 + (x1 - x0) * index / max(total - 1, 1)
    draw.rectangle((x0, y, cursor, y + 8), fill=accent)
    return image


def build_report(metrics: dict) -> None:
    rows = []
    for split in ("development", "held_out"):
        for policy, values in metrics["splits"][split].items():
            rows.append(
                "<tr>"
                f"<td>{html.escape(split)}</td><td>{html.escape(policy)}</td>"
                f"<td>{values['successes']}/{values['episodes']}</td>"
                f"<td>{values['success_rate'] * 100:.1f}%</td>"
                f"<td>{values['mean_steps_success']:.1f}</td>"
                f"<td>{values['wrong_contacts']}</td>"
                "</tr>"
            )
    page = f"""<!doctype html><html><head><meta charset=utf-8>
<title>Resonant Factorized Scene Memory</title><style>
body{{background:#0b0d11;color:#d7dde6;font:14px/1.55 ui-monospace,monospace;margin:0;padding:34px;max-width:1120px}}
h1{{font-size:23px;margin:0}} h2{{font-size:16px;color:#70cfff;margin-top:30px}}
.sub{{color:#929ba8;max-width:980px}} .hero{{width:100%;max-width:1050px;border:1px solid #303640;border-radius:8px}}
.result{{background:#12351f;border:1px solid #2e7249;padding:13px 16px;border-radius:7px;max-width:980px}}
table{{border-collapse:collapse;width:100%}} th,td{{padding:8px 10px;border-bottom:1px solid #262c34;text-align:left}}
th{{color:#70cfff}} a{{color:#70cfff}} code{{color:#bce58e}}
</style></head><body>
<h1>Resonant Factorized Scene Memory</h1>
<p class=sub>A conservative observation-only extension of the exact ASCII template policy.
It binds language-clamped identity, bearing, and projected width in complex phasor
codebooks, then uses recurrent cleanup only after exact perception fails.</p>
<p class=result><b>Held out:</b> exact template 77.5% · explicit filter 80.0% ·
RFSM 82.5%. The gain is modest: RFSM made one wrong contact and took slightly
longer on successful episodes.</p>
<a href="rfsm_touch_cat.mp4"><img class=hero src="rfsm_contact_sheet.png" alt="RFSM replay"></a>
<p><a href="rfsm_touch_cat.mp4">MP4</a> · <a href="rfsm_touch_cat.gif">GIF</a> ·
<a href="metrics.json">metrics</a> · <a href="episodes.json">episode outcomes</a> ·
<a href="replay_seed_2.json">complete replay</a> · <a href="manifest.json">manifest</a></p>
<h2>Results</h2>
<table><tr><th>split</th><th>policy</th><th>successes</th><th>rate</th><th>steps/success</th><th>wrong contacts</th></tr>
{''.join(rows)}</table>
<h2>Interpretation</h2>
<p class=sub>The first unconstrained RFSM attempt overfit development and fell below
the held-out baseline. The retained version is conservative: exact detections and
their bounded lock remain untouched, while resonant recovery activates after a
fruitless scan. This recovered seed 2, where the baseline timed out, and improved
aggregate held-out success by two episodes. The explicit filter recovered one;
therefore only one held-out episode currently separates resonant factorization
from a simpler filter. FOAM and residue-number path integration are not yet tested.</p>
</body></html>"""
    (ARTIFACTS / "index.html").write_text(page)


def main() -> None:
    if not (ARTIFACTS / "metrics.json").exists():
        evaluate()
    metrics = json.loads((ARTIFACTS / "metrics.json").read_text())
    replay = json.loads((ARTIFACTS / "replay_seed_2.json").read_text())
    episode = replay["resonant_factorized"]
    records = episode["trace"]
    beliefs = {row["t"]: row for row in episode["beliefs"]}
    last_belief = episode["beliefs"][-1]

    frames_dir = ARTIFACTS / "frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)
    images = []
    for index, record in enumerate(records):
        belief = beliefs.get(record["t"], last_belief)
        image = draw_frame(record, belief, index, len(records), metrics)
        image.save(frames_dir / f"frame_{index:04d}.png")
        images.append(image)

    images.extend([images[-1]] * FPS)
    images[0].save(
        ARTIFACTS / "rfsm_touch_cat.gif",
        save_all=True,
        append_images=images[1:],
        duration=round(1000 / FPS),
        loop=0,
        optimize=True,
        disposal=2,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-framerate", str(FPS),
            "-i", str(frames_dir / "frame_%04d.png"),
            "-vf", "tpad=stop_mode=clone:stop_duration=1",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(ARTIFACTS / "rfsm_touch_cat.mp4"),
        ],
        check=True,
    )

    picks = sorted(set(round(i * (len(records) - 1) / 5) for i in range(6)))
    thumbs = [draw_frame(records[i], beliefs.get(records[i]["t"], last_belief), i, len(records), metrics).resize((720, 450)) for i in picks]
    sheet = Image.new("RGB", (1440, 1350), "#0b0d11")
    for i, thumb in enumerate(thumbs):
        sheet.paste(thumb, ((i % 2) * 720, (i // 2) * 450))
    sheet.save(ARTIFACTS / "rfsm_contact_sheet.png")

    manifest = {
        "experiment": metrics["experiment"],
        "created_by": "prototypes/resonant-scene-memory/render.py",
        "replay_seed": 2,
        "replay_reason": "declared development seed where exact template timed out",
        "fps": FPS,
        "frame_count": len(records),
        "canvas": [W, H],
        "inputs": ["metrics.json", "replay_seed_2.json"],
        "outputs": [
            "rfsm_touch_cat.mp4",
            "rfsm_touch_cat.gif",
            "rfsm_contact_sheet.png",
            "index.html",
        ],
    }
    (ARTIFACTS / "manifest.json").write_text(json.dumps(manifest, indent=2))
    build_report(metrics)
    print(ARTIFACTS / "rfsm_touch_cat.mp4")
    print(ARTIFACTS / "rfsm_touch_cat.gif")
    print(ARTIFACTS / "rfsm_contact_sheet.png")
    print(ARTIFACTS / "index.html")


if __name__ == "__main__":
    main()

