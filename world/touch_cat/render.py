"""Render evaluation results and a representative observation-only replay."""
from __future__ import annotations

import html
import json
import math
from pathlib import Path
import shutil
import subprocess

from PIL import Image, ImageDraw, ImageFont

from .evaluate import ARTIFACTS, evaluate


HERE = Path(__file__).resolve().parent
W, H = 1280, 820
FPS = 8
COLORS = {
    "cat": "#3ddc84",
    "dog": "#e0a13a",
    "amoeba on skateboard": "#bd7cff",
    "agent": "#7fd0ff",
}


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"
    path = Path("/usr/share/fonts/truetype/dejavu") / name
    return ImageFont.truetype(str(path), size)


TITLE = font(27, True)
BODY = font(16)
SMALL = font(13)
ASCII = font(9)


def _map_xy(x: float, z: float) -> tuple[float, float]:
    left, top, size = 830, 180, 360
    return (
        left + size * (x + 14) / 28,
        top + size * (14 - z) / 28,
    )


def draw_frame(record: dict, index: int, total: int) -> Image.Image:
    image = Image.new("RGB", (W, H), "#0c0d10")
    draw = ImageDraw.Draw(image)
    state = record["privileged_state"]
    event = record["event"]
    success = event == "touched_target"
    accent = "#3ddc84" if success else "#7fd0ff"

    draw.text((44, 28), "TOUCH THE CAT · FIRST-PERSON ASCII AGENT", font=TITLE, fill="#eef2f7")
    draw.text(
        (44, 68),
        "policy input: goal text + 100x42 ASCII frame · labels and coordinates hidden",
        font=BODY,
        fill="#89909c",
    )

    stage = (42, 112, 790, 625)
    draw.rounded_rectangle(stage, 10, fill="#000000", outline=accent, width=3)
    draw.multiline_text(
        (stage[0] + 16, stage[1] + 15),
        record["observation"]["frame"],
        font=ASCII,
        fill="#d8dde5",
        spacing=0,
    )

    draw.text((830, 126), "PRIVILEGED AUDIT MAP", font=BODY, fill="#9aa1ac")
    draw.text((830, 150), "not visible to the policy", font=SMALL, fill="#666d78")
    map_box = (830, 180, 1190, 540)
    draw.rectangle(map_box, fill="#090a0d", outline="#2c3038", width=2)
    for tick in range(-10, 11, 5):
        x0, _ = _map_xy(tick, 0)
        _, y0 = _map_xy(0, tick)
        draw.line((x0, map_box[1], x0, map_box[3]), fill="#171a20")
        draw.line((map_box[0], y0, map_box[2], y0), fill="#171a20")

    for entity in state["entities"]:
        x, y = _map_xy(entity["x"], entity["z"])
        color = COLORS[entity["label"]]
        radius = max(5, entity["radius"] * 8)
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
        draw.text((x + 8, y - 8), entity["label"], font=SMALL, fill=color)

    agent = state["agent"]
    ax, ay = _map_xy(agent["x"], agent["z"])
    heading = agent["heading"]
    dx, dy = 18 * math.sin(heading), -18 * math.cos(heading)
    draw.ellipse((ax - 6, ay - 6, ax + 6, ay + 6), fill=COLORS["agent"])
    draw.line((ax, ay, ax + dx, ay + dy), fill=COLORS["agent"], width=4)

    action = record["action"] or "reset"
    stats = [
        f"goal       touch the cat",
        f"step       {record['t']:02d} / {total - 1:02d}",
        f"action     {action}",
        f"event      {event}",
        f"reward     {record['reward']:+.2f}",
        f"result     {'SUCCESS' if success else ('FAILED' if state['done'] else 'running')}",
    ]
    draw.multiline_text((830, 570), "\n".join(stats), font=BODY, fill="#cbd1da", spacing=8)

    draw.text(
        (44, 662),
        "ASSETS: Apehex animals/232 cat · animals/7 skateboarding amoeba · animals/331 dog",
        font=SMALL,
        fill="#8d949f",
    )
    draw.text(
        (44, 687),
        "DETECTOR: exact projected-glyph template matching + bounded visual-lock memory",
        font=SMALL,
        fill="#8d949f",
    )
    draw.text(
        (44, 712),
        "ENV: first-person pseudo-3D · depth→resolution · 15° turn · 0.65 move · exact contact predicate",
        font=SMALL,
        fill="#8d949f",
    )

    x0, x1, y = 44, W - 44, 777
    draw.rectangle((x0, y, x1, y + 8), fill="#20242b")
    cursor = x0 + (x1 - x0) * index / max(total - 1, 1)
    draw.rectangle((x0, y, cursor, y + 8), fill=accent)
    return image


def build_report(results: dict, trace: dict) -> None:
    rows = ""
    for name, result in results["summary"].items():
        mean_steps = (
            f"{result['mean_steps_success']:.1f}"
            if result["mean_steps_success"] is not None
            else "n/a"
        )
        rows += (
            f"<tr><td>{html.escape(name)}</td>"
            f"<td>{'ASCII only' if result['observation_only'] else 'privileged'}</td>"
            f"<td>{result['success_rate'] * 100:.1f}%</td>"
            f"<td>{mean_steps}</td></tr>"
        )
    provenance = trace["trace"][0]["privileged_state"]["entities"]
    prov_rows = "".join(
        f"<tr><td>{html.escape(e['label'])}</td>"
        f"<td><code>{html.escape(e['provenance']['source_id'])}</code></td>"
        f"<td>{e['provenance']['width']}x{e['provenance']['height']}</td>"
        f"<td><code>{e['provenance']['content_sha256'][:16]}…</code></td></tr>"
        for e in provenance
    )
    page = f"""<!doctype html><html><head><meta charset=utf-8>
<title>touch the cat v2</title><style>
body{{background:#0c0d10;color:#d4d9e1;font:14px/1.55 ui-monospace,monospace;margin:0;padding:32px;max-width:1050px}}
h1{{font-size:22px;margin:0}} h2{{font-size:15px;color:#9aa2ae;margin-top:28px}}
.sub{{color:#858d99;max-width:900px}} .hero{{width:100%;max-width:960px;border:1px solid #30343c;border-radius:8px}}
table{{border-collapse:collapse;width:100%;max-width:900px}} th,td{{padding:8px 11px;border-bottom:1px solid #252932;text-align:left}}
th{{color:#7fd0ff}} code{{color:#b9e88d}} a{{color:#7fd0ff}}
.ok{{background:#12311e;border:1px solid #2c6b45;color:#71df9f;padding:12px 15px;border-radius:7px;max-width:870px}}
</style></head><body>
<h1>touch the cat v2</h1>
<p class=sub>A first-person agent receives only the language goal and a 100x42 ASCII frame.
Entity identity, coordinates, collision geometry, and success remain privileged evaluation state.
The replay exposes that hidden state only as an audit overlay.</p>
<p class=ok>Observation-only template policy: {results['summary']['ascii_template']['success_rate'] * 100:.1f}% ·
oracle ceiling: {results['summary']['oracle']['success_rate'] * 100:.1f}% ·
random: {results['summary']['random']['success_rate'] * 100:.1f}%.</p>
<a href="touch_the_cat.mp4"><img class=hero src="touch_the_cat_contact_sheet.png" alt="touch the cat replay"></a>
<p><a href="touch_the_cat.mp4">MP4</a> · <a href="touch_the_cat.gif">GIF</a> ·
<a href="trace_ascii_template.json">complete representative trace</a> ·
<a href="results.json">metrics JSON</a></p>
<h2>Policy evaluation</h2>
<table><tr><th>policy</th><th>information</th><th>success</th><th>steps on success</th></tr>{rows}</table>
<h2>Corpus provenance</h2>
<table><tr><th>entity</th><th>Apehex source</th><th>native grid</th><th>SHA-256</th></tr>{prov_rows}</table>
<h2>Interpretation</h2>
<p class=sub>The environment is solvable and exact ASCII perception changes behavior substantially.
The gap to the oracle is now a measurable target for learned invariance, memory, world modeling,
planning, and reinforcement learning. Static rendering quality alone cannot satisfy the contact predicate.</p>
</body></html>"""
    (ARTIFACTS / "index.html").write_text(page)


def main() -> None:
    if not (ARTIFACTS / "results.json").exists():
        evaluate()
    results = json.loads((ARTIFACTS / "results.json").read_text())
    trace = json.loads((ARTIFACTS / "trace_ascii_template.json").read_text())
    records = trace["trace"]

    frames_dir = ARTIFACTS / "frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)
    images = []
    for i, record in enumerate(records):
        image = draw_frame(record, i, len(records))
        image.save(frames_dir / f"frame_{i:04d}.png")
        images.append(image)

    # Hold on the verified contact event.
    images.extend([images[-1]] * FPS)
    images[0].save(
        ARTIFACTS / "touch_the_cat.gif",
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
            "-vf", f"tpad=stop_mode=clone:stop_duration=1",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(ARTIFACTS / "touch_the_cat.mp4"),
        ],
        check=True,
    )

    picks = sorted(set(round(i * (len(records) - 1) / 5) for i in range(6)))
    thumbs = [draw_frame(records[i], i, len(records)).resize((640, 410)) for i in picks]
    sheet = Image.new("RGB", (1280, 1230), "#0c0d10")
    for i, thumb in enumerate(thumbs):
        sheet.paste(thumb, ((i % 2) * 640, (i // 2) * 410))
    sheet.save(ARTIFACTS / "touch_the_cat_contact_sheet.png")

    build_report(results, trace)
    print(f"wrote {ARTIFACTS / 'touch_the_cat.mp4'}")
    print(f"wrote {ARTIFACTS / 'touch_the_cat.gif'}")
    print(f"wrote {ARTIFACTS / 'touch_the_cat_contact_sheet.png'}")
    print(f"wrote {ARTIFACTS / 'index.html'}")


if __name__ == "__main__":
    main()
