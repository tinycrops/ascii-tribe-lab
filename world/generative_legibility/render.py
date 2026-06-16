"""Render the legibility assay as a report, contact sheet, GIF, and MP4."""
from __future__ import annotations

import html
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"


def _font(size: int):
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except OSError:
        return ImageFont.load_default()


def _trace(name: str) -> dict:
    return json.loads((ARTIFACTS / f"trace_{name}.json").read_text())


def _frame(record: dict, title: str, subtitle: str) -> Image.Image:
    image = Image.new("RGB", (1280, 760), "#0b0d10")
    draw = ImageDraw.Draw(image)
    draw.text((30, 20), title, font=_font(28), fill="#e8edf3")
    draw.text((30, 60), subtitle, font=_font(16), fill="#8ea0b4")
    draw.text((30, 92), record["observation"]["frame"], font=_font(13), fill="#a9f5bd")
    draw.text(
        (30, 700),
        f"step {record['t']:02d} | action {record['action']} | event {record['event']} | "
        "policy sees ASCII only; contact is checked in hidden world state",
        font=_font(15),
        fill="#f1c96b",
    )
    return image


def build_media(result: dict) -> None:
    names = list(result["summary"])
    pristine = "apehex_native"
    degraded = min(
        (name for name in names if "bottleneck" in name),
        key=lambda name: result["summary"][name]["canvas_width"],
    )
    generated = next((name for name in names if name.startswith("ckpt_rft_confusion")), names[-1])
    chosen = [pristine, degraded, generated]
    traces = {name: _trace(name) for name in chosen}
    length = max(len(trace["trace"]) for trace in traces.values())
    frames = []
    for step in range(length):
        panels = []
        for name in chosen:
            trace = traces[name]["trace"]
            record = trace[min(step, len(trace) - 1)]
            metric = result["summary"][name]
            panels.append(_frame(
                record,
                name,
                f"success={metric['success_rate']:.0%} | strict reference identity | canvas="
                f"{metric['canvas_width']}x{metric['canvas_height']}",
            ).resize((640, 380)))
        canvas = Image.new("RGB", (1280, 1140), "#080a0d")
        for index, panel in enumerate(panels):
            canvas.paste(panel, (0 if index % 2 == 0 else 640, (index // 2) * 380))
        note = ImageDraw.Draw(canvas)
        note.text(
            (670, 790),
            "PARAMETERS\n"
            "detector: frozen pristine Apehex template bank\n"
            "templates: projected widths 8..65\n"
            "similarity threshold: 0.999 (calibrated Touch Cat control)\n"
            "target variants: corpus downsample or model checkpoint\n"
            "reward: authoritative first contact",
            font=_font(18),
            fill="#d4dae3",
            spacing=8,
        )
        frames.append(canvas)
    frames[0].save(
        ARTIFACTS / "legibility_contact_assay.gif",
        save_all=True,
        append_images=frames[1:],
        duration=125,
        loop=0,
        optimize=True,
    )
    sheet_indices = sorted(set([0, length // 3, 2 * length // 3, length - 1]))
    sheet = Image.new("RGB", (1280, 1140 * len(sheet_indices)), "#080a0d")
    for row, index in enumerate(sheet_indices):
        sheet.paste(frames[index], (0, row * 1140))
    sheet.save(ARTIFACTS / "legibility_contact_sheet.png")
    frame_dir = ARTIFACTS / "frames"
    frame_dir.mkdir(exist_ok=True)
    for index, frame in enumerate(frames):
        frame.save(frame_dir / f"{index:04d}.png")


def build_html(result: dict) -> None:
    rows = ""
    for name, metric in result["summary"].items():
        rows += (
            f"<tr><td>{html.escape(name)}</td><td>{html.escape(metric['family'])}</td>"
            f"<td>{metric['canvas_width']}x{metric['canvas_height']}</td>"
            f"<td><b>{metric['success_rate']:.0%}</b></td></tr>"
        )
    page = f"""<!doctype html><html><head><meta charset="utf-8">
<title>Generative legibility contact assay</title><style>
body{{background:#0b0d10;color:#d7dde6;font:14px/1.55 ui-monospace,monospace;
max-width:1000px;margin:30px auto;padding:0 20px}}h1{{font-size:24px}}
.note{{background:#151a21;border:1px solid #293342;border-radius:8px;padding:14px}}
table{{border-collapse:collapse;width:100%;margin:20px 0}}td,th{{padding:8px;
border-bottom:1px solid #28313d;text-align:left}}th{{color:#8fa5bc}}
a{{color:#78c8ff}}img{{max-width:100%;border:1px solid #293342}}code{{color:#f2ca72}}
</style></head><body><h1>Generative legibility becomes behavior</h1>
<div class="note">The target cat canvas changes; the world seeds, observation-only
controller, distractors, and exact contact predicate do not. The policy keeps a
frozen bank of pristine Apehex cat projections. This first assay measures strict
identity-preserving legibility, not general cat semantics. It is a smoke-test
instrument, not yet a learned RL policy.</div>
<table><tr><th>variant</th><th>family</th><th>canvas</th>
<th>touch success</th></tr>{rows}</table>
<p><a href="legibility_contact_assay.gif">GIF replay</a> ·
<a href="legibility_contact_assay.mp4">MP4 replay</a> ·
<a href="results.json">machine-readable results</a></p>
<img src="legibility_contact_sheet.png"></body></html>"""
    (ARTIFACTS / "index.html").write_text(page)


def main():
    result = json.loads((ARTIFACTS / "results.json").read_text())
    build_media(result)
    build_html(result)


if __name__ == "__main__":
    main()
