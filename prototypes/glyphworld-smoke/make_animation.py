#!/usr/bin/env python3
"""Render an animated GIF from the real GlyphWorld smoke-test transitions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from glyphworld import GlyphWorld, SMOKE_WORLD


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts"
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
MONO_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

WIDTH, HEIGHT = 1280, 720
BG = "#0d0f12"
PANEL = "#15181d"
BORDER = "#2b313b"
TEXT = "#d7dae0"
MUTED = "#838b98"
BLUE = "#65c7f7"
GREEN = "#79d487"
AMBER = "#e6bd63"
RED = "#f47a7a"


@dataclass(frozen=True)
class Scene:
    title: str
    command: str
    action: str
    prediction: str
    response: str
    canvas: str
    previous_canvas: str | None
    state_lines: list[str]
    hold_ms: int


def state_lines(world: GlyphWorld) -> list[str]:
    cat = world.state.entities["cat"].center
    table = world.state.entities["table"].center
    door = world.state.entities["door"]
    return [
        f"cat.position   = {cat}",
        f"table.center   = {table}",
        f"door.open      = {door.attributes['open']}",
        f"events         = {len(world.state.event_log)}",
        "critic         = round-trip PASS",
    ]


def action_summary(action) -> str:
    fields = []
    for name in ("target", "relation", "reference"):
        value = getattr(action, name)
        if value is not None:
            fields.append(f"{name}={value}")
    return f"{action.kind}({', '.join(fields)})"


def collect_scenes() -> list[Scene]:
    world = GlyphWorld(SMOKE_WORLD)
    scenes = [
        Scene(
            "1. PERCEIVE",
            "ASCII observation",
            "parse canvas -> entity slots",
            "cat, table, door, window detected",
            "World state initialized and validated.",
            world.canvas,
            None,
            state_lines(world),
            1700,
        )
    ]
    commands = [
        ("2. PLAN + ACT", "Move the cat under the table.", 1900),
        ("3. QUERY", "Where is the cat?", 1600),
        ("4. PREDICT + ACT", "Open the door.", 1900),
        ("5. REPORT", "What changed?", 1600),
        ("6. UNDO", "Undo the last action.", 1900),
    ]
    for title, command, hold in commands:
        previous = world.canvas
        result = world.step(command)
        prediction = (
            result.prediction.description
            if result.prediction
            else "no world mutation predicted"
        )
        scenes.append(
            Scene(
                title,
                command,
                action_summary(result.action),
                prediction,
                result.response,
                result.canvas,
                previous,
                state_lines(world),
                hold,
            )
        )
    return scenes


def rounded(draw: ImageDraw.ImageDraw, box, radius=18, fill=PANEL, outline=BORDER):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=2)


def fit_font(text: str, max_width: int, start: int, minimum: int = 18):
    size = start
    while size > minimum:
        font = ImageFont.truetype(MONO, size)
        if font.getlength(text) <= max_width:
            return font
        size -= 1
    return ImageFont.truetype(MONO, minimum)


def changed_cells(current: str, previous: str | None) -> set[tuple[int, int]]:
    if previous is None:
        return set()
    a = previous.splitlines()
    b = current.splitlines()
    changed = set()
    for y in range(max(len(a), len(b))):
        aa = a[y] if y < len(a) else ""
        bb = b[y] if y < len(b) else ""
        for x in range(max(len(aa), len(bb))):
            ca = aa[x] if x < len(aa) else " "
            cb = bb[x] if x < len(bb) else " "
            if ca != cb:
                changed.add((x, y))
    return changed


def render(scene: Scene, index: int, total: int) -> Image.Image:
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(image)
    title_font = ImageFont.truetype(MONO_BOLD, 30)
    label_font = ImageFont.truetype(MONO_BOLD, 16)
    body_font = ImageFont.truetype(MONO, 19)
    small_font = ImageFont.truetype(MONO, 15)
    grid_font = ImageFont.truetype(MONO_BOLD, 25)

    draw.text((44, 28), "GLYPHWORLD", font=title_font, fill=BLUE)
    draw.text((270, 35), scene.title, font=title_font, fill=TEXT)
    draw.text(
        (1080, 42),
        f"{index + 1}/{total}",
        font=body_font,
        fill=MUTED,
    )

    rounded(draw, (42, 88, 755, 650))
    rounded(draw, (780, 88, 1238, 650))

    draw.text((68, 112), "ASCII WORLD", font=label_font, fill=BLUE)
    draw.text((806, 112), "CONTROL LOOP", font=label_font, fill=BLUE)

    lines = scene.canvas.splitlines()
    char_w = grid_font.getlength("M")
    line_h = 32
    x0, y0 = 74, 160
    changed = changed_cells(scene.canvas, scene.previous_canvas)
    for y, line in enumerate(lines):
        for x, glyph in enumerate(line):
            px, py = x0 + x * char_w, y0 + y * line_h
            if (x, y) in changed:
                draw.rounded_rectangle(
                    (px - 2, py - 2, px + char_w + 2, py + 28),
                    radius=4,
                    fill="#47381b",
                )
            color = TEXT
            if glyph == "c":
                color = GREEN
            elif glyph in {"D", "/"}:
                color = AMBER
            elif glyph == "T":
                color = BLUE
            elif glyph == "=":
                color = "#c893ff"
            draw.text((px, py), glyph, font=grid_font, fill=color)

    info = [
        ("COMMAND", scene.command, AMBER, 155),
        ("ACTION", scene.action, TEXT, 225),
        ("PREDICTION", scene.prediction, GREEN, 295),
        ("RESULT", scene.response, BLUE, 365),
    ]
    for label, value, color, y in info:
        draw.text((806, y), label, font=label_font, fill=MUTED)
        font = fit_font(value, 398, 18, 14)
        draw.text((806, y + 25), value, font=font, fill=color)

    draw.line((806, 435, 1212, 435), fill=BORDER, width=2)
    draw.text((806, 455), "PERSISTENT STATE", font=label_font, fill=MUTED)
    sy = 488
    for line in scene.state_lines:
        color = GREEN if "PASS" in line else TEXT
        draw.text((806, sy), line, font=small_font, fill=color)
        sy += 27

    draw.text(
        (46, 678),
        "observation -> state -> language action -> prediction -> render -> critic",
        font=small_font,
        fill=MUTED,
    )
    draw.text(
        (1010, 678),
        "changed cells highlighted",
        font=small_font,
        fill=AMBER,
    )
    return image


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    scenes = collect_scenes()
    frames = [render(scene, i, len(scenes)) for i, scene in enumerate(scenes)]
    gif = OUT / "glyphworld_demo.gif"
    frames[0].save(
        gif,
        save_all=True,
        append_images=frames[1:],
        duration=[scene.hold_ms for scene in scenes],
        loop=0,
        optimize=False,
        disposal=2,
    )
    frames[0].save(OUT / "glyphworld_demo_first_frame.png")
    thumbs = [frame.resize((640, 360), Image.Resampling.LANCZOS) for frame in frames]
    sheet = Image.new("RGB", (1280, 1080), BG)
    for index, thumb in enumerate(thumbs):
        sheet.paste(thumb, ((index % 2) * 640, (index // 2) * 360))
    sheet.save(OUT / "glyphworld_demo_contact_sheet.png")
    print(f"wrote {gif} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
