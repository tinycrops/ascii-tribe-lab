"""Render the chart-to-hierarchy mapping and retrieval result as an animation."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont

from harada import DIRECTIONS, node_at, offset_name, subgoal_inner_label, subgoal_outer_label, xy_to_label


HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
W, H = 1280, 720
BG = "#0b1020"
GRID = "#31405f"
TEXT = "#edf4ff"
MUTED = "#9eb0cc"
CYAN = "#58d6e7"
GOLD = "#f5c451"
PINK = "#ef79b9"


def font(size: int, bold: bool = False):
    name = "DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size)


def chart(draw: ImageDraw.ImageDraw, selected: tuple[int, int] | None, phase: float) -> None:
    ox, oy, cell = 70, 100, 52
    for y in range(9):
        for x in range(9):
            label = xy_to_label(x, y)
            node = node_at(label)
            box_y = oy + (8 - y) * cell
            fill = "#111a31"
            if node.kind == "main":
                fill = "#263d42"
            if selected is not None and node.parent == selected:
                fill = "#26364e"
            draw.rectangle((ox + x * cell, box_y, ox + (x + 1) * cell, box_y + cell), fill=fill, outline=GRID, width=1)
            draw.text((ox + x * cell + 10, box_y + 15), label, font=font(17), fill=TEXT if node.kind != "task" else MUTED)

    # Emphasize the recursive 3x3 boundaries.
    for cut in (0, 3, 6, 9):
        draw.line((ox + cut * cell, oy, ox + cut * cell, oy + 9 * cell), fill=CYAN, width=3)
        draw.line((ox, oy + cut * cell, ox + 9 * cell, oy + cut * cell), fill=CYAN, width=3)

    if selected is not None:
        for label, color in (
            (subgoal_inner_label(selected), GOLD),
            (subgoal_outer_label(selected), PINK),
        ):
            x = ord(label[0]) - ord("A")
            y = int(label[1]) - 1
            box_y = oy + (8 - y) * cell
            width = 3 + round(3 * phase)
            draw.rectangle((ox + x * cell + 2, box_y + 2, ox + (x + 1) * cell - 2, box_y + cell - 2), outline=color, width=width)


def hierarchy(draw: ImageDraw.ImageDraw, selected: tuple[int, int], results: dict, progress: float) -> None:
    cx, top = 920, 135
    draw.ellipse((cx - 43, top - 43, cx + 43, top + 43), fill="#263d42", outline=CYAN, width=3)
    draw.text((cx - 24, top - 10), "E5", font=font(22, True), fill=TEXT)
    radius = 150
    positions = {}
    for index, direction in enumerate(DIRECTIONS):
        angle = index * 6.283185 / 8 - 1.5708
        import math
        px = cx + int(radius * math.cos(angle))
        py = top + 155 + int(90 * math.sin(angle))
        positions[direction] = (px, py)
        color = GOLD if direction == selected else GRID
        draw.line((cx, top + 43, px, py - 22), fill=color, width=3 if direction == selected else 1)
        draw.ellipse((px - 31, py - 22, px + 31, py + 22), fill="#18233e", outline=color, width=2)
        draw.text((px - 19, py - 8), subgoal_outer_label(direction), font=font(16, True), fill=TEXT)

    px, py = positions[selected]
    child_y = 475
    for index, direction in enumerate(DIRECTIONS):
        child_x = 680 + index * 70
        draw.line((px, py + 22, child_x, child_y - 17), fill=PINK, width=1)
        draw.rectangle((child_x - 22, child_y - 17, child_x + 22, child_y + 17), fill="#251b39", outline=PINK)
        draw.text((child_x - 8, child_y - 7), str(index + 1), font=font(14, True), fill=TEXT)

    row = results["retrieval"][3]
    draw.text((650, 550), "COMPOSITIONAL RETRIEVAL", font=font(22, True), fill=CYAN)
    draw.text((650, 590), f"flat scan:         {row['flat_comparisons']} comparisons", font=font(18), fill=TEXT)
    draw.text((650, 620), f"Harada hierarchy: {row['hierarchical_comparisons']} comparisons", font=font(18), fill=GOLD)
    draw.text((650, 650), f"noise={row['noise']:.1f}  accuracy={row['hierarchical_accuracy']:.3f}", font=font(17), fill=MUTED)


def frame(index: int, count: int, results: dict) -> Image.Image:
    image = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(image)
    draw.text((55, 28), "HARADA GOAL SPACE", font=font(34, True), fill=TEXT)
    draw.text((55, 67), "81 chart positions -> 73 semantic nodes -> 16-comparison retrieval", font=font(18), fill=MUTED)
    selected = DIRECTIONS[(index // 12) % len(DIRECTIONS)]
    phase = (index % 12) / 11
    chart(draw, selected, phase)
    hierarchy(draw, selected, results, phase)
    draw.text((70, 585), f"{subgoal_inner_label(selected)} = {subgoal_outer_label(selected)}", font=font(27, True), fill=GOLD)
    draw.text((70, 625), f"alias identifies the {offset_name(selected)} subgoal", font=font(18), fill=MUTED)
    draw.text((70, 665), "D=256 | parent weight=1.35 | 8 parent + 8 local comparisons", font=font(15), fill=MUTED)
    return image


def main() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    results = json.loads((ARTIFACTS / "results.json").read_text())
    frames = [frame(index, 96, results) for index in range(96)]
    gif = ARTIFACTS / "harada_goal_space.gif"
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=90, loop=0)
    sheet = Image.new("RGB", (W * 2, H * 2), BG)
    for slot, source in enumerate((0, 24, 48, 72)):
        sheet.paste(frames[source], ((slot % 2) * W, (slot // 2) * H))
    sheet.resize((1280, 720)).save(ARTIFACTS / "harada_goal_space_contact_sheet.png")

    frame_dir = ARTIFACTS / "frames"
    frame_dir.mkdir(exist_ok=True)
    for index, image in enumerate(frames):
        image.save(frame_dir / f"frame_{index:04d}.png")
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-framerate", "12",
            "-i", str(frame_dir / "frame_%04d.png"), "-c:v", "libx264",
            "-pix_fmt", "yuv420p", str(ARTIFACTS / "harada_goal_space.mp4"),
        ],
        check=True,
    )
    print(gif)


if __name__ == "__main__":
    main()

