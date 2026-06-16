#!/usr/bin/env python3
"""Roll out learned dynamics and renderer into an animated ASCII world."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from ascii3d.models import AsciiRenderer, DynamicsModel
from ascii3d.scene import ACTIONS, GLYPHS, SceneState, decode, render


ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"


def predicted_grid(renderer, vector):
    with torch.no_grad():
        logits = renderer(vector)
        return logits.argmax(1)[0].cpu().numpy()


def ascii_image(ids, title, subtitle):
    text = decode(ids)
    lines = text.splitlines()
    cell_w, cell_h = 11, 18
    width, height = 64 * cell_w + 60, 32 * cell_h + 105
    image = Image.new("RGB", (width, height), "#0b0d10")
    draw = ImageDraw.Draw(image)
    title_font = ImageFont.truetype(FONT, 25)
    body_font = ImageFont.truetype(FONT, 16)
    grid_font = ImageFont.truetype(FONT, 16)
    draw.text((28, 18), title, font=title_font, fill="#65c7f7")
    draw.text((28, 53), subtitle, font=body_font, fill="#e6bd63")
    colors = {
        "A": "#79d487",
        "o": "#79d487",
        "#": "#d7dae0",
        "+": "#bd93f9",
        ".": "#59616d",
        ",": "#6e7784",
        ":": "#778391",
    }
    y0 = 88
    for y, line in enumerate(lines):
        for x, glyph in enumerate(line):
            draw.text(
                (28 + x * cell_w, y0 + y * cell_h),
                glyph,
                font=grid_font,
                fill=colors.get(glyph, "#aeb4be"),
            )
    return image


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(
        ART / "ascii3d_model.pt", map_location=device, weights_only=True
    )
    renderer = AsciiRenderer().to(device)
    dynamics = DynamicsModel().to(device)
    renderer.load_state_dict(checkpoint["renderer"])
    dynamics.load_state_dict(checkpoint["dynamics"])
    renderer.eval()
    dynamics.eval()

    state = SceneState(-3.0, 3.0, 0.0, 0.0)
    vector = torch.from_numpy(state.vector())[None].to(device)
    script = (
        ["forward"] * 3
        + ["turn_right"] * 5
        + ["forward"] * 9
        + ["turn_left"] * 5
        + ["forward"] * 5
        + ["orbit_right"] * 2
        + ["turn_right"] * 4
        + ["forward"] * 5
        + ["orbit_left"] * 3
    )

    frames = []
    rollout = []
    for index, action in enumerate(["observe"] + script):
        if action != "observe":
            action_tensor = torch.tensor(
                [ACTIONS.index(action)], device=device
            )
            with torch.no_grad():
                vector = dynamics(vector, action_tensor)
        ids = predicted_grid(renderer, vector)
        decoded = SceneState.from_vector(vector[0].detach().cpu().numpy())
        rollout.append(
            {
                "frame": index,
                "action": action,
                "predicted_state": {
                    "actor_x": decoded.actor_x,
                    "actor_z": decoded.actor_z,
                    "actor_yaw": decoded.actor_yaw,
                    "camera_yaw": decoded.camera_yaw,
                },
            }
        )
        frames.append(
            ascii_image(
                ids,
                "LEARNED ASCII 3D WORLD",
                f"frame {index:02d}  action={action:<11}  model-predicted state + render",
            )
        )

    gif = ART / "learned_ascii3d.gif"
    frames[0].save(
        gif,
        save_all=True,
        append_images=frames[1:],
        duration=180,
        loop=0,
        optimize=False,
        disposal=2,
    )
    frames[0].save(ART / "learned_ascii3d_first_frame.png")
    frames[len(frames) // 2].save(ART / "learned_ascii3d_mid_frame.png")
    frames[-1].save(ART / "learned_ascii3d_last_frame.png")
    picks = [0, len(frames) // 3, 2 * len(frames) // 3, len(frames) - 1]
    contact = Image.new("RGB", (frames[0].width * 2, frames[0].height * 2), "#0b0d10")
    for index, pick in enumerate(picks):
        contact.paste(frames[pick], ((index % 2) * frames[0].width, (index // 2) * frames[0].height))
    contact.save(ART / "learned_ascii3d_contact_sheet.png")
    (ART / "rollout.json").write_text(json.dumps(rollout, indent=2))

    # Held-out teacher comparison is diagnostic only; it is not used in the GIF.
    comparisons = []
    for frame_index in (0, len(rollout) // 2, len(rollout) - 1):
        item = rollout[frame_index]
        s = SceneState(**item["predicted_state"])
        teacher = render(s)
        predicted = predicted_grid(
            renderer, torch.from_numpy(s.vector())[None].to(device)
        )
        comparisons.append(np.concatenate([teacher, predicted], axis=1))
    comparison = np.concatenate(comparisons, axis=0)
    ascii_image(
        comparison[:, :64],
        "TEACHER CHECK",
        "selected rollout states; metrics.json contains held-out scores",
    ).save(ART / "diagnostic_teacher_frame.png")
    print("wrote", gif, "frames", len(frames))


if __name__ == "__main__":
    main()
