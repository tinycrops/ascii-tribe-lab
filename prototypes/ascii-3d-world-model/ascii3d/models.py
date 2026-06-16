"""Neural dynamics and conditional ASCII renderer."""

from __future__ import annotations

import torch
from torch import nn

from .scene import ACTIONS, GLYPHS, HEIGHT, WIDTH


STATE_DIM = 6


class DynamicsModel(nn.Module):
    def __init__(self, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(STATE_DIM + len(ACTIONS), hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, STATE_DIM),
        )

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        one_hot = torch.nn.functional.one_hot(
            action, num_classes=len(ACTIONS)
        ).to(state.dtype)
        delta = self.net(torch.cat([state, one_hot], dim=-1))
        out = state + delta
        # Normalize sine/cosine pairs so rollouts remain on their manifolds.
        actor = torch.nn.functional.normalize(out[:, 2:4], dim=-1)
        camera_angle = torch.atan2(out[:, 4], out[:, 5]).clamp(-0.48, 0.48)
        camera = torch.stack(
            [torch.sin(camera_angle), torch.cos(camera_angle)], dim=-1
        )
        position = torch.stack(
            [
                out[:, 0].clamp(-1.0, 1.0),
                out[:, 1].clamp((2.3 - 6.5) / 4.5, (10.8 - 6.5) / 4.5),
            ],
            dim=-1,
        )
        return torch.cat([position, actor, camera], dim=-1)


class AsciiRenderer(nn.Module):
    """Decode a six-dimensional scene state into a 32x64 glyph grid."""

    def __init__(self, base: int = 96):
        super().__init__()
        self.seed = nn.Sequential(
            nn.Linear(STATE_DIM, base * 4 * 8),
            nn.SiLU(),
            nn.Linear(base * 4 * 8, base * 4 * 8),
            nn.SiLU(),
        )
        self.decoder = nn.Sequential(
            nn.Unflatten(1, (base, 4, 8)),
            nn.ConvTranspose2d(base, base, 4, 2, 1),
            nn.GroupNorm(8, base),
            nn.SiLU(),
            nn.ConvTranspose2d(base, base // 2, 4, 2, 1),
            nn.GroupNorm(8, base // 2),
            nn.SiLU(),
            nn.ConvTranspose2d(base // 2, base // 4, 4, 2, 1),
            nn.GroupNorm(8, base // 4),
            nn.SiLU(),
            nn.Conv2d(base // 4, len(GLYPHS), 3, padding=1),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        logits = self.decoder(self.seed(state))
        if logits.shape[-2:] != (HEIGHT, WIDTH):
            raise RuntimeError(f"Unexpected renderer shape: {tuple(logits.shape)}")
        return logits
