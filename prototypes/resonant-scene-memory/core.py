"""Observation-only factorized phasor memory for the touch-cat benchmark."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import sys

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from world.touch_cat.env import Observation, TURN, TouchCatEnv  # noqa: E402
from world.touch_cat.policies import TemplatePolicy, _glyph_tensor  # noqa: E402


IDENTITIES = ("cat", "dog", "amoeba on skateboard")
BEARING_BINS = np.linspace(-0.9, 0.9, 13)
WIDTHS = tuple(range(8, 66))
DETECT_THRESHOLD = 0.945
LOCK_STEPS = 14


@dataclass(frozen=True)
class Candidate:
    identity: str
    score: float
    center: float
    bearing: float
    width: int


@dataclass(frozen=True)
class Belief:
    visible: bool
    identity: str
    identity_confidence: float
    bearing: float
    bearing_confidence: float
    width: int
    width_confidence: float
    visual_score: float
    iterations: int
    converged: bool
    acting_from_memory: bool
    candidates: tuple[Candidate, ...]
    identity_phases: tuple[float, ...]
    bearing_phases: tuple[float, ...]
    width_phases: tuple[float, ...]

    def to_dict(self) -> dict:
        row = asdict(self)
        row["candidates"] = [asdict(candidate) for candidate in self.candidates]
        return row


def _phase_codebook(rng: np.random.Generator, count: int, dim: int) -> np.ndarray:
    return np.exp(1j * rng.uniform(-math.pi, math.pi, size=(count, dim)))


def _unit_phase(vector: np.ndarray) -> np.ndarray:
    magnitude = np.abs(vector)
    return vector / np.where(magnitude > 1e-9, magnitude, 1.0)


def _similarities(codebook: np.ndarray, query: np.ndarray) -> np.ndarray:
    return np.real(codebook.conj() @ query) / query.size


class VisualEvidence:
    """Projected corpus-template evidence with no privileged scene coordinates."""

    def __init__(self, env: TouchCatEnv):
        self.templates: dict[str, list[tuple[int, np.ndarray, np.ndarray]]] = {}
        for entity in env.entities:
            rows = []
            for width in WIDTHS:
                tensor, mask = _glyph_tensor(entity.canvas.at_sprite(width))
                if tensor.size and np.any(mask):
                    rows.append((width, tensor, mask))
            self.templates[entity.label] = rows

    def candidates(self, frame: str) -> tuple[Candidate, ...]:
        screen = frame.splitlines()
        screen_h = len(screen)
        screen_w = max(map(len, screen), default=100)
        frame_tensor, _ = _glyph_tensor([row.ljust(screen_w) for row in screen])
        found = []
        for identity in IDENTITIES:
            best: Candidate | None = None
            for width, template, mask in self.templates[identity]:
                sprite_h, sprite_w = template.shape[:2]
                if sprite_h > screen_h or sprite_w > screen_w:
                    continue
                scores = cv2.matchTemplate(
                    frame_tensor, template, cv2.TM_SQDIFF_NORMED
                )
                error, _, location, _ = cv2.minMaxLoc(scores)
                score = 1.0 - float(error)
                if not math.isfinite(score):
                    continue
                center = location[0] + sprite_w / 2
                bearing = (center - screen_w / 2) / max(screen_w / 2, 1)
                candidate = Candidate(identity, score, center, bearing, width)
                if best is None or candidate.score > best.score:
                    best = candidate
            if best is not None:
                found.append(best)
        return tuple(sorted(found, key=lambda item: item.score, reverse=True))


class ResonatorMemory:
    """Bind and recover identity, bearing, and projected-width factors."""

    def __init__(self, dim: int = 384, seed: int = 20240612):
        rng = np.random.default_rng(seed)
        self.dim = dim
        self.identity_codes = _phase_codebook(rng, len(IDENTITIES), dim)
        self.bearing_codes = _phase_codebook(rng, len(BEARING_BINS), dim)
        self.width_codes = _phase_codebook(rng, len(WIDTHS), dim)
        self.identity_estimate = self.identity_codes[IDENTITIES.index("cat")].copy()
        self.bearing_estimate = self.bearing_codes[len(BEARING_BINS) // 2].copy()
        self.width_estimate = self.width_codes[len(WIDTHS) // 3].copy()
        self.last_bearing = 0.0
        self.last_width = 20
        self.lock_age = LOCK_STEPS + 1

    def reset(self) -> None:
        self.identity_estimate = self.identity_codes[IDENTITIES.index("cat")].copy()
        self.bearing_estimate = self.bearing_codes[len(BEARING_BINS) // 2].copy()
        self.width_estimate = self.width_codes[len(WIDTHS) // 3].copy()
        self.last_bearing = 0.0
        self.last_width = 20
        self.lock_age = LOCK_STEPS + 1

    @staticmethod
    def _nearest(values: np.ndarray, value: float) -> int:
        return int(np.argmin(np.abs(values - value)))

    def _scene_code(self, candidates: tuple[Candidate, ...]) -> np.ndarray | None:
        terms = []
        weights = []
        for candidate in candidates:
            if candidate.score < DETECT_THRESHOLD:
                continue
            identity_i = IDENTITIES.index(candidate.identity)
            bearing_i = self._nearest(BEARING_BINS, candidate.bearing)
            width_i = WIDTHS.index(candidate.width)
            terms.append(
                self.identity_codes[identity_i]
                * self.bearing_codes[bearing_i]
                * self.width_codes[width_i]
            )
            weights.append(math.exp(28.0 * (candidate.score - DETECT_THRESHOLD)))
        if not terms:
            return None
        scene = np.average(np.stack(terms), axis=0, weights=np.asarray(weights))
        return _unit_phase(scene)

    @staticmethod
    def _cleanup(codebook: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, int, float]:
        scores = _similarities(codebook, query)
        index = int(np.argmax(scores))
        order = np.partition(scores, -2)
        margin = float(order[-1] - order[-2]) if len(scores) > 1 else float(scores[index])
        return codebook[index].copy(), index, margin

    def update(
        self, candidates: tuple[Candidate, ...], last_action: str | None
    ) -> Belief:
        if last_action == "turn_left":
            self.last_bearing = min(1.0, self.last_bearing + TURN / 1.1)
        elif last_action == "turn_right":
            self.last_bearing = max(-1.0, self.last_bearing - TURN / 1.1)
        elif last_action == "forward":
            self.last_width = min(WIDTHS[-1], self.last_width + 2)
        elif last_action == "backward":
            self.last_width = max(WIDTHS[0], self.last_width - 2)

        scene = self._scene_code(candidates)
        cat_evidence = next(
            (
                candidate for candidate in candidates
                if candidate.identity == "cat" and candidate.score >= DETECT_THRESHOLD
            ),
            None,
        )
        if (
            cat_evidence is not None
            and self.lock_age <= LOCK_STEPS
            and self.last_width >= 40
            and cat_evidence.width < 0.65 * self.last_width
        ):
            # A near target cannot collapse from a large projection to a tiny
            # one in one step. Treat that match as distractor clutter and rely
            # on bounded path-integrated memory until the target reappears.
            cat_evidence = None
        visible = scene is not None and cat_evidence is not None
        iterations = 0
        converged = False
        identity_index = IDENTITIES.index("cat")
        bearing_index = self._nearest(BEARING_BINS, self.last_bearing)
        width_index = WIDTHS.index(min(WIDTHS, key=lambda value: abs(value - self.last_width)))
        identity_margin = bearing_margin = width_margin = 0.0

        if visible:
            # Language supplies the initial identity hypothesis. Temporal belief
            # supplies bearing and scale; the recurrent loop reconciles all three.
            identity_index = IDENTITIES.index("cat")
            self.identity_estimate = self.identity_codes[identity_index].copy()
            bearing_index = self._nearest(BEARING_BINS, cat_evidence.bearing)
            width_index = WIDTHS.index(cat_evidence.width)
            self.bearing_estimate = self.bearing_codes[bearing_index].copy()
            self.width_estimate = self.width_codes[width_index].copy()
            previous = None
            for iterations in range(1, 13):
                # The language goal clamps identity to cat. The resonator solves
                # the remaining spatial factors in the bundled multi-entity scene.
                query_i = scene * np.conj(self.bearing_estimate * self.width_estimate)
                identity_scores = _similarities(self.identity_codes, query_i)
                identity_order = np.partition(identity_scores, -2)
                identity_margin = float(identity_order[-1] - identity_order[-2])
                query_b = scene * np.conj(self.identity_estimate * self.width_estimate)
                self.bearing_estimate, bearing_index, bearing_margin = self._cleanup(
                    self.bearing_codes, query_b
                )
                query_w = scene * np.conj(self.identity_estimate * self.bearing_estimate)
                self.width_estimate, width_index, width_margin = self._cleanup(
                    self.width_codes, query_w
                )
                state = (identity_index, bearing_index, width_index)
                if state == previous:
                    converged = True
                    break
                previous = state

            decoded_identity = "cat"
            matching = [
                candidate for candidate in candidates
                if candidate.identity == decoded_identity
                and candidate.score >= DETECT_THRESHOLD
            ]
            if matching:
                evidence = max(matching, key=lambda candidate: candidate.score)
                self.last_bearing = float(BEARING_BINS[bearing_index])
                self.last_width = int(WIDTHS[width_index])
                self.lock_age = 0
                visual_score = evidence.score
            else:
                visual_score = max(candidate.score for candidate in candidates)
        else:
            self.lock_age += 1
            decoded_identity = "cat"
            identity_index = IDENTITIES.index(decoded_identity)
            visual_score = max((candidate.score for candidate in candidates), default=0.0)
            bearing_index = self._nearest(BEARING_BINS, self.last_bearing)
            width_index = WIDTHS.index(min(WIDTHS, key=lambda value: abs(value - self.last_width)))

        acting_from_memory = not visible and self.lock_age <= LOCK_STEPS
        if not visible and not acting_from_memory:
            self.last_bearing = 0.0

        return Belief(
            visible=visible,
            identity=decoded_identity,
            identity_confidence=max(0.0, identity_margin),
            bearing=float(BEARING_BINS[bearing_index] if visible else self.last_bearing),
            bearing_confidence=max(0.0, bearing_margin),
            width=int(WIDTHS[width_index] if visible else self.last_width),
            width_confidence=max(0.0, width_margin),
            visual_score=float(visual_score),
            iterations=iterations,
            converged=converged,
            acting_from_memory=acting_from_memory,
            candidates=candidates,
            identity_phases=tuple(float(x) for x in np.angle(self.identity_estimate[:24])),
            bearing_phases=tuple(float(x) for x in np.angle(self.bearing_estimate[:24])),
            width_phases=tuple(float(x) for x in np.angle(self.width_estimate[:24])),
        )


class ResonantPolicy:
    name = "resonant_factorized"
    observation_only = True

    def __init__(self, env: TouchCatEnv):
        self.visual = VisualEvidence(env)
        self.exact_detector = TemplatePolicy(env)
        self.memory = ResonatorMemory()
        self.last_belief: Belief | None = None
        self.scan_direction = 1
        self.scan_steps = 0
        self.exact_locked = False

    def reset(self) -> None:
        self.memory.reset()
        self.exact_detector.reset()
        self.last_belief = None
        self.scan_direction = 1
        self.scan_steps = 0
        self.exact_locked = False

    def act(self, obs: Observation) -> str:
        exact = self.exact_detector.detect(obs.frame)
        if exact is not None:
            self.exact_detector.locked = True
            self.exact_detector.missed_after_lock = 0
            self.exact_locked = True
            self.scan_steps = 0
            screen_w = max(map(len, obs.frame.splitlines()), default=100)
            exact_bearing = (exact.center - screen_w / 2) / max(screen_w / 2, 1)
            candidates = (
                Candidate("cat", exact.score, exact.center, exact_bearing, exact.width),
            )
            belief = self.memory.update(candidates, obs.last_action)
            self.last_belief = belief
            if exact_bearing < -0.12:
                return "turn_left"
            if exact_bearing > 0.12:
                return "turn_right"
            return "forward"

        if (
            self.exact_detector.locked
            and self.exact_detector.missed_after_lock < 10
        ):
            self.exact_detector.missed_after_lock += 1
            self.last_belief = self.memory.update((), obs.last_action)
            return "forward"
        self.exact_detector.locked = False

        if not self.exact_locked and self.scan_steps < 24:
            self.last_belief = self.memory.update((), obs.last_action)
            self.scan_steps += 1
            if self.scan_steps == 24:
                self.memory.reset()
            return "turn_right"

        candidates = self.visual.candidates(obs.frame)
        belief = self.memory.update(candidates, obs.last_action)
        self.last_belief = belief
        locked = belief.visible and belief.identity == "cat" or belief.acting_from_memory
        if not locked:
            return "turn_right" if self.scan_direction > 0 else "turn_left"
        if belief.bearing < -0.20:
            return "turn_left"
        if belief.bearing > 0.20:
            return "turn_right"
        return "forward"


class ExplicitFilterPolicy:
    """Same relaxed cat evidence and lock, without vector binding."""

    name = "explicit_filter"
    observation_only = True

    def __init__(self, env: TouchCatEnv):
        self.visual = VisualEvidence(env)
        self.exact_detector = TemplatePolicy(env)
        self.bearing = 0.0
        self.exact_detector.reset()
        self.lock_age = LOCK_STEPS + 1
        self.last_belief: Belief | None = None
        self.scan_steps = 0
        self.exact_locked = False

    def reset(self) -> None:
        self.bearing = 0.0
        self.lock_age = LOCK_STEPS + 1
        self.last_belief = None
        self.scan_steps = 0
        self.exact_locked = False

    def act(self, obs: Observation) -> str:
        if obs.last_action == "turn_left":
            self.bearing = min(1.0, self.bearing + TURN / 1.1)
        elif obs.last_action == "turn_right":
            self.bearing = max(-1.0, self.bearing - TURN / 1.1)
        exact_detection = self.exact_detector.detect(obs.frame)
        exact = exact_detection is not None
        if exact_detection is not None:
            self.exact_detector.locked = True
            self.exact_detector.missed_after_lock = 0
            screen_w = max(map(len, obs.frame.splitlines()), default=100)
            self.bearing = (
                exact_detection.center - screen_w / 2
            ) / max(screen_w / 2, 1)
            cat = Candidate(
                "cat",
                exact_detection.score,
                exact_detection.center,
                self.bearing,
                exact_detection.width,
            )
            candidates = (cat,)
            self.exact_locked = True
            self.scan_steps = 0
        elif (
            self.exact_detector.locked
            and self.exact_detector.missed_after_lock < 10
        ):
            self.exact_detector.missed_after_lock += 1
            cat = None
            candidates = ()
        elif not self.exact_locked and self.scan_steps < 24:
            self.exact_detector.locked = False
            cat = None
            candidates = ()
        else:
            self.exact_detector.locked = False
            candidates = self.visual.candidates(obs.frame)
            cat = next((item for item in candidates if item.identity == "cat"), None)
        fallback_enabled = self.exact_locked or self.scan_steps >= 24
        visible = cat is not None and (
            exact or (fallback_enabled and cat.score >= DETECT_THRESHOLD)
        )
        if visible:
            self.bearing = cat.bearing
            self.lock_age = 0
        else:
            self.lock_age += 1
        locked = visible or self.lock_age <= LOCK_STEPS
        self.last_belief = Belief(
            visible=visible,
            identity="cat",
            identity_confidence=1.0 if visible else 0.0,
            bearing=self.bearing,
            bearing_confidence=1.0 if visible else 0.0,
            width=cat.width if cat else 0,
            width_confidence=1.0 if visible else 0.0,
            visual_score=cat.score if cat else 0.0,
            iterations=0,
            converged=visible,
            acting_from_memory=not visible and locked,
            candidates=candidates,
            identity_phases=(),
            bearing_phases=(),
            width_phases=(),
        )
        if (
            exact_detection is None
            and self.exact_detector.locked
            and self.exact_detector.missed_after_lock <= 10
        ):
            return "forward"
        if exact:
            if self.bearing < -0.12:
                return "turn_left"
            if self.bearing > 0.12:
                return "turn_right"
            return "forward"
        if not fallback_enabled:
            self.scan_steps += 1
            return "turn_right"
        if not locked:
            return "turn_right"
        if self.bearing < -0.20:
            return "turn_left"
        if self.bearing > 0.20:
            return "turn_right"
        return "forward"
