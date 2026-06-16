"""Minimal embodied ASCII world for the isolated GlyphWorld smoke prototype.

The prototype keeps language planning, structured world state, canvas actions,
rendering, and validation as separate components. It is deliberately small,
but every accepted action must round-trip through the ASCII canvas.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import re


Position = tuple[int, int]


@dataclass
class Entity:
    name: str
    kind: str
    cells: list[Position]
    glyph: str
    attributes: dict[str, object] = field(default_factory=dict)

    @property
    def center(self) -> Position:
        x = round(sum(cell[0] for cell in self.cells) / len(self.cells))
        y = round(sum(cell[1] for cell in self.cells) / len(self.cells))
        return x, y


@dataclass
class WorldState:
    width: int
    height: int
    entities: dict[str, Entity]
    event_log: list[str] = field(default_factory=list)

    def clone(self) -> "WorldState":
        return deepcopy(self)


@dataclass(frozen=True)
class Action:
    kind: str
    target: str | None = None
    relation: str | None = None
    reference: str | None = None


@dataclass(frozen=True)
class Prediction:
    description: str
    expected: dict[str, object]


@dataclass
class StepResult:
    command: str
    action: Action
    response: str
    prediction: Prediction | None
    changed: bool
    canvas: str


class LanguagePlanner:
    """Translate a tiny natural-language command set into structured actions."""

    def plan(self, command: str) -> Action:
        text = " ".join(command.lower().strip().rstrip("?.!").split())
        if text in {"undo", "undo that", "undo the last action"}:
            return Action("undo")
        if re.fullmatch(r"(open|close) (the )?door", text):
            return Action(text.split()[0] + "_door", target="door")
        if re.fullmatch(r"(move|put) (the )?cat under (the )?table", text):
            return Action(
                "move",
                target="cat",
                relation="under",
                reference="table",
            )
        if text in {"where is the cat", "where am i"}:
            return Action("locate", target="cat")
        if text in {"what changed", "what changed after the last action"}:
            return Action("report_change")
        if text in {"show the world", "render", "look"}:
            return Action("render")
        raise ValueError(f"Unsupported command: {command!r}")


class TransitionModel:
    """Predict and execute consequences in structured state space."""

    def predict(self, state: WorldState, action: Action) -> Prediction | None:
        if action.kind == "move":
            target = state.entities[action.target]
            reference = state.entities[action.reference]
            x, _ = reference.center
            y = max(cell[1] for cell in reference.cells) + 1
            return Prediction(
                f"{target.name} will move under {reference.name} to ({x}, {y})",
                {"target": target.name, "position": (x, y)},
            )
        if action.kind in {"open_door", "close_door"}:
            opened = action.kind == "open_door"
            return Prediction(
                f"door will become {'open' if opened else 'closed'}",
                {"target": "door", "open": opened},
            )
        return None

    def apply(self, state: WorldState, action: Action) -> str:
        if action.kind == "move":
            reference = state.entities[action.reference]
            x, _ = reference.center
            y = max(cell[1] for cell in reference.cells) + 1
            state.entities[action.target].cells = [(x, y)]
            event = f"moved {action.target} under {action.reference} to ({x}, {y})"
        elif action.kind in {"open_door", "close_door"}:
            opened = action.kind == "open_door"
            door = state.entities["door"]
            door.attributes["open"] = opened
            door.glyph = "/" if opened else "D"
            event = f"{'opened' if opened else 'closed'} door"
        else:
            raise ValueError(f"Action {action.kind!r} does not mutate state")
        state.event_log.append(event)
        return event


class CanvasCodec:
    """Parse and render the canonical smoke-test ASCII world."""

    @staticmethod
    def parse(canvas: str) -> WorldState:
        lines = canvas.splitlines()
        if not lines:
            raise ValueError("Canvas is empty")
        width = max(len(line) for line in lines)
        lines = [line.ljust(width) for line in lines]
        height = len(lines)
        entities: dict[str, Entity] = {}

        cat_cells = [
            (x, y)
            for y, line in enumerate(lines)
            for x, glyph in enumerate(line)
            if glyph == "c"
        ]
        if len(cat_cells) != 1:
            raise ValueError(f"Expected one cat glyph, found {len(cat_cells)}")
        entities["cat"] = Entity("cat", "actor", cat_cells, "c")

        table_cells = [
            (x, y)
            for y, line in enumerate(lines)
            for x, glyph in enumerate(line)
            if glyph == "T"
        ]
        if not table_cells:
            raise ValueError("Expected a table")
        entities["table"] = Entity("table", "furniture", table_cells, "T")

        door_cells = [
            (x, y)
            for y, line in enumerate(lines)
            for x, glyph in enumerate(line)
            if glyph in {"D", "/"} and x in {0, width - 1}
        ]
        if len(door_cells) != 1:
            raise ValueError(f"Expected one boundary door, found {len(door_cells)}")
        door_x, door_y = door_cells[0]
        door_glyph = lines[door_y][door_x]
        entities["door"] = Entity(
            "door",
            "portal",
            [door_cells[0]],
            door_glyph,
            {"open": door_glyph == "/"},
        )

        window_cells = [
            (x, y)
            for y, line in enumerate(lines)
            for x, glyph in enumerate(line)
            if glyph == "="
        ]
        if window_cells:
            entities["window"] = Entity(
                "window", "portal", window_cells, "=", {"open": False}
            )

        return WorldState(width=width, height=height, entities=entities)

    @staticmethod
    def render(state: WorldState) -> str:
        grid = [[" " for _ in range(state.width)] for _ in range(state.height)]
        for x in range(state.width):
            grid[0][x] = "#"
            grid[state.height - 1][x] = "#"
        for y in range(state.height):
            grid[y][0] = "#"
            grid[y][state.width - 1] = "#"

        order = ("window", "table", "cat", "door")
        for name in order:
            entity = state.entities.get(name)
            if entity is None:
                continue
            for x, y in entity.cells:
                if not (0 <= x < state.width and 0 <= y < state.height):
                    raise ValueError(f"{name} is outside the canvas at {(x, y)}")
                grid[y][x] = entity.glyph
        return "\n".join("".join(row) for row in grid)


class StateCanvasCritic:
    """Ensure rendered observations and structured state describe one world."""

    def validate(self, state: WorldState) -> None:
        cat = state.entities["cat"]
        x, y = cat.center
        if x in {0, state.width - 1} or y in {0, state.height - 1}:
            raise ValueError("Cat cannot occupy a wall")

        rendered = CanvasCodec.render(state)
        observed = CanvasCodec.parse(rendered)
        for name in ("cat", "table", "door"):
            expected = state.entities[name]
            actual = observed.entities[name]
            if expected.cells != actual.cells:
                raise ValueError(f"{name} state/canvas position mismatch")
            if expected.glyph != actual.glyph:
                raise ValueError(f"{name} state/canvas glyph mismatch")
        if state.entities["door"].attributes != observed.entities["door"].attributes:
            raise ValueError("Door state/canvas attribute mismatch")


class GlyphWorld:
    """Closed perception, planning, transition, rendering, and critique loop."""

    def __init__(self, canvas: str):
        self.planner = LanguagePlanner()
        self.transition = TransitionModel()
        self.critic = StateCanvasCritic()
        self.state = CanvasCodec.parse(canvas)
        self._history: list[WorldState] = []
        self.critic.validate(self.state)

    @property
    def canvas(self) -> str:
        return CanvasCodec.render(self.state)

    def step(self, command: str) -> StepResult:
        action = self.planner.plan(command)
        prediction = self.transition.predict(self.state, action)

        if action.kind == "undo":
            if not self._history:
                response = "Nothing to undo."
                return StepResult(command, action, response, None, False, self.canvas)
            self.state = self._history.pop()
            self.critic.validate(self.state)
            response = "Undid the last world-changing action."
            return StepResult(command, action, response, None, True, self.canvas)

        if action.kind == "locate":
            position = self.state.entities[action.target].center
            response = f"{action.target} is at {position}."
            return StepResult(command, action, response, None, False, self.canvas)

        if action.kind == "report_change":
            response = (
                self.state.event_log[-1]
                if self.state.event_log
                else "No world-changing action has occurred."
            )
            return StepResult(command, action, response, None, False, self.canvas)

        if action.kind == "render":
            return StepResult(command, action, self.canvas, None, False, self.canvas)

        before = self.state.clone()
        candidate = self.state.clone()
        event = self.transition.apply(candidate, action)
        self.critic.validate(candidate)
        self._check_prediction(candidate, prediction)
        self._history.append(before)
        self.state = candidate
        return StepResult(command, action, event, prediction, True, self.canvas)

    @staticmethod
    def _check_prediction(state: WorldState, prediction: Prediction | None) -> None:
        if prediction is None:
            return
        target = str(prediction.expected["target"])
        entity = state.entities[target]
        if "position" in prediction.expected:
            if entity.center != prediction.expected["position"]:
                raise ValueError("Predicted and realized positions disagree")
        if "open" in prediction.expected:
            if entity.attributes["open"] != prediction.expected["open"]:
                raise ValueError("Predicted and realized door states disagree")


SMOKE_WORLD = """\
##########################
#       ==               #
#                        #
#        TTT             #
#                        #
#  c                     D
#                        #
#                        #
#                        #
#                        #
#                        #
##########################"""
