from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from glyphworld import CanvasCodec, GlyphWorld, SMOKE_WORLD


def test_canvas_round_trip_preserves_world_state():
    state = CanvasCodec.parse(SMOKE_WORLD)
    observed = CanvasCodec.parse(CanvasCodec.render(state))
    assert observed.entities["cat"].cells == state.entities["cat"].cells
    assert observed.entities["table"].cells == state.entities["table"].cells
    assert observed.entities["door"].attributes == {"open": False}


def test_move_cat_under_table_updates_state_and_canvas():
    world = GlyphWorld(SMOKE_WORLD)
    result = world.step("Move the cat under the table.")
    table = world.state.entities["table"]
    expected = (table.center[0], max(y for _, y in table.cells) + 1)
    assert result.changed
    assert world.state.entities["cat"].center == expected
    assert result.prediction.expected["position"] == expected
    assert CanvasCodec.parse(world.canvas).entities["cat"].center == expected


def test_open_report_and_undo_are_stateful():
    world = GlyphWorld(SMOKE_WORLD)
    world.step("Open the door.")
    assert world.state.entities["door"].attributes["open"] is True
    assert world.step("What changed?").response == "opened door"
    world.step("Undo the last action.")
    assert world.state.entities["door"].attributes["open"] is False
    assert "D" in world.canvas


def test_query_does_not_create_undo_history():
    world = GlyphWorld(SMOKE_WORLD)
    world.step("Where is the cat?")
    result = world.step("Undo")
    assert result.changed is False
    assert result.response == "Nothing to undo."


def test_multi_step_world_state_survives_undo():
    world = GlyphWorld(SMOKE_WORLD)
    original_cat = world.state.entities["cat"].center
    world.step("Move the cat under the table.")
    moved_cat = world.state.entities["cat"].center
    world.step("Open the door.")
    world.step("Undo")
    assert world.state.entities["cat"].center == moved_cat
    assert world.state.entities["door"].attributes["open"] is False
    world.step("Undo")
    assert world.state.entities["cat"].center == original_cat
