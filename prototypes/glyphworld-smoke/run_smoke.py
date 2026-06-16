#!/usr/bin/env python3
"""Run the minimal GlyphWorld embodiment loop."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from glyphworld import GlyphWorld, SMOKE_WORLD


def main() -> None:
    world = GlyphWorld(SMOKE_WORLD)
    print("INITIAL WORLD")
    print(world.canvas)

    commands = [
        "Move the cat under the table.",
        "Where is the cat?",
        "Open the door.",
        "What changed?",
        "Undo the last action.",
    ]
    for command in commands:
        result = world.step(command)
        print(f"\n> {command}")
        if result.prediction:
            print("prediction:", result.prediction.description)
        print("response:", result.response)
        print(result.canvas)

    cat = world.state.entities["cat"]
    door = world.state.entities["door"]
    table = world.state.entities["table"]
    assert cat.center[1] == max(y for _, y in table.cells) + 1
    assert door.attributes["open"] is False
    print("\nGLYPHWORLD_SMOKE_OK")


if __name__ == "__main__":
    main()
