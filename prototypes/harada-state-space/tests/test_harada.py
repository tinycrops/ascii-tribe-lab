from harada import (
    DIRECTIONS,
    GoalNode,
    aliases,
    children,
    node_at,
    semantic_nodes,
    subgoal_inner_label,
    subgoal_outer_label,
)


def test_given_aliases():
    expected = {
        "D6": "B8",
        "E6": "E8",
        "F6": "H8",
        "D5": "B5",
        "F5": "H5",
        "D4": "B2",
        "E4": "E2",
        "F4": "H2",
    }
    for inner, outer in expected.items():
        assert node_at(inner) == node_at(outer)


def test_chart_is_root_eight_subgoals_and_sixty_four_tasks():
    nodes = semantic_nodes()
    assert len(nodes) == 73
    assert sum(node.kind == "main" for node in nodes) == 1
    assert sum(node.kind == "subgoal" for node in nodes) == 8
    assert sum(node.kind == "task" for node in nodes) == 64


def test_each_non_leaf_has_eight_children():
    root = GoalNode("main")
    assert len(children(root)) == 8
    assert all(len(children(child)) == 8 for child in children(root))


def test_all_subgoals_have_exactly_two_display_positions():
    for direction in DIRECTIONS:
        node = GoalNode("subgoal", direction)
        assert aliases(node) == (
            subgoal_inner_label(direction),
            subgoal_outer_label(direction),
        )

