import numpy as np

from ascii3d.scene import SceneState, apply_action, render


def test_renderer_has_perspective_content():
    ids = render(SceneState(-2.0, 4.0, 0.0, 0.0))
    assert ids.shape == (32, 64)
    assert np.count_nonzero(ids) > 100
    assert len(np.unique(ids)) >= 6


def test_forward_changes_world_position():
    state = SceneState(0.0, 4.0, 0.0, 0.0)
    moved = apply_action(state, "forward")
    assert moved.actor_z > state.actor_z


def test_camera_orbit_changes_render():
    state = SceneState(-2.0, 5.0, 0.2, 0.0)
    orbit = apply_action(state, "orbit_right")
    assert not np.array_equal(render(state), render(orbit))
