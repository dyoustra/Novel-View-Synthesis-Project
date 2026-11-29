import numpy as np

from nvs.web_export import alignment_matrix, estimate_up, to_three_camera


def _rot(axis, deg):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    a = np.radians(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def _robot_cameras(world_rot=np.eye(3), n=40, seed=0):
    """Cameras at a fixed height (y = -1.5 with OpenCV-style world y-down), looking roughly
    along +z and slightly down, then rotated by an arbitrary world rotation."""
    rng = np.random.default_rng(seed)
    c2ws = []
    for _ in range(n):
        c = np.array([rng.uniform(-3, 3), -1.5, rng.uniform(-3, 3)])
        R = _rot([0, 1, 0], rng.uniform(-30, 30)) @ _rot([1, 0, 0], -20)  # yaw, then pitch down
        m = np.eye(4)
        m[:3, :3] = world_rot @ R
        m[:3, 3] = world_rot @ c
        c2ws.append(m)
    return np.array(c2ws)


def test_up_is_plane_normal_pointing_against_camera_down():
    W = _rot([1, 2, 3], 70)
    up = estimate_up(_robot_cameras(W))
    assert np.allclose(up, W @ np.array([0, -1.0, 0]), atol=1e-6)  # world y-down -> up is -y


def test_alignment_levels_scene_and_centers_it():
    c2ws = _robot_cameras(_rot([0.3, 1, -0.2], 110))
    A = alignment_matrix(c2ws)
    R = A[:3, :3]
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9) and np.isclose(np.linalg.det(R), 1.0)
    centers = (A[:3, :3] @ c2ws[:, :3, 3].T).T + A[:3, 3]
    assert np.allclose(centers[:, 1], centers[0, 1], atol=1e-6)  # all at one height
    assert np.allclose(centers.mean(axis=0), 0, atol=1e-9)


def test_three_camera_looks_along_minus_z_with_up_positive():
    c2ws = _robot_cameras(_rot([1, 0, 1], 45))
    A = alignment_matrix(c2ws)
    for c2w in c2ws[:5]:
        m = to_three_camera(c2w, A)
        cv_forward = A[:3, :3] @ c2w[:3, 2]
        assert np.allclose(-m[:3, 2], cv_forward)  # three.js looks down its -z
        assert m[1, 1] > 0  # camera up has a positive world-Y component (level-ish cameras)
