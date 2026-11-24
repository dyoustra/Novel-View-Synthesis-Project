import numpy as np
from nvs.trajectory import (
    qvec_to_rotmat, camera_center, scene_stats, arc_poses_around,
)


def test_qvec_identity():
    R = qvec_to_rotmat((1.0, 0.0, 0.0, 0.0))
    assert np.allclose(R, np.eye(3))


def test_camera_center_identity_pose():
    c = camera_center((1.0, 0.0, 0.0, 0.0), (1.0, 2.0, 3.0))
    assert np.allclose(c, [-1.0, -2.0, -3.0])


def test_scene_stats_centroid_and_radius():
    centers = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=float)
    centroid, radius, height = scene_stats(centers)
    assert np.allclose(centroid, [0, 0, 0])
    assert abs(radius - 1.0) < 1e-6


def test_arc_poses_count_and_look_at_centroid():
    poses = arc_poses_around(
        centroid=np.zeros(3), radius=2.0, base_height=0.0,
        start_angle=0.0, n=4, arc_span=np.pi / 2, elevation=0.5,
    )
    assert len(poses) == 4
    for R, t in poses:
        C = -R.T @ t
        forward = R[2]
        to_center = -C / np.linalg.norm(C)
        assert np.dot(forward / np.linalg.norm(forward), to_center) > 0.9


# --- per-reference nudges (OpenCV camera axes: x right, y down, z forward; c2w matrices)
from nvs.trajectory import aim_c2w, look_at_point, nudge_poses


def _ref_c2w():
    # camera at (0, 0, -5) looking down +z (identity rotation)
    c2w = np.eye(4)
    c2w[:3, 3] = [0.0, 0.0, -5.0]
    return c2w


def test_look_at_point_uses_median_depth_along_optical_axis():
    pts = np.array([[0, 0, 0], [1, 1, 1], [0, 0, 2], [5, 5, -10]], float)  # last is behind camera
    target = look_at_point(_ref_c2w(), pts)
    # depths of the 3 points in front: 5, 6, 7 -> median 6 -> 6 units along +z from z=-5
    assert np.allclose(target, [0, 0, 1])


def test_aim_c2w_points_forward_at_target_and_is_orthonormal():
    c2w = aim_c2w(eye=np.array([2.0, 0, -5]), target=np.zeros(3), down_hint=np.array([0, 1.0, 0]))
    R = c2w[:3, :3]
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-9)
    assert np.isclose(np.linalg.det(R), 1.0)
    fwd = R[:, 2]
    assert np.allclose(fwd, (np.zeros(3) - [2, 0, -5]) / np.linalg.norm([2, 0, -5]))
    assert R[:, 1] @ np.array([0, 1.0, 0]) > 0.9  # no roll relative to the hint


def test_nudge_poses_scale_with_distance_and_reaim():
    ref = _ref_c2w()
    target = np.zeros(3)  # 5 units in front
    offsets = [(0.1, 0.0), (-0.1, 0.0), (0.3, -0.1), (-0.3, -0.1)]  # (right, down) fractions
    poses = nudge_poses(ref, target, offsets)
    assert len(poses) == 4
    assert np.allclose(poses[0][:3, 3], [0.5, 0, -5])      # 0.1 * distance 5 to the right
    assert np.allclose(poses[3][:3, 3], [-1.5, -0.5, -5])  # left and UP (negative y)
    for c2w in poses:
        fwd = c2w[:3, 2]
        to_target = target - c2w[:3, 3]
        assert np.allclose(fwd, to_target / np.linalg.norm(to_target))


def test_nudge_poses_dolly_moves_along_optical_axis():
    ref = _ref_c2w()  # at z=-5 looking +z
    (pose,) = nudge_poses(ref, np.zeros(3), [(0.0, 0.0, -0.2)])  # back by 0.2 * 5 = 1
    assert np.allclose(pose[:3, 3], [0, 0, -6])
    assert np.allclose(pose[:3, :3], np.eye(3))  # still looking straight at the target
