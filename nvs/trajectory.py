"""Camera-pose math and novel-view arc generation (COLMAP world-to-camera)."""
from __future__ import annotations

import numpy as np


def qvec_to_rotmat(qvec: tuple[float, float, float, float]) -> np.ndarray:
    w, x, y, z = qvec
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def camera_center(qvec, tvec) -> np.ndarray:
    R = qvec_to_rotmat(qvec)
    return -R.T @ np.asarray(tvec, dtype=float)


def scene_stats(centers: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Return (centroid, mean_radius, mean_height) of camera centers."""
    centroid = centers.mean(axis=0)
    radius = float(np.linalg.norm(centers - centroid, axis=1).mean())
    height = float(centers[:, 1].mean())
    return centroid, radius, height


def _look_at(eye: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build world-to-camera (R, t) for a camera at `eye` looking at `target`."""
    up = np.array([0.0, 1.0, 0.0])
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    true_up = np.cross(right, fwd)
    R = np.stack([right, -true_up, fwd], axis=0)
    t = -R @ eye
    return R, t


def arc_poses_around(
    centroid: np.ndarray, radius: float, base_height: float,
    start_angle: float, n: int, arc_span: float, elevation: float,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """`n` poses on an elevated horizontal arc around `centroid`, all looking at it."""
    poses = []
    angles = (np.linspace(0, arc_span, n) + start_angle) if n > 1 else [start_angle]
    for a in angles:
        eye = centroid + np.array([
            radius * np.cos(a),
            base_height + elevation,
            radius * np.sin(a),
        ])
        poses.append(_look_at(eye, centroid))
    return poses


# --- Per-reference "nudge" novel views (camera-to-world 4x4, OpenCV axes:
# x right, y down, z forward). This matches the example outputs: small moves from a real
# camera, re-aimed at the same scene content, rather than orbits around the scene.

def look_at_point(c2w: np.ndarray, points_world: np.ndarray) -> np.ndarray:
    """Point on the camera's optical axis at the median depth of the given 3D points
    (typically the sparse points this camera observed). Points behind it are ignored."""
    R, c = c2w[:3, :3], c2w[:3, 3]
    depths = (points_world - c) @ R[:, 2]
    depths = depths[depths > 0]
    if depths.size == 0:
        raise ValueError("no points in front of the camera")
    return c + float(np.median(depths)) * R[:, 2]


def aim_c2w(eye: np.ndarray, target: np.ndarray, down_hint: np.ndarray) -> np.ndarray:
    """Camera-to-world pose at `eye` looking at `target`. `down_hint` (usually the
    reference camera's y axis) fixes roll, so a nudged view stays level with its reference."""
    z = target - eye
    z = z / np.linalg.norm(z)
    x = np.cross(down_hint, z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    c2w = np.eye(4)
    c2w[:3, :3] = np.stack([x, y, z], axis=1)
    c2w[:3, 3] = eye
    return c2w


def nudge_poses(
    ref_c2w: np.ndarray, target: np.ndarray, offsets: list[tuple[float, ...]]
) -> list[np.ndarray]:
    """For each (right, down[, forward]) offset — fractions of the camera-to-target distance,
    along the reference camera's own x/y/z axes — move the camera and re-aim it at
    `target`. Negative forward = dolly back along the viewing direction."""
    R, c = ref_c2w[:3, :3], ref_c2w[:3, 3]
    dist = float(np.linalg.norm(target - c))
    poses = []
    for off in offsets:
        dx, dy, dz = (*off, 0.0)[:3]
        eye = c + dist * (dx * R[:, 0] + dy * R[:, 1] + dz * R[:, 2])
        poses.append(aim_c2w(eye, target, R[:, 1]))
    return poses
