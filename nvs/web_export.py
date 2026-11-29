"""Pose math for the web viewer: level the scene and convert cameras to three.js axes.

Cameras from the trainer's Parser are camera-to-world 4x4s in gsplat's normalized frame with
OpenCV axes (x right, y down, z forward). three.js cameras use OpenGL axes (x right, y up,
z backward) and the viewer wants the floor horizontal (world up = +Y).
"""
from __future__ import annotations

import numpy as np

CV_TO_GL = np.diag([1.0, -1.0, -1.0, 1.0])


def estimate_up(c2ws: np.ndarray) -> np.ndarray:
    """World 'up' from camera poses: the normal of the plane the camera centers lie in (the
    robot's camera rides at a fixed height), signed to agree with the cameras' own up axes
    (-y in OpenCV). Falls back to the mean camera up if the centers aren't planar enough."""
    centers = c2ws[:, :3, 3]
    cam_up = -c2ws[:, :3, 1].mean(axis=0)
    _, s, vt = np.linalg.svd(centers - centers.mean(axis=0))
    if s[2] > 0.2 * s[1]:  # not clearly planar
        n = cam_up
    else:
        n = vt[2]
        if n @ cam_up < 0:
            n = -n
    return n / np.linalg.norm(n)


def alignment_matrix(c2ws: np.ndarray) -> np.ndarray:
    """4x4 similarity (rotation + translation) taking the normalized frame to the viewer frame:
    up -> +Y, the mean viewing direction projected onto the floor -> -Z (three.js 'forward'),
    camera-center centroid -> origin."""
    up = estimate_up(c2ws)
    fwd = c2ws[:, :3, 2].mean(axis=0)
    fwd = fwd - (fwd @ up) * up
    if np.linalg.norm(fwd) < 1e-6:  # cameras look straight down/up: pick any horizontal axis
        fwd = np.cross(up, [1.0, 0, 0]) if abs(up[0]) < 0.9 else np.cross(up, [0, 0, 1.0])
    fwd /= np.linalg.norm(fwd)
    x = np.cross(fwd, up)  # right-handed: x = forward x up (as -z x y = x)
    R = np.stack([x, up, -fwd])  # rows: viewer axes expressed in the normalized frame
    A = np.eye(4)
    A[:3, :3] = R
    A[:3, 3] = -R @ c2ws[:, :3, 3].mean(axis=0)
    return A


def to_three_camera(c2w_cv: np.ndarray, align: np.ndarray) -> np.ndarray:
    """Camera-to-world matrix for a three.js camera (OpenGL axes) in the viewer frame."""
    return align @ np.asarray(c2w_cv) @ CV_TO_GL
