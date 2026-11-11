"""Camera model and scripted trajectories.

Conventions (also in docs/CONVENTIONS.md):
- World frame is the glTF frame: right handed, +Y up, metres.
- Camera frame is OpenGL style: +X right, +Y up, looks down -Z.
- A pose is a 4x4 world-to-camera matrix.
- Pixel coordinates: u to the right, v downward, pixel (i, j) has its centre at (i + 0.5, j + 0.5).
- Linear depth is d = -z_camera, positive in front of the camera.
"""

from __future__ import annotations

import numpy as np


def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    if n == 0:
        raise ValueError("zero length vector")
    return v / n


def look_at(eye, target, up=(0.0, 1.0, 0.0)) -> np.ndarray:
    """World-to-camera matrix for a camera at `eye` looking at `target`."""
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    fwd = _normalize(target - eye)
    right = _normalize(np.cross(fwd, np.asarray(up, dtype=np.float64)))
    true_up = np.cross(right, fwd)
    w2c = np.eye(4)
    w2c[0, :3] = right
    w2c[1, :3] = true_up
    w2c[2, :3] = -fwd
    w2c[:3, 3] = -w2c[:3, :3] @ eye
    return w2c


def camera_position(w2c: np.ndarray) -> np.ndarray:
    """Camera centre in world coordinates."""
    return -w2c[:3, :3].T @ w2c[:3, 3]


def intrinsics(width: int, height: int, fov_y_deg: float) -> np.ndarray:
    """3x3 pinhole intrinsics with square pixels and a centred principal point."""
    fy = 0.5 * height / np.tan(0.5 * np.deg2rad(fov_y_deg))
    k = np.eye(3)
    k[0, 0] = fy
    k[1, 1] = fy
    k[0, 2] = 0.5 * width
    k[1, 2] = 0.5 * height
    return k


def perspective(k: np.ndarray, width: int, height: int, near: float, far: float) -> np.ndarray:
    """OpenGL style 4x4 projection (clip.w = linear depth, NDC z in [-1, 1]) matching `k`."""
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    p = np.zeros((4, 4))
    p[0, 0] = 2.0 * fx / width
    p[1, 1] = 2.0 * fy / height
    p[0, 2] = 1.0 - 2.0 * cx / width
    p[1, 2] = 2.0 * cy / height - 1.0
    p[2, 2] = -(far + near) / (far - near)
    p[2, 3] = -2.0 * far * near / (far - near)
    p[3, 2] = -1.0
    return p


def project(k: np.ndarray, w2c: np.ndarray, pts_world: np.ndarray):
    """Project Nx3 world points. Returns (uv Nx2 in pixels, linear depth N)."""
    pts_world = np.asarray(pts_world, dtype=np.float64)
    pc = pts_world @ w2c[:3, :3].T + w2c[:3, 3]
    depth = -pc[:, 2]
    u = k[0, 2] + k[0, 0] * pc[:, 0] / depth
    v = k[1, 2] - k[1, 1] * pc[:, 1] / depth
    return np.stack([u, v], axis=1), depth


def unproject(k: np.ndarray, w2c: np.ndarray, uv: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Inverse of `project`: pixels plus linear depth to Nx3 world points."""
    uv = np.asarray(uv, dtype=np.float64)
    depth = np.asarray(depth, dtype=np.float64)
    x = (uv[:, 0] - k[0, 2]) / k[0, 0] * depth
    y = -(uv[:, 1] - k[1, 2]) / k[1, 1] * depth
    pc = np.stack([x, y, -depth], axis=1)
    return (pc - w2c[:3, 3]) @ w2c[:3, :3]


# --------------------------------------------------------------------------------------
# Trajectories. Each returns an (n_frames, 4, 4) array of world-to-camera matrices.
# Only what Phase 0 needs is here; the full set of nine is a Phase 1 task.
# --------------------------------------------------------------------------------------

SLOW_SPEED_M_PER_FRAME = 0.02  # 0.6 m/s at 30 fps, a slow walk


def _slow_forward(eye, forward, up, n_frames):
    eye = np.asarray(eye, dtype=np.float64)
    fwd = _normalize(np.asarray(forward, dtype=np.float64))
    return np.stack(
        [
            look_at(eye + fwd * SLOW_SPEED_M_PER_FRAME * i, eye + fwd * (SLOW_SPEED_M_PER_FRAME * i + 1.0), up)
            for i in range(n_frames)
        ]
    )


FAST_TURN_DEG_PER_FRAME = 3.0  # 90 deg/s at 30 fps


def _static(eye, forward, up, n_frames):
    eye = np.asarray(eye, dtype=np.float64)
    pose = look_at(eye, eye + _normalize(np.asarray(forward, dtype=np.float64)), up)
    return np.repeat(pose[None], n_frames, axis=0)


def _fast_turn(eye, forward, up, n_frames):
    """Yaw in place about world +Y (counter clockwise seen from above), level camera."""
    eye = np.asarray(eye, dtype=np.float64)
    f0 = np.asarray(forward, dtype=np.float64)
    f0 = _normalize(np.array([f0[0], 0.0, f0[2]]))
    poses = []
    for i in range(n_frames):
        a = np.deg2rad(FAST_TURN_DEG_PER_FRAME * i)
        c, s = np.cos(a), np.sin(a)
        # Rotation about +Y by +a maps (x, z) -> (c x + s z, -s x + c z).
        f = np.array([c * f0[0] + s * f0[2], 0.0, -s * f0[0] + c * f0[2]])
        poses.append(look_at(eye, eye + f, up))
    return np.stack(poses)


_TRAJECTORIES = {
    "slow_forward": _slow_forward,
    "fast_turn": _fast_turn,
    "static": _static,
}


def trajectory(name: str, eye, forward, n_frames: int, up=(0.0, 1.0, 0.0)) -> np.ndarray:
    """Scripted camera path starting at `eye` looking along `forward`."""
    return _TRAJECTORIES[name](eye, forward, up, n_frames)
