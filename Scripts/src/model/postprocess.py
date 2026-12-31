"""奥行きとカメラから、3次元の点を求める。"""

from __future__ import annotations

import numpy as np


def to_world_points(
    depth: np.ndarray, extrinsics: np.ndarray, intrinsics: np.ndarray
) -> np.ndarray:
    """画素ごとに、撮影位置 + 奥行き × 光線の向きを計算する。

    入力は(N, h, w)、(N, 4, 4)、(N, 3, 3)。出力は(N, h, w, 3)。
    """
    n, h, w = depth.shape
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    pixels = np.stack([u, v, np.ones_like(u)], -1)
    points = np.empty((n, h, w, 3))
    for i in range(n):
        camera_to_world = np.linalg.inv(extrinsics[i])
        rays = pixels @ np.linalg.inv(intrinsics[i]).T @ camera_to_world[:3, :3].T
        points[i] = camera_to_world[:3, 3] + depth[i, ..., None] * rays
    return points
