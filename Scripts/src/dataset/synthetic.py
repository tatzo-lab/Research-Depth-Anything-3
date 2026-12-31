"""奥行きとカメラの正解が分かる、室内の合成画像を作る。

箱と球を置いた部屋を、画素ごとの光線と面の交点から描画する。
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context

import numpy as np

from ..schemas import Views

ROOM = (np.array([-3.0, -3.0, 0.0]), np.array([3.0, 3.0, 2.8]))
#: 箱の最小の角、最大の角、色
BOXES = [
    ((-0.9, -0.5, 0.0), (0.9, 0.5, 0.75), (0.66, 0.45, 0.28)),
    ((-0.7, -0.3, 0.75), (-0.2, 0.2, 1.15), (0.25, 0.45, 0.70)),
    ((0.35, -0.25, 0.75), (0.65, 0.25, 0.95), (0.80, 0.35, 0.25)),
    ((-2.9, 1.2, 0.0), (-2.1, 2.7, 1.8), (0.45, 0.55, 0.40)),
    ((1.7, 1.9, 0.0), (2.8, 2.8, 1.1), (0.70, 0.62, 0.35)),
    ((1.9, -2.7, 0.0), (2.6, -1.9, 1.4), (0.50, 0.38, 0.55)),
]
SPHERE = (np.array([0.1, 0.05, 0.97]), 0.22, (0.85, 0.75, 0.25))
WALL_COLORS = [(0.80, 0.78, 0.72), (0.70, 0.76, 0.80), (0.55, 0.47, 0.40)]
LIGHT = np.array([0.35, -0.5, 0.79])


def _noise(points: np.ndarray, lattice: np.ndarray, frequency: float) -> np.ndarray:
    """格子の乱数を補間した、3次元の模様。"""
    scaled = points * frequency
    base = np.floor(scaled).astype(int)
    frac = scaled - base
    frac = frac * frac * (3 - 2 * frac)
    size = lattice.shape[0]
    total = np.zeros(points.shape[:-1])
    for corner in np.ndindex(2, 2, 2):
        weight = np.prod(np.where(corner, frac, 1 - frac), axis=-1)
        index = (base + corner) % size
        total += weight * lattice[index[..., 0], index[..., 1], index[..., 2]]
    return total


def look_at(position: np.ndarray, target: np.ndarray) -> np.ndarray:
    """targetを向いたカメラの、世界座標からカメラ座標への変換。"""
    forward = target - position
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    rotation = np.stack([right, np.cross(forward, right), forward])
    extrinsic = np.eye(4)
    extrinsic[:3, :3] = rotation
    extrinsic[:3, 3] = -rotation @ position
    return extrinsic


def _slab(origin, rays, low, high):
    """光線が箱に入る距離と出る距離、その面の軸。"""
    with np.errstate(divide="ignore", invalid="ignore"):
        near, far = (low - origin) / rays, (high - origin) / rays
    near, far = np.minimum(near, far), np.maximum(near, far)
    return near.max(-1), far.min(-1), near.argmax(-1), far.argmin(-1)


def render(extrinsic, intrinsic, width: int, height: int, lattice: np.ndarray):
    """1枚の画像と奥行きを描画する。"""
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    pixels = np.stack([u, v, np.ones_like(u)], -1)
    # カメラ座標のzが1の光線を使うと、交点までの距離がそのまま奥行きになる
    rays = pixels @ np.linalg.inv(intrinsic).T @ extrinsic[:3, :3]
    origin = -extrinsic[:3, :3].T @ extrinsic[:3, 3]

    _, depth, _, axis = _slab(origin, rays, *ROOM)
    color = np.array(WALL_COLORS)[axis]
    normal = -np.eye(3)[axis] * np.sign(rays)
    for low, high, tone in BOXES:
        enter, leave, axis, _ = _slab(origin, rays, np.array(low), np.array(high))
        hit = (enter < leave) & (enter > 0) & (enter < depth)
        depth = np.where(hit, enter, depth)
        color[hit] = tone
        normal[hit] = (-np.eye(3)[axis] * np.sign(rays))[hit]
    center, radius, tone = SPHERE
    offset = origin - center
    a, b = (rays**2).sum(-1), rays @ offset
    root = b**2 - a * (offset @ offset - radius**2)
    distance = (-b - np.sqrt(np.maximum(root, 0))) / a
    hit = (root > 0) & (distance > 0) & (distance < depth)
    depth = np.where(hit, distance, depth)
    color[hit] = tone
    points = origin + rays * depth[..., None]
    normal[hit] = ((points - center) / radius)[hit]

    pattern = 0.5 * _noise(points, lattice, 3) + 0.5 * _noise(points, lattice, 14)
    shade = 0.55 + 0.45 * np.clip(normal @ LIGHT, 0, 1)
    color = color * (shade * (0.6 + 0.7 * pattern))[..., None]
    return (np.clip(color, 0, 1) * 255).astype(np.uint8), depth.astype(np.float32)


def make_room_views(n_views: int, width: int = 640, height: int = 480) -> Views:
    """部屋の中央の机を、周りからn_views枚撮影する。"""
    lattice = np.random.default_rng(0).random((32, 32, 32))
    focal = 0.85 * width
    intrinsic = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1.0]])
    angles = np.linspace(-0.9, 0.9, n_views) if n_views > 1 else np.array([0.3])
    positions = np.stack(
        [2.4 * np.sin(angles), -2.4 * np.cos(angles), 1.6 + 0.2 * np.sin(3 * angles)], -1
    )
    extrinsics = [look_at(p, np.array([0.0, 0.0, 0.8])) for p in positions]
    draw = partial(
        render, intrinsic=intrinsic, width=width, height=height, lattice=lattice
    )
    with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as pool:
        images, depths = zip(*pool.map(draw, extrinsics))
    return Views(
        list(images), np.stack(depths), np.stack(extrinsics), np.stack([intrinsic] * n_views)
    )
