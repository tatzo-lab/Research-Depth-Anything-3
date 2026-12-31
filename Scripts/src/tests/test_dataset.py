from __future__ import annotations

import numpy as np

from ..api.files import encode_png
from ..dataset import decode_depth, decode_image


def test_decode_image_restores_the_pixels(views) -> None:
    assert np.array_equal(decode_image(encode_png(views.images[0])), views.images[0])


def test_decode_depth_keeps_16_bit_values() -> None:
    depth = np.array([[0, 5000], [12345, 65535]], dtype=np.uint16)
    assert np.array_equal(decode_depth(encode_png(depth)), depth)


def test_rendered_views_share_the_same_surface(views) -> None:
    """1枚目の点を2枚目に投影すると、奥行きが一致する。"""
    from ..model import to_world_points

    points = to_world_points(views.depth, views.extrinsics, views.intrinsics)[0].reshape(-1, 3)
    camera = points @ views.extrinsics[1][:3, :3].T + views.extrinsics[1][:3, 3]
    pixels = camera @ views.intrinsics[1].T
    u, v = (pixels[:, :2] / pixels[:, 2:]).T
    height, width = views.depth.shape[1:]
    inside = (camera[:, 2] > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    seen = views.depth[1][v[inside].astype(int), u[inside].astype(int)]
    error = np.abs(seen - camera[inside, 2]) / camera[inside, 2]
    assert inside.mean() > 0.3
    assert np.median(error) < 0.005
