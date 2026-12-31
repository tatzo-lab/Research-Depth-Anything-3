from __future__ import annotations

import numpy as np

from ..dataset import decode_image
from ..reporting import depth_png, markdown_table


def test_markdown_table() -> None:
    assert markdown_table(["a", "b"], [[1, 2]]) == "| a | b |\n|---|---|\n| 1 | 2 |"


def test_depth_png_keeps_the_size_and_masks_missing_pixels() -> None:
    depth = np.linspace(1, 5, 60).reshape(6, 10)
    depth[0, 0] = 0
    image = decode_image(depth_png(depth))
    assert image.shape == (6, 10, 3)
    assert np.ptp(image[0, 0]) == 0
