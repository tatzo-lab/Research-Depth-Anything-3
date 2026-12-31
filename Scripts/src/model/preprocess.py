"""モデルに入力する大きさへの変更。"""

from __future__ import annotations

import cv2
import numpy as np

#: ViTのパッチの大きさ
PATCH = 14


def model_size(width: int, height: int, process_res: int) -> tuple[int, int]:
    """長い辺をprocess_resに合わせ、幅と高さを14の倍数に丸める。"""
    scale = process_res / max(width, height)
    return tuple(max(PATCH, int(round(s * scale) / PATCH + 0.5) * PATCH) for s in (width, height))


def resize_for_model(image: np.ndarray, process_res: int) -> np.ndarray:
    """公開実装と同じ大きさに縮小、拡大する。"""
    height, width = image.shape[:2]
    size = model_size(width, height, process_res)
    shrink = size[0] <= width and size[1] <= height
    return cv2.resize(
        image, size, interpolation=cv2.INTER_AREA if shrink else cv2.INTER_CUBIC
    )
