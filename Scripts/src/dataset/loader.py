"""画像の読み込み。"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image


def decode_image(content: bytes) -> np.ndarray:
    """画像ファイルのバイト列を、RGBの配列にする。"""
    with Image.open(io.BytesIO(content)) as image:
        return np.asarray(image.convert("RGB"))


def decode_depth(content: bytes) -> np.ndarray:
    """16ビットのPNGを、奥行きの配列にする。"""
    with Image.open(io.BytesIO(content)) as image:
        return np.asarray(image).astype(np.float32)
