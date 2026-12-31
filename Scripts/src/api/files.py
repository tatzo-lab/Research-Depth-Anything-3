"""アップロードされた画像の読み込みと、PNGの応答。"""

from __future__ import annotations

import io
from typing import Callable

import numpy as np
from fastapi import HTTPException, Response, UploadFile
from PIL import Image, UnidentifiedImageError


def read_upload(upload: UploadFile, decode: Callable[[bytes], np.ndarray]) -> np.ndarray:
    try:
        return decode(upload.file.read())
    except (UnidentifiedImageError, OSError) as error:
        raise HTTPException(422, f"{upload.filename} is not a readable image") from error


def png_response(content: bytes) -> Response:
    """幅と高さは、出力したPNGから読み取る。"""
    with Image.open(io.BytesIO(content)) as image:
        width, height = image.size
    return Response(
        content, media_type="image/png",
        headers={"X-Width": str(width), "X-Height": str(height)},
    )


def encode_png(image: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()
