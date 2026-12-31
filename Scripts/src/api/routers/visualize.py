"""奥行きの画像化。PNGをそのまま出力する。"""

from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, Response, UploadFile

from ...dataset import decode_depth
from ...reporting import depth_png
from ..files import png_response, read_upload

router = APIRouter()


@router.post("/visualize")
def visualize(depth: UploadFile = File(...)) -> Response:
    """16ビットのPNGで受け取った奥行きに色を付ける。"""
    values = read_upload(depth, decode_depth)
    if values.ndim != 2:
        raise HTTPException(422, "depth must be a single-channel image")
    return png_response(depth_png(values))
