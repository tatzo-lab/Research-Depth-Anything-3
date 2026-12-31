"""モデルによる予測。"""

from __future__ import annotations

import threading
import time

from fastapi import APIRouter, File, Request, UploadFile

from ...dataset import decode_image
from ...schemas import CameraView, InferResponse
from ..files import read_upload

router = APIRouter()
#: GPUの処理は1件ずつ行う
_lock = threading.Lock()


@router.post("/infer", response_model=InferResponse)
def infer(request: Request, images: list[UploadFile] = File(...)) -> InferResponse:
    arrays = [read_upload(image, decode_image) for image in images]
    with _lock:
        start = time.perf_counter()
        result = request.app.state.pipeline.predict(arrays)
        seconds = time.perf_counter() - start
    height, width = result.depth.shape[1:]
    return InferResponse(
        width=width,
        height=height,
        seconds=round(seconds, 3),
        views=[
            CameraView(
                extrinsics=extrinsic.tolist(),
                intrinsics=intrinsic.tolist(),
                depth_grid=depth[7::14, 7::14].tolist(),
            )
            for extrinsic, intrinsic, depth in zip(
                result.extrinsics, result.intrinsics, result.depth
            )
        ],
    )
