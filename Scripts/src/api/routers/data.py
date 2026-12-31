"""画像の読み込みと前処理。モデルは使わない。"""

from __future__ import annotations

from fastapi import APIRouter, File, Query, Response, UploadFile

from ...dataset import decode_image
from ...model import resize_for_model
from ..files import encode_png, png_response, read_upload

router = APIRouter()


@router.post("/normalize")
def normalize(image: UploadFile = File(...)) -> Response:
    """画像をRGBのPNGに変換する。"""
    return png_response(encode_png(read_upload(image, decode_image)))


@router.post("/preprocess")
def preprocess(
    image: UploadFile = File(...), process_res: int = Query(504, ge=140, le=1008)
) -> Response:
    """モデルに入力する大きさに変える。"""
    return png_response(encode_png(resize_for_model(read_upload(image, decode_image), process_res)))
