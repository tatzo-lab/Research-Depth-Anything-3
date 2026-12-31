"""APIの入出力の型。実験コードの型とは分けて管理する。"""

from __future__ import annotations

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    model: str
    n_parameters: int
    device: str


class CameraView(BaseModel):
    extrinsics: list[list[float]]
    intrinsics: list[list[float]]
    #: 14画素ごとに取り出した奥行き
    depth_grid: list[list[float]]


class InferResponse(BaseModel):
    width: int
    height: int
    seconds: float
    views: list[CameraView]
