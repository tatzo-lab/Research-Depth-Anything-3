"""全層で使う型。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, Sequence, runtime_checkable

import numpy as np
from pydantic import BaseModel, Field


class InferenceParams(BaseModel):
    """推論の設定。実験コードとAPIで同じ型を使う。"""

    model: Literal["DA3-SMALL", "DA3-BASE"] = "DA3-BASE"
    process_res: int = Field(default=504, ge=140, le=1008, description="長い辺の画素数")
    dtype: Literal["auto", "float16", "bfloat16"] = Field(
        default="auto", description="autoは、GPUが対応していればbfloat16、それ以外はfloat16"
    )


@dataclass
class Views:
    """同じ場所を撮影した画像の組。奥行きとカメラは正解の値。"""

    images: list[np.ndarray]  # (H, W, 3) uint8
    depth: np.ndarray  # (N, H, W) メートル。値がない画素は0
    extrinsics: np.ndarray  # (N, 4, 4) 世界座標からカメラ座標への変換
    intrinsics: np.ndarray  # (N, 3, 3)


@dataclass
class ScenePrediction:
    """モデルの出力。縮尺は任意。"""

    images: np.ndarray  # (N, h, w, 3) モデルに入力した大きさの画像
    depth: np.ndarray  # (N, h, w)
    confidence: np.ndarray  # (N, h, w)
    extrinsics: np.ndarray  # (N, 4, 4)
    intrinsics: np.ndarray  # (N, 3, 3)


@runtime_checkable
class MultiViewPredictor(Protocol):
    """複数の画像から、奥行きと撮影位置を予測するメソッド。"""

    params: InferenceParams

    def predict(
        self,
        images: Sequence[np.ndarray],
        extrinsics: np.ndarray | None = None,
        intrinsics: np.ndarray | None = None,
    ) -> ScenePrediction: ...
