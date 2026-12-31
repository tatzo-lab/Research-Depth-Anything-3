"""推論の実行。"""

from __future__ import annotations

from functools import partial
from typing import Sequence
from unittest import mock

import numpy as np
import torch

from ..schemas import InferenceParams, ScenePrediction
from .network import build_model, resolve_dtype


def _as_4x4(extrinsics: np.ndarray) -> np.ndarray:
    out = np.tile(np.eye(4), (len(extrinsics), 1, 1))
    out[:, :3] = extrinsics[:, :3]
    return out


class MultiViewPipeline:
    """画像の組から、奥行きと撮影位置を予測する。"""

    def __init__(self, params: InferenceParams | None = None) -> None:
        self.params = params or InferenceParams()
        self.model = build_model(self.params.model)

    def predict(
        self,
        images: Sequence[np.ndarray],
        extrinsics: np.ndarray | None = None,
        intrinsics: np.ndarray | None = None,
    ) -> ScenePrediction:
        """extrinsicsとintrinsicsを渡すと、撮影位置を入力に加えて予測する。"""
        gpu = torch.cuda.is_available()
        use_bf16 = gpu and resolve_dtype(self.params.dtype) is torch.bfloat16
        # GPUがなければ、半精度を使わずにfloat32で計算する
        autocast = torch.autocast if gpu else partial(torch.autocast, enabled=False)
        # 公開実装はis_bf16_supported()の結果で数値形式を選ぶ
        with (
            mock.patch.object(torch.cuda, "is_bf16_supported", lambda *_, **__: use_bf16),
            mock.patch.object(torch, "autocast", autocast),
        ):
            out = self.model.inference(
                list(images),
                extrinsics=extrinsics,
                intrinsics=intrinsics,
                process_res=self.params.process_res,
            )
        return ScenePrediction(
            images=out.processed_images,
            depth=out.depth,
            confidence=out.conf,
            extrinsics=_as_4x4(out.extrinsics),
            intrinsics=np.asarray(out.intrinsics),
        )

    def predict_separately(self, images: Sequence[np.ndarray]) -> ScenePrediction:
        """画像を1枚ずつ入力し、結果を並べる。"""
        parts = [self.predict([image]) for image in images]
        return ScenePrediction(
            *(
                np.concatenate([getattr(p, name) for p in parts])
                for name in ("images", "depth", "confidence", "extrinsics", "intrinsics")
            )
        )
