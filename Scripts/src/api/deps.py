"""APIで使うモデルの準備。"""

from __future__ import annotations

from ..schemas import InferenceParams, MultiViewPredictor


def build_pipeline(params: InferenceParams | None = None) -> MultiViewPredictor:
    from ..model import MultiViewPipeline

    return MultiViewPipeline(params)
