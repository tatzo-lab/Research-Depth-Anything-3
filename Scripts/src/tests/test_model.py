from __future__ import annotations

import numpy as np
import torch

from ..model import model_size, resize_for_model, resolve_dtype, to_world_points


def test_model_size_is_a_multiple_of_14() -> None:
    assert model_size(640, 480, 504) == (504, 378)
    assert model_size(480, 640, 504) == (378, 504)


def test_resize_matches_the_official_size(client, views) -> None:
    processor = client.app.state.pipeline.model.input_processor
    for res in (252, 504, 630):
        batch, _, _ = processor([views.images[0]], process_res=res)
        assert resize_for_model(views.images[0], res).shape[:2] == tuple(batch.shape[-2:])


def test_auto_dtype_follows_native_support(monkeypatch) -> None:
    for native, expected in ((True, torch.bfloat16), (False, torch.float16)):
        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda **_: native)
        assert resolve_dtype("auto") is expected


def test_world_points_of_an_identity_camera() -> None:
    intrinsic = np.array([[[2.0, 0, 1], [0, 2.0, 1], [0, 0, 1]]])
    points = to_world_points(np.full((1, 2, 2), 4.0), np.eye(4)[None], intrinsic)
    assert np.allclose(points[0, 0, 0], [-1, -1, 4])
