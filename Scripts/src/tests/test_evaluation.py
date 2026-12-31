from __future__ import annotations

import numpy as np

from ..evaluation import align_similarity, depth_errors, measure, pose_errors


def _transform(extrinsics: np.ndarray, scale: float) -> np.ndarray:
    """世界座標を回転、移動し、縮尺を変えた外部パラメーター。"""
    turn = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    out = extrinsics.copy()
    out[:, :3, :3] = extrinsics[:, :3, :3] @ turn.T
    out[:, :3, 3] = scale * extrinsics[:, :3, 3] - out[:, :3, :3] @ [1.0, 2.0, 3.0]
    return out


def test_pose_errors_ignore_scale_and_world_frame(views) -> None:
    errors = pose_errors(_transform(views.extrinsics, 2.5), views.extrinsics)
    assert errors["rotation_deg"] < 1e-4
    assert errors["position_cm"] < 1e-4


def test_depth_errors_use_one_scale_for_all_views() -> None:
    truth = np.full((2, 4, 4), 2.0, dtype=np.float32)
    truth[0, 0, 0] = 0  # 値がない画素は除く
    assert depth_errors(truth * 0 + 6, truth)["abs_rel"] < 1e-6
    uneven = np.stack([truth[1], truth[1] * 2])
    assert depth_errors(uneven, truth)["delta1"] < 0.6


def test_align_similarity_recovers_the_scale() -> None:
    source = np.random.default_rng(0).random((6, 3))
    scale, rotation, shift = align_similarity(source, 3 * source + 1)
    assert np.isclose(scale, 3) and np.allclose(rotation, np.eye(3)) and np.allclose(shift, 1)


def test_measure_excludes_the_warmup() -> None:
    calls = []
    stats = measure(lambda: calls.append(0), repeats=3, warmup=2)
    assert len(calls) == 5 and len(stats["seconds_all"]) == 3
