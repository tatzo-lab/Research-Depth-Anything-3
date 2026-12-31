"""撮影位置と奥行きの指標。"""

from __future__ import annotations

import cv2
import numpy as np


def camera_centers(extrinsics: np.ndarray) -> np.ndarray:
    """世界座標での撮影位置。"""
    return np.stack([-e[:3, :3].T @ e[:3, 3] for e in extrinsics])


def align_similarity(source: np.ndarray, target: np.ndarray):
    """sourceをtargetに重ねる縮尺、回転、平行移動（Umeyamaの方法）。"""
    mu_s, mu_t = source.mean(0), target.mean(0)
    s, t = source - mu_s, target - mu_t
    u, singular, vt = np.linalg.svd(t.T @ s / len(s))
    sign = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    rotation = u @ sign @ vt
    scale = (singular * np.diag(sign)).sum() / (s**2).sum(1).mean()
    return scale, rotation, mu_t - scale * rotation @ mu_s


def pose_errors(predicted: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """回転は、画像の全ペアの相対的な向きの誤差（度）の平均。

    位置は、縮尺、回転、平行移動を正解に合わせたあとのRMSE（cm）。
    """
    angles = []
    for i in range(len(truth)):
        for j in range(i + 1, len(truth)):
            relative = [e[j, :3, :3] @ e[i, :3, :3].T for e in (predicted, truth)]
            cosine = (np.trace(relative[0] @ relative[1].T) - 1) / 2
            angles.append(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
    source, target = camera_centers(predicted), camera_centers(truth)
    scale, rotation, shift = align_similarity(source, target)
    residual = scale * source @ rotation.T + shift - target
    return {
        "rotation_deg": float(np.mean(angles)),
        "position_cm": float(100 * np.sqrt((residual**2).sum(1).mean())),
    }


def depth_errors(predicted: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """全画像に共通の縮尺を1つ掛けてから、奥行きを比べる。

    縮尺は、正解と予測の比の中央値。abs_relは|予測-正解|/正解の平均、
    delta1は予測と正解の比が1.25倍以内の画素の割合。
    """
    height, width = truth.shape[1:]
    resized = np.stack(
        [cv2.resize(d, (width, height), interpolation=cv2.INTER_LINEAR) for d in predicted]
    )
    valid = truth > 0
    p, t = resized[valid], truth[valid]
    p = p * np.median(t / p)
    ratio = np.maximum(p / t, t / p)
    return {
        "abs_rel": float(np.mean(np.abs(p - t) / t)),
        "delta1": float(np.mean(ratio < 1.25)),
    }
