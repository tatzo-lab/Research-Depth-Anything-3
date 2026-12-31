#!/usr/bin/env python3
"""TUM RGB-Dの2つの動画で、撮影位置と奥行きの誤差を測定する。

画像の枚数を8、16、32枚に変えて2つのモデルを比べる。16枚では、1枚ずつの入力と、
カメラの正解を加えた入力も比べる。
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from src.dataset import SEQUENCES, load_views
from src.evaluation import align_similarity, camera_centers, depth_errors, pose_errors
from src.model import MultiViewPipeline, to_world_points
from src.reporting import depth_rows, markdown_table, top_view
from src.schemas import InferenceParams, ScenePrediction, Views

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "exp"
IMAGES_DIR = ROOT.parent / "docs" / "images"
COUNTS = (8, 16, 32)
MODELS = ("DA3-SMALL", "DA3-BASE")
#: 入力の方法を比べる枚数と、図に載せる画像の番号
COMPARE_VIEWS = 16
FIGURE_VIEWS = [0, 5, 7, 11]


def to_meters(result: ScenePrediction, views: Views) -> np.ndarray:
    """全画像に共通の縮尺を1つ掛けて、メートルにする。"""
    height, width = result.depth.shape[1:]
    truth = np.stack(
        [cv2.resize(d, (width, height), interpolation=cv2.INTER_NEAREST) for d in views.depth]
    )
    valid = truth > 0
    return result.depth * np.median(truth[valid] / result.depth[valid])


def panels(name: str, views: Views, result: ScenePrediction) -> list[tuple]:
    """正解と予測の点群。予測は、撮影位置で正解の座標に重ねる。"""
    rng = np.random.default_rng(0)
    centers = camera_centers(views.extrinsics)
    points = to_world_points(views.depth, views.extrinsics, views.intrinsics)
    keep = np.flatnonzero(views.depth.reshape(-1) > 0)
    keep = rng.choice(keep, 400_000, replace=False)
    out = [
        (
            f"{name}: ground truth",
            points.reshape(-1, 3)[keep],
            np.stack(views.images).reshape(-1, 3)[keep] / 255,
            centers,
        )
    ]
    predicted = camera_centers(result.extrinsics)
    scale, rotation, shift = align_similarity(predicted, centers)
    points = to_world_points(result.depth, result.extrinsics, result.intrinsics)
    keep = rng.choice(result.depth.size, 400_000, replace=False)
    out.append(
        (
            f"{name}: prediction",
            scale * points.reshape(-1, 3)[keep] @ rotation.T + shift,
            result.images.reshape(-1, 3)[keep] / 255,
            scale * predicted @ rotation.T + shift,
        )
    )
    return out


def main() -> None:
    data = {(s, n): load_views(s, n) for s in SEQUENCES for n in COUNTS}
    records, compare, clouds = [], [], []
    for model in MODELS:
        pipeline = MultiViewPipeline(InferenceParams(model=model))
        for (sequence, count), views in data.items():
            result = pipeline.predict(views.images)
            records.append(
                {
                    "sequence": sequence,
                    "n_views": count,
                    "model": model,
                    **pose_errors(result.extrinsics, views.extrinsics),
                    **depth_errors(result.depth, views.depth),
                }
            )
            if model == "DA3-BASE" and count == max(COUNTS):
                clouds += panels(sequence, views, result)
            if model != "DA3-BASE" or count != COMPARE_VIEWS:
                continue
            separate = pipeline.predict_separately(views.images)
            posed = pipeline.predict(views.images, views.extrinsics, views.intrinsics)
            for label, output in (
                ("1枚ずつ", separate),
                ("16枚をまとめて", result),
                ("16枚とカメラの正解", posed),
            ):
                compare.append(
                    {"sequence": sequence, "input": label, **depth_errors(output.depth, views.depth)}
                )
            if sequence == "office":
                depth_rows(
                    [views.images[i] for i in FIGURE_VIEWS],
                    [
                        ("ground truth", views.depth[FIGURE_VIEWS]),
                        ("one by one", to_meters(separate, views)[FIGURE_VIEWS]),
                        ("16 images together", to_meters(result, views)[FIGURE_VIEWS]),
                    ],
                    IMAGES_DIR / "office_depth.png",
                )
    top_view(clouds, IMAGES_DIR / "point_clouds.png")

    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "real_data.json").write_text(
        json.dumps({"views": records, "input": compare}, ensure_ascii=False, indent=2)
    )
    print(
        markdown_table(
            ["動画", "入力", "奥行きの誤差", "1.25倍以内の画素"],
            [
                [r["sequence"], r["input"], f"{100 * r['abs_rel']:.1f}%", f"{100 * r['delta1']:.1f}%"]
                for r in compare
            ],
        )
    )
    records.sort(key=lambda r: (r["sequence"], r["n_views"]))
    print(
        markdown_table(
            ["動画", "画像", "モデル", "向きの誤差", "位置の誤差", "奥行きの誤差"],
            [
                [
                    r["sequence"],
                    f"{r['n_views']}枚",
                    r["model"],
                    f"{r['rotation_deg']:.1f}度",
                    f"{r['position_cm']:.1f}cm",
                    f"{100 * r['abs_rel']:.1f}%",
                ]
                for r in records
            ],
        )
    )


if __name__ == "__main__":
    main()
