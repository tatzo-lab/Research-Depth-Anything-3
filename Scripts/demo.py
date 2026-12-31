#!/usr/bin/env python3
"""合成画像8枚から、奥行きと撮影位置を予測する。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.dataset import make_room_views
from src.evaluation import depth_errors, pose_errors
from src.model import MultiViewPipeline
from src.reporting import depth_rows

IMAGES_DIR = Path(__file__).resolve().parent.parent / "docs" / "images"


def main() -> None:
    views = make_room_views(8)
    result = MultiViewPipeline().predict(views.images)
    print("奥行き", result.depth.shape, "カメラ", result.extrinsics.shape)
    pose = pose_errors(result.extrinsics, views.extrinsics)
    depth = depth_errors(result.depth, views.depth)
    print(f"向きの誤差 {pose['rotation_deg']:.2f}度、位置の誤差 {pose['position_cm']:.1f}cm")
    print(f"奥行きの誤差 {100 * depth['abs_rel']:.1f}%")

    # 予測の縮尺は任意なので、図では中央値の比でメートルにそろえる
    truth = np.stack([cv2.resize(d, result.depth.shape[:0:-1]) for d in views.depth])
    predicted = result.depth * np.median(truth / result.depth)
    pick = [0, 2, 4, 7]
    depth_rows(
        [views.images[i] for i in pick],
        [("ground truth", truth[pick]), ("prediction", predicted[pick])],
        IMAGES_DIR / "demo_depth.png",
    )


if __name__ == "__main__":
    main()
