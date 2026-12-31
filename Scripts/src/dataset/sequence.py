"""TUM RGB-Dの取得と、画像、奥行き、撮影位置の読み込み。"""

from __future__ import annotations

import tarfile
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ..schemas import Views

CACHE_DIR = Path(__file__).resolve().parents[2] / "exp" / "cache"
BASE_URL = "https://cvg.cit.tum.de/rgbd/dataset"
#: 配布元が公開している、カラー画像のカメラの値（fx, fy, cx, cy）とゆがみの係数
SEQUENCES = {
    "desk": {
        "path": "freiburg1/rgbd_dataset_freiburg1_desk",
        "camera": (517.3, 516.5, 318.6, 255.3),
        "distortion": (0.2624, -0.9531, -0.0054, 0.0026, 1.1633),
    },
    "office": {
        "path": "freiburg3/rgbd_dataset_freiburg3_long_office_household",
        "camera": (535.4, 539.2, 320.1, 247.6),
        "distortion": None,
    },
}


def download_sequence(name: str) -> Path:
    """配布元からtgzを取得し、exp/cache/に展開する。"""
    path = SEQUENCES[name]["path"]
    folder = CACHE_DIR / path.split("/")[-1]
    if not (folder / "groundtruth.txt").exists():
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{BASE_URL}/{path}.tgz") as response:
            with tarfile.open(fileobj=response, mode="r|gz") as archive:
                archive.extractall(CACHE_DIR, filter="data")
    return folder


def _read_table(path: Path) -> tuple[np.ndarray, list[list[str]]]:
    rows = [r.split() for r in path.read_text().splitlines() if r and r[0] != "#"]
    return np.array([float(r[0]) for r in rows]), [r[1:] for r in rows]


def _nearest(times: np.ndarray, t: float) -> int:
    return int(np.abs(times - t).argmin())


def load_views(name: str, n_views: int, max_gap: float = 0.02) -> Views:
    """動画の最初から最後まで、同じ間隔でn_views枚を選ぶ。

    奥行きと撮影位置は、撮影時刻の差がmax_gap秒以内のものを使う。
    """
    folder = download_sequence(name)
    color_t, color = _read_table(folder / "rgb.txt")
    depth_t, depth = _read_table(folder / "depth.txt")
    pose_t, pose = _read_table(folder / "groundtruth.txt")
    matched = []
    for i, t in enumerate(color_t):
        d, p = _nearest(depth_t, t), _nearest(pose_t, t)
        if max(abs(depth_t[d] - t), abs(pose_t[p] - t)) <= max_gap:
            matched.append((i, d, p))

    fx, fy, cx, cy = SEQUENCES[name]["camera"]
    camera = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    lens, maps = SEQUENCES[name]["distortion"], None
    if lens is not None:
        # ゆがみを補正し、画素のない端が出ない範囲に広げる
        lens, size = np.array(lens), (640, 480)
        flat, _ = cv2.getOptimalNewCameraMatrix(camera, lens, size, 0)
        maps = cv2.initUndistortRectifyMap(camera, lens, None, flat, size, cv2.CV_32FC1)
        camera = flat
    images, depths, extrinsics = [], [], []
    for k in np.linspace(0, len(matched) - 1, n_views).round().astype(int):
        i, d, p = matched[k]
        image = cv2.imread(str(folder / color[i][0]))[..., ::-1]
        meters = cv2.imread(str(folder / depth[d][0]), cv2.IMREAD_UNCHANGED) / 5000.0
        meters = meters.astype(np.float32)
        if maps is not None:
            image = cv2.remap(image, *maps, cv2.INTER_LINEAR)
            meters = cv2.remap(meters, *maps, cv2.INTER_NEAREST)
        values = np.array(pose[p], dtype=float)
        camera_to_world = np.eye(4)
        camera_to_world[:3, :3] = Rotation.from_quat(values[3:]).as_matrix()
        camera_to_world[:3, 3] = values[:3]
        images.append(np.ascontiguousarray(image))
        depths.append(meters)
        extrinsics.append(np.linalg.inv(camera_to_world))
    return Views(
        images, np.stack(depths), np.stack(extrinsics), np.stack([camera] * n_views)
    )
