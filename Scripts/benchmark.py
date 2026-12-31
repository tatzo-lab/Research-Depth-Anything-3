#!/usr/bin/env python3
"""メモリーと推論速度。画像の枚数、解像度、数値形式を変えて測定する。

条件ごとに子プロセスで実行する。GPUのメモリーが足りない条件は記録し、次に進む。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

from src.dataset import make_room_views
from src.evaluation import measure
from src.model import MultiViewPipeline
from src.reporting import depth_rows, markdown_table, scaling
from src.schemas import InferenceParams, RunConfig

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "exp"
IMAGES_DIR = ROOT.parent / "docs" / "images"
MODELS = ("DA3-SMALL", "DA3-BASE")


def config(n_views: int, model: str, res: int = 504, dtype: str = "float16") -> RunConfig:
    return RunConfig(n_views, InferenceParams(model=model, process_res=res, dtype=dtype))


VIEWS = [config(n, m) for m in MODELS for n in (1, 8, 16, 32, 64, 128)]
RESOLUTION = [config(16, m, res=r) for m in MODELS for r in (252, 378, 630)]
DTYPE = [config(n, m, dtype="bfloat16") for m in MODELS for n in (8, 16)]
CONFIGS = VIEWS + RESOLUTION + DTYPE
#: 入力と出力を図にする条件
REPRESENTATIVE = CONFIGS.index(config(16, "DA3-BASE"))


def run_one(index: int) -> dict[str, object]:
    """1条件を測定する。代表条件なら、入力と出力の図も書き出す。"""
    run = CONFIGS[index]
    views = make_room_views(run.n_views)
    pipeline = MultiViewPipeline(run.params)
    row = {"n_views": run.n_views, **run.params.model_dump()}
    try:
        stats = measure(lambda: pipeline.predict(views.images), run.repeats, run.warmup)
    except torch.OutOfMemoryError:
        return {**row, "status": "メモリー不足"}
    result = stats["result"]
    if index == REPRESENTATIVE:
        pick = [0, 5, 10, 15]
        depth_rows(
            [views.images[i] for i in pick],
            [("prediction", result.depth[pick])],
            IMAGES_DIR / "benchmark_io.png",
            unit="relative depth",
        )
    height, width = result.depth.shape[1:]
    return {
        **row,
        "size": f"{width}×{height}",
        "seconds_median": round(stats["seconds_median"], 3),
        "seconds_all": [round(s, 3) for s in stats["seconds_all"]],
        "peak_gpu_mb": round(stats["peak_gpu_mb"]),
        "status": "完了",
    }


def memory(row: dict) -> str:
    return f"{row['peak_gpu_mb']:,}MB" if "peak_gpu_mb" in row else row["status"]


def seconds(row: dict) -> str:
    return f"{row['seconds_median']:.2f}秒" if "seconds_median" in row else row["status"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=int, default=None, help="子プロセス用。条件の番号")
    args = parser.parse_args()
    if args.run is not None:
        print(json.dumps(run_one(args.run), ensure_ascii=False))
        return

    OUT_DIR.mkdir(exist_ok=True)
    rows = []
    for index, run in enumerate(CONFIGS):
        child = subprocess.run(
            [sys.executable, str(ROOT / "benchmark.py"), "--run", str(index)],
            stdout=subprocess.PIPE, text=True, cwd=ROOT,
        )
        lines = [line for line in child.stdout.splitlines() if line.startswith("{")]
        if child.returncode or not lines:
            raise RuntimeError(f"測定が途中で終了しました: {run}")
        rows.append(json.loads(lines[-1]))
        print(rows[-1], flush=True)
        (OUT_DIR / "benchmark.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))

    n_views = len(VIEWS)
    scaling([r for r in rows[:n_views] if r["status"] == "完了"], IMAGES_DIR / "scaling.png")
    by_key = {(r["model"], r["n_views"], r["process_res"], r["dtype"]): r for r in rows}

    def table(name: str, keys: list, columns: dict) -> str:
        """keysは、行の見出しと(枚数, 解像度, 数値形式)の組。columnsは、列の名前と値の書き方。"""
        headers = [name] + [f"{m}{c}" for m in MODELS for c in columns]
        return markdown_table(
            headers,
            [
                [label] + [write(by_key[(m, *key)]) for m in MODELS for write in columns.values()]
                for label, key in keys
            ],
        )

    both = {"のメモリー": memory, "の時間": seconds}
    counts = [(f"{n}枚", (n, 504, "float16")) for n in (1, 8, 16, 32, 64, 128)]
    print(table("画像", counts, {"": memory}))
    dtypes = [(f"{n}枚、{d}", (n, 504, d)) for n in (8, 16) for d in ("bfloat16", "float16")]
    print(table("画像と数値形式", dtypes, both))
    print(table("画像", counts, {"": seconds}))
    sizes = {r["process_res"]: r["size"] for r in rows if "size" in r}
    print(table("解像度", [(sizes[r], (16, r, "float16")) for r in (252, 378, 504, 630)], both))


if __name__ == "__main__":
    main()
