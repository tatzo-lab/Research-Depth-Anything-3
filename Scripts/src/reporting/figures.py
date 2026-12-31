"""記事に載せる図。"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({"font.size": 11, "figure.dpi": 140})


def _depth_axes(ax, depth: np.ndarray, low: float, high: float):
    """奥行きを色で表示する。値がない画素は灰色にする。"""
    cmap = plt.get_cmap("turbo_r").with_extremes(bad="0.75")
    return ax.imshow(np.ma.masked_less_equal(depth, 0), cmap=cmap, vmin=low, vmax=high)


def _save(fig, out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def depth_rows(
    images: Sequence[np.ndarray],
    rows: Sequence[tuple[str, np.ndarray]],
    out_path: str | Path,
    unit: str = "depth (m)",
) -> Path:
    """1行目に入力画像、2行目からは奥行きを並べる。色の範囲は全行で同じ。"""
    values = rows[0][1]
    low, high = np.percentile(values[values > 0], [1, 97])
    n = len(images)
    height, width = images[0].shape[:2]
    fig, axes = plt.subplots(
        len(rows) + 1, n, squeeze=False, layout="constrained",
        figsize=(2.5 * n + 0.9, 2.5 * height / width * (len(rows) + 1) + 0.2),
    )
    for column, image in enumerate(images):
        axes[0, column].imshow(image)
        for r, (_, depth) in enumerate(rows, start=1):
            mesh = _depth_axes(axes[r, column], depth[column], low, high)
    for r, label in enumerate(["input"] + [name for name, _ in rows]):
        axes[r, 0].set_ylabel(label)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(mesh, ax=axes[1:, :], label=unit)
    return _save(fig, out_path)


def top_view(
    panels: Sequence[tuple[str, np.ndarray, np.ndarray, np.ndarray]],
    out_path: str | Path,
) -> Path:
    """点群と撮影位置を真上から表示する。

    panelsは、題名、点(M, 3)、色(M, 3)、撮影位置(N, 3)。左右の2枚ずつを同じ範囲で描く。
    """
    rows = len(panels) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(9.6, 4.5 * rows), layout="constrained", squeeze=False)
    for index, (ax, (title, points, colors, centers)) in enumerate(zip(axes.flat, panels)):
        reference = panels[index - index % 2]
        inner = np.percentile(reference[1][:, :2], [8, 92], axis=0)
        low, high = (f(np.vstack([inner, reference[3][:, :2]]), axis=0) for f in (np.min, np.max))
        order = np.argsort(points[:, 2])
        ax.scatter(*points[order, :2].T, c=colors[order], s=1.2, linewidths=0, rasterized=True)
        ax.plot(*centers[:, :2].T, "-o", color="red", markersize=3.5, linewidth=1, label="cameras")
        ax.set_xlim(low[0] - 0.3, high[0] + 0.3)
        ax.set_ylim(low[1] - 0.3, high[1] + 0.3)
        ax.set_aspect("equal")
        ax.set_facecolor("0.94")
        ax.set_title(title)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.legend(loc="lower left")
    return _save(fig, out_path)


def scaling(records: Sequence[dict], out_path: str | Path) -> Path:
    """画像の枚数と、時間、GPUのピークメモリーの折れ線グラフ。"""
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5), layout="constrained")
    views = sorted({r["n_views"] for r in records})
    for model, marker in (("DA3-SMALL", "o"), ("DA3-BASE", "s")):
        rows = sorted((r for r in records if r["model"] == model), key=lambda r: r["n_views"])
        x = [r["n_views"] for r in rows]
        axes[0].plot(x, [r["seconds_median"] for r in rows], marker=marker, label=model)
        axes[1].plot(x, [r["peak_gpu_mb"] / 1024 for r in rows], marker=marker, label=model)
    axes[0].set_ylabel("median seconds")
    axes[1].set_ylabel("peak GPU memory (GB)")
    for ax in axes:
        ax.set_xlabel("input images")
        ax.set_xticks([v for v in views if v == 1 or v >= 16])
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
        ax.legend()
    return _save(fig, out_path)


def depth_png(depth: np.ndarray) -> bytes:
    """奥行きを、同じ幅と高さのカラー画像にする。"""
    valid = depth[depth > 0]
    low, high = np.percentile(valid, [1, 99]) if valid.size else (0.0, 1.0)
    cmap = plt.get_cmap("turbo_r").with_extremes(bad="0.75")
    normalized = (depth - low) / max(high - low, 1e-6)
    buffer = io.BytesIO()
    plt.imsave(buffer, cmap(np.ma.masked_where(depth <= 0, normalized)), format="png")
    return buffer.getvalue()
