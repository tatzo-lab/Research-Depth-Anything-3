"""公開実装の読み込みと、モデルの構築。"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import torch

#: 公開実装のフォルダー。このリポジトリの直下にクローンする
SOURCE_DIR = Path(__file__).resolve().parents[3] / "Depth-Anything-3" / "src"
#: Hugging Faceのコミット
REVISIONS = {
    "DA3-SMALL": "e08cab65ca0ec38e7826075418411ab90cab4da3",
    "DA3-BASE": "f4a6c9b3c95e41c82048423d3493a81ec3fa810e",
}


def download_weights(name: str) -> Path:
    """学習済みの重みを、Hugging Faceのキャッシュに保存する。"""
    from huggingface_hub import hf_hub_download

    repo, revision = f"depth-anything/{name}", REVISIONS[name]
    hf_hub_download(repo, "config.json", revision=revision)
    return Path(hf_hub_download(repo, "model.safetensors", revision=revision))


def build_model(name: str, device: str | None = None) -> Any:
    """公開実装のDepthAnything3を作り、重みを読み込む。GPUがなければCPUで動かす。"""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.environ.setdefault("DA3_LOG_LEVEL", "WARN")
    if str(SOURCE_DIR) not in sys.path:
        sys.path.insert(0, str(SOURCE_DIR))
    from depth_anything_3.api import DepthAnything3

    return DepthAnything3.from_pretrained(str(download_weights(name).parent)).to(device)


def resolve_dtype(name: str) -> torch.dtype:
    """autoのとき、GPUがbfloat16の演算に対応しているかで選ぶ。

    is_bf16_supported()の既定値は、エミュレーションで動くGPUでもTrueになる。
    """
    if name == "auto":
        native = torch.cuda.is_bf16_supported(including_emulation=False)
        return torch.bfloat16 if native else torch.float16
    return getattr(torch, name)
