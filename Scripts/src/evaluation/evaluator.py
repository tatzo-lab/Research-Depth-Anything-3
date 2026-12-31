"""GPUでの時間とピークメモリーの測定。"""

from __future__ import annotations

import statistics
import time
from typing import Any, Callable

import torch


def measure(call: Callable[[], Any], repeats: int = 3, warmup: int = 1) -> dict[str, Any]:
    """callをwarmup+repeats回実行し、時間の中央値とGPUのピークメモリーを求める。

    ウォームアップの時間は、集計から除く。
    """
    for _ in range(warmup):
        call()
    torch.cuda.reset_peak_memory_stats()
    seconds, result = [], None
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = call()
        torch.cuda.synchronize()
        seconds.append(time.perf_counter() - start)
    return {
        "result": result,
        "seconds_all": seconds,
        "seconds_median": statistics.median(seconds),
        "peak_gpu_mb": torch.cuda.max_memory_allocated() / 1024**2,
    }
