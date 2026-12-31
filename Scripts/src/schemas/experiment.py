"""測定の条件。"""

from __future__ import annotations

from dataclasses import dataclass, field

from .common import InferenceParams


@dataclass
class RunConfig:
    n_views: int
    params: InferenceParams = field(default_factory=InferenceParams)
    repeats: int = 3
    warmup: int = 1
