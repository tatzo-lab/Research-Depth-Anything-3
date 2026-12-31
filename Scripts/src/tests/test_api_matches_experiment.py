"""同じ入力で、APIと実験コードの予測が一致することを確認する。"""

from __future__ import annotations

import numpy as np

from ..api.deps import build_pipeline


def test_infer_matches_the_pipeline(client, views, uploads) -> None:
    from_api = client.post("/infer", files=uploads).json()["views"]
    direct = build_pipeline().predict(views.images)
    for i, view in enumerate(from_api):
        assert np.allclose(view["extrinsics"], direct.extrinsics[i], atol=1e-4)
        assert np.allclose(view["intrinsics"], direct.intrinsics[i], rtol=1e-4)
        assert np.allclose(view["depth_grid"], direct.depth[i, 7::14, 7::14], rtol=1e-3)
