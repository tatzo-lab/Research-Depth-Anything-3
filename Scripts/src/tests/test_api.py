"""すべてのエンドポイントを呼び出す。"""

from __future__ import annotations

import numpy as np

from ..api.files import encode_png
from ..dataset import decode_image


def test_health(client) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model"] == "DA3-BASE"
    assert body["n_parameters"] > 100_000_000


def test_normalize_returns_the_same_pixels(client, views, uploads) -> None:
    response = client.post("/normalize", files={"image": uploads[0][1]})
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert np.array_equal(decode_image(response.content), views.images[0])


def test_preprocess_resizes_to_the_model_size(client, uploads) -> None:
    response = client.post(
        "/preprocess", params={"process_res": 252}, files={"image": uploads[0][1]}
    )
    assert response.status_code == 200
    assert (response.headers["X-Width"], response.headers["X-Height"]) == ("252", "196")


def test_infer_returns_a_camera_for_each_image(client, uploads) -> None:
    body = client.post("/infer", files=uploads).json()
    assert len(body["views"]) == 3
    assert (body["width"], body["height"]) == (504, 378)
    assert np.array(body["views"][0]["extrinsics"]).shape == (4, 4)
    assert np.array(body["views"][0]["depth_grid"]).shape == (27, 36)


def test_visualize_colors_a_16_bit_depth(client) -> None:
    depth = np.arange(1, 1201, dtype=np.uint16).reshape(30, 40)
    response = client.post("/visualize", files={"depth": ("d.png", encode_png(depth), "image/png")})
    assert response.status_code == 200
    assert (response.headers["X-Width"], response.headers["X-Height"]) == ("40", "30")


def test_invalid_inputs_are_rejected(client, uploads) -> None:
    broken = ("a.png", b"not an image", "image/png")
    assert client.post("/normalize", files={"image": broken}).status_code == 422
    assert client.post("/infer", files=[("images", broken)]).status_code == 422
    assert client.post("/infer").status_code == 422
    assert client.post("/visualize", files={"depth": uploads[0][1]}).status_code == 422
    small = client.post("/preprocess", params={"process_res": 10}, files={"image": uploads[0][1]})
    assert small.status_code == 422
