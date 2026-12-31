"""テストで共有する画像と、APIのクライアント。"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from ..api import create_app
from ..api.files import encode_png
from ..dataset import make_room_views
from ..schemas import Views


@pytest.fixture(scope="session")
def views() -> Views:
    return make_room_views(3, 320, 240)


@pytest.fixture(scope="session")
def uploads(views) -> list[tuple]:
    return [
        ("images", (f"{i}.png", encode_png(image), "image/png"))
        for i, image in enumerate(views.images)
    ]


@pytest.fixture(scope="session")
def client():
    """アプリを起動する。重みの読み込みは1回。"""
    with TestClient(create_app()) as test_client:
        yield test_client
