"""アプリの組み立てと、起動時のモデルの読み込み。"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from .deps import build_pipeline
from .routers import data, health, inference, visualize


@asynccontextmanager
async def lifespan(app: FastAPI):
    if getattr(app.state, "pipeline", None) is None:
        app.state.pipeline = build_pipeline()
    yield
    app.state.pipeline = None


def create_app() -> FastAPI:
    app = FastAPI(title="Multi-view depth inference", lifespan=lifespan)
    for module in (health, data, inference, visualize):
        app.include_router(module.router)
    return app


app = create_app()
