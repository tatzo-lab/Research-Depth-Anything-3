from __future__ import annotations

from fastapi import APIRouter, Request

from ...schemas import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    pipeline = request.app.state.pipeline
    parameters = list(pipeline.model.parameters())
    return HealthResponse(
        status="ok",
        model=pipeline.params.model,
        n_parameters=sum(p.numel() for p in parameters),
        device=str(parameters[0].device),
    )
