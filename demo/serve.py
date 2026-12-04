"""FastAPI server for the vLLM-from-scratch live demo.

Run from the repository root:

    uvicorn demo.serve:app --host 127.0.0.1 --port 8000

Endpoints
---------
GET  /                      single-page HUD UI
GET  /api/health            device, model, engine geometry
POST /api/requests          {"prompt": str, "max_new_tokens": int} -> {"id": int}
POST /api/burst             {"n": int, "max_new_tokens": int} -> {"ids": [...]}
GET  /api/events            multiplexed SSE: request_started | token | request_done | metrics
GET  /api/stream?...        single-request SSE (convenience for curl / one stream)
GET  /api/metrics           latest engine snapshot as JSON (polling fallback)

Why one multiplexed stream: browsers cap HTTP/1.1 connections per origin at
about six, so eight independent EventSource streams would stall exactly when the
demo fires eight concurrent requests. One `/api/events` SSE connection carries
every request's tokens plus the metrics snapshot. `/api/stream` is a filtered
view of the same event bus, kept for scripted checks.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from demo.runtime import Runtime

STATIC_DIR = Path(__file__).resolve().parent / "static"


# -- request bodies -------------------------------------------------------
class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="text prompt (whitespace only is rejected)")
    max_new_tokens: int = Field(48, ge=1, le=256)


class BurstRequest(BaseModel):
    n: int = Field(8, ge=1, le=32)
    max_new_tokens: int = Field(40, ge=1, le=256)


# -- real backend ---------------------------------------------------------
def load_default_backend():
    """Load GPT-2 once, on CUDA if available, else CPU. Returns (engine, tokenizer, device)."""
    import torch
    from transformers import GPT2Tokenizer

    from models.gpt2_loader import load_gpt2_weights
    from scheduler_continuous_batching.engine import LLMEngine

    device = os.environ.get("DEMO_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    block_size = int(os.environ.get("DEMO_BLOCK_SIZE", "16"))
    num_blocks = int(os.environ.get("DEMO_NUM_BLOCKS", "256"))
    max_batch_size = int(os.environ.get("DEMO_MAX_BATCH", "8"))

    weights = load_gpt2_weights(device=device)
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    engine = LLMEngine(
        weights,
        block_size=block_size,
        num_blocks=num_blocks,
        max_batch_size=max_batch_size,
        device=device,
    )
    return engine, tokenizer, device


# -- SSE helpers ----------------------------------------------------------
def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


async def _get_runtime(request: Request) -> Runtime:
    runtime = getattr(request.app.state, "runtime", None)
    if runtime is None:
        raise HTTPException(status_code=503, detail="engine still starting")
    return runtime


def create_app(backend_factory=load_default_backend) -> FastAPI:
    """Build the ASGI app. `backend_factory` is injectable for tests."""

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine, tokenizer, device = await asyncio.to_thread(backend_factory)
        runtime = Runtime(engine, tokenizer, device=device)
        app.state.runtime = runtime
        await runtime.start()
        try:
            yield
        finally:
            await runtime.stop()
            app.state.runtime = None

    app = FastAPI(title="vLLM from scratch — live demo", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    async def health(request: Request):
        return (await _get_runtime(request)).health()

    @app.get("/api/metrics")
    async def metrics(request: Request):
        return (await _get_runtime(request)).metrics_snapshot()

    @app.post("/api/requests")
    async def create_request(body: GenerateRequest, request: Request):
        runtime = await _get_runtime(request)
        try:
            submission = runtime.submit(body.prompt, body.max_new_tokens)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "id": submission.request_id,
            "prompt": submission.prompt,
            "prompt_tokens": submission.prompt_tokens,
            "max_new_tokens": submission.max_new_tokens,
            "notes": submission.notes,
        }

    @app.post("/api/burst")
    async def burst(body: BurstRequest, request: Request):
        runtime = await _get_runtime(request)
        submissions = runtime.submit_burst(body.n, body.max_new_tokens)
        return {
            "ids": [s.request_id for s in submissions],
            "submitted": len(submissions),
            "max_new_tokens": body.max_new_tokens,
        }

    @app.get("/api/events")
    async def events(request: Request):
        runtime = await _get_runtime(request)

        async def stream():
            queue = runtime.bus.subscribe()
            try:
                yield _sse(
                    {
                        "type": "hello",
                        "device": runtime.device,
                        "model": runtime.model_name,
                        "max_batch_size": runtime.engine.scheduler.max_batch_size,
                        "num_blocks": runtime.engine.scheduler.num_blocks,
                        "block_size": runtime.engine.scheduler.block_size,
                    }
                )
                while True:
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=15.0)
                    except asyncio.TimeoutError:
                        yield ": keep-alive\n\n"
                        continue
                    yield _sse(event)
            finally:
                runtime.bus.unsubscribe(queue)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/stream")
    async def stream_one(
        request: Request,
        prompt: str = Query(..., min_length=1),
        max_new_tokens: int = Query(48, ge=1, le=256),
    ):
        runtime = await _get_runtime(request)
        try:
            submission = runtime.submit(prompt, max_new_tokens)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        target = submission.request_id

        async def stream():
            queue = runtime.bus.subscribe()
            try:
                yield _sse(
                    {
                        "type": "request_started",
                        "id": target,
                        "prompt": submission.prompt,
                        "max_new_tokens": submission.max_new_tokens,
                    }
                )
                while True:
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=30.0)
                    except asyncio.TimeoutError:
                        yield _sse({"type": "error", "id": target, "detail": "timed out waiting for tokens"})
                        return
                    if event.get("id") != target:
                        continue
                    yield _sse(event)
                    if event.get("type") == "request_done":
                        return
            finally:
                runtime.bus.unsubscribe(queue)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.exception_handler(ValueError)
    async def value_error_handler(_request: Request, exc: ValueError):
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    return app


app = create_app()
