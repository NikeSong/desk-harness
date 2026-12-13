from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from desk_harness.console.bus import EventBus
from desk_harness.console.runner import ConsoleRunner

STATIC_DIR = Path(__file__).resolve().parent / "static"
_BOUNDARY = "deskframe"


class RunRequest(BaseModel):
    instruction: str = Field(..., min_length=1)
    provider: str | None = None
    task: str | None = None
    seed: int | None = None
    mode: str = "harness"
    max_agent_turns: int | None = None


class PreviewRequest(BaseModel):
    task: str | None = None
    seed: int = 0
    force: bool = False


class ResetRequest(BaseModel):
    force: bool = True
    task: str | None = None
    seed: int | None = None


def create_app(*, config_path: Path | None = None) -> FastAPI:
    bus = EventBus()
    runner = ConsoleRunner(bus, config_path=config_path)
    app = FastAPI(title="Desk Harness Console", version="0.1.0")
    app.state.bus = bus
    app.state.runner = runner

    @app.on_event("startup")
    async def _startup() -> None:
        bus.bind_loop(asyncio.get_running_loop())

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"ok": "true"}

    @app.get("/api/status")
    def get_status() -> dict[str, Any]:
        return runner.status()

    @app.get("/api/tasks")
    def get_tasks() -> dict[str, Any]:
        return {"tasks": runner.list_tasks()}

    @app.post("/api/preview")
    def preview_scene(body: PreviewRequest) -> dict[str, Any]:
        try:
            return runner.set_preview(body.task, body.seed, force=bool(body.force))
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/frames")
    def get_frames() -> dict[str, Any]:
        return {"cameras": runner.frame_data_urls()}

    @app.get("/api/frame/{camera}")
    def get_frame(camera: str) -> Response:
        jpeg = runner.jpeg(camera)
        if not jpeg:
            raise HTTPException(status_code=404, detail="no frame")
        return Response(content=jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/stream/{camera}")
    async def stream_camera(camera: str) -> StreamingResponse:
        async def gen():
            seq = 0
            # 等首帧：任务未开始前保持连接，避免 img 断开重连抖动
            while True:
                jpeg, seq = await asyncio.to_thread(runner.wait_jpeg, camera, after_seq=seq, timeout=0.5)
                if jpeg is None:
                    await asyncio.sleep(0.05)
                    continue
                header = (
                    f"--{_BOUNDARY}\r\n"
                    f"Content-Type: image/jpeg\r\n"
                    f"Content-Length: {len(jpeg)}\r\n\r\n"
                ).encode("ascii")
                yield header + jpeg + b"\r\n"
                # 目标约 30fps；无新帧时 wait_jpeg 会阻塞到超时再发同一帧保活
                await asyncio.sleep(0.01)

        return StreamingResponse(
            gen(),
            media_type=f"multipart/x-mixed-replace; boundary={_BOUNDARY}",
            headers={
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Pragma": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/run")
    def start_run(body: RunRequest) -> dict[str, Any]:
        try:
            return runner.start(
                body.instruction,
                provider=body.provider,
                task=body.task,
                seed=body.seed,
                mode=body.mode,
                max_agent_turns=body.max_agent_turns,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/pause")
    def pause_run() -> dict[str, Any]:
        try:
            return runner.pause()
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/resume")
    def resume_run() -> dict[str, Any]:
        try:
            return runner.resume()
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/stop")
    def stop_run() -> dict[str, Any]:
        return runner.stop()

    @app.post("/api/reset_scene")
    def reset_scene(body: ResetRequest | None = None) -> dict[str, Any]:
        req = body or ResetRequest()
        try:
            return runner.reset_session(
                force=bool(req.force),
                task=req.task,
                seed=req.seed,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/events")
    async def events() -> StreamingResponse:
        queue = await bus.subscribe()

        async def gen():
            try:
                yield _sse({"channel": "hello", "type": "hello", "title": "已连接"})
                while True:
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=15.0)
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
                        continue
                    if item is None:
                        break
                    # 相机走 MJPEG，不再塞 SSE
                    if item.get("channel") == "frames":
                        continue
                    yield _sse(item)
            finally:
                bus.unsubscribe(queue)

        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    return app


def _sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False, default=str)}\n\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Desk Harness 业务展示端")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args(argv)

    from desk_harness.console.singleton import ensure_singleton

    # One console per port — kill stale duplicates that wedge MuJoCo/preview.
    ensure_singleton(args.port)

    import uvicorn

    # reload 会起多进程，易把 MuJoCo 卡死；默认禁止。
    if args.reload:
        raise SystemExit(
            "--reload 会允许多个后台进程，已禁用。请直接启动 desk-harness-console。"
        )

    app = create_app(config_path=args.config)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info", workers=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
