"""Static frontend routes."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .common import RouteContext


def register_frontend_routes(app: FastAPI, ctx: RouteContext) -> None:
    config = ctx.config
    index_path = config.frontend_dist / "index.html"
    assets_path = config.frontend_dist / "assets"
    if not index_path.is_file():
        return

    frontend_root = config.frontend_dist.resolve()

    def frontend_file(frontend_path: str) -> Path | None:
        candidate = (frontend_root / frontend_path).resolve()
        try:
            candidate.relative_to(frontend_root)
        except ValueError:
            return None
        return candidate if candidate.is_file() else None

    if assets_path.is_dir():
        app.mount("/assets", StaticFiles(directory=assets_path), name="frontend-assets")

    @app.get("/", include_in_schema=False)
    def frontend_index() -> FileResponse:
        return FileResponse(index_path, headers={"Cache-Control": "no-store"})

    @app.get("/{frontend_path:path}", include_in_schema=False)
    def frontend_fallback(frontend_path: str, request: Request) -> FileResponse:
        if frontend_path.startswith(("api/", "docs", "redoc", "openapi.json")):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Файл не найден")
        if path := frontend_file(frontend_path):
            if path.is_relative_to(frontend_root / "news" / "private"):
                ctx.private_owner(request)
                return FileResponse(path, headers={"Cache-Control": "no-store"})
            return FileResponse(path, headers={"Cache-Control": "no-store"} if path == index_path else None)
        if frontend_path.startswith("news/private/"):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Файл не найден")
        return FileResponse(index_path, headers={"Cache-Control": "no-store"})


__all__ = ["register_frontend_routes"]
