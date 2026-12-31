"""Публичный приём места от телефона. Веб-клиент использует только закрытые маршруты."""

from __future__ import annotations

import time
from collections import deque
from contextlib import contextmanager
from threading import Lock
from typing import BinaryIO

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from mlsystem2.training_ui_api._note_info import MAX_BYTES, MAX_PHOTOS, IncomingPlace, accept_place
from mlsystem2.training_ui_api._personal_note import NoteConflict
from .common import RouteContext


_MAX_INFO = 32 * 1024


class _IntakeLimit:
    """Общий предел процесса до разбора формы, независимо от адреса отправителя."""

    def __init__(self) -> None:
        self.lock = Lock()
        self.requests: deque[tuple[float, int]] = deque()
        self.active = 0

    @contextmanager
    def reserve(self, size: int):
        with self.lock:
            now = time.monotonic()
            while self.requests and self.requests[0][0] <= now - 3600:
                self.requests.popleft()
            if (self.active >= 2 or sum(at > now - 60 for at, _ in self.requests) >= 30
                    or sum(amount for _, amount in self.requests) + size > 512 * 1024**2):
                raise HTTPException(429, "Приём временно ограничен.", headers={"Retry-After": "60"})
            self.requests.append((now, size))
            self.active += 1
        try:
            yield
        finally:
            with self.lock:
                self.active -= 1


def register_info_route(app: FastAPI, ctx: RouteContext) -> None:
    limit = _IntakeLimit()

    async def accept(db: Session, raw: str | bytes, files: list[BinaryIO]) -> JSONResponse:
        try:
            place = IncomingPlace.model_validate_json(raw)
            await run_in_threadpool(accept_place, db, ctx.config, place, files)
        except NoteConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, "Проверьте координаты, описание, фотографии и метки.") from exc
        return JSONResponse(
            {"accepted": True, "submission_id": str(place.submission_id), "photo_count": len(files)},
            status_code=201, headers={"Cache-Control": "no-store"},
        )

    @app.post("/api/v1/info", include_in_schema=False)
    async def receive_place(request: Request, db: Session = Depends(ctx.get_db)) -> JSONResponse:
        kind = request.headers.get("content-type", "").split(";")[0].strip().lower()
        length = request.headers.get("content-length", "")
        if not length.isdecimal() or len(length) > 12 or "transfer-encoding" in request.headers:
            raise HTTPException(411, "Укажите размер отправки.")
        size = int(length)
        if size > (_MAX_INFO if kind == "application/json" else MAX_BYTES):
            raise HTTPException(413, "Слишком большая отправка.")
        with limit.reserve(size):
            if kind == "application/json":
                return await accept(db, await request.body(), [])
            if kind != "multipart/form-data":
                raise HTTPException(415, "Ожидается описание места или форма с фотографиями.")
            async with request.form(max_files=MAX_PHOTOS, max_fields=1, max_part_size=_MAX_INFO) as form:
                raw, photos = form.get("info"), form.getlist("photos")
                if (set(form) - {"info", "photos"} or not isinstance(raw, str)
                        or not all(isinstance(item, UploadFile) and item.size for item in photos)):
                    raise HTTPException(422, "Проверьте состав отправки.")
                return await accept(db, raw, [item.file for item in photos])
