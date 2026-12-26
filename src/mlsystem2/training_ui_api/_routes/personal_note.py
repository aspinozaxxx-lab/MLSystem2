"""Личная заметка: проверка владельца при каждой операции, включая скачивание."""

from __future__ import annotations

import os
import uuid
from functools import partial
from typing import BinaryIO
from urllib.parse import quote

from fastapi import Body, Depends, FastAPI, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy.orm import Session
from starlette.background import BackgroundTask

from mlsystem2.training_ui_api._models import PersonalNoteAttachmentRow
from mlsystem2.training_ui_api._personal_note import (
    LocationMissing,
    NoteConflict,
    NoteMapUnavailable,
    add_attachment,
    attachment_archive,
    attachment_info,
    attachment_path,
    clear_files_and_locations,
    download_name,
    note_info,
    remove_attachment,
    remove_location,
    save_location,
    save_note,
)
from mlsystem2.training_ui_api.contracts import (
    PersonalNoteAttachment, PersonalNoteClearRequest, PersonalNoteInfo, PersonalNoteLocation, PersonalNoteLocationUpdate,
    PersonalNotePhotoMark, PersonalNotePoint, PersonalNoteUpdate,
)
from .common import RouteContext


_MAX_ATTACHMENT_BYTES = 1024 ** 3


def register_personal_note_routes(app: FastAPI, ctx: RouteContext) -> None:
    def owner(username: str = Depends(ctx.authenticated)) -> None:
        if username.casefold() != "aspinoza":
            raise HTTPException(status_code=403, detail="Нет доступа к разделу")

    dependencies = [Depends(owner)]
    prefix = "/api/v1/personal-note"

    @app.get(prefix, response_model=PersonalNoteInfo, dependencies=dependencies)
    def get_note(response: Response, db: Session = Depends(ctx.get_db)) -> PersonalNoteInfo:
        response.headers["Cache-Control"] = "no-store"
        return note_info(db)

    @app.put(prefix, response_model=PersonalNoteInfo, dependencies=dependencies)
    def put_note(
        request: PersonalNoteUpdate, response: Response, db: Session = Depends(ctx.get_db),
    ) -> PersonalNoteInfo:
        response.headers["Cache-Control"] = "no-store"
        try:
            return save_note(db, request)
        except NoteConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post(prefix + "/address", dependencies=dependencies)
    def resolve_address(request: PersonalNotePoint, response: Response) -> str:
        """Найти адрес выбранной на карте точки без создания места."""
        from mlsystem2.training_ui_api._note_export import point_address

        response.headers["Cache-Control"] = "no-store"
        return point_address(ctx.config.note_geocoder_url, request.latitude, request.longitude)

    @app.post(prefix + "/clear-files-and-locations", status_code=204, dependencies=dependencies)
    def clear_note_items(request: PersonalNoteClearRequest, db: Session = Depends(ctx.get_db)) -> Response:
        """Удалить файлы и места после сверки подтверждённого списка."""
        try:
            clear_files_and_locations(db, ctx.config, request)
        except NoteConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        return Response(status_code=204, headers={"Cache-Control": "no-store"})

    @app.post(prefix + "/locations", response_model=PersonalNoteLocation, status_code=201, dependencies=dependencies)
    def create_location(
        request: PersonalNoteLocationUpdate, response: Response, db: Session = Depends(ctx.get_db),
    ) -> PersonalNoteLocation:
        response.headers["Cache-Control"] = "no-store"
        try:
            return save_location(db, request)
        except NoteConflict as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.put(prefix + "/locations/{location_id}", response_model=PersonalNoteLocation, dependencies=dependencies)
    def edit_location(
        location_id: uuid.UUID, request: PersonalNoteLocationUpdate, response: Response,
        db: Session = Depends(ctx.get_db),
    ) -> PersonalNoteLocation:
        response.headers["Cache-Control"] = "no-store"
        try:
            return save_location(db, request, location_id)
        except LocationMissing as exc:
            raise HTTPException(404, str(exc)) from exc
        except NoteConflict as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.delete(prefix + "/locations/{location_id}", status_code=204, dependencies=dependencies)
    def delete_location(
        location_id: uuid.UUID, expected_revision: int, db: Session = Depends(ctx.get_db),
    ) -> Response:
        try:
            remove_location(db, location_id, expected_revision)
        except LocationMissing as exc:
            raise HTTPException(404, str(exc)) from exc
        except NoteConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        return Response(status_code=204, headers={"Cache-Control": "no-store"})

    @app.post(
        prefix + "/attachments", response_model=PersonalNoteAttachment,
        status_code=201, dependencies=dependencies,
    )
    def upload_attachment(
        file: UploadFile, response: Response, location_id: uuid.UUID | None = None,
        db: Session = Depends(ctx.get_db),
    ) -> PersonalNoteAttachment:
        response.headers["Cache-Control"] = "no-store"
        if file.size is not None and file.size > _MAX_ATTACHMENT_BYTES:
            raise HTTPException(status_code=413, detail="Размер одного файла не должен превышать 1 ГБ.")
        try:
            return add_attachment(db, ctx.config, file.file, file.filename or "", location_id)
        except LocationMissing as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    def attachment(db: Session, file_id: uuid.UUID) -> PersonalNoteAttachmentRow:
        row = db.get(PersonalNoteAttachmentRow, file_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Вложение не найдено")
        return row

    zip_response = {200: {"content": {"application/zip": {"schema": {"type": "string", "format": "binary"}}}}}

    @app.get(
        prefix + "/attachments/download", dependencies=dependencies, response_class=StreamingResponse,
        responses=zip_response,
    )
    def download_attachments(
        location_id: uuid.UUID | None = None, presentation: bool = False,
        db: Session = Depends(ctx.get_db),
    ) -> StreamingResponse:
        return archive_response(db, location_id, presentation)

    @app.post(
        prefix + "/attachments/download", dependencies=dependencies, response_class=StreamingResponse,
        responses=zip_response,
    )
    def download_with_maps(
        maps: list[UploadFile], location_id: uuid.UUID | None = None, db: Session = Depends(ctx.get_db),
    ) -> StreamingResponse:
        """Собрать комплект с подложками из браузера, если сервер не смог получить карту."""
        return archive_response(db, location_id, True, {item.filename or "": item.file for item in maps})

    def archive_response(
        db: Session, location_id: uuid.UUID | None, presentation: bool, backgrounds: dict[str, BinaryIO] | None = None,
    ) -> StreamingResponse:
        try:
            archive = attachment_archive(
                db, ctx.config, location_id, presentation=presentation, backgrounds=backgrounds,
            )
        except NoteMapUnavailable as exc:
            raise HTTPException(503, str(exc)) from exc
        except LocationMissing as exc:
            raise HTTPException(404, str(exc)) from exc
        except NoteConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(409, "Одно из вложений недоступно. Обновите список файлов.") from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        name = "Комплект.zip" if presentation else "Место.zip" if location_id else "Вложения.zip"
        return StreamingResponse(
            iter(partial(archive.read, 1024 * 1024), b""), media_type="application/zip",
            headers={
                "Content-Disposition": f"attachment; filename*=UTF-8''{quote(name)}",
                "Content-Length": str(os.fstat(archive.fileno()).st_size),
                "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
            },
            background=BackgroundTask(archive.close),
        )

    @app.get(
        prefix + "/attachments/{file_id}/preview", dependencies=dependencies, response_class=Response,
        responses={200: {"content": {
            mime: {"schema": {"type": "string", "format": "binary"}} for mime in ("image/jpeg", "image/png")
        }}},
    )
    def preview_photo(
        file_id: uuid.UUID, presentation: bool = False, thumbnail: bool = False, db: Session = Depends(ctx.get_db),
    ) -> Response:
        from mlsystem2.training_ui_api._note_export import photo_preview, photo_sheet

        row = attachment(db, file_id)
        path = attachment_path(ctx.config, file_id)
        try:
            data = (photo_sheet(path, attachment_info(row)) if presentation
                    else photo_preview(path, row.original_name, thumbnail=thumbnail))
        except FileNotFoundError as exc:
            raise HTTPException(404, "Файл вложения не найден") from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return Response(data, media_type="image/png" if presentation else "image/jpeg", headers={
            "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
        })

    @app.put(
        prefix + "/attachments/{file_id}/mark", response_model=PersonalNoteAttachment, dependencies=dependencies,
    )
    def mark_photo(
        file_id: uuid.UUID, response: Response, mark: PersonalNotePhotoMark | None = Body(None, embed=True),
        db: Session = Depends(ctx.get_db),
    ) -> PersonalNoteAttachment:
        row = attachment(db, file_id)
        row.mark_x = mark.x if mark else None
        row.mark_y = mark.y if mark else None
        if mark is None:
            row.inset_zoom = None
        elif "inset_zoom" in mark.model_fields_set:
            row.inset_zoom = mark.inset_zoom
        db.commit()
        response.headers["Cache-Control"] = "no-store"
        return attachment_info(row)

    @app.get(prefix + "/attachments/{file_id}/download", dependencies=dependencies)
    def download_attachment(file_id: uuid.UUID, db: Session = Depends(ctx.get_db)) -> FileResponse:
        row = attachment(db, file_id)
        path = attachment_path(ctx.config, row.id)
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Файл вложения не найден")
        try:
            name = download_name(db, row)
        except NoteConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        return FileResponse(
            path, filename=name, media_type="application/octet-stream",
            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
        )

    @app.delete(prefix + "/attachments/{file_id}", status_code=204, dependencies=dependencies)
    def delete_attachment(file_id: uuid.UUID, db: Session = Depends(ctx.get_db)) -> Response:
        remove_attachment(db, ctx.config, attachment(db, file_id))
        return Response(status_code=204, headers={"Cache-Control": "no-store"})
