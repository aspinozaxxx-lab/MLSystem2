"""Текущее состояние личной заметки и файлы в постоянном хранилище UI."""

from __future__ import annotations

import re
import shutil
import uuid
from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryFile
from typing import BinaryIO
from zipfile import ZipFile

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ._config import TrainingUIAPIConfig
from ._models import PersonalNoteAttachmentRow, PersonalNoteLocationRow, PersonalNoteRow
from .contracts import (
    PersonalNoteAttachment, PersonalNoteClearRequest, PersonalNoteInfo, PersonalNoteLocation, PersonalNoteLocationUpdate,
    PersonalNotePhotoMark, PersonalNoteUpdate, TrainingUIAPIError,
)


class NoteConflict(TrainingUIAPIError):
    """Заметка изменена в другой вкладке."""


class LocationMissing(TrainingUIAPIError):
    """Местоположение больше не существует."""


class NoteMapUnavailable(TrainingUIAPIError):
    """Сервер не смог загрузить подложку карты."""


def _location(db: Session, location_id: uuid.UUID, *, lock: bool = False) -> PersonalNoteLocationRow:
    row = db.get(PersonalNoteLocationRow, location_id, with_for_update=lock)
    if row is None:
        raise LocationMissing("Местоположение не найдено. Обновите заметку.")
    return row


def _attachments(db: Session, location_id: uuid.UUID | None = None):
    query = select(PersonalNoteAttachmentRow).order_by(
        PersonalNoteAttachmentRow.added_at, PersonalNoteAttachmentRow.original_name, PersonalNoteAttachmentRow.id,
    )
    if location_id is not None:
        query = query.where(PersonalNoteAttachmentRow.location_id == location_id)
    groups: dict[uuid.UUID | None, list[PersonalNoteAttachmentRow]] = defaultdict(list)
    for row in db.scalars(query):
        groups[row.location_id].append(row)
    return groups


def _locations(db: Session) -> Sequence[PersonalNoteLocationRow]:
    return db.scalars(select(PersonalNoteLocationRow).order_by(
        PersonalNoteLocationRow.created_at.desc(), PersonalNoteLocationRow.id,
    )).all()


def _created_at(place: PersonalNoteLocationRow) -> datetime:
    created = place.created_at
    return created if created.tzinfo else created.replace(tzinfo=timezone.utc)


def _location_info(row: PersonalNoteLocationRow, files: Sequence[PersonalNoteAttachmentRow]) -> PersonalNoteLocation:
    return PersonalNoteLocation(
        id=row.id, revision=row.revision, created_at=_created_at(row),
        latitude=row.latitude, longitude=row.longitude, accuracy_m=row.accuracy_m,
        address=row.address, comment=row.comment, attachments=[attachment_info(item) for item in files],
    )


def note_info(db: Session) -> PersonalNoteInfo:
    row = db.get(PersonalNoteRow, 1)
    groups = _attachments(db)
    return PersonalNoteInfo(
        content=row.content if row else "",
        revision=row.revision if row else 0,
        attachments=[attachment_info(item) for item in groups[None]],
        locations=[_location_info(place, groups[place.id]) for place in _locations(db)],
    )


def save_location(
    db: Session, request: PersonalNoteLocationUpdate, location_id: uuid.UUID | None = None,
) -> PersonalNoteLocation:
    if location_id is None:
        row = PersonalNoteLocationRow(revision=0, created_at=datetime.now(timezone.utc))
        db.add(row)
    else:
        row = _location(db, location_id, lock=True)
    if request.expected_revision != row.revision:
        raise NoteConflict("Местоположение уже изменено. Обновите заметку.")
    # При правке одного комментария сохраняем адрес. У новой точки он может быть другим.
    if "address" in request.model_fields_set or (row.latitude, row.longitude) != (request.latitude, request.longitude):
        row.address = " ".join(request.address.split())
    row.latitude = request.latitude
    row.longitude = request.longitude
    row.accuracy_m = request.accuracy_m
    row.comment = request.comment
    row.revision += 1
    db.flush()
    result = _location_info(row, _attachments(db, row.id)[row.id])
    # Завершить запись до ответа. Браузер может сразу запросить экспорт или добавить фото.
    db.commit()
    return result


def remove_location(db: Session, location_id: uuid.UUID, revision: int) -> None:
    row = _location(db, location_id, lock=True)
    if row.revision != revision or db.scalar(select(PersonalNoteAttachmentRow.id).where(
        PersonalNoteAttachmentRow.location_id == location_id,
    ).limit(1)) is not None:
        raise NoteConflict("Местоположение изменилось или содержит фотографии. Обновите заметку.")
    db.delete(row)
    db.commit()


def clear_files_and_locations(
    db: Session, config: TrainingUIAPIConfig, request: PersonalNoteClearRequest,
) -> None:
    """Удалить только подтверждённый набор, не затрагивая текст блокнота."""
    from ._note_export import clear_address_cache

    places = db.scalars(select(PersonalNoteLocationRow).order_by(PersonalNoteLocationRow.id).with_for_update()).all()
    files = db.scalars(select(PersonalNoteAttachmentRow).order_by(PersonalNoteAttachmentRow.id).with_for_update()).all()
    if (request.location_revisions != {row.id: row.revision for row in places}
            or request.file_ids != {row.id for row in files}):
        raise NoteConflict("Файлы или места изменились. Проверьте обновлённый список и повторите удаление.")

    # При ошибке диска оставляем записи недоступных файлов и их места для повторного удаления.
    failed = False
    for file in files:
        try:
            attachment_path(config, file.id).unlink(missing_ok=True)
        except OSError:
            failed = True
        else:
            db.delete(file)
    db.flush()
    if not failed:
        for place in places:
            db.delete(place)
    db.commit()
    if failed:
        raise NoteConflict("Не все файлы удалось удалить. Места сохранены. Повторите удаление.")
    clear_address_cache()


def save_note(db: Session, request: PersonalNoteUpdate) -> PersonalNoteInfo:
    if request.expected_revision == 0:
        try:
            with db.begin_nested():
                db.add(PersonalNoteRow(id=1, content=request.content, revision=1))
                db.flush()
        except IntegrityError as exc:
            raise NoteConflict("Заметка уже изменена в другой вкладке. Обновите страницу.") from exc
    else:
        result = db.execute(
            update(PersonalNoteRow)
            .where(PersonalNoteRow.id == 1, PersonalNoteRow.revision == request.expected_revision)
            .values(content=request.content, revision=request.expected_revision + 1)
        )
        if result.rowcount != 1:
            raise NoteConflict("Заметка уже изменена в другой вкладке. Обновите страницу.")
    db.flush()
    db.expire_all()
    result = note_info(db)
    db.commit()
    return result


def attachment_info(row: PersonalNoteAttachmentRow) -> PersonalNoteAttachment:
    return PersonalNoteAttachment(
        id=row.id,
        original_name=row.original_name,
        size_bytes=row.size_bytes,
        download_url=f"/api/v1/personal-note/attachments/{row.id}/download",
        mark=PersonalNotePhotoMark(x=row.mark_x, y=row.mark_y, inset_zoom=row.inset_zoom or 2)
        if row.mark_x is not None and row.mark_y is not None else None,
    )


def attachment_path(config: TrainingUIAPIConfig, file_id: uuid.UUID) -> Path:
    return config.stored_files_root / "personal-note" / str(file_id)


def _archive_name(original_name: str) -> str:
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", original_name).rstrip(". ") or "файл"
    return "_" + name if PureWindowsPath(name).is_reserved() else name


def photo_name(place: int, photo: int, filename: str | None = None) -> str:
    suffix = Path(_archive_name(filename)).suffix if filename else ".png"
    return f"{place}_{photo}{suffix}"


def download_name(db: Session, row: PersonalNoteAttachmentRow) -> str:
    if row.location_id is None:
        return row.original_name
    places = _locations(db)
    photos = _attachments(db, row.location_id)[row.location_id]
    for i, place in enumerate(reversed(places), 1):
        if place.id == row.location_id:
            for j, photo in enumerate(photos, 1):
                if photo.id == row.id:
                    return photo_name(i, j, row.original_name)
    raise NoteConflict("Список фотографий изменился. Обновите заметку.")


def _write_files(
    archive: ZipFile, config: TrainingUIAPIConfig, files: Sequence[PersonalNoteAttachmentRow],
) -> None:
    entries = [(row, _archive_name(row.original_name)) for row in files]
    reserved = {name.casefold() for _, name in entries}
    used: set[str] = set()
    next_number: dict[str, int] = {}
    for row, name in entries:
        member = name
        key = name.casefold()
        if key in used:
            suffix = Path(name).suffix
            stem = name.removesuffix(suffix)
            number = next_number.get(key, 2)
            while True:
                member = f"{stem} ({number}){suffix}"
                number += 1
                if member.casefold() not in reserved and member.casefold() not in used:
                    break
            next_number[key] = number
        used.add(member.casefold())
        archive.write(attachment_path(config, row.id), member)


def _coordinates(place: PersonalNoteLocationRow) -> str:
    created = _created_at(place)
    accuracy = ("Точка выбрана вручную" if place.accuracy_m is None
                else f"Оценка точности ±{place.accuracy_m:g} м")
    return "\r\n".join([
        f"{place.latitude:.7f}, {place.longitude:.7f}",
        "Широта, долгота (WGS 84)", accuracy,
        f"Дата создания {created.astimezone(timezone.utc):%d.%m.%Y %H:%M:%S} UTC",
        "", "Комментарий", place.comment.replace("\r\n", "\n").replace("\n", "\r\n"), "",
    ])


def attachment_archive(
    db: Session, config: TrainingUIAPIConfig, location_id: uuid.UUID | None = None,
    *, presentation: bool = False, backgrounds: dict[str, BinaryIO] | None = None,
) -> BinaryIO:
    """Обычные вложения в корне, каждое место со своим описанием в отдельной папке."""
    places = [(number, place) for number, place in enumerate(reversed(_locations(db)), 1)
              if location_id is None or location_id == place.id]
    if location_id is not None and not places:
        raise LocationMissing("Местоположение не найдено. Обновите заметку.")
    groups = _attachments(db, location_id)
    if set(groups).difference({None, *(place.id for _, place in places)}):
        raise NoteConflict("Список местоположений изменился. Повторите скачивание.")
    stream = TemporaryFile()
    try:
        with ZipFile(stream, "w") as archive:
            if presentation:
                from ._note_export import write_presentation

                if not places:
                    raise LocationMissing("Для экспорта добавьте местоположение.")
                write_presentation(archive, [
                    (number, place, [(attachment_path(config, row.id), attachment_info(row)) for row in groups[place.id]])
                    for number, place in places
                ], backgrounds=backgrounds, geocoder_url=config.note_geocoder_url)
            else:
                _write_files(archive, config, groups[None])
                reserved = {name.casefold() for name in archive.namelist()}
                for number, place in places:
                    name = f"Место {number}"
                    while name.casefold() in reserved:
                        name += "_"
                    reserved.add(name.casefold())
                    archive.writestr(f"{name}/Координаты.txt", _coordinates(place))
                    for index, row in enumerate(groups[place.id], 1):
                        filename = photo_name(number, index, row.original_name)
                        archive.write(attachment_path(config, row.id), f"{name}/{filename}")
        stream.seek(0)
        return stream
    except BaseException:
        stream.close()
        raise


def add_attachment(
    db: Session, config: TrainingUIAPIConfig, stream: BinaryIO, filename: str,
    location_id: uuid.UUID | None = None,
) -> PersonalNoteAttachment:
    # Имя используется только при скачивании, физический путь определяется серверным UUID.
    name = filename.replace("\\", "/").rsplit("/", 1)[-1]
    if not name or name in {".", ".."} or len(name) > 255 or any(ord(c) < 32 for c in name):
        raise ValueError("Недопустимое имя файла")
    file_id = uuid.uuid4()
    path = attachment_path(config, file_id)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_suffix(".part")
    try:
        with temporary.open("xb") as destination:
            shutil.copyfileobj(stream, destination, length=1024 * 1024)
        temporary.chmod(0o600)
        temporary.replace(path)
        if location_id is not None:
            _location(db, location_id, lock=True)
        row = PersonalNoteAttachmentRow(
            id=file_id, original_name=name, size_bytes=path.stat().st_size, location_id=location_id,
            added_at=datetime.now(timezone.utc) if location_id else None,
        )
        db.add(row)
        db.commit()
        return attachment_info(row)
    except BaseException:
        db.rollback()
        temporary.unlink(missing_ok=True)
        path.unlink(missing_ok=True)
        raise


def remove_attachment(
    db: Session, config: TrainingUIAPIConfig, row: PersonalNoteAttachmentRow,
) -> None:
    db.delete(row)
    db.flush()
    attachment_path(config, row.id).unlink(missing_ok=True)
    db.commit()
