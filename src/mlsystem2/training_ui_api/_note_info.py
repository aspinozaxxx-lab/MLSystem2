"""Приём одного нового места. Внешний идентификатор не даёт доступа к заметке."""

from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO

from PIL import ExifTags, Image, ImageOps
from pydantic import Field, UUID4
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ._config import TrainingUIAPIConfig
from ._models import PersonalNoteAttachmentRow, PersonalNoteLocationRow
from ._personal_note import NoteConflict, attachment_path
from .contracts import PersonalNotePhotoMark, PersonalNotePoint


MAX_PHOTOS = 32
MAX_BYTES = 112 * 1024**2


class IncomingPlace(PersonalNotePoint):
    submission_id: UUID4 = Field(default_factory=uuid.uuid4)
    comment: str = Field(default="", max_length=4096, pattern=r"^[^\x00]*$")
    accuracy_m: float | None = Field(default=None, ge=0)
    marks: list[PersonalNotePhotoMark | None] = Field(default_factory=list, max_length=MAX_PHOTOS)


def _coordinates(image: Image.Image) -> Image.Exif:
    """Новый блок только с широтой и долготой. Время и направление съёмки тоже бывают в GPS."""
    clean = Image.Exif()
    gps = image.getexif().get_ifd(ExifTags.IFD.GPSInfo)
    if not gps:
        return clean
    if gps.get(1) not in ("N", "S") or gps.get(3) not in ("E", "W"):
        return clean
    for tag, maximum in ((2, 90), (4, 180)):
        values = gps.get(tag)
        if not isinstance(values, tuple) or len(values) != 3:
            return clean
        degrees, minutes, seconds = (float(value) for value in values)
        if not (0 <= degrees <= maximum and 0 <= minutes < 60 and 0 <= seconds < 60):
            return clean
    clean[ExifTags.IFD.GPSInfo] = {key: gps[key] for key in (1, 2, 3, 4)}
    return clean


def _write_photo(stream: BinaryIO, target: BinaryIO) -> None:
    """Публичный маршрут принимает только JPEG и не сохраняет посторонние данные."""
    try:
        with Image.open(stream, formats=["JPEG"]) as image:
            if image.width * image.height > 52_000_000 or image.format != "JPEG":
                raise ValueError
            image.load()
            coordinates = _coordinates(image)
            ImageOps.exif_transpose(image, in_place=True)
            image.info.clear()
            with image.convert("RGB") as pixels:
                pixels.save(target, "JPEG", quality=96, exif=coordinates if coordinates else b"")
    except (OSError, ValueError, TypeError, SyntaxError, EOFError, Image.DecompressionBombError) as exc:
        raise ValueError("Не удалось прочитать фотографию.") from exc


def accept_place(
    db: Session, config: TrainingUIAPIConfig, place: IncomingPlace, files: list[BinaryIO],
) -> None:
    if not place.marks:
        place.marks = [None] * len(files)
    if len(place.marks) != len(files):
        raise ValueError("Количество меток не соответствует фотографиям.")
    checksum = hashlib.sha256(place.model_dump_json().encode())
    for stream in files:
        checksum.update(hashlib.file_digest(stream, "sha256").digest())
        stream.seek(0)
    now = datetime.now(timezone.utc)
    row = PersonalNoteLocationRow(
        info_id=place.submission_id, info_digest=checksum.hexdigest(), created_at=now,
        latitude=place.latitude, longitude=place.longitude, accuracy_m=place.accuracy_m, comment=place.comment,
    )
    db.add(row)
    try:
        # Единственный победитель при одновременных повторах. До проверки файлы не создаются.
        db.flush()
    except IntegrityError:
        db.rollback()
        previous = db.scalar(select(PersonalNoteLocationRow.info_digest).where(
            PersonalNoteLocationRow.info_id == place.submission_id,
        ))
        if previous is None:
            raise
        if previous != checksum.hexdigest():
            raise NoteConflict("Содержимое повторной отправки изменилось.")
        return

    written: list[Path] = []
    stored = 0
    try:
        for index, (stream, mark) in enumerate(zip(files, place.marks, strict=True), 1):
            file_id = uuid.uuid4()
            path = attachment_path(config, file_id)
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            with path.open("xb") as target:
                written.append(path)
                path.chmod(0o600)
                _write_photo(stream, target)
                stored += target.tell()
                if stored > MAX_BYTES:
                    raise ValueError("Фотографии превышают допустимый объём.")
            db.add(PersonalNoteAttachmentRow(
                id=file_id, location_id=row.id, added_at=now, original_name=f"Фото-{index:02}.jpg",
                size_bytes=path.stat().st_size, mark_x=mark.x if mark else None,
                mark_y=mark.y if mark else None, inset_zoom=mark.inset_zoom if mark else None,
            ))
        db.commit()
    except BaseException:
        db.rollback()
        for path in written:
            path.unlink(missing_ok=True)
        raise
