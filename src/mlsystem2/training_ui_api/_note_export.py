"""Подготовка схем и фотографий личной заметки без изменения исходных файлов."""

from __future__ import annotations

import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import BinaryIO
from zipfile import ZipFile

import httpx
from cachetools import TTLCache, cached
from PIL import Image, ImageDraw, ImageFont, ImageOps

from ._models import PersonalNoteLocationRow
from ._personal_note import NoteConflict, NoteMapUnavailable, photo_name
from .contracts import PersonalNoteAttachment, PersonalNotePhotoMark

_LIMIT = 2_000_000
_ORANGE = "#ca572c"
_WIDTH, _HEIGHT, _ZOOM = 1280, 690, 18
_HEADERS = {"User-Agent": "Grovika/1.0 (+https://grovika.ru/)"}


def _address_line(data: object) -> str:
    """Адрес от страны до дома в том же порядке, что в «Ориентире»."""
    if not isinstance(data, dict) or data.get("error"):
        return ""
    fields = data.get("address")

    def first(*keys: str) -> str:
        if isinstance(fields, dict):
            for key in keys:
                value = fields.get(key)
                if isinstance(value, str) and value.strip():
                    return " ".join(value.split())
        return ""

    city = first("city", "town", "village", "hamlet", "isolated_dwelling", "municipality")
    street = first("road", "pedestrian", "square", "residential", "footway", "path", "cycleway")
    house = first("house_number")
    if not street and not house:
        display = data.get("display_name")
        if isinstance(display, str) and display.strip():
            return " ".join(display.split())
    parts = (
        first("country"), first("state", "province", "region"), city or first("county", "state_district"),
        "" if city and street else first("suburb", "quarter", "neighbourhood", "city_district"),
        street, house,
    )
    unique: dict[str, str] = {}
    for part in parts:
        if part:
            unique.setdefault(part.casefold(), part)
    return ", ".join(unique.values())


class _AddressLookup:
    """Ограничение частоты общее для всех вкладок, включая повторную сборку с картами браузера."""

    def __init__(self) -> None:
        self.lock = Lock()
        self.cache = TTLCache(maxsize=1024, ttl=7 * 86400)
        self.next_request = 0.0
        self.unavailable_until = 0.0

    def __call__(self, client: httpx.Client, url: str, latitude: float, longitude: float) -> str:
        if not url:
            return ""
        lat, lon = f"{latitude:.7f}", f"{longitude:.7f}"
        key = (url, lat, lon)
        with self.lock:
            saved = self.cache.get(key)
            if saved is not None:
                return saved
            now = time.monotonic()
            if now < self.unavailable_until:
                return ""
            if now < self.next_request:
                time.sleep(self.next_request - now)
            self.next_request = time.monotonic() + 1.05
            try:
                response = client.get(f"{url}/reverse", params={
                    "format": "jsonv2", "addressdetails": 1, "zoom": 18, "layer": "address",
                    "accept-language": "ru", "lat": lat, "lon": lon,
                }, timeout=5)
                if response.status_code == 404:
                    address = ""
                else:
                    response.raise_for_status()
                    address = _address_line(response.json())
            except (httpx.HTTPError, httpx.InvalidURL, ValueError):
                # Во время сбоя выдаём комплект без ожидания тайм-аута на каждом месте.
                self.unavailable_until = time.monotonic() + 60
                return ""
            self.cache[key] = address
            return address


_lookup_address = _AddressLookup()


def point_address(url: str, latitude: float, longitude: float) -> str:
    """Поиск из окна карты и экспорт используют общий кэш и один лимит запросов."""
    with httpx.Client(headers=_HEADERS) as client:
        return _lookup_address(client, url, latitude, longitude)


def clear_address_cache() -> None:
    with _lookup_address.lock:
        _lookup_address.cache.clear()


def _photo(path: Path, name: str, side: int = 3200) -> Image.Image:
    try:
        with path.open("rb") as stream:
            if stream.read(12)[4:8] == b"ftyp":
                from pillow_heif import open_heif

                source = open_heif(path).to_pillow()
            else:
                stream.seek(0)
                source = Image.open(stream, formats=["JPEG", "PNG", "WEBP", "TIFF", "BMP", "GIF"])
            with source:
                source.thumbnail((side, side), Image.Resampling.LANCZOS)
                ImageOps.exif_transpose(source, in_place=True)
                return source.convert("RGB")
    except FileNotFoundError:
        raise
    except (ValueError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Не удалось прочитать фотографию «{name}».") from exc


def photo_preview(path: Path, name: str, *, thumbnail: bool = False) -> bytes:
    result = BytesIO()
    with _photo(path, name, 144 if thumbnail else 3200) as image:
        image.info.clear()
        image.save(result, "JPEG", quality=78 if thumbnail else 94)
    return result.getvalue()


def _png(image: Image.Image) -> bytes:
    # В комплекте остаются только пиксели. У исходного снимка сохраняются все метаданные.
    while True:
        image.info.clear()
        buffer = BytesIO()
        image.save(buffer, "PNG", compress_level=5)
        size = buffer.tell()
        if size <= _LIMIT:
            return buffer.getvalue()
        ratio = min(.98, .99 * math.sqrt(_LIMIT / size))
        image = image.resize(tuple(max(1, int(n * ratio)) for n in image.size), Image.Resampling.LANCZOS)


def _ring(draw: ImageDraw.ImageDraw, x: float, y: float, radius: float) -> None:
    for color, thickness in [("white", max(5, round(radius * .52))), (_ORANGE, max(3, round(radius * .27)))]:
        r = radius + thickness / 2
        draw.ellipse((x - r, y - r, x + r, y + r), outline=color, width=thickness)


def _detail(image: Image.Image, mark: PersonalNotePhotoMark) -> Image.Image:
    """Общий план и выбранная выноска. У края смещается рамка, а не сама точка."""
    w, h = image.size
    side = max(1, round(min(h, w * .44)))
    gap = max(3, round(w * .006))
    result = Image.new("RGB", (w + gap + side, h), "#eef0eb")
    left = mark.x < .5
    ax, rx = (side + gap, 0) if left else (0, w + gap)
    ry = round((h - side) / 2)
    result.paste(image, (ax, 0))
    x, y = mark.x * (w - 1), mark.y * (h - 1)
    crop = max(1, round(side / mark.inset_zoom))
    cx = min(w - crop, max(0, round(x - crop / 2)))
    cy = min(h - crop, max(0, round(y - crop / 2)))
    detail = image.crop((cx, cy, cx + crop, cy + crop)).resize((side, side), Image.Resampling.LANCZOS)
    result.paste(detail, (rx, ry))
    draw = ImageDraw.Draw(result)
    draw.rectangle((rx, ry, rx + side - 1, ry + side - 1), outline=_ORANGE, width=2)
    mx, my = rx + (x - cx) * side / crop, ry + (y - cy) * side / crop
    _ring(draw, mx, my, min(16, max(5, side * .025)))
    x += ax
    radius = min(16, max(6, w * .008))
    end = rx + side if left else rx
    dx, dy = end - x, my - y
    distance = max(1, math.hypot(dx, dy))
    line = [(x + dx * radius / distance, y + dy * radius / distance),
            (end + (22 if left else -22), my), (end, my)]
    draw.line(line, fill="white", width=5, joint="curve")
    draw.line(line, fill=_ORANGE, width=2, joint="curve")
    _ring(draw, x, y, radius)
    return result


def photo_sheet(path: Path, file: PersonalNoteAttachment) -> bytes:
    with _photo(path, file.original_name) as image:
        if not file.mark:
            return _png(image)
        with _detail(image, file.mark) as output:
            return _png(output)


# Общая подложка без меток. Повторный экспорт того же района использует кэш.
@cached(cache=TTLCache(maxsize=1024, ttl=7 * 86400), key=lambda client, x, y: (x, y), lock=Lock())
def _tile(client: httpx.Client, x: int, y: int) -> bytes:
    response = client.get(f"https://tile.openstreetmap.org/{_ZOOM}/{x}/{y}.png")
    response.raise_for_status()
    with Image.open(BytesIO(response.content), formats=["PNG"]) as tile:
        if tile.size != (256, 256):
            raise ValueError("Неверный размер фрагмента схемы.")
        tile.verify()
    return response.content


def _background(
    client: httpx.Client, left: int, top: int, backgrounds: dict[str, BinaryIO] | None,
) -> Image.Image:
    if backgrounds is not None:
        # Имя привязано к окну карты. При правке точки в другой вкладке чужую схему не подставляем.
        source = backgrounds.get(f"{_ZOOM}-{left}-{top}.png")
        if source is None:
            raise NoteConflict("Список мест или координаты изменились. Обновите заметку.")
        try:
            source.seek(0)
            with Image.open(source, formats=["PNG"]) as tile:
                if tile.size != (_WIDTH, _HEIGHT):
                    raise ValueError("Неверный размер карты.")
                return tile.convert("RGB")
        except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
            raise ValueError("Не удалось прочитать карту. Повторите экспорт.") from exc
    n = 1 << _ZOOM
    image = Image.new("RGB", (_WIDTH, _HEIGHT), "#e1e7df")
    cells = [(x, y) for y in range(max(0, top // 256), min(n, (top + _HEIGHT - 1) // 256 + 1))
             for x in range(left // 256, (left + _WIDTH - 1) // 256 + 1)]
    try:
        pool = ThreadPoolExecutor(max_workers=3)
        try:
            tiles = pool.map(lambda xy: _tile(client, xy[0] % n, xy[1]), cells)
            for (x, y), content in zip(cells, tiles, strict=True):
                with Image.open(BytesIO(content)) as tile:
                    image.paste(tile, (x * 256 - left, y * 256 - top))
        finally:
            pool.shutdown(cancel_futures=True)
    except (httpx.HTTPError, OSError, SyntaxError, ValueError) as exc:
        image.close()
        raise NoteMapUnavailable("Не удалось загрузить схему целиком. Повторите экспорт позже.") from exc
    return image


def _map(
    client: httpx.Client, place: PersonalNoteLocationRow, backgrounds: dict[str, BinaryIO] | None,
) -> Image.Image:
    if abs(place.latitude) > 85.0511287:
        raise ValueError("Место вне покрытия карты. Скачайте оригиналы с координатами.")
    n = 1 << _ZOOM
    lat = math.radians(place.latitude)
    left = math.floor((place.longitude + 180) / 360 * n * 256 - _WIDTH / 2 + .5)
    top = math.floor((1 - math.asinh(math.tan(lat)) / math.pi) * n * 128 - _HEIGHT / 2 + .5)
    image = _background(client, left, top, backgrounds)
    draw = ImageDraw.Draw(image)
    x, y = _WIDTH // 2, _HEIGHT // 2
    draw.polygon([(x - 18, y - 28), (x, y + 3), (x + 18, y - 28)], fill="white")
    draw.ellipse((x - 20, y - 54, x + 20, y - 14), fill="white")
    draw.polygon([(x - 15, y - 28), (x, y), (x + 15, y - 28)], fill=_ORANGE)
    draw.ellipse((x - 17, y - 51, x + 17, y - 17), fill=_ORANGE)
    draw.ellipse((x - 6, y - 40, x + 6, y - 28), fill="white")
    font = ImageFont.truetype("segoeui.ttf" if os.name == "nt" else "DejaVuSans.ttf", 14)
    mpp = 40_075_016.686 * math.cos(lat) / (256 * n)
    step = 10 ** math.floor(math.log10(140 * mpp))
    meters = next(k * step for k in (5, 2, 1) if k * step <= 140 * mpp)
    length = round(meters / mpp)
    draw.rectangle((12, 640, length + 34, 679), fill="white")
    draw.text((22, 644), f"{meters} м", fill="#233b30", font=font)
    draw.line([(22, 664), (22, 670), (22 + length, 670), (22 + length, 664)], fill="#233b30", width=2)
    credit = "© Участники OpenStreetMap · openstreetmap.org/copyright"
    draw.rectangle((_WIDTH - font.getlength(credit) - 14, _HEIGHT - 24, _WIDTH, _HEIGHT), fill="white")
    draw.text((_WIDTH - 7, _HEIGHT - 6), credit, anchor="rs", fill="#233b30", font=font)
    return image


def write_presentation(
    archive: ZipFile,
    places: list[tuple[int, PersonalNoteLocationRow, list[tuple[Path, PersonalNoteAttachment]]]],
    *, geocoder_url: str, backgrounds: dict[str, BinaryIO] | None = None,
) -> None:
    descriptions = []
    with httpx.Client(headers=_HEADERS, timeout=httpx.Timeout(8, connect=3)) as client:
        for index, place, files in places:
            with _map(client, place, backgrounds) as scheme:
                archive.writestr(f"{index}/1.png", _png(scheme))
            address = place.address or _lookup_address(client, geocoder_url, place.latitude, place.longitude)
            comment = place.comment.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\r\n")
            block = f"{index}:\r\n{address or 'Адрес не указан'}"
            descriptions.append(block + ("\r\n" + comment if comment else ""))
            for number, (path, file) in enumerate(files, 1):
                archive.writestr(f"{index}/{photo_name(index, number)}", photo_sheet(path, file))
    archive.writestr("Описание.txt", "\r\n\r\n".join(descriptions) + "\r\n")
