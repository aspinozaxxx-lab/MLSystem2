"""Подготовка локального индекса из последовательности объектов GeoJSON, полученной через osmium."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import closing
from datetime import date
import json
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile

from shapely import STRtree
from shapely.geometry import shape


def search_key(name: str) -> str:
    return " ".join(name.casefold().replace("ё", "е").replace("-", " ").split())


def _category(tags: dict[str, str]) -> str | None:
    if any(tags.get(key) == "yes" for key in ("disused", "abandoned", "ruins", "demolished", "construction")):
        return None
    amenity = tags.get("amenity")
    if amenity in {"school", "kindergarten", "police"}:
        return amenity
    if tags.get("police") == "station":
        return "police"
    if tags.get("building") in {"church", "cathedral", "chapel", "temple"}:
        return "temple"
    if amenity == "place_of_worship" and tags.get("religion") in {"christian", "buddhist", "hindu"}:
        return "temple"
    return None


def _populate(db: sqlite3.Connection, source: Path, data_date: date) -> None:
    db.executescript("""
        CREATE TABLE snapshot (day TEXT NOT NULL);
        CREATE TABLE places (key TEXT, name TEXT, district TEXT, rank INTEGER, lon REAL, lat REAL);
        CREATE TABLE objects (osm_id TEXT PRIMARY KEY, category TEXT, name TEXT, geometry BLOB);
        CREATE VIRTUAL TABLE bounds USING rtree(id, west, east, south, north);
    """)
    db.execute("INSERT INTO snapshot VALUES (?)", (data_date.isoformat(),))
    groups = defaultdict(list)
    ranks = {"city": 5, "town": 4, "suburb": 3, "village": 2, "hamlet": 1}
    with source.open(encoding="utf-8") as lines:
        for line in lines:
            item = json.loads(line.lstrip("\x1e"))
            tags = item["properties"]
            name = (tags.get("name:ru") or tags.get("name") or "").strip()
            place = tags.get("place")
            if place in ranks and name and item["geometry"]["type"] == "Point":
                district = tags.get("addr:district") or tags.get("addr:region") or ""
                db.execute("INSERT INTO places VALUES (?,?,?,?,?,?)",
                           (search_key(name), name, district, ranks[place], *item["geometry"]["coordinates"]))
            category = _category(tags)
            if not category:
                continue
            geom = shape(item["geometry"])
            if not geom.is_valid:
                geom = geom.buffer(0)
            if geom.is_empty or geom.geom_type not in {"Point", "Polygon", "MultiPolygon"}:
                continue
            groups[category].append((str(item["id"]), name, geom))
    if not groups:
        raise ValueError("В исходных данных нет объектов анализа")
    for category, items in groups.items():
        # Территория и вложенные в неё здания или точки одной категории дают одну внешнюю зону.
        items.sort(key=lambda item: (-item[2].area, not item[1], item[0]))
        tree = STRtree([item[2] for item in items])
        for index, (osm_id, name, geom) in enumerate(items):
            if any(j < index for j in tree.query(geom, predicate="covered_by")):
                continue
            row = db.execute("INSERT INTO objects VALUES (?,?,?,?)", (osm_id, category, name, geom.wkb))
            west, south, east, north = geom.bounds
            db.execute("INSERT INTO bounds VALUES (?,?,?,?,?)", (row.lastrowid, west, east, south, north))
    db.execute("CREATE INDEX place_name ON places(key)")


def build_index(source: Path, target: Path, data_date: date) -> None:
    with NamedTemporaryFile(dir=target.parent, suffix=".sqlite", delete=False) as handle:
        temp = Path(handle.name)
    try:
        with closing(sqlite3.connect(temp)) as db, db:
            _populate(db, source, data_date)
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Выгрузка osmium в формате GeoJSONSeq с идентификаторами")
    parser.add_argument("target", type=Path, help="Путь к индексу SQLite")
    parser.add_argument("--date", required=True, type=date.fromisoformat, help="Дата данных в формате ГГГГ-ММ-ДД")
    args = parser.parse_args()
    build_index(args.source, args.target, args.date)
