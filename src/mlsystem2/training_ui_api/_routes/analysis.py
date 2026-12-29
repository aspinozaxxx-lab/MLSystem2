"""Поиск населённых пунктов и построение зон для видимой части карты."""

from __future__ import annotations

from collections import defaultdict
from contextlib import closing, contextmanager
from math import cos, radians
from pathlib import Path
import sqlite3

from fastapi import Depends, FastAPI, HTTPException, Query, Response
from pyproj import Transformer
from pyproj.enums import TransformDirection
import shapely
from shapely.geometry import mapping

from mlsystem2.training_ui_api._analysis_index import search_key
from ..contracts import AnalysisObject, AnalysisPlace, AnalysisRequest, AnalysisResult
from .common import RouteContext


_MAX_OBJECTS = 2200
# В центре Москвы в окрестность радиусом 5 км попадает больше трёх тысяч
# объектов даже при максимальном приближении. Учитываем их отдельно от окна.
_MAX_CANDIDATES = 5500


@contextmanager
def _index(path: Path):
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            yield db
    except sqlite3.Error as exc:
        raise HTTPException(503, "Данные карты пока недоступны. Повторите позже.") from exc


def _zones(db: sqlite3.Connection, request: AnalysisRequest) -> AnalysisResult:
    west, south, east, north = request.west, request.south, request.east, request.north
    if west >= east or south >= north:
        raise HTTPException(422, "Некорректные границы карты.")
    day = db.execute("SELECT day FROM snapshot").fetchone()[0]
    empty = AnalysisResult(data_date=day, zoom_in=False, objects=[])
    if not request.radii:
        return empty
    # Отступ у каждого слоя свой. Большой радиус одного слоя не должен
    # подмешивать в выборку тысячи удалённых детских площадок.
    rows = []
    for category, radius in request.radii.items():
        dy = radius / 110_000
        dx = dy / max(0.01, cos(radians(max(abs(south), abs(north)) + dy)))
        rows.extend(db.execute(
            """SELECT osm_id, category, name, geometry, enclosure FROM bounds b JOIN objects o ON o.rowid = b.id
               WHERE b.west <= ? AND b.east >= ? AND b.south <= ? AND b.north >= ?
               AND category = ? LIMIT ?""",
            (east + dx, west - dx, north + dy, south - dy, category, _MAX_CANDIDATES + 1 - len(rows)),
        ))
        if len(rows) > _MAX_CANDIDATES:
            break
    if not rows:
        return empty
    if len(rows) > _MAX_CANDIDATES or east - west > 3 or north - south > 2:
        return AnalysisResult(data_date=day, zoom_in=True, objects=[])

    shapes = shapely.from_wkb([row[4] or row[3] for row in rows])
    window = shapely.box(west, south, east, north)
    if len(rows) > _MAX_OBJECTS and shapely.intersects(window, shapes).sum() > _MAX_OBJECTS:
        return AnalysisResult(data_date=day, zoom_in=True, objects=[])

    # В веб-меркаторе длины на широте Москвы заметно искажены.
    local = f"+proj=aeqd +lat_0={(south + north) / 2} +lon_0={(west + east) / 2} +ellps=WGS84 +units=m"
    projection = Transformer.from_crs("EPSG:4326", local, always_xy=True)
    metric = shapely.transform(shapes, lambda x, y: projection.transform(x.tolist(), y.tolist()), interleaved=False)
    radii = [request.radii[row[1]] for row in rows]
    zones = shapely.buffer(metric, radii, quad_segs=24)
    window = shapely.segmentize(window, 0.005)
    visible = shapely.intersects(zones, shapely.transform(window, projection.transform, interleaved=False))
    objects = []
    groups = defaultdict(list)
    for row, base, zone, show in zip(rows, shapes, zones, visible, strict=True):
        if not show:
            continue
        geom = shapely.from_wkb(row[3]) if row[4] else base
        point = geom.representative_point()
        objects.append(AnalysisObject(id=row[0], category=row[1], name=row[2],
                                      position=(point.x, point.y), geometry=mapping(geom),
                                      enclosure=mapping(base) if row[4] else None))
        groups[row[1]].append(zone)
    # Внутри слоя перекрытие не должно делать подложку непрозрачной.
    merged = {}
    for category, group in groups.items():
        tolerance = min(0.25, request.radii[category] * 0.001)
        outline = shapely.union_all(group).simplify(tolerance)
        merged[category] = mapping(shapely.transform(
            outline, lambda x, y: projection.transform(x, y, direction=TransformDirection.INVERSE), interleaved=False,
        ))
    return AnalysisResult(data_date=day, zoom_in=False, objects=objects, zones=merged)


def register_analysis_routes(app: FastAPI, ctx: RouteContext) -> None:
    dependencies = [Depends(ctx.private_owner)]

    @app.post("/api/v1/analysis/zones", dependencies=dependencies)
    def zones(request: AnalysisRequest, response: Response) -> AnalysisResult:
        response.headers["Cache-Control"] = "no-store"
        with _index(ctx.config.analysis_index) as db:
            return _zones(db, request)

    @app.get("/api/v1/analysis/places", dependencies=dependencies)
    def places(response: Response, q: str = Query(min_length=2, max_length=100)) -> list[AnalysisPlace]:
        response.headers["Cache-Control"] = "no-store"
        key = search_key(q)
        if len(key) < 2:
            return []
        with _index(ctx.config.analysis_index) as db:
            rows = db.execute(
                """SELECT name, district, lon, lat FROM places WHERE key >= ? AND key < ?
                   ORDER BY key = ? DESC, rank DESC, key, district LIMIT 10""",
                (key, key + "\U0010ffff", key),
            ).fetchall()
        return [AnalysisPlace(name=name, district=district, position=(lon, lat)) for name, district, lon, lat in rows]
