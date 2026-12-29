"""Поиск замкнутых оград при подготовке карты Москвы и области."""

from __future__ import annotations

import json
from pathlib import Path

from pyproj import Transformer
import shapely
from shapely import STRtree
from shapely.geometry import LineString, Polygon
from shapely.geometry.base import BaseGeometry


_BARRIERS = {"fence", "wall", "gate", "swing_gate", "lift_gate", "wicket_gate"}


def _lines(source: Path):
    with source.open(encoding="utf-8") as lines:
        for line in lines:
            item = json.loads(line.lstrip("\x1e"))
            geom = item["geometry"]
            if geom["type"] == "LineString" and item["properties"].get("barrier") in _BARRIERS:
                yield LineString(geom["coordinates"])


class Enclosures:
    def __init__(self, source: Path, grounds: list, neighbours: dict[str, list]):
        self.lines = STRtree(list(_lines(source)))
        self.grounds = STRtree(grounds)
        self.neighbours = {key: STRtree(items) for key, items in neighbours.items()}
        self.metres = Transformer.from_crs(4326, 32637, always_xy=True)

    def _perimeter(self, geom: BaseGeometry) -> Polygon | None:
        # Берём полные линии рядом с объектом. Ворота могут быть отрезком
        # либо узлом на линии. Разрывы до «ближайшего забора» не достраиваем.
        west, south, east, north = geom.bounds
        nearby = shapely.box(west - 0.004, south - 0.002, east + 0.004, north + 0.002)
        lines = self.lines.geometries[self.lines.query(nearby)]
        if not len(lines):
            return None
        parts = shapely.get_parts(shapely.union_all(lines))
        rings = (Polygon(face.exterior) for face in shapely.polygonize(parts).geoms)
        return min((p for p in rings if p.is_valid and p.contains(geom)), key=lambda p: p.area, default=None)

    def find(self, category: str, geom: BaseGeometry) -> Polygon | None:
        fence = self._perimeter(geom)
        if fence is None or fence.equals(geom):
            return fence
        # Общий периметр двора, учреждения или кладбища нельзя присваивать
        # отдельной часовне или полицейскому участку внутри него.
        for kind, tree in self.neighbours.items():
            if kind == category:
                continue
            for index in tree.query(fence, predicate="intersects"):
                other = tree.geometries[index]
                if fence.contains(other) or (other.area and fence.intersection(other).area >= 0.6 * other.area):
                    return None
        if category == "temple":
            for index in self.grounds.query(geom, predicate="covered_by"):
                site = self.grounds.geometries[index]
                if site.intersection(fence).area >= 0.8 * max(site.area, fence.area):
                    return fence
        # Без подтверждённой территории отсекаем большие и вытянутые контуры.
        boundary = shapely.transform(fence, self.metres.transform, interleaved=False)
        target = shapely.transform(
            geom, lambda x, y: self.metres.transform(x.tolist(), y.tolist()), interleaved=False,
        )
        if boundary.area > 20_000 or boundary.hausdorff_distance(target) > 150:
            return None
        return fence
