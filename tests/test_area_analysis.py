"""Проверки закрытой карты и расстояний на местности."""

from datetime import date
import json

from fastapi.testclient import TestClient
from pyproj import Geod
import pytest
from shapely.geometry import LineString, Point, box, mapping, shape

from mlsystem2.training_ui_api._analysis_index import build_index
from mlsystem2.training_ui_api.api import create_app


ZONES = "/api/v1/analysis/zones"
PLACES = "/api/v1/analysis/places"
AREA = {"west": 37.59, "south": 55.74, "east": 37.61, "north": 55.76}
ALL = {"school": 100, "kindergarten": 150, "playground": 75, "police": 250, "temple": 350}


def write_features(path, data):
    path.write_text("".join("\x1e" + json.dumps({
        "type": "Feature", "id": str(i), "geometry": mapping(g), "properties": tags,
    }) + "\n" for i, (g, tags) in enumerate(data)), encoding="utf-8")
    return path


@pytest.fixture
def client(tmp_path, monkeypatch):
    source = tmp_path / "test.geojsonseq"
    index = tmp_path / "test.sqlite"
    data = [
        (Point(37.60, 55.75), {"amenity": "police"}),
        (Point(37.61, 55.75), {"amenity": "kindergarten"}),
        (Point(37.60, 55.75), {"building": "church"}),
        (Point(37.60, 55.75), {"amenity": "school"}),
        (box(37.596, 55.748, 37.604, 55.752), {"amenity": "school", "name": "Школа"}),
        (Point(37.60, 55.75), {"place": "city", "name": "Королёв"}),
        (Point(37.601, 55.75), {"amenity": "place_of_worship", "religion": "muslim"}),
        (Point(37.603, 55.75), {"amenity": "school", "disused": "yes"}),
        (Point(37.605, 55.75), {"leisure": "playground"}),
        (Point(37.606, 55.75), {"playground": "slide"}),
        (Point(37.607, 55.75), {"leisure": "pitch"}),
        (Point(37.608, 55.75), {"leisure": "playground", "disused": "yes"}),
    ]
    write_features(source, data)
    build_index(source, index, date(2026, 12, 29))
    monkeypatch.setenv("MLSYSTEM2_ANALYSIS_INDEX", str(index))
    site = tmp_path / "site"
    (site / "news" / "private").mkdir(parents=True)
    (site / "index.html").write_text("Главная", encoding="utf-8")
    (site / "news" / "private" / "sample.png").write_bytes(b"test")
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_FRONTEND_DIST", str(site))
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_URL", f"sqlite:///{tmp_path / 'ui.db'}")
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_SCHEMA", "")
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_WORKER_ENABLED", "false")
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_SECURE_COOKIES", "false")
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_SESSION_SECRET", "секрет-проверки")
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_USERS_JSON", json.dumps([
        {"username": "Aspinoza", "password": "test", "role": "admin"},
        {"username": "Other", "password": "test", "role": "admin"},
        {"username": "User", "password": "test", "role": "user"},
    ]))
    session = TestClient(create_app())
    yield session
    session.close()


def login(client, username="Aspinoza"):
    assert client.post("/api/v1/auth/login", json={"username": username, "password": "test"}).status_code == 200


def test_private_map_and_search(client):
    for username, expected in [(None, 401), ("Other", 403), ("User", 403), ("Aspinoza", 200)]:
        if username:
            login(client, username)
        assert client.post(ZONES, json={**AREA, "radii": ALL}).status_code == expected
        assert client.get("/news/private/sample.png").status_code == expected
        assert client.get("/news/private/area-analysis.png").status_code == 404
        result = client.get(PLACES, params={"q": "королев"})
        assert result.status_code == expected
    assert result.json()[0]["name"] == "Королёв"
    assert result.headers["cache-control"] == "no-store"


def test_layers_and_ground_distances(client):
    login(client)
    result = client.post(ZONES, json={**AREA, "radii": ALL})
    assert result.headers["cache-control"] == "no-store"
    payload = result.json()
    assert payload["data_date"] == "2026-12-29" and not payload["zoom_in"]
    objects = payload["objects"]
    assert len(objects) == len(ALL) and {item["category"] for item in objects} == set(ALL)
    geod = Geod(ellps="WGS84")
    for item in objects:
        zone = shape(payload["zones"][item["category"]])
        geom = shape(item["geometry"])
        assert item["enclosure"] is None
        assert zone.contains(geom)
        if item["category"] == "school":
            assert item["name"] == "Школа" and geom.geom_type == "Polygon"
            # Отступ отсчитывается от восточной границы участка.
            assert geod.inv(geom.bounds[2], 55.75, zone.bounds[2], 55.75)[2] == pytest.approx(100, abs=0.1)
        else:
            for x, y in zone.exterior.coords:
                assert geod.inv(*item["position"], x, y)[2] == pytest.approx(ALL[item["category"]], abs=0.1)


@pytest.mark.parametrize("category", ["temple", "police"])
def test_fence_with_gate_is_used_for_zone_and_index_but_keeps_object(client, tmp_path, category):
    login(client)
    geom = box(37.5999, 55.7499, 37.6001, 55.7501) if category == "temple" else Point(37.60, 55.75)
    tags = {"building": "church"} if category == "temple" else {"amenity": "police"}
    source = write_features(tmp_path / "objects", [(geom, tags)])
    inner = box(37.599, 55.7496, 37.601, 55.7504)
    outer = box(37.5989, 55.7495, 37.6011, 55.7505)
    barriers = write_features(tmp_path / "lines", [
        (LineString(outer.exterior), {"barrier": "fence"}),
        (LineString([(37.599, 55.7496), (37.599, 55.7504), (37.601, 55.7504)]), {"barrier": "wall"}),
        (LineString([(37.601, 55.7504), (37.601, 55.7496), (37.59905, 55.7496)]), {"barrier": "fence"}),
        (LineString([(37.59905, 55.7496), (37.599, 55.7496)]), {"barrier": "gate"}),
    ])
    build_index(source, tmp_path / "test.sqlite", date(2026, 12, 29), barriers=barriers)
    # В окно попадает только отступ от ограды. Здание и сама ограда за его пределами.
    result = client.post(ZONES, json={**AREA, "west": 37.6011, "radii": {category: 10}}).json()
    obj, = result["objects"]
    assert shape(obj["geometry"]).equals(geom)
    assert shape(obj["enclosure"]).equals(inner)
    assert geom.covers(Point(obj["position"]))
    zone = shape(result["zones"][category])
    assert Geod(ellps="WGS84").inv(inner.bounds[2], 55.75, zone.bounds[2], 55.75)[2] == pytest.approx(10, abs=0.1)


def test_skip_shared_incomplete_and_unrelated_fences(client, tmp_path):
    login(client)
    data = []
    barriers = []
    for i, kind in enumerate(("open", "crossing", "yard", "park", "mixed", "playground", "large")):
        x = 37.55 + i * 0.01
        fence = box(x - .0005, 55.7497, x + .0005, 55.7503)
        obj = Point(x, 55.75)
        tags = {"building": "chapel"}
        if kind == "open":
            barriers.append((LineString(list(fence.exterior.coords)[:-1]), {"barrier": "fence"}))
        elif kind == "crossing":
            obj = box(x, 55.75, x + .001, 55.751)
        elif kind == "yard":
            data.append((box(x, 55.75, x + .0002, 55.7502), {"building": "apartments"}))
        elif kind == "park":
            data.append((fence, {"leisure": "park"}))
        elif kind == "mixed":
            data.append((Point(x + .0001, 55.75), {"amenity": "police"}))
        elif kind == "playground":
            tags = {"leisure": "playground"}
            obj = box(x, 55.75, x + .0001, 55.7501)
            data.append((Point(x, 55.75), tags))
        elif kind == "large":
            fence = box(x - .003, 55.749, x + .003, 55.751)
        if kind != "open":
            barriers.append((LineString(fence.exterior), {"barrier": "fence"}))
        data.append((obj, tags))
    build_index(write_features(tmp_path / "objects", data), tmp_path / "test.sqlite", date(2026, 12, 29),
                barriers=write_features(tmp_path / "lines", barriers))
    payload = client.post(ZONES, json={**AREA, "west": 37.54, "east": 37.62, "radii": ALL}).json()
    assert len(payload["objects"]) == 8
    assert all(not obj["enclosure"] for obj in payload["objects"])
    playground, = [obj for obj in payload["objects"] if obj["category"] == "playground"]
    assert playground["geometry"]["type"] == "Polygon"


def test_large_radius_keeps_nearby_objects_independent_of_screen_limit(client, monkeypatch):
    from mlsystem2.training_ui_api._routes import analysis

    login(client)
    monkeypatch.setattr(analysis, "_MAX_OBJECTS", 1)
    radii = {"school": 100, "playground": 5000}
    assert client.post(ZONES, json={**AREA, "radii": radii}).json()["zoom_in"]
    query = {**AREA, "east": 37.601, "radii": radii}
    payload = client.post(ZONES, json=query).json()
    assert not payload["zoom_in"] and len(payload["objects"]) == 2
    monkeypatch.setattr(analysis, "_MAX_CANDIDATES", 1)
    assert client.post(ZONES, json=query).json()["zoom_in"]
    query["radii"] = {"school": 5000, "playground": 10}
    assert set(client.post(ZONES, json=query).json()["zones"]) == {"school"}


def test_zones_from_beyond_the_edge_and_empty_layers(client):
    login(client)
    def objects(radius):
        result = client.post(ZONES, json={**AREA, "east": 37.608, "radii": {"kindergarten": radius}})
        return result.json()["objects"]
    assert not objects(100)
    assert len(objects(200)) == 1
    assert not client.post(ZONES, json={**AREA, "radii": {}}).json()["objects"]
    for bad in [{"school": 0}, {"school": 5001}, {"school": 10.1}, {"unknown": 10}]:
        assert client.post(ZONES, json={**AREA, "radii": bad}).status_code == 422
    assert client.post(ZONES, json={**AREA, "radii": ALL, "east": 20}).status_code == 422
    assert client.post(ZONES, json={**AREA, "radii": ALL, "east": 44}).json()["zoom_in"]


def test_missing_index_does_not_create_empty_data(client, tmp_path):
    login(client)
    index = tmp_path / "test.sqlite"
    index.unlink()
    assert client.post(ZONES, json={**AREA, "radii": ALL}).status_code == 503
    assert client.get(PLACES, params={"q": "Москва"}).status_code == 503
    assert not index.exists()
