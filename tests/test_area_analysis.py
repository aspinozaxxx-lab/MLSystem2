"""Проверки закрытой карты и расстояний на местности."""

from datetime import date
import json

from fastapi.testclient import TestClient
from pyproj import Geod
import pytest
from shapely.geometry import Point, box, mapping, shape

from mlsystem2.training_ui_api._analysis_index import build_index
from mlsystem2.training_ui_api.api import create_app


ZONES = "/api/v1/analysis/zones"
PLACES = "/api/v1/analysis/places"
AREA = {"west": 37.59, "south": 55.74, "east": 37.61, "north": 55.76}
ALL = {"school": 100, "kindergarten": 150, "police": 250, "temple": 350}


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
    ]
    source.write_text("".join("\x1e" + json.dumps({
        "type": "Feature", "id": str(i), "geometry": mapping(g), "properties": tags,
    }) + "\n" for i, (g, tags) in enumerate(data)), encoding="utf-8")
    build_index(source, index, date(2026, 12, 29))
    monkeypatch.setenv("MLSYSTEM2_ANALYSIS_INDEX", str(index))
    site = tmp_path / "site"
    (site / "news" / "private").mkdir(parents=True)
    (site / "index.html").write_text("Главная", encoding="utf-8")
    (site / "news" / "private" / "area-analysis.png").write_bytes(b"test")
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
        assert client.get("/news/private/area-analysis.png").status_code == expected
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
    assert len(objects) == 4 and {item["category"] for item in objects} == set(ALL)
    geod = Geod(ellps="WGS84")
    for item in objects:
        zone = shape(payload["zones"][item["category"]])
        geom = shape(item["geometry"])
        assert zone.contains(geom)
        if item["category"] == "school":
            assert item["name"] == "Школа" and geom.geom_type == "Polygon"
            # Отступ отсчитывается от восточной границы участка.
            assert geod.inv(geom.bounds[2], 55.75, zone.bounds[2], 55.75)[2] == pytest.approx(100, abs=0.1)
        else:
            for x, y in zone.exterior.coords:
                assert geod.inv(*item["position"], x, y)[2] == pytest.approx(ALL[item["category"]], abs=0.1)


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
