"""Личная заметка: доступ, пустой текст, конкуренция вкладок и жизненный цикл файлов."""

from __future__ import annotations

import json
import runpy
from io import BytesIO
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import func, select

from mlsystem2.training_ui_api._config import get_config
from mlsystem2.training_ui_api._database import create_session_factory
from mlsystem2.training_ui_api._models import PersonalNoteAttachmentRow, PersonalNoteLocationRow, PersonalNoteRow
from mlsystem2.training_ui_api.api import create_app


PREFIX = "/api/v1/personal-note"


def test_location_migration_preserves_existing_files(monkeypatch):
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_SCHEMA", "")
    versions = Path(__file__).parents[1] / "migrations" / "versions"
    initial = runpy.run_path(str(versions / "20261119_0038_personal_note.py"))
    places = runpy.run_path(str(versions / "20261226_0040_personal_note_locations.py"))
    zoom = runpy.run_path(str(versions / "20261226_0041_photo_inset_zoom.py"))
    address = runpy.run_path(str(versions / "20261226_0042_location_address.py"))
    with sa.create_engine("sqlite://").begin() as connection, Operations.context(MigrationContext.configure(connection)):
        initial["upgrade"]()
        connection.execute(sa.text("INSERT INTO personal_note VALUES (1, 'Текст', 2)"))
        connection.execute(
            sa.text("INSERT INTO personal_note_attachments VALUES (:id, 'Кадр.jpeg', 123)"),
            {"id": uuid4().hex},
        )
        places["upgrade"]()
        connection.execute(sa.text("UPDATE personal_note_attachments SET mark_x = 0.1, mark_y = 0.9"))
        zoom["upgrade"]()
        assert connection.execute(sa.text(
            "SELECT mark_x, mark_y, inset_zoom FROM personal_note_attachments"
        )).one() == (.1, .9, None)
        zoom["downgrade"]()
        assert connection.execute(sa.text(
            "SELECT original_name, location_id FROM personal_note_attachments"
        )).one() == ("Кадр.jpeg", None)
        assert connection.execute(sa.text("SELECT content, revision FROM personal_note")).one() == ("Текст", 2)
        connection.execute(sa.text(
            "INSERT INTO personal_note_locations (id, revision, latitude, longitude, comment) "
            "VALUES (:id, 1, 0, 0, '')"
        ), {"id": uuid4().hex})
        address["upgrade"]()
        assert connection.execute(sa.text(
            "SELECT address, revision, comment FROM personal_note_locations"
        )).one() == ("", 1, "")
        info = runpy.run_path(str(versions / "20261231_0043_note_info.py"))
        info["upgrade"]()
        assert connection.execute(sa.text(
            "SELECT info_id, info_digest, revision FROM personal_note_locations"
        )).one() == (None, None, 1)
        info["downgrade"]()
        address["downgrade"]()
        with pytest.raises(RuntimeError, match="Откат удалит"):
            places["downgrade"]()
        connection.execute(sa.text("DELETE FROM personal_note_locations"))
        places["downgrade"]()
        assert connection.scalar(sa.text("SELECT original_name FROM personal_note_attachments")) == "Кадр.jpeg"


@pytest.fixture
def note_client(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_URL", f"sqlite:///{tmp_path / 'ui.db'}")
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_SCHEMA", "")
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_STORED_FILES_ROOT", str(tmp_path / "stored"))
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_SESSION_SECRET", "секрет-проверки")
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_SECURE_COOKIES", "false")
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_WORKER_ENABLED", "false")
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_USERS_JSON", json.dumps([
        {"username": "Aspinoza", "password": "test-password", "role": "admin", "aliases": ["mlsystem"]},
        {"username": "Alice", "password": "test-password", "role": "admin"},
        {"username": "Bob", "password": "test-password", "role": "user"},
    ]))
    client = TestClient(create_app())
    yield client
    client.close()


def login(client: TestClient, username: str = "Aspinoza") -> None:
    response = client.post("/api/v1/auth/login", json={"username": username, "password": "test-password"})
    assert response.status_code == 200


def test_only_owner_can_access_every_operation(note_client):
    file_id = uuid4()
    operations = [
        ("GET", PREFIX, {}),
        ("PUT", PREFIX, {"json": {"content": "", "expected_revision": 0}}),
        ("POST", PREFIX + "/address", {"json": {"latitude": 0, "longitude": 0}}),
        ("POST", PREFIX + "/clear-files-and-locations", {"json": {"file_ids": [], "location_revisions": {}}}),
        ("POST", PREFIX + "/locations", {"json": {"latitude": 0, "longitude": 0}}),
        ("PUT", f"{PREFIX}/locations/{file_id}", {"json": {"latitude": 0, "longitude": 0}}),
        ("DELETE", f"{PREFIX}/locations/{file_id}?expected_revision=1", {}),
        ("GET", f"{PREFIX}/attachments/download?location_id={file_id}", {}),
        ("POST", PREFIX + "/attachments", {"files": {"file": ("тест.txt", b"123")}}),
        ("GET", PREFIX + "/attachments/download", {}),
        ("POST", PREFIX + "/attachments/download", {"files": {"maps": ("Карта.png", b"123")}}),
        ("GET", f"{PREFIX}/attachments/{file_id}/download", {}),
        ("GET", f"{PREFIX}/attachments/{file_id}/preview", {}),
        ("PUT", f"{PREFIX}/attachments/{file_id}/mark", {"json": {"mark": {"x": 0, "y": 1}}}),
        ("GET", f"{PREFIX}/attachments/download?presentation=true", {}),
        ("DELETE", f"{PREFIX}/attachments/{file_id}", {}),
    ]
    for method, path, kwargs in operations:
        assert note_client.request(method, path, **kwargs).status_code == 401
    for username in ("Alice", "Bob"):
        login(note_client, username)
        for method, path, kwargs in operations:
            assert note_client.request(method, path, **kwargs).status_code == 403
    with create_session_factory(get_config())() as db:
        assert db.scalar(select(func.count()).select_from(PersonalNoteRow)) == 0
        assert db.scalar(select(func.count()).select_from(PersonalNoteAttachmentRow)) == 0


def test_exact_text_empty_note_conflict_and_no_history(note_client):
    login(note_client, "mlsystem")
    response = note_client.get(PREFIX)
    assert response.json() == {"content": "", "revision": 0, "attachments": [], "locations": []}
    assert response.headers["cache-control"] == "no-store"
    text = "  Заметка\n\tВторая строка\n<script>это текст</script>\n"
    first = note_client.put(PREFIX, json={"content": text, "expected_revision": 0})
    assert first.status_code == 200
    assert first.json()["content"] == text
    assert note_client.put(PREFIX, json={"content": "конфликт", "expected_revision": 0}).status_code == 409
    empty = note_client.put(PREFIX, json={"content": "", "expected_revision": 1})
    assert empty.status_code == 200
    assert empty.json() == {"content": "", "revision": 2, "attachments": [], "locations": []}
    assert note_client.put(PREFIX, json={"content": "конфликт", "expected_revision": 1}).status_code == 409
    assert note_client.get(PREFIX).json()["content"] == ""
    with create_session_factory(get_config())() as db:
        assert db.scalar(select(func.count()).select_from(PersonalNoteRow)) == 1
        assert db.get(PersonalNoteRow, 1).content == ""


def test_attachment_limit_counts_only_file_bytes(note_client, monkeypatch):
    from mlsystem2.training_ui_api._routes import personal_note

    assert personal_note._MAX_ATTACHMENT_BYTES == 1_073_741_824
    monkeypatch.setattr(personal_note, "_MAX_ATTACHMENT_BYTES", 1024)
    login(note_client)
    path = PREFIX + "/attachments"
    payload = bytes(range(256)) * 4
    accepted = note_client.post(path, files={"file": ("точно.bin", payload)})
    assert accepted.status_code == 201
    assert note_client.get(accepted.json()["download_url"]).content == payload
    rejected = note_client.post(path, files={"file": ("больше.bin", payload + b"!")})
    assert rejected.status_code == 413
    assert note_client.get(PREFIX).json()["attachments"] == [accepted.json()]
    assert len(list((get_config().stored_files_root / "personal-note").iterdir())) == 1


def test_attachments_without_text_are_private_and_permanently_deleted(note_client):
    login(note_client)
    content = bytes(range(256)) * 10000
    uploaded = []
    for _ in range(2):
        response = note_client.post(PREFIX + "/attachments", files={
            "file": ("../путь\\данные.bin", content, "application/octet-stream"),
        })
        assert response.status_code == 201
        uploaded.append(response.json())
    first, second = uploaded
    assert first["original_name"] == "данные.bin"
    assert first["size_bytes"] == len(content)
    assert first["id"] != second["id"]
    assert note_client.get(PREFIX).json()["content"] == ""
    assert len(note_client.get(PREFIX).json()["attachments"]) == 2
    downloaded = note_client.get(first["download_url"])
    assert downloaded.content == content
    assert downloaded.headers["cache-control"] == "no-store"
    assert downloaded.headers["x-content-type-options"] == "nosniff"
    assert downloaded.headers["content-disposition"].startswith("attachment;")
    assert note_client.get(f"/api/v1/files/{first['id']}/download").status_code in {400, 404}
    login(note_client, "Alice")
    assert note_client.get(first["download_url"]).status_code == 403
    assert note_client.delete(f"{PREFIX}/attachments/{first['id']}").status_code == 403
    login(note_client)
    assert note_client.delete(f"{PREFIX}/attachments/{first['id']}").status_code == 204
    assert note_client.get(first["download_url"]).status_code == 404
    assert note_client.delete(f"{PREFIX}/attachments/{first['id']}").status_code == 404
    root = get_config().stored_files_root / "personal-note"
    assert sorted(path.name for path in root.iterdir()) == [second["id"]]
    with create_session_factory(get_config())() as db:
        assert db.scalar(select(func.count()).select_from(PersonalNoteAttachmentRow)) == 1


def test_archive_keeps_contents_and_unique_names_including_empty_files(note_client):
    login(note_client)
    endpoint = PREFIX + "/attachments/download"
    with ZipFile(BytesIO(note_client.get(endpoint).content)) as empty:
        assert empty.namelist() == []
    for name, content in [
        ("схема.txt", b"one"), ("схема.txt", b"two"), ("схема (2).txt", b""),
        ("расчёт:май.bin", bytes(range(256)) * 8192),
    ]:
        assert note_client.post(PREFIX + "/attachments", files={"file": (name, content)}).status_code == 201
    response = note_client.get(endpoint)
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/zip"
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["content-disposition"].startswith("attachment;")
    assert int(response.headers["content-length"]) == len(response.content)
    with ZipFile(BytesIO(response.content)) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == {"схема.txt", "схема (2).txt", "схема (3).txt", "расчёт_май.bin"}
        assert {archive.read("схема.txt"), archive.read("схема (3).txt")} == {b"one", b"two"}
        assert archive.read("схема (2).txt") == b""
        assert archive.read("расчёт_май.bin") == bytes(range(256)) * 8192


def test_missing_attachment_does_not_send_partial_archive(note_client):
    login(note_client)
    for name in ("а.txt", "я.txt"):
        uploaded = note_client.post(PREFIX + "/attachments", files={"file": (name, b"123")}).json()
    (get_config().stored_files_root / "personal-note" / uploaded["id"]).unlink()
    response = note_client.get(PREFIX + "/attachments/download")
    assert response.status_code == 409
    assert "вложений недоступно" in response.json()["detail"]


def test_upload_rollback_removes_unpublished_file(note_client, monkeypatch):
    from sqlalchemy.orm import Session

    login(note_client)

    def fail_commit(self):
        raise RuntimeError("Ошибка сохранения БД")

    monkeypatch.setattr(Session, "commit", fail_commit)
    with pytest.raises(RuntimeError, match="Ошибка сохранения БД"):
        note_client.post(PREFIX + "/attachments", files={"file": ("тест.txt", b"123")})
    root = get_config().stored_files_root / "personal-note"
    assert list(root.iterdir()) == []


def test_invalid_filename_does_not_write_file(note_client):
    login(note_client)
    response = note_client.post(PREFIX + "/attachments", files={"file": ("..", b"123")})
    assert response.status_code == 422
    assert not (get_config().stored_files_root / "personal-note").exists()


def test_changes_visible_to_export_before_success_response(note_client):
    session = create_session_factory(get_config())
    observed = []

    async def verify(scope, receive, send):
        async def inspect(message):
            if message["type"] == "http.response.start" and scope["path"].startswith(PREFIX):
                with session() as db:
                    observed.append((
                        db.scalar(select(PersonalNoteLocationRow.revision)),
                        db.scalar(select(PersonalNoteAttachmentRow.mark_x)),
                    ))
            await send(message)
        await note_client.app(scope, receive, inspect)

    client = TestClient(verify)
    login(client)
    places = PREFIX + "/locations"
    files = PREFIX + "/attachments"
    data = {"latitude": 51, "longitude": 35}
    place = client.post(places, json=data).json()
    url = places + "/" + place["id"]
    assert client.put(url, json={**data, "expected_revision": 1, "comment": "Обзор"}).status_code == 200
    item = client.post(files, params={"location_id": place["id"]}, files={"file": ("Кадр.jpg", b"123")}).json()
    path = files + "/" + item["id"]
    assert client.put(path + "/mark", json={"mark": {"x": .25, "y": .8}}).status_code == 200
    assert client.delete(path).status_code == 204
    assert client.delete(url, params={"expected_revision": 2}).status_code == 204
    assert observed == [(1, None), (2, None), (2, None), (2, .25), (2, None), (None, None)]
    client.close()


def test_places_keep_independent_points_comments_and_unmodified_photos(note_client):
    login(note_client)
    places = PREFIX + "/locations"
    files = PREFIX + "/attachments"
    point = {"latitude": 44.1234567, "longitude": -70.1, "accuracy_m": 3.75, "comment": "Обзор"}
    first, second = [note_client.post(places, json=point).json() for _ in range(2)]
    saved = []
    for location, data in [(first, b"photo"), (first, b"original"), (second, b"other")]:
        response = note_client.post(files, params={"location_id": location["id"]},
                                    files={"file": ("снимок.jpg", data, "image/jpeg")})
        assert response.status_code == 201
        saved.append(response.json())
    assert note_client.post(files, files={"file": ("снимок.jpg", b"root")}).status_code == 201
    location_url = f"{places}/{first['id']}"
    update = {"latitude": -12.345, "longitude": 0, "comment": "Текст\nВторая строка", "expected_revision": 1}
    edited = note_client.put(location_url, json=update).json()
    assert edited["revision"] == 2 and edited["accuracy_m"] is None
    assert edited["created_at"] == first["created_at"]
    assert note_client.put(location_url, json=update).status_code == 409
    assert note_client.get(saved[0]["download_url"]).content == b"photo"
    note = note_client.get(PREFIX).json()
    assert note["revision"] == 0 and len(note["attachments"]) == 1
    assert len(note["locations"]) == 2 and edited in note["locations"]
    with ZipFile(BytesIO(note_client.get(files + "/download").content)) as archive:
        assert archive.read("снимок.jpg") == b"root"
        assert len(archive.namelist()) == 6 and archive.testzip() is None
        descriptions = [name for name in archive.namelist() if name.endswith("/Координаты.txt")]
        assert len(descriptions) == 2
        assert any("±3.75 м" in archive.read(name).decode() for name in descriptions)
    response = note_client.get(files + "/download", params={"location_id": first["id"]})
    with ZipFile(BytesIO(response.content)) as archive:
        folders = {name.split("/")[0] for name in archive.namelist()}
        assert len(folders) == 1
        folder = folders.pop() + "/"
        text = archive.read(folder + "Координаты.txt").decode()
        assert "-12.3450000, 0.0000000" in text and "вручную" in text
        assert "Текст\r\nВторая строка" in text and "Обзор" not in text
        assert archive.read(folder + "1_1.jpg") == b"photo"
        assert archive.read(folder + "1_2.jpg") == b"original"
    assert note_client.delete(location_url + "?expected_revision=2").status_code == 409
    for file in saved[:2]:
        assert note_client.delete(files + "/" + file["id"]).status_code == 204
    assert note_client.delete(location_url + "?expected_revision=1").status_code == 409
    assert note_client.delete(location_url + "?expected_revision=2").status_code == 204
    assert note_client.get(files + "/download", params={"location_id": first["id"]}).status_code == 404
    other = note_client.get(saved[2]["download_url"])
    assert other.content == b"other" and 'filename="1_1.jpg"' in other.headers["content-disposition"]


def test_place_without_photos_invalid_coordinates_and_missing_location(note_client):
    login(note_client)
    for bad in [{"latitude": -91}, {"longitude": 181}, {"accuracy_m": -1}, {"latitude": "nan"}]:
        assert note_client.post(PREFIX + "/locations", json={"latitude": 0, "longitude": 0, **bad}).status_code == 422
    place = note_client.post(PREFIX + "/locations", json={"latitude": 0, "longitude": 0})
    assert place.status_code == 201 and place.headers["cache-control"] == "no-store"
    with ZipFile(BytesIO(note_client.get(PREFIX + "/attachments/download").content)) as archive:
        assert len(archive.namelist()) == 1 and archive.namelist()[0].endswith("/Координаты.txt")
    response = note_client.post(PREFIX + "/attachments", params={"location_id": str(uuid4())},
                                files={"file": ("Кадр.jpg", b"123")})
    assert response.status_code == 404
    assert not list((get_config().stored_files_root / "personal-note").iterdir())


def test_resolve_address_does_not_save_places_and_uses_export_cache(note_client, monkeypatch):
    from mlsystem2.training_ui_api import _note_export

    login(note_client)
    calls = []

    def lookup(_, url, lat, lon):
        calls.append((lat, lon))
        return "Тестовая улица, 4" if lat == 51 else ""

    monkeypatch.setattr(_note_export, "_lookup_address", lookup)
    path = PREFIX + "/address"
    point = {"latitude": 51, "longitude": 37}
    for bad in ({"latitude": 91}, {"longitude": -181}, {"comment": "Обзор"}, {"latitude": "nan"}):
        assert note_client.post(path, json={**point, **bad}).status_code == 422
    result = note_client.post(path, json=point)
    assert result.headers["cache-control"] == "no-store"
    assert result.json() == "Тестовая улица, 4"
    assert note_client.post(path, json={**point, "latitude": 52}).json() == ""
    assert calls == [(51, 37), (52, 37)]
    assert note_client.get(PREFIX).json()["locations"] == []


def test_manual_address_survives_comment_edits_and_can_be_cleared(note_client):
    login(note_client)
    point = {"latitude": 51, "longitude": 37}
    path = PREFIX + "/locations"
    place = note_client.post(path, json={**point, "address": "  Улица Мира,\r\n  14 "}).json()
    assert place["address"] == "Улица Мира, 14"
    url = path + "/" + place["id"]
    edited = note_client.put(url, json={**point, "comment": "Обзор", "expected_revision": 1})
    assert edited.json()["address"] == place["address"]
    assert note_client.put(url, json={**point, "address": "", "expected_revision": 2}).json()["address"] == ""
    assert note_client.get(PREFIX).json()["locations"][0]["address"] == ""
    moved = note_client.put(url, json={**point, "expected_revision": 3, "address": "Старый адрес"}).json()
    assert moved["address"] == "Старый адрес"
    assert note_client.put(url, json={**point, "latitude": 50, "expected_revision": 4}).json()["address"] == ""


def test_clear_files_and_locations_checks_snapshot_and_preserves_notebook(note_client):
    login(note_client)
    original = note_client.put(PREFIX, json={"content": "Текст\nблокнота", "expected_revision": 0}).json()
    locations = PREFIX + "/locations"
    endpoint = PREFIX + "/clear-files-and-locations"
    point = {"latitude": 51, "longitude": 37, "address": "Берег", "comment": "Точка"}
    first, second = [note_client.post(locations, json=point).json() for _ in range(2)]
    request = {"file_ids": [], "location_revisions": {first["id"]: 1, second["id"]: 1}}
    for params in ({}, {"location_id": first["id"]}):
        file = note_client.post(PREFIX + "/attachments", params=params, files={"file": ("Кадр.jpg", b"123")}).json()
        request["file_ids"].append(file["id"])
    root = get_config().stored_files_root / "personal-note"
    assert note_client.post(endpoint, json={}).status_code == 422
    assert note_client.post(endpoint, json={**request, "file_ids": request["file_ids"][:1]}).status_code == 409
    assert note_client.post(endpoint, json={**request, "location_revisions": {first["id"]: 1}}).status_code == 409
    update = note_client.put(locations + "/" + second["id"], json={**point, "expected_revision": 1})
    assert update.status_code == 200 and note_client.post(endpoint, json=request).status_code == 409
    assert {item.name for item in root.iterdir()} == set(request["file_ids"])
    assert len(note_client.get(PREFIX).json()["locations"]) == 2
    request["location_revisions"][second["id"]] = 2
    response = note_client.post(endpoint, json=request)
    assert response.status_code == 204 and response.headers["cache-control"] == "no-store"
    assert not list(root.iterdir())
    assert note_client.get(PREFIX).json() == original
    assert note_client.get(file["download_url"]).status_code == 404
    empty = note_client.post(locations, json=point).json()
    assert note_client.post(endpoint, json={"file_ids": [], "location_revisions": {empty["id"]: 1}}).status_code == 204
    assert note_client.get(PREFIX).json() == original


def test_clear_retry_when_one_file_is_busy(note_client, monkeypatch):
    login(note_client)
    place = note_client.post(PREFIX + "/locations", json={"latitude": 1, "longitude": 2}).json()
    endpoint = PREFIX + "/clear-files-and-locations"
    ids = [note_client.post(PREFIX + "/attachments", params={"location_id": place["id"]},
                            files={"file": ("Кадр.jpg", b"123")}).json()["id"] for _ in range(2)]
    root = get_config().stored_files_root / "personal-note"
    unlink = Path.unlink

    def busy(path, **kwargs):
        if path.name == ids[0]:
            raise PermissionError("Файл занят")
        unlink(path, **kwargs)

    request = {"file_ids": ids, "location_revisions": {place["id"]: 1}}
    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", busy)
        assert note_client.post(endpoint, json=request).status_code == 409
    remaining = note_client.get(PREFIX).json()["locations"][0]["attachments"]
    assert [item["id"] for item in remaining] == [ids[0]]
    assert [item.name for item in root.iterdir()] == [ids[0]]
    assert note_client.post(endpoint, json={**request, "file_ids": ids[:1]}).status_code == 204
    assert not list(root.iterdir())
    assert not note_client.get(PREFIX).json()["locations"]


def test_reverse_address_uses_only_point_caches_results_and_limits_requests(monkeypatch):
    from types import SimpleNamespace

    import httpx
    from mlsystem2.training_ui_api import _note_export

    clock = SimpleNamespace(now=0.0)
    clock.monotonic = lambda: clock.now
    clock.sleep = lambda seconds: setattr(clock, "now", clock.now + seconds)
    monkeypatch.setattr(_note_export, "time", clock)
    requests = []

    def geocode(request):
        requests.append((clock.now, request))
        if len(requests) == 1:
            return httpx.Response(200, json={"address": {
                "country": "Россия", "city": "Москва", "state": "Москва", "suburb": "Район",
                "square": "Театральная\nплощадь", "house_number": "1",
            }})
        if len(requests) == 2:
            return httpx.Response(200, json={"display_name": "Берег\r\nреки"})
        if len(requests) == 3:
            return httpx.Response(404)
        raise httpx.ConnectTimeout("Нет связи")

    url = "https://example.test"
    lookup = _note_export._AddressLookup()
    with httpx.Client(transport=httpx.MockTransport(geocode)) as client:
        assert lookup(client, "", 55, 37) == ""
        for _ in range(2):
            assert lookup(client, url, 55.7603, 37.6181) == "Россия, Москва, Театральная площадь, 1"
        assert len(requests) == 1
        request = requests[0][1]
        assert request.url.path == "/reverse" and not request.content
        assert dict(request.url.params) == {
            "lat": "55.7603000", "lon": "37.6181000", "accept-language": "ru", "format": "jsonv2",
            "addressdetails": "1", "zoom": "18", "layer": "address",
        }
        assert lookup(client, url, 55, 38) == "Берег реки"
        for lon in (39, 39, 40, 41):
            assert lookup(client, url, 55, lon) == ""
        assert len(requests) == 4
        assert all(b[0] - a[0] >= 1 for a, b in zip(requests, requests[1:], strict=False))
        assert lookup(client, url, 55, 38) == "Берег реки"


def test_photo_mark_and_export_preserve_originals_and_match_folder_numbers(note_client, monkeypatch):
    from mlsystem2.training_ui_api import _note_export

    def tile(*_):
        data = BytesIO()
        Image.new("RGB", (256, 256), "beige").save(data, "PNG")
        return data.getvalue()

    monkeypatch.setattr(_note_export, "_tile", tile)
    login(note_client)
    files = PREFIX + "/attachments"
    calls = []

    def lookup(_, url, lat, lon):
        calls.append((lat, lon))
        return "Тестовая улица, 4"

    monkeypatch.setattr(_note_export, "_lookup_address", lookup)
    point = {"latitude": 53, "longitude": 32, "comment": "Общий вид\nДеталь"}
    first = note_client.post(PREFIX + "/locations", json=point).json()
    second = note_client.post(PREFIX + "/locations", json={**point, "address": "Причал 5", "comment": "Берег"}).json()
    data = BytesIO()
    exif = Image.Exif()
    exif[274] = 6
    exif[270] = "original"
    Image.new("RGB", (720, 480), "green").save(data, "JPEG", exif=exif)
    for location in [first, second]:
        response = note_client.post(files, params={"location_id": location["id"]},
                                    files={"file": ("Кадр.jpeg", data.getvalue(), "image/jpeg")})
        assert response.status_code == 201
    image_url = files + "/" + response.json()["id"]
    preview = note_client.get(image_url + "/preview")
    assert preview.headers["cache-control"] == "no-store"
    assert Image.open(BytesIO(preview.content)).size == (480, 720)
    thumb = note_client.get(image_url + "/preview?thumbnail=true")
    assert thumb.headers["cache-control"] == "no-store"
    with Image.open(BytesIO(thumb.content)) as image:
        assert image.size == (96, 144) and not image.getexif()
    assert note_client.put(image_url + "/mark", json={"mark": {"x": 0, "y": 1.1}}).status_code == 422
    mark = {"x": .96, "y": .08}
    assert note_client.put(image_url + "/mark", json={"mark": mark}).json()["mark"] == {**mark, "inset_zoom": 2}
    old_sheet = note_client.get(image_url + "/preview?presentation=true").content
    for bad in (0, .99, 24.01, "NaN", "inf"):
        assert note_client.put(image_url + "/mark", json={"mark": {**mark, "inset_zoom": bad}}).status_code == 422
    mark["inset_zoom"] = 6.25
    assert note_client.put(image_url + "/mark", json={"mark": mark}).json()["mark"] == mark
    sheet = note_client.get(image_url + "/preview?presentation=true")
    assert sheet.content != old_sheet
    assert sheet.headers["content-type"] == "image/png"
    assert Image.open(BytesIO(sheet.content)).width > 480
    places = note_client.get(PREFIX).json()["locations"]
    assert next(item for item in places if item["id"] == second["id"])["attachments"][0]["mark"] == mark
    exported = note_client.get(files + "/download?presentation=true")
    assert calls == [(53, 32)]
    assert exported.status_code == 200 and exported.headers["cache-control"] == "no-store"
    with ZipFile(BytesIO(exported.content)) as archive:
        assert set(archive.namelist()) == {"1/1.png", "1/1_1.png", "2/1.png", "2/2_1.png", "Описание.txt"}
        assert archive.read("2/2_1.png") == sheet.content
        blocks = []
        for i, place in enumerate(reversed(places), 1):
            address = "Причал 5" if place["id"] == second["id"] else "Тестовая улица, 4"
            blocks.append(f"{i}:\n{address}\n" + place["comment"])
            scheme = Image.open(BytesIO(archive.read(f"{i}/1.png")))
            assert scheme.size == (1280, 690) and scheme.getpixel((640, 680 // 2)) != (245, 245, 220)
            photo = Image.open(BytesIO(archive.read(f"{i}/{i}_1.png")))
            assert not photo.info and not photo.getexif()
            assert photo.height == 720
            assert (photo.width > 480) == (place["id"] == second["id"])
        assert archive.read("Описание.txt").decode().replace("\r\n", "\n") == "\n\n".join(blocks) + "\n"
    assert note_client.get(image_url + "/download").content == data.getvalue()
    moved = {"x": .65, "y": .7}
    assert note_client.put(image_url + "/mark", json={"mark": moved}).json()["mark"]["inset_zoom"] == 6.25
    assert note_client.put(image_url + "/mark", json={"mark": None}).json()["mark"] is None
    assert note_client.put(image_url + "/mark", json={"mark": moved}).json()["mark"]["inset_zoom"] == 2
    assert note_client.put(image_url + "/mark", json={"mark": None}).json()["mark"] is None

    # Удаление среднего фото смещает номер последнего во всех выгрузках, его идентификатор не меняется.
    photos = [note_client.post(files, params={"location_id": second["id"]},
                               files={"file": ("Кадр.jpeg", data.getvalue())}).json() for _ in range(2)]
    last = photos[1]["download_url"]
    assert 'filename="2_3.jpeg"' in note_client.get(last).headers["content-disposition"]
    assert note_client.delete(files + "/" + photos[0]["id"]).status_code == 204
    result = note_client.get(last)
    assert result.content == data.getvalue() and 'filename="2_2.jpeg"' in result.headers["content-disposition"]
    with ZipFile(BytesIO(note_client.get(files + "/download").content)) as archive:
        assert archive.read("Место 2/2_2.jpeg") == data.getvalue()
        assert "Место 2/2_3.jpeg" not in archive.namelist()
    with ZipFile(BytesIO(note_client.get(files + "/download?presentation=true").content)) as archive:
        assert "2/2_2.png" in archive.namelist() and "2/2_3.png" not in archive.namelist()


def test_zoom_changes_only_detail_and_keeps_marked_feature():
    from mlsystem2.training_ui_api._note_export import _detail
    from mlsystem2.training_ui_api.contracts import PersonalNotePhotoMark

    # Полоса в 40 пикселях от центра видна при 2× и выходит за границу выноски при 8×.
    original = Image.new("RGB", (1000, 800), "white")
    original.paste("red", (535, 350, 545, 450))
    for factor in (1, 2, 8, 24):
        with _detail(original, PersonalNotePhotoMark(x=.5, y=.5, inset_zoom=factor)) as result:
            assert result.size == (1446, 800)
            assert result.getpixel((540, 420)) == (255, 0, 0)
            red = [x for x in range(1010, 1440)
                   if result.getpixel((x, 430))[0] > 230 and result.getpixel((x, 430))[1] < 30]
            if factor <= 2:
                assert abs(len(red) - 10 * factor) <= 2
            else:
                assert not red


def test_export_with_browser_maps_when_server_has_no_connection(note_client, monkeypatch):
    import httpx
    from mlsystem2.training_ui_api import _note_export

    def offline(*_):
        raise httpx.ConnectTimeout("Нет связи")

    monkeypatch.setattr(_note_export, "_tile", offline)
    monkeypatch.setattr(_note_export, "_lookup_address", lambda *_: "")
    login(note_client)
    url = PREFIX + "/attachments/download"
    for comment, address in [("Берег\nОбзор", "Набережная, 4"), ("Участок", "")]:
        place = note_client.post(PREFIX + "/locations", json={
            "latitude": 0, "longitude": 0, "comment": comment, "address": address,
        }).json()
    assert note_client.get(url + "?presentation=true").status_code == 503
    filename = "18-33553792-33554087.png"
    raw = BytesIO()
    Image.new("RGB", (1280, 690), "beige").save(raw, "PNG")
    assert note_client.post(url, files={"maps": ("другая.png", raw.getvalue())}).status_code == 409
    assert note_client.post(url, files={"maps": (filename, b"wrong")}).status_code == 422
    maps = {"maps": (filename, raw.getvalue(), "image/png")}
    with ZipFile(BytesIO(note_client.post(url, files=maps).content)) as archive:
        assert archive.read("Описание.txt").decode() == (
            "1:\r\nНабережная, 4\r\nБерег\r\nОбзор\r\n\r\n2:\r\nАдрес не указан\r\nУчасток\r\n"
        )
        for i in [1, 2]:
            scheme = Image.open(BytesIO(archive.read(f"{i}/1.png")))
            assert scheme.getpixel((0, 0)) == (245, 245, 220)
            assert scheme.getpixel((640, 340)) != (245, 245, 220)
    result = note_client.post(url, params={"location_id": place["id"]}, files=maps)
    assert result.headers["cache-control"] == "no-store"
    with ZipFile(BytesIO(result.content)) as archive:
        assert archive.read("Описание.txt").decode() == "2:\r\nАдрес не указан\r\nУчасток\r\n"
    assert not (get_config().stored_files_root / "personal-note").exists()


def test_export_size_limit_and_heic_preview(tmp_path):
    import pillow_heif
    from mlsystem2.training_ui_api import _note_export

    source = Image.effect_noise((1550, 1750), 85).convert("RGB")
    png = _note_export._png(source)
    assert len(png) <= 2_000_000
    result = Image.open(BytesIO(png))
    assert abs(result.width / result.height - source.width / source.height) < .002
    heic = tmp_path / "без_расширения"
    pillow_heif.from_pillow(Image.new("RGB", (256, 384), "red")).save(str(heic))
    preview = _note_export.photo_preview(heic, "Фото.heic")
    assert Image.open(BytesIO(preview)).size == (256, 384)


def _picture(color="blue") -> bytes:
    stream = BytesIO()
    Image.new("RGB", (18, 12), color).save(stream, "JPEG")
    return stream.getvalue()


def test_info_accepts_place_but_cannot_read_or_edit(note_client):
    url = "/api/v1/info"
    data = {"latitude": 0, "longitude": -180}
    response = note_client.post(url, json=data)
    assert response.status_code == 201
    assert response.headers["cache-control"] == "no-store"
    assert response.json() == {"accepted": True, "submission_id": response.json()["submission_id"], "photo_count": 0}
    assert note_client.get(PREFIX).status_code == 401
    for method in ["GET", "PUT", "DELETE", "PATCH"]:
        assert note_client.request(method, url).status_code in (404, 405)
    login(note_client)
    place, = note_client.get(PREFIX).json()["locations"]
    assert place["address"] == place["comment"] == ""
    assert place["longitude"] == -180 and place["latitude"] == 0
    assert place["id"] != response.json()["submission_id"]


def test_info_keeps_photo_order_marks_and_retries(note_client):
    sid = str(uuid4())
    data = {"latitude": 45.1, "longitude": 11.2, "comment": "Вход", "accuracy_m": 2.5,
            "submission_id": sid, "marks": [None, {"x": .42, "y": .85}]}
    images = [_picture(), _picture("red")]
    files = [("photos", ("файл", img, "application/octet-stream")) for img in images]

    def submit(payload, attachments=files):
        return note_client.post("/api/v1/info", data={"info": json.dumps(payload)}, files=attachments)

    for _ in range(2):
        response = submit(data)
        assert response.status_code == 201
        assert response.json() == {"accepted": True, "submission_id": sid, "photo_count": 2}
    assert submit(dict(data, comment="Выход")).status_code == 409
    assert submit(data, list(reversed(files))).status_code == 409
    login(note_client)
    place, = note_client.get(PREFIX).json()["locations"]
    assert place["latitude"] == 45.1 and place["comment"] == "Вход" and place["accuracy_m"] == 2.5
    first, second = place["attachments"]
    assert first["mark"] is None
    assert second["mark"] == {"x": .42, "y": .85, "inset_zoom": 2}
    for attachment, channel in zip([first, second], [2, 0]):
        downloaded = note_client.get(attachment["download_url"]).content
        with Image.open(BytesIO(downloaded)) as photo:
            assert photo.format == "JPEG" and photo.getpixel((1, 1))[channel] > 240
            assert not photo.getexif()


def test_info_rejects_bad_input_without_partial_files(note_client, tmp_path):
    url = "/api/v1/info"
    data = {"latitude": 0, "longitude": 1}
    for fields in [{"latitude": 90.1}, {"longitude": 181}, {"accuracy_m": -1}, {"comment": "а" * 4097},
                   {"id": str(uuid4())}, {"marks": [{"x": -1, "y": 0}]}, {"marks": [None]}, {"address": "адрес"}]:
        assert note_client.post(url, json=dict(data, **fields)).status_code == 422
    files = [("photos", ("a.jpg", _picture())), ("photos", ("b.jpg", b"error"))]
    assert note_client.post(url, data={"info": json.dumps(data)}, files=files).status_code == 422
    assert not list((tmp_path / "stored" / "personal-note").glob("*"))
    login(note_client)
    assert note_client.get(PREFIX).json()["locations"] == []


def test_info_limits_size_and_request_rate(note_client, monkeypatch):
    from mlsystem2.training_ui_api._routes import info

    url = "/api/v1/info"
    assert note_client.post(url, json={"comment": "x" * 33000}).status_code == 413
    monkeypatch.setattr(info, "MAX_BYTES", 128)
    assert note_client.post(url, files={"photos": ("a.jpg", _picture())}).status_code == 413
    for _ in range(30):
        assert note_client.post(url, json={}).status_code == 422
    assert note_client.post(url, json={}).status_code == 429


def test_info_strips_metadata_except_position_and_turns_pixels(note_client):
    from PIL import ExifTags
    from PIL.TiffImagePlugin import IFDRational

    gps = ExifTags.IFD.GPSInfo
    coords = {1: "N", 2: tuple(map(IFDRational, (51, 12, 0))), 3: "W", 4: tuple(map(IFDRational, (1, 0, 0)))}
    exif = Image.Exif()
    exif[271], exif[272], exif[306], exif[274] = "Марка", "Телефон", "2026:12:31 12:00:00", 6
    exif[gps] = {**coords, 29: "2026:12:31", 17: IFDRational(160)}
    stream = BytesIO()
    Image.new("RGB", (240, 160), "red").save(stream, "JPEG", exif=exif, comment=b"private")
    data = {"latitude": 51, "longitude": 12, "marks": [{"x": 1, "y": 0}]}
    response = note_client.post("/api/v1/info", data={"info": json.dumps(data)},
                                files={"photos": ("снимок.jpg", stream.getvalue())})
    assert response.status_code == 201
    login(note_client)
    attachment, = note_client.get(PREFIX).json()["locations"][0]["attachments"]
    assert attachment["mark"] == {"x": 1, "y": 0, "inset_zoom": 2}
    assert attachment["original_name"] == "Фото-01.jpg"
    with Image.open(BytesIO(note_client.get(attachment["download_url"]).content)) as photo:
        assert photo.format == "JPEG" and photo.size == (160, 240)
        assert set(photo.getexif()) == {gps}
        assert photo.getexif().get_ifd(gps) == coords
        assert "comment" not in photo.info
