"""Shared public contracts for the training UI API."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class TrainingUIAPIError(RuntimeError):
    """Ошибка сервиса training UI API."""


class TemplateSource(StrEnum):
    HPO_BEST = "hpo_best"
    ANALOGY = "analogy"
    MANUAL = "manual"


class JobType(StrEnum):
    TRAINING = "training"
    INFERENCE = "inference"


class JobSource(StrEnum):
    MANUAL = "manual"
    AUTOMATION = "automation"


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ResultStatus(StrEnum):
    RUNNING = "running"
    OK = "ok"
    ERROR = "error"
    CANCELLED = "cancelled"


class StoredFileKind(StrEnum):
    SCENES_TXT = "scenes_txt"
    ANNOTATION_GEOJSON = "annotation_geojson"
    PSEUDO_MARKUP_GEOJSON = "pseudo_markup_geojson"
    PSEUDOLABEL_GEOJSON = "pseudolabel_geojson"


class RuntimeProgress(BaseModel):
    model_config = ConfigDict(extra="forbid")

    current: int | None = None
    total: int | None = None
    elapsed_minutes: int | None = None


class StoredFileInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: UUID
    kind: StoredFileKind
    original_name: str
    size_bytes: int
    object_count: int | None = None
    created_at: datetime
    download_url: str


class PersonalNotePhotoMark(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    inset_zoom: float = Field(default=2, ge=1, le=24)


class PersonalNoteAttachment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: UUID
    original_name: str
    size_bytes: int
    download_url: str
    mark: PersonalNotePhotoMark | None


class PersonalNotePoint(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)


class PersonalNoteLocationUpdate(PersonalNotePoint):
    accuracy_m: float | None = Field(default=None, ge=0)
    address: str = ""
    comment: str = ""
    expected_revision: int = Field(default=0, ge=0)


class PersonalNoteClearRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file_ids: set[UUID]
    location_revisions: dict[UUID, int]


class PersonalNoteLocation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: UUID
    revision: int
    created_at: datetime
    latitude: float
    longitude: float
    accuracy_m: float | None
    address: str
    comment: str
    attachments: list[PersonalNoteAttachment]


class PersonalNoteInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: str
    revision: int
    attachments: list[PersonalNoteAttachment]
    locations: list[PersonalNoteLocation]


class PersonalNoteUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: str
    expected_revision: int = Field(ge=0)


class AnalysisCategory(StrEnum):
    SCHOOL = "school"
    KINDERGARTEN = "kindergarten"
    PLAYGROUND = "playground"
    POLICE = "police"
    TEMPLE = "temple"


class AnalysisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    west: float = Field(ge=-180, le=180)
    south: float = Field(ge=-90, le=90)
    east: float = Field(ge=-180, le=180)
    north: float = Field(ge=-90, le=90)
    radii: dict[AnalysisCategory, Annotated[int, Field(ge=1, le=5000, strict=True)]]


class AnalysisObject(BaseModel):
    id: str
    category: AnalysisCategory
    name: str
    position: tuple[float, float]
    geometry: dict[str, Any]
    enclosure: dict[str, Any] | None = None


class AnalysisResult(BaseModel):
    data_date: str
    zoom_in: bool
    objects: list[AnalysisObject]
    zones: dict[AnalysisCategory, dict[str, Any]] = Field(default_factory=dict)


class AnalysisPlace(BaseModel):
    name: str
    district: str
    position: tuple[float, float]


class ConfigField(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str
    label: str
    value_type: str
    tooltip: str
    required: bool = True
    options: list[str] | None = None
    min_value: float | None = None
    max_value: float | None = None
    recommended_range: str | None = None


class ConfigSchema(BaseModel):
    pipeline_descriptions: dict[str, str] = Field(default_factory=dict)
    model_config = ConfigDict(extra="forbid")

    fields: list[ConfigField]
    pipeline_defaults: dict[str, dict[str, Any]] = Field(default_factory=dict)


JsonDict = dict[str, Any]


__all__ = [
    "AnalysisCategory",
    "AnalysisObject",
    "AnalysisPlace",
    "AnalysisRequest",
    "AnalysisResult",
    "ConfigField",
    "ConfigSchema",
    "JobSource",
    "JobStatus",
    "JobType",
    "JsonDict",
    "PersonalNoteAttachment",
    "PersonalNoteClearRequest",
    "PersonalNoteInfo",
    "PersonalNoteLocation",
    "PersonalNoteLocationUpdate",
    "PersonalNotePhotoMark",
    "PersonalNotePoint",
    "PersonalNoteUpdate",
    "ResultStatus",
    "RuntimeProgress",
    "StoredFileInfo",
    "StoredFileKind",
    "TemplateSource",
    "TrainingUIAPIError",
]
