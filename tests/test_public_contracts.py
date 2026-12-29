from __future__ import annotations

import importlib
from pathlib import Path


def test_analysis_contract(monkeypatch):
    from mlsystem2.training_ui_api.api import get_openapi_schema
    from mlsystem2.training_ui_api.contracts import (
        AnalysisCategory, AnalysisObject, AnalysisPlace, AnalysisRequest, AnalysisResult,
    )

    assert set(AnalysisCategory) == {"school", "kindergarten", "playground", "police", "temple"}
    assert set(AnalysisRequest.model_fields) == {"west", "south", "east", "north", "radii"}
    assert set(AnalysisResult.model_fields) == {"data_date", "objects", "zones", "zoom_in"}
    assert set(AnalysisObject.model_fields) == {"id", "category", "geometry", "name", "position", "enclosure"}
    assert set(AnalysisPlace.model_fields) == {"name", "district", "position"}
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_URL", "sqlite:///:memory:")
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_SCHEMA", "")
    paths = get_openapi_schema()["paths"]
    assert "post" in paths["/api/v1/analysis/zones"]
    assert "get" in paths["/api/v1/analysis/places"]


def test_personal_note_contract(monkeypatch):
    from mlsystem2.training_ui_api.api import get_openapi_schema
    from mlsystem2.training_ui_api.contracts import (
        PersonalNoteAttachment, PersonalNoteClearRequest, PersonalNoteInfo, PersonalNoteLocation,
        PersonalNoteLocationUpdate, PersonalNotePhotoMark, PersonalNotePoint, PersonalNoteUpdate,
    )

    assert set(PersonalNoteInfo.model_fields) == {"content", "revision", "attachments", "locations"}
    assert set(PersonalNotePoint.model_fields) == {"latitude", "longitude"}
    assert set(PersonalNoteClearRequest.model_fields) == {"file_ids", "location_revisions"}
    point = set(PersonalNotePoint.model_fields) | {"accuracy_m", "address", "comment"}
    assert set(PersonalNoteLocationUpdate.model_fields) == point | {"expected_revision"}
    assert set(PersonalNoteLocation.model_fields) == point | {"id", "revision", "created_at", "attachments"}
    assert set(PersonalNoteUpdate.model_fields) == {"content", "expected_revision"}
    assert set(PersonalNoteAttachment.model_fields) == {"id", "original_name", "size_bytes", "download_url", "mark"}
    assert set(PersonalNotePhotoMark.model_fields) == {"x", "y", "inset_zoom"}
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_URL", "sqlite:///:memory:")
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_SCHEMA", "")
    paths = get_openapi_schema()["paths"]
    assert {"get", "put"} <= paths["/api/v1/personal-note"].keys()
    assert "post" in paths["/api/v1/personal-note/address"]
    assert "post" in paths["/api/v1/personal-note/clear-files-and-locations"]
    assert "post" in paths["/api/v1/personal-note/locations"]
    assert {"put", "delete"} <= paths["/api/v1/personal-note/locations/{location_id}"].keys()
    assert "multipart/form-data" in paths["/api/v1/personal-note/attachments"]["post"]["requestBody"]["content"]
    assert "get" in paths["/api/v1/personal-note/attachments/{file_id}/download"]
    assert "get" in paths["/api/v1/personal-note/attachments/{file_id}/preview"]
    assert "put" in paths["/api/v1/personal-note/attachments/{file_id}/mark"]
    archive = paths["/api/v1/personal-note/attachments/download"]["get"]
    for action in (archive, paths["/api/v1/personal-note/attachments"]["post"]):
        assert any(p["name"] == "location_id" for p in action["parameters"])
    assert "application/zip" in archive["responses"]["200"]["content"]
    assert any(p["name"] == "presentation" for p in archive["parameters"])
    assert "delete" in paths["/api/v1/personal-note/attachments/{file_id}"]


def test_test_region_editor_contract(monkeypatch):
    from mlsystem2.training_ui_api.api import get_openapi_schema
    from mlsystem2.training_ui_api.contracts import AnnotationVersionDraft, DatasetEditorSceneInfo, DatasetEditorSceneDetail, TestSampleDetail

    assert DatasetEditorSceneInfo.model_fields["test_source"].default is False
    assert DatasetEditorSceneInfo.model_fields["annotation_version_revision"].default is None
    assert DatasetEditorSceneDetail.model_fields["raster_grid"].default is None
    assert AnnotationVersionDraft.model_fields["selected_revision"].default is None
    assert TestSampleDetail.model_fields["has_region_sources"].default is False
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_URL", "sqlite:///:memory:")
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_SCHEMA", "")
    paths = get_openapi_schema()["paths"]
    scene_path = "/api/v1/test-samples/{sample_id}/editor/scenes"
    assert any(p["name"] == "include_class_sources" for p in paths[scene_path]["get"]["parameters"])
    assert (scene_path + "/{name}/versions/{version_id}") in paths


def test_annotation_version_exposes_last_published_change_date():
    from datetime import datetime
    from mlsystem2.training_ui_api.contracts import AnnotationVersionInfo

    field = AnnotationVersionInfo.model_fields["updated_at"]
    assert field.annotation is datetime
    assert field.is_required()
    assert AnnotationVersionInfo.model_fields["created_at"].annotation is datetime


def test_polygon_history_contract(monkeypatch):
    from mlsystem2.training_ui_api.api import get_openapi_schema
    from mlsystem2.training_ui_api.contracts import AnnotationFeatureHistory, AnnotationFeatureHistoryEntry

    assert set(AnnotationFeatureHistory.model_fields) == {"version_id", "feature_id", "entries"}
    assert set(AnnotationFeatureHistoryEntry.model_fields) == {"id", "action", "username", "published_at", "commit", "feature", "crs"}
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_URL", "sqlite:///:memory:")
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_SCHEMA", "")
    path = "/api/v1/dataset-editor/datasets/{dataset_key}/scenes/{annotation_name}/polygon-history"
    assert get_openapi_schema()["paths"][path]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["$ref"].endswith("/AnnotationFeatureHistory")


EXPECTED_API = {
    "settings.api": ["load_settings", "get_settings", "get_settings_path"],
    "dataset_preparing.api": [
        "prepare_dataset",
        "resolve_scene_images",
        "footprint_name_for_annotation",
        "is_per_image_footprint_name",
        "per_image_annotation_name",
        "per_image_annotation_files",
        "per_image_footprint_name",
        "resolve_per_image_annotations",
        "load_dataset_manifest",
        "annotation_regions",
    ],
    "tile_preparation.api": ["create_tile_dataloader"],
    "models.api": ["list_supported_models", "create_model", "compatible_training_pipelines", "initialize_model", "load_checkpoint", "save_checkpoint"],
    "metrics.api": ["compute_object_f1", "compute_pixel_f1", "summarize_epoch_metrics"],
    "train.api": ["train_model"],
    "mlflow_adapter.api": [
        "list_experiments",
        "create_experiment",
        "get_best_training_checkpoint",
        "get_usable_training_checkpoint",
        "get_finished_run_artifact",
        "get_training_epoch_progress",
        "download_run_artifact",
        "start_run",
        "log_dataset_preparation",
        "log_dataset_artifacts",
        "log_tile_preparation",
        "log_run_config",
        "log_training_epoch",
        "log_training_metrics",
        "log_metric_descriptions",
        "log_training_artifacts",
        "log_timing_report",
        "log_pipeline_report",
        "end_run",
        "mark_run_killed",
    ],
    "train_pipeline.api": ["run_train_pipeline"],
    "inference.api": ["run_inference", "create_object_scene", "separate_objects", "object_window_origins", "object_separation_config"],
    "inference_pipeline.api": ["run_inference_pipeline"],
    "training_ui_api.api": ["create_app", "get_openapi_schema", "main", "worker_main", "infer_native_tile", "create_training_package_evaluator"],
}


def test_public_api_all_is_exact() -> None:
    for module_name, expected in EXPECTED_API.items():
        module = importlib.import_module(f"mlsystem2.{module_name}")
        assert list(module.__all__) == expected


def test_annotation_version_contracts(monkeypatch) -> None:
    from mlsystem2.training_ui_api.api import get_openapi_schema
    from mlsystem2.training_ui_api.contracts import AnnotationVersionDraft, DatasetEditorSaveDraftRequest, DatasetEditorSceneInfo

    assert set(AnnotationVersionDraft.model_fields) == {"catalog_revision", "selected_id", "selected_revision", "edits", "replacements"}
    assert "annotation_versions" in DatasetEditorSaveDraftRequest.model_fields
    assert {"image_id", "annotation_version_id", "annotation_version_name", "annotation_version_count"} <= set(DatasetEditorSceneInfo.model_fields)
    path = "/api/v1/dataset-editor/datasets/{dataset_key}/scenes/{annotation_name}/versions/{version_id}"
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_URL", "sqlite:///:memory:")
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_SCHEMA", "")
    assert get_openapi_schema()["paths"][path]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["$ref"].endswith("/AnnotationVersionDetail")


def test_usage_config_contract(monkeypatch) -> None:
    from mlsystem2.training_ui_api.api import get_openapi_schema
    from mlsystem2.training_ui_api.contracts import UsageConfig

    assert set(UsageConfig.model_fields) == {"metrica_counter_id", "metrica_user_id"}
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_URL", "sqlite:///:memory:")
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_SCHEMA", "")
    schema = get_openapi_schema()
    assert "get" in schema["paths"]["/api/v1/usage/config"]
    assert "/api/v1/usage/report" not in schema["paths"]


def test_inference_template_imagery_and_class_contract(monkeypatch) -> None:
    from mlsystem2.training_ui_api.api import get_openapi_schema
    from mlsystem2.training_ui_api.contracts import InferenceTemplate, InferenceTemplateCreate

    assert set(InferenceTemplateCreate.model_fields) == {"display_name", "description"}
    assert {"display_name", "description", "class_keys"} <= InferenceTemplate.model_fields.keys()
    assert not {"architecture", "dataset_key", "dataset_name"} & InferenceTemplate.model_fields.keys()
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_URL", "sqlite:///:memory:")
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_SCHEMA", "")
    schema = get_openapi_schema()
    assert "/api/v1/inference-templates/{architecture}" not in schema["paths"]
    assert "put" in schema["paths"]["/api/v1/dataset-classes/{class_key}/inference-template"]
    assert "/api/v1/inference-templates/roots/{imagery_type}" not in schema["paths"]
    assert schema["components"]["schemas"]["ImageryType"]["enum"] == ["kanopus", "ortho"]


def test_training_result_metadata_contract(monkeypatch) -> None:
    from mlsystem2.training_ui_api.api import get_openapi_schema
    from mlsystem2.training_ui_api.contracts import TrainingResultInfo, TrainingResultCommentUpdate, TrainingResultArchiveRequest

    assert TrainingResultInfo.model_fields["comment"].default == ""
    assert TrainingResultInfo.model_fields["dataset_number"].default is None
    assert TrainingResultInfo.model_fields["runtime_minutes"].default is None
    assert TrainingResultCommentUpdate.model_fields["expected_comment"].is_required()
    assert TrainingResultArchiveRequest.model_fields["confirmed"].is_required()
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_URL", "sqlite:///:memory:")
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_SCHEMA", "")
    paths = get_openapi_schema()["paths"]
    runtime = get_openapi_schema()["components"]["schemas"]["TrainingResultInfo"]["properties"]["runtime_minutes"]
    assert {"type": "integer", "minimum": 0} in runtime["anyOf"]
    assert {"type": "null"} in runtime["anyOf"]
    assert {"get", "put"} <= paths["/api/v1/results/training/{result_id}/comment"].keys()
    assert "post" in paths["/api/v1/results/training/{result_id}/archive"]
    assert not any("restore" in path and "training" in path for path in paths)


def test_training_result_author_contract(monkeypatch) -> None:
    from mlsystem2.training_ui_api.api import get_openapi_schema
    from mlsystem2.training_ui_api.contracts import JobSummary, JobDetail, TrainingResultInfo

    assert TrainingResultInfo.model_fields["started_by"].default is None
    assert JobSummary.model_fields["started_by"].default is None
    assert JobDetail.model_fields["started_by"].default is None
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_URL", "sqlite:///:memory:")
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_SCHEMA", "")
    schema = get_openapi_schema()["components"]["schemas"]
    assert schema["TrainingResultInfo"]["properties"]["started_by"]["anyOf"] == [
        {"type": "string"}, {"type": "null"},
    ]
    assert "started_by" not in schema["TrainingJobCreate"]["properties"]
    assert "started_by" not in schema["TrainingContinuationCreate"]["properties"]


def test_completed_training_continuation_contract(monkeypatch) -> None:
    from mlsystem2.training_ui_api.api import get_openapi_schema
    from mlsystem2.training_ui_api.contracts import TrainingContinuationCreate, TrainingResultInfo

    assert set(TrainingContinuationCreate.model_fields) == {
        "additional_epochs", "additional_time_sec", "early_stopping_patience", "checkpoint", "request_id",
        "run_inference_after_training", "secondary_priority", "dataset_source", "dataset_key", "test_sample_id", "pipeline_variant", "normalization_policy", "test_sample_training_mode",
    }
    assert {"can_continue_training", "continued_from_result_id", "continued_from_checkpoint"} <= TrainingResultInfo.model_fields.keys()
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_URL", "sqlite:///:memory:")
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_SCHEMA", "")
    schema = get_openapi_schema()
    path = schema["paths"]["/api/v1/results/training/{result_id}/continue"]
    assert {"get", "post"} <= path.keys()
    properties = schema["components"]["schemas"]["TrainingContinuationCreate"]["properties"]
    assert properties["checkpoint"]["enum"] == ["best", "last"]
    assert properties["dataset_source"]["enum"] == ["original", "current", "dataset", "test_sample"]
    assert properties["dataset_source"]["default"] == "original"
    assert "continued_from_dataset_source" in TrainingResultInfo.model_fields
    assert {"continued_from_data_name", "training_test_sample_names"} <= TrainingResultInfo.model_fields.keys()
    assert "class_key" in schema["components"]["schemas"]["TrainingContinuationOptions"]["properties"]
    assert "pipeline_variants" in schema["components"]["schemas"]["TrainingContinuationOptions"]["properties"]
    assert "post" in schema["paths"]["/api/v1/results/training/{result_id}/continue/normalization"]
    assert Path("frontend/public/news/training-continuation-class-data.svg").is_file()
    assert Path("frontend/public/news/training-continuation-dataset-source.svg").is_file()
    assert properties["additional_epochs"]["exclusiveMinimum"] == 0
    assert properties["request_id"]["format"] == "uuid"


def test_test_markup_creation_queue_contract(monkeypatch) -> None:
    from mlsystem2.training_ui_api.api import get_openapi_schema
    from mlsystem2.training_ui_api.contracts import TestSampleBatchCreate, TestSampleCreationSettings

    assert TestSampleBatchCreate.model_json_schema()["properties"]["items"]["maxItems"] == 1
    assert set(TestSampleCreationSettings.model_fields) == {
        "tile_size", "min_image_count", "image_count", "min_object_count",
        "use_optimization", "exclude_boundary_objects", "min_object_area_m2",
    }
    sizes = [512, 768, 1024, 1536, 2048, 2560, 3072, 3584, *range(4096, 8193, 512)]
    for contract in (TestSampleBatchCreate, TestSampleCreationSettings):
        assert contract.model_json_schema()["properties"]["tile_size"]["enum"] == sizes
        assert contract.model_json_schema()["properties"]["tile_size"]["default"] == 1536
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_URL", "sqlite:///:memory:")
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_SCHEMA", "")
    schema = get_openapi_schema()
    paths = schema["paths"]
    imagery_type = schema["components"]["schemas"]["TestSampleBatchDatasetOption"]["properties"]["imagery_type"]
    assert imagery_type["anyOf"] == [{"$ref": "#/components/schemas/ImageryType"}, {"type": "null"}]
    for name in ("TestSampleCreationSettings", "TestSampleBatchItemCreate", "TestSampleCreate"):
        area = schema["components"]["schemas"][name]["properties"]["min_object_area_m2"]
        assert area["minimum"] == 0 and area["default"] == 0
    assert {"get", "post"} <= paths["/api/v1/test-sample-batches"].keys()
    settings = paths["/api/v1/test-sample-batches/options/{dataset_key}/settings"]["put"]
    assert settings["requestBody"]["content"]["application/json"]["schema"]["$ref"].endswith("/TestSampleCreationSettings")
    assert "delete" in paths["/api/v1/test-sample-batches/{batch_id}"]
    move = paths["/api/v1/test-sample-batches/{batch_id}/move"]["post"]
    assert move["requestBody"]["content"]["application/json"]["schema"]["$ref"].endswith("/TestSampleBatchMove")


def test_test_markup_fast_catalog_contract(monkeypatch) -> None:
    from mlsystem2.training_ui_api.api import get_openapi_schema
    from mlsystem2.training_ui_api.contracts import TestSampleCard, TestSampleSummary, TestSampleClassIndexItem

    assert set(TestSampleCard.model_fields) == set(TestSampleSummary.model_fields) - {"pseudo_markup"}
    assert set(TestSampleClassIndexItem.model_fields) == {"key", "name", "sample_count", "has_primary"}
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_URL", "sqlite:///:memory:")
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_SCHEMA", "")
    paths = get_openapi_schema()["paths"]
    assert {p["name"] for p in paths["/api/v1/test-samples/classes"]["get"]["parameters"]} == {"include_empty"}
    assert {p["name"] for p in paths["/api/v1/test-samples/cards"]["get"]["parameters"]} == {"class_key"}
    assert "204" in paths["/api/v1/test-samples/classes/{class_key}/reconcile"]["post"]["responses"]
    assert {p["name"] for p in paths["/api/v1/test-sample-batches/options"]["get"]["parameters"]} == {"class_key", "include_empty"}
    assert "post" in paths["/api/v1/test-sample-batches/{batch_id}/cancel"]


def test_manual_test_markup_reuses_editor_contracts(monkeypatch) -> None:
    from mlsystem2.training_ui_api.api import get_openapi_schema
    from mlsystem2.training_ui_api.contracts import TestSampleCreate, TestSampleCard, TestSampleTileInfo

    assert TestSampleCreate.model_fields["creation_mode"].default == "automatic"
    for dto, field in ((TestSampleCard, "image_count"), (TestSampleCard, "actual_object_count"), (TestSampleTileInfo, "object_count")):
        assert dto.model_json_schema()["properties"][field]["minimum"] == 0
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_URL", "sqlite:///:memory:")
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_SCHEMA", "")
    paths = get_openapi_schema()["paths"]
    prefix = "/api/v1/test-samples/{sample_id}/editor"
    for suffix in ("", "/scenes", "/scenes/{name}", "/rasters", "/rasters/{name}"):
        assert "get" in paths[prefix + suffix]
    assert "put" in paths[prefix + "/drafts/{name}"]
    assert "post" in paths[prefix + "/drafts/publish"]
    upload = paths[prefix + "/import-archive"]["post"]
    assert "multipart/form-data" in upload["requestBody"]["content"]
    assert upload["responses"]["200"]["content"]["application/json"]["schema"]["$ref"].endswith("/DatasetEditorMutationResult")
    assert "post" in paths["/api/v1/results/training/{result_id}/test-f1"]
    diagram = Path("frontend/public/news/manual-test-markup-editor.svg").read_text(encoding="utf-8")
    assert "<title" in diagram and "пересчёт F1" in diagram


def test_dataset_editor_import_contract(monkeypatch) -> None:
    from mlsystem2.training_ui_api.api import get_openapi_schema
    from mlsystem2.training_ui_api.contracts import DatasetEditorImportRequest, DatasetEditorImportSceneRequest

    assert set(DatasetEditorImportRequest.model_fields) == {"scenes", "clip_to_footprint"}
    assert DatasetEditorImportRequest(scenes=[{"annotation_name": "image.geojson", "geojson": {}}]).clip_to_footprint is False
    assert set(DatasetEditorImportSceneRequest.model_fields) == {"annotation_name", "geojson"}
    assert DatasetEditorImportRequest.model_json_schema()["properties"]["scenes"]["maxItems"] == 100
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_URL", "sqlite:///:memory:")
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_SCHEMA", "")
    schema = get_openapi_schema()
    endpoint = schema["paths"]["/api/v1/dataset-editor/datasets/{dataset_key}/drafts/import"]["post"]
    assert endpoint["requestBody"]["content"]["application/json"]["schema"]["$ref"].endswith("/DatasetEditorImportRequest")
    assert endpoint["responses"]["200"]["content"]["application/json"]["schema"]["$ref"].endswith("/DatasetEditorSceneListResponse")
    assert endpoint["responses"]["400"]["content"]["application/json"]["schema"]["properties"]["code"]["enum"] == ["annotation_outside_footprint"]


def test_test_sample_annotation_merge_contract(monkeypatch) -> None:
    from mlsystem2.training_ui_api.api import get_openapi_schema
    from mlsystem2.training_ui_api.contracts import TestSampleAnnotationsMerge, TestSampleTileMerge

    assert set(TestSampleAnnotationsMerge.model_fields) == {"expected_revision", "name", "tiles"}
    assert set(TestSampleTileMerge.model_fields) == {"tile_index", "groups"}
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_URL", "sqlite:///:memory:")
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_SCHEMA", "")
    schema = get_openapi_schema()
    assert "post" in schema["paths"]["/api/v1/test-samples/{sample_id}/merge-annotations"]
    assert "content_revision" in schema["components"]["schemas"]["TestSampleDetail"]["properties"]


def test_next_gen2_uses_existing_public_contracts() -> None:
    from mlsystem2.settings.contracts import TrainSettings
    from mlsystem2.tile_preparation.contracts import TileDataloaderRequest, TileSplitRequest
    from mlsystem2.train.contracts import TrainConfig
    from mlsystem2.training_ui_api.contracts import ConfigSchema, JobDetail, JobSummary, TrainingResultInfo

    for dto in (TrainSettings, TrainConfig, TileDataloaderRequest, JobDetail, JobSummary, TrainingResultInfo):
        assert dto.model_json_schema()["properties"]["pipeline_variant"]["enum"] == [
            "legacy", "next_gen", "next_gen2", "next_gen3", "next_gen4", "next_gen4_global_norm", "next_gen4_augmentation_v3", "next_gen4_augmentation_v4", "next_gen4_consistency_v1", "next_gen4_consistency_v2", "next_gen4_consistency_v3", "next_gen4_consistency_v4", "next_gen4_consistency_v5", "next_gen4_consistency_v6", "next_gen4_consistency_v7", "object_f1", "object_f1_v2",
        ]
    assert TileSplitRequest.model_json_schema()["properties"]["strategy"]["enum"] == [
        "window_random", "scene_fold", "scene_groups",
    ]
    assert ConfigSchema(fields=[]).pipeline_defaults == {}
    assert ConfigSchema(fields=[]).pipeline_descriptions == {}
    assert TileSplitRequest.model_json_schema()["properties"]["test_fraction"]["default"] == 0.0
    assert TileDataloaderRequest.model_json_schema()["properties"]["mode"]["enum"] == ["train", "val", "test"]
    assert TrainConfig.model_fields["class_weights"].default_factory() == []


def test_adaptive_sampling_public_contracts() -> None:
    from mlsystem2.tile_preparation.contracts import AdaptiveSamplingController, SamplingFeedback
    from mlsystem2.train.contracts import EpochMetrics

    assert set(SamplingFeedback.model_fields) == {
        "empty_tiles", "false_positive_tiles", "empty_pixels", "false_positive_pixels",
        "positive_pixels", "true_positive_pixels",
    }
    assert {"set_epoch", "observe_train", "update_feedback", "snapshot"} <= set(vars(AdaptiveSamplingController))
    assert EpochMetrics.model_fields["adaptive_sampling"].default_factory() == {}
    assert EpochMetrics.model_fields["val_dense_window_metrics"].default_factory() == {}
    from mlsystem2.train.contracts import TrainRequest
    assert TrainRequest.model_fields["dense_train_loader"].default is None


def test_pseudo_markup_view_contract(monkeypatch) -> None:
    from mlsystem2.training_ui_api.api import get_openapi_schema
    from mlsystem2.training_ui_api.contracts import PseudoMarkupSceneInfo, PseudoMarkupViewInfo

    assert set(PseudoMarkupSceneInfo.model_fields) == {"id", "name", "raster_url", "footprint_url", "bounds", "has_alpha", "has_nir", "nodata"}
    assert set(PseudoMarkupViewInfo.model_fields) == {
        "id", "training_result_id", "checkpoint_epoch", "checkpoint_kind", "model_name", "source_dataset_name", "training_dataset_name", "created_at",
        "geojson_url", "object_count", "expected_image_count", "scenes", "warnings", "class_name",
    }
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_URL", "sqlite:///:memory:")
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_SCHEMA", "")
    paths = get_openapi_schema()["paths"]
    assert set(paths["/api/v1/results/pseudo-markup/{result_id}/view"]) == {"get"}
    assert set(paths["/api/v1/results/pseudo-markup/{result_id}/raster/{scene_id}"]) == {"get"}
    assert set(paths["/api/v1/results/pseudo-markup/{result_id}/footprint/{scene_id}"]) == {"get"}
    raster_parameters = paths["/api/v1/results/pseudo-markup/{result_id}/raster/{scene_id}"]["get"]["parameters"]
    assert any(item["name"] == "v" and item["in"] == "query" and item["required"] is False for item in raster_parameters)


def test_pseudo_markup_comparison_contract(monkeypatch) -> None:
    from mlsystem2.training_ui_api.api import get_openapi_schema
    from mlsystem2.training_ui_api.contracts import (
        PseudoMarkupComparisonRequest, PseudoMarkupPixelComparison,
        PseudoMarkupComparisonCounts, PseudoMarkupComparisonLayers,
        PseudoMarkupComparisonViewport,
    )

    assert set(PseudoMarkupComparisonRequest.model_fields) == {"result_ids", "scene_revisions", "scene_id", "viewport"}
    assert set(PseudoMarkupComparisonViewport.model_fields) == {"bounds", "width", "height"}
    assert set(PseudoMarkupPixelComparison.model_fields) == {"intersection", "only_first", "only_second"}
    assert set(PseudoMarkupComparisonCounts.model_fields) == {"result_ids", "scenes", "total", "warnings"}
    assert set(PseudoMarkupComparisonLayers.model_fields) == {"scene_id", "available_result_ids", "geojson", "counts"}
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_URL", "sqlite:///:memory:")
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_SCHEMA", "")
    paths = get_openapi_schema()["paths"]
    assert set(paths["/api/v1/results/pseudo-markup/compare/counts"]) == {"post"}
    assert set(paths["/api/v1/results/pseudo-markup/compare/{scene_id}/layers"]) == {"post"}


def test_training_test_f1_view_contract(monkeypatch) -> None:
    from mlsystem2.training_ui_api.api import get_openapi_schema
    from mlsystem2.training_ui_api.contracts import TestF1ViewInfo, TestF1SceneInfo, TestF1ScoreInfo, PseudoMarkupSceneInfo

    assert set(TestF1ScoreInfo.model_fields) == {
        "precision", "recall", "f1", "true_positive", "false_positive", "false_negative",
    }
    assert set(TestF1SceneInfo.model_fields) == set(PseudoMarkupSceneInfo.model_fields) | {
        "layers_url", "raster_available", "object_layers_available", "sample_name", "sample_revision", "target_class_id",
        "class_schema", "pixel", "objects", "metrics",
    }
    assert set(TestF1ViewInfo.model_fields) == {
        "training_result_id", "model_name", "training_dataset_name", "status", "metric", "scenes", "warnings",
    }
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_URL", "sqlite:///:memory:")
    monkeypatch.setenv("MLSYSTEM2_TRAINING_UI_DATABASE_SCHEMA", "")
    paths = get_openapi_schema()["paths"]
    prefix = "/api/v1/results/training/{result_id}/test-f1"
    assert set(paths[f"{prefix}/view"]) == {"get", "post"}
    for suffix in ("raster", "footprint", "layers"):
        assert set(paths[f"{prefix}/{suffix}/{{scene_id}}"] ) == {"get"}
    download = paths[f"{prefix}/download"]["get"]
    assert {"application/geo+json", "application/zip"}.issubset(download["responses"]["200"]["content"])
    assert any(item["name"] == "annotation_layout" and item["schema"]["enum"] == ["per_image", "single"]
               for item in download["parameters"])
    assert any(item["name"] == "job" and not item["required"] for item in download["parameters"])
    parameters = paths[f"{prefix}/layers/{{scene_id}}"]["get"]["parameters"]
    assert any(item["name"] == "class_id" and not item["required"] for item in parameters)
    assert any(item["name"] == "metric" and item["schema"]["enum"] == ["pixel", "objects"] for item in parameters)


def test_object_f1_matching_contract() -> None:
    from mlsystem2.metrics.contracts import ObjectF1Result

    assert set(ObjectF1Result.model_fields) == {
        "precision", "recall", "f1", "true_positive", "false_positive", "false_negative", "matched_pairs",
    }
