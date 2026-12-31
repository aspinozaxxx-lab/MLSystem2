"""FastAPI application factory for the training UI API."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Iterator
from contextlib import asynccontextmanager, contextmanager, suppress

from fastapi import FastAPI, Request, status
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from ._auth import current_principal, require_pseudolabel_user, require_user
from ._config import get_config
from ._database import Base, configure_schema, create_session_factory, session_scope
from ._dataset_catalog import synchronize_dataset_catalog
from ._markup_export import cleanup_expired_markup_exports
from ._routes.analysis import register_analysis_routes
from ._routes.auth import register_auth_routes
from ._routes.automation import register_automation_routes
from ._routes.catalog import register_catalog_routes
from ._routes.common import RouteContext
from ._routes.dataset_editor import register_dataset_editor_routes
from ._routes.export import register_export_routes
from ._routes.files import register_file_routes
from ._routes.frontend import register_frontend_routes
from ._routes.jobs import register_job_routes
from ._routes.info import register_info_route
from ._routes.personal_note import register_personal_note_routes
from ._routes.pseudolabel import register_pseudolabel_routes
from ._routes.results import register_result_routes
from ._routes.templates import register_template_routes
from ._routes.test_samples import register_test_sample_routes
from ._routes.usage import register_usage_routes
from ._service import ensure_seed_templates
from ._test_samples import (
    cleanup_test_sample_storage,
    reconcile_test_sample_evaluations,
    reconcile_training_result_test_f1,
    run_test_sample_batch_worker,
)
from ._worker import run_queue_worker
from ._usage import action_for_request, metrica_user_id
from ._queueing import track_manual_job_author
from .contracts import PseudolabelAPIError, TrainingUIAPIError


LOGGER = logging.getLogger(__name__)


def create_app() -> FastAPI:
    config = get_config()
    configure_schema(None if config.database_url.startswith("sqlite") else config.database_schema)
    session_factory = create_session_factory(config)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        cleanup_expired_markup_exports(config, remove_incomplete=True)
        with session_factory() as session:
            ensure_seed_templates(session)
            synchronize_dataset_catalog(session, config)
            cleanup_test_sample_storage(session, config)
            reconcile_test_sample_evaluations(session, config)
            reconcile_training_result_test_f1(session, config)
            session.commit()
        worker_tasks: list[asyncio.Task[None]] = []
        if config.worker_enabled:
            worker_tasks = [
                asyncio.create_task(run_queue_worker(session_factory, config)),
                asyncio.create_task(run_test_sample_batch_worker(session_factory, config)),
            ]
        try:
            yield
        finally:
            for worker_task in worker_tasks:
                worker_task.cancel()
            for worker_task in worker_tasks:
                with suppress(asyncio.CancelledError):
                    await worker_task

    app = FastAPI(
        title="MLSystem2 Training UI API",
        description="Public FastAPI contract for the MLSystem2 training site.",
        version="0.1.0",
        lifespan=lifespan,
    )
    if config.cors_origin:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=[config.cors_origin],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    @app.middleware("http")
    async def request_timing(request: Request, call_next):
        started_at = time.perf_counter()
        principal = current_principal(request, config)
        try:
            response = await call_next(request)
        except Exception:
            duration_ms = (time.perf_counter() - started_at) * 1000
            LOGGER.exception(
                "HTTP-запрос завершился ошибкой: %s %s, %.1f мс",
                request.method,
                request.url.path,
                duration_ms,
            )
            raise
        route = getattr(request.scope.get("route"), "path", "")
        action = action_for_request(request.method, route)
        if principal is not None and action is not None and config.usage_metrica_counter_id:
            response.headers["X-Grovika-Action"] = action
            response.headers["X-Grovika-User"] = metrica_user_id(principal.username, config)
        duration_ms = (time.perf_counter() - started_at) * 1000
        response.headers["Server-Timing"] = f"app;dur={duration_ms:.1f}"
        response.headers["X-Process-Time-Ms"] = f"{duration_ms:.1f}"
        if duration_ms >= 1_000:
            LOGGER.warning(
                "Медленный HTTP-запрос: %s %s -> %s, %.1f мс",
                request.method,
                request.url.path,
                response.status_code,
                duration_ms,
            )
        return response

    if config.database_url.startswith("sqlite"):
        Base.metadata.create_all(session_factory.kw["bind"])

    def get_db(request: Request) -> Iterator[Session]:
        principal = current_principal(request, config)
        with contextmanager(session_scope)(session_factory) as session:
            if principal is not None:
                track_manual_job_author(session, principal.username)
            yield session

    def authenticated(request: Request) -> str:
        return require_user(request, config)

    def pseudolabel_authenticated(request: Request) -> str:
        """Proverit cookie ili otdelnyi Bearer-token QGIS."""

        return require_pseudolabel_user(request, config)

    route_context = RouteContext(
        config=config,
        get_db=get_db,
        authenticated=authenticated,
        pseudolabel_authenticated=pseudolabel_authenticated,
    )
    register_usage_routes(app, route_context)

    @app.exception_handler(PseudolabelAPIError)
    def pseudolabel_error_handler(_: Request, exc: PseudolabelAPIError):
        """Vernut stabilnyi JSON domennoi oshibki."""

        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                    "details": exc.details,
                }
            },
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        """Ne menyat legacy-oshibki i strukturirovat tolko AOI API."""

        if request.url.path.startswith("/api/v1/pseudolabel/"):
            errors = [
                {
                    "field": ".".join(str(item) for item in error.get("loc", [])[1:]),
                    "type": str(error.get("type") or "validation_error"),
                }
                for error in exc.errors()
            ]
            return JSONResponse(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                content={
                    "error": {
                        "code": "VALIDATION_ERROR",
                        "message": "Параметры запроса не прошли проверку.",
                        "details": {"errors": errors},
                    }
                },
            )
        return await request_validation_exception_handler(request, exc)

    @app.exception_handler(TrainingUIAPIError)
    def training_ui_error_handler(_: Request, exc: TrainingUIAPIError):
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"detail": str(exc)},
        )

    @app.get("/api/v1/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "training_ui_api"}

    register_auth_routes(app, route_context)
    register_catalog_routes(app, route_context)
    register_dataset_editor_routes(app, route_context)
    register_export_routes(app, route_context)
    register_test_sample_routes(app, route_context)
    register_automation_routes(app, route_context)
    register_template_routes(app, route_context)
    register_job_routes(app, route_context)
    register_pseudolabel_routes(app, route_context)
    register_result_routes(app, route_context)
    register_file_routes(app, route_context)
    register_info_route(app, route_context)
    register_personal_note_routes(app, route_context)
    register_analysis_routes(app, route_context)
    register_frontend_routes(app, route_context)
    return app


def main() -> None:
    import uvicorn

    config = get_config()
    uvicorn.run(
        "mlsystem2.training_ui_api.api:create_app", host=config.host, port=config.port, factory=True
    )


def worker_main() -> None:
    """Запустить исполнителей очередей отдельно от HTTP-процесса."""

    config = get_config()
    configure_schema(None if config.database_url.startswith("sqlite") else config.database_schema)
    session_factory = create_session_factory(config)

    async def run_workers() -> None:
        await asyncio.gather(
            run_queue_worker(session_factory, config),
            run_test_sample_batch_worker(session_factory, config),
        )

    asyncio.run(run_workers())
