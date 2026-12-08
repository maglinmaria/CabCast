"""FastAPI application foundation for CabCast."""
from __future__ import annotations

import logging
import gzip
import json
import os
import re
import tomllib
import zlib
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal
from urllib.error import HTTPError
from urllib.parse import parse_qsl, quote, urlencode, urlsplit, urlunsplit
from urllib.request import Request as UpstreamRequest, urlopen

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field, StrictInt, StrictStr, field_validator

from src.models.forecast_service import (
    InsufficientHistoryError,
    InvalidForecastRequest,
    InvalidZoneType,
    ModelUnavailableError,
    forecast_next_24_hours,
)

LOGGER = logging.getLogger(__name__)
SERVICE_NAME = "CabCast Forecast API"
SERVICE_DESCRIPTION = "HTTP API for CabCast taxi demand forecasting."
ISO_TIMESTAMP_PATTERN = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2}(?:\.\d{1,6})?)?(?:Z|[+-]\d{2}:\d{2})?$"
)
_CARTO_ROOTS = {
    "basemaps": "https://basemaps.cartocdn.com",
    "tiles": "https://tiles.basemaps.cartocdn.com",
}
_CARTO_ALLOWED_PATHS = {
    "basemaps": ("/gl/", "/fonts/", "/sprites/"),
    "tiles": ("/gl/", "/fonts/", "/sprites/", "/v/"),
}
_MAX_CARTO_RESPONSE_BYTES = 15_000_000


def _carto_api_key() -> str | None:
    """Load CARTO credentials on the server without returning or logging them."""
    key = os.environ.get("CARTO_API_KEY", "").strip()
    if key:
        return key
    secrets_path = Path(__file__).resolve().parents[2] / ".streamlit" / "secrets.toml"
    try:
        value = tomllib.loads(secrets_path.read_text(encoding="utf-8")).get("CARTO_API_KEY")
    except (OSError, tomllib.TOMLDecodeError):
        return None
    return value.strip() if isinstance(value, str) and value.strip() else None


def _decode_carto_body(body: bytes, content_encoding: str | None) -> bytes:
    encoding = (content_encoding or "").strip().lower()
    if encoding in {"", "identity"}:
        return body
    if encoding in {"gzip", "x-gzip"}:
        return gzip.decompress(body)
    if encoding == "deflate":
        try:
            return zlib.decompress(body)
        except zlib.error:
            return zlib.decompress(body, -zlib.MAX_WBITS)
    if encoding == "br":
        import brotli
        return brotli.decompress(body)
    raise ValueError("Unsupported CARTO content encoding")


def _rewrite_carto_urls(value, proxy_origin: str):
    if isinstance(value, dict):
        return {key: _rewrite_carto_urls(item, proxy_origin) for key, item in value.items()}
    if isinstance(value, list):
        return [_rewrite_carto_urls(item, proxy_origin) for item in value]
    if not isinstance(value, str):
        return value
    parsed = urlsplit(value)
    provider = {
        "basemaps.cartocdn.com": "basemaps",
        "tiles.basemaps.cartocdn.com": "tiles",
    }.get((parsed.hostname or "").lower())
    if provider is None:
        return value
    query = urlencode([
        (key, val) for key, val in parse_qsl(parsed.query, keep_blank_values=True)
        if key.lower() not in {"key", "apikey", "api_key", "access_token"}
    ])
    origin = urlsplit(proxy_origin)
    return urlunsplit((
        origin.scheme, origin.netloc, f"/carto/{provider}{parsed.path}", query, "",
    ))


def _cors_allowed_origins() -> list[str]:
    """Return configured CORS origins for the API, defaulting to local Streamlit."""
    raw = os.environ.get("CABCAST_CORS_ORIGINS", "").strip()
    if raw:
        origins = [item.strip().rstrip("/") for item in raw.split(",") if item.strip()]
        if origins:
            return origins
    return ["http://localhost:8501", "http://127.0.0.1:8501"]


def _proxy_origin(request: Request) -> str:
    """Derive public scheme and host for CARTO style rewrites behind TLS proxies."""
    parsed = urlsplit(str(request.base_url).rstrip("/"))
    scheme = parsed.scheme or "http"
    netloc = parsed.netloc

    forwarded_proto = request.headers.get("x-forwarded-proto", "")
    if forwarded_proto:
        candidate_proto = forwarded_proto.split(",")[0].strip().lower()
        if candidate_proto in {"http", "https"}:
            scheme = candidate_proto

    forwarded_host = request.headers.get("x-forwarded-host", "")
    if forwarded_host:
        candidate_host = forwarded_host.split(",")[0].strip()
        if candidate_host:
            netloc = candidate_host

    if not forwarded_proto and not forwarded_host:
        forwarded = request.headers.get("forwarded", "")
        if forwarded:
            first_entry = forwarded.split(",")[0]
            for part in first_entry.split(";"):
                key, sep, val = part.strip().partition("=")
                if not sep:
                    continue
                val = val.strip().strip('"')
                if key.lower() == "proto" and val.lower() in {"http", "https"}:
                    scheme = val.lower()
                elif key.lower() == "host" and val:
                    netloc = val

    return urlunsplit((scheme, netloc, "", "", ""))


class HealthResponse(BaseModel):
    status: Literal["ok"]
    service: str


class APIInfoResponse(BaseModel):
    service: str
    description: str
    docs_url: str
    openapi_url: str


class ValidationIssue(BaseModel):
    field: str
    message: str


class ErrorResponse(BaseModel):
    detail: str
    errors: list[ValidationIssue] | None = None


class ForecastRequest(BaseModel):
    origin_timestamp: StrictStr = Field(
        description="ISO 8601, timezone-naive origin at 23:00, for example 2022-12-31T23:00:00"
    )
    zone_ids: list[StrictInt] = Field(min_length=1, description="Unique integer TLC taxi zone IDs")
    include_uncertainty: bool = Field(
        default=False,
        description="When true, include calibrated conformal lower/upper demand prediction bounds.",
    )

    @field_validator("origin_timestamp")
    @classmethod
    def validate_timestamp_format(cls, value: str) -> str:
        if not ISO_TIMESTAMP_PATTERN.fullmatch(value):
            raise ValueError("must be an ISO 8601 timestamp such as 2022-12-31T23:00:00")
        try:
            datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("must be a valid ISO 8601 calendar timestamp") from exc
        return value

    @field_validator("zone_ids")
    @classmethod
    def validate_unique_zones(cls, value: list[int]) -> list[int]:
        if any(zone_id <= 0 for zone_id in value):
            raise ValueError("taxi zone IDs must be positive integers")
        if len(value) != len(set(value)):
            raise ValueError("zone_ids must not contain duplicate IDs")
        return value


class HourlyForecast(BaseModel):
    forecast_timestamp: datetime
    pickup_zone_id: StrictInt
    predicted_pickup_count: float
    predicted_lower: float | None = None
    predicted_upper: float | None = None
    confidence_level: float | None = None


class UncertaintySummary(BaseModel):
    method: str | None = None
    confidence_level: float
    calibration_period: str | None = None
    evaluation_period: str | None = None
    evaluated_coverage: float | None = None
    evaluated_mean_width: float | None = None


class ForecastResponse(BaseModel):
    origin_timestamp: str
    model_name: str
    model_version: str
    predictions: list[HourlyForecast]
    uncertainty: UncertaintySummary | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Start and stop the API without loading optional model dependencies."""
    LOGGER.info("Starting %s", SERVICE_NAME)
    try:
        yield
    finally:
        LOGGER.info("Stopping %s", SERVICE_NAME)


def create_app() -> FastAPI:
    """Build an application instance; useful for isolated API tests."""
    application = FastAPI(
        title=SERVICE_NAME,
        description=SERVICE_DESCRIPTION,
        lifespan=lifespan,
    )
    cors_regex = os.environ.get("CABCAST_CORS_ORIGIN_REGEX", "").strip() or None
    application.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_allowed_origins(),
        allow_origin_regex=cors_regex,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @application.get("/", response_model=APIInfoResponse, tags=["service"])
    async def api_info() -> APIInfoResponse:
        return APIInfoResponse(
            service=SERVICE_NAME,
            description=SERVICE_DESCRIPTION,
            docs_url=application.docs_url or "",
            openapi_url=application.openapi_url or "",
        )

    @application.get("/health", response_model=HealthResponse, tags=["service"])
    async def health() -> HealthResponse:
        # This endpoint reports process health only. Model and data readiness
        # checks will be added with the forecast API, not at app startup.
        return HealthResponse(status="ok", service=SERVICE_NAME)

    @application.get("/carto/{provider}/{resource_path:path}", include_in_schema=False)
    def carto_resource(provider: str, resource_path: str, request: Request) -> Response:
        """Fetch approved CARTO basemap assets while keeping the API key server-side."""
        if provider not in _CARTO_ROOTS:
            return Response("CARTO basemap unavailable", status_code=404)
        upstream_path = "/" + quote(resource_path.lstrip("/"), safe="/{}-._~,")
        if not upstream_path.startswith(_CARTO_ALLOWED_PATHS[provider]):
            return Response("CARTO basemap unavailable", status_code=404)
        api_key = _carto_api_key()
        if not api_key:
            return Response(
                "CARTO basemap is not configured", status_code=503,
                media_type="text/plain",
                headers={"Access-Control-Allow-Origin": "*", "Cache-Control": "no-store"},
            )

        upstream_query = [
            (name, value) for name, value in request.query_params.multi_items()
            if name.lower() not in {"key", "apikey", "api_key", "access_token"}
        ]
        upstream_query.append(("key", api_key))
        url = f"{_CARTO_ROOTS[provider]}{upstream_path}?{urlencode(upstream_query)}"
        try:
            upstream_request = UpstreamRequest(url, headers={
                "User-Agent": "CabCast-DemandExplorer/1.0",
                "Accept-Encoding": "identity",
            })
            with urlopen(upstream_request, timeout=12) as upstream:
                body = upstream.read(_MAX_CARTO_RESPONSE_BYTES + 1)
                content_type = upstream.headers.get("Content-Type", "application/octet-stream")
                content_encoding = upstream.headers.get("Content-Encoding")
            body = _decode_carto_body(body, content_encoding)
            if len(body) > _MAX_CARTO_RESPONSE_BYTES:
                raise ValueError("CARTO resource exceeds the response size limit")
            if upstream_path.endswith("/style.json"):
                style = json.loads(body)
                body = json.dumps(
                    _rewrite_carto_urls(style, _proxy_origin(request)),
                    separators=(",", ":"),
                ).encode("utf-8")
                content_type = "application/json"
            return Response(body, media_type=content_type, headers={
                "Access-Control-Allow-Origin": "*",
                "Cache-Control": "public, max-age=3600",
                "X-Content-Type-Options": "nosniff",
            })
        except HTTPError as exc:
            # A numeric upstream status is useful to the browser UI and contains no credential data.
            return Response("CARTO basemap unavailable", status_code=502, headers={
                "Access-Control-Allow-Origin": "*", "Cache-Control": "no-store",
                "X-CabCast-Upstream-Status": str(exc.code),
            })
        except Exception:
            # Keep upstream URLs and credentials out of browser responses and application logs.
            return Response("CARTO basemap unavailable", status_code=502, headers={
                "Access-Control-Allow-Origin": "*", "Cache-Control": "no-store",
            })

    @application.post(
        "/forecast",
        response_model=ForecastResponse,
        response_model_exclude_none=True,
        tags=["forecast"],
        responses={
            422: {"model": ErrorResponse, "description": "Invalid timestamp or zone request"},
            503: {"model": ErrorResponse, "description": "Model or required history is unavailable"},
            500: {"model": ErrorResponse, "description": "Unexpected server error"},
        },
    )
    def forecast(payload: ForecastRequest) -> ForecastResponse:
        """Return next-day hourly pickup forecasts for the requested zones."""
        try:
            if payload.include_uncertainty:
                forecast_frame = forecast_next_24_hours(
                    payload.origin_timestamp,
                    payload.zone_ids,
                    include_uncertainty=True,
                )
            else:
                forecast_frame = forecast_next_24_hours(
                    payload.origin_timestamp,
                    payload.zone_ids,
                )
        except InvalidForecastRequest as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except InvalidZoneType as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except InsufficientHistoryError as exc:
            LOGGER.warning("Forecast history unavailable: %s", exc)
            raise HTTPException(
                status_code=503,
                detail=(
                    "Historical features are unavailable or incomplete for this origin and zone grid. "
                    "Use an origin with complete stored history or restore the required feature partitions."
                ),
            ) from exc
        except ModelUnavailableError as exc:
            LOGGER.error(
                "Registered forecasting model is unavailable",
                exc_info=(type(exc), exc, exc.__traceback__),
            )
            raise HTTPException(
                status_code=503,
                detail="Registered model version 1 or its taxi zone reference data is unavailable.",
            ) from exc

        if forecast_frame.empty:
            raise RuntimeError("Forecast service returned no prediction rows")
        model_pairs = forecast_frame[["model_name", "model_version"]].drop_duplicates()
        if len(model_pairs) != 1:
            raise RuntimeError("Forecast service returned inconsistent model metadata")
        model_name = str(model_pairs.iloc[0]["model_name"])
        model_version = str(model_pairs.iloc[0]["model_version"])
        has_uncertainty = {"predicted_lower", "predicted_upper"}.issubset(forecast_frame.columns)
        predictions = [
            HourlyForecast(
                forecast_timestamp=row.forecast_timestamp.to_pydatetime(),
                pickup_zone_id=int(row.pickup_zone_id),
                predicted_pickup_count=float(row.predicted_pickup_count),
                predicted_lower=float(row.predicted_lower) if has_uncertainty else None,
                predicted_upper=float(row.predicted_upper) if has_uncertainty else None,
                confidence_level=(
                    float(row.confidence_level)
                    if has_uncertainty and hasattr(row, "confidence_level")
                    else None
                ),
            )
            for row in forecast_frame.itertuples(index=False)
        ]
        meta = forecast_frame.attrs.get("uncertainty_metadata") if has_uncertainty else None
        uncertainty_summary = UncertaintySummary(**meta) if isinstance(meta, dict) else None
        return ForecastResponse(
            origin_timestamp=payload.origin_timestamp,
            model_name=model_name,
            model_version=model_version,
            predictions=predictions,
            uncertainty=uncertainty_summary,
        )

    @application.exception_handler(RequestValidationError)
    async def request_validation_error(
        _: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        issues = []
        for error in exc.errors():
            location = ".".join(str(part) for part in error.get("loc", ()) if part != "body")
            message = str(error.get("msg", "Invalid value"))
            if message.startswith("Value error, "):
                message = message.removeprefix("Value error, ")
            issues.append(ValidationIssue(field=location or "request", message=message))
        body = ErrorResponse(detail="Invalid request", errors=issues).model_dump(exclude_none=True)
        return JSONResponse(status_code=422, content=body)

    @application.exception_handler(Exception)
    async def unhandled_exception(request: Request, exc: Exception) -> JSONResponse:
        LOGGER.error(
            "Unhandled API error for %s",
            request.url.path,
            exc_info=(type(exc), exc, exc.__traceback__),
        )
        body = ErrorResponse(detail="Internal server error").model_dump(exclude_none=True)
        return JSONResponse(status_code=500, content=body)

    return application


app = create_app()
