from fastapi.testclient import TestClient
from urllib.parse import parse_qs, urlsplit

from src.api.main import APIInfoResponse, HealthResponse, app, create_app


def test_health_returns_typed_application_health():
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert HealthResponse.model_validate(response.json()).model_dump() == {
        "status": "ok",
        "service": "CabCast Forecast API",
    }


def test_root_returns_typed_api_information():
    with TestClient(app) as client:
        response = client.get("/")

    assert response.status_code == 200
    info = APIInfoResponse.model_validate(response.json())
    assert info.service == "CabCast Forecast API"
    assert info.description
    assert info.docs_url == "/docs"
    assert info.openapi_url == "/openapi.json"


def test_swagger_and_openapi_document_all_routes_and_forecast_schemas():
    with TestClient(app) as client:
        docs = client.get("/docs")
        openapi_response = client.get("/openapi.json")

    assert docs.status_code == 200
    assert "swagger-ui" in docs.text.lower()
    assert "/openapi.json" in docs.text
    assert openapi_response.status_code == 200
    schema = openapi_response.json()

    assert set(schema["paths"]) == {"/", "/health", "/forecast"}
    paths = schema["paths"]
    assert "get" in paths["/"] and "get" in paths["/health"]
    assert paths["/"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["$ref"].endswith(
        "/APIInfoResponse"
    )
    assert paths["/health"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["$ref"].endswith(
        "/HealthResponse"
    )
    forecast = paths["/forecast"]["post"]
    assert forecast["requestBody"]["content"]["application/json"]["schema"]["$ref"].endswith(
        "/ForecastRequest"
    )
    assert forecast["responses"]["200"]["content"]["application/json"]["schema"]["$ref"].endswith(
        "/ForecastResponse"
    )
    for status in ("422", "500", "503"):
        assert forecast["responses"][status]["content"]["application/json"]["schema"]["$ref"].endswith(
            "/ErrorResponse"
        )

    components = schema["components"]["schemas"]
    assert {
        "APIInfoResponse", "HealthResponse", "ForecastRequest", "ForecastResponse",
        "HourlyForecast", "ErrorResponse", "ValidationIssue",
    } <= set(components)
    assert components["ForecastRequest"]["required"] == ["origin_timestamp", "zone_ids"]
    assert components["ForecastResponse"]["required"] == [
        "origin_timestamp", "model_name", "model_version", "predictions"
    ]


def test_unhandled_error_returns_safe_structured_response():
    test_app = create_app()

    @test_app.get("/test-error")
    async def fail():
        raise RuntimeError("internal detail must not be returned")

    with TestClient(test_app, raise_server_exceptions=False) as client:
        response = client.get("/test-error")

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error"}
    assert "internal detail" not in response.text


def test_unknown_route_uses_standard_not_found_response():
    with TestClient(app) as client:
        response = client.get("/not-implemented")

    assert response.status_code == 404
    assert response.json() == {"detail": "Not Found"}


def test_carto_style_proxy_uses_absolute_request_origin_and_keeps_key_server_side(monkeypatch):
    calls = []

    class UpstreamResponse:
        headers = {"Content-Type": "application/json", "Content-Encoding": "identity"}

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, _size):
            return b'{"sprite":"https://tiles.basemaps.cartocdn.com/v/v1/gl/sprite?key=upstream-secret",' \
                   b'"glyphs":"https://basemaps.cartocdn.com/fonts/{fontstack}/{range}.pbf?key=upstream-secret",' \
                   b'"sources":{"base":{"tiles":["https://tiles.basemaps.cartocdn.com/v/v1/{z}/{x}/{y}.mvt"]}}}'

    def upstream_open(request, timeout):
        calls.append((request.full_url, timeout))
        return UpstreamResponse()

    monkeypatch.setenv("CARTO_API_KEY", "server-only-secret")
    monkeypatch.setattr("src.api.main.urlopen", upstream_open)
    with TestClient(create_app(), base_url="https://cabcast.example.test") as client:
        response = client.get("/carto/basemaps/gl/voyager-gl-style/style.json")

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "*"
    body = response.json()
    assert body["sprite"] == (
        "https://cabcast.example.test/carto/tiles/v/v1/gl/sprite"
    )
    assert body["glyphs"] == (
        "https://cabcast.example.test/carto/basemaps/fonts/{fontstack}/{range}.pbf"
    )
    assert body["sources"]["base"]["tiles"] == [
        "https://cabcast.example.test/carto/tiles/v/v1/{z}/{x}/{y}.mvt"
    ]
    assert "server-only-secret" not in response.text
    assert "upstream-secret" not in response.text
    upstream = urlsplit(calls[0][0])
    assert upstream.hostname == "basemaps.cartocdn.com"
    assert parse_qs(upstream.query)["key"] == ["server-only-secret"]


def test_carto_proxy_serves_tiles_and_rejects_unapproved_paths(monkeypatch):
    calls = []

    class TileResponse:
        headers = {"Content-Type": "application/x-protobuf", "Content-Encoding": "identity"}

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, _size):
            return b"vector tile"

    def upstream_open(request, timeout):
        calls.append(request.full_url)
        return TileResponse()

    monkeypatch.setenv("CARTO_API_KEY", "server-only-secret")
    monkeypatch.setattr("src.api.main.urlopen", upstream_open)
    with TestClient(create_app()) as client:
        tile = client.get("/carto/tiles/v/v1/vectortiles/9/150/192.mvt")
        rejected = client.get("/carto/tiles/admin/private")

    assert tile.status_code == 200
    assert tile.content == b"vector tile"
    assert calls == [
        "https://tiles.basemaps.cartocdn.com/v/v1/vectortiles/9/150/192.mvt?key=server-only-secret"
    ]
    assert rejected.status_code == 404


def test_carto_style_proxy_honors_forwarded_https_headers_behind_tls_proxy(monkeypatch):
    class UpstreamResponse:
        headers = {"Content-Type": "application/json", "Content-Encoding": "identity"}

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, _size):
            return b'{"sprite":"https://tiles.basemaps.cartocdn.com/v/v1/gl/sprite",' \
                   b'"sources":{"base":{"tiles":["https://tiles.basemaps.cartocdn.com/v/v1/{z}/{x}/{y}.mvt"]}}}'

    monkeypatch.setenv("CARTO_API_KEY", "server-only-secret")
    monkeypatch.setattr("src.api.main.urlopen", lambda request, timeout: UpstreamResponse())
    with TestClient(create_app(), base_url="http://127.0.0.1:8000") as client:
        response = client.get(
            "/carto/basemaps/gl/voyager-gl-style/style.json",
            headers={
                "X-Forwarded-Proto": "https",
                "X-Forwarded-Host": "cabcast-api.onrender.com",
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["sprite"] == "https://cabcast-api.onrender.com/carto/tiles/v/v1/gl/sprite"
    assert body["sources"]["base"]["tiles"] == [
        "https://cabcast-api.onrender.com/carto/tiles/v/v1/{z}/{x}/{y}.mvt"
    ]


def test_cors_allows_configured_origins_and_handles_preflight(monkeypatch):
    monkeypatch.setenv("CABCAST_CORS_ORIGINS", "https://cabcast.streamlit.app")
    with TestClient(create_app()) as client:
        preflight = client.options(
            "/forecast",
            headers={
                "Origin": "https://cabcast.streamlit.app",
                "Access-Control-Request-Method": "POST",
            },
        )
        health = client.get("/health", headers={"Origin": "https://cabcast.streamlit.app"})

    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-origin"] == "https://cabcast.streamlit.app"
    assert health.status_code == 200
    assert health.headers["access-control-allow-origin"] == "https://cabcast.streamlit.app"
