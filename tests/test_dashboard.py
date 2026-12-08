import json
import sys
from urllib.error import HTTPError
from pathlib import Path

from src.dashboard.bootstrap import ensure_project_root
from src.dashboard.components import status_panel
from src.dashboard.data import (
    check_api_health,
    feature_data_availability,
    normalize_api_base_url,
    resolve_api_url,
    taxi_zone_summary,
)
from src.dashboard.navigation import SECTIONS, resolve_section
from src.dashboard.styles import GLOBAL_CSS


class _HealthResponse:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps({"status": "ok", "service": "CabCast Forecast API"}).encode()


def test_dashboard_navigation_has_four_consolidated_workspaces():
    assert SECTIONS == ("Overview", "Demand Explorer", "Forecast & Positioning", "MLOps & Monitoring")
    assert resolve_section("Demand Explorer") == "Demand Explorer"
    assert resolve_section("Forecast & Positioning") == "Forecast & Positioning"
    assert resolve_section("MLOps & Monitoring") == "MLOps & Monitoring"
    assert resolve_section("unknown") == "Overview"
    assert resolve_section(None) == "Overview"


def test_api_connectivity_checks_real_health_response():
    requests = []

    def opener(request, timeout):
        requests.append((request.full_url, timeout))
        return _HealthResponse()

    result = check_api_health("http://127.0.0.1:8000/", timeout=1.25, opener=opener)

    assert result["reachable"] is True
    assert result["status"] == "online"
    assert result["service"] == "CabCast Forecast API"
    assert requests == [("http://127.0.0.1:8000/health", 1.25)]


def test_api_url_accepts_base_or_endpoint_without_duplicating_routes():
    assert normalize_api_base_url("http://127.0.0.1:8000/health") == "http://127.0.0.1:8000"
    assert normalize_api_base_url("http://127.0.0.1:8000/forecast/") == "http://127.0.0.1:8000"


def test_api_connectivity_reports_offline_without_leaking_exception_details():
    def opener(request, timeout):
        raise ConnectionError("sensitive internal path")

    result = check_api_health(opener=opener)

    assert result["reachable"] is False
    assert result["status"] == "offline"
    assert result["detail"] == "ConnectionError"
    assert "sensitive" not in str(result)


def test_api_http_error_is_unhealthy_not_offline():
    def opener(request, timeout):
        raise HTTPError(request.full_url, 503, "temporarily unavailable", hdrs=None, fp=None)

    result = check_api_health("http://127.0.0.1:8000/health", opener=opener)

    assert result["reachable"] is True
    assert result["status"] == "unhealthy"
    assert result["detail"] == "Health endpoint returned HTTP 503."


def test_api_malformed_health_response_is_unhealthy_when_server_replies():
    class _MalformedHealthResponse(_HealthResponse):
        def read(self):
            return b"not-json"

    result = check_api_health(opener=lambda request, timeout: _MalformedHealthResponse())

    assert result["reachable"] is True
    assert result["status"] == "unhealthy"


def test_feature_partition_availability_uses_real_partition_names(tmp_path):
    first = tmp_path / "year=2021" / "month=12" / "part-00000.parquet"
    latest = tmp_path / "year=2022" / "month=12" / "part-00000.parquet"
    first.parent.mkdir(parents=True)
    latest.parent.mkdir(parents=True)
    first.write_bytes(b"partition")
    latest.write_bytes(b"partition")

    result = feature_data_availability(tmp_path)

    assert result["available"] is True
    assert result["first_month"] == "2021-12"
    assert result["latest_month"] == "2022-12"
    assert result["partition_count"] == 2


def test_taxi_zone_summary_uses_reference_lookup(tmp_path):
    lookup = tmp_path / "zones.csv"
    lookup.write_text("LocationID,Borough,Zone\n1,Manhattan,Alpha\n2,Queens,Beta\n0,N/A,Unknown\n",
                      encoding="utf-8")

    summary = taxi_zone_summary(lookup)

    assert summary["available"] is True
    assert summary["zone_count"] == 2
    assert summary["borough_counts"] == {"Manhattan": 1, "Queens": 1}


def test_dashboard_bootstrap_adds_root_before_project_imports(monkeypatch):
    app_path = Path(__file__).resolve().parents[1] / "src" / "dashboard" / "app.py"
    project_root = app_path.parents[2]
    monkeypatch.setattr(sys, "path", [entry for entry in sys.path if Path(entry or ".").resolve() != project_root])

    resolved = ensure_project_root(app_path)

    assert resolved == project_root
    assert sys.path[0] == str(project_root)
    source = app_path.read_text(encoding="utf-8")
    assert source.index("ensure_project_root(__file__)") < source.index("from src.dashboard.components")


def test_dashboard_styles_define_high_contrast_light_and_dark_surfaces():
    assert "base = \"light\"" in (Path(__file__).resolve().parents[1] / ".streamlit" / "config.toml").read_text()
    assert "[data-testid=\"stMain\"] h1" in GLOBAL_CSS
    assert "--cc-navy:#111c24" in GLOBAL_CSS
    assert "--cc-teal:#087b68" in GLOBAL_CSS
    assert "--cc-paper:#f4f7f7" in GLOBAL_CSS
    assert "[data-testid=\"stSidebar\"]" in GLOBAL_CSS
    assert "@media (max-width: 640px)" in GLOBAL_CSS


def test_status_panel_warning_is_readable_and_escapes_details():
    class _Capture:
        markup = None

        def markdown(self, markup, **kwargs):
            self.markup = markup

    capture = _Capture()
    status_panel(capture, "Forecast API", "Unavailable", "<internal> path", tone="warning")

    assert "cc-panel-warning" in capture.markup
    assert "&lt;internal&gt; path" in capture.markup
    assert "<internal> path" not in capture.markup


def test_resolve_api_url_uses_env_and_normalizes_trailing_routes(monkeypatch):
    monkeypatch.setenv("CABCAST_API_URL", "https://cabcast-api.onrender.com/health")
    assert resolve_api_url() == "https://cabcast-api.onrender.com"

    monkeypatch.delenv("CABCAST_API_URL", raising=False)
    assert resolve_api_url() == "http://127.0.0.1:8000"
