from __future__ import annotations

from src.dashboard.maplibre_component import (
    _coordinates_bounds,
    _rewrite_carto_url,
    _rewrite_style_urls,
)


def test_carto_style_urls_are_rewritten_to_server_proxy_without_query_credentials():
    style = {
        "glyphs": "https://basemaps.cartocdn.com/fonts/{fontstack}/{range}.pbf?key=secret",
        "sprite": "https://tiles.basemaps.cartocdn.com/v/20261118-01/gl/voyager/sprite?key=secret",
        "sources": {"carto": {"tiles": [
            "https://basemaps.cartocdn.com/gl/voyager/{z}/{x}/{y}.mvt?key=secret",
            "https://tiles.basemaps.cartocdn.com/v/20261118-01/fonts/{fontstack}/{range}.pbf?key=secret",
        ]}},
    }

    result = _rewrite_style_urls(style, "https://api.example.test")

    assert result["glyphs"] == "https://api.example.test/carto/basemaps/fonts/{fontstack}/{range}.pbf"
    assert result["sprite"] == "https://api.example.test/carto/tiles/v/20261118-01/gl/voyager/sprite"
    assert result["sources"]["carto"]["tiles"] == [
        "https://api.example.test/carto/basemaps/gl/voyager/{z}/{x}/{y}.mvt",
        "https://api.example.test/carto/tiles/v/20261118-01/fonts/{fontstack}/{range}.pbf",
    ]
    assert "secret" not in repr(result)


def test_carto_sprite_url_uses_https_api_origin_and_drops_key():
    style = {
        "sprite": "https://tiles.basemaps.cartocdn.com/v/20261118-01/gl/voyager/sprite?key=secret",
    }

    result = _rewrite_style_urls(style, "https://cabcast.example.test/api")

    assert result["sprite"] == "https://cabcast.example.test/carto/tiles/v/20261118-01/gl/voyager/sprite"
    assert "secret" not in repr(result)


def test_coordinates_bounds_handles_polygon_and_multipolygon_shapes():
    polygon = [[[-74.1, 40.6], [-73.9, 40.6], [-73.9, 40.8], [-74.1, 40.6]]]
    multipolygon = [[[[ -73.8, 40.7], [-73.7, 40.7], [-73.8, 40.7]]]]

    assert _coordinates_bounds(polygon) == [[-74.1, 40.6], [-73.9, 40.6], [-73.9, 40.8], [-74.1, 40.6]]
    assert _coordinates_bounds(multipolygon) == [[-73.8, 40.7], [-73.7, 40.7], [-73.8, 40.7]]
    assert _coordinates_bounds([]) == []


def test_carto_urls_already_using_other_hosts_are_left_unchanged():
    assert _rewrite_carto_url("https://tiles.example.test/{z}/{x}/{y}.png", "https://api.example.test") == (
        "https://tiles.example.test/{z}/{x}/{y}.png"
    )
