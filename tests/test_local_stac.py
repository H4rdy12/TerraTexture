"""
Tests for :mod:`TerraTexture.local_stac` (user-supplied local STAC catalogs).

Every test builds a small static catalog on disk shaped like an MMASTER
strip archive: ``catalog.json`` -> ``collection.json`` -> one item per
strip, each with a DEM asset and a per-strip visual product, all linked
with relative hrefs. No test touches the network.

Covers:

- :class:`StacKeyMap`: sectioned / flat dicts, TOML and JSON files, and
  rejection of unknown keys and wrong types.
- Validation: the built-in structural check, the key-map contract (with
  "did you mean" hints), broken / remote links, missing files, grouped
  summaries, and schema-engine selection. The rustac and stac-validator
  engines run through fakes, plus the real engines when installed.
- Queries: bbox and datetime filters, ``order_by`` priority, image
  paths, ``on_invalid`` handling, directory / ItemCollection sources.
- Loading strips into one DEM and the ``terratexture stac`` CLI (these
  need rasterio and skip individually without it).

Examples:
    Run just this file::

        pytest tests/test_local_stac.py -v
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import TerraTexture.local_stac as local_stac
from TerraTexture.cli import main as cli_main
from TerraTexture.local_stac import (
    StacKeyMap,
    StacValidationError,
    local_stac_dem_paths,
    local_stac_image_paths,
    local_stac_items,
    validate_local_stac,
)


# ---------------------------------------------------------------------------
# Catalog builder
# ---------------------------------------------------------------------------

# Three overlapping strips along a line of longitude near Ilulissat.
_STRIPS = {
    "AST_20050701": {"bbox": [-50.6, 69.0, -50.2, 69.4], "date": "2005-07-01T14:00:00Z", "cc": 10},
    "AST_20100815": {"bbox": [-50.4, 69.1, -50.0, 69.5], "date": "2010-08-15T14:00:00Z", "cc": 2},
    "AST_20150620": {"bbox": [-49.0, 69.6, -48.6, 70.0], "date": "2015-06-20T14:00:00Z", "cc": 30},
}


def _write_json(path: Path, doc: dict[str, Any]) -> None:
    """Write ``doc`` as JSON, creating parent folders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1))


def _item(strip_id: str, bbox: list[float], date: str, cc: float) -> dict[str, Any]:
    """A STAC item in the MMASTER-like catalog's own key naming."""
    west, south, east, north = bbox
    return {
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": strip_id,
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[west, south], [east, south], [east, north], [west, north], [west, south]]],
        },
        "bbox": bbox,
        "properties": {"datetime": date, "eo:cloud_cover": cc, "proj:epsg": 32622, "mmaster:version": "1.0"},
        "links": [{"rel": "root", "href": "../../catalog.json"}, {"rel": "parent", "href": "../collection.json"}],
        "assets": {
            "DEM": {"href": f"./{strip_id}_Z.tif", "type": "image/tiff; application=geotiff", "roles": ["data"]},
            "V123": {"href": f"./{strip_id}_V123.tif", "type": "image/tiff", "roles": ["visual"]},
        },
    }


def build_catalog(root: Path, strips: dict[str, dict[str, Any]] | None = None) -> Path:
    """
    Write an MMASTER-like static catalog with placeholder asset files.

    Args:
        root (Path): Directory to build in.
        strips (dict | None): Strip definitions; defaults to ``_STRIPS``.

    Returns:
        Path: The ``catalog.json`` path.
    """
    strips = _STRIPS if strips is None else strips
    item_links = []
    for strip_id, spec in strips.items():
        item_path = root / "strips" / strip_id / f"{strip_id}.json"
        _write_json(item_path, _item(strip_id, spec["bbox"], spec["date"], spec["cc"]))
        for suffix in ("_Z.tif", "_V123.tif"):
            (item_path.parent / f"{strip_id}{suffix}").write_bytes(b"placeholder")
        item_links.append({"rel": "item", "href": f"./{strip_id}/{strip_id}.json", "type": "application/json"})

    _write_json(root / "strips" / "collection.json", {
        "type": "Collection", "stac_version": "1.0.0", "id": "mmaster-strips",
        "description": "ASTER strip DEMs from MMASTER", "license": "CC-BY-4.0",
        "extent": {"spatial": {"bbox": [[-51, 69, -48, 70]]}, "temporal": {"interval": [[None, None]]}},
        "links": [{"rel": "root", "href": "../catalog.json"}, *item_links],
    })
    catalog = root / "catalog.json"
    _write_json(catalog, {
        "type": "Catalog", "stac_version": "1.0.0", "id": "phd-dems", "description": "My DEMs",
        "links": [{"rel": "root", "href": "./catalog.json"}, {"rel": "child", "href": "./strips/collection.json"}],
    })
    return catalog


def edit_item(catalog: Path, strip_id: str, **changes: Any) -> dict[str, Any]:
    """Apply top-level changes to one item on disk (``None`` deletes)."""
    path = catalog.parent / "strips" / strip_id / f"{strip_id}.json"
    doc = json.loads(path.read_text())
    for key, value in changes.items():
        if value is None:
            doc.pop(key, None)
        else:
            doc[key] = value
    _write_json(path, doc)
    return doc


KEYS = {"assets": {"dem": "DEM", "image": "V123"}}


@pytest.fixture
def catalog(tmp_path: Path) -> Path:
    """The default three-strip catalog."""
    return build_catalog(tmp_path)


@pytest.fixture(autouse=True)
def no_external_engines(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hide installed schema engines so "auto" is deterministic offline."""
    monkeypatch.setattr(local_stac, "_rustac_executable", lambda: None)
    monkeypatch.setattr(local_stac, "_has_stac_validator", lambda: False)


def codes(report: local_stac.StacValidationReport, level: str = "error") -> set[str]:
    """Issue codes at ``level``."""
    return {i.code for i in report.issues if i.level == level}


# ---------------------------------------------------------------------------
# Key map
# ---------------------------------------------------------------------------

def test_key_map_defaults_follow_stac_conventions() -> None:
    keys = StacKeyMap()
    assert (keys.dem_asset, keys.image_asset, keys.datetime, keys.epsg) == ("dem", None, "datetime", "proj:epsg")


def test_key_map_sectioned_and_flat_forms_are_equivalent() -> None:
    sectioned = StacKeyMap.from_dict({
        "assets": {"dem": "DEM", "image": "V123"},
        "properties": {"datetime": "acq", "required": ["a", "b"]},
        "order": {"by": "eo:cloud_cover", "descending": True},
    })
    flat = StacKeyMap.from_dict({
        "dem_asset": "DEM", "image_asset": "V123", "datetime": "acq", "required": ["a", "b"],
        "order_by": "eo:cloud_cover", "descending": True,
    })
    assert sectioned == flat
    assert sectioned.required == ("a", "b")


def test_key_map_loads_toml_and_json(tmp_path: Path) -> None:
    toml = tmp_path / "keys.toml"
    toml.write_text('[assets]\ndem = "DEM"\n[order]\nby = "datetime"\ndescending = true\n')
    as_json = tmp_path / "keys.json"
    as_json.write_text(json.dumps({"assets": {"dem": "DEM"}, "order": {"by": "datetime", "descending": True}}))
    assert StacKeyMap.from_file(toml) == StacKeyMap.from_file(as_json) == StacKeyMap(
        dem_asset="DEM", order_by="datetime", descending=True,
    )
    assert StacKeyMap.resolve(str(toml)).dem_asset == "DEM"


@pytest.mark.parametrize("bad, match", [
    ({"assets": {"dme": "DEM"}}, "Unknown key map entries"),
    ({"dem_assett": "DEM"}, "Unknown key map entries"),
    ({"assets": "DEM"}, "must be a table"),
    ({"assets": {"dem": ""}}, "non-empty string"),
    ({"properties": {"required": "one"}}, "list of strings"),
    ({"order": {"descending": "yes"}}, "true/false"),
])
def test_key_map_rejects_mistakes(bad: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        StacKeyMap.from_dict(bad)


def test_key_map_file_errors(tmp_path: Path) -> None:
    (tmp_path / "keys.yaml").write_text("assets: {}")
    with pytest.raises(ValueError, match=".toml or .json"):
        StacKeyMap.from_file(tmp_path / "keys.yaml")
    (tmp_path / "broken.toml").write_text("[assets\n")
    with pytest.raises(ValueError, match="Could not parse"):
        StacKeyMap.from_file(tmp_path / "broken.toml")
    with pytest.raises(TypeError):
        StacKeyMap.resolve(42)


# ---------------------------------------------------------------------------
# Validation: structure
# ---------------------------------------------------------------------------

def test_valid_catalog_passes(catalog: Path) -> None:
    report = validate_local_stac(catalog, key_map=KEYS)
    assert report.ok, report.summary()
    assert (report.n_documents, report.n_items, report.engine) == (5, 3, "builtin")
    assert "OK" in report.summary()


def test_directory_source_finds_catalog_json(catalog: Path) -> None:
    assert validate_local_stac(catalog.parent, key_map=KEYS).ok


def test_item_collection_source(catalog: Path, tmp_path: Path) -> None:
    item = json.loads((catalog.parent / "strips/AST_20050701/AST_20050701.json").read_text())
    collection = catalog.parent / "strips" / "AST_20050701" / "items.geojson"
    _write_json(collection, {"type": "FeatureCollection", "features": [item]})
    report = validate_local_stac(collection, key_map=KEYS)
    assert report.ok and report.n_items == 1


def test_not_stac_is_reported(tmp_path: Path) -> None:
    _write_json(tmp_path / "catalog.json", {"type": "Thing", "id": "x"})
    report = validate_local_stac(tmp_path / "catalog.json")
    assert {"not-stac", "no-items"} <= codes(report)


@pytest.mark.parametrize("changes, code", [
    ({"bbox": None}, "missing-bbox"),
    ({"bbox": [400000, 7650000, 420000, 7700000]}, "bad-bbox"),  # projected metres, not lon/lat
    ({"bbox": [0, 1, 2]}, "bad-bbox"),
    ({"properties": {"proj:epsg": 32622}}, "missing-datetime"),
    ({"properties": {"datetime": "15/06/2010"}}, "bad-datetime"),
    ({"properties": {"datetime": None, "start_datetime": "2010-01-01T00:00:00Z"}}, "missing-datetime"),
    ({"assets": {"DEM": {"title": "no href"}}}, "bad-asset"),
    ({"stac_version": None}, "missing-stac-version"),
    ({"geometry": None, "bbox": None, "id": None}, "missing-id"),
])
def test_structural_errors_are_reported(catalog: Path, changes: dict[str, Any], code: str) -> None:
    edit_item(catalog, "AST_20100815", **changes)
    report = validate_local_stac(catalog, key_map=KEYS)
    assert not report.ok
    assert code in codes(report)


def test_null_datetime_with_range_is_valid(catalog: Path) -> None:
    edit_item(catalog, "AST_20100815", properties={
        "datetime": None, "start_datetime": "2010-08-15T00:00:00Z", "end_datetime": "2010-08-16T00:00:00Z",
    })
    report = validate_local_stac(catalog, key_map=KEYS)
    assert report.ok, report.summary()


def test_old_stac_version_warns(catalog: Path) -> None:
    edit_item(catalog, "AST_20100815", stac_version="0.9.0")
    report = validate_local_stac(catalog, key_map=KEYS)
    assert report.ok and "old-stac-version" in codes(report, "warning")


def test_broken_link_is_an_error(catalog: Path) -> None:
    (catalog.parent / "strips/AST_20100815/AST_20100815.json").unlink()
    report = validate_local_stac(catalog, key_map=KEYS)
    assert "broken-link" in codes(report)
    assert report.n_items == 2


def test_link_cycles_terminate(catalog: Path) -> None:
    doc = json.loads(catalog.read_text())
    doc["links"].append({"rel": "child", "href": "./catalog.json"})
    _write_json(catalog, doc)
    assert validate_local_stac(catalog, key_map=KEYS).n_documents == 5


def test_remote_links_warn_and_are_not_followed(catalog: Path) -> None:
    doc = json.loads(catalog.read_text())
    doc["links"].append({"rel": "child", "href": "https://example.com/collection.json"})
    _write_json(catalog, doc)
    report = validate_local_stac(catalog, key_map=KEYS)
    assert report.ok and "remote-link-skipped" in codes(report, "warning")


def test_unreadable_json_is_an_error(catalog: Path) -> None:
    (catalog.parent / "strips/AST_20100815/AST_20100815.json").write_text("{not json")
    assert "unreadable-json" in codes(validate_local_stac(catalog, key_map=KEYS))


def test_url_source_is_rejected() -> None:
    with pytest.raises(ValueError, match="stac_search"):
        validate_local_stac("https://stac.example.com/catalog.json")


def test_missing_source_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        validate_local_stac(tmp_path / "nope.json")
    with pytest.raises(FileNotFoundError, match="catalog.json"):
        validate_local_stac(tmp_path)


# ---------------------------------------------------------------------------
# Validation: key-map contract
# ---------------------------------------------------------------------------

def test_default_keys_miss_the_users_dem_asset_with_a_hint(catalog: Path) -> None:
    report = validate_local_stac(catalog)  # default dem asset "dem" vs catalog's "DEM"
    assert {"missing-dem-asset", "key-map-unmatched"} <= codes(report)
    hint = next(i for i in report.errors if i.code == "key-map-unmatched")
    assert "Did you mean ['DEM']" in hint.message


def test_typo_in_image_key_gets_a_hint(catalog: Path) -> None:
    report = validate_local_stac(catalog, key_map={"assets": {"dem": "DEM", "image": "V132"}})
    hint = next(i for i in report.errors if i.code == "key-map-unmatched")
    assert "V123" in hint.message


def test_missing_image_on_one_strip_only_warns(catalog: Path) -> None:
    doc = edit_item(catalog, "AST_20100815")
    del doc["assets"]["V123"]
    edit_item(catalog, "AST_20100815", assets=doc["assets"])
    report = validate_local_stac(catalog, key_map=KEYS)
    assert report.ok and "missing-image-asset" in codes(report, "warning")


def test_missing_asset_files(catalog: Path) -> None:
    (catalog.parent / "strips/AST_20100815/AST_20100815_Z.tif").unlink()
    (catalog.parent / "strips/AST_20100815/AST_20100815_V123.tif").unlink()
    report = validate_local_stac(catalog, key_map=KEYS)
    assert {"dem-file-missing", "image-file-missing"} <= codes(report)
    assert validate_local_stac(catalog, key_map=KEYS, check_files=False).ok


def test_required_and_mapped_properties(catalog: Path) -> None:
    keys = {**KEYS, "properties": {"required": ["mmaster:version", "mmaster:rmse"]}}
    report = validate_local_stac(catalog, key_map=keys)
    assert "missing-required-property" in codes(report)
    assert sum(i.code == "missing-required-property" for i in report.errors) == 3


def test_custom_datetime_key(catalog: Path) -> None:
    doc = edit_item(catalog, "AST_20100815")
    doc["properties"]["acq_time"] = "2010-08-15T14:00:00Z"
    edit_item(catalog, "AST_20100815", properties=doc["properties"])
    report = validate_local_stac(catalog, key_map={**KEYS, "properties": {"datetime": "acq_time"}})
    assert report.ok
    assert sum(i.code == "missing-datetime-property" for i in report.warnings) == 2


def test_bad_epsg_and_missing_order_values_warn(catalog: Path) -> None:
    doc = edit_item(catalog, "AST_20100815")
    doc["properties"]["proj:epsg"] = "UTM22N"
    del doc["properties"]["eo:cloud_cover"]
    edit_item(catalog, "AST_20100815", properties=doc["properties"])
    report = validate_local_stac(catalog, key_map={**KEYS, "order": {"by": "eo:cloud_cover"}})
    assert report.ok
    assert {"bad-epsg", "missing-order-property"} <= codes(report, "warning")


def test_summary_groups_repeated_issues(catalog: Path) -> None:
    report = validate_local_stac(catalog)  # 3x missing-dem-asset
    text = report.summary(max_examples=1)
    assert "missing-dem-asset (x3)" in text
    assert "... and 2 more" in text
    with pytest.raises(StacValidationError) as info:
        report.raise_for_errors()
    assert info.value.report is report


# ---------------------------------------------------------------------------
# Validation: schema engines
# ---------------------------------------------------------------------------

def test_unknown_engine_raises(catalog: Path) -> None:
    with pytest.raises(ValueError, match="engine"):
        validate_local_stac(catalog, engine="jsonschema")


@pytest.mark.parametrize("engine, extra", [("rustac", "stac-rust"), ("stac-validator", "stac")])
def test_explicit_missing_engine_names_the_extra(catalog: Path, engine: str, extra: str) -> None:
    with pytest.raises(ImportError, match=f"`{extra}`"):
        validate_local_stac(catalog, engine=engine)


def test_auto_prefers_rustac_then_stac_validator(monkeypatch: pytest.MonkeyPatch) -> None:
    assert local_stac._pick_engine("auto") == "builtin"
    monkeypatch.setattr(local_stac, "_has_stac_validator", lambda: True)
    assert local_stac._pick_engine("auto") == "stac-validator"
    monkeypatch.setattr(local_stac, "_rustac_executable", lambda: "/bin/rustac")
    assert local_stac._pick_engine("auto") == "rustac"


def test_rustac_engine_reports_failures(catalog: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        calls.append(cmd)
        bad = cmd[-1].endswith("AST_20100815.json")
        return SimpleNamespace(returncode=int(bad), stdout="", stderr="ERROR: datetime: not a string" if bad else "")

    monkeypatch.setattr(local_stac, "_rustac_executable", lambda: "/fake/rustac")
    monkeypatch.setattr(local_stac.subprocess, "run", fake_run)
    report = validate_local_stac(catalog, key_map=KEYS, engine="rustac")
    assert report.engine == "rustac"
    assert len(calls) == 5 and all(c[:2] == ["/fake/rustac", "validate"] for c in calls)
    [issue] = [i for i in report.errors if i.code == "schema-invalid"]
    assert issue.message == "datetime: not a string"


def test_rustac_timeout_is_an_issue_not_a_crash(catalog: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(cmd: list[str], **kwargs: Any) -> None:
        raise subprocess.TimeoutExpired(cmd, 1)

    monkeypatch.setattr(local_stac, "_rustac_executable", lambda: "/fake/rustac")
    monkeypatch.setattr(local_stac.subprocess, "run", fake_run)
    report = validate_local_stac(catalog, key_map=KEYS, engine="rustac")
    assert "schema-engine-failed" in codes(report)


def test_stac_validator_engine(catalog: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeValidate:
        def __init__(self, path: str) -> None:
            self.path = path
            self.message: list[dict[str, Any]] = []

        def run(self) -> bool:
            if self.path.endswith("collection.json"):
                self.message = [{"valid_stac": False, "error_message": "'license' is a required property"}]
                return False
            return True

    fake_module = SimpleNamespace(StacValidate=FakeValidate)
    monkeypatch.setitem(__import__("sys").modules, "stac_validator", SimpleNamespace(stac_validator=fake_module))
    monkeypatch.setitem(__import__("sys").modules, "stac_validator.stac_validator", fake_module)
    monkeypatch.setattr(local_stac, "_has_stac_validator", lambda: True)
    report = validate_local_stac(catalog, key_map=KEYS, engine="stac-validator")
    [issue] = report.errors
    assert issue.code == "schema-invalid" and "license" in issue.message


# ---------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------

def test_bbox_filter(catalog: Path) -> None:
    ids = [it.id for it in local_stac_items(catalog, bounds=(-50.5, 69.2, -50.3, 69.3), key_map=KEYS)]
    assert ids == ["AST_20050701", "AST_20100815"]
    assert local_stac_items(catalog, bounds=(10, 10, 11, 11), key_map=KEYS) == []


@pytest.mark.parametrize("window, expected", [
    ("2008-01-01/..", ["AST_20100815", "AST_20150620"]),
    ("../2010-08-15", ["AST_20050701", "AST_20100815"]),  # bare end date includes that day
    ("2005-07-01T14:00:00Z", ["AST_20050701"]),
    ("2011-01-01/2014-12-31", []),
])
def test_datetime_filter(catalog: Path, window: str, expected: list[str]) -> None:
    assert [it.id for it in local_stac_items(catalog, datetime=window, key_map=KEYS)] == expected


@pytest.mark.parametrize("window", ["2010/2011/2012", "yesterday/..", "2015-01-01/2010-01-01"])
def test_bad_datetime_filter_raises(catalog: Path, window: str) -> None:
    with pytest.raises(ValueError):
        local_stac_items(catalog, datetime=window, key_map=KEYS)


def test_order_by_sets_priority(catalog: Path) -> None:
    newest_first = {**KEYS, "order": {"by": "datetime", "descending": True}}
    assert [it.id for it in local_stac_items(catalog, key_map=newest_first)] == [
        "AST_20150620", "AST_20100815", "AST_20050701",
    ]
    clearest_first = {**KEYS, "order": {"by": "eo:cloud_cover"}}
    paths = local_stac_dem_paths(catalog, key_map=clearest_first)
    assert [Path(p).name for p in paths] == ["AST_20100815_Z.tif", "AST_20050701_Z.tif", "AST_20150620_Z.tif"]
    assert all(Path(p).is_absolute() for p in paths)


def test_items_without_order_value_go_last(catalog: Path) -> None:
    doc = edit_item(catalog, "AST_20100815")
    del doc["properties"]["eo:cloud_cover"]
    edit_item(catalog, "AST_20100815", properties=doc["properties"])
    ids = [it.id for it in local_stac_items(catalog, key_map={**KEYS, "order": {"by": "eo:cloud_cover"}})]
    assert ids[-1] == "AST_20100815"


def test_image_paths_follow_dem_order(catalog: Path) -> None:
    keys = {**KEYS, "order": {"by": "datetime", "descending": True}}
    images = local_stac_image_paths(catalog, key_map=keys)
    assert [Path(p).name for p in images] == [
        "AST_20150620_V123.tif", "AST_20100815_V123.tif", "AST_20050701_V123.tif",
    ]
    with pytest.raises(ValueError, match="assets.image"):
        local_stac_image_paths(catalog, key_map={"assets": {"dem": "DEM"}})


def test_item_accessors(catalog: Path) -> None:
    [item] = local_stac_items(catalog, datetime="2010-08-15T14:00:00Z", key_map=KEYS)
    assert item.epsg == 32622
    assert item.datetime.year == 2010
    assert item.bbox == (-50.4, 69.1, -50.0, 69.5)
    assert item.asset_href("missing") is None


def test_invalid_catalog_raises_by_default(catalog: Path) -> None:
    edit_item(catalog, "AST_20100815", bbox=None)
    with pytest.raises(StacValidationError, match="missing-bbox"):
        local_stac_items(catalog, key_map=KEYS)


def test_skip_drops_only_the_invalid_items(catalog: Path, caplog: pytest.LogCaptureFixture) -> None:
    edit_item(catalog, "AST_20100815", bbox=None)
    (catalog.parent / "strips/AST_20150620/AST_20150620_Z.tif").unlink()
    ids = [it.id for it in local_stac_items(catalog, key_map=KEYS, on_invalid="skip")]
    assert ids == ["AST_20050701"]
    assert "Skipping 2 invalid item(s)" in caplog.text


def test_skip_still_raises_for_catalog_level_errors(catalog: Path) -> None:
    with pytest.raises(StacValidationError, match="key-map-unmatched"):
        local_stac_items(catalog, key_map={"assets": {"dem": "elevation"}}, on_invalid="skip")
    with pytest.raises(ValueError, match="on_invalid"):
        local_stac_items(catalog, key_map=KEYS, on_invalid="ignore")


def test_projected_bounds_are_reprojected(catalog: Path) -> None:
    pytest.importorskip("rasterio")
    from rasterio.warp import transform_bounds

    utm = transform_bounds("EPSG:4326", "EPSG:32622", -48.9, 69.7, -48.7, 69.9)
    ids = [it.id for it in local_stac_items(catalog, bounds=utm, bbox_crs="EPSG:32622", key_map=KEYS)]
    assert ids == ["AST_20150620"]


# ---------------------------------------------------------------------------
# Loading DEMs and the CLI (rasterio)
# ---------------------------------------------------------------------------

def _write_strip(path: Path, bbox: list[float], value: float) -> None:
    """Write a constant-valued EPSG:4326 strip DEM covering ``bbox``."""
    import rasterio
    from rasterio.transform import from_bounds

    data = np.full((40, 40), value, dtype=np.float32)
    data[:2, :2] = -9999  # a nodata corner
    with rasterio.open(
        path, "w", driver="GTiff", height=40, width=40, count=1, dtype="float32",
        crs="EPSG:4326", transform=from_bounds(*bbox, 40, 40), nodata=-9999,
    ) as dst:
        dst.write(data, 1)


@pytest.fixture
def raster_catalog(catalog: Path) -> Path:
    """The default catalog with real GeoTIFF strips (value = strip year)."""
    pytest.importorskip("rasterio")
    for strip_id, spec in _STRIPS.items():
        _write_strip(catalog.parent / "strips" / strip_id / f"{strip_id}_Z.tif", spec["bbox"], float(strip_id[4:8]))
    return catalog


def test_local_stac_dem_merges_in_priority_order(raster_catalog: Path) -> None:
    aoi = (-50.35, 69.15, -50.25, 69.35)  # inside both overlapping strips
    for descending, winner in ((True, 2010.0), (False, 2005.0)):
        keys = {**KEYS, "order": {"by": "datetime", "descending": descending}}
        dem, cellsize, transform, crs = local_stac.local_stac_dem(raster_catalog, aoi, key_map=keys)
        assert np.nanmax(dem) == np.nanmin(dem) == winner
        assert cellsize > 0 and str(crs) == "EPSG:4326"


def test_local_stac_dem_no_match_raises(raster_catalog: Path) -> None:
    with pytest.raises(ValueError, match="No tiles in local STAC"):
        local_stac.local_stac_dem(raster_catalog, (10, 10, 11, 11), key_map=KEYS)


def test_cli_validate_exit_codes(catalog: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    keys = tmp_path / "keys.toml"
    keys.write_text('[assets]\ndem = "DEM"\n')
    assert cli_main(["stac", "validate", str(catalog), "--key-map", str(keys), "--engine", "builtin"]) == 0
    assert "OK" in capsys.readouterr().out
    assert cli_main(["stac", "validate", str(catalog), "--engine", "builtin"]) == 1
    assert "INVALID" in capsys.readouterr().out


def test_cli_fetch_writes_geotiff(raster_catalog: Path, tmp_path: Path) -> None:
    import rasterio

    keys = tmp_path / "keys.json"
    keys.write_text(json.dumps(KEYS))
    out = tmp_path / "merged.tif"
    argv = ["stac", "fetch", str(raster_catalog), "-50.35", "69.15", "-50.25", "69.35",
            "--key-map", str(keys), "--out", str(out)]
    assert cli_main(argv) == 0
    with rasterio.open(out) as src:
        assert src.crs.to_epsg() == 4326 and src.read(1).size > 0


def test_cli_fetch_reports_invalid_catalog(catalog: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("rasterio")
    assert cli_main(["stac", "fetch", str(catalog), "-51", "69", "-50", "70"]) == 2
    assert "missing-dem-asset" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Real schema engines (only when installed; may download schemas)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("engine", ["rustac", "stac-validator"])
def test_real_engine_accepts_valid_and_rejects_invalid(
    catalog: Path, engine: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.undo()  # restore real engine discovery
    try:
        local_stac._pick_engine(engine)
    except ImportError:
        pytest.skip(f"{engine} not installed")
    item = catalog.parent / "strips/AST_20100815/AST_20100815.json"
    try:
        result = local_stac._schema_issues([item], engine)
    except Exception as exc:  # pragma: no cover - offline schema fetch
        pytest.skip(f"{engine} unavailable: {exc}")
    if any(i.code == "schema-engine-failed" for i in result):
        pytest.skip(f"{engine} could not run (offline?)")
    assert result == []
    doc = json.loads(item.read_text())
    doc["properties"]["datetime"] = 5
    item.write_text(json.dumps(doc))
    assert [i.code for i in local_stac._schema_issues([item], engine)] == ["schema-invalid"]
