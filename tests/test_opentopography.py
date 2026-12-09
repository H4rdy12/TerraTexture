"""
Tests for :mod:`TerraTexture.opentopography`: catalog browsing and caching.

No test touches the network. Catalog requests go through
``opentopography._http_get_json``, patched here to serve
``tests/data/opentopography/recorded_responses.json`` -- real responses
recorded from OpenTopography's catalog, with each item's tile list
trimmed to a few tiles but its footprint geometry kept exactly as
published. The recorded datasets cover every structural variant seen in
the live catalog:

- ``SRTM_GL1``: global, one product (``srtm``), GeoTIFF tiles, a
  207-polygon footprint.
- ``AK05_Pavlis``: lidar, ``be`` + ``hh``, UTM, a sparse 5-polygon
  footprint inside a large bbox.
- ``SONOMA_LIDAR``: eight variants including ESRI-grid (``.adf``)
  products and non-elevation ones; State Plane feet.
- ``AZ12_USFS``: elevation plus intensity / canopy products.
- ``GEBCOIceTopo``: single product whose item has no variant code.

Reading rasters is tested separately in
``tests/test_opentopography_read.py`` (needs rasterio).

Examples:
    Run just this file::

        pytest tests/test_opentopography.py -v
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("requests")

from TerraTexture import opentopography as ot  # noqa: E402
from TerraTexture.opentopography import (  # noqa: E402
    OTDataset,
    OTProduct,
    _classify,
    _footprint_intersects,
    get_dataset,
    list_datasets,
    list_products,
    select_product,
)
from TerraTexture.sources import STACError  # noqa: E402


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_STAC = "https://portal.opentopography.org/stac/"
_MONTEREY = (-121.8, 36.5, -121.6, 36.7)

# Boxes inside AZ12_USFS's bbox: one on the survey, one in an unsurveyed
# gap (found by sampling the recorded footprint).
_AZ12_ON_SURVEY = (-112.1825, 36.3351, -112.1805, 36.3371)
_AZ12_IN_GAP = (-112.3861, 36.1552, -112.3841, 36.1572)


# ---------------------------------------------------------------------------
# Helpers (the ``catalog`` fixture lives in conftest.py)
# ---------------------------------------------------------------------------

def _product(code: str, kind: str, dataset: str = "X") -> OTProduct:
    """
    Build a minimal product for selection tests.

    Args:
        code (str): Variant code.
        kind (str): Product kind.
        dataset (str): Dataset name.

    Returns:
        OTProduct: The product.
    """
    return OTProduct(
        dataset=dataset, code=code, title=f"{dataset} - {code}", kind=kind,
        file_format="geotiff", n_tiles=1, bbox=(0.0, 0.0, 1.0, 1.0),
        url=f"https://x/{code}.json", vrt_url=None,
    )


# ---------------------------------------------------------------------------
# list_datasets
# ---------------------------------------------------------------------------

def test_list_datasets_parses_recorded_catalog(catalog: Any) -> None:
    """Every openly licensed collection parses, sorted by name, with its metadata."""
    datasets = list_datasets()

    # AZ12_USFS and SONOMA_LIDAR are "Not Provided", so they're left out.
    assert [d.name for d in datasets] == ["AK05_Pavlis", "GEBCOIceTopo", "SRTM_GL1"]
    srtm = datasets[-1]
    assert srtm.title == "Shuttle Radar Topography Mission (SRTM GL1) Global 30m"
    assert srtm.ot_id == "OTSRTM.082015.4326.1"
    assert srtm.epsg_hint == 4326
    assert srtm.doi and srtm.citation
    assert srtm.license == "Public domain (NASA)" and srtm.is_open  # catalog says "Not Provided"
    assert srtm.landing_page.startswith("https://portal.opentopography.org/raster")
    assert srtm.product_urls == (f"{_STAC}items/SRTM_GL1_srtm.json",)


def test_list_datasets_filters_by_aoi(catalog: Any) -> None:
    """Only datasets whose extent covers the AOI come back."""
    names = [d.name for d in list_datasets(aoi=_MONTEREY)]

    assert names == ["GEBCOIceTopo", "SRTM_GL1"]


def test_list_datasets_aoi_in_projected_crs(catalog: Any) -> None:
    """An AOI in another CRS is reprojected before filtering."""
    pytest.importorskip("rasterio")
    # Monterey in UTM 10N.
    names = [d.name for d in list_datasets(aoi=(600000, 4040000, 610000, 4050000), aoi_crs="EPSG:32610")]

    assert "SRTM_GL1" in names and "AK05_Pavlis" not in names


def test_list_datasets_skips_broken_collection(
    catalog: Any, caplog: pytest.LogCaptureFixture,
) -> None:
    """A collection that 404s or lacks an extent is skipped with a warning."""
    root = catalog.docs[ot.CATALOG_URL]
    root["links"] += [
        {"rel": "child", "href": f"{_STAC}GONE_collection.json"},
        {"rel": "child", "href": f"{_STAC}NOEXTENT_collection.json"},
    ]
    catalog.docs[f"{_STAC}NOEXTENT_collection.json"] = {"id": "x", "links": []}

    with caplog.at_level(logging.WARNING):
        names = [d.name for d in list_datasets()]

    assert len(names) == 3
    assert "GONE_collection.json" in caplog.text
    assert "no usable extent" in caplog.text


def test_list_datasets_rejects_bad_aoi(catalog: Any) -> None:
    """A malformed AOI fails before any request."""
    with pytest.raises(ValueError, match="aoi"):
        list_datasets(aoi=(1, 1, 0, 0))
    assert catalog.calls == []


def test_empty_root_catalog_raises(catalog: Any) -> None:
    """A root with no child links is an error, not an empty list."""
    catalog.docs[ot.CATALOG_URL] = {"links": []}

    with pytest.raises(STACError, match="lists no datasets"):
        list_datasets()


# ---------------------------------------------------------------------------
# get_dataset
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["SRTM_GL1", "srtm_gl1", "SRTM GL1", "srtm-gl1"])
def test_get_dataset_by_name_fetches_only_what_it_needs(
    catalog: Any, name: str,
) -> None:
    """A name lookup needs the root and that one collection, nothing else."""
    dataset = get_dataset(name)

    assert dataset.name == "SRTM_GL1"
    assert catalog.calls == [ot.CATALOG_URL, f"{_STAC}SRTM_GL1_collection.json"]


@pytest.mark.parametrize("key", [
    "OTSRTM.082015.4326.1",
    "Shuttle Radar Topography Mission (SRTM GL1) Global 30m",
    f"{_STAC}SRTM_GL1_collection.json",
])
def test_get_dataset_by_id_title_or_url(catalog: Any, key: str) -> None:
    """OpenTopography ids, exact titles and URLs all resolve."""
    assert get_dataset(key).name == "SRTM_GL1"


def test_get_dataset_passes_dataset_through(catalog: Any) -> None:
    """An OTDataset is returned unchanged without requests."""
    dataset = get_dataset("SRTM_GL1")
    catalog.calls.clear()

    assert get_dataset(dataset) is dataset
    assert catalog.calls == []


def test_get_dataset_unknown_suggests_close_names(catalog: Any) -> None:
    """An unknown name lists likely candidates."""
    with pytest.raises(ValueError, match="Did you mean: .*SRTM_GL1"):
        get_dataset("SRTM")


def test_get_dataset_unknown_without_suggestions(catalog: Any) -> None:
    """With nothing close, the message still points at list_datasets()."""
    with pytest.raises(ValueError, match=r"No OpenTopography dataset matches 'zzzz'\. See list_datasets\(\) for all 3"):
        get_dataset("zzzz")


# ---------------------------------------------------------------------------
# Open licences only
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("license, is_open", [
    ("CC BY 4.0", True),
    ("CC-BY-SA 4.0", True),
    ("CC0 1.0", True),
    ("Public domain (USGS)", True),
    ("Open Government Licence - Canada", True),
    ("EOSDIS Data Use Policy", True),
    ("© DLR e.V. 2010-2014 ... provided under COPERNICUS by the European Union and ESA", True),
    ("Not Provided", False),
    ("", False),
    ("unknown", False),
    ("JAXA terms of use", False),
])
def test_is_open_license(license: str, is_open: bool) -> None:
    assert ot.is_open_license(license) is is_open


@pytest.mark.parametrize("name", ["SONOMA_LIDAR", "AZ12_USFS"])
def test_unlicensed_datasets_are_blocked(catalog: Any, name: str) -> None:
    """get_dataset, list_products and fetch_dem all refuse non-open data."""
    for call in (lambda: get_dataset(name), lambda: list_products(name),
                 lambda: ot.fetch_dem(name, (-121.8, 36.5, -121.6, 36.7))):
        with pytest.raises(ot.NotOpenDataError, match="not openly licensed"):
            call()


def test_unlicensed_dataset_object_is_blocked() -> None:
    """Passing an OTDataset doesn't bypass the check."""
    dataset = OTDataset(
        name="X", title="X", ot_id="x", bbox=(0, 0, 1, 1), license="Not Provided", doi=None,
        citation=None, url="https://x", landing_page=None, product_urls=(),
    )
    with pytest.raises(ot.NotOpenDataError):
        get_dataset(dataset)


def test_license_override_opens_nasa_data(catalog: Any) -> None:
    srtm = get_dataset("SRTM_GL1")
    assert srtm.license == "Public domain (NASA)"
    assert srtm.attribution == "NASA SRTM GL1, via OpenTopography"


def test_free_to_use_terms_count_as_open() -> None:
    """AW3D30 has no open licence, but JAXA's free-to-use terms are recorded."""
    aw3d30 = OTDataset(
        name="AW3D30", title="ALOS World 3D - 30m", ot_id="x", bbox=(0, 0, 1, 1),
        license=ot.LICENSE_OVERRIDES["AW3D30"], doi=None, citation=None, url="https://x",
        landing_page=None, product_urls=(),
    )
    assert not ot.is_open_license(aw3d30.license)
    assert aw3d30.is_open
    assert get_dataset(aw3d30) is aw3d30
    assert aw3d30.attribution.startswith("\u00a9JAXA")


def test_default_attribution_names_dataset_and_licence() -> None:
    dataset = OTDataset(
        name="AK05_Pavlis", title="t", ot_id="x", bbox=(0, 0, 1, 1), license="CC BY 4.0", doi=None,
        citation=None, url="https://x", landing_page=None, product_urls=(),
    )
    assert dataset.attribution == "AK05_Pavlis, via OpenTopography (CC BY 4.0)"


def test_license_status_and_catalog_transparency(catalog: Any) -> None:
    """Each dataset records how it was classified and what the catalog said."""
    overview = {ds.name: (ds, products) for ds, products in ot.catalog_overview()}

    assert set(overview) == {"AK05_Pavlis", "AZ12_USFS", "GEBCOIceTopo", "SONOMA_LIDAR", "SRTM_GL1"}
    assert overview["AK05_Pavlis"][0].license_status == "open"
    assert overview["SONOMA_LIDAR"][0].license_status == "blocked"
    srtm = overview["SRTM_GL1"][0]
    assert srtm.license_status == "publisher-open"
    assert srtm.catalog_license == "Not Provided" and srtm.license == "Public domain (NASA)"
    assert ("National Center for Airborne Laser Mapping", "Collector") in overview["AK05_Pavlis"][0].providers
    assert all(name != "OpenTopography" for ds, _ in overview.values() for name, _ in ds.providers)
    assert len(overview["SONOMA_LIDAR"][1]) == 8  # blocked datasets still list their products


def test_jaxa_terms_are_free_to_use_status() -> None:
    dataset = OTDataset(
        name="AW3D30", title="t", ot_id="x", bbox=(0, 0, 1, 1), license=ot.LICENSE_OVERRIDES["AW3D30"],
        doi=None, citation=None, url="https://x", landing_page=None, product_urls=(),
    )
    assert dataset.license_status == "free-to-use"


def test_copernicus_attribution_is_the_required_notice() -> None:
    assert "provided under COPERNICUS by the European Union and ESA" in ot.ATTRIBUTION_OVERRIDES["COP30"]


# ---------------------------------------------------------------------------
# list_products
# ---------------------------------------------------------------------------

def test_list_products_classifies_every_sonoma_variant(catalog: Any, licensed_fixtures: None) -> None:
    """Codes, kinds, formats and tile counts come out right for all 8 variants."""
    products = {p.code: p for p in list_products("SONOMA_LIDAR")}

    assert {code: p.kind for code, p in products.items()} == {
        "be": "dtm", "hb": "dtm", "hh": "dsm", "cd": "vegetation", "vh": "vegetation",
        "ia": "intensity", "in": "intensity", "iv": "intensity",
    }
    assert products["be"].file_format == "esri-grid"
    assert products["ia"].file_format == "geotiff"
    # 3 recorded grids, each several .adf files, count as 3 tiles.
    assert products["be"].n_tiles == 3
    assert products["be"].vrt_url.endswith("/SONOMA_LIDAR_be.vrt")
    assert products["be"].is_elevation and not products["ia"].is_elevation
    assert products["be"].footprint["type"] == "MultiPolygon"


def test_list_products_single_product_without_code(catalog: Any) -> None:
    """GEBCO's item is named after the dataset; its title gives the kind."""
    (product,) = list_products("GEBCOIceTopo")

    assert product.code == "GEBCOIceTopo"
    assert product.kind == "dem"
    assert product.file_format == "geotiff"


def test_list_products_global_dataset(catalog: Any) -> None:
    """SRTM's one product is a DEM with its footprint and VRT."""
    (product,) = list_products("SRTM_GL1")

    assert (product.code, product.kind, product.file_format) == ("srtm", "dem", "geotiff")
    assert product.vrt_url.endswith("SRTM_GL1_srtm.vrt")
    assert product.n_tiles == 4


def test_list_products_dataset_without_items(catalog: Any) -> None:
    """A collection with no item links is reported clearly."""
    url = f"{_STAC}SRTM_GL1_collection.json"
    catalog.docs[url]["links"] = [link for link in catalog.docs[url]["links"] if link["rel"] != "item"]

    with pytest.raises(ValueError, match="lists no products"):
        list_products("SRTM_GL1")


# ---------------------------------------------------------------------------
# select_product
# ---------------------------------------------------------------------------

def test_select_auto_prefers_bare_earth(catalog: Any, licensed_fixtures: None) -> None:
    """With be, hb and hh available, auto picks be."""
    assert select_product(list_products("SONOMA_LIDAR")).code == "be"
    assert select_product(list_products("AK05_Pavlis")).code == "be"


@pytest.mark.parametrize("available, expected", [
    ([("hh", "dsm"), ("hb", "dtm")], "hb"),
    ([("hh", "dsm"), ("in", "intensity")], "hh"),
    ([("global", "dem"), ("hh", "dsm")], "global"),
    ([("ws", "water-surface"), ("ba", "bathymetry")], "ba"),
])
def test_select_auto_preference_order(available: list[tuple[str, str]], expected: str) -> None:
    """DTM > DEM > DSM > bathymetry > water surface."""
    products = [_product(code, kind) for code, kind in available]

    assert select_product(products).code == expected


def test_select_auto_without_elevation_lists_products() -> None:
    """auto refuses to pick intensity / imagery, naming what exists."""
    products = [_product("ia", "intensity"), _product("op", "orthophoto")]

    with pytest.raises(ValueError, match=r"no elevation product.*ia \(intensity\), op \(orthophoto\)"):
        select_product(products)


@pytest.mark.parametrize("wanted, expected", [
    ("HH", "hh"), ("dsm", "hh"), ("x - ia", "ia"), ("intensity", "ia"),
])
def test_select_by_code_kind_or_title(wanted: str, expected: str) -> None:
    """Explicit choices match code, then kind, then title (any case)."""
    products = [_product("be", "dtm"), _product("hh", "dsm"), _product("ia", "intensity")]

    assert select_product(products, wanted).code == expected


def test_select_unknown_product_lists_available() -> None:
    """A product that doesn't exist names the ones that do."""
    with pytest.raises(ValueError, match=r"no product 'zz'.*be \(dtm\)"):
        select_product([_product("be", "dtm")], "zz")


# ---------------------------------------------------------------------------
# Classification and footprints
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("code, title, expected", [
    ("be", "anything", "dtm"),
    ("zz", "Survey - Bare Earth", "dtm"),
    ("zz", "Survey - Intensity DSM", "intensity"),
    ("zz", "Survey - DSM", "dsm"),
    ("zz", "GEBCO Ice Surface Topography", "dem"),
    ("zz", "Survey - Something New", "unknown"),
])
def test_classify(code: str, title: str, expected: str) -> None:
    """Known codes win; otherwise title patterns apply in priority order."""
    assert _classify(code, title) == expected


def test_product_intersects_uses_real_footprint(catalog: Any, licensed_fixtures: None) -> None:
    """A box inside the bbox but in an unsurveyed gap is not covered."""
    be = select_product(list_products("AZ12_USFS"), "be")

    assert be.intersects(_AZ12_ON_SURVEY)
    assert not be.intersects(_AZ12_IN_GAP)
    assert not be.intersects(_MONTEREY)


def test_footprint_box_containing_whole_polygon() -> None:
    """A box larger than the footprint overlaps it (vertex-in-box case)."""
    square = {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]}

    assert _footprint_intersects(square, (-5, -5, 5, 5))


def test_footprint_box_inside_polygon() -> None:
    """A box wholly inside the footprint overlaps it (corner-in-polygon case)."""
    square = {"type": "Polygon", "coordinates": [[[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]]}

    assert _footprint_intersects(square, (4, 4, 5, 5))


def test_footprint_edges_crossing() -> None:
    """A thin box crossing a thin footprint overlaps (edge-crossing case)."""
    vertical = {"type": "Polygon", "coordinates": [[[4, -10], [5, -10], [5, 10], [4, 10], [4, -10]]]}

    assert _footprint_intersects(vertical, (-10, -1, 10, 1))


def test_footprint_hole_excludes_box() -> None:
    """A box inside a hole is outside the footprint."""
    donut = {"type": "Polygon", "coordinates": [
        [[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]],
        [[3, 3], [7, 3], [7, 7], [3, 7], [3, 3]],
    ]}

    assert not _footprint_intersects(donut, (4, 4, 6, 6))
    assert _footprint_intersects(donut, (1, 1, 2, 2))


def test_footprint_multipolygon_and_unknown_geometry() -> None:
    """Any part of a MultiPolygon counts; unknown geometry can't rule out."""
    parts = {"type": "MultiPolygon", "coordinates": [
        [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]],
        [[[20, 20], [21, 20], [21, 21], [20, 21], [20, 20]]],
    ]}

    assert _footprint_intersects(parts, (20.2, 20.2, 20.4, 20.4))
    assert not _footprint_intersects(parts, (10, 10, 11, 11))
    assert _footprint_intersects(None, (10, 10, 11, 11))
    assert _footprint_intersects({"type": "Point", "coordinates": [0, 0]}, (10, 10, 11, 11))


@pytest.mark.parametrize("hrefs, expected", [
    (["a.tif", "b.TIFF"], "geotiff"),
    (["g/hdr.adf", "g/w001001.adf"], "esri-grid"),
    (["a.flt"], "esri-float-grid"),
    (["a.img"], "erdas-imagine"),
    (["a.asc"], "ascii-grid"),
    (["a.grd"], "grd"),
    (["a.tif", "b.img"], "mixed"),
    (["a.tif", "b.xyz"], "unknown"),
    ([], "unknown"),
])
def test_file_format(hrefs: list[str], expected: str) -> None:
    """Every extension in the catalog maps to a format; anything else is flagged."""
    assert ot._file_format([{"href": f"https://x/{h}"} for h in hrefs]) == expected


def test_data_assets_drop_bboxless_sidecars() -> None:
    """A .grd listed as data beside a .flt tile (MT16_Ackerman) isn't a tile."""
    item = {"assets": {
        "t.flt": {"href": "https://x/t.flt", "roles": ["data"], "bbox": [0, 0, 1, 1]},
        "t.grd": {"href": "https://x/t.grd", "roles": ["data"]},
        "p.vrt": {"href": "https://x/p.vrt", "roles": ["metadata"]},
    }}

    assert [a["href"] for a in ot._data_assets(item)] == ["https://x/t.flt"]


def test_data_assets_keep_tiles_when_none_have_bbox() -> None:
    """If no tile has a bbox, nothing is dropped (they can't be told apart)."""
    item = {"assets": {"a": {"href": "https://x/a.tif"}, "b": {"href": "https://x/b.tif"}}}

    assert len(ot._data_assets(item)) == 2


@pytest.mark.parametrize("href, expected", [
    ("https://h/r/TCDWY_be/MUNGER MOUNTAIN.img", "https://h/r/TCDWY_be/MUNGER%20MOUNTAIN.img"),
    ("https://h/r/MUNGER%20MOUNTAIN.img", "https://h/r/MUNGER%20MOUNTAIN.img"),
    ("https://h/r/g/hdr.adf", "https://h/r/g/hdr.adf"),
    ("/local/dir with space/a.tif", "/local/dir with space/a.tif"),
])
def test_quote_url(href: str, expected: str) -> None:
    """Spaces are encoded once; existing escapes and local paths are untouched."""
    assert ot._quote_url(href) == expected


def test_tile_href_esri_grid_and_spaces() -> None:
    """ESRI grids open via hdr.adf; URLs are encoded."""
    assert ot._tile_href("https://h/a b/w001001.adf") == "https://h/a%20b/hdr.adf"


def test_gdal_env_per_format() -> None:
    """Only GeoTIFFs get EMPTY_DIR; sidecar formats must be allowed to probe."""
    assert ot._gdal_env("geotiff")["GDAL_DISABLE_READDIR_ON_OPEN"] == "EMPTY_DIR"
    for fmt in ("esri-float-grid", "erdas-imagine", "ascii-grid", "grd", "esri-grid", "unknown"):
        assert ot._gdal_env(fmt)["GDAL_DISABLE_READDIR_ON_OPEN"] == "TRUE"


def test_gdal_env_aborts_stalled_transfers() -> None:
    """Every format gets stall detection, so a dead connection can't hang a read for hours."""
    for fmt in ("geotiff", "esri-grid"):
        env = ot._gdal_env(fmt)
        assert env["GDAL_HTTP_LOW_SPEED_TIME"] == "60" and env["GDAL_HTTP_LOW_SPEED_LIMIT"] == "1024"
        assert env["GDAL_HTTP_CONNECTTIMEOUT"] == "30"


def test_epsg_hint_absent() -> None:
    """Ids without a numeric third field give no hint."""
    dataset = OTDataset(
        name="X", title="X", ot_id="weird", bbox=(0, 0, 1, 1), license="", doi=None,
        citation=None, url="u", landing_page=None, product_urls=(),
    )

    assert dataset.epsg_hint is None


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------

def test_disk_cache_serves_later_sessions(catalog: Any) -> None:
    """After one fetch, a new session (empty memory cache) needs no requests."""
    list_products("SRTM_GL1")
    ot._memory_cache.clear()
    catalog.calls.clear()

    list_products("SRTM_GL1")

    assert catalog.calls == []


def test_refresh_bypasses_cache(catalog: Any) -> None:
    """refresh=True re-fetches everything it touches."""
    get_dataset("SRTM_GL1")
    catalog.calls.clear()

    get_dataset("SRTM_GL1", refresh=True)

    assert catalog.calls == [ot.CATALOG_URL, f"{_STAC}SRTM_GL1_collection.json"]


def test_expired_cache_is_refetched(catalog: Any) -> None:
    """Files older than the TTL are ignored."""
    get_dataset("SRTM_GL1")
    ot._memory_cache.clear()
    old = time.time() - ot._CACHE_TTL_S - 10
    for path in Path(os.environ["TERRATEXTURE_CACHE_DIR"]).glob("*.json"):
        os.utime(path, (old, old))
    catalog.calls.clear()

    get_dataset("SRTM_GL1")

    assert len(catalog.calls) == 2


def test_corrupt_cache_file_is_ignored(catalog: Any) -> None:
    """A truncated cache file is re-fetched, not an error."""
    get_dataset("SRTM_GL1")
    ot._memory_cache.clear()
    for path in Path(os.environ["TERRATEXTURE_CACHE_DIR"]).glob("*.json"):
        path.write_text("{not json")

    assert get_dataset("SRTM_GL1").name == "SRTM_GL1"


def test_empty_cache_env_disables_disk_cache(
    catalog: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """TERRATEXTURE_CACHE_DIR='' keeps everything in memory only."""
    monkeypatch.setenv("TERRATEXTURE_CACHE_DIR", "")
    get_dataset("SRTM_GL1")

    assert not (tmp_path / "cache").exists()


def test_clear_cache(catalog: Any) -> None:
    """clear_cache() empties memory and disk."""
    get_dataset("SRTM_GL1")
    ot.clear_cache()

    assert ot._memory_cache == {}
    assert list(Path(os.environ["TERRATEXTURE_CACHE_DIR"]).glob("*.json")) == []


def test_unwritable_cache_dir_still_works(
    catalog: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """If the cache can't be written, requests still succeed."""
    blocker = tmp_path / "file"
    blocker.write_text("x")
    monkeypatch.setenv("TERRATEXTURE_CACHE_DIR", str(blocker / "sub"))

    assert get_dataset("SRTM_GL1").name == "SRTM_GL1"
