"""
Tests for :func:`TerraTexture.opentopography.fetch_dem` (needs rasterio).

Catalog requests are served by the ``catalog`` fixture (conftest.py).
For real reads, each test registers a small *local* product in that
catalog: GeoTIFF tiles written to ``tmp_path`` plus a hand-written GDAL
VRT over them, mirroring how OpenTopography publishes its products
(tiles with lon/lat bboxes + one ``.vrt`` with ``roles: ["metadata"]``).
ESRI-grid products can't be written by GDAL, so that path is tested
against the recorded Sonoma catalog with the tile loader stubbed out.

Kept separate from ``tests/test_opentopography.py`` because of the
module-level ``importorskip("rasterio")`` (see CONTRIBUTING.md).

Examples:
    Run just this file::

        pytest tests/test_opentopography_read.py -v
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
pytest.importorskip("requests")

from affine import Affine  # noqa: E402
from rasterio.crs import CRS  # noqa: E402
from rasterio.transform import from_origin  # noqa: E402
from rasterio.warp import transform_bounds  # noqa: E402

import TerraTexture.io as tt_io  # noqa: E402
from TerraTexture import opentopography as ot  # noqa: E402
from TerraTexture.opentopography import (  # noqa: E402
    _mask_invalid,
    _normalise_unit,
    fetch_dem,
    list_products,
    select_product,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_STAC = "https://portal.opentopography.org/stac/"
_FLOAT32_MIN = -3.4028234663852886e38

# (crs, top-left origin, pixel size) per test CRS. Each tile is 10 x 10.
_GRIDS = {
    "EPSG:32610": ((500000.0, 4000100.0), 10.0),           # UTM 10N, metres
    "EPSG:2871": ((6500000.0, 2000100.0), 10.0),           # CA State Plane II, US feet
    "EPSG:4326": ((-121.0, 37.0), 0.001),                  # lon/lat
}


# ---------------------------------------------------------------------------
# Building local products
# ---------------------------------------------------------------------------

def _write_tile(path: Path, data: np.ndarray, crs: str, origin: tuple[float, float], res: float) -> None:
    """
    Write one float32 tile with nodata -9999 (GeoTIFF, or ESRI ``.flt`` + ``.hdr``).

    Args:
        path (Path): Output path.
        data (np.ndarray): 2-D values.
        crs (str): Tile CRS.
        origin (tuple[float, float]): Top-left corner ``(x, y)``.
        res (float): Pixel size.

    Returns:
        None
    """
    driver = "EHdr" if path.suffix == ".flt" else "GTiff"
    with rasterio.open(
        path, "w", driver=driver, width=data.shape[1], height=data.shape[0], count=1,
        dtype="float32", crs=crs, transform=from_origin(origin[0], origin[1], res, res), nodata=-9999.0,
    ) as dst:
        dst.write(data.astype(np.float32), 1)


def _write_vrt(
    path: Path, tiles: list[str], crs: str, origin: tuple[float, float], res: float,
    unit_type: str | None = None,
) -> None:
    """
    Write a GDAL VRT placing 10 x 10 tiles side by side, as OpenTopography does.

    Args:
        path (Path): Output path.
        tiles (list[str]): Tile file names (relative to the VRT), left to right.
        crs (str): CRS of the mosaic.
        origin (tuple[float, float]): Top-left corner ``(x, y)``.
        res (float): Pixel size.
        unit_type (str | None): Band ``UnitType`` to declare, if any.

    Returns:
        None
    """
    sources = "".join(
        f"""<ComplexSource><SourceFilename relativeToVRT="1">{name}</SourceFilename>
        <SourceBand>1</SourceBand><SrcRect xOff="0" yOff="0" xSize="10" ySize="10"/>
        <DstRect xOff="{10 * i}" yOff="0" xSize="10" ySize="10"/><NODATA>-9999</NODATA></ComplexSource>"""
        for i, name in enumerate(tiles)
    )
    unit = f"<UnitType>{unit_type}</UnitType>" if unit_type else ""
    path.write_text(f"""<VRTDataset rasterXSize="{10 * len(tiles)}" rasterYSize="10">
  <SRS>{CRS.from_user_input(crs).to_wkt()}</SRS>
  <GeoTransform>{origin[0]}, {res}, 0, {origin[1]}, 0, {-res}</GeoTransform>
  <VRTRasterBand dataType="Float32" band="1"><NoDataValue>-3.4028235e+38</NoDataValue>{unit}{sources}</VRTRasterBand>
</VRTDataset>""")


def _bbox_polygon(bbox: tuple[float, ...]) -> dict[str, Any]:
    """
    Return a GeoJSON polygon covering ``bbox``.

    Args:
        bbox (tuple[float, ...]): ``(w, s, e, n)``.

    Returns:
        dict[str, Any]: GeoJSON Polygon.
    """
    w, s, e, n = bbox
    return {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]}


def _add_product(
    catalog: Any,
    tmp_path: Path,
    crs: str = "EPSG:32610",
    code: str = "be",
    title: str = "LOCAL - DTM",
    values: tuple[float, float] = (100.0, 200.0),
    vrt: str = "ok",
    footprint: str = "all",
    unit_type: str | None = None,
    tile_a: np.ndarray | None = None,
    ext: str = ".tif",
) -> dict[str, Any]:
    """
    Register a two-tile local product ``LOCAL/<code>`` in the catalog.

    Tile A covers the left 10 x 10 pixels, tile B the right; the VRT
    mosaics both.

    Args:
        catalog (Any): The ``catalog`` fixture.
        tmp_path (Path): Where to write rasters.
        crs (str): Key of :data:`_GRIDS`.
        code (str): Product code.
        title (str): Product title.
        values (tuple[float, float]): Fill values for tiles A and B.
        vrt (str): ``"ok"``, ``"missing"`` (no VRT asset) or ``"broken"``
            (VRT asset pointing at a non-existent file).
        footprint (str): ``"all"`` (both tiles) or ``"a"`` (tile A only).
        unit_type (str | None): Band unit to declare in the VRT.
        tile_a (np.ndarray | None): Custom data for tile A.
        ext (str): Tile extension: ``".tif"`` or ``".flt"`` (ESRI float
            grid with a ``.hdr`` sidecar the item doesn't list).

    Returns:
        dict[str, Any]: ``native`` bounds of each tile and the whole
            product (``"a"``, ``"b"``, ``"all"``), and ``res``.
    """
    origin, res = _GRIDS[crs]
    a_origin, b_origin = origin, (origin[0] + 10 * res, origin[1])
    names = (f"a{ext}", f"b{ext}")
    _write_tile(tmp_path / names[0], tile_a if tile_a is not None else np.full((10, 10), values[0]), crs, a_origin, res)
    _write_tile(tmp_path / names[1], np.full((10, 10), values[1]), crs, b_origin, res)
    _write_vrt(tmp_path / "LOCAL.vrt", list(names), crs, origin, res, unit_type)

    native = {
        "a": (a_origin[0], origin[1] - 10 * res, a_origin[0] + 10 * res, origin[1]),
        "b": (b_origin[0], origin[1] - 10 * res, b_origin[0] + 10 * res, origin[1]),
        "all": (origin[0], origin[1] - 10 * res, origin[0] + 20 * res, origin[1]),
    }
    lonlat = {key: tuple(transform_bounds(crs, "EPSG:4326", *box)) for key, box in native.items()}

    assets: dict[str, Any] = {
        name: {"href": str(tmp_path / name), "bbox": list(lonlat[key]), "roles": ["data"]}
        for name, key in zip(names, ("a", "b"))
    }
    if vrt != "missing":
        href = tmp_path / ("LOCAL.vrt" if vrt == "ok" else "nope.vrt")
        assets["LOCAL.vrt"] = {"href": str(href), "roles": ["metadata"], "type": "application/xml"}

    item_url = f"{_STAC}items/LOCAL_{code}.json"
    catalog.docs[item_url] = {
        "type": "Feature", "id": f"LOCAL_{code}", "bbox": list(lonlat["all"]),
        "geometry": _bbox_polygon(lonlat["all" if footprint == "all" else "a"]),
        "properties": {"title": title}, "assets": assets,
    }
    collection_url = f"{_STAC}LOCAL_collection.json"
    catalog.docs[collection_url] = {
        "id": f"OTSDEM.010101.{crs.split(':')[1]}.1", "title": "Local test survey", "license": "CC BY 4.0",
        "sci:doi": "10.0/local", "sci:citation": "Local survey (2026).",
        "extent": {"spatial": {"bbox": [list(lonlat["all"])]}},
        "links": [{"rel": "item", "href": item_url}, {"rel": "about", "href": "https://example.org/local"}],
    }
    root = catalog.docs[ot.CATALOG_URL]
    if not any(link["href"] == collection_url for link in root["links"]):
        root["links"].append({"rel": "child", "href": collection_url})
    return {"native": native, "res": res}


def _inset(box: tuple[float, ...], fraction: float = 0.25) -> tuple[float, float, float, float]:
    """
    Shrink a box towards its centre.

    Args:
        box (tuple[float, ...]): ``(w, s, e, n)``.
        fraction (float): Fraction of width/height to remove from each side.

    Returns:
        tuple[float, float, float, float]: The smaller box.
    """
    w, s, e, n = box
    dx, dy = (e - w) * fraction, (n - s) * fraction
    return w + dx, s + dy, e - dx, n - dy


# ---------------------------------------------------------------------------
# GeoTIFF products: VRT path
# ---------------------------------------------------------------------------

def test_fetch_reads_window_through_vrt(catalog: Any, tmp_path: Path) -> None:
    """A seam-straddling AOI is read through the VRT with exact values."""
    _add_product(catalog, tmp_path)

    result = fetch_dem("LOCAL", (500050, 4000020, 500150, 4000080), bounds_crs="EPSG:32610")

    assert result.read_method == "vrt"
    assert result.dem.shape == (6, 10)
    np.testing.assert_array_equal(result.dem[:, :5], 100.0)
    np.testing.assert_array_equal(result.dem[:, 5:], 200.0)
    assert result.transform.c == pytest.approx(500050) and result.transform.f == pytest.approx(4000080)
    assert result.crs.to_epsg() == 32610
    assert (result.product.code, result.dataset.name) == ("be", "LOCAL")
    assert result.dataset.citation == "Local survey (2026)."


def test_result_unpacks_like_other_loaders(catalog: Any, tmp_path: Path) -> None:
    """dem, cellsize, transform, crs = fetch_dem(...) works."""
    _add_product(catalog, tmp_path)

    dem, cellsize, transform, crs = fetch_dem("LOCAL", (500050, 4000020, 500150, 4000080), bounds_crs="EPSG:32610")

    assert dem.dtype == np.float32 and cellsize == 10.0
    assert isinstance(transform, Affine) and crs.to_epsg() == 32610


def test_lonlat_bounds_are_reprojected(catalog: Any, tmp_path: Path) -> None:
    """Default lon/lat bounds select the matching native window."""
    layout = _add_product(catalog, tmp_path)
    lonlat = transform_bounds("EPSG:32610", "EPSG:4326", *_inset(layout["native"]["a"]))

    result = fetch_dem("LOCAL", lonlat)

    assert np.isfinite(result.dem).all()
    assert set(np.unique(result.dem)) <= {100.0, 200.0}


def test_nodata_and_float32_sentinels_become_nan(catalog: Any, tmp_path: Path) -> None:
    """-9999 and float32-min cells are NaN even though the VRT declares a third value."""
    tile = np.full((10, 10), 100.0)
    tile[0, 0] = -9999.0
    tile[0, 1] = _FLOAT32_MIN
    layout = _add_product(catalog, tmp_path, tile_a=tile)

    result = fetch_dem("LOCAL", layout["native"]["a"], bounds_crs="EPSG:32610")

    assert np.isnan(result.dem[0, 0]) and np.isnan(result.dem[0, 1])
    assert np.isfinite(result.dem).sum() == 98


def test_aoi_clipped_to_product_extent(catalog: Any, tmp_path: Path) -> None:
    """An AOI overhanging the product edge returns only the overlap."""
    layout = _add_product(catalog, tmp_path)
    w, s, e, n = layout["native"]["all"]

    result = fetch_dem("LOCAL", (w - 500, s, w + 50, n), bounds_crs="EPSG:32610")

    assert result.dem.shape == (10, 5)


def test_max_pixels_refuses_big_aoi(catalog: Any, tmp_path: Path) -> None:
    """Windows above max_pixels fail before any pixel is read."""
    layout = _add_product(catalog, tmp_path)

    with pytest.raises(ValueError, match="10 x 20 = 200 pixels.*max_pixels=50"):
        fetch_dem("LOCAL", layout["native"]["all"], bounds_crs="EPSG:32610", max_pixels=50)


def test_max_pixels_must_be_positive(catalog: Any) -> None:
    """max_pixels=0 is rejected up front."""
    with pytest.raises(ValueError, match="max_pixels"):
        fetch_dem("SRTM_GL1", (-121.8, 36.5, -121.6, 36.7), max_pixels=0)


def test_target_crs_reprojects(catalog: Any, tmp_path: Path) -> None:
    """target_crs returns data in that CRS with matching units."""
    layout = _add_product(catalog, tmp_path)

    result = fetch_dem("LOCAL", _inset(layout["native"]["all"], 0.1), bounds_crs="EPSG:32610", target_crs="EPSG:4326")

    assert result.crs.to_epsg() == 4326
    assert result.horizontal_units == "degree"
    valid = result.dem[np.isfinite(result.dem)]
    assert valid.size and valid.min() >= 100.0 and valid.max() <= 200.0


# ---------------------------------------------------------------------------
# GeoTIFF products: fallbacks
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("vrt", ["broken", "missing"])
def test_falls_back_to_tiles_without_usable_vrt(
    catalog: Any, tmp_path: Path, caplog: pytest.LogCaptureFixture, vrt: str,
) -> None:
    """If the VRT can't be read (or isn't published), the tiles are merged directly."""
    _add_product(catalog, tmp_path, vrt=vrt)

    with caplog.at_level(logging.WARNING):
        result = fetch_dem("LOCAL", (500050, 4000020, 500150, 4000080), bounds_crs="EPSG:32610")

    assert result.read_method == "tiles"
    assert "Falling back to merging 2 tile(s)" in caplog.text
    np.testing.assert_array_equal(result.dem[:, :5], 100.0)
    np.testing.assert_array_equal(result.dem[:, 5:], 200.0)


def test_only_intersecting_tiles_are_merged(
    catalog: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The tile fallback is handed only tiles whose bbox meets the AOI."""
    layout = _add_product(catalog, tmp_path, vrt="missing")
    captured: dict[str, Any] = {}

    def _fake(paths: list[str], **kwargs: Any) -> tuple[Any, ...]:
        captured["paths"] = paths
        return np.ones((2, 2), np.float32), 10.0, Affine(10, 0, 0, 0, -10, 0), CRS.from_epsg(32610)

    monkeypatch.setattr(tt_io, "load_dem_mosaic", _fake)
    fetch_dem("LOCAL", _inset(layout["native"]["b"]), bounds_crs="EPSG:32610")

    assert captured["paths"] == [str(tmp_path / "b.tif")]


@pytest.mark.parametrize("vrt", ["ok", "missing"])
def test_float_grid_finds_unlisted_hdr_sidecar(catalog: Any, tmp_path: Path, vrt: str) -> None:
    """
    Regression: ``.flt`` tiles read via VRT *and* tile fallback.

    The ``.hdr`` holding their header isn't listed in the item; with the
    GeoTIFF-only ``EMPTY_DIR`` setting GDAL couldn't see it and every
    ESRI-float-grid product failed.
    """
    _add_product(catalog, tmp_path, ext=".flt", vrt=vrt)
    assert select_product(list_products("LOCAL")).file_format == "esri-float-grid"

    result = fetch_dem("LOCAL", (500050, 4000020, 500150, 4000080), bounds_crs="EPSG:32610")

    assert result.read_method == ("vrt" if vrt == "ok" else "tiles")
    np.testing.assert_array_equal(result.dem[:, :5], 100.0)
    np.testing.assert_array_equal(result.dem[:, 5:], 200.0)


# ---------------------------------------------------------------------------
# Coverage errors
# ---------------------------------------------------------------------------

def test_aoi_outside_dataset_extent(catalog: Any, tmp_path: Path) -> None:
    """An AOI nowhere near the dataset fails with its extent."""
    _add_product(catalog, tmp_path)

    with pytest.raises(ValueError, match="outside dataset 'LOCAL'"):
        fetch_dem("LOCAL", (10, 10, 11, 11))


def test_aoi_in_footprint_gap(catalog: Any, tmp_path: Path) -> None:
    """Inside the bbox but outside the surveyed footprint is a clear error."""
    layout = _add_product(catalog, tmp_path, footprint="a")

    with pytest.raises(ValueError, match="outside the surveyed footprint of LOCAL/be"):
        fetch_dem("LOCAL", _inset(layout["native"]["b"]), bounds_crs="EPSG:32610")


def test_aoi_between_tiles(catalog: Any, tmp_path: Path) -> None:
    """Inside the footprint but touching no tile's bbox is reported."""
    layout = _add_product(catalog, tmp_path)
    doc = catalog.docs[f"{_STAC}items/LOCAL_be.json"]
    del doc["assets"]["b.tif"]

    with pytest.raises(ValueError, match="No tiles of LOCAL/be intersect"):
        fetch_dem("LOCAL", _inset(layout["native"]["b"]), bounds_crs="EPSG:32610")


def test_tiles_disjoint_from_footprint_reported_as_catalog_defect(catalog: Any, tmp_path: Path) -> None:
    """Tile bboxes nowhere near the footprint (NV10_Matsubara) get a specific error."""
    layout = _add_product(catalog, tmp_path)
    doc = catalog.docs[f"{_STAC}items/LOCAL_be.json"]
    for name in ("a.tif", "b.tif"):
        w, s, e, n = doc["assets"][name]["bbox"]
        doc["assets"][name]["bbox"] = [w + 6.0, s, e + 6.0, n]   # one UTM zone east

    with pytest.raises(ValueError, match="metadata for LOCAL/be is inconsistent"):
        fetch_dem("LOCAL", layout["native"]["a"], bounds_crs="EPSG:32610")


def test_non_elevation_product_reads_with_warning(
    catalog: Any, tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """Intensity etc. can be fetched explicitly, with a warning."""
    layout = _add_product(catalog, tmp_path, code="ia", title="LOCAL - Intensity")

    with caplog.at_level(logging.WARNING):
        result = fetch_dem("LOCAL", layout["native"]["a"], product="ia", bounds_crs="EPSG:32610")

    assert result.product.kind == "intensity"
    assert "not an elevation product (kind: intensity)" in caplog.text


def test_auto_refuses_non_elevation_only_dataset(catalog: Any, tmp_path: Path) -> None:
    """auto won't silently return intensity as a DEM."""
    layout = _add_product(catalog, tmp_path, code="ia", title="LOCAL - Intensity")

    with pytest.raises(ValueError, match="no elevation product"):
        fetch_dem("LOCAL", layout["native"]["a"], bounds_crs="EPSG:32610")


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------

def test_units_projected_metres(catalog: Any, tmp_path: Path) -> None:
    """UTM: metres both ways, vertical inferred, cellsize_m == cellsize."""
    layout = _add_product(catalog, tmp_path)

    result = fetch_dem("LOCAL", layout["native"]["a"], bounds_crs="EPSG:32610")

    assert (result.horizontal_units, result.vertical_units) == ("metre", "metre")
    assert result.vertical_units_inferred
    assert result.cellsize_m == pytest.approx(10.0)


def test_units_us_survey_feet(catalog: Any, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """State Plane feet: declared horizontally, inferred vertically, with a warning."""
    layout = _add_product(catalog, tmp_path, crs="EPSG:2871")

    with caplog.at_level(logging.WARNING):
        result = fetch_dem("LOCAL", layout["native"]["a"], bounds_crs="EPSG:2871")

    assert (result.horizontal_units, result.vertical_units) == ("US survey foot", "US survey foot")
    assert result.vertical_units_inferred
    assert result.cellsize_m == pytest.approx(10.0 * 1200 / 3937)
    assert "doesn't declare vertical units; assuming US survey foot" in caplog.text
    assert "https://example.org/local" in caplog.text


def test_units_lonlat(catalog: Any, tmp_path: Path) -> None:
    """Lon/lat: degrees horizontally, metres assumed vertically, cellsize_m at AOI latitude."""
    layout = _add_product(catalog, tmp_path, crs="EPSG:4326")
    box = layout["native"]["a"]

    result = fetch_dem("LOCAL", box)

    assert (result.horizontal_units, result.vertical_units) == ("degree", "metre")
    latitude = (box[1] + box[3]) / 2
    assert result.cellsize_m == pytest.approx(0.001 * 111_320 * math.cos(math.radians(latitude)))


def test_declared_band_units_are_not_inferred(catalog: Any, tmp_path: Path) -> None:
    """A VRT that declares UnitType is taken at its word."""
    layout = _add_product(catalog, tmp_path, crs="EPSG:2871", unit_type="m")

    result = fetch_dem("LOCAL", layout["native"]["a"], bounds_crs="EPSG:2871")

    assert result.vertical_units == "metre"
    assert not result.vertical_units_inferred


@pytest.mark.parametrize("raw, expected", [
    ("metre", "metre"), ("Meter", "metre"), ("m", "metre"),
    ("Foot_US", "US survey foot"), ("US survey foot", "US survey foot"),
    ("foot", "foot"), ("ft", "foot"), ("degree", "degree"), ("furlong", "furlong"),
])
def test_normalise_unit(raw: str, expected: str) -> None:
    """GDAL/PROJ spellings map to canonical names; unknown ones pass through."""
    assert _normalise_unit(raw) == expected


def test_mask_invalid_handles_int_nodata() -> None:
    """Integer rasters (SRTM: int16, nodata -32768) are masked and cast."""
    raw = np.array([[-32768, 5], [7, 9]], dtype=np.int16)

    out = _mask_invalid(raw, -32768.0)

    assert out.dtype == np.float32
    assert np.isnan(out[0, 0]) and np.isfinite(out).sum() == 3


# ---------------------------------------------------------------------------
# ESRI-grid products (recorded Sonoma catalog, loader stubbed)
# ---------------------------------------------------------------------------

def test_esri_grid_product_merges_hdr_adf_paths(
    catalog: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, licensed_fixtures: None,
) -> None:
    """Grids are opened via <grid dir>/hdr.adf, not the wildcard VRT, with a speed warning."""
    be = select_product(list_products("SONOMA_LIDAR"), "be")
    item = catalog.docs[be.url]
    for key, asset in item["assets"].items():
        if key.endswith("hdr.adf"):
            w, s, e, n = asset["bbox"]
            box = ((w + e) / 2 - 0.001, (s + n) / 2 - 0.001, (w + e) / 2 + 0.001, (s + n) / 2 + 0.001)
            if be.intersects(box):
                break
    else:
        pytest.fail("no recorded Sonoma grid lies on the survey footprint")

    captured: dict[str, Any] = {}

    def _fake(paths: list[str], **kwargs: Any) -> tuple[Any, ...]:
        captured.update(paths=paths, kwargs=kwargs)
        return np.full((2, 2), 150.0, np.float32), 3.0, Affine(3, 0, 6e6, 0, -3, 2e6), CRS.from_epsg(2871)

    monkeypatch.setattr(tt_io, "load_dem_mosaic", _fake)
    with caplog.at_level(logging.WARNING):
        result = fetch_dem("SONOMA_LIDAR", box)

    assert result.read_method == "esri-grid"
    assert captured["paths"] and all(path.endswith("/hdr.adf") for path in captured["paths"])
    assert len(captured["paths"]) == len(set(captured["paths"]))
    assert captured["kwargs"]["bounds"] == box and captured["kwargs"]["prefer_s3"] is False
    assert "stored as ESRI grids" in caplog.text
    assert result.horizontal_units == "US survey foot"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_cli_list_and_products(catalog: Any, capsys: pytest.CaptureFixture[str], licensed_fixtures: None) -> None:
    """`ot list --aoi` and `ot products` print datasets and variants."""
    from TerraTexture.cli import main

    main(["ot", "list", "--aoi", "-121.8", "36.5", "-121.6", "36.7"])
    listing = capsys.readouterr().out
    main(["opentopography", "products", "SONOMA_LIDAR"])
    products = capsys.readouterr().out

    assert "SRTM_GL1" in listing and "AK05_Pavlis" not in listing
    assert "hb       dtm" in products and "(not elevation)" in products


def test_cli_fetch_writes_tagged_geotiff(catalog: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """`ot fetch` writes the DEM with provenance and unit tags."""
    from TerraTexture.cli import main

    _add_product(catalog, tmp_path, crs="EPSG:2871")
    out = tmp_path / "out.tif"
    main(["ot", "fetch", "LOCAL", "6500020", "2000020", "6500080", "2000080",
          "--bbox-crs", "EPSG:2871", "--out", str(out)])

    with rasterio.open(out) as src:
        data, tags = src.read(1), src.tags()
    assert data.shape == (6, 6) and np.all(data == 100.0)
    assert tags["OT_DATASET"] == "LOCAL" and tags["OT_PRODUCT"] == "be"
    assert tags["TT_DEM_LICENSE"] == "CC BY 4.0"
    assert tags["TT_DEM_ATTRIBUTION"] == "LOCAL, via OpenTopography (CC BY 4.0)"
    assert tags["VERTICAL_UNITS"] == "US survey foot" and tags["VERTICAL_UNITS_INFERRED"] == "True"
    assert "elevations in US survey foot (inferred)" in capsys.readouterr().out


def test_cli_reports_errors_without_traceback(catalog: Any, capsys: pytest.CaptureFixture[str]) -> None:
    """Expected failures print one line and exit 2."""
    from TerraTexture.cli import main

    assert main(["ot", "products", "NOPE_NOT_REAL"]) == 2
    assert capsys.readouterr().err.startswith("error: No OpenTopography dataset matches")
