"""
Tests for :mod:`TerraTexture.lidar` (open national lidar DSMs).

No test touches the network: the registry, grid naming, EPT node
selection and workunit scoring are pure functions, and the routines are
exercised with their HTTP layer and raster merge patched out.

Dependencies:
    pytest; rasterio for the merge / CRS tests (skipped without it).

Examples:
    Run just this file::

        pytest tests/test_lidar.py -v
"""

from __future__ import annotations

import numpy as np
import pytest

from TerraTexture import lidar

ROUTINE_KEYS = {
    "tile_grid": {"grid", "templates"},
    "stac_api": {"api_url", "collection", "asset"},
    "stac_static": {"catalog", "collection_pattern"},
    "wcs": {"endpoint", "coverage_id", "axes", "chunk_px"},
    "ept": {"index"},
}


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(lidar.LIDAR_SOURCES))
def test_registry_entries_are_complete(name):
    spec = lidar.LIDAR_SOURCES[name]
    assert spec["routine"] in lidar.ROUTINES
    assert ROUTINE_KEYS[spec["routine"]] <= spec.keys()
    for key in ("title", "crs", "native_res", "coverage", "license", "attribution", "url"):
        assert key in spec, key
    assert spec["native_res"] > 0
    west, south, east, north = spec["coverage"]
    assert -180 <= west < east <= 180 and -90 <= south < north <= 90


def test_every_routine_is_used():
    assert {s["routine"] for s in lidar.LIDAR_SOURCES.values()} == set(lidar.ROUTINES)


def test_unknown_source_raises_keyerror():
    with pytest.raises(KeyError, match="Unknown lidar source"):
        lidar.fetch_lidar_dsm("atlantis", (0, 0, 1, 1))


# ---------------------------------------------------------------------------
# OS grid naming (Scotland tile_grid)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("easting", "northing", "square"),
    [
        (325_200, 673_500, "NT"),  # Edinburgh Castle
        (120_000, 820_000, "NG"),  # Skye
        (530_000, 180_000, "TQ"),  # London
        (260_000, 665_000, "NS"),  # Glasgow
    ],
)
def test_osgb_square(easting, northing, square):
    assert lidar.osgb_square(easting, northing) == square


@pytest.mark.parametrize(
    ("size", "name"),
    [(10_000, "NT27"), (5_000, "NT27SE"), (1_000, "NT2573")],
)
def test_osgb_tile_name(size, name):
    assert lidar.osgb_tile_name(325_200, 673_500, size) == name


def test_osgb_tile_name_rejects_other_sizes():
    with pytest.raises(ValueError, match="10000, 5000 or 1000"):
        lidar.osgb_tile_name(325_200, 673_500, 2_000)


def test_osgb_tiles_cover_bbox():
    # Old Town to Arthur's Seat spans the two southern 5 km quadrants of NT27.
    assert sorted(lidar._osgb_tiles((323_000, 671_000, 329_000, 675_000), 5_000)) == ["NT27SE", "NT27SW"]
    # A box ending exactly on a tile edge doesn't pull in the next tile.
    assert lidar._osgb_tiles((320_000, 670_000, 330_000, 680_000), 10_000) == ["NT27"]


def test_tile_grid_keeps_existing_tiles_in_priority_order(monkeypatch):
    existing = {
        "https://x/p5/NT27SW.tif", "https://x/p5/NT27SE.tif", "https://x/p1/NT27.tif",
    }

    class FakeSession:
        def head(self, url, **kwargs):
            return type("R", (), {"ok": url in existing})()

    captured = {}

    def fake_merge(urls, box, crs, res):
        captured["urls"] = list(urls)
        return np.zeros((2, 2), "float32"), None, crs

    monkeypatch.setattr(lidar._sources, "_get_session", lambda: FakeSession())
    monkeypatch.setattr(lidar, "_merge_rasters", fake_merge)
    spec = {
        "title": "test", "crs": "EPSG:27700", "grid": "osgb",
        "templates": [(5000, "https://x/p5/{tile}.tif"), (10000, "https://x/p1/{tile}.tif")],
    }
    lidar._routine_tile_grid(spec, (323_000, 671_000, 329_000, 675_000), "EPSG:27700", 2.0)
    assert captured["urls"][-1] == "https://x/p1/NT27.tif"
    assert set(captured["urls"][:2]) == {"https://x/p5/NT27SW.tif", "https://x/p5/NT27SE.tif"}


def test_tile_grid_with_no_tiles_raises(monkeypatch):
    class FakeSession:
        def head(self, url, **kwargs):
            return type("R", (), {"ok": False})()

    monkeypatch.setattr(lidar._sources, "_get_session", lambda: FakeSession())
    spec = {"title": "test", "crs": "EPSG:27700", "grid": "osgb", "templates": [(5000, "https://x/{tile}.tif")]}
    with pytest.raises(ValueError, match="No test tiles"):
        lidar._routine_tile_grid(spec, (323_000, 671_000, 329_000, 675_000), "EPSG:27700", 2.0)


# ---------------------------------------------------------------------------
# EPT
# ---------------------------------------------------------------------------

def test_ept_nodes_follows_subpages_and_clips_to_query():
    root = (0, 0, 0, 8, 8, 8)
    pages = {
        "0-0-0-0": {"0-0-0-0": 10, "1-0-0-0": 5, "1-1-1-0": 5, "1-0-0-1": -1},
        "1-0-0-1": {"1-0-0-1": 3, "2-0-0-2": 2, "2-1-1-3": 0},
    }
    loaded = []

    def load(key):
        loaded.append(key)
        return pages[key]

    keys = lidar._ept_nodes(root, (0, 0, 3, 3), max_depth=2, load_hierarchy=load)
    # 1-1-1-0 covers x,y 4..8 so misses the query; 2-1-1-3 is empty.
    assert keys == ["0-0-0-0", "1-0-0-0", "1-0-0-1", "2-0-0-2"]
    assert loaded == ["0-0-0-0", "1-0-0-1"]


def test_ept_nodes_respects_max_depth():
    pages = {"0-0-0-0": {"0-0-0-0": 1, "1-0-0-0": 1}}
    assert lidar._ept_nodes((0, 0, 0, 8, 8, 8), (0, 0, 8, 8), 0, pages.__getitem__) == ["0-0-0-0"]


def _square(name, x0, y0, x1, y1):
    ring = [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]
    return {
        "properties": {"name": name, "url": f"https://ept/{name}/ept.json"},
        "geometry": {"type": "MultiPolygon", "coordinates": [[ring]]},
    }


def test_ept_workunit_prefers_coverage_then_year(monkeypatch):
    index = {"features": [
        _square("PARTIAL_2020", 0.5, 0, 2, 1),  # covers half the AOI, newest
        _square("FULL_2010", -1, -1, 2, 2),
        _square("FULL_2015", -1, -1, 2, 2),
        _square("ELSEWHERE_2022", 5, 5, 6, 6),
    ]}
    monkeypatch.setattr(lidar, "_get_json", lambda url: index)
    spec = {"index": "https://index"}
    assert lidar._ept_workunit_url(spec, (0, 0, 1, 1), None) == "https://ept/FULL_2015/ept.json"
    assert lidar._ept_workunit_url(spec, (0, 0, 1, 1), "FULL_2010") == "https://ept/FULL_2010/ept.json"
    with pytest.raises(ValueError, match="No EPT project named"):
        lidar._ept_workunit_url(spec, (0, 0, 1, 1), "MISSING")
    with pytest.raises(ValueError, match="No USGS EPT project covers"):
        lidar._ept_workunit_url(spec, (10, 10, 11, 11), None)


# ---------------------------------------------------------------------------
# CRS helpers and merge (rasterio)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("bbox", "crs"),
    [((-74.0, 40.7, -73.9, 40.8), "EPSG:32618"), ((174.7, -41.3, 174.8, -41.2), "EPSG:32760")],
)
def test_utm_crs(bbox, crs):
    assert lidar._utm_crs(bbox) == crs


def test_find_lidar_sources_edinburgh():
    found = lidar.find_lidar_sources((-3.21, 55.94, -3.17, 55.96))
    assert "scotland" in found and "netherlands" not in found


def test_output_size_guard():
    pytest.importorskip("rasterio")
    with pytest.raises(ValueError, match="raise `res` or shrink the AOI"):
        lidar.fetch_lidar_dsm("scotland", (300_000, 650_000, 400_000, 750_000), bounds_crs="EPSG:27700", res=0.5)


def _memraster(data, x0, y0, res, nodata=None, crs="EPSG:27700"):
    from rasterio.io import MemoryFile
    from rasterio.transform import from_origin

    mem = MemoryFile()
    with mem.open(driver="GTiff", width=data.shape[1], height=data.shape[0], count=1, dtype="float32",
                  crs=crs, transform=from_origin(x0, y0, res, res), nodata=nodata) as ds:
        ds.write(data.astype("float32"), 1)
    return mem


def test_merge_averages_first_wins_and_masks_sentinel():
    pytest.importorskip("rasterio")
    sentinel = np.float32(3.4028235e38)
    first = np.array([[1, 3], [5, sentinel]], dtype="float32")  # 2x2 at 1 m, one void
    second = np.full((2, 2), 100, dtype="float32")
    mems = [_memraster(first, 0, 2, 1.0, nodata=float(sentinel)), _memraster(second, 0, 2, 1.0)]
    datasets = [m.open() for m in mems]
    try:
        dem, transform, crs = lidar._merge_datasets(datasets, (0, 0, 2, 2), "EPSG:27700", 1.0)
        assert dem.tolist() == [[1, 3], [5, 100]]  # void filled from the second source
        coarse, transform, _ = lidar._merge_datasets(datasets[:1], (0, 0, 2, 2), "EPSG:27700", 2.0)
        assert coarse.shape == (1, 1) and coarse[0, 0] == pytest.approx(3.0)  # mean of 1, 3, 5
        assert transform.a == 2.0
    finally:
        for ds in datasets:
            ds.close()
        for m in mems:
            m.close()


def test_out_tif_carries_licence_and_credit(tmp_path):
    pytest.importorskip("rasterio")
    import rasterio
    from rasterio.transform import from_origin

    from TerraTexture.io import DEM_ATTRIBUTION_TAG, DEM_LICENSE_TAG, read_dem_credit

    path = tmp_path / "dsm.tif"
    lidar._write_geotiff(path, np.ones((2, 2), "float32"), from_origin(0, 2, 1, 1), "EPSG:27700",
                         "OGL v3", "Scottish Government (OGL v3)")
    with rasterio.open(path) as src:
        tags = src.tags()
    assert tags[DEM_LICENSE_TAG] == "OGL v3"
    assert tags[DEM_ATTRIBUTION_TAG] == "Scottish Government (OGL v3)"
    assert read_dem_credit([path, path]) == "Scottish Government (OGL v3)"
