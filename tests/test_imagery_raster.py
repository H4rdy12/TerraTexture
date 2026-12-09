"""
Tests for :func:`TerraTexture.imagery.load_imagery` and ``imagery=`` in
:mod:`TerraTexture.basemap` (user-supplied imagery instead of web tiles).

Every test writes small GeoTIFFs (or a PNG with sidecar files) to a temp
directory, so the real GDAL warp runs; nothing touches the network.
Basemap tests also hide contextily, proving user imagery doesn't need it.

Covers:

- Warping onto the target grid: exact values on the same grid,
  reprojection from another CRS, footprint -> alpha.
- Masks: file nodata, a ``nodata=`` override, alpha bands.
- Band selection: labelled RGB in any order, unlabelled multiband,
  explicit false colour, paletted images.
- Mosaics of several files (first valid pixel wins, one shared stretch).
- Errors: missing CRS, unreadable files, mismatched layouts, bad options.
- Basemap: layers, transparency outside imagery and DEM voids,
  attribution, ``add_relief_basemap``, and option validation.

Dependencies:
    rasterio (the ``raster`` extra); skipped entirely without it.

Examples:
    Run just this file::

        pytest tests/test_imagery_raster.py -v
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from rasterio.enums import ColorInterp  # noqa: E402
from rasterio.transform import from_bounds, from_origin  # noqa: E402

from TerraTexture.basemap import add_relief_basemap, plot_dem_basemap_luminosity_relief  # noqa: E402
from TerraTexture.imagery import ImageryReadError, load_imagery  # noqa: E402
from TerraTexture.io import load_dem  # noqa: E402

# Target grid: 40 x 50 cells of 10 m in UTM 22N (near Ilulissat).
CRS = "EPSG:32622"
GRID = from_origin(500000, 7700400, 10, 10)
SHAPE = (40, 50)
WEST, NORTH = 500000, 7700400
EAST, SOUTH = WEST + 500, NORTH - 400


def write_raster(
    path: Path,
    data: np.ndarray,
    bounds: tuple[float, float, float, float] = (WEST, SOUTH, EAST, NORTH),
    crs: str | None = CRS,
    **profile: Any,
) -> Path:
    """
    Write a (bands, H, W) array as a GeoTIFF covering ``bounds``.

    Args:
        path (Path): Output path.
        data (np.ndarray): (bands, H, W) array.
        bounds (tuple): (west, south, east, north) in ``crs``.
        crs (str | None): CRS, or ``None`` for an ungeoreferenced file.
        **profile: Extra creation options (nodata, photometric, ...).

    Returns:
        Path: ``path``.
    """
    colorinterp = profile.pop("colorinterp", None)
    colormap = profile.pop("colormap", None)
    count, height, width = data.shape
    with rasterio.open(
        path, "w", driver=profile.pop("driver", "GTiff"), height=height, width=width, count=count,
        dtype=data.dtype, crs=crs, transform=from_bounds(*bounds, width, height), **profile,
    ) as dst:
        dst.write(data)
        if colorinterp:
            dst.colorinterp = colorinterp
        if colormap:
            dst.write_colormap(1, colormap)
    return path


def constant_rgb(values: tuple[int, int, int], shape: tuple[int, int] = SHAPE, dtype: Any = np.uint8) -> np.ndarray:
    """A (3, H, W) image with one constant value per band."""
    return np.stack([np.full(shape, v, dtype=dtype) for v in values])


def load(path: Any, **kwargs: Any) -> np.ndarray:
    """``load_imagery`` onto the standard test grid."""
    return load_imagery(path, GRID, CRS, SHAPE, **kwargs)


# ---------------------------------------------------------------------------
# Warping and footprint
# ---------------------------------------------------------------------------

def test_same_grid_rgb_is_exact(tmp_path: Path) -> None:
    image = (np.random.default_rng(0).random((3,) + SHAPE) * 255).astype(np.uint8)
    rgba = load(write_raster(tmp_path / "rgb.tif", image), resampling="nearest")
    np.testing.assert_allclose(rgba[..., :3], np.moveaxis(image, 0, -1) / 255, atol=1e-6)
    assert (rgba[..., 3] == 1).all()


def test_partial_footprint_is_transparent(tmp_path: Path) -> None:
    west_half = (WEST, SOUTH, WEST + 250, NORTH)
    rgba = load(write_raster(tmp_path / "half.tif", constant_rgb((200, 100, 50), (40, 25)), west_half))
    assert (rgba[:, :25, 3] == 1).all() and (rgba[:, 25:, 3] == 0).all()
    assert (rgba[:, 25:, :3] == 0).all()
    np.testing.assert_allclose(rgba[5, 5, :3], [200 / 255, 100 / 255, 50 / 255], atol=1e-6)


def test_imagery_in_another_crs_is_reprojected(tmp_path: Path) -> None:
    from rasterio.warp import transform_bounds

    lon_lat = transform_bounds(CRS, "EPSG:4326", WEST - 200, SOUTH - 200, EAST + 200, NORTH + 200)
    path = write_raster(tmp_path / "geo.tif", constant_rgb((10, 20, 30), (60, 60)), lon_lat, crs="EPSG:4326")
    rgba = load(path)
    assert (rgba[..., 3] == 1).all()
    np.testing.assert_allclose(rgba[20, 20, :3], [10 / 255, 20 / 255, 30 / 255], atol=1e-6)


def test_no_overlap_gives_fully_transparent(tmp_path: Path) -> None:
    far = (WEST + 10000, SOUTH, EAST + 10000, NORTH)
    assert not load(write_raster(tmp_path / "far.tif", constant_rgb((1, 2, 3)), far)).any()


# ---------------------------------------------------------------------------
# Masks
# ---------------------------------------------------------------------------

def test_file_nodata_is_masked(tmp_path: Path) -> None:
    image = constant_rgb((90, 90, 90))
    image[:, :10] = 0
    rgba = load(write_raster(tmp_path / "nd.tif", image, nodata=0), resampling="nearest")
    assert (rgba[:10, :, 3] == 0).all() and (rgba[10:, :, 3] == 1).all()


@pytest.mark.parametrize("dtype, nodata", [
    ("float32", -9999.0), ("float32", float("nan")), ("int16", -32768), ("uint16", 0), ("uint8", 0),
])
def test_file_nodata_is_masked_for_every_dtype(tmp_path: Path, dtype: str, nodata: float) -> None:
    """Regression: float / signed-int nodata used to come out opaque (an added alpha band ignored it)."""
    image = constant_rgb((100, 100, 100), dtype=dtype)
    image[:, :, :25] = nodata
    rgba = load(write_raster(tmp_path / "nd.tif", image, nodata=nodata), stretch="minmax")
    assert (rgba[:, :25, 3] == 0).all() and (rgba[:, 25:, 3] == 1).all()


def test_nodata_override(tmp_path: Path) -> None:
    image = constant_rgb((90, 90, 90))
    image[:, :10] = 0  # black border, nodata not set in the file
    path = write_raster(tmp_path / "border.tif", image)
    assert (load(path)[..., 3] == 1).all()
    assert (load(path, nodata=0, resampling="nearest")[:10, :, 3] == 0).all()


def test_alpha_band_masks_pixels(tmp_path: Path) -> None:
    alpha = np.full((1,) + SHAPE, 255, np.uint8)
    alpha[0, :, :20] = 0
    path = write_raster(
        tmp_path / "rgba.tif", np.concatenate([constant_rgb((5, 6, 7)), alpha]), photometric="RGB", alpha="YES",
    )
    rgba = load(path, resampling="nearest")
    assert (rgba[:, :20, 3] == 0).all() and (rgba[:, 20:, 3] == 1).all()


# ---------------------------------------------------------------------------
# Band selection
# ---------------------------------------------------------------------------

def test_labelled_rgb_bands_are_found_in_any_order(tmp_path: Path) -> None:
    path = write_raster(
        tmp_path / "bgr.tif", constant_rgb((30, 20, 10)),
        colorinterp=[ColorInterp.blue, ColorInterp.green, ColorInterp.red],
    )
    np.testing.assert_allclose(load(path)[0, 0, :3], [10 / 255, 20 / 255, 30 / 255], atol=1e-6)


def test_unlabelled_multiband_uses_first_three(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    image = np.stack([np.full(SHAPE, v, np.uint8) for v in (10, 20, 30, 40)])
    path = write_raster(tmp_path / "multi.tif", image, photometric="MINISBLACK")
    with caplog.at_level(logging.INFO, logger="TerraTexture.imagery"):
        rgba = load(path)
    np.testing.assert_allclose(rgba[0, 0, :3], [10 / 255, 20 / 255, 30 / 255], atol=1e-6)
    assert "using bands [1, 2, 3]" in caplog.text


def test_explicit_false_colour_bands(tmp_path: Path) -> None:
    image = np.stack([np.full(SHAPE, v, np.uint8) for v in (10, 20, 30)])  # ASTER 1, 2, 3N
    rgba = load(write_raster(tmp_path / "aster.tif", image), bands=(3, 2, 1))
    np.testing.assert_allclose(rgba[0, 0, :3], [30 / 255, 20 / 255, 10 / 255], atol=1e-6)


def test_single_band_is_greyscale(tmp_path: Path) -> None:
    rgba = load(write_raster(tmp_path / "pan.tif", np.full((1,) + SHAPE, 128, np.uint8)))
    np.testing.assert_allclose(rgba[0, 0, :3], [128 / 255] * 3, atol=1e-6)


def test_paletted_image_is_expanded(tmp_path: Path) -> None:
    index = np.zeros((1,) + SHAPE, np.uint8)
    index[0, :, 25:] = 1
    path = write_raster(
        tmp_path / "pal.tif", index, photometric="PALETTE",
        colormap={0: (255, 0, 0, 255), 1: (0, 0, 255, 255)},
    )
    rgba = load(path)
    np.testing.assert_allclose(rgba[0, 0, :3], [1, 0, 0])
    np.testing.assert_allclose(rgba[0, 49, :3], [0, 0, 1])


@pytest.mark.parametrize("bands, match", [((4, 2, 1), "don't exist"), ((1, 2), "1 or 3"), ((0,), "1 or 3")])
def test_bad_bands_raise(tmp_path: Path, bands: tuple[int, ...], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        load(write_raster(tmp_path / "rgb.tif", constant_rgb((1, 2, 3))), bands=bands)


# ---------------------------------------------------------------------------
# Mosaics and stretch
# ---------------------------------------------------------------------------

def test_first_valid_file_wins_and_others_fill_gaps(tmp_path: Path) -> None:
    west = write_raster(tmp_path / "a.tif", constant_rgb((200, 0, 0), (40, 30)), (WEST, SOUTH, WEST + 300, NORTH))
    whole = write_raster(tmp_path / "b.tif", constant_rgb((0, 0, 200)))
    rgba = load([west, whole], resampling="nearest")
    assert (rgba[..., 3] == 1).all()
    np.testing.assert_allclose(rgba[0, 0, :3], [200 / 255, 0, 0], atol=1e-6)
    np.testing.assert_allclose(rgba[0, 49, :3], [0, 0, 200 / 255], atol=1e-6)


def test_uint16_strips_share_one_stretch(tmp_path: Path) -> None:
    dark = write_raster(tmp_path / "dark.tif", constant_rgb((1000,) * 3, (40, 25), np.uint16),
                        (WEST, SOUTH, WEST + 250, NORTH))
    bright = write_raster(tmp_path / "bright.tif", constant_rgb((3000,) * 3, (40, 25), np.uint16),
                          (WEST + 250, SOUTH, EAST, NORTH))
    rgba = load([dark, bright], resampling="nearest", stretch="minmax")
    assert rgba[0, 0, 0] == 0 and rgba[0, 49, 0] == 1  # one stretch across both strips


def test_mismatched_band_layouts_raise(tmp_path: Path) -> None:
    rgb = write_raster(tmp_path / "rgb.tif", constant_rgb((1, 2, 3), (40, 25)), (WEST, SOUTH, WEST + 250, NORTH))
    grey = write_raster(tmp_path / "grey.tif", np.ones((1,) + SHAPE, np.uint8))
    with pytest.raises(ValueError, match="same layout"):
        load([rgb, grey])


# ---------------------------------------------------------------------------
# Inputs and errors
# ---------------------------------------------------------------------------

def test_png_with_sidecar_georeferencing(tmp_path: Path) -> None:
    """Local sidecar files (.aux.xml / world file) must be honoured."""
    path = write_raster(tmp_path / "ortho.png", constant_rgb((40, 80, 120)), driver="PNG", WORLDFILE="YES")
    assert any(p.suffix in (".wld", ".pgw", ".xml") for p in tmp_path.iterdir() if p != path)
    rgba = load(path)
    assert (rgba[..., 3] == 1).all()
    np.testing.assert_allclose(rgba[0, 0, :3], [40 / 255, 80 / 255, 120 / 255], atol=1e-6)


def test_missing_crs_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no CRS"):
        load(write_raster(tmp_path / "nocrs.tif", constant_rgb((1, 2, 3)), crs=None))


def test_unreadable_file_raises_imagery_read_error(tmp_path: Path) -> None:
    bad = tmp_path / "bad.tif"
    bad.write_bytes(b"not a tiff")
    with pytest.raises(ImageryReadError, match="bad.tif"):
        load(bad)
    with pytest.raises(ImageryReadError):
        load(tmp_path / "missing.tif")


@pytest.mark.parametrize("kwargs, match", [
    ({"paths": []}, "empty list"),
    ({"resampling": "magic"}, "resampling"),
    ({"stretch": "loud"}, "stretch"),
])
def test_bad_options_raise(tmp_path: Path, kwargs: dict[str, Any], match: str) -> None:
    path = write_raster(tmp_path / "rgb.tif", constant_rgb((1, 2, 3)))
    args = {"paths": path, **kwargs}
    with pytest.raises(ValueError, match=match):
        load_imagery(args.pop("paths"), GRID, CRS, SHAPE, **args)


# ---------------------------------------------------------------------------
# Basemap integration
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _close_figures() -> Any:
    """Close every figure after each test."""
    yield
    plt.close("all")


@pytest.fixture
def no_contextily(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``import contextily`` fail, as when the basemap extra is absent."""
    monkeypatch.setitem(sys.modules, "contextily", None)


@pytest.fixture
def dem_path(tmp_path: Path) -> Path:
    """The synthetic DEM on the test grid, with a nodata void."""
    dem, _ = load_dem(shape=SHAPE)
    dem[3:6, 4:8] = -9999
    return write_raster(tmp_path / "dem.tif", dem[np.newaxis].astype(np.float32), nodata=-9999)


def test_basemap_with_user_imagery(tmp_path: Path, dem_path: Path, no_contextily: None) -> None:
    image = (np.random.default_rng(3).random((3,) + SHAPE) * 255).astype(np.uint8)
    imagery = write_raster(tmp_path / "img.tif", image)
    fig, ax, layers = plot_dem_basemap_luminosity_relief(dem_path=dem_path, imagery=imagery, show=False)
    np.testing.assert_allclose(layers["basemap"], np.moveaxis(image, 0, -1) / 255, atol=0.02)
    assert layers["final_rgba"].shape == SHAPE + (4,)
    np.testing.assert_array_equal(layers["final_rgba"][..., :3], layers["final"])
    assert (layers["alpha"][3:6, 4:8] == 0).all()  # DEM void is transparent
    assert layers["alpha"].sum() == SHAPE[0] * SHAPE[1] - 12
    assert "imagery_load" in layers["timings"] and "tile_fetch" not in layers["timings"]
    assert ax.images[0].get_array().shape[-1] == 4


def test_basemap_partial_imagery_warns(
    tmp_path: Path, dem_path: Path, no_contextily: None, caplog: pytest.LogCaptureFixture,
) -> None:
    imagery = write_raster(tmp_path / "strip.tif", constant_rgb((100, 150, 200), (40, 20)),
                           (WEST, SOUTH, WEST + 200, NORTH))
    _fig, _ax, layers = plot_dem_basemap_luminosity_relief(dem_path=dem_path, imagery=imagery, show=False)
    assert (layers["alpha"][:, 20:] == 0).all()
    assert "covers 40.0% of the DEM grid" in caplog.text


def test_basemap_false_colour_and_attribution(tmp_path: Path, dem_path: Path, no_contextily: None) -> None:
    image = np.stack([np.full(SHAPE, v, np.uint8) for v in (10, 20, 30)])
    imagery = write_raster(tmp_path / "aster.tif", image)
    _fig, ax, layers = plot_dem_basemap_luminosity_relief(
        dem_path=dem_path, imagery=imagery, imagery_bands=(3, 2, 1),
        imagery_attribution="ASTER (c) NASA/METI", show=False,
    )
    np.testing.assert_allclose(layers["basemap"][0, 0], [30 / 255, 20 / 255, 10 / 255], atol=1e-6)
    assert any(t.get_text() == "ASTER (c) NASA/METI" for t in ax.texts)


def test_add_relief_basemap_draws_transparent_rgba(tmp_path: Path, dem_path: Path, no_contextily: None) -> None:
    imagery = write_raster(tmp_path / "img.tif", constant_rgb((50, 60, 70)))
    fig, (ax1, ax2) = plt.subplots(1, 2)
    layers = add_relief_basemap([ax1, ax2], dem_path=dem_path, imagery=imagery)
    for ax in (ax1, ax2):
        np.testing.assert_array_equal(ax.images[0].get_array(), layers["final_rgba"])


def test_imagery_and_source_together_raise(tmp_path: Path, dem_path: Path) -> None:
    imagery = write_raster(tmp_path / "img.tif", constant_rgb((1, 2, 3)))
    with pytest.raises(ValueError, match="imagery .* OR source"):
        plot_dem_basemap_luminosity_relief(dem_path=dem_path, imagery=imagery, source="x", show=False)
    with pytest.raises(ValueError, match="imagery is an empty list"):
        plot_dem_basemap_luminosity_relief(dem_path=dem_path, imagery=[], show=False)
