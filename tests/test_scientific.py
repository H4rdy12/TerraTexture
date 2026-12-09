"""
Tests for :mod:`TerraTexture.scientific` (scientific data on relief).

The relief is built for real from a synthetic DEM -- rugged "bedrock" in
the west half, smooth "ice" in the east -- with a constant local imagery
GeoTIFF instead of web tiles, so nothing touches the network.

Covers:

- The point of the module: data colours replace the imagery, the
  colormap's colours survive shading (exact with ``shade_strength=0``,
  lightness within ``shade_strength / 2`` otherwise, hue unchanged),
  and ``texture_stretch="region"`` gives the smooth region real contrast.
- Inputs: on-grid arrays, arrays with transform/CRS in another CRS,
  GeoTIFF paths, placeholder nodata, xarray DataArrays (rioxarray,
  plain coordinates, ascending y), Datasets, Zarr stores.
- Masks: include / exclude as relief-grid and data-grid arrays,
  ``(array, transform, crs)``, raster files, shapely geometries,
  GeoDataFrames and vector files.
- Several datasets: priority, separate colour limits and colour bars.
- ``plot_scientific`` keyword routing, relief re-use, saving, errors.

Dependencies:
    rasterio (skipped without it); xarray / rioxarray / zarr / geopandas
    tests skip individually without the ``science`` extra.

Examples:
    Run just this file::

        pytest tests/test_scientific.py -v
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from rasterio.transform import from_origin  # noqa: E402
from rasterio.warp import transform_bounds  # noqa: E402

from TerraTexture.basemap import plot_dem_basemap_luminosity_relief  # noqa: E402
from TerraTexture.blend import _lum  # noqa: E402
from TerraTexture.scientific import (  # noqa: E402
    ScienceLayer,
    compose_scientific,
    plot_scientific,
)

CRS = "EPSG:32622"
SHAPE = (60, 80)
CELL = 10.0
TRANSFORM = from_origin(500000, 7700600, CELL, CELL)
WEST, NORTH = 500000, 7700600
EAST, SOUTH = WEST + SHAPE[1] * CELL, NORTH - SHAPE[0] * CELL
ICE = np.zeros(SHAPE, dtype=bool)
ICE[:, 40:] = True


def write_tif(path: Path, data: np.ndarray, transform: Any = TRANSFORM, crs: str | None = CRS, **kw: Any) -> Path:
    """Write a (H, W) or (B, H, W) array as a GeoTIFF."""
    data = data[np.newaxis] if data.ndim == 2 else data
    with rasterio.open(
        path, "w", driver="GTiff", height=data.shape[1], width=data.shape[2], count=data.shape[0],
        dtype=data.dtype, crs=crs, transform=transform, **kw,
    ) as dst:
        dst.write(data)
    return path


def synthetic_dem() -> np.ndarray:
    """Rugged bedrock (west) next to a smooth, gently sloping ice surface (east)."""
    rows, cols = np.mgrid[0:SHAPE[0], 0:SHAPE[1]].astype(np.float32)
    rng = np.random.default_rng(0)
    bedrock = 400 + 80 * np.sin(rows / 3) * np.cos(cols / 2.5) + 30 * rng.standard_normal(SHAPE)
    ice = 300 + 0.5 * rows + 0.6 * np.sin(cols / 2) + 0.4 * np.cos(rows / 1.7)
    return np.where(ICE, ice, bedrock).astype(np.float32)


@pytest.fixture(autouse=True)
def _close_figures() -> Any:
    """Close every figure after each test."""
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def files(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """DEM and imagery GeoTIFFs on the test grid."""
    root = tmp_path_factory.mktemp("science")
    imagery = np.stack([np.full(SHAPE, v, np.uint8) for v in (90, 140, 70)])  # green "imagery"
    return {
        "dem": write_tif(root / "dem.tif", synthetic_dem()),
        "imagery": write_tif(root / "imagery.tif", imagery),
        "root": root,
    }


@pytest.fixture(scope="module")
def relief(files: dict[str, Path]) -> dict[str, Any]:
    """Relief layers built once from the DEM and imagery."""
    fig, _ax, layers = plot_dem_basemap_luminosity_relief(
        dem_path=files["dem"], imagery=files["imagery"], show=False,
    )
    plt.close(fig)
    return layers


@pytest.fixture
def relief_rgb(relief: dict[str, Any]) -> dict[str, Any]:
    """The same relief as if built from web tiles (RGB, no final_rgba)."""
    return {k: v for k, v in relief.items() if k not in ("final_rgba", "alpha")}


def dhdt_on_grid() -> np.ndarray:
    """Elevation-change-like values, on the ice half only."""
    cols = np.arange(SHAPE[1], dtype=np.float32)
    values = np.broadcast_to(-6 + 0.15 * (cols - 40), SHAPE).astype(np.float32)
    return np.where(ICE, values, np.nan).astype(np.float32)


def expected_colours(values: np.ndarray, cmap: str = "RdBu", **norm_kw: Any) -> np.ndarray:
    """What the plain colormap gives, for comparison."""
    norm = TwoSlopeNorm(**norm_kw) if "vcenter" in norm_kw else matplotlib.colors.Normalize(**norm_kw)
    return plt.get_cmap(cmap)(norm(values))[..., :3].astype(np.float32)


# ---------------------------------------------------------------------------
# The colormap survives
# ---------------------------------------------------------------------------

def test_relief_layers_carry_what_scientific_needs(relief: dict[str, Any]) -> None:
    assert relief["dem"].shape == SHAPE
    assert set(relief["relief_params"]) == {"azimuth", "altitude", "curvature_std", "hillshade_std"}


def test_data_replaces_imagery_and_rest_is_untouched(relief_rgb: dict[str, Any]) -> None:
    image, [result] = compose_scientific(relief_rgb, ScienceLayer(dhdt_on_grid(), cmap="RdBu", vmin=-8, vmax=8))
    assert image.shape == SHAPE + (3,)
    np.testing.assert_array_equal(result["region"], ICE)
    np.testing.assert_array_equal(image[~ICE], relief_rgb["final"][~ICE])


def test_zero_shade_strength_gives_exact_colormap(relief_rgb: dict[str, Any]) -> None:
    values = dhdt_on_grid()
    image, _ = compose_scientific(
        relief_rgb, ScienceLayer(values, cmap="RdBu", vmin=-8, vmax=2, vcenter=0, shade_strength=0),
    )
    np.testing.assert_allclose(image[ICE], expected_colours(values, vcenter=0, vmin=-8, vmax=2)[ICE], atol=1e-6)


@pytest.mark.parametrize("strength", [0.2, 0.35, 0.6])
def test_shading_moves_lightness_by_at_most_half_the_strength(relief_rgb: dict[str, Any], strength: float) -> None:
    values = dhdt_on_grid()
    target = expected_colours(values, vcenter=0, vmin=-8, vmax=2)
    image, _ = compose_scientific(
        relief_rgb, ScienceLayer(values, cmap="RdBu", vmin=-8, vmax=2, vcenter=0, shade_strength=strength),
    )
    shift = np.abs(_lum(image[ICE][:, None, :]) - _lum(target[ICE][:, None, :]))
    assert shift.max() <= strength / 2 + 1e-4
    assert shift.max() > 0.01  # relief really is visible


def test_hue_is_preserved(relief_rgb: dict[str, Any]) -> None:
    import colorsys

    values = dhdt_on_grid()
    target = expected_colours(values, vcenter=0, vmin=-8, vmax=2)[ICE]
    image, _ = compose_scientific(relief_rgb, ScienceLayer(values, cmap="RdBu", vmin=-8, vmax=2, vcenter=0))
    shaded = image[ICE]
    saturated = target.max(axis=1) - target.min(axis=1) > 0.2  # hue is meaningless for greys
    for got, want in zip(shaded[saturated][::50], target[saturated][::50]):
        hue_got, hue_want = colorsys.rgb_to_hls(*got)[0], colorsys.rgb_to_hls(*want)[0]
        assert min(abs(hue_got - hue_want), 1 - abs(hue_got - hue_want)) < 0.02


def test_region_stretch_gives_smooth_ice_more_texture(relief_rgb: dict[str, Any]) -> None:
    layer = ScienceLayer(np.full(SHAPE, 1.0, np.float32), cmap="Greys", vmin=0, vmax=2, include=ICE)
    region, _ = compose_scientific(relief_rgb, layer, texture_stretch="region")
    scene, _ = compose_scientific(relief_rgb, layer, texture_stretch="scene")
    # ~1.75x on the numpy reference path (what CI runs); keep margin for the Rust kernels.
    assert _lum(region[ICE][:, None, :]).std() > 1.5 * _lum(scene[ICE][:, None, :]).std()


def test_soft_light_shading_also_keeps_colours(relief_rgb: dict[str, Any]) -> None:
    values = dhdt_on_grid()
    flat, _ = compose_scientific(
        relief_rgb, ScienceLayer(values, cmap="RdBu", vmin=-8, vmax=8, shade_strength=0), shading="soft_light",
    )
    shaded, _ = compose_scientific(relief_rgb, ScienceLayer(values, cmap="RdBu", vmin=-8, vmax=8),
                                   shading="soft_light")
    np.testing.assert_allclose(flat[ICE], expected_colours(values, vmin=-8, vmax=8)[ICE], atol=1e-6)
    assert 0 < np.abs(shaded[ICE] - flat[ICE]).mean() < 0.15


def test_rgba_relief_makes_data_opaque(relief: dict[str, Any], files: dict[str, Path], tmp_path: Path) -> None:
    half = write_tif(tmp_path / "half.tif", np.full((3, 60, 20), 200, np.uint8),
                     transform=from_origin(WEST + 600, NORTH, CELL, CELL))  # imagery on the far east only
    fig, _ax, layers = plot_dem_basemap_luminosity_relief(dem_path=files["dem"], imagery=half, show=False)
    plt.close(fig)
    image, _ = compose_scientific(layers, dhdt_on_grid())
    assert image.shape == SHAPE + (4,)
    assert (image[ICE, 3] == 1).all()          # data shown even where imagery was missing
    assert (image[:, :40, 3] == 0).all()       # no data, no imagery: still transparent


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def test_array_in_another_crs_is_reprojected(relief_rgb: dict[str, Any]) -> None:
    west, south, east, north = transform_bounds(CRS, "EPSG:4326", WEST + 400, SOUTH, EAST, NORTH)
    geo_transform = rasterio.transform.from_bounds(west, south, east, north, 40, 60)
    _, [result] = compose_scientific(
        relief_rgb, ScienceLayer(np.full((60, 40), -3.0, np.float32), transform=geo_transform, crs="EPSG:4326"),
    )
    assert 0.4 < result["region"].mean() < 0.6
    assert np.nanmean(result["values"]) == pytest.approx(-3.0)


def test_geotiff_path_and_file_nodata(relief_rgb: dict[str, Any], tmp_path: Path) -> None:
    values = np.where(ICE, dhdt_on_grid(), -9999).astype(np.float32)
    path = write_tif(tmp_path / "dhdt.tif", values, nodata=-9999)
    _, [result] = compose_scientific(relief_rgb, str(path))
    np.testing.assert_array_equal(result["region"], ICE)


def test_placeholder_nodata(relief_rgb: dict[str, Any]) -> None:
    values = np.where(ICE, dhdt_on_grid(), -9999).astype(np.float32)
    _, [unmasked] = compose_scientific(relief_rgb, ScienceLayer(values))
    _, [masked] = compose_scientific(relief_rgb, ScienceLayer(values, nodata=-9999))
    assert unmasked["region"].all()
    np.testing.assert_array_equal(masked["region"], ICE)


def test_multiband_raster_band_choice(relief_rgb: dict[str, Any], tmp_path: Path) -> None:
    path = write_tif(tmp_path / "two.tif", np.stack([np.full(SHAPE, 1, np.float32), np.full(SHAPE, 7, np.float32)]))
    _, [result] = compose_scientific(relief_rgb, ScienceLayer(path, band=2))
    assert np.nanmax(result["values"]) == 7
    with pytest.raises(ValueError, match="band=3"):
        compose_scientific(relief_rgb, ScienceLayer(path, band=3))


def test_dataarray_with_rioxarray(relief_rgb: dict[str, Any]) -> None:
    pytest.importorskip("rioxarray")
    import xarray as xr

    da = xr.DataArray(dhdt_on_grid(), dims=("y", "x"), coords={
        "y": NORTH - CELL * (np.arange(SHAPE[0]) + 0.5), "x": WEST + CELL * (np.arange(SHAPE[1]) + 0.5),
    }).rio.write_crs(CRS)
    _, [result] = compose_scientific(relief_rgb, da)
    np.testing.assert_array_equal(result["region"], ICE)


def test_dataarray_with_coords_and_crs_attr_ascending_y(relief_rgb: dict[str, Any]) -> None:
    xr = pytest.importorskip("xarray")
    values = dhdt_on_grid()
    da = xr.DataArray(values[::-1], dims=("northing", "easting"), coords={
        "northing": SOUTH + CELL * (np.arange(SHAPE[0]) + 0.5),   # ascending
        "easting": WEST + CELL * (np.arange(SHAPE[1]) + 0.5),
    }, attrs={"crs": CRS})
    _, [result] = compose_scientific(relief_rgb, da)
    np.testing.assert_allclose(result["values"][ICE], values[ICE], atol=1e-4)


def test_dataarray_errors(relief_rgb: dict[str, Any]) -> None:
    xr = pytest.importorskip("xarray")
    coords = {"y": NORTH - CELL * (np.arange(SHAPE[0]) + 0.5), "x": WEST + CELL * (np.arange(SHAPE[1]) + 0.5)}
    cube = xr.DataArray(np.zeros((2,) + SHAPE), dims=("time", "y", "x"), coords=coords, attrs={"crs": CRS})
    with pytest.raises(ValueError, match="select one 2-D slice"):
        compose_scientific(relief_rgb, cube)
    with pytest.raises(ValueError, match="no CRS"):
        compose_scientific(relief_rgb, xr.DataArray(np.zeros(SHAPE), dims=("y", "x"), coords=coords))


def test_dataset_variable_choice_and_zarr(relief_rgb: dict[str, Any], tmp_path: Path) -> None:
    xr = pytest.importorskip("xarray")
    pytest.importorskip("zarr")
    coords = {"y": NORTH - CELL * (np.arange(SHAPE[0]) + 0.5), "x": WEST + CELL * (np.arange(SHAPE[1]) + 0.5)}
    ds = xr.Dataset({
        "dhdt": (("y", "x"), dhdt_on_grid()),
        "speed": (("y", "x"), np.full(SHAPE, 5.0, np.float32)),
    }, coords=coords)
    ds["dhdt"].attrs["crs"] = CRS
    ds["speed"].attrs["crs"] = CRS
    with pytest.raises(ValueError, match="choose one with variable="):
        compose_scientific(relief_rgb, ds)
    store = tmp_path / "cube.zarr"
    ds.to_zarr(store)
    _, [result] = compose_scientific(relief_rgb, ScienceLayer(store, variable="dhdt"))
    np.testing.assert_array_equal(result["region"], ICE)
    with pytest.raises(ValueError, match="no variable 'velocity'"):
        compose_scientific(relief_rgb, ScienceLayer(str(store), variable="velocity"))


def test_wrong_shape_without_georeferencing_raises(relief_rgb: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="no transform/crs"):
        compose_scientific(relief_rgb, np.zeros((10, 10)))
    with pytest.raises(ValueError, match="crs is missing"):
        compose_scientific(relief_rgb, ScienceLayer(np.zeros((10, 10)), transform=TRANSFORM))
    with pytest.raises(TypeError, match="numeric"):
        compose_scientific(relief_rgb, np.array([["a"]]))


# ---------------------------------------------------------------------------
# Masks
# ---------------------------------------------------------------------------

def test_exclude_and_include_arrays(relief_rgb: dict[str, Any]) -> None:
    values = np.full(SHAPE, 1.0, np.float32)
    exclude = np.zeros(SHAPE, bool)
    exclude[:10] = True
    _, [result] = compose_scientific(relief_rgb, ScienceLayer(values, include=ICE, exclude=exclude))
    np.testing.assert_array_equal(result["region"], ICE & ~exclude)


def test_mask_on_the_data_grid_follows_the_data(relief_rgb: dict[str, Any]) -> None:
    coarse = rasterio.transform.from_origin(WEST, NORTH, 2 * CELL, 2 * CELL)  # 30 x 40 cells
    keep = np.zeros((30, 40), bool)
    keep[:, 20:] = True
    _, [result] = compose_scientific(
        relief_rgb, ScienceLayer(np.ones((30, 40), np.float32), transform=coarse, crs=CRS, include=keep),
    )
    np.testing.assert_array_equal(result["region"], ICE)


def test_mask_tuple_and_raster_file(relief_rgb: dict[str, Any], tmp_path: Path) -> None:
    mask = ICE.astype(np.uint8)
    path = write_tif(tmp_path / "ice.tif", mask)
    for include in [(mask, TRANSFORM, CRS), str(path)]:
        _, [result] = compose_scientific(relief_rgb, ScienceLayer(np.ones(SHAPE, np.float32), include=include))
        np.testing.assert_array_equal(result["region"], ICE)


def test_mask_bad_shape_raises(relief_rgb: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="exclude mask has shape"):
        compose_scientific(relief_rgb, ScienceLayer(np.ones(SHAPE, np.float32), exclude=np.zeros((3, 3), bool)))


def test_shapely_geometry_mask(relief_rgb: dict[str, Any]) -> None:
    shapely = pytest.importorskip("shapely")
    ice_box = shapely.box(WEST + 400, SOUTH, EAST, NORTH)
    _, [result] = compose_scientific(relief_rgb, ScienceLayer(np.ones(SHAPE, np.float32), include=ice_box))
    np.testing.assert_array_equal(result["region"], ICE)
    _, [result] = compose_scientific(relief_rgb, ScienceLayer(np.ones(SHAPE, np.float32), exclude=[ice_box]))
    np.testing.assert_array_equal(result["region"], ~ICE)


def test_geodataframe_and_vector_file_masks_are_reprojected(relief_rgb: dict[str, Any], tmp_path: Path) -> None:
    gpd = pytest.importorskip("geopandas")
    import shapely

    lonlat = transform_bounds(CRS, "EPSG:4326", WEST + 400, SOUTH, EAST, NORTH, densify_pts=50)
    outlines = gpd.GeoDataFrame({"rgi_id": ["RGI-1"]}, geometry=[shapely.box(*lonlat)], crs="EPSG:4326")
    path = tmp_path / "rgi.gpkg"
    outlines.to_file(path)
    for include in (outlines, str(path)):
        _, [result] = compose_scientific(relief_rgb, ScienceLayer(np.ones(SHAPE, np.float32), include=include))
        assert (result["region"] == ICE).mean() > 0.97  # lon/lat box edges vs UTM cells
    with pytest.raises(ValueError, match="no CRS"):
        compose_scientific(relief_rgb, ScienceLayer(np.ones(SHAPE, np.float32),
                                                    include=gpd.GeoDataFrame(geometry=[shapely.box(0, 0, 1, 1)])))


# ---------------------------------------------------------------------------
# Several datasets and colour limits
# ---------------------------------------------------------------------------

def test_first_dataset_wins_overlaps(relief_rgb: dict[str, Any]) -> None:
    first = ScienceLayer(dhdt_on_grid(), cmap="RdBu", label="dh/dt")
    second = ScienceLayer(np.full(SHAPE, 3.0, np.float32), cmap="viridis", label="speed")
    _, (a, b) = compose_scientific(relief_rgb, [first, second])
    np.testing.assert_array_equal(a["region"], ICE)
    np.testing.assert_array_equal(b["region"], ~ICE)
    assert (a["label"], b["label"]) == ("dh/dt", "speed")


def test_colour_limits_come_from_visible_data_only(
    relief_rgb: dict[str, Any], caplog: pytest.LogCaptureFixture,
) -> None:
    values = np.where(ICE, 1.0, 1000.0).astype(np.float32)
    values[0, 79] = 3.0
    with caplog.at_level(logging.INFO, logger="TerraTexture.scientific"):
        _, [result] = compose_scientific(relief_rgb, ScienceLayer(values, include=ICE))
    norm = result["mappable"].norm
    assert (norm.vmin, norm.vmax) == (1.0, 3.0)
    assert "inferred from the visible data" in caplog.text


def test_vcenter_builds_two_slope_norm(relief_rgb: dict[str, Any]) -> None:
    _, [result] = compose_scientific(relief_rgb, ScienceLayer(dhdt_on_grid(), vcenter=0))
    norm = result["mappable"].norm
    assert isinstance(norm, TwoSlopeNorm) and norm.vmin < 0 < norm.vmax
    with pytest.raises(ValueError, match="vcenter=5"):
        compose_scientific(relief_rgb, ScienceLayer(dhdt_on_grid(), vmin=-8, vmax=2, vcenter=5))


def test_no_visible_data_warns(relief_rgb: dict[str, Any], caplog: pytest.LogCaptureFixture) -> None:
    image, [result] = compose_scientific(relief_rgb, ScienceLayer(dhdt_on_grid(), include=~ICE))
    assert not result["region"].any()
    np.testing.assert_array_equal(image, relief_rgb["final"])
    assert "no visible cells" in caplog.text


@pytest.mark.parametrize("kwargs, match", [
    ({"shade_strength": 2}, "shade_strength"),
    ({"band": 0}, "band"),
])
def test_science_layer_validation(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        ScienceLayer(np.zeros(SHAPE), **kwargs)


def test_compose_option_and_relief_validation(relief_rgb: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="shading"):
        compose_scientific(relief_rgb, dhdt_on_grid(), shading="multiply")
    with pytest.raises(ValueError, match="texture_stretch"):
        compose_scientific(relief_rgb, dhdt_on_grid(), texture_stretch="local")
    old = {k: v for k, v in relief_rgb.items() if k not in ("dem", "relief_params")}
    with pytest.raises(ValueError, match=r"missing \['dem', 'relief_params'\]"):
        compose_scientific(old, dhdt_on_grid())
    with pytest.raises(TypeError, match="Mix of ScienceLayer"):
        compose_scientific(relief_rgb, [ScienceLayer(dhdt_on_grid()), dhdt_on_grid()])


# ---------------------------------------------------------------------------
# plot_scientific
# ---------------------------------------------------------------------------

def test_plot_builds_relief_and_routes_keywords(files: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "science.png"
    fig, ax, layers = plot_scientific(
        dhdt_on_grid(), dem_path=files["dem"], imagery=files["imagery"], azimuth=200,
        cmap="RdBu", vcenter=0, label="dh/dt (m/yr)", out_fig=out, show=False,
    )
    assert out.exists()
    assert layers["relief_params"]["azimuth"] == 200
    assert layers["science_final"].shape[:2] == SHAPE
    assert layers["science"][0]["label"] == "dh/dt (m/yr)"
    assert any(a.get_ylabel() == "dh/dt (m/yr)" for a in fig.axes if a is not ax)


def test_plot_reuses_relief_and_draws_one_colorbar_per_dataset(relief: dict[str, Any]) -> None:
    fig, ax = plt.subplots()
    out_fig, out_ax, _ = plot_scientific(
        [ScienceLayer(dhdt_on_grid(), label="a"), ScienceLayer(np.ones(SHAPE, np.float32), label="b")],
        relief_layers=relief, ax=ax, show=False,
    )
    assert out_ax is ax and out_fig is fig
    assert len(fig.axes) == 3  # map + 2 colour bars
    _f, _a, _ = plot_scientific(dhdt_on_grid(), relief_layers=relief, colorbar=False, show=False)
    assert len(_f.axes) == 1


def test_plot_keyword_errors(relief: dict[str, Any], files: dict[str, Path]) -> None:
    with pytest.raises(TypeError, match="unexpected keyword"):
        plot_scientific(dhdt_on_grid(), relief_layers=relief, colour_map="RdBu", show=False)
    with pytest.raises(TypeError, match="go inside the ScienceLayer"):
        plot_scientific(ScienceLayer(dhdt_on_grid()), relief_layers=relief, cmap="RdBu", show=False)
    with pytest.raises(ValueError, match="relief_layers OR relief options"):
        plot_scientific(dhdt_on_grid(), relief_layers=relief, dem_path=files["dem"], show=False)
    with pytest.raises(ValueError, match="shading"):
        plot_scientific(dhdt_on_grid(), dem_path="never-read.tif", shading="nope", show=False)
