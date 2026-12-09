"""
Scientific data on relief, with the colormap's colours preserved.

Where a scientific dataset (elevation change, velocity, temperature, ...)
has values, its colormap *replaces* the basemap imagery; elsewhere the
usual imagery-draped relief shows. Terrain texture is then added to the
data as gentle lightening / darkening around the colormap's own colours,
so the colours keep their meaning: a pale "no change" stays pale and a
deep red stays deep red.

Compared with :func:`TerraTexture.overlay.burn_data_onto_relief`, which
*replaces* the colours' lightness with the terrain's (washing diverging
colormaps out), and with drawing data semi-transparently over imagery
(which averages imagery, relief and data together), this keeps:

- **The colormap**: the relief shifts each colour's lightness by at most
  ``shade_strength / 2`` and never changes its hue or saturation.
- **Texture where the data is**: hillshade and curvature are stretched
  with statistics from each dataset's own region. Smooth ice is no
  longer flattened to grey by the contrast of surrounding bedrock.

Pipeline::

    DEM ─► relief layers (basemap.plot_dem_basemap_luminosity_relief)
    data ─► onto the DEM grid ─► NaN / nodata / include / exclude masks
         ─► colormap (cmap, norm / vmin / vmax / vcenter)
    texture = hillshade x curvature, stretched inside the data region
    data pixels:  lightness = L(colormap) + shade_strength * (texture - 0.5)
    other pixels: the imagery-draped relief, unchanged

Inputs (each dataset):

- numpy arrays, with ``transform`` + ``crs`` (or already on the relief
  grid, i.e. the same shape and no transform);
- ``xarray.DataArray`` / ``Dataset`` (rioxarray metadata, or regular
  ``x`` / ``y`` coordinates plus a CRS);
- paths: GeoTIFF / COG / anything GDAL reads, Zarr stores, NetCDF files.

Masks (``include`` / ``exclude``): boolean arrays (relief grid or the
data's own grid), ``(array, transform, crs)`` tuples, DataArrays, raster
files (non-zero = True), or vector polygons -- a shapefile / GeoPackage /
GeoJSON path, a GeoDataFrame, or shapely geometries (e.g. RGI glacier
outlines to keep data on ice only).

Several datasets can be layered with :class:`ScienceLayer`; where they
overlap, the first one wins. Each gets its own colormap and colour bar.

Public API:

- :func:`plot_scientific` -- build relief + composite + plot with colour
  bars in one call.
- :func:`compose_scientific` -- just the composite, from an existing
  relief ``layers`` dict.
- :class:`ScienceLayer` -- one dataset and how to show it.

Dependencies:
    rasterio and matplotlib (the ``raster`` extra). xarray / rioxarray /
    zarr for DataArrays and Zarr / NetCDF, geopandas for vector masks:
    the ``science`` extra.

Examples:
    dh/dt on glacier ice only, over your DEM and web imagery::

        fig, ax, layers = plot_scientific(
            "dhdt_2010_2020.tif",
            dem_path="helheim_dem.tif",
            cmap="RdBu", vcenter=0, vmin=-8, vmax=2,
            include="rgi_outlines.shp",
            label="dh/dt (m/yr)",
        )

    Two datasets, re-using relief already built::

        fig, ax, _ = plot_scientific(
            [ScienceLayer(dhdt, transform=t, crs=crs, cmap="RdBu", vcenter=0, label="dh/dt"),
             ScienceLayer("velocity.zarr", variable="v", cmap="viridis", label="speed (m/d)")],
            relief_layers=layers,
        )
"""

from __future__ import annotations

import inspect
import logging
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .blend import _lum, luminosity_blend, soft_light
from .derivatives import curvatures, hillshade
from .stretch import stretch_std

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# How data colours are shaded by the relief.
_SHADING = ("lightness", "soft_light")

# Where the texture's contrast stretch is computed.
_TEXTURE_STRETCH = ("region", "scene")

# relief_layers keys this module needs.
_REQUIRED_KEYS = ("final", "transform", "crs", "shape", "extent", "dem", "relief_params")

# File suffixes opened with xarray rather than rasterio.
_XARRAY_SUFFIXES = (".zarr", ".nc", ".nc4", ".netcdf", ".cdf", ".h5", ".hdf5", ".he5")

# File suffixes read as vector masks.
_VECTOR_SUFFIXES = (".shp", ".gpkg", ".geojson", ".json", ".fgb", ".parquet", ".geoparquet", ".kml", ".gml")

# Cells of padding when cropping a DataArray to the relief grid before loading.
_CROP_PAD = 2


# ---------------------------------------------------------------------------
# Dataset description
# ---------------------------------------------------------------------------

@dataclass
class ScienceLayer:
    """
    One scientific dataset and how to show it.

    Attributes:
        data (Any): numpy array, ``xarray.DataArray`` / ``Dataset``, or a
            path (GeoTIFF / any GDAL raster, Zarr store, NetCDF file).
        cmap (Any): Matplotlib colormap name or object.
        vmin (float | None): Lower colour limit; inferred from the
            visible data if omitted.
        vmax (float | None): Upper colour limit; inferred likewise.
        vcenter (float | None): Centre of a diverging colormap (e.g. 0
            for dh/dt): builds a ``TwoSlopeNorm``.
        norm (Any): Explicit matplotlib norm; overrides the three above.
        transform (Affine | None): Grid transform for array data. Not
            needed for paths, rioxarray DataArrays, or arrays already on
            the relief grid.
        crs (Any): CRS for array data, same rule as ``transform``.
        variable (str | None): Variable to use from an xarray Dataset /
            Zarr store / NetCDF file with several.
        band (int): Band to read from a multi-band raster file.
        nodata (float | None): Placeholder value meaning "no data" (e.g.
            ``-9999``), on top of NaN and the file's own nodata.
        include (Any): Mask of where to show the data (True = show),
            e.g. RGI glacier outlines. See the module docstring.
        exclude (Any): Mask of where *not* to show it (True = hide),
            e.g. debris-covered ice or a land-class you want imagery for.
        label (str | None): Colour-bar label.
        resampling (str): How data is resampled onto the relief grid:
            ``"bilinear"`` (default) or ``"nearest"`` for categorical data
            (any rasterio ``Resampling`` name).
        shade_strength (float): 0-1, how strongly relief shades the
            colours. With ``"lightness"`` shading each colour's lightness
            moves by at most half this. 0 = flat colormap.
    """

    data: Any
    cmap: Any = "RdBu_r"
    vmin: float | None = None
    vmax: float | None = None
    vcenter: float | None = None
    norm: Any = None
    transform: Any = None
    crs: Any = None
    variable: str | None = None
    band: int = 1
    nodata: float | None = None
    include: Any = None
    exclude: Any = None
    label: str | None = None
    resampling: str = "bilinear"
    shade_strength: float = 0.35

    def __post_init__(self) -> None:
        """Validate the options that don't need any I/O."""
        if not (isinstance(self.shade_strength, (int, float)) and 0 <= self.shade_strength <= 1):
            raise ValueError(f"shade_strength must be between 0 and 1; got {self.shade_strength!r}")
        if self.data is None:
            raise ValueError("ScienceLayer needs data")
        if not (isinstance(self.band, int) and self.band >= 1):
            raise ValueError(f"band must be a positive integer (1-based); got {self.band!r}")


_LAYER_FIELDS = {f.name for f in fields(ScienceLayer)} - {"data"}


@dataclass
class _Grid:
    """The relief grid every dataset is brought onto."""

    transform: Any
    crs: Any
    shape: tuple[int, int]

    @classmethod
    def from_layers(cls, layers: Mapping[str, Any]) -> _Grid:
        """Read the grid from a relief ``layers`` dict."""
        return cls(layers["transform"], layers["crs"], tuple(int(n) for n in layers["shape"]))


@dataclass
class _Native:
    """A dataset's own grid, so masks given on that grid can follow it."""

    shape: tuple[int, int]
    transform: Any
    crs: Any


# ---------------------------------------------------------------------------
# Optional imports
# ---------------------------------------------------------------------------

def _xarray():
    """Import xarray (and rioxarray's accessor, if installed)."""
    try:
        import xarray as xr
    except ImportError as exc:
        raise ImportError(
            "xarray DataArrays and Zarr / NetCDF files need xarray; install the `science` extra."
        ) from exc
    try:
        import rioxarray  # noqa: F401  (registers the .rio accessor)
    except ImportError:
        logger.debug("rioxarray not installed; using x/y coordinates and CRS attributes")
    return xr


def _is_xarray(obj: Any) -> bool:
    """Return whether ``obj`` is an xarray DataArray or Dataset (without importing xarray)."""
    return type(obj).__module__.startswith("xarray.") and hasattr(obj, "dims")


def _is_path(obj: Any) -> bool:
    """Return whether ``obj`` is a filesystem path or URL string."""
    return isinstance(obj, (str, os.PathLike))


def _is_xarray_path(path: Path) -> bool:
    """Return whether a path should be opened with xarray (Zarr / NetCDF / HDF)."""
    if path.suffix.lower() in _XARRAY_SUFFIXES:
        return True
    return path.is_dir() and any((path / marker).exists() for marker in (".zgroup", ".zarray", "zarr.json"))


# ---------------------------------------------------------------------------
# Getting data onto the relief grid
# ---------------------------------------------------------------------------

def _reproject(values: np.ndarray, transform: Any, crs: Any, grid: _Grid, resampling: str) -> np.ndarray:
    """
    Reproject a 2-D float array onto the relief grid (NaN = no data / not covered).

    Args:
        values (np.ndarray): 2-D float32, NaN = nodata.
        transform (Any): Source transform.
        crs (Any): Source CRS.
        grid (_Grid): Target grid.
        resampling (str): rasterio ``Resampling`` name.

    Returns:
        np.ndarray: ``grid.shape`` float32.

    Raises:
        ValueError: For an invalid CRS or resampling name.
        RuntimeError: If rasterio fails to reproject.
    """
    from rasterio.enums import Resampling
    from rasterio.errors import CRSError, RasterioError
    from rasterio.warp import reproject

    try:
        method = Resampling[resampling]
    except KeyError:
        raise ValueError(
            f"Unknown resampling {resampling!r}; expected one of {sorted(m.name for m in Resampling)}"
        ) from None
    values = np.asarray(values, dtype=np.float32)
    out = np.full(grid.shape, np.nan, dtype=np.float32)
    try:
        reproject(
            source=values, destination=out,
            src_transform=transform, src_crs=crs, dst_transform=grid.transform, dst_crs=grid.crs,
            src_nodata=np.nan, dst_nodata=np.nan, resampling=method,
        )
    except CRSError as exc:
        raise ValueError(f"Invalid CRS (source {crs!r}, relief {grid.crs!r}): {exc}") from exc
    except RasterioError as exc:
        raise RuntimeError(f"Reprojecting onto the relief grid failed: {exc}") from exc
    return out


def _as_2d(values: Any, what: str) -> np.ndarray:
    """
    Coerce to a 2-D array, squeezing one leading band axis.

    Args:
        values (Any): Array-like (masked arrays become NaN).
        what (str): Name for error messages.

    Returns:
        np.ndarray: 2-D array.

    Raises:
        TypeError: If not numeric / boolean.
        ValueError: If not 2-D.
    """
    if isinstance(values, np.ma.MaskedArray):
        values = values.astype(np.float32).filled(np.nan)
    array = np.asarray(values)
    if array.dtype.kind not in "biuf":
        raise TypeError(f"{what} must be numeric or boolean; got dtype {array.dtype}")
    if array.ndim == 3 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 2:
        raise ValueError(f"{what} must be 2-D (or one band shaped (1, H, W)); got shape {array.shape}")
    return array


def _coords_transform(da: Any) -> tuple[Any, bool]:
    """
    Build an affine transform from a DataArray's regular 1-D x/y coordinates.

    Args:
        da (Any): 2-D DataArray with dims ``(y, x)``.

    Returns:
        tuple: ``(transform, flip_y)`` -- ``flip_y`` is True when ``y``
            increases downwards in the array (ascending coordinates), so
            the values must be flipped to match a north-up transform.

    Raises:
        ValueError: If the coordinates are missing or irregular.
    """
    from affine import Affine

    y_dim, x_dim = da.dims
    try:
        x = np.asarray(da[x_dim].values, dtype=float)
        y = np.asarray(da[y_dim].values, dtype=float)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"DataArray dims {da.dims} have no numeric coordinates; pass transform= and crs="
        ) from exc
    if x.size < 2 or y.size < 2:
        raise ValueError("DataArray needs at least 2 x and 2 y coordinates to infer its grid")
    dx, dy = np.diff(x), np.diff(y)
    if not (np.allclose(dx, dx[0], rtol=1e-6) and np.allclose(dy, dy[0], rtol=1e-6)):
        raise ValueError("DataArray x/y coordinates aren't regularly spaced; pass transform=")
    flip_y = dy[0] > 0
    res_x, res_y = dx[0], abs(dy[0])
    top = y.max() + res_y / 2
    return Affine(res_x, 0, x[0] - res_x / 2, 0, -res_y, top), flip_y


def _dataarray_crs(da: Any) -> Any:
    """
    Find a DataArray's CRS: rioxarray, then ``crs`` / ``spatial_ref`` attributes.

    Args:
        da (Any): The DataArray.

    Returns:
        Any: The CRS, or ``None`` if none is recorded.
    """
    rio = getattr(da, "rio", None)
    if rio is not None:
        try:
            if rio.crs is not None:
                return rio.crs
        except Exception as exc:  # noqa: BLE001 - optional metadata
            logger.debug("No CRS from .rio: %s", exc)
    for key in ("crs", "crs_wkt", "spatial_ref", "proj4"):
        if key in da.attrs:
            return da.attrs[key]
    if "spatial_ref" in da.coords:
        attrs = da.coords["spatial_ref"].attrs
        for key in ("crs_wkt", "spatial_ref"):
            if key in attrs:
                return attrs[key]
    return None


def _pick_variable(ds: Any, variable: str | None, source: str) -> Any:
    """
    Choose one DataArray from an xarray Dataset.

    Args:
        ds (Any): The Dataset.
        variable (str | None): Requested variable.
        source (str): Description for error messages.

    Returns:
        Any: The DataArray.

    Raises:
        ValueError: If the variable is missing or ambiguous.
    """
    names = list(ds.data_vars)
    if variable is not None:
        if variable not in ds:
            raise ValueError(f"{source} has no variable {variable!r}; variables: {names}")
        return ds[variable]
    if len(names) == 1:
        return ds[names[0]]
    raise ValueError(f"{source} has variables {names}; choose one with variable=")


def _dataarray_to_grid_input(
    da: Any, transform: Any, crs: Any, grid: _Grid | None,
) -> tuple[np.ndarray, Any, Any]:
    """
    Turn a DataArray into ``(2-D values, transform, crs)``, loading only what's needed.

    When the grid is known, the DataArray is cropped to the relief's
    footprint (plus a small margin) *before* ``.values`` is read, so a
    large Zarr cube loads only the part being mapped.

    Args:
        da (Any): The DataArray.
        transform (Any): Explicit transform, or ``None`` to infer.
        crs (Any): Explicit CRS, or ``None`` to infer.
        grid (_Grid | None): The relief grid, for cropping.

    Returns:
        tuple: ``(values, transform, crs)``.

    Raises:
        ValueError: If the DataArray isn't 2-D, or its grid / CRS can't
            be determined.
    """
    extra = [d for d in da.dims if da.sizes[d] == 1]
    if extra:
        da = da.squeeze(extra, drop=True)
    if da.ndim != 2:
        raise ValueError(
            f"DataArray has dims {dict(da.sizes)}; select one 2-D slice first, "
            f"e.g. da.isel({next(iter(da.dims))}=0) or da.sel(time='2020')"
        )

    flip_y = False
    if transform is None:
        rio = getattr(da, "rio", None)
        try:
            transform = rio.transform() if rio is not None else None
        except Exception as exc:  # noqa: BLE001 - optional metadata
            logger.debug("No transform from .rio: %s", exc)
            transform = None
        if transform is not None and transform.e > 0:  # rioxarray on ascending y
            transform, flip_y = _coords_transform(da)
        elif transform is None or transform.is_identity:
            transform, flip_y = _coords_transform(da)
    crs = crs if crs is not None else _dataarray_crs(da)
    if crs is None:
        raise ValueError(
            "DataArray has no CRS (no rioxarray CRS or crs / spatial_ref attribute); pass crs="
        )

    if grid is not None:
        da, transform = _crop_to_grid(da, transform, crs, grid, flip_y)
    values = np.asarray(da.values)
    if flip_y:
        values = values[::-1]
    return values, transform, crs


def _crop_to_grid(da: Any, transform: Any, crs: Any, grid: _Grid, flip_y: bool) -> tuple[Any, Any]:
    """
    Slice a DataArray to the relief footprint before loading it.

    Args:
        da (Any): 2-D DataArray.
        transform (Any): Its north-up transform.
        crs (Any): Its CRS.
        grid (_Grid): The relief grid.
        flip_y (bool): Whether rows are stored south-first.

    Returns:
        tuple: ``(cropped DataArray, its transform)``. Unchanged if the
            footprint can't be computed.
    """
    from rasterio.errors import CRSError
    from rasterio.transform import array_bounds
    from rasterio.warp import transform_bounds
    from rasterio.windows import Window, from_bounds

    height, width = da.shape
    try:
        bounds = transform_bounds(grid.crs, crs, *array_bounds(*grid.shape, grid.transform))
        window = from_bounds(*bounds, transform=transform)
    except (CRSError, ValueError) as exc:
        logger.debug("Not cropping DataArray: %s", exc)
        return da, transform
    row0 = max(0, math.floor(window.row_off) - _CROP_PAD)
    col0 = max(0, math.floor(window.col_off) - _CROP_PAD)
    row1 = min(height, math.ceil(window.row_off + window.height) + _CROP_PAD)
    col1 = min(width, math.ceil(window.col_off + window.width) + _CROP_PAD)
    if row0 >= row1 or col0 >= col1:
        return da.isel({da.dims[0]: slice(0, 1), da.dims[1]: slice(0, 1)}), transform
    rows = slice(height - row1, height - row0) if flip_y else slice(row0, row1)
    from rasterio.windows import transform as window_transform

    cropped = da.isel({da.dims[0]: rows, da.dims[1]: slice(col0, col1)})
    return cropped, window_transform(Window(col0, row0, col1 - col0, row1 - row0), transform)


def _warp_raster(
    path: Any, band: int, grid: _Grid, resampling: str, *, mask: bool = False,
) -> tuple[np.ndarray, _Native]:
    """
    Read one band of a raster file straight onto the relief grid.

    Goes through a ``WarpedVRT``, so only the blocks covering the relief
    are read (a small AOI in a big mosaic, or a remote COG, stays cheap).

    Args:
        path (Any): Raster path or URL.
        band (int): 1-based band.
        grid (_Grid): The relief grid.
        resampling (str): rasterio ``Resampling`` name.
        mask (bool): Read as a mask: non-zero valid pixels -> True.

    Returns:
        tuple: ``(values, native)`` -- float32 with NaN nodata (or bool
            for ``mask``), and the file's own grid.

    Raises:
        ValueError: If the file has no CRS or ``band`` doesn't exist.
        OSError: If the file can't be read.
    """
    import rasterio
    from rasterio.errors import RasterioError

    from .imagery import _warp_bands

    name = os.fspath(path)
    try:
        with rasterio.open(path) as src:
            if src.crs is None:
                raise ValueError(f"{name} has no CRS, so it can't be aligned to the relief")
            if band > src.count:
                raise ValueError(f"{name} has {src.count} band(s); band={band} doesn't exist")
            native = _Native(src.shape, src.transform, src.crs)
            data, valid = _warp_bands(
                src, [band], grid.crs, grid.transform, grid.shape, "nearest" if mask else resampling,
            )
            values = data[0]
    except RasterioError as exc:
        raise OSError(f"Could not read {name}: {exc}") from exc
    if mask:
        return valid & (values != 0), native
    return np.where(valid, values, np.nan).astype(np.float32), native


def _open_xarray_path(path: Path, variable: str | None) -> Any:
    """
    Open a Zarr store or NetCDF / HDF file as one DataArray.

    Args:
        path (Path): The store / file.
        variable (str | None): Variable to pick.

    Returns:
        Any: Lazily loaded DataArray (nothing read until cropped).

    Raises:
        ImportError: If xarray (or the zarr / NetCDF backend) is missing.
        ValueError: If the variable is missing or ambiguous.
    """
    xr = _xarray()
    is_zarr = path.suffix.lower() == ".zarr" or path.is_dir()
    try:
        ds = xr.open_zarr(path) if is_zarr else xr.open_dataset(path)
    except (ImportError, ValueError) as exc:
        backend = "zarr" if is_zarr else "a NetCDF backend (netCDF4 or h5netcdf)"
        raise ImportError(f"Opening {path} needs {backend}: {exc}") from exc
    if hasattr(ds, "data_vars"):
        return _pick_variable(ds, variable, str(path))
    return ds


def _load_layer(layer: ScienceLayer, grid: _Grid) -> tuple[np.ndarray, _Native | None]:
    """
    Bring one dataset onto the relief grid.

    Args:
        layer (ScienceLayer): The dataset.
        grid (_Grid): The relief grid.

    Returns:
        tuple: ``(values, native)`` -- ``grid.shape`` float32 with NaN
            where there's no data, and the dataset's own grid (``None`` if
            it was given on the relief grid).

    Raises:
        TypeError, ValueError, OSError, ImportError: For unusable input.
    """
    data = layer.data
    if _is_path(data) and not _is_xarray_path(Path(data)):
        values, native = _warp_raster(data, layer.band, grid, layer.resampling)
        return _apply_nodata(values, layer.nodata), native

    if _is_path(data):
        data = _open_xarray_path(Path(data), layer.variable)
    if _is_xarray(data):
        if hasattr(data, "data_vars"):
            data = _pick_variable(data, layer.variable, "Dataset")
        values, transform, crs = _dataarray_to_grid_input(data, layer.transform, layer.crs, grid)
    else:
        values, transform, crs = data, layer.transform, layer.crs

    array = _apply_nodata(_as_2d(values, "data").astype(np.float32), layer.nodata)
    if transform is None and crs is None:
        if array.shape != grid.shape:
            raise ValueError(
                f"data has shape {array.shape} but no transform/crs; pass transform= and crs=, "
                f"or give it on the relief grid {grid.shape}"
            )
        return array, None
    if transform is None or crs is None:
        missing = "transform" if transform is None else "crs"
        raise ValueError(f"data needs both transform and crs; {missing} is missing")
    native = _Native(array.shape, transform, crs)
    return _reproject(array, transform, crs, grid, layer.resampling), native


def _apply_nodata(values: np.ndarray, nodata: float | None) -> np.ndarray:
    """Replace a placeholder nodata value with NaN (copying only if needed)."""
    if nodata is None:
        return values
    values = values.astype(np.float32, copy=True)
    values[values == nodata] = np.nan
    return values


# ---------------------------------------------------------------------------
# Masks
# ---------------------------------------------------------------------------

def _rasterize(geometries: Any, grid: _Grid, all_touched: bool = False) -> np.ndarray:
    """
    Burn polygons (already in the grid CRS) into a boolean mask.

    Args:
        geometries (Any): Iterable of shapely geometries / GeoJSON-like.
        grid (_Grid): The relief grid.
        all_touched (bool): Include every cell a polygon touches.

    Returns:
        np.ndarray: ``grid.shape`` bool.
    """
    from rasterio.features import rasterize

    shapes = [(geom, 1) for geom in geometries if geom is not None and not getattr(geom, "is_empty", False)]
    if not shapes:
        return np.zeros(grid.shape, dtype=bool)
    burned = rasterize(
        shapes, out_shape=grid.shape, transform=grid.transform, fill=0, dtype="uint8", all_touched=all_touched,
    )
    return burned.astype(bool)


def _vector_mask(obj: Any, grid: _Grid) -> np.ndarray:
    """
    Rasterize a vector file / GeoDataFrame / GeoSeries onto the grid.

    Args:
        obj (Any): Path to a vector file, or a geopandas object.
        grid (_Grid): The relief grid.

    Returns:
        np.ndarray: ``grid.shape`` bool.

    Raises:
        ImportError: If geopandas is needed but missing.
        ValueError: If the vector data has no CRS.
    """
    if _is_path(obj):
        try:
            import geopandas as gpd
        except ImportError as exc:
            raise ImportError("Vector masks need geopandas; install the `science` extra.") from exc
        obj = gpd.read_file(obj)
    if obj.crs is None:
        raise ValueError("Vector mask has no CRS; set it (gdf.set_crs(...)) so it can be aligned")
    geoms = obj.to_crs(grid.crs)
    geoms = getattr(geoms, "geometry", geoms)
    return _rasterize(list(geoms), grid)


def _resolve_mask(mask: Any, grid: _Grid, native: _Native | None, name: str) -> np.ndarray | None:
    """
    Turn any accepted mask input into a boolean mask on the relief grid.

    Accepted: ``None``; bool / numeric arrays on the relief grid or on
    the dataset's own grid; ``(array, transform, crs)``; DataArrays;
    raster, Zarr / NetCDF or vector file paths; GeoDataFrames /
    GeoSeries; shapely geometries (or lists of them) in the relief CRS.
    Non-zero / True means "in the mask"; NaN means not.

    Args:
        mask (Any): The mask input.
        grid (_Grid): The relief grid.
        native (_Native | None): The dataset's own grid.
        name (str): ``"include"`` or ``"exclude"``, for messages.

    Returns:
        np.ndarray | None: ``grid.shape`` bool, or ``None``.

    Raises:
        TypeError, ValueError, ImportError: For unusable masks.
    """
    if mask is None:
        return None
    if _is_path(mask):
        path = Path(mask)
        if path.suffix.lower() in _VECTOR_SUFFIXES:
            return _vector_mask(mask, grid)
        if _is_xarray_path(path):
            mask = _open_xarray_path(path, None)
        else:
            return _warp_raster(mask, 1, grid, "nearest", mask=True)[0]
    if hasattr(mask, "to_crs") and hasattr(mask, "crs"):  # GeoDataFrame / GeoSeries
        return _vector_mask(mask, grid)
    if hasattr(mask, "__geo_interface__"):
        return _rasterize([mask], grid)
    if isinstance(mask, (list, tuple)) and mask and all(hasattr(m, "__geo_interface__") for m in mask):
        return _rasterize(mask, grid)
    if isinstance(mask, tuple) and len(mask) == 3:
        values, transform, crs = mask
        return _mask_onto_grid(_as_2d(values, name), transform, crs, grid)
    if _is_xarray(mask):
        values, transform, crs = _dataarray_to_grid_input(mask, None, None, grid)
        return _mask_onto_grid(_as_2d(values, name), transform, crs, grid)

    array = _as_2d(mask, name)
    if array.shape == grid.shape:
        return _truthy(array)
    if native is not None and array.shape == native.shape:
        return _mask_onto_grid(array, native.transform, native.crs, grid)
    expected = f"the relief grid {grid.shape}" + (f" or the data's grid {native.shape}" if native else "")
    raise ValueError(
        f"{name} mask has shape {array.shape}; expected {expected}, or pass (array, transform, crs)"
    )


def _truthy(array: np.ndarray) -> np.ndarray:
    """Non-zero and non-NaN -> True."""
    if array.dtype == bool:
        return array
    with np.errstate(invalid="ignore"):
        return np.nan_to_num(array.astype(np.float32), nan=0.0) != 0


def _mask_onto_grid(array: np.ndarray, transform: Any, crs: Any, grid: _Grid) -> np.ndarray:
    """
    Reproject a mask (nearest neighbour) onto the relief grid.

    Done as float 0 / 1 with NaN for "outside": with an integer mask and
    nodata 0, GDAL rewrites real 0s to 1 to keep them apart from nodata.
    """
    warped = _reproject(_truthy(array).astype(np.float32), transform, crs, grid, "nearest")
    return np.nan_to_num(warped, nan=0.0) >= 0.5


# ---------------------------------------------------------------------------
# Colour and shading
# ---------------------------------------------------------------------------

def _build_norm(layer: ScienceLayer, visible: np.ndarray) -> Any:
    """
    Build the colour normalisation, inferring missing limits from visible data.

    Limits come from the pixels that will actually be shown (after
    masks), so data hidden by ``exclude`` doesn't stretch the colours.

    Args:
        layer (ScienceLayer): The dataset settings.
        visible (np.ndarray): 1-D finite values that will be shown.

    Returns:
        Any: A matplotlib ``Normalize`` / ``TwoSlopeNorm``.

    Raises:
        ValueError: If the limits are inconsistent.
    """
    from matplotlib.colors import Normalize, TwoSlopeNorm

    if layer.norm is not None:
        return layer.norm
    vmin, vmax = layer.vmin, layer.vmax
    if (vmin is None or vmax is None) and visible.size:
        inferred = (float(visible.min()), float(visible.max()))
        vmin = inferred[0] if vmin is None else vmin
        vmax = inferred[1] if vmax is None else vmax
        logger.info("Colour limits for %s inferred from the visible data: vmin=%g, vmax=%g",
                    layer.label or "data", vmin, vmax)
    if vmin is not None and vmax is not None and not (math.isfinite(vmin) and math.isfinite(vmax) and vmin < vmax):
        if vmin == vmax and layer.vmin is None and layer.vmax is None:
            vmin, vmax = vmin - 0.5, vmax + 0.5  # constant data: any range works
        else:
            raise ValueError(f"Colour limits need finite vmin < vmax; got vmin={vmin}, vmax={vmax}")
    if layer.vcenter is None:
        return Normalize(vmin=vmin, vmax=vmax)
    center = float(layer.vcenter)
    if vmin is None or vmax is None:
        return TwoSlopeNorm(vcenter=center)
    if not vmin < center < vmax:
        if layer.vmin is not None and layer.vmax is not None:
            raise ValueError(f"vcenter={center} must lie between vmin={vmin} and vmax={vmax}")
        half = max(abs(vmin - center), abs(vmax - center)) or 1.0
        vmin, vmax = min(vmin, center - half), max(vmax, center + half)
    return TwoSlopeNorm(vcenter=center, vmin=vmin, vmax=vmax)


def _shade(rgb: np.ndarray, texture: np.ndarray, strength: float, shading: str) -> np.ndarray:
    """
    Shade colours by relief texture without changing the colormap's colours.

    Args:
        rgb (np.ndarray): ``(N, 1, 3)`` colours in ``[0, 1]``.
        texture (np.ndarray): ``(N, 1)`` texture in ``[0, 1]``; 0.5 = neutral.
        strength (float): 0-1.
        shading (str): ``"lightness"`` or ``"soft_light"``.

    Returns:
        np.ndarray: ``(N, 1, 3)`` shaded colours in ``[0, 1]``.
    """
    if strength == 0:
        return rgb
    if shading == "lightness":
        target = np.clip(_lum(rgb) + strength * (texture - 0.5), 0, 1).astype(np.float32)
        shaded = luminosity_blend(rgb, target)
    else:
        lit = soft_light(rgb, np.repeat(texture[..., None], 3, axis=-1))
        shaded = rgb + strength * (lit - rgb)
    return np.clip(shaded, 0, 1).astype(np.float32)


class _Texture:
    """Relief derivatives computed once, stretched per region on demand."""

    def __init__(self, layers: Mapping[str, Any]) -> None:
        """
        Args:
            layers (Mapping[str, Any]): Relief layers with ``dem`` and ``relief_params``.
        """
        self.layers = layers
        self.params = dict(layers["relief_params"])
        self._derivatives: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    def _ensure(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._derivatives is None:
            dem = np.asarray(self.layers["dem"], dtype=np.float32)
            cellsize = abs(self.layers["transform"].a)
            profile, plan = curvatures(dem, cellsize)
            shade = hillshade(dem, cellsize, azimuth=self.params["azimuth"], altitude=self.params["altitude"])
            self._derivatives = (profile, plan, shade)
        return self._derivatives

    def for_region(self, region: np.ndarray, how: str) -> np.ndarray:
        """
        Texture with contrast fitted inside ``region`` (``how="region"``) or the whole scene.

        Args:
            region (np.ndarray): bool mask of the dataset's visible pixels.
            how (str): ``"region"`` or ``"scene"``.

        Returns:
            np.ndarray: ``(H, W)`` float32, 0.5 = neutral.
        """
        if how == "scene":
            return np.asarray(self.layers["texture_luminosity"], dtype=np.float32)
        profile, plan, shade = self._ensure()
        c_std, h_std = self.params["curvature_std"], self.params["hillshade_std"]

        def inside(arr: np.ndarray) -> np.ndarray:
            return np.where(region, arr, np.nan).astype(np.float32)

        curvature = soft_light(stretch_std(inside(profile), c_std), stretch_std(inside(plan), c_std))
        texture = soft_light(stretch_std(inside(shade), h_std), curvature)
        return np.nan_to_num(texture, nan=0.5).astype(np.float32)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _as_layers(science: Any) -> list[ScienceLayer]:
    """Normalise ``science`` to a list of :class:`ScienceLayer`."""
    if isinstance(science, ScienceLayer):
        return [science]
    if isinstance(science, (list, tuple)) and science and all(isinstance(s, ScienceLayer) for s in science):
        return list(science)
    if isinstance(science, (list, tuple)) and any(isinstance(s, ScienceLayer) for s in science):
        raise TypeError("Mix of ScienceLayer and raw data; wrap every dataset in ScienceLayer")
    return [ScienceLayer(science)]


def _check_relief_layers(layers: Any) -> None:
    """Check a relief ``layers`` dict has what's needed, naming what's missing."""
    if not isinstance(layers, Mapping):
        raise TypeError(f"relief_layers must be a layers dict; got {type(layers).__name__}")
    missing = [k for k in _REQUIRED_KEYS if k not in layers]
    if missing:
        raise ValueError(
            f"relief_layers is missing {missing}; rebuild it with this TerraTexture version's "
            "plot_dem_basemap_luminosity_relief() / add_relief_basemap()"
        )


def compose_scientific(
    relief_layers: Mapping[str, Any],
    science: Any,
    shading: str = "lightness",
    texture_stretch: str = "region",
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """
    Composite scientific data onto relief, keeping the colormap's colours.

    Args:
        relief_layers (Mapping[str, Any]): ``layers`` from
            :func:`~TerraTexture.basemap.plot_dem_basemap_luminosity_relief`
            or :func:`~TerraTexture.basemap.add_relief_basemap`.
        science (Any): One dataset (array, DataArray, path) or a
            :class:`ScienceLayer`, or a list of ScienceLayers. Earlier
            layers win where they overlap.
        shading (str): ``"lightness"`` (default): add relief as a
            lightness offset around each colour's own lightness.
            ``"soft_light"``: soft-light the texture onto the colours
            (texture 0.5 = unchanged), faded by ``shade_strength``.
        texture_stretch (str): ``"region"`` (default): stretch hillshade
            and curvature using each dataset's visible pixels only, so
            e.g. smooth ice keeps its texture next to rugged bedrock.
            ``"scene"``: use the whole-scene texture.

    Returns:
        tuple: ``(image, results)`` -- ``image`` is ``(H, W, 3)`` float32
            RGB, or ``(H, W, 4)`` RGBA when the relief was built from
            your own imagery; ``results`` has one dict per dataset with
            ``label``, ``mappable`` (for a colour bar), ``region`` (bool,
            where it is shown) and ``values`` (on the relief grid).

    Raises:
        TypeError, ValueError: For unusable inputs or options.
        ImportError: If an input needs the ``science`` extra.
    """
    _check_relief_layers(relief_layers)
    if shading not in _SHADING:
        raise ValueError(f"shading must be one of {_SHADING}; got {shading!r}")
    if texture_stretch not in _TEXTURE_STRETCH:
        raise ValueError(f"texture_stretch must be one of {_TEXTURE_STRETCH}; got {texture_stretch!r}")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable

    layers_list = _as_layers(science)
    grid = _Grid.from_layers(relief_layers)
    base = relief_layers.get("final_rgba", relief_layers["final"])
    image = np.array(base, dtype=np.float32, copy=True)
    claimed = np.zeros(grid.shape, dtype=bool)
    texture = _Texture(relief_layers)
    results = []

    for index, layer in enumerate(layers_list):
        name = layer.label or f"dataset {index + 1}"
        values, native = _load_layer(layer, grid)
        region = np.isfinite(values)
        include = _resolve_mask(layer.include, grid, native, "include")
        exclude = _resolve_mask(layer.exclude, grid, native, "exclude")
        if include is not None:
            region &= include
        if exclude is not None:
            region &= ~exclude
        overlap = region & claimed
        region &= ~claimed
        claimed |= region

        coverage = float(region.mean())
        logger.info("%s covers %.1f%% of the relief grid", name, 100 * coverage)
        if overlap.any():
            logger.info("%s: %d cell(s) already shown by an earlier dataset", name, int(overlap.sum()))
        if not region.any():
            logger.warning("%s has no visible cells on the relief grid; check its CRS, extent and masks", name)

        norm = _build_norm(layer, values[region])
        cmap = plt.get_cmap(layer.cmap)
        if region.any():
            colours = cmap(norm(values[region]))[:, None, :3].astype(np.float32)
            tex = texture.for_region(region, texture_stretch)[region][:, None]
            shaded = _shade(colours, tex, float(layer.shade_strength), shading)[:, 0, :]
            image[region, :3] = shaded
            if image.shape[-1] == 4:
                image[region, 3] = 1.0
        results.append({
            "label": layer.label,
            "mappable": ScalarMappable(norm=norm, cmap=cmap),
            "region": region,
            "values": values,
        })
    return image, results


def _split_kwargs(kwargs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Route ``plot_scientific``'s extra keywords to the dataset or the relief.

    Returns:
        tuple: ``(layer_kwargs, relief_kwargs)``.

    Raises:
        TypeError: For keywords neither accepts.
    """
    from .basemap import plot_dem_basemap_luminosity_relief

    relief_names = set(inspect.signature(plot_dem_basemap_luminosity_relief).parameters) - {
        "figsize", "out_fig", "show",
    }
    layer_kwargs = {k: v for k, v in kwargs.items() if k in _LAYER_FIELDS}
    relief_kwargs = {k: v for k, v in kwargs.items() if k in relief_names}
    unknown = sorted(set(kwargs) - set(layer_kwargs) - set(relief_kwargs))
    if unknown:
        raise TypeError(
            f"plot_scientific() got unexpected keyword(s) {unknown}. Dataset options: "
            f"{sorted(_LAYER_FIELDS)}; relief options: plot_dem_basemap_luminosity_relief()'s."
        )
    return layer_kwargs, relief_kwargs


def plot_scientific(
    science: Any,
    relief_layers: Mapping[str, Any] | None = None,
    *,
    shading: str = "lightness",
    texture_stretch: str = "region",
    ax: Axes | None = None,
    colorbar: bool = True,
    figsize: tuple[float, float] = (10, 10),
    out_fig: str | os.PathLike[str] | None = None,
    show: bool = True,
    **kwargs: Any,
) -> tuple[Figure, Axes, dict[str, Any]]:
    """
    Plot scientific data on relief: data colours where it has values, imagery elsewhere.

    Builds the relief (or re-uses ``relief_layers``), replaces the
    basemap with each dataset's colormap where that dataset is shown,
    shades those colours with terrain texture fitted to the dataset's own
    region, and draws the result with one colour bar per dataset.

    Keyword arguments are routed by name: :class:`ScienceLayer` options
    (``cmap``, ``vmin``, ``vmax``, ``vcenter``, ``norm``, ``transform``,
    ``crs``, ``variable``, ``band``, ``nodata``, ``include``,
    ``exclude``, ``label``, ``resampling``, ``shade_strength``) describe
    a single raw dataset; :func:`plot_dem_basemap_luminosity_relief`
    options (``dem_path``, ``aoi_bounds``, ``imagery``, ``source``,
    ``azimuth``, ``relief_strength``, ...) build the relief.

    Args:
        science (Any): One dataset (numpy array, ``xarray.DataArray`` /
            ``Dataset``, raster / Zarr / NetCDF path), a
            :class:`ScienceLayer`, or a list of ScienceLayers.
        relief_layers (Mapping[str, Any] | None): Relief from an earlier
            :func:`plot_dem_basemap_luminosity_relief` /
            :func:`add_relief_basemap` / ``plot_scientific`` call, to skip
            re-fetching the DEM and imagery. Give this *or* relief
            keywords.
        shading (str): See :func:`compose_scientific`.
        texture_stretch (str): See :func:`compose_scientific`.
        ax (Axes | None): Draw into these axes instead of a new figure.
        colorbar (bool): Add one colour bar per dataset.
        figsize (tuple[float, float]): Size of a new figure.
        out_fig (str | PathLike | None): Save the figure here (600 dpi).
        show (bool): Call ``plt.show()``.
        **kwargs: Dataset or relief options, as described above.

    Returns:
        tuple: ``(fig, ax, layers)`` -- ``layers`` is the relief dict
            plus ``science_final`` (the composite) and ``science`` (the
            per-dataset results from :func:`compose_scientific`).

    Raises:
        TypeError: For unknown keywords, or dataset keywords alongside
            ScienceLayer objects.
        ValueError: For bad options, unusable data or masks, or both
            ``relief_layers`` and relief keywords.
        ImportError: If an input needs the ``science`` extra.
        OSError: If a file can't be read or ``out_fig`` written.

    Examples:
        >>> fig, ax, layers = plot_scientific(  # doctest: +SKIP
        ...     "dhdt.tif", dem_path="dem.tif", cmap="RdBu", vcenter=0,
        ...     include="rgi_glaciers.shp", label="dh/dt (m/yr)",
        ... )
    """
    import matplotlib.pyplot as plt

    from .basemap import plot_dem_basemap_luminosity_relief

    layer_kwargs, relief_kwargs = _split_kwargs(kwargs)
    wrapped = isinstance(science, ScienceLayer) or (
        isinstance(science, (list, tuple)) and any(isinstance(s, ScienceLayer) for s in science)
    )
    if wrapped and layer_kwargs:
        raise TypeError(
            f"Dataset options {sorted(layer_kwargs)} go inside the ScienceLayer(s), not plot_scientific()"
        )
    if not wrapped:
        science = ScienceLayer(science, **layer_kwargs)
    if relief_layers is not None and relief_kwargs:
        raise ValueError(
            f"Give relief_layers OR relief options {sorted(relief_kwargs)}, not both "
            "(the relief is already built)"
        )
    # Fail fast on cheap option errors before fetching any DEM / imagery.
    if shading not in _SHADING:
        raise ValueError(f"shading must be one of {_SHADING}; got {shading!r}")
    if texture_stretch not in _TEXTURE_STRETCH:
        raise ValueError(f"texture_stretch must be one of {_TEXTURE_STRETCH}; got {texture_stretch!r}")

    if relief_layers is None:
        relief_fig, _ax, relief_layers = plot_dem_basemap_luminosity_relief(
            **relief_kwargs, out_fig=None, show=False,
        )
        plt.close(relief_fig)

    image, results = compose_scientific(relief_layers, science, shading, texture_stretch)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    extent = relief_layers["extent"]
    ax.imshow(image, extent=extent)
    ax.set_xlim(extent[:2])
    ax.set_ylim(extent[2:])
    ax.set_xticks([])
    ax.set_yticks([])
    if colorbar:
        for result in results:
            fig.colorbar(result["mappable"], ax=ax, shrink=0.7, label=result["label"] or "")
    attribution = relief_layers.get("attribution")
    if attribution:
        ax.text(
            0.01, 0.01, attribution, transform=ax.transAxes, fontsize=6, color="white",
            ha="left", va="bottom",
            bbox={"facecolor": "black", "alpha": 0.5, "pad": 1, "linewidth": 0},
        )

    if out_fig:
        fig.savefig(out_fig, dpi=600)
        logger.info("Saved figure to %s", out_fig)
    if show:
        plt.show()

    layers = dict(relief_layers)
    layers["science_final"] = image
    layers["science"] = results
    return fig, ax, layers
