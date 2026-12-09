"""
User-supplied imagery as a basemap: warp it onto the DEM grid as RGBA.

An alternative to contextily web tiles for
:func:`TerraTexture.basemap.plot_dem_basemap_luminosity_relief`: your own
satellite scenes, orthophotos or per-strip visual products (e.g. the
ASTER ortho images MMASTER produces alongside each strip DEM), in any
CRS, dtype and band layout GDAL can read.

Whatever comes in is converted to one standard form, float32 RGBA in
``[0, 1]`` on exactly the DEM's grid, so the relief blend downstream is
unchanged:

- **Bands**: RGB(A) rasters use their red/green/blue bands. Single-band
  (panchromatic, greyscale) imagery becomes grey RGB, and paletted
  rasters are expanded through their colour table. Pick any three bands
  for false colour with ``bands=(3, 2, 1)``, e.g. ASTER VNIR 3N/2/1.
- **Values**: ``uint8`` is used as-is (``/255``). Everything else
  (``uint16`` reflectance, float radiance, ...) is percentile-stretched
  per band by default, or use ``stretch="minmax"``, ``"none"`` or an
  explicit ``(low, high)`` range.
- **Alpha**: 1 where the imagery has valid data, 0 outside its footprint
  and in nodata / masked / alpha-transparent pixels. Strips that don't
  fill the DEM grid therefore come out transparent rather than black.

Several files are mosaicked onto the grid "first valid pixel wins"
before the stretch, so one stretch is shared across strips and seams
don't change brightness.

Only the part of each image covering the DEM grid is read: the warp
goes through a ``WarpedVRT``, so a small AOI in a large scene (or a
remote Cloud Optimized GeoTIFF) reads only the blocks it needs.

Public API:

- :func:`load_imagery` -- read, warp and convert image file(s) to RGBA
  on a target grid.
- :func:`to_rgba` -- convert an in-memory band array (1 or 3 bands) to
  RGBA with the same stretch rules.
- :class:`ImageryReadError` -- raised when an image can't be read.

Dependencies:
    rasterio (the ``raster`` extra). No contextily.

Examples:
    Drape your own scene instead of web tiles::

        fig, ax, layers = plot_dem_basemap_luminosity_relief(
            dem_path="strip_dem.tif",
            imagery="strip_V123.tif",
            imagery_bands=(3, 2, 1),   # ASTER false colour
        )

    Convert imagery for your own compositing::

        rgba = load_imagery(["a.tif", "b.tif"], transform, crs, dem.shape)
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import numpy.typing as npt
    from affine import Affine
    from rasterio.io import DatasetReader


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Named stretches accepted by stretch=.
_STRETCHES = ("auto", "percentile", "minmax", "none")

# Resampling methods accepted by resampling= (rasterio.enums.Resampling names).
_RESAMPLING = ("nearest", "bilinear", "cubic", "cubic_spline", "lanczos", "average", "mode")

# Full-scale value per integer dtype, for stretch="none".
_FULL_SCALE = {
    np.dtype("uint8"): 255.0,
    np.dtype("uint16"): 65535.0,
    np.dtype("int16"): 32767.0,
    np.dtype("uint32"): 4294967295.0,
    np.dtype("int32"): 2147483647.0,
}

# Dataset-mask value at or above which a warped pixel counts as valid
# (masks are 0-255; edges of a bilinear warp fall in between).
_VALID_MASK = 128


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class ImageryReadError(OSError):
    """
    Raised when an imagery file can't be opened, read or warped.

    The rasterio error, if any, is chained as ``__cause__``.
    """


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _check_stretch(stretch: Any) -> str | tuple[float, float]:
    """
    Validate ``stretch=``.

    Args:
        stretch (Any): A name from :data:`_STRETCHES` or ``(low, high)``.

    Returns:
        str | tuple[float, float]: The validated stretch.

    Raises:
        ValueError: If it's neither.
    """
    if isinstance(stretch, str):
        if stretch not in _STRETCHES:
            raise ValueError(f"stretch must be one of {_STRETCHES} or (low, high); got {stretch!r}")
        return stretch
    try:
        low, high = (float(v) for v in stretch)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"stretch must be one of {_STRETCHES} or (low, high); got {stretch!r}") from exc
    if not (np.isfinite(low) and np.isfinite(high) and high > low):
        raise ValueError(f"stretch range needs finite low < high; got {stretch!r}")
    return low, high


def _check_percentiles(percentiles: Sequence[float]) -> tuple[float, float]:
    """
    Validate ``percentiles=``.

    Args:
        percentiles (Sequence[float]): ``(low, high)`` in 0-100.

    Returns:
        tuple[float, float]: The validated pair.

    Raises:
        ValueError: If not ``0 <= low < high <= 100``.
    """
    try:
        low, high = (float(v) for v in percentiles)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"percentiles must be (low, high); got {percentiles!r}") from exc
    if not 0 <= low < high <= 100:
        raise ValueError(f"percentiles need 0 <= low < high <= 100; got {percentiles!r}")
    return low, high


def _check_bands(bands: Sequence[int] | None) -> tuple[int, ...] | None:
    """
    Validate ``bands=`` (1-based indices, one or three of them).

    Args:
        bands (Sequence[int] | None): Band indices, or ``None`` (auto).

    Returns:
        tuple[int, ...] | None: The bands as a tuple.

    Raises:
        ValueError: If not 1 or 3 positive integers.
    """
    if bands is None:
        return None
    if isinstance(bands, (int, np.integer)):
        bands = (int(bands),)
    bands = tuple(bands)
    if len(bands) not in (1, 3) or not all(
        isinstance(b, (int, np.integer)) and not isinstance(b, bool) and b >= 1 for b in bands
    ):
        raise ValueError(f"bands must be 1 or 3 band numbers (1-based), e.g. (3, 2, 1); got {bands!r}")
    return tuple(int(b) for b in bands)


# ---------------------------------------------------------------------------
# Conversion to RGBA
# ---------------------------------------------------------------------------

def _stretch_band(
    band: np.ndarray,
    valid: np.ndarray,
    stretch: str | tuple[float, float],
    percentiles: tuple[float, float],
    dtype: np.dtype | None,
) -> np.ndarray:
    """
    Scale one band to ``[0, 1]``.

    Args:
        band (np.ndarray): (H, W) float values.
        valid (np.ndarray): (H, W) bool, pixels the stretch is fitted on.
        stretch (str | tuple[float, float]): Resolved stretch (not
            ``"auto"``).
        percentiles (tuple[float, float]): For ``"percentile"``.
        dtype (np.dtype | None): Source dtype, for ``"none"``.

    Returns:
        np.ndarray: (H, W) float32 in ``[0, 1]``.
    """
    if isinstance(stretch, tuple):
        low, high = stretch
    elif stretch == "none":
        low, high = 0.0, _FULL_SCALE.get(dtype, 1.0) if dtype is not None else 1.0
    elif not valid.any():
        return np.zeros(band.shape, dtype=np.float32)
    elif stretch == "minmax":
        values = band[valid]
        low, high = float(values.min()), float(values.max())
    else:  # percentile
        low, high = (float(v) for v in np.percentile(band[valid], percentiles))
    if high <= low:  # constant band: mid-grey rather than divide by zero
        return np.where(valid, 0.5, 0.0).astype(np.float32)
    return np.clip((band - low) / (high - low), 0, 1).astype(np.float32)


def to_rgba(
    bands: npt.ArrayLike,
    valid: npt.ArrayLike | None = None,
    stretch: str | tuple[float, float] = "auto",
    percentiles: Sequence[float] = (2, 98),
) -> npt.NDArray[np.float32]:
    """
    Convert a 1- or 3-band array to float32 RGBA in ``[0, 1]``.

    Args:
        bands (ArrayLike): ``(H, W)`` or ``(1, H, W)`` greyscale, or
            ``(3, H, W)`` / ``(H, W, 3)`` colour. ``(H, W, 4)`` RGBA is
            accepted too: its alpha (> 0) becomes ``valid``.
        valid (ArrayLike | None): ``(H, W)`` bool, ``True`` where the
            imagery has data. ``None`` means every finite pixel.
        stretch (str | tuple[float, float]): How values become
            ``[0, 1]``:

            - ``"auto"`` (default): ``"none"`` for ``uint8``, and for
              floats already within ``[0, 1]``; otherwise
              ``"percentile"``.
            - ``"percentile"``: per-band ``percentiles`` -> 0 / 1.
            - ``"minmax"``: per-band min / max -> 0 / 1.
            - ``"none"``: divide integers by their dtype's full scale;
              floats are assumed to be in ``[0, 1]`` already.
            - ``(low, high)``: one fixed range for every band.
        percentiles (Sequence[float]): ``(low, high)`` for
            ``"percentile"``; ``(2, 98)`` clips the brightest and darkest
            2 %.

    Returns:
        np.ndarray: ``(H, W, 4)`` float32 RGBA; RGB is 0 where alpha is 0.

    Raises:
        ValueError: On unsupported shapes or bad options.
    """
    stretch = _check_stretch(stretch)
    percentiles = _check_percentiles(percentiles)
    array = np.asarray(bands)
    dtype = array.dtype

    alpha_band = None
    if array.ndim == 2:
        array = array[np.newaxis]
    elif array.ndim == 3 and array.shape[0] not in (1, 3) and array.shape[-1] in (1, 3, 4):
        array = np.moveaxis(array, -1, 0)  # (H, W, C) -> (C, H, W)
    if array.ndim != 3 or array.shape[0] not in (1, 3, 4):
        raise ValueError(f"bands must be (H, W), (1|3, H, W) or (H, W, 1|3|4); got shape {np.shape(bands)}")
    if array.shape[0] == 4:
        array, alpha_band = array[:3], array[3]

    data = array.astype(np.float32)
    mask = np.isfinite(data).all(axis=0)
    if valid is not None:
        valid = np.asarray(valid, dtype=bool)
        if valid.shape != mask.shape:
            raise ValueError(f"valid has shape {valid.shape}; expected {mask.shape}")
        mask &= valid
    if alpha_band is not None:
        mask &= np.asarray(alpha_band) > 0

    if stretch == "auto":
        if dtype == np.uint8:
            stretch = "none"
        elif np.issubdtype(dtype, np.floating) and mask.any() and 0 <= data[:, mask].min() <= data[:, mask].max() <= 1:
            stretch = "none"
        else:
            stretch = "percentile"
    logger.debug("Stretching %d band(s) of %s with %r", data.shape[0], dtype, stretch)

    scaled = [_stretch_band(np.nan_to_num(b), mask, stretch, percentiles, dtype) for b in data]
    if len(scaled) == 1:
        scaled *= 3
    rgba = np.empty(mask.shape + (4,), dtype=np.float32)
    rgba[..., :3] = np.stack(scaled, axis=-1)
    rgba[..., 3] = mask
    rgba[~mask, :3] = 0
    return rgba


# ---------------------------------------------------------------------------
# Reading files onto a grid
# ---------------------------------------------------------------------------

def _pick_bands(src: DatasetReader, bands: tuple[int, ...] | None, name: str) -> tuple[int, ...]:
    """
    Choose which bands of ``src`` to read.

    Args:
        src (DatasetReader): Open image.
        bands (tuple[int, ...] | None): Explicit choice, or ``None``.
        name (str): File name for messages.

    Returns:
        tuple[int, ...]: 1 or 3 band indices.

    Raises:
        ValueError: If an explicit band doesn't exist.
    """
    if bands is not None:
        missing = [b for b in bands if b > src.count]
        if missing:
            raise ValueError(f"{name} has {src.count} band(s); bands {missing} don't exist")
        return bands
    interp = {c.name: i + 1 for i, c in enumerate(src.colorinterp)}
    if all(c in interp for c in ("red", "green", "blue")):
        return interp["red"], interp["green"], interp["blue"]
    data_bands = [i + 1 for i, c in enumerate(src.colorinterp) if c.name != "alpha"]
    if len(data_bands) >= 3:
        if len(data_bands) > 3:
            logger.info(
                "%s has %d bands and no RGB labels; using bands %s. Pass imagery_bands= / bands= "
                "to choose (e.g. (3, 2, 1) for false colour).", name, len(data_bands), data_bands[:3],
            )
        return tuple(data_bands[:3])
    return (data_bands[0],)


def _warp_bands(
    src: DatasetReader,
    indexes: Sequence[int],
    crs: Any,
    transform: Affine,
    shape: tuple[int, int],
    resampling: str,
    nodata: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Warp bands of an open raster onto a grid, with a correct validity mask.

    Which pixels are valid depends on how the file marks them, and each
    case needs different ``WarpedVRT`` options:

    - **nodata value** (the file's, or ``nodata``): warped with
      ``src_nodata`` and NaN output, so nodata pixels are excluded from
      resampling and come out NaN along with areas outside the footprint.
      (An added alpha band does *not* honour float / signed-int nodata.)
    - **alpha band**: GDAL warps it; its mask is used.
    - **neither**: an alpha band is added to record the footprint.

    Args:
        src (DatasetReader): Open raster.
        indexes (Sequence[int]): 1-based bands to read.
        crs (Any): Target CRS.
        transform (Affine): Target transform.
        shape (tuple[int, int]): Target ``(height, width)``.
        resampling (str): rasterio ``Resampling`` name.
        nodata (float | None): Overrides the file's nodata value.

    Returns:
        tuple: ``(data, valid)`` -- ``(len(indexes), H, W)`` float32 and
            ``(H, W)`` bool.
    """
    from rasterio.enums import ColorInterp, Resampling
    from rasterio.vrt import WarpedVRT

    options: dict[str, Any] = {
        "crs": crs, "transform": transform, "width": shape[1], "height": shape[0],
        "resampling": Resampling[resampling],
    }
    nodata = src.nodata if nodata is None else nodata
    if ColorInterp.alpha in src.colorinterp:
        with WarpedVRT(src, **options) as vrt:
            return vrt.read(list(indexes), out_dtype="float32"), vrt.dataset_mask() >= _VALID_MASK
    if nodata is not None:
        with WarpedVRT(src, src_nodata=nodata, nodata=np.nan, dtype="float32", **options) as vrt:
            data = vrt.read(list(indexes))
            return data, np.isfinite(data).all(axis=0)
    with WarpedVRT(src, add_alpha=True, **options) as vrt:
        return vrt.read(list(indexes), out_dtype="float32"), vrt.dataset_mask() >= _VALID_MASK


def _read_onto_grid(
    path: str | os.PathLike[str],
    transform: Affine,
    crs: Any,
    shape: tuple[int, int],
    bands: tuple[int, ...] | None,
    resampling: str,
    nodata: float | None,
) -> tuple[np.ndarray, np.ndarray, np.dtype]:
    """
    Warp one image onto the target grid.

    Args:
        path (str | PathLike): Image path or URL.
        transform (Affine): Target transform.
        crs (Any): Target CRS.
        shape (tuple[int, int]): Target ``(height, width)``.
        bands (tuple[int, ...] | None): Bands to read (``None`` = auto).
        resampling (str): Resampling method name.
        nodata (float | None): Overrides the file's own nodata value.

    Returns:
        tuple: ``(data, valid, dtype)`` -- ``(C, H, W)`` float32 values
            (C = 1 or 3, or 3 for paletted images), ``(H, W)`` bool
            validity, and the source dtype.

    Raises:
        ImageryReadError: If the file can't be opened, read or warped.
        ValueError: If the file has no CRS or ``bands`` is invalid.
    """
    import rasterio
    from rasterio.enums import ColorInterp
    from rasterio.errors import RasterioError

    from .io import _GDAL_REMOTE_ENV

    name = os.fspath(path)
    height, width = shape
    # Remote-read tuning only for URLs: locally it would hide sidecar files
    # such as world files (.jgw/.tfw) and .prj that georeference orthophotos.
    env = _GDAL_REMOTE_ENV if "://" in name or name.startswith("/vsi") else {}
    try:
        with rasterio.Env(**env), rasterio.open(path) as src:
            if src.crs is None:
                raise ValueError(f"Imagery {name} has no CRS, so it can't be aligned to the DEM")
            indexes = _pick_bands(src, bands, name)
            paletted = len(indexes) == 1 and src.colorinterp[indexes[0] - 1] == ColorInterp.palette
            method = "nearest" if paletted else resampling  # palette indices must not be interpolated
            data, valid = _warp_bands(src, indexes, crs, transform, (height, width), method, nodata)
            if paletted:
                data = _expand_palette(data[0], src.colormap(indexes[0]))
            return data, valid, np.dtype(src.dtypes[indexes[0] - 1]) if not paletted else np.dtype("uint8")
    except RasterioError as exc:
        raise ImageryReadError(f"Could not read imagery {name}: {exc}") from exc


def _expand_palette(indices: np.ndarray, colormap: dict[int, tuple[int, ...]]) -> np.ndarray:
    """
    Turn palette indices into ``(3, H, W)`` RGB values (0-255).

    Args:
        indices (np.ndarray): (H, W) palette indices.
        colormap (dict[int, tuple[int, ...]]): The file's colour table.

    Returns:
        np.ndarray: (3, H, W) float32.
    """
    lut = np.zeros((256, 3), dtype=np.float32)
    for index, colour in colormap.items():
        if 0 <= index < 256:
            lut[index] = colour[:3]
    return np.moveaxis(lut[np.clip(np.nan_to_num(indices), 0, 255).astype(np.intp)], -1, 0)


def load_imagery(
    paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    transform: Affine,
    crs: Any,
    shape: tuple[int, int],
    bands: Sequence[int] | None = None,
    stretch: str | tuple[float, float] = "auto",
    percentiles: Sequence[float] = (2, 98),
    resampling: str = "bilinear",
    nodata: float | None = None,
) -> npt.NDArray[np.float32]:
    """
    Read imagery file(s) onto a target grid as float32 RGBA.

    Args:
        paths (str | PathLike | Sequence): One image or several. With
            several, the first file with valid data at a pixel wins, so
            list them in priority order (e.g. from
            :func:`TerraTexture.local_stac.local_stac_image_paths`). All
            must share a band layout.
        transform (Affine): Target grid transform (usually the DEM's).
        crs (Any): Target CRS.
        shape (tuple[int, int]): Target ``(height, width)``.
        bands (Sequence[int] | None): 1-based bands to use: three for
            RGB / false colour (e.g. ``(3, 2, 1)``), one for greyscale.
            ``None`` picks the red/green/blue bands if labelled, else
            bands 1-3, else band 1.
        stretch (str | tuple[float, float]): See :func:`to_rgba`. The
            stretch is fitted on the warped mosaic, so it reflects the
            area you're mapping, not the whole scene.
        percentiles (Sequence[float]): See :func:`to_rgba`.
        resampling (str): ``"bilinear"`` (default), ``"nearest"``,
            ``"cubic"``, ``"cubic_spline"``, ``"lanczos"``, ``"average"``
            or ``"mode"``. Paletted images always use nearest.
        nodata (float | None): Treat this value as nodata, overriding
            the files' own (for imagery with an unset nodata, e.g. 0
            borders).

    Returns:
        np.ndarray: ``(H, W, 4)`` float32 RGBA in ``[0, 1]``; alpha is 0
            outside the imagery's footprint and in nodata pixels.

    Raises:
        ValueError: For empty ``paths``, bad options, a file without a
            CRS, or files with different band counts.
        ImageryReadError: If a file can't be read.
        ImportError: If rasterio isn't installed.
    """
    bands = _check_bands(bands)
    stretch = _check_stretch(stretch)
    percentiles = _check_percentiles(percentiles)
    if resampling not in _RESAMPLING:
        raise ValueError(f"resampling must be one of {_RESAMPLING}; got {resampling!r}")
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    paths = list(paths)
    if not paths:
        raise ValueError("imagery is an empty list; give at least one image file")
    try:
        import rasterio  # noqa: F401
    except ImportError as exc:
        raise ImportError("Loading imagery needs rasterio; install the `raster` extra.") from exc

    mosaic = valid = dtype = None
    for path in paths:
        data, ok, file_dtype = _read_onto_grid(path, transform, crs, tuple(shape), bands, resampling, nodata)
        if mosaic is None:
            mosaic, valid, dtype = data, ok, file_dtype
            continue
        if data.shape[0] != mosaic.shape[0]:
            raise ValueError(
                f"{os.fspath(path)} gives {data.shape[0]} band(s) but earlier imagery gave "
                f"{mosaic.shape[0]}; pass bands= so every file uses the same layout"
            )
        if file_dtype != dtype:
            dtype = None  # mixed dtypes: "auto" falls back to a percentile stretch
        fill = ok & ~valid
        mosaic[:, fill] = data[:, fill]
        valid |= ok
        if valid.all():
            logger.debug("Imagery grid filled after %s; later files unused", os.fspath(path))
            break

    logger.info("Loaded %d imagery file(s); %.1f%% of the grid covered", len(paths), 100 * valid.mean())
    if stretch == "auto" and dtype is None:
        stretch = "percentile"
    typed = mosaic if dtype is None else _as_dtype_hint(mosaic, dtype)
    return to_rgba(typed, valid=valid, stretch=stretch, percentiles=percentiles)


def _as_dtype_hint(data: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """
    Return ``data`` in the source dtype so :func:`to_rgba` stretches it right.

    The warp reads into float32; for integer sources the values are
    exact or (after bilinear resampling) within half a step, so rounding
    back (on valid and invalid pixels alike, which
    :func:`to_rgba` masks anyway) restores the dtype "auto" / "none"
    depend on without changing any value.

    Args:
        data (np.ndarray): Warped float32 values.
        dtype (np.dtype): Source dtype.

    Returns:
        np.ndarray: ``data`` as ``dtype`` (floats are left as they are).
    """
    if np.issubdtype(dtype, np.floating):
        return data
    info = np.iinfo(dtype)
    return np.clip(np.rint(np.nan_to_num(data)), info.min, info.max).astype(dtype)
