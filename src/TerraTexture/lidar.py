"""
Open lidar surface models (DSMs) from public national archives.

Lidar DSMs resolve individual buildings and trees, which the global
30 m products (SRTM, Copernicus, ALOS) can't. Every country publishes
them differently, but the archives fall into a handful of access
patterns. This module keeps one **routine** per pattern and a
**registry** (:data:`LIDAR_SOURCES`) saying which routine each archive
uses and with what parameters, so adding an archive is usually a new
dictionary entry rather than new code.

Routines::

    tile_grid    tiles named from a national grid, read straight from a
                 bucket (Scotland: OS grid squares on S3)
    stac_api     dynamic STAC API search -> COG assets
                 (Microsoft Planetary Computer, swisstopo)
    stac_static  crawl a static STAC catalog -> COG assets
                 (LINZ, New Zealand)
    wcs          OGC WCS 2.0 GetCoverage, requested in chunks
                 (Netherlands AHN, England Environment Agency)
    ept          Entwine Point Tile point clouds, gridded to a
                 highest-hit DSM (USGS 3DEP)

Every routine ends the same way: the pieces it found are merged over the
AOI and averaged down to the requested resolution, so

    dem, cellsize, transform, crs = fetch_lidar_dsm("scotland", bounds)

looks like every other loader in the package.

Example::

    from TerraTexture.lidar import find_lidar_sources, fetch_lidar_dsm

    find_lidar_sources((-3.21, 55.94, -3.17, 55.96))   # ['scotland']
    dem, cellsize, transform, crs = fetch_lidar_dsm(
        "scotland", (323000, 671000, 329000, 675000),
        bounds_crs="EPSG:27700", res=2.0, out_tif="edinburgh_dsm.tif",
    )

Dependencies: rasterio and requests (the ``raster`` extra) for every
routine; the ``ept`` routine also needs ``laspy`` with a LAZ backend
(``uv sync --extra lidar``).

Licences differ per archive and are recorded in each registry entry
(``license``, ``attribution``). Check them before publishing.
"""

from __future__ import annotations

import io
import math
import re
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from . import sources as _sources

BBox = tuple[float, float, float, float]

# Refuse outputs bigger than this many pixels (a 2 m grid over ~800 km^2).
MAX_OUTPUT_PIXELS = 200_000_000

# Parallel downloads for chunked WCS requests and EPT nodes.
_DOWNLOAD_WORKERS = 8

# Some services (Environment Agency) reject requests' default User-Agent.
_HEADERS = {"User-Agent": "TerraTexture (+https://github.com/H4rdy12/TerraTexture)"}

_SCOTLAND = "https://srsp-open-data.s3.eu-west-2.amazonaws.com/lidar"

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

LIDAR_SOURCES: dict[str, dict[str, Any]] = {
    "scotland": {
        "title": "Scottish Public Sector LiDAR (Phases 1-6, National LiDAR Programme)",
        "routine": "tile_grid",
        "crs": "EPSG:27700",
        "native_res": 0.5,
        "coverage": (-8.7, 54.6, -0.7, 60.9),
        "grid": "osgb",
        # Tried in this order; where tiles overlap, the earlier one wins.
        "templates": [
            (1000, f"{_SCOTLAND}/national-lidar-programme/dsm/27700/gridded/"
                   "{tile}_50cm_DSM_ScotlandNationalLiDAR.tif"),
            (5000, f"{_SCOTLAND}/phase-6/dsm/27700/gridded/{{tile}}_50CM_DSM_PHASE6.tif"),
            (5000, f"{_SCOTLAND}/phase-5/dsm/27700/gridded/{{tile}}_50CM_DSM_PHASE5.tif"),
            (5000, f"{_SCOTLAND}/phase-4/dsm/27700/gridded/{{tile}}_50CM_DSM_PHASE4.tif"),
            (5000, f"{_SCOTLAND}/phase-3/dsm/27700/gridded/{{tile}}_50CM_DSM_PHASE3.tif"),
            (10000, f"{_SCOTLAND}/phase-2/dsm/27700/gridded/{{tile}}_1M_DSM_PHASE2.tif"),
            (10000, f"{_SCOTLAND}/phase-1/dsm/27700/gridded/{{tile}}_1M_DSM_PHASE1.tif"),
        ],
        "license": "Open Government Licence v3.0",
        "attribution": "Scottish Government, via the Scottish Remote Sensing Portal",
        "url": "https://remotesensingdata.gov.scot/",
    },
    "england": {
        "title": "Environment Agency LiDAR Composite DSM (first return), 1 m",
        "routine": "wcs",
        "endpoint": "https://environment.data.gov.uk/spatialdata/"
                    "lidar-composite-digital-surface-model-first-return-dsm-1m/wcs",
        "coverage_id": "df4e3ec3-315e-48aa-aaaf-b5ae74d7b2bb__"
                       "Lidar_Composite_Elevation_FZ_DSM_1m",
        "axes": ("E", "N"),
        "crs": "EPSG:27700",
        "native_res": 1.0,
        "chunk_px": 2000,
        "coverage": (-6.5, 49.8, 2.0, 55.9),
        "license": "Open Government Licence v3.0",
        "attribution": "Environment Agency",
        "url": "https://environment.data.gov.uk/survey",
    },
    "netherlands": {
        "title": "Actueel Hoogtebestand Nederland (AHN) DSM, 0.5 m",
        "routine": "wcs",
        "endpoint": "https://service.pdok.nl/rws/ahn/wcs/v1_0",
        "coverage_id": "dsm_05m",
        "axes": ("x", "y"),
        "crs": "EPSG:28992",
        "native_res": 0.5,
        "chunk_px": 2000,
        "coverage": (3.2, 50.7, 7.3, 53.6),
        "license": "CC0 1.0",
        "attribution": "AHN / Rijkswaterstaat, via PDOK",
        "url": "https://www.ahn.nl/",
    },
    "switzerland": {
        "title": "swisstopo swissSURFACE3D Raster, 0.5 m",
        "routine": "stac_api",
        "api_url": "https://data.geo.admin.ch/api/stac/v0.9",
        "collection": "ch.swisstopo.swisssurface3d-raster",
        "asset": r"_0\.5_2056_5728\.tif$",
        "crs": "EPSG:2056",
        "native_res": 0.5,
        "coverage": (5.9, 45.8, 10.6, 47.9),
        "license": "swisstopo Open Government Data (free use, attribution required)",
        "attribution": "Federal Office of Topography swisstopo",
        "url": "https://www.swisstopo.admin.ch/en/height-model-swisssurface3d-raster",
    },
    "usgs_3dep_dsm": {
        "title": "USGS 3DEP lidar DSM, 2 m (Microsoft Planetary Computer)",
        "routine": "stac_api",
        "api_url": "https://planetarycomputer.microsoft.com/api/stac/v1",
        "collection": "3dep-lidar-dsm",
        "asset": r"^data$",
        "sign": "planetary_computer",
        "crs": None,  # per item (UTM); taken from the first tile
        "native_res": 2.0,
        "coverage": (-180.0, 17.0, -64.0, 72.0),
        "license": "Public domain (USGS)",
        "attribution": "U.S. Geological Survey 3D Elevation Program, via Microsoft Planetary Computer",
        "url": "https://planetarycomputer.microsoft.com/dataset/3dep-lidar-dsm",
    },
    "usgs_3dep_points": {
        "title": "USGS 3DEP lidar point clouds (Entwine), gridded to a highest-hit DSM",
        "routine": "ept",
        "index": "https://raw.githubusercontent.com/hobuinc/usgs-lidar/master/boundaries/resources.geojson",
        "crs": None,  # UTM zone of the AOI unless target_crs is given
        "native_res": 1.0,
        "exclude_classes": (7, 18),  # low / high noise
        "coverage": (-180.0, 17.0, -64.0, 72.0),
        "license": "Public domain (USGS)",
        "attribution": "U.S. Geological Survey 3D Elevation Program",
        "url": "https://registry.opendata.aws/usgs-lidar/",
    },
    "new_zealand": {
        "title": "LINZ LiDAR 1 m DSMs (regional collections)",
        "routine": "stac_static",
        "catalog": "https://nz-elevation.s3.ap-southeast-2.amazonaws.com/catalog.json",
        "collection_pattern": r"/dsm_1m/",
        "crs": "EPSG:2193",
        "native_res": 1.0,
        "coverage": (166.0, -47.5, 179.0, -34.0),
        "license": "CC BY 4.0",
        "attribution": "Toitū Te Whenua Land Information New Zealand",
        "url": "https://registry.opendata.aws/nz-elevation/",
    },
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def find_lidar_sources(bounds: Sequence[float], bounds_crs: str = "EPSG:4326") -> list[str]:
    """
    List registry entries whose rough coverage box overlaps an AOI.

    Coverage boxes are coarse (national extents), so a match means
    "worth trying", not that every pixel exists.

    Args:
        bounds (Sequence[float]): ``(min_x, min_y, max_x, max_y)``.
        bounds_crs (str): CRS of ``bounds``.

    Returns:
        list[str]: Matching :data:`LIDAR_SOURCES` keys.
    """
    lonlat = _to_lonlat(bounds, bounds_crs)
    return [name for name, src in LIDAR_SOURCES.items()
            if _sources._bbox_intersects(src["coverage"], lonlat)]


def fetch_lidar_dsm(
    source: str,
    bounds: Sequence[float],
    bounds_crs: str = "EPSG:4326",
    res: float | None = None,
    target_crs: str | None = None,
    out_tif: str | Path | None = None,
    **options: Any,
) -> tuple[np.ndarray, float, Any, Any]:
    """
    Read a lidar DSM for an AOI from any archive in :data:`LIDAR_SOURCES`.

    Args:
        source (str): Registry key, e.g. ``"scotland"``.
        bounds (Sequence[float]): ``(min_x, min_y, max_x, max_y)`` in
            ``bounds_crs``.
        bounds_crs (str): CRS of ``bounds``. Defaults to lon/lat.
        res (float | None): Output cell size in metres. The source is
            area-averaged to this. ``None`` keeps the native resolution.
        target_crs (str | None): Output CRS. ``None`` uses the archive's
            native CRS (or, for ``ept``, the AOI's UTM zone).
        out_tif (str | Path | None): Also write the result here as a
            float32 GeoTIFF (NaN nodata), tagged with the source's licence
            and required credit (:data:`TerraTexture.io.DEM_ATTRIBUTION_TAG`),
            ready for
            :func:`TerraTexture.basemap.plot_dem_basemap_luminosity_relief`,
            which draws that credit on the map.
        **options: Routine-specific options. ``ept`` takes ``workunit``
            (a USGS project name, e.g. ``"NY_NewYorkCity"``) and
            ``max_depth``.

    Returns:
        tuple: ``(dem, cellsize, transform, crs)`` with NaN for no data.

    Raises:
        KeyError: If ``source`` isn't in the registry.
        ValueError: If nothing covers the AOI or the output is too big.
    """
    if source not in LIDAR_SOURCES:
        raise KeyError(f"Unknown lidar source {source!r}; choose from {sorted(LIDAR_SOURCES)}")
    spec = LIDAR_SOURCES[source]
    routine = ROUTINES[spec["routine"]]

    crs = target_crs or spec["crs"] or _utm_crs(_to_lonlat(bounds, bounds_crs))
    box = _transform_bounds(bounds, bounds_crs, crs)
    res = float(res or spec["native_res"])
    width, height = math.ceil((box[2] - box[0]) / res), math.ceil((box[3] - box[1]) / res)
    if width * height > MAX_OUTPUT_PIXELS:
        raise ValueError(
            f"Output would be {width}x{height} px at {res:g} m; raise `res` or shrink the AOI "
            f"(limit {MAX_OUTPUT_PIXELS:,} px)."
        )

    dem, transform, crs = routine(spec, box, crs, res, **options)

    if out_tif is not None:
        _write_geotiff(out_tif, dem, transform, crs, spec["license"], f"{spec['attribution']} ({spec['license']})")
    return dem, res, transform, crs


# ---------------------------------------------------------------------------
# Routines: each maps (spec, box in crs, crs, res) -> (dem, transform, crs)
# ---------------------------------------------------------------------------

def _routine_tile_grid(spec: dict, box: BBox, crs: str, res: float) -> tuple:
    """Name the grid tiles over the AOI, keep the ones that exist, merge."""
    native_box = _transform_bounds(box, crs, spec["crs"])
    session = _sources._get_session()
    urls: list[str] = []
    for tile_size, template in spec["templates"]:
        for tile in GRIDS[spec["grid"]](native_box, tile_size):
            url = template.format(tile=tile)
            if session.head(url, timeout=30, headers=_HEADERS).ok:
                urls.append(url)
    if not urls:
        raise ValueError(f"No {spec['title']} tiles cover {native_box}.")
    return _merge_rasters(urls, box, crs, res)


def _routine_stac_api(spec: dict, box: BBox, crs: str, res: float) -> tuple:
    """Search a dynamic STAC API and merge the matching COG assets."""
    items = _sources.stac_search([spec["collection"]], _to_lonlat(box, crs), api_url=spec["api_url"])
    pattern = re.compile(spec["asset"])
    urls = [asset["href"] for item in items for key, asset in item["assets"].items() if pattern.search(key)]
    if not urls:
        raise ValueError(f"No {spec['title']} items cover the AOI.")
    if spec.get("sign") == "planetary_computer":
        urls = _sign_planetary_computer(urls, spec)
    return _merge_rasters(urls, box, crs, res)


def _routine_stac_static(spec: dict, box: BBox, crs: str, res: float) -> tuple:
    """Crawl a static catalog: collections -> items -> assets, newest collection first."""
    query = _to_lonlat(box, crs)
    catalog_url = spec["catalog"]
    catalog = _get_json(catalog_url)
    pattern = re.compile(spec["collection_pattern"])
    hrefs = [_sources._resolve_href(link["href"], catalog_url) for link in catalog["links"]
             if link.get("rel") == "child" and pattern.search(link["href"])]

    collections = []
    with ThreadPoolExecutor(_DOWNLOAD_WORKERS) as pool:
        for url, coll in zip(hrefs, pool.map(_get_json, hrefs)):
            bbox = coll["extent"]["spatial"]["bbox"][0]
            if _sources._bbox_intersects(bbox, query):
                end = (coll["extent"].get("temporal", {}).get("interval") or [[None, None]])[0][1] or ""
                collections.append((end, url, coll))
    collections.sort(key=lambda c: c[0], reverse=True)

    urls: list[str] = []
    for _, coll_url, coll in collections:
        item_urls = [_sources._resolve_href(link["href"], coll_url)
                     for link in coll["links"] if link.get("rel") == "item"]
        with ThreadPoolExecutor(_DOWNLOAD_WORKERS) as pool:
            for item_url, item in zip(item_urls, pool.map(_get_json, item_urls)):
                if _sources._bbox_intersects(item["bbox"], query):
                    for asset in item["assets"].values():
                        if asset.get("type", "").startswith("image/tiff"):
                            urls.append(_sources._resolve_href(asset["href"], item_url))
    if not urls:
        raise ValueError(f"No {spec['title']} tiles cover the AOI.")
    return _merge_rasters(urls, box, crs, res)


def _routine_wcs(spec: dict, box: BBox, crs: str, res: float) -> tuple:
    """WCS 2.0 GetCoverage in native-resolution chunks, then merge."""
    from rasterio.io import MemoryFile

    native_box = _transform_bounds(box, crs, spec["crs"])
    step = spec["chunk_px"] * spec["native_res"]
    ax, ay = spec["axes"]
    session = _sources._get_session()

    def chunk(xy: tuple[float, float]) -> bytes | None:
        x0, y0 = xy
        params = {
            "service": "WCS", "version": "2.0.1", "request": "GetCoverage",
            "coverageId": spec["coverage_id"], "format": "image/tiff",
            "subset": [f"{ax}({x0},{min(x0 + step, native_box[2])})",
                       f"{ay}({y0},{min(y0 + step, native_box[3])})"],
        }
        response = session.get(spec["endpoint"], params=params, timeout=300, headers=_HEADERS)
        response.raise_for_status()
        if not response.content.startswith((b"II*", b"MM\x00*")):  # an XML exception, e.g. outside coverage
            return None
        return response.content

    origins = [(x, y) for x in np.arange(native_box[0], native_box[2], step)
               for y in np.arange(native_box[1], native_box[3], step)]
    with ThreadPoolExecutor(_DOWNLOAD_WORKERS) as pool:
        blobs = [b for b in pool.map(chunk, origins) if b]
    if not blobs:
        raise ValueError(f"{spec['title']} returned no data for {native_box}.")

    memfiles = [MemoryFile(blob) for blob in blobs]
    try:
        datasets = [m.open() for m in memfiles]
        return _merge_datasets(datasets, box, crs, res)
    finally:
        for m in memfiles:
            m.close()


def _routine_ept(
    spec: dict, box: BBox, crs: str, res: float,
    workunit: str | None = None, max_depth: int | None = None,
) -> tuple:
    """
    Grid an Entwine Point Tile point cloud to a highest-hit DSM.

    Only octree nodes intersecting the AOI and no deeper than needed for
    ``res`` are downloaded. Each cell takes the highest non-noise point;
    holes up to 3 cells across are filled from their nearest neighbour,
    larger voids (water, no returns) stay NaN.
    """
    try:
        import laspy
    except ImportError as exc:
        raise ImportError("The ept routine needs laspy with a LAZ backend: `uv sync --extra lidar`.") from exc
    from rasterio.transform import from_origin
    from rasterio.warp import transform as warp_transform
    from scipy import ndimage

    session = _sources._get_session()
    ept_url = _ept_workunit_url(spec, _to_lonlat(box, crs), workunit)
    base = ept_url.rsplit("/", 1)[0]
    meta = _get_json(ept_url)
    ept_crs = f"EPSG:{meta['srs']['horizontal']}"
    query = _transform_bounds(box, crs, ept_crs)

    if max_depth is None:
        # Point spacing at depth d is cube / span / 2**d (in EPT units);
        # go deep enough for about one point per output cell.
        cube = meta["bounds"][3] - meta["bounds"][0]
        units_per_m = (query[2] - query[0]) / (box[2] - box[0])
        max_depth = max(0, math.ceil(math.log2(cube / meta["span"] / (res * units_per_m))))
    keys = _ept_nodes(meta["bounds"], query, max_depth, lambda key: _get_json(f"{base}/ept-hierarchy/{key}.json"))

    width, height = math.ceil((box[2] - box[0]) / res), math.ceil((box[3] - box[1]) / res)
    grid = np.full(height * width, -np.inf, dtype="float32")
    exclude = np.asarray(spec.get("exclude_classes", ()))

    def fetch(key: str) -> bytes:
        response = session.get(f"{base}/ept-data/{key}.laz", timeout=300)
        response.raise_for_status()
        return response.content

    with ThreadPoolExecutor(_DOWNLOAD_WORKERS * 2) as pool:
        for blob in pool.map(fetch, keys):
            las = laspy.read(io.BytesIO(blob))
            keep = ~np.isin(np.asarray(las.classification), exclude)
            xs, ys = warp_transform(ept_crs, crs, np.asarray(las.x)[keep], np.asarray(las.y)[keep])
            col = ((np.asarray(xs) - box[0]) / res).astype(np.int64)
            row = ((box[3] - np.asarray(ys)) / res).astype(np.int64)
            ok = (col >= 0) & (col < width) & (row >= 0) & (row < height)
            np.maximum.at(grid, row[ok] * width + col[ok], np.asarray(las.z)[keep][ok].astype("float32"))

    dem = grid.reshape(height, width)
    dem[~np.isfinite(dem)] = np.nan
    holes = np.isnan(dem)
    if holes.any() and not holes.all():
        dist, (ri, ci) = ndimage.distance_transform_edt(holes, return_indices=True)
        fill = holes & (dist <= 3)
        dem[fill] = dem[ri[fill], ci[fill]]
    return dem, from_origin(box[0], box[3], res, res), crs


ROUTINES: dict[str, Callable[..., tuple]] = {
    "tile_grid": _routine_tile_grid,
    "stac_api": _routine_stac_api,
    "stac_static": _routine_stac_static,
    "wcs": _routine_wcs,
    "ept": _routine_ept,
}


# ---------------------------------------------------------------------------
# National grids (for tile_grid)
# ---------------------------------------------------------------------------

_OSGB_LETTERS = "ABCDEFGHJKLMNOPQRSTUVWXYZ"  # no I


def osgb_square(easting: float, northing: float) -> str:
    """
    Two-letter Ordnance Survey 100 km square, e.g. ``"NT"`` for Edinburgh.

    Args:
        easting (float): EPSG:27700 easting in metres.
        northing (float): EPSG:27700 northing in metres.

    Returns:
        str: The square's letters.
    """
    e100, n100 = int(easting // 100_000), int(northing // 100_000)
    first = (19 - n100) - (19 - n100) % 5 + (e100 + 10) // 5
    second = ((19 - n100) * 5) % 25 + e100 % 5
    return _OSGB_LETTERS[first] + _OSGB_LETTERS[second]


def osgb_tile_name(easting: float, northing: float, size: int) -> str:
    """
    OS grid tile name containing a point, for 10 km, 5 km or 1 km tiles.

    ``NT27`` (10 km), ``NT27SE`` (5 km quadrant) or ``NT2573`` (1 km).

    Args:
        easting (float): EPSG:27700 easting in metres.
        northing (float): EPSG:27700 northing in metres.
        size (int): Tile size in metres: 10000, 5000 or 1000.

    Returns:
        str: The tile name.

    Raises:
        ValueError: For any other ``size``.
    """
    square = osgb_square(easting, northing)
    e, n = int(easting % 100_000), int(northing % 100_000)
    if size == 10_000:
        return f"{square}{e // 10_000}{n // 10_000}"
    if size == 5_000:
        quad = ("N" if n % 10_000 >= 5_000 else "S") + ("E" if e % 10_000 >= 5_000 else "W")
        return f"{square}{e // 10_000}{n // 10_000}{quad}"
    if size == 1_000:
        return f"{square}{e // 1_000:02d}{n // 1_000:02d}"
    raise ValueError(f"OS grid tiles are 10000, 5000 or 1000 m; got {size}")


def _osgb_tiles(box: BBox, size: int) -> list[str]:
    """Names of every ``size`` m OS grid tile overlapping ``box`` (EPSG:27700)."""
    xs = range(int(box[0] // size) * size, int(math.ceil(box[2] / size)) * size, size)
    ys = range(int(box[1] // size) * size, int(math.ceil(box[3] / size)) * size, size)
    return [osgb_tile_name(x + 1, y + 1, size) for x in xs for y in ys]


GRIDS: dict[str, Callable[[BBox, int], list[str]]] = {"osgb": _osgb_tiles}


# ---------------------------------------------------------------------------
# EPT helpers
# ---------------------------------------------------------------------------

def _ept_nodes(
    root: Sequence[float], query: BBox, max_depth: int, load_hierarchy: Callable[[str], dict[str, int]],
) -> list[str]:
    """
    Keys (``"d-x-y-z"``) of non-empty octree nodes that overlap ``query``.

    Args:
        root (Sequence[float]): The EPT cube ``(xmin, ymin, zmin, xmax, ymax, zmax)``.
        query (BBox): AOI in the EPT's CRS.
        max_depth (int): Deepest level to include.
        load_hierarchy (Callable): Returns the hierarchy page for a key.
            A count of ``-1`` in a page means "this node's subtree is in
            its own page".

    Returns:
        list[str]: Node keys, shallowest first.
    """
    size0 = root[3] - root[0]
    keys: list[str] = []

    def walk(d: int, x: int, y: int, z: int, page: dict[str, int]) -> None:
        key = f"{d}-{x}-{y}-{z}"
        if d > max_depth or key not in page:
            return
        size = size0 / 2**d
        x0, y0 = root[0] + x * size, root[1] + y * size
        if not (x0 < query[2] and x0 + size > query[0] and y0 < query[3] and y0 + size > query[1]):
            return
        if page[key] == -1:
            page = load_hierarchy(key)
        if page.get(key, 0) > 0:
            keys.append(key)
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    walk(d + 1, 2 * x + dx, 2 * y + dy, 2 * z + dz, page)

    walk(0, 0, 0, 0, load_hierarchy("0-0-0-0"))
    return keys


def _ept_workunit_url(spec: dict, lonlat: BBox, workunit: str | None) -> str:
    """
    Pick the EPT project for an AOI from the boundary index.

    Scores each project by the share of a 7x7 grid of AOI points inside
    its footprint; ties go to the most recent year in the project name.
    """
    from matplotlib.path import Path as MplPath

    index = _get_json(spec["index"])
    if workunit:
        for feature in index["features"]:
            if feature["properties"]["name"] == workunit:
                return feature["properties"]["url"]
        raise ValueError(f"No EPT project named {workunit!r} in {spec['index']}")

    gx, gy = np.meshgrid(np.linspace(lonlat[0], lonlat[2], 7), np.linspace(lonlat[1], lonlat[3], 7))
    points = np.column_stack([gx.ravel(), gy.ravel()])
    best: tuple[float, int, str] | None = None
    for feature in index["features"]:
        geom = feature.get("geometry") or {}
        polygons = geom.get("coordinates", []) if geom.get("type") == "MultiPolygon" else [geom.get("coordinates", [])]
        inside = np.zeros(len(points), dtype=bool)
        for polygon in polygons:
            if polygon:
                inside |= MplPath(np.asarray(polygon[0])[:, :2]).contains_points(points)
        share = inside.mean()
        if share == 0:
            continue
        years = re.findall(r"(?:19|20)\d{2}", feature["properties"]["name"])
        candidate = (share, int(years[-1]) if years else 0, feature["properties"]["url"])
        if best is None or candidate[:2] > best[:2]:
            best = candidate
    if best is None:
        raise ValueError(f"No USGS EPT project covers {lonlat}.")
    return best[2]


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _get_json(url: str) -> Any:
    """GET a JSON document with the shared retrying session."""
    return _sources._request_json("GET", url, timeout=60)


def _to_lonlat(bounds: Sequence[float], crs: str) -> BBox:
    """``bounds`` in lon/lat."""
    return _transform_bounds(bounds, crs, "EPSG:4326")


def _transform_bounds(bounds: Sequence[float], src: Any, dst: Any) -> BBox:
    """Reproject a bbox (densified edges); a no-op when the CRSs match."""
    from rasterio.crs import CRS
    from rasterio.warp import transform_bounds

    if CRS.from_user_input(src) == CRS.from_user_input(dst):
        return tuple(float(v) for v in bounds)  # type: ignore[return-value]
    return tuple(transform_bounds(src, dst, *bounds, densify_pts=21))  # type: ignore[return-value]


def _utm_crs(lonlat: BBox) -> str:
    """The WGS84 UTM zone CRS at the centre of a lon/lat bbox."""
    lon, lat = (lonlat[0] + lonlat[2]) / 2, (lonlat[1] + lonlat[3]) / 2
    zone = int((lon + 180) // 6) + 1
    return f"EPSG:{(32600 if lat >= 0 else 32700) + zone}"


def _sign_planetary_computer(urls: list[str], spec: dict) -> list[str]:
    """Append Planetary Computer's anonymous, read-only SAS token."""
    api = spec["api_url"].rsplit("/stac/", 1)[0]
    token = _get_json(f"{api}/sas/v1/token/{spec['collection']}")["token"]
    return [f"{url}?{token}" for url in urls]


def _merge_rasters(urls: Sequence[str], box: BBox, crs: str, res: float) -> tuple:
    """Open remote rasters and merge them (see :func:`_merge_datasets`)."""
    import rasterio

    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MULTIRANGE="YES",
                      GDAL_HTTP_USERAGENT=_HEADERS["User-Agent"]):
        datasets = [rasterio.open(url) for url in urls]
        try:
            return _merge_datasets(datasets, box, crs, res)
        finally:
            for ds in datasets:
                ds.close()


def _merge_datasets(datasets: Sequence[Any], box: BBox, crs: str, res: float) -> tuple:
    """
    Merge datasets over ``box`` at ``res`` (area-averaged), first valid
    pixel winning, warping any not already in ``crs``.
    """
    from rasterio.crs import CRS
    from rasterio.enums import Resampling
    from rasterio.merge import merge
    from rasterio.vrt import WarpedVRT

    target = CRS.from_user_input(crs)
    sources = []
    for ds in datasets:
        if ds.crs is not None and CRS.from_user_input(ds.crs).to_epsg() == target.to_epsg():
            sources.append(ds)
        else:
            sources.append(WarpedVRT(ds, crs=target, resampling=Resampling.bilinear))
    dem, transform = merge(
        sources, bounds=box, res=res, resampling=Resampling.average, nodata=np.nan, dtype="float32",
    )
    dem = dem[0]
    for ds in datasets:  # sentinel nodata that wasn't declared (AHN uses float32 max)
        if ds.nodata is not None and np.isfinite(ds.nodata):
            dem[dem == np.float32(ds.nodata)] = np.nan
    dem[np.abs(dem) > 1e20] = np.nan
    return dem, transform, crs


def _write_geotiff(
    path: str | Path, dem: np.ndarray, transform: Any, crs: Any, license: str, attribution: str,
) -> None:
    """Write a float32 GeoTIFF with NaN nodata and the licence / credit tags."""
    import rasterio

    from .io import dem_credit_tags

    with rasterio.open(
        path, "w", driver="GTiff", height=dem.shape[0], width=dem.shape[1], count=1,
        dtype="float32", crs=crs, transform=transform, nodata=np.nan, compress="deflate", tiled=True,
    ) as dst:
        dst.write(dem.astype("float32"), 1)
        dst.update_tags(**dem_credit_tags(license, attribution))
