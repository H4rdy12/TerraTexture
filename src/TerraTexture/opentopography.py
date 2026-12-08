"""
OpenTopography's raster catalog: browse datasets, choose a product, fetch a DEM.

OpenTopography publishes ~280 raster datasets (global products such as
SRTM, COP30 and NASADEM alongside hundreds of regional lidar surveys) as
a *static* STAC catalog. Its layout, verified against every collection
in the catalog, is::

    raster_catalog.json                root Catalog: one "child" link per dataset
    └─ <NAME>_collection.json          dataset: title, extent, license,
       │                                sci:doi, sci:citation
       └─ "item" links (1 to 8)        one per *product variant*
          └─ items/<NAME>_<code>.json  one asset per tile (each with its own
                                        lon/lat bbox, roles ["data"]) plus
                                        one GDAL .vrt mosaic (roles ["metadata"])

What that means for this module:

- **Nothing to search or paginate.** The catalog is three fixed levels
  deep and the server offers no ``/search`` or ``/items`` endpoint, so
  everything is plain document fetches, cached locally (see Caching).
- **A dataset is not a DEM.** Its items are product variants -- bare-earth
  DTM (``be``), highest-hit DSM (``hh``), hydro-flattened DTM (``hb``),
  but also intensity, orthophotos, canopy height... :func:`list_products`
  names and classifies them; :func:`fetch_dem` picks the best elevation
  product unless told otherwise.
- **Tiles come in two formats.** Most products are Cloud Optimized
  GeoTIFFs; the rest are legacy ESRI ArcInfo grids (``.adf``).
- **Every tile carries a lon/lat bbox**, even when the data are in UTM or
  State Plane, so AOI filtering never needs a CRS lookup.
- **Every product carries its real footprint** (a lon/lat GeoJSON
  ``MultiPolygon`` tracing the surveyed area). Lidar surveys follow
  rivers, faults and flight lines, so their bboxes are mostly empty;
  :meth:`OTProduct.intersects` tests the footprint itself, letting
  :func:`fetch_dem` say "outside the surveyed area" instead of quietly
  returning an all-NaN array.
- **CRS is not in the STAC metadata**; it comes from the rasters
  themselves. The collection id hints at it (``OTSDEM.112009.32610.1`` ->
  EPSG:32610; :attr:`OTDataset.epsg_hint`).

Workflow::

    list_datasets(aoi=...)           what exists (here)?
    list_products("AZ12_USFS")       which variants does that dataset have?
    fetch_dem("AZ12_USFS", bounds)   read the AOI -> OTDem

Caching:
    Catalog, collection and item JSON are cached in memory and on disk
    under ``$TERRATEXTURE_CACHE_DIR`` (default
    ``~/.cache/terratexture/opentopography``) for 7 days, so browsing the
    whole catalog costs ~285 requests once rather than every call. Pass
    ``refresh=True`` to bypass the cache, call :func:`clear_cache`, or set
    ``TERRATEXTURE_CACHE_DIR=""`` to disable the disk cache entirely.

Licensing:
    Each dataset has its own license and citation
    (:attr:`OTDataset.license`, :attr:`OTDataset.citation`,
    :attr:`OTDataset.doi`). Check them before publishing anything derived
    from the data.

Dependencies:
    ``requests`` for catalog requests; ``rasterio`` for reading rasters
    and for AOIs given in a CRS other than lon/lat. Both are imported
    lazily.

Examples:
    Find what covers an AOI, then fetch the best DEM there::

        from TerraTexture import opentopography as ot

        for ds in ot.list_datasets(aoi=(-121.8, 36.5, -121.6, 36.7)):
            print(ds.name, "-", ds.title)

        result = ot.fetch_dem("SRTM_GL1", (-121.8, 36.5, -121.6, 36.7))
        dem, cellsize, transform, crs = result     # unpacks like load_dem_mosaic()
        print(result.vertical_units, result.cellsize_m, result.dataset.citation)
"""

from __future__ import annotations

import difflib
import hashlib
import json
import logging
import os
import re
import tempfile
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urljoin

from . import sources as _sources
from .sources import (
    STACError,
    _bbox_intersects,
    _reproject_bbox_to_4326,
    _validate_bbox,
)

if TYPE_CHECKING:
    # (min_lon, min_lat, max_lon, max_lat)
    BBox = tuple[float, float, float, float]


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CATALOG_URL = "https://portal.opentopography.org/stac/raster_catalog.json"

# Collection documents are named "<NAME>_collection.json".
_COLLECTION_SUFFIX = "_collection.json"

# Per-request timeout (seconds). Global items list ~26k tiles (several MB).
_TIMEOUT = 60.0

# Catalog JSON changes rarely; re-fetch after a week.
_CACHE_TTL_S = 7 * 24 * 3600

# Environment variable overriding the disk cache location ("" disables it).
_CACHE_ENV = "TERRATEXTURE_CACHE_DIR"

# Concurrent collection fetches when listing the whole catalog.
_LIST_WORKERS = 8

# Product kinds whose pixel values are heights.
ELEVATION_KINDS = frozenset({"dtm", "dsm", "dem", "bathymetry", "water-surface"})

# Every product code seen in the catalog, mapped to its kind. Codes not
# listed here are classified from the product title (see _classify);
# scripts/check_opentopography_coverage.py flags them for review.
PRODUCT_CODES: dict[str, str] = {
    "be": "dtm",            # bare earth
    "hb": "dtm",            # hydro-flattened bare earth
    "hh": "dsm",            # highest hit
    "srtm": "dem",          # SRTM15+ global
    "global": "dem",        # AW3D30 global
    "ba": "bathymetry",
    "ws": "water-surface",
    "in": "intensity",
    "ia": "intensity",
    "iv": "intensity",      # intensity, vegetation returns
    "op": "orthophoto",
    "vh": "vegetation",     # vegetation (canopy) height
    "cd": "vegetation",     # canopy density
}

# Title patterns for codes missing from PRODUCT_CODES, checked in order
# (so "Intensity DSM" is intensity, not a DSM).
_TITLE_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"intensity", "intensity"),
    (r"ortho", "orthophoto"),
    (r"canopy|vegetation", "vegetation"),
    (r"water surface", "water-surface"),
    (r"bathymetr", "bathymetry"),
    (r"\bdtm\b|bare[ -]?earth|hydro[ -]?flattened", "dtm"),
    (r"\bdsm\b|highest[ -]?hit|first[ -]?return", "dsm"),
    (r"\bdem\b|elevation|topo", "dem"),
)

# product="auto" preference: lower rank wins. Bare earth over surface
# models, and within a kind, these codes first.
_AUTO_KIND_RANK = {"dtm": 0, "dem": 1, "dsm": 2, "bathymetry": 3, "water-surface": 4}
_AUTO_CODE_RANK = {"be": 0, "hb": 1, "hh": 0}

# File formats, from the tile extensions.
_GEOTIFF_EXTS = (".tif", ".tiff")
_ESRI_GRID_EXT = ".adf"

_memory_cache: dict[str, dict[str, Any]] = {}


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OTDataset:
    """
    One OpenTopography dataset (a STAC Collection).

    Attributes:
        name (str): Short name from the collection URL, e.g.
            ``"SRTM_GL1"``. This is what the other functions take.
        title (str): Human-readable title.
        ot_id (str): OpenTopography's id, e.g. ``"OTSRTM.082015.4326.1"``.
        bbox (BBox): Overall extent in lon/lat.
        license (str): License string as published (may be
            ``"Not Provided"``).
        doi (str | None): Dataset DOI.
        citation (str | None): Recommended citation.
        url (str): Collection document URL.
        landing_page (str | None): OpenTopography's page for the dataset.
        product_urls (tuple[str, ...]): Item URLs, one per product variant.
    """

    name: str
    title: str
    ot_id: str
    bbox: BBox
    license: str
    doi: str | None
    citation: str | None
    url: str
    landing_page: str | None
    product_urls: tuple[str, ...]

    @property
    def epsg_hint(self) -> int | None:
        """
        EPSG code encoded in :attr:`ot_id` (third field), if any.

        A hint only: the rasters' own CRS is authoritative.

        Returns:
            int | None: e.g. ``32610`` for ``"OTSDEM.112009.32610.1"``.
        """
        parts = self.ot_id.split(".")
        if len(parts) >= 3 and parts[2].isdigit():
            return int(parts[2])
        return None


@dataclass(frozen=True)
class OTProduct:
    """
    One product variant of a dataset (a STAC Item).

    Attributes:
        dataset (str): :attr:`OTDataset.name` of the parent dataset.
        code (str): Variant code from the item name, e.g. ``"be"``. For
            single-product datasets named without a code (GEBCO), the item
            name itself.
        title (str): Item title, e.g. ``"AK05_Pavlis - DTM"``.
        kind (str): ``"dtm"``, ``"dsm"``, ``"dem"``, ``"bathymetry"``,
            ``"water-surface"``, ``"intensity"``, ``"orthophoto"``,
            ``"vegetation"`` or ``"unknown"``.
        file_format (str): ``"geotiff"``, ``"esri-grid"`` or ``"unknown"``.
        n_tiles (int): Number of tiles (ESRI grids count once, not per
            ``.adf`` file).
        bbox (BBox): Product extent in lon/lat.
        url (str): Item document URL.
        vrt_url (str | None): The item's GDAL VRT mosaic, if published.
        footprint (dict[str, Any] | None): The item's GeoJSON
            ``Polygon`` / ``MultiPolygon`` in lon/lat -- the surveyed
            outline, much tighter than :attr:`bbox` for irregular lidar
            surveys. ``None`` if the item has no usable geometry.
    """

    dataset: str
    code: str
    title: str
    kind: str
    file_format: str
    n_tiles: int
    bbox: BBox
    url: str
    vrt_url: str | None
    footprint: dict[str, Any] | None = field(default=None, compare=False, repr=False)

    @property
    def is_elevation(self) -> bool:
        """
        Whether pixel values are heights (DTM, DSM, DEM, bathymetry...).

        Returns:
            bool: ``True`` for kinds in :data:`ELEVATION_KINDS`.
        """
        return self.kind in ELEVATION_KINDS

    def intersects(self, bounds: Sequence[float]) -> bool:
        """
        Whether a lon/lat box overlaps this product's actual footprint.

        Checks :attr:`bbox` first (cheap), then the footprint polygon(s)
        when there is one, so a box inside the bbox but in an unsurveyed
        gap returns ``False``. Touching counts as overlapping.

        Args:
            bounds (Sequence[float]): ``(min_lon, min_lat, max_lon,
                max_lat)``.

        Returns:
            bool: ``True`` if they overlap (or the footprint is unknown
                and the bboxes overlap).
        """
        box = _as_bbox(bounds)
        if not _bbox_intersects(self.bbox, box):
            return False
        return _footprint_intersects(self.footprint, box)


# ---------------------------------------------------------------------------
# Fetching and caching catalog JSON
# ---------------------------------------------------------------------------

def _http_get_json(url: str) -> dict[str, Any]:
    """
    GET one catalog document (the only network call for catalog JSON).

    Args:
        url (str): Document URL.

    Returns:
        dict[str, Any]: Decoded JSON object.

    Raises:
        STACError: On any HTTP, timeout or decoding failure (after the
            shared session's retries).
    """
    return _sources._request_json("GET", url, _TIMEOUT)


def _cache_dir() -> Path | None:
    """
    Return the disk cache directory, or ``None`` if disabled.

    Returns:
        Path | None: ``$TERRATEXTURE_CACHE_DIR`` if set and non-empty,
            ``None`` if set to an empty string, else
            ``~/.cache/terratexture/opentopography``.
    """
    raw = os.environ.get(_CACHE_ENV)
    if raw is None:
        return Path.home() / ".cache" / "terratexture" / "opentopography"
    return Path(raw).expanduser() if raw.strip() else None


def _cache_path(url: str) -> Path | None:
    """
    Return the cache file for ``url``, or ``None`` if caching is off.

    Args:
        url (str): Document URL.

    Returns:
        Path | None: ``<cache dir>/<sha256(url)[:32]>.json``.
    """
    directory = _cache_dir()
    if directory is None:
        return None
    return directory / (hashlib.sha256(url.encode()).hexdigest()[:32] + ".json")


def _get_json(url: str, refresh: bool = False) -> dict[str, Any]:
    """
    Return a catalog document from memory, disk cache or the network.

    Disk-cache failures (unwritable directory, corrupt file) are logged
    at DEBUG level and otherwise ignored: the cache is an optimisation,
    never a reason to fail.

    Args:
        url (str): Document URL.
        refresh (bool): Skip both caches and re-fetch (then re-cache).

    Returns:
        dict[str, Any]: The document.

    Raises:
        STACError: If the document has to be fetched and that fails.
    """
    if not refresh and url in _memory_cache:
        return _memory_cache[url]

    path = _cache_path(url)
    if not refresh and path is not None:
        try:
            if time.time() - path.stat().st_mtime < _CACHE_TTL_S:
                doc = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(doc, dict):
                    _memory_cache[url] = doc
                    return doc
        except (OSError, ValueError) as exc:
            logger.debug("Ignoring cache file %s: %s", path, exc)

    doc = _http_get_json(url)
    _memory_cache[url] = doc

    if path is not None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False,
            ) as tmp:
                json.dump(doc, tmp)
            os.replace(tmp.name, path)
        except OSError as exc:
            logger.debug("Could not write cache file %s: %s", path, exc)
    return doc


def clear_cache(disk: bool = True) -> None:
    """
    Forget cached catalog documents.

    Args:
        disk (bool): Also delete the on-disk cache files.

    Returns:
        None
    """
    _memory_cache.clear()
    directory = _cache_dir()
    if disk and directory is not None and directory.is_dir():
        for path in directory.glob("*.json"):
            try:
                path.unlink()
            except OSError as exc:
                logger.debug("Could not delete %s: %s", path, exc)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def _normalise_name(name: str) -> str:
    """
    Normalise a dataset name for lookup: lower case, spaces/hyphens -> ``_``.

    Args:
        name (str): User-supplied name, e.g. ``"SRTM GL1"``.

    Returns:
        str: e.g. ``"srtm_gl1"``.
    """
    return re.sub(r"[\s\-]+", "_", name.strip().lower())


def _dataset_name(collection_url: str) -> str:
    """
    Derive a dataset's short name from its collection URL.

    Args:
        collection_url (str): e.g. ``".../stac/SRTM_GL1_collection.json"``.

    Returns:
        str: e.g. ``"SRTM_GL1"``.
    """
    stem = collection_url.rstrip("/").rsplit("/", 1)[-1]
    if stem.endswith(_COLLECTION_SUFFIX):
        return stem[: -len(_COLLECTION_SUFFIX)]
    return stem.removesuffix(".json")


def _as_bbox(value: Any) -> BBox:
    """
    Convert a 2-D or 3-D STAC bbox to a 2-D lon/lat tuple.

    Args:
        value (Any): ``[w, s, e, n]`` or ``[w, s, zmin, e, n, zmax]``.

    Returns:
        BBox: ``(w, s, e, n)`` as floats.

    Raises:
        ValueError: If ``value`` is not a 4- or 6-number sequence.
    """
    try:
        numbers = [float(v) for v in value]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"not a bbox: {value!r}") from exc
    if len(numbers) == 6:
        numbers = [numbers[0], numbers[1], numbers[3], numbers[4]]
    if len(numbers) != 4:
        raise ValueError(f"bbox needs 4 or 6 numbers; got {value!r}")
    return numbers[0], numbers[1], numbers[2], numbers[3]


def _parse_collection(doc: dict[str, Any], url: str) -> OTDataset:
    """
    Build an :class:`OTDataset` from a collection document.

    Args:
        doc (dict[str, Any]): The collection JSON.
        url (str): Where it was fetched from (relative hrefs resolve
            against it).

    Returns:
        OTDataset: The parsed dataset.

    Raises:
        ValueError: If the collection has no usable spatial extent.
    """
    try:
        bbox = _as_bbox(doc["extent"]["spatial"]["bbox"][0])
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ValueError(f"collection {url} has no usable extent.spatial.bbox") from exc

    links = [link for link in doc.get("links") or [] if isinstance(link, dict) and link.get("href")]
    product_urls = tuple(dict.fromkeys(
        urljoin(url, link["href"]) for link in links if link.get("rel") == "item"
    ))
    landing = next((urljoin(url, link["href"]) for link in links if link.get("rel") == "about"), None)
    name = _dataset_name(url)
    return OTDataset(
        name=name,
        title=str(doc.get("title") or name),
        ot_id=str(doc.get("id") or ""),
        bbox=bbox,
        license=str(doc.get("license") or "unknown"),
        doi=doc.get("sci:doi"),
        citation=doc.get("sci:citation"),
        url=url,
        landing_page=landing,
        product_urls=product_urls,
    )


def _is_data_asset(asset: Any) -> bool:
    """
    Whether an item asset is a data tile (not the VRT / other metadata).

    Args:
        asset (Any): One value from an item's ``assets``.

    Returns:
        bool: ``True`` for tiles.
    """
    if not isinstance(asset, dict) or not asset.get("href"):
        return False
    roles = asset.get("roles") or []
    if "metadata" in roles:
        return False
    return not str(asset["href"]).lower().endswith((".vrt", ".xml"))


def _data_assets(item: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Return an item's data-tile assets.

    Args:
        item (dict[str, Any]): STAC Item.

    Returns:
        list[dict[str, Any]]: Assets that hold raster tiles.
    """
    assets = item.get("assets") or {}
    return [asset for asset in assets.values() if _is_data_asset(asset)]


def _vrt_href(item: dict[str, Any]) -> str | None:
    """
    Return the item's GDAL VRT mosaic URL, if it has one.

    Args:
        item (dict[str, Any]): STAC Item.

    Returns:
        str | None: The ``.vrt`` asset's href.
    """
    for asset in (item.get("assets") or {}).values():
        if isinstance(asset, dict) and str(asset.get("href", "")).lower().endswith(".vrt"):
            return str(asset["href"])
    return None


def _file_format(assets: Sequence[dict[str, Any]]) -> str:
    """
    Classify a product's tiles by file extension.

    Args:
        assets (Sequence[dict[str, Any]]): Data assets.

    Returns:
        str: ``"geotiff"``, ``"esri-grid"`` or ``"unknown"`` (mixed,
            other, or no tiles).
    """
    hrefs = [str(asset["href"]).lower() for asset in assets]
    if hrefs and all(href.endswith(_GEOTIFF_EXTS) for href in hrefs):
        return "geotiff"
    if hrefs and all(href.endswith(_ESRI_GRID_EXT) for href in hrefs):
        return "esri-grid"
    return "unknown"


def _tile_href(href: str) -> str:
    """
    Return the path GDAL should open for the tile ``href`` belongs to.

    An ESRI grid is a directory of ``.adf`` files opened through its
    ``hdr.adf``; anything else is opened as-is.

    Args:
        href (str): Asset href.

    Returns:
        str: The openable tile path.
    """
    if href.lower().endswith(_ESRI_GRID_EXT):
        return href.rsplit("/", 1)[0] + "/hdr.adf"
    return href


def _footprint_polygons(geometry: Any) -> list[list[list[tuple[float, float]]]] | None:
    """
    Extract polygons (each a list of rings) from a GeoJSON geometry.

    Args:
        geometry (Any): GeoJSON ``Polygon`` or ``MultiPolygon``.

    Returns:
        list | None: ``[polygon[ring[(x, y), ...], ...], ...]``, or
            ``None`` for anything else or malformed coordinates.
    """
    if not isinstance(geometry, dict):
        return None
    kind, coords = geometry.get("type"), geometry.get("coordinates")
    if kind == "Polygon":
        coords = [coords]
    elif kind != "MultiPolygon":
        return None
    try:
        polygons = [
            [[(float(point[0]), float(point[1])) for point in ring] for ring in polygon]
            for polygon in coords
        ]
    except (TypeError, ValueError, IndexError):
        return None
    polygons = [[ring for ring in polygon if len(ring) >= 3] for polygon in polygons]
    polygons = [polygon for polygon in polygons if polygon]
    return polygons or None


def _point_in_polygon(x: float, y: float, rings: Sequence[Sequence[tuple[float, float]]]) -> bool:
    """
    Even-odd point-in-polygon test over all rings (so holes are excluded).

    Args:
        x (float): Point longitude.
        y (float): Point latitude.
        rings (Sequence[Sequence[tuple[float, float]]]): Outer ring then
            any holes.

    Returns:
        bool: ``True`` if the point is inside.
    """
    inside = False
    for ring in rings:
        for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
            if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
                inside = not inside
    return inside


def _segments_intersect(
    p1: tuple[float, float], p2: tuple[float, float],
    q1: tuple[float, float], q2: tuple[float, float],
) -> bool:
    """
    Whether two closed line segments intersect (collinear overlap counts).

    Args:
        p1 (tuple[float, float]): First segment start.
        p2 (tuple[float, float]): First segment end.
        q1 (tuple[float, float]): Second segment start.
        q2 (tuple[float, float]): Second segment end.

    Returns:
        bool: ``True`` if they share at least one point.
    """
    def orient(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def on_segment(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> bool:
        return min(a[0], b[0]) <= c[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= c[1] <= max(a[1], b[1])

    d1, d2 = orient(q1, q2, p1), orient(q1, q2, p2)
    d3, d4 = orient(p1, p2, q1), orient(p1, p2, q2)
    if ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0)) and 0 not in (d1, d2, d3, d4):
        return True
    return (
        (d1 == 0 and on_segment(q1, q2, p1)) or (d2 == 0 and on_segment(q1, q2, p2))
        or (d3 == 0 and on_segment(p1, p2, q1)) or (d4 == 0 and on_segment(p1, p2, q2))
    )


def _footprint_intersects(geometry: Any, box: BBox) -> bool:
    """
    Whether a lon/lat box overlaps a GeoJSON footprint (touching counts).

    Pure Python, no shapely: per polygon, the box overlaps if a footprint
    vertex lies in the box, a box corner lies in the polygon (even-odd,
    so holes count as outside), or any edges cross.

    Args:
        geometry (Any): GeoJSON ``Polygon`` / ``MultiPolygon``, or
            anything else (treated as "unknown footprint").
        box (BBox): ``(w, s, e, n)``.

    Returns:
        bool: Overlap result; ``True`` when the footprint is unknown, as
            it can't rule anything out.
    """
    polygons = _footprint_polygons(geometry)
    if polygons is None:
        return True
    west, south, east, north = box
    corners = [(west, south), (east, south), (east, north), (west, north)]
    box_edges = list(zip(corners, corners[1:] + corners[:1]))
    for rings in polygons:
        points = [point for ring in rings for point in ring]
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        if max(xs) < west or min(xs) > east or max(ys) < south or min(ys) > north:
            continue
        if any(west <= x <= east and south <= y <= north for x, y in points):
            return True
        if any(_point_in_polygon(x, y, rings) for x, y in corners):
            return True
        for ring in rings:
            for edge in zip(ring, ring[1:] + ring[:1]):
                if any(_segments_intersect(edge[0], edge[1], b0, b1) for b0, b1 in box_edges):
                    return True
    return False


def _classify(code: str, title: str) -> str:
    """
    Return a product's kind from its code, falling back to its title.

    Args:
        code (str): Variant code, e.g. ``"be"``.
        title (str): Product (or dataset) title.

    Returns:
        str: A kind (see :class:`OTProduct`), or ``"unknown"``.
    """
    known = PRODUCT_CODES.get(code.lower())
    if known:
        return known
    lowered = title.lower()
    for pattern, kind in _TITLE_PATTERNS:
        if re.search(pattern, lowered):
            return kind
    return "unknown"


def _parse_product(
    item: dict[str, Any],
    url: str,
    dataset: OTDataset,
) -> OTProduct:
    """
    Build an :class:`OTProduct` from an item document.

    Args:
        item (dict[str, Any]): The item JSON.
        url (str): Where it was fetched from.
        dataset (OTDataset): Parent dataset.

    Returns:
        OTProduct: The parsed product.
    """
    stem = url.rstrip("/").rsplit("/", 1)[-1].removesuffix(".json")
    code = stem.removeprefix(dataset.name + "_")
    title = str((item.get("properties") or {}).get("title") or stem)

    kind = _classify(code, title)
    if kind == "unknown" and len(dataset.product_urls) == 1:
        # Single-product datasets (GEBCO) often have bare item titles;
        # the dataset title is the better description.
        kind = _classify(code, dataset.title)

    assets = _data_assets(item)
    try:
        bbox = _as_bbox(item.get("bbox"))
    except ValueError:
        bbox = dataset.bbox
    return OTProduct(
        dataset=dataset.name,
        code=code,
        title=title,
        kind=kind,
        file_format=_file_format(assets),
        n_tiles=len({_tile_href(str(asset["href"])) for asset in assets}),
        bbox=bbox,
        url=url,
        vrt_url=_vrt_href(item),
        footprint=item.get("geometry") if _footprint_polygons(item.get("geometry")) else None,
    )


# ---------------------------------------------------------------------------
# Browsing
# ---------------------------------------------------------------------------

def _collection_urls(refresh: bool = False) -> list[str]:
    """
    Return every collection URL linked from the root catalog.

    Args:
        refresh (bool): Bypass the cache.

    Returns:
        list[str]: Absolute collection URLs, in catalog order.

    Raises:
        STACError: If the root catalog can't be fetched or lists nothing.
    """
    root = _get_json(CATALOG_URL, refresh)
    urls = [
        urljoin(CATALOG_URL, link["href"])
        for link in root.get("links") or []
        if isinstance(link, dict) and link.get("rel") == "child" and link.get("href")
    ]
    if not urls:
        raise STACError(f"OpenTopography catalog {CATALOG_URL} lists no datasets", url=CATALOG_URL)
    return list(dict.fromkeys(urls))


def _load_dataset(url: str, refresh: bool) -> OTDataset | None:
    """
    Fetch and parse one collection, logging (not raising) on failure.

    Args:
        url (str): Collection URL.
        refresh (bool): Bypass the cache.

    Returns:
        OTDataset | None: ``None`` if the collection is unusable.
    """
    try:
        return _parse_collection(_get_json(url, refresh), url)
    except (STACError, ValueError) as exc:
        logger.warning("Skipping OpenTopography collection %s: %s", url, exc)
        return None


def list_datasets(
    aoi: Sequence[float] | None = None,
    aoi_crs: str = "EPSG:4326",
    refresh: bool = False,
) -> list[OTDataset]:
    """
    List OpenTopography datasets, optionally only those covering an AOI.

    The first call fetches every collection document (~285 small
    requests, 8 at a time); later calls are served from the cache.
    Collections that fail to load are skipped with a warning.

    Args:
        aoi (Sequence[float] | None): ``(min_x, min_y, max_x, max_y)`` in
            ``aoi_crs``. Only datasets whose extent intersects it are
            returned. Extents are bounding boxes, so a dataset can be
            listed yet have no tiles exactly at the AOI.
        aoi_crs (str): CRS of ``aoi``.
        refresh (bool): Re-fetch everything instead of using the cache.

    Returns:
        list[OTDataset]: Datasets sorted by name.

    Raises:
        ValueError: If ``aoi`` is malformed.
        STACError: If the root catalog can't be fetched.
    """
    aoi_4326 = None
    if aoi is not None:
        _validate_bbox(aoi, name="aoi")
        aoi_4326 = _validate_bbox(_reproject_bbox_to_4326(aoi, aoi_crs), name="aoi (in EPSG:4326)")

    urls = _collection_urls(refresh)
    workers = max(1, min(_LIST_WORKERS, len(urls)))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        loaded = list(executor.map(lambda url: _load_dataset(url, refresh), urls))

    datasets = [dataset for dataset in loaded if dataset is not None]
    if aoi_4326 is not None:
        datasets = [dataset for dataset in datasets if _bbox_intersects(dataset.bbox, aoi_4326)]
    return sorted(datasets, key=lambda dataset: dataset.name.lower())


def get_dataset(dataset: str | OTDataset, refresh: bool = False) -> OTDataset:
    """
    Look up one dataset by name, OpenTopography id, title or URL.

    Matching a name (``"SRTM_GL1"``, case-insensitive; spaces and hyphens
    count as underscores, so ``"srtm gl1"`` works) needs only the root
    catalog and that one collection. Matching an id or title loads every
    collection, as :func:`list_datasets` does.

    Args:
        dataset (str | OTDataset): Name, id (``"OTSRTM.082015.4326.1"``),
            exact title, collection URL, or an :class:`OTDataset` (returned
            unchanged).
        refresh (bool): Bypass the cache.

    Returns:
        OTDataset: The dataset.

    Raises:
        ValueError: If nothing matches; the message suggests close names.
        STACError: If a needed document can't be fetched.
    """
    if isinstance(dataset, OTDataset):
        return dataset
    key = str(dataset).strip()
    if key.startswith(("http://", "https://")):
        return _parse_collection(_get_json(key, refresh), key)

    urls = _collection_urls(refresh)
    by_name = {_normalise_name(_dataset_name(url)): url for url in urls}
    url = by_name.get(_normalise_name(key))
    if url is not None:
        return _parse_collection(_get_json(url, refresh), url)

    datasets = list_datasets(refresh=refresh)
    for candidate in datasets:
        if key.lower() in (candidate.ot_id.lower(), candidate.title.lower()):
            return candidate

    needle = _normalise_name(key)
    suggestions = [
        candidate.name for candidate in datasets
        if needle in _normalise_name(candidate.name) or needle in _normalise_name(candidate.title)
    ]
    suggestions += difflib.get_close_matches(key, [candidate.name for candidate in datasets], n=5, cutoff=0.6)
    suggestions = list(dict.fromkeys(suggestions))[:10]
    hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
    raise ValueError(
        f"No OpenTopography dataset matches {key!r}.{hint} "
        f"See list_datasets() for all {len(datasets)}."
    )


def list_products(dataset: str | OTDataset, refresh: bool = False) -> list[OTProduct]:
    """
    List a dataset's product variants (DTM, DSM, intensity, ...).

    Args:
        dataset (str | OTDataset): Anything :func:`get_dataset` accepts.
        refresh (bool): Bypass the cache.

    Returns:
        list[OTProduct]: One per item, in catalog order.

    Raises:
        ValueError: If the dataset can't be found or lists no products.
        STACError: If an item document can't be fetched.
    """
    ds = get_dataset(dataset, refresh)
    if not ds.product_urls:
        raise ValueError(f"OpenTopography dataset {ds.name!r} lists no products")
    workers = max(1, min(_LIST_WORKERS, len(ds.product_urls)))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        items = list(executor.map(lambda url: _get_json(url, refresh), ds.product_urls))
    return [_parse_product(item, url, ds) for item, url in zip(items, ds.product_urls)]


def _describe_products(products: Sequence[OTProduct]) -> str:
    """
    Format products for error messages: ``"be (DTM), hh (DSM)"``.

    Args:
        products (Sequence[OTProduct]): Products to describe.

    Returns:
        str: Comma-separated ``code (kind)`` list.
    """
    return ", ".join(f"{product.code} ({product.kind})" for product in products)


def select_product(products: Sequence[OTProduct], product: str = "auto") -> OTProduct:
    """
    Choose one product from a dataset's variants.

    ``"auto"`` picks the best elevation product: bare-earth DTM (``be``,
    then ``hb``), then a general DEM, then a DSM, then bathymetry, then
    water surface. Anything else is matched case-insensitively against
    each product's code, then kind (``"dsm"``), then title.

    Args:
        products (Sequence[OTProduct]): From :func:`list_products`.
        product (str): ``"auto"``, a code, a kind or a title.

    Returns:
        OTProduct: The chosen product.

    Raises:
        ValueError: If nothing matches, or ``"auto"`` finds no elevation
            product. The message lists what is available.
    """
    if not products:
        raise ValueError("No products to choose from")
    dataset = products[0].dataset
    wanted = product.strip().lower()

    if wanted == "auto":
        elevation = [candidate for candidate in products if candidate.kind in _AUTO_KIND_RANK]
        if not elevation:
            raise ValueError(
                f"Dataset {dataset!r} has no elevation product to choose automatically; "
                f"pass product= explicitly. Available: {_describe_products(products)}"
            )
        return min(elevation, key=lambda candidate: (
            _AUTO_KIND_RANK[candidate.kind],
            _AUTO_CODE_RANK.get(candidate.code.lower(), 99),
            candidate.code.lower(),
        ))

    for attribute in ("code", "kind", "title"):
        for candidate in products:
            if str(getattr(candidate, attribute)).lower() == wanted:
                return candidate
    raise ValueError(
        f"Dataset {dataset!r} has no product {product!r}. "
        f"Available: {_describe_products(products)}"
    )
