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
- **Tiles come in six formats** (:data:`FILE_FORMATS`). Most products
  are Cloud Optimized GeoTIFFs; the rest are legacy formats: ESRI
  ArcInfo grids (``.adf``), ESRI float grids (``.flt`` + ``.hdr``),
  ERDAS Imagine (``.img``), ASCII grids (``.asc``) and ``.grd``.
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
    Only openly licensed data is available. Datasets whose license isn't
    an open one (:func:`is_open_license`) -- including the ~45 the
    catalog lists as "Not Provided" -- are left out of
    :func:`list_datasets`, and :func:`get_dataset`, :func:`list_products`
    and :func:`fetch_dem` refuse them with :class:`NotOpenDataError`.
    A few datasets the catalog leaves blank have a known open license
    from their publisher (:data:`LICENSE_OVERRIDES`, e.g. NASA's SRTM).
    Each dataset still has its own attribution and citation
    requirements (:attr:`OTDataset.license`, :attr:`OTDataset.citation`,
    :attr:`OTDataset.doi`); follow them when publishing.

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
from urllib.parse import quote, urljoin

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

# Licenses counted as open (case-insensitive regexes over the license
# string): Creative Commons BY / BY-SA / CC0, public domain, the UK and
# Canadian Open Government Licences, NASA's EOSDIS policy (no restrictions)
# and the Copernicus DEM licence (free for any use with attribution).
OPEN_LICENSE_PATTERNS = (
    r"\bCC[ -]?BY\b",
    r"\bCC0\b",
    r"creative commons",
    r"public domain",
    r"open government licen[cs]e",
    r"\bEOSDIS\b",
    r"\bCOPERNICUS\b",
)

# Datasets the catalog lists without a license, but whose publisher
# releases them openly or free to use. Used in place of the catalog's
# license string, and they count as open (see OTDataset.is_open).
_JAXA_TERMS = "JAXA AW3D30 terms of use: free, including commercial use, with credit to JAXA"
LICENSE_OVERRIDES = {
    "SRTM_GL1": "Public domain (NASA)",
    "SRTM_GL1_Ellip": "Public domain (NASA)",
    "SRTM_GL3": "Public domain (NASA)",
    "NASADEM": "Public domain (NASA)",
    "AW3D30": _JAXA_TERMS,
    "AW3D30_E": _JAXA_TERMS,
}

# The credit each publisher asks for, where it isn't just the dataset and
# licence. Copernicus requires its notice verbatim (it's the licence text).
ATTRIBUTION_OVERRIDES = {
    "SRTM_GL1": "NASA SRTM GL1, via OpenTopography",
    "SRTM_GL1_Ellip": "NASA SRTM GL1, via OpenTopography",
    "SRTM_GL3": "NASA SRTM GL3, via OpenTopography",
    "NASADEM": "NASA NASADEM, via OpenTopography",
    "AW3D30": "\u00a9JAXA ALOS World 3D 30 m (AW3D30), via OpenTopography",
    "AW3D30_E": "\u00a9JAXA ALOS World 3D 30 m (AW3D30), via OpenTopography",
    "COP30": "Copernicus GLO-30: \u00a9 DLR e.V. 2010-2014 and \u00a9 Airbus Defence and Space GmbH 2014-2018 "
             "provided under COPERNICUS by the European Union and ESA",
    "COP90": "Copernicus GLO-90: \u00a9 DLR e.V. 2010-2014 and \u00a9 Airbus Defence and Space GmbH 2014-2018 "
             "provided under COPERNICUS by the European Union and ESA",
}


class NotOpenDataError(ValueError):
    """Raised for a dataset whose license isn't open (see :func:`is_open_license`)."""


def is_open_license(license: str) -> bool:
    """
    Whether a license string is one TerraTexture treats as open.

    Args:
        license (str): A license as published, e.g. ``"CC BY 4.0"``.

    Returns:
        bool: ``True`` for the licenses in :data:`OPEN_LICENSE_PATTERNS`;
            ``False`` for anything else, including ``"Not Provided"``.
    """
    return any(re.search(pattern, license or "", re.IGNORECASE) for pattern in OPEN_LICENSE_PATTERNS)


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

# Tile file formats by extension -- every one found in the catalog.
# scripts/check_opentopography_coverage.py reports any other extension.
FILE_FORMATS: dict[str, str] = {
    ".tif": "geotiff",          # Cloud Optimized GeoTIFF (most products)
    ".tiff": "geotiff",
    ".adf": "esri-grid",        # ArcInfo binary grid: a directory of .adf files
    ".flt": "esri-float-grid",  # ESRI float grid: .flt + .hdr (+ .prj) sidecars
    ".img": "erdas-imagine",
    ".asc": "ascii-grid",
    ".grd": "grd",              # GDAL-readable .grd grids
}
_ESRI_GRID_EXT = ".adf"

# Only GeoTIFFs are self-contained. Every other format may need sidecar
# files (.hdr, .prj, .aux.xml, .ige) that the STAC items don't list, so
# GDAL must be allowed to look for them (see _gdal_env).
_SELF_CONTAINED_FORMATS = frozenset({"geotiff"})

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
        license (str): The license TerraTexture applies: the catalog's,
            or the publisher's from :data:`LICENSE_OVERRIDES` where the
            catalog has none.
        doi (str | None): Dataset DOI.
        citation (str | None): Recommended citation.
        url (str): Collection document URL.
        landing_page (str | None): OpenTopography's page for the dataset.
        product_urls (tuple[str, ...]): Item URLs, one per product variant.
        catalog_license (str | None): The license string exactly as the
            catalog publishes it (e.g. ``"Not Provided"``), kept for
            transparency when :attr:`license` comes from an override.
        providers (tuple[tuple[str, str], ...]): ``(name, roles)`` for
            every provider the catalog lists other than OpenTopography
            itself, e.g. ``("NCALM", "Collector")``.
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
    catalog_license: str | None = None
    providers: tuple[tuple[str, str], ...] = ()

    @property
    def license_status(self) -> str:
        """
        How the dataset's license was classified, for transparency.

        Returns:
            str: ``"open"`` (the catalog declares an open license),
                ``"publisher-open"`` (the catalog doesn't, but the
                publisher releases it openly; see :data:`LICENSE_OVERRIDES`),
                ``"free-to-use"`` (the publisher's own free-to-use terms,
                not an open license) or ``"blocked"`` (no open license or
                terms on record; TerraTexture won't read it).
        """
        if self.name in LICENSE_OVERRIDES:
            return "publisher-open" if is_open_license(LICENSE_OVERRIDES[self.name]) else "free-to-use"
        return "open" if is_open_license(self.license) else "blocked"

    @property
    def is_open(self) -> bool:
        """
        Whether the data may be used: an open licence (see
        :func:`is_open_license`) or a publisher's free-to-use terms recorded
        in :data:`LICENSE_OVERRIDES`.
        """
        return self.name in LICENSE_OVERRIDES or is_open_license(self.license)

    @property
    def attribution(self) -> str:
        """
        The credit line the licence asks for, e.g. for a map caption.

        Written into GeoTIFFs from ``terratexture ot fetch`` and drawn on
        maps by :func:`TerraTexture.basemap.plot_dem_basemap_luminosity_relief`.
        """
        return ATTRIBUTION_OVERRIDES.get(self.name) or f"{self.name}, via OpenTopography ({self.license})"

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
        file_format (str): Tile format: a :data:`FILE_FORMATS` value
            (``"geotiff"``, ``"esri-grid"``, ``"esri-float-grid"``,
            ``"erdas-imagine"``, ``"ascii-grid"``, ``"grd"``), ``"mixed"``
            or ``"unknown"``.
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
        license=LICENSE_OVERRIDES.get(name) or str(doc.get("license") or "unknown"),
        catalog_license=str(doc.get("license") or "unknown"),
        providers=tuple(
            (str(p.get("name")), ", ".join(str(r) for r in p.get("roles") or []))
            for p in doc.get("providers") or []
            if isinstance(p, dict) and p.get("name") and str(p.get("name")) != "OpenTopography"
        ),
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

    Some items list sidecar files with ``roles: ["data"]`` next to the
    tiles (e.g. a ``.grd`` beside a ``.flt``). Tiles always carry a
    ``bbox`` and those sidecars don't, so when an item mixes the two,
    assets without a bbox are dropped.

    Args:
        item (dict[str, Any]): STAC Item.

    Returns:
        list[dict[str, Any]]: Assets that hold raster tiles.
    """
    assets = item.get("assets") or {}
    data = [asset for asset in assets.values() if _is_data_asset(asset)]
    with_bbox = [asset for asset in data if asset.get("bbox")]
    return with_bbox if with_bbox and len(with_bbox) < len(data) else data


def _quote_url(href: str) -> str:
    """
    Percent-encode characters GDAL's HTTP layer rejects (e.g. spaces).

    Some tiles have spaces in their names (``"MUNGER MOUNTAIN.img"``).
    Existing ``%xx`` escapes are kept, so this is safe to apply twice.
    Local paths are returned unchanged.

    Args:
        href (str): URL or path.

    Returns:
        str: The encoded URL.
    """
    if not href.startswith(("http://", "https://")):
        return href
    return quote(href, safe=":/?#[]@!$&'()*+,;=%~")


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
            return _quote_url(str(asset["href"]))
    return None


def _file_format(assets: Sequence[dict[str, Any]]) -> str:
    """
    Classify a product's tiles by file extension.

    Args:
        assets (Sequence[dict[str, Any]]): Data assets.

    Returns:
        str: A :data:`FILE_FORMATS` value, ``"mixed"`` if tiles differ,
            or ``"unknown"`` (unlisted extension, or no tiles).
    """
    formats = {
        FILE_FORMATS.get(os.path.splitext(str(asset["href"]).lower())[1], "unknown")
        for asset in assets
    }
    if len(formats) == 1:
        return formats.pop()
    return "mixed" if formats and "unknown" not in formats else "unknown"


def _tile_href(href: str) -> str:
    """
    Return the path GDAL should open for the tile ``href`` belongs to.

    An ESRI grid is a directory of ``.adf`` files opened through its
    ``hdr.adf``; anything else is opened as-is. URLs are percent-encoded.

    Args:
        href (str): Asset href.

    Returns:
        str: The openable tile path.
    """
    if href.lower().endswith(_ESRI_GRID_EXT):
        href = href.rsplit("/", 1)[0] + "/hdr.adf"
    return _quote_url(href)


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


def catalog_overview(refresh: bool = False) -> list[tuple[OTDataset, list[OTProduct]]]:
    """
    Every dataset in the catalog with its products, *including* the ones
    TerraTexture blocks -- for reporting what's in and what's out, and why
    (see :attr:`OTDataset.license_status`). Nothing here reads data.

    Args:
        refresh (bool): Bypass the cache.

    Returns:
        list[tuple[OTDataset, list[OTProduct]]]: Sorted by dataset name.
    """
    urls = _collection_urls(refresh)
    with ThreadPoolExecutor(max_workers=_LIST_WORKERS) as executor:
        datasets = [d for d in executor.map(lambda url: _load_dataset(url, refresh), urls) if d is not None]

    def products(ds: OTDataset) -> list[OTProduct]:
        return [_parse_product(_get_json(url, refresh), url, ds) for url in ds.product_urls]

    with ThreadPoolExecutor(max_workers=_LIST_WORKERS) as executor:
        listed = list(executor.map(products, datasets))
    return sorted(zip(datasets, listed), key=lambda pair: pair[0].name.lower())


def list_datasets(
    aoi: Sequence[float] | None = None,
    aoi_crs: str = "EPSG:4326",
    refresh: bool = False,
) -> list[OTDataset]:
    """
    List openly licensed OpenTopography datasets, optionally only those
    covering an AOI. Datasets without an open license are left out (see
    :func:`is_open_license`).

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

    datasets = [dataset for dataset in loaded if dataset is not None and dataset.is_open]
    if aoi_4326 is not None:
        datasets = [dataset for dataset in datasets if _bbox_intersects(dataset.bbox, aoi_4326)]
    return sorted(datasets, key=lambda dataset: dataset.name.lower())


def get_dataset(dataset: str | OTDataset, refresh: bool = False) -> OTDataset:
    """
    Look up one openly licensed dataset by name, OpenTopography id, title or URL.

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
        NotOpenDataError: If the dataset's license isn't open.
        ValueError: If nothing matches; the message suggests close names.
        STACError: If a needed document can't be fetched.
    """
    found = _find_dataset(dataset, refresh)
    if not found.is_open:
        raise NotOpenDataError(
            f"OpenTopography dataset {found.name!r} is not openly licensed (license: {found.license!r}), "
            "so TerraTexture won't read it. See list_datasets() for the open ones."
        )
    return found


def _find_dataset(dataset: str | OTDataset, refresh: bool) -> OTDataset:
    """Resolve :func:`get_dataset`'s argument to a dataset, open or not."""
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


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------

# Refuse windowed reads larger than this many pixels by default
# (400 MB of float32) -- a whole-world AOI on a 30 m product is ~10^12.
DEFAULT_MAX_PIXELS = 100_000_000

# Float rasters here mark nodata with float32's most negative value, and
# a VRT's declared nodata can differ from its tiles' in the last digits
# (-3.4028235e+38 vs -3.40282346638529e+38), so exact-equality masking
# misses them. Anything this large in magnitude is not an elevation.
_SENTINEL_ABS = 1e30

# Metres per degree of longitude at the equator (WGS84, rounded).
_METRES_PER_DEGREE = 111_320.0

# GDAL settings for reading OpenTopography's public HTTPS bucket: merge
# range requests, retry transient failures, and give up on *stalled*
# transfers (< 1 KB/s for 60 s) instead of hanging -- a full-catalog run
# saw single reads of a 20+ GB ESRI grid hang for 1-2.5 hours on a flaky
# connection. Slow-but-moving transfers are never cut off. Directory
# listing is set per format by _gdal_env().
_GDAL_ENV = {
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_HTTP_MAX_RETRY": "3",
    "GDAL_HTTP_RETRY_DELAY": "1",
    "GDAL_HTTP_CONNECTTIMEOUT": "30",
    "GDAL_HTTP_LOW_SPEED_TIME": "60",
    "GDAL_HTTP_LOW_SPEED_LIMIT": "1024",
}


def _gdal_env(file_format: str) -> dict[str, str]:
    """
    Return GDAL options for reading tiles of ``file_format``.

    Directory listing is always off (items hold up to ~26k tiles in one
    S3 "directory"). For GeoTIFFs, GDAL is also told there are no sibling
    files at all (``EMPTY_DIR``), saving a request per sidecar probe. Other
    formats keep their header or projection in sidecars the STAC items
    don't list (``.flt`` needs its ``.hdr``), so GDAL must probe for them
    by name (``TRUE``).

    Args:
        file_format (str): :attr:`OTProduct.file_format`.

    Returns:
        dict[str, str]: GDAL config options.
    """
    readdir = "EMPTY_DIR" if file_format in _SELF_CONTAINED_FORMATS else "TRUE"
    return {**_GDAL_ENV, "GDAL_DISABLE_READDIR_ON_OPEN": readdir}


@dataclass
class OTDem:
    """
    A DEM read from OpenTopography, with the metadata needed to use it.

    Unpacks like the other loaders, so it drops into existing code::

        dem, cellsize, transform, crs = fetch_dem(...)

    Attributes:
        dem (np.ndarray): 2-D ``float32`` values, nodata as ``NaN``, in
            :attr:`vertical_units` (never converted).
        cellsize (float): Pixel width in :attr:`horizontal_units`.
        transform (Affine): Affine transform of :attr:`dem`.
        crs (CRS): CRS of :attr:`dem`.
        horizontal_units (str): ``"metre"``, ``"US survey foot"``,
            ``"foot"``, ``"degree"`` or whatever the CRS declares.
        vertical_units (str): Units of the values in :attr:`dem`.
        vertical_units_inferred (bool): ``True`` when the raster doesn't
            declare its vertical units (true of every product checked so
            far) and :attr:`vertical_units` is a best guess: the
            horizontal unit for projected CRSs, metres for lon/lat.
        cellsize_m (float | None): Pixel width in metres (east-west, at
            the AOI's centre latitude for lon/lat data). Use this, not
            :attr:`cellsize`, for slope / curvature on lon/lat products.
        dataset (OTDataset): Where the data came from -- see its
            ``license``, ``citation`` and ``doi``.
        product (OTProduct): Which variant was read.
        read_method (str): ``"vrt"`` (windowed read of the product VRT),
            ``"tiles"`` (VRT failed; tiles merged instead) or
            ``"esri-grid"`` (grids merged one by one).
    """

    dem: Any
    cellsize: float
    transform: Any
    crs: Any
    horizontal_units: str
    vertical_units: str
    vertical_units_inferred: bool
    cellsize_m: float | None
    dataset: OTDataset
    product: OTProduct
    read_method: str

    def __iter__(self) -> Any:
        """
        Iterate as ``(dem, cellsize, transform, crs)``.

        Returns:
            Iterator: Over the four values the other loaders return.
        """
        return iter((self.dem, self.cellsize, self.transform, self.crs))


def _intersecting_tiles(item: dict[str, Any], aoi: BBox) -> list[str]:
    """
    Return openable paths of the item's tiles that touch ``aoi``.

    Tiles without a bbox can't be ruled out and are kept.

    Args:
        item (dict[str, Any]): STAC Item.
        aoi (BBox): Lon/lat box.

    Returns:
        list[str]: Tile paths (``hdr.adf`` for ESRI grids), deduplicated,
            in catalog order.
    """
    tiles: dict[str, None] = {}
    for asset in _data_assets(item):
        path = _tile_href(str(asset["href"]))
        if path in tiles:
            continue
        bbox = asset.get("bbox")
        try:
            hit = bbox is None or _bbox_intersects(bbox, aoi)
        except (TypeError, ValueError):
            hit = True
        if hit:
            tiles[path] = None
    return list(tiles)


def _read_vrt(
    url: str,
    bounds: Sequence[float],
    bounds_crs: str,
    target_crs: Any,
    max_pixels: int | None,
    gdal_env: dict[str, str] | None = None,
) -> tuple[Any, Any, Any, float | None, str | None]:
    """
    Read the AOI window from a product's VRT mosaic.

    One code path whether the AOI touches one tile or thousands: GDAL
    resolves the VRT's sources and fetches only the blocks it needs.

    Args:
        url (str): VRT URL (or local path).
        bounds (Sequence[float]): AOI in ``bounds_crs``.
        bounds_crs (str): CRS of ``bounds``.
        target_crs (Any): Reproject to this CRS first, or ``None``.
        max_pixels (int | None): Refuse windows larger than this.
        gdal_env (dict[str, str] | None): GDAL options (default: those
            for GeoTIFF).

    Returns:
        tuple: ``(data, transform, crs, nodata, band_unit)``.

    Raises:
        ValueError: If the window is empty or exceeds ``max_pixels``.
        DEMReadError: If GDAL can't open or read the VRT.
    """
    import math
    from contextlib import ExitStack

    import rasterio
    from rasterio.crs import CRS
    from rasterio.enums import Resampling
    from rasterio.errors import CRSError, RasterioError
    from rasterio.vrt import WarpedVRT
    from rasterio.warp import transform_bounds
    from rasterio.windows import Window, from_bounds

    from .io import DEMReadError

    try:
        with rasterio.Env(**(gdal_env or _gdal_env("geotiff"))), ExitStack() as stack:
            src = stack.enter_context(rasterio.open(url))
            if src.crs is None:
                raise DEMReadError(f"{url} has no CRS")
            dataset = src
            if target_crs is not None and CRS.from_user_input(target_crs) != src.crs:
                dataset = stack.enter_context(
                    WarpedVRT(src, crs=target_crs, resampling=Resampling.bilinear)
                )

            left, bottom, right, top = transform_bounds(bounds_crs, dataset.crs, *bounds, densify_pts=21)
            window = from_bounds(left, bottom, right, top, transform=dataset.transform)
            col0 = max(0, math.floor(window.col_off))
            row0 = max(0, math.floor(window.row_off))
            col1 = min(dataset.width, math.ceil(window.col_off + window.width))
            row1 = min(dataset.height, math.ceil(window.row_off + window.height))
            if col1 <= col0 or row1 <= row0:
                raise ValueError(f"bounds {tuple(bounds)} do not overlap {url}")

            pixels = (col1 - col0) * (row1 - row0)
            if max_pixels is not None and pixels > max_pixels:
                raise ValueError(
                    f"The AOI is {row1 - row0:,} x {col1 - col0:,} = {pixels:,} pixels at native "
                    f"resolution, more than max_pixels={max_pixels:,}. Use a smaller AOI or "
                    "raise max_pixels."
                )
            window = Window(col0, row0, col1 - col0, row1 - row0)
            data = dataset.read(1, window=window)
            band_unit = src.units[0] if src.units else None
            return data, dataset.window_transform(window), dataset.crs, dataset.nodata, band_unit
    except (RasterioError, CRSError) as exc:
        raise DEMReadError(f"Could not read {url}: {exc}") from exc


def _mask_invalid(dem: Any, nodata: float | None) -> Any:
    """
    Return ``dem`` as ``float32`` with nodata and sentinels set to NaN.

    Args:
        dem (np.ndarray): Raw values.
        nodata (float | None): Declared nodata value.

    Returns:
        np.ndarray: Cleaned ``float32`` copy.
    """
    import numpy as np

    out = np.array(dem, dtype=np.float32, copy=True)
    with np.errstate(invalid="ignore"):
        bad = ~np.isfinite(out) | (np.abs(out) >= _SENTINEL_ABS)
        if nodata is not None and np.isfinite(nodata):
            bad |= np.isclose(out, np.float32(nodata), rtol=1e-6, atol=0.0)
    out[bad] = np.nan
    return out


def _normalise_unit(name: str) -> str:
    """
    Map GDAL/PROJ unit spellings onto a few canonical names.

    Args:
        name (str): e.g. ``"Foot_US"``, ``"US survey foot"``, ``"metre"``.

    Returns:
        str: ``"metre"``, ``"US survey foot"``, ``"foot"``, ``"degree"``,
            or ``name`` unchanged if unrecognised.
    """
    words = name.lower().replace("_", " ").split()
    if "survey" in words or "us" in words:
        return "US survey foot"
    if any(word.startswith(("foot", "feet", "ft")) for word in words):
        return "foot"
    if any(word.startswith(("metre", "meter")) for word in words) or words == ["m"]:
        return "metre"
    if any(word.startswith("deg") for word in words):
        return "degree"
    return name


def _horizontal_units(crs: Any, latitude: float) -> tuple[str, float | None]:
    """
    Return the CRS's linear unit and metres per unit.

    Args:
        crs (Any): A rasterio CRS, a CRS string, or ``None``.
        latitude (float): Latitude for converting degrees to metres.

    Returns:
        tuple[str, float | None]: ``(unit, metres_per_unit)``; the factor
            is ``None`` when unknown.
    """
    import math

    from rasterio.crs import CRS
    from rasterio.errors import CRSError

    if crs is None:
        return "unknown", None
    crs = CRS.from_user_input(crs)
    if crs.is_geographic:
        return "degree", _METRES_PER_DEGREE * math.cos(math.radians(latitude))
    try:
        name, factor = crs.linear_units_factor
        return _normalise_unit(name), float(factor)
    except CRSError:
        return _normalise_unit(crs.linear_units or "unknown"), None


def _vertical_units(band_unit: str | None, horizontal: str) -> tuple[str, bool]:
    """
    Return ``(vertical_units, inferred)`` for a raster.

    Args:
        band_unit (str | None): The band's declared unit, if any.
        horizontal (str): Normalised horizontal unit.

    Returns:
        tuple[str, bool]: The declared unit (``inferred=False``), else
            the horizontal unit for projected data or metres for lon/lat
            (``inferred=True``).
    """
    if band_unit:
        return _normalise_unit(band_unit), False
    if horizontal in ("degree", "unknown"):
        return "metre", True
    return horizontal, True


def fetch_dem(
    dataset: str | OTDataset,
    bounds: Sequence[float],
    product: str = "auto",
    bounds_crs: str = "EPSG:4326",
    target_crs: Any = None,
    max_pixels: int | None = DEFAULT_MAX_PIXELS,
    refresh: bool = False,
) -> OTDem:
    """
    Read an AOI from any OpenTopography dataset and product variant.

    Steps::

        dataset -> product ("auto" = best elevation product)
          -> AOI inside the dataset extent and the product's footprint?
          -> intersecting tiles (each tile's lon/lat bbox)
          -> GeoTIFF:   windowed read of the product VRT
                        (falls back to merging the tiles if the VRT fails)
             ESRI grid: open each grid's hdr.adf and merge
          -> nodata / float sentinels -> NaN, units declared

    ESRI-grid products are read correctly but slowly (tens of seconds
    even for small AOIs): the format isn't cloud-optimised, and the
    published VRTs for these products reference their grids through a
    ``*.adf`` wildcard that GDAL can't expand over HTTP. The other legacy
    formats (``.flt``, ``.img``, ``.asc``, ``.grd``) go through the VRT
    like GeoTIFFs, with GDAL allowed to find their sidecar files; tile
    names GDAL can't resolve inside a VRT (spaces) fall back to merging
    the percent-encoded tile URLs.

    Args:
        dataset (str | OTDataset): Anything :func:`get_dataset` accepts.
        bounds (Sequence[float]): ``(min_x, min_y, max_x, max_y)`` in
            ``bounds_crs``.
        product (str): ``"auto"``, or a code / kind / title for
            :func:`select_product` (see :func:`list_products`). Non-
            elevation products (intensity, imagery) can be read too.
        bounds_crs (str): CRS of ``bounds``.
        target_crs (Any): Reproject to this CRS; ``None`` keeps the
            product's native CRS.
        max_pixels (int | None): Refuse AOIs larger than this many pixels
            at native resolution (checked on the VRT path, before
            reading). ``None`` disables the check.
        refresh (bool): Bypass the catalog cache.

    Returns:
        OTDem: Data plus units, provenance and read method.

    Raises:
        ValueError: If arguments are invalid, the dataset or product
            can't be found, the AOI is outside the dataset extent or the
            product's footprint, no tile intersects it, or it exceeds
            ``max_pixels``.
        STACError: If a catalog request fails.
        TerraTexture.io.DEMReadError: If the rasters can't be read.
    """
    from .io import DEMReadError, load_dem_mosaic

    box = _validate_bbox(bounds, name="bounds")
    _sources._validate_positive("max_pixels", max_pixels)
    aoi = _validate_bbox(_reproject_bbox_to_4326(box, bounds_crs), name="bounds (in EPSG:4326)")

    ds = get_dataset(dataset, refresh)
    logger.info("%s is used under %s; credit: %s", ds.name, ds.license, ds.attribution)
    if not _bbox_intersects(ds.bbox, aoi):
        raise ValueError(
            f"bounds {aoi} (lon/lat) are outside dataset {ds.name!r}, which covers {ds.bbox}. "
            "list_datasets(aoi=...) shows what covers an area."
        )
    chosen = select_product(list_products(ds, refresh), product)
    if not chosen.intersects(aoi):
        raise ValueError(
            f"bounds {aoi} (lon/lat) are inside the extent of {ds.name} but outside the surveyed "
            f"footprint of {ds.name}/{chosen.code}. Check OTProduct.footprint for coverage."
        )
    if not chosen.is_elevation:
        logger.warning(
            "%s/%s is not an elevation product (kind: %s); its values are not heights.",
            ds.name, chosen.code, chosen.kind,
        )

    item = _get_json(chosen.url, refresh)
    tiles = _intersecting_tiles(item, aoi)
    if not tiles:
        bboxes = [asset["bbox"] for asset in _data_assets(item) if asset.get("bbox")]
        if bboxes and not any(chosen.intersects(bbox) for bbox in bboxes):
            # Seen on NV10_Matsubara: tile bboxes (and the rasters' own
            # georeferencing) are one UTM zone away from the footprint.
            raise ValueError(
                f"OpenTopography's metadata for {ds.name}/{chosen.code} is inconsistent: none of its "
                "tiles' bboxes overlap the product's own footprint, so the rasters' georeferencing "
                f"can't be trusted. Report it to OpenTopography ({ds.landing_page or ds.url})."
            )
        raise ValueError(f"No tiles of {ds.name}/{chosen.code} intersect bounds {aoi} (lon/lat).")

    nodata: float | None = None
    band_unit: str | None = None
    gdal_env = _gdal_env(chosen.file_format)
    if chosen.file_format == "esri-grid":
        logger.warning(
            "%s/%s is stored as ESRI grids, which are slow to read remotely; "
            "loading %d grid(s) may take a minute or more.", ds.name, chosen.code, len(tiles),
        )
        dem, _, transform, crs = load_dem_mosaic(
            tiles, target_crs=target_crs, bounds=box, bounds_crs=bounds_crs, prefer_s3=False,
            gdal_env=gdal_env,
        )
        method = "esri-grid"
    else:
        try:
            if chosen.vrt_url is None:
                raise DEMReadError(f"{ds.name}/{chosen.code} publishes no VRT")
            dem, transform, crs, nodata, band_unit = _read_vrt(
                chosen.vrt_url, box, bounds_crs, target_crs, max_pixels, gdal_env,
            )
            method = "vrt"
        except DEMReadError as exc:
            logger.warning("Falling back to merging %d tile(s) directly: %s", len(tiles), exc)
            dem, _, transform, crs = load_dem_mosaic(
                tiles, target_crs=target_crs, bounds=box, bounds_crs=bounds_crs, prefer_s3=False,
                gdal_env=gdal_env,
            )
            method = "tiles"

    import numpy as np

    dem = _mask_invalid(dem, nodata)
    if np.isnan(dem).all():
        logger.warning(
            "No valid values for %s/%s in bounds %s; the AOI may fall in a data gap.",
            ds.name, chosen.code, aoi,
        )

    cellsize = abs(float(transform.a))
    horizontal, metres_per_unit = _horizontal_units(crs, (aoi[1] + aoi[3]) / 2)
    vertical, inferred = _vertical_units(band_unit, horizontal)
    if inferred and vertical != "metre":
        logger.warning(
            "%s/%s doesn't declare vertical units; assuming %s to match its CRS. "
            "Check the dataset's metadata (%s).",
            ds.name, chosen.code, vertical, ds.landing_page or ds.url,
        )
    return OTDem(
        dem=dem,
        cellsize=cellsize,
        transform=transform,
        crs=crs,
        horizontal_units=horizontal,
        vertical_units=vertical,
        vertical_units_inferred=inferred,
        cellsize_m=cellsize * metres_per_unit if metres_per_unit else None,
        dataset=ds,
        product=chosen,
        read_method=method,
    )
