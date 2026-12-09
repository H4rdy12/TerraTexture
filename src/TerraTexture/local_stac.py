"""
User-supplied local STAC catalogs of DEMs: validate, query and load.

For DEMs you produced yourself -- e.g. ASTER strip DEMs from MMASTER,
or any other in-house strip / tile archive -- catalogued as a *static*
STAC on disk (``catalog.json`` -> collections -> items, with relative
hrefs). Nothing is uploaded and no server is needed.

Because every user catalog names things differently, a
:class:`StacKeyMap` translates *your* keys into the ones this package
expects. Only the DEM asset key is required; everything else is
optional::

    # stac_keys.toml
    [assets]
    dem = "DEM"              # asset holding the elevation raster
    image = "V123"           # optional per-strip visual product

    [properties]
    datetime = "acquisition_datetime"
    epsg = "proj:epsg"
    required = ["mmaster:version"]   # extra keys you want enforced

    [order]
    by = "eo:cloud_cover"    # overlap priority: first valid pixel wins
    descending = false

Validation happens in two layers, both reported in one
:class:`StacValidationReport`:

1. **Is it STAC?** A built-in, offline, dependency-free structural check
   of the STAC core fields every document needs (always runs). On top of
   that, full JSON-Schema validation (core + extensions) by an optional
   engine: ``rustac`` (the Rust ``stac-rs`` validator, fastest) or
   ``stac-validator`` (Python, most readable messages). Both may fetch
   schemas from the internet on first use.
2. **Is it usable here?** Every item must carry the mapped DEM asset
   (and that file must exist), a usable bbox and the mapped/required
   properties. Mapped keys missing from *every* item get a
   "did you mean ...?" hint, which catches typos in the key map.

Public API:

- :class:`StacKeyMap` -- your-key -> expected-key translation.
- :func:`validate_local_stac` -- run both layers, return a report.
- :func:`local_stac_items` -- items intersecting an AOI / date range.
- :func:`local_stac_dem_paths`, :func:`local_stac_image_paths` -- the
  matching DEM / visual-product file paths, in overlap-priority order.
- :func:`local_stac_dem` -- fetch and merge the DEM for an AOI.
- :class:`StacValidationError` -- raised for catalogs with errors.

Dependencies:
    Reading and validating catalogs needs only the standard library.
    Loading DEMs and reprojecting non-lon/lat bounds need rasterio (the
    ``raster`` extra). Schema validation needs the ``stac`` extra
    (``stac-valid``, formerly ``stac-validator``) or the ``stac-rust``
    extra (``rustac``).

Examples:
    Check a catalog before using it::

        report = validate_local_stac("~/mmaster/catalog.json", key_map="stac_keys.toml")
        print(report.summary())

    Merge every strip touching an AOI, newest strips on top::

        dem, cellsize, transform, crs = local_stac_dem(
            "~/mmaster/catalog.json",
            bounds=(-50.3, 69.0, -49.6, 69.3),
            key_map={"assets": {"dem": "DEM"}, "order": {"by": "datetime", "descending": True}},
        )

    Feed the strips straight into the relief basemap::

        paths = local_stac_dem_paths(catalog, bounds=aoi, key_map=keys)
        plot_dem_basemap_luminosity_relief(dem_path=paths)
"""

from __future__ import annotations

import difflib
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import tomllib
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, fields
from datetime import datetime as _dt
from datetime import timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urlparse

if TYPE_CHECKING:
    from rasterio.crs import CRS

    from .sources import BBox, MosaicResult


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Schema engines accepted by validate_local_stac(engine=...).
_ENGINES = ("auto", "builtin", "rustac", "stac-validator")

# Link relations followed when walking a static catalog.
_CHILD_RELS = ("child", "item")

# File names tried, in order, when a catalog *directory* is given.
_ROOT_NAMES = ("catalog.json", "collection.json")

# Per-document timeout for the rustac CLI, in seconds.
_RUSTAC_TIMEOUT = 120

# Examples listed per issue code in StacValidationReport.summary().
_SUMMARY_EXAMPLES = 3


# ---------------------------------------------------------------------------
# Exceptions and report
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StacIssue:
    """
    One problem found in a catalog.

    Attributes:
        level (str): ``"error"`` (blocks use) or ``"warning"``.
        code (str): Stable identifier, e.g. ``"missing-dem-asset"``, so
            issues can be grouped and filtered.
        message (str): Human-readable description.
        location (str): File path or item ID the issue is about.
    """

    level: str
    code: str
    message: str
    location: str = ""


@dataclass
class StacValidationReport:
    """
    Result of :func:`validate_local_stac`.

    Attributes:
        source (str): The catalog that was checked.
        issues (list[StacIssue]): Every error and warning found.
        n_documents (int): STAC documents read (catalogs, collections,
            items).
        n_items (int): Items among them.
        engine (str): Schema engine that ran: ``"builtin"``,
            ``"rustac"`` or ``"stac-validator"``.
    """

    source: str
    issues: list[StacIssue] = field(default_factory=list)
    n_documents: int = 0
    n_items: int = 0
    engine: str = "builtin"

    @property
    def errors(self) -> list[StacIssue]:
        """list[StacIssue]: Issues that make the catalog unusable."""
        return [i for i in self.issues if i.level == "error"]

    @property
    def warnings(self) -> list[StacIssue]:
        """list[StacIssue]: Issues worth knowing about but not fatal."""
        return [i for i in self.issues if i.level == "warning"]

    @property
    def ok(self) -> bool:
        """bool: ``True`` if there are no errors (warnings allowed)."""
        return not self.errors

    def summary(self, max_examples: int = _SUMMARY_EXAMPLES) -> str:
        """
        Describe the report, grouping repeated issues by code.

        A catalog of thousands of strips with one systematic problem
        gives one line with a count, not thousands of lines.

        Args:
            max_examples (int): Locations listed per issue code.

        Returns:
            str: Multi-line summary.
        """
        status = "OK" if self.ok else "INVALID"
        lines = [
            f"{self.source}: {status} -- {self.n_documents} document(s), "
            f"{self.n_items} item(s), {len(self.errors)} error(s), "
            f"{len(self.warnings)} warning(s) [schema engine: {self.engine}]"
        ]
        grouped: dict[tuple[str, str], list[StacIssue]] = defaultdict(list)
        for issue in self.issues:
            grouped[(issue.level, issue.code)].append(issue)
        for (level, code), group in sorted(grouped.items(), key=lambda kv: (kv[0][0] != "error", kv[0][1])):
            lines.append(f"  {level.upper()} {code} (x{len(group)}): {group[0].message}")
            for issue in group[:max_examples]:
                if issue.location:
                    lines.append(f"      at {issue.location}")
            if len(group) > max_examples:
                lines.append(f"      ... and {len(group) - max_examples} more")
        return "\n".join(lines)

    def raise_for_errors(self) -> None:
        """
        Raise if the report has any errors.

        Returns:
            None

        Raises:
            StacValidationError: If :attr:`ok` is ``False``.
        """
        if not self.ok:
            raise StacValidationError(self)

    def __str__(self) -> str:
        """Return :meth:`summary`."""
        return self.summary()


class StacValidationError(ValueError):
    """
    Raised when a local catalog fails validation.

    Attributes:
        report (StacValidationReport): The full report.
    """

    def __init__(self, report: StacValidationReport) -> None:
        """
        Initialise the error from a report.

        Args:
            report (StacValidationReport): The failing report.
        """
        super().__init__(report.summary())
        self.report = report


# ---------------------------------------------------------------------------
# Key map
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StacKeyMap:
    """
    Translate a user catalog's keys into the ones this package expects.

    Every field holds the key *as named in your catalog*. Defaults follow
    common STAC conventions, so a catalog that already uses them needs no
    map at all.

    Attributes:
        dem_asset (str): Item asset holding the elevation raster.
        image_asset (str | None): Optional item asset holding a visual
            product (e.g. an MMASTER ortho image) to drape on the DEM.
        datetime (str): Property holding the acquisition time (ISO 8601).
            Falls back to ``start_datetime`` when the value is null.
        epsg (str): Property holding the EPSG code. Optional per item:
            the raster's own CRS is used when absent.
        required (tuple[str, ...]): Extra properties every item must
            have, for your own pipeline's guarantees.
        order_by (str | None): Property that sets overlap priority. Items
            are returned sorted by it, and in a merge the first valid
            pixel wins. ``None`` keeps catalog order.
        descending (bool): Sort ``order_by`` high -> low (e.g. newest
            first for ``"datetime"``).
    """

    dem_asset: str = "dem"
    image_asset: str | None = None
    datetime: str = "datetime"
    epsg: str = "proj:epsg"
    required: tuple[str, ...] = ()
    order_by: str | None = None
    descending: bool = False

    # Sectioned file layout -> flat field names.
    _SECTIONS = {
        "assets": {"dem": "dem_asset", "image": "image_asset"},
        "properties": {"datetime": "datetime", "epsg": "epsg", "required": "required"},
        "order": {"by": "order_by", "descending": "descending"},
    }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StacKeyMap:
        """
        Build a key map from a dict.

        Accepts the sectioned layout shown in the module docstring
        (``assets`` / ``properties`` / ``order``), the flat field names,
        or a mix. Unknown keys raise rather than being ignored, so a typo
        in a key map can't silently fall back to a default.

        Args:
            data (Mapping[str, Any]): The mapping.

        Returns:
            StacKeyMap: The key map.

        Raises:
            ValueError: On unknown keys or wrongly typed values.
        """
        if not isinstance(data, Mapping):
            raise ValueError(f"key map must be a mapping; got {type(data).__name__}")
        flat_names = {f.name for f in fields(cls)}
        kwargs: dict[str, Any] = {}
        unknown: list[str] = []
        for key, value in data.items():
            if key in cls._SECTIONS:
                if not isinstance(value, Mapping):
                    raise ValueError(f"key map section [{key}] must be a table/dict")
                for sub_key, sub_value in value.items():
                    target = cls._SECTIONS[key].get(sub_key)
                    if target is None:
                        unknown.append(f"{key}.{sub_key}")
                    else:
                        kwargs[target] = sub_value
            elif key in flat_names:
                kwargs[key] = value
            else:
                unknown.append(key)
        if unknown:
            allowed = sorted(
                [f"{s}.{k}" for s, keys in cls._SECTIONS.items() for k in keys] + list(flat_names)
            )
            raise ValueError(f"Unknown key map entries {unknown}; allowed: {allowed}")

        for name in ("dem_asset", "datetime", "epsg"):
            if name in kwargs and not (isinstance(kwargs[name], str) and kwargs[name]):
                raise ValueError(f"key map {name!r} must be a non-empty string; got {kwargs[name]!r}")
        for name in ("image_asset", "order_by"):
            if kwargs.get(name) is not None and not (isinstance(kwargs[name], str) and kwargs[name]):
                raise ValueError(f"key map {name!r} must be a non-empty string or null; got {kwargs[name]!r}")
        if "required" in kwargs:
            req = kwargs["required"]
            if isinstance(req, str) or not all(isinstance(r, str) for r in req):
                raise ValueError(f"key map 'required' must be a list of strings; got {req!r}")
            kwargs["required"] = tuple(req)
        if "descending" in kwargs and not isinstance(kwargs["descending"], bool):
            raise ValueError(f"key map 'descending' must be true/false; got {kwargs['descending']!r}")
        return cls(**kwargs)

    @classmethod
    def from_file(cls, path: str | os.PathLike[str]) -> StacKeyMap:
        """
        Load a key map from a ``.toml`` or ``.json`` file.

        Args:
            path (str | PathLike): The file.

        Returns:
            StacKeyMap: The key map.

        Raises:
            FileNotFoundError: If the file doesn't exist.
            ValueError: If the format is unsupported, unparseable, or the
                contents are invalid (see :meth:`from_dict`).
        """
        path = Path(path).expanduser()
        text = path.read_text(encoding="utf-8")
        suffix = path.suffix.lower()
        try:
            if suffix == ".toml":
                data = tomllib.loads(text)
            elif suffix == ".json":
                data = json.loads(text)
            else:
                raise ValueError(f"Key map {path} must be .toml or .json; got {suffix!r}")
        except (tomllib.TOMLDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Could not parse key map {path}: {exc}") from exc
        return cls.from_dict(data)

    @classmethod
    def resolve(cls, key_map: StacKeyMap | Mapping[str, Any] | str | os.PathLike[str] | None) -> StacKeyMap:
        """
        Coerce any accepted ``key_map=`` argument into a :class:`StacKeyMap`.

        Args:
            key_map: ``None`` (defaults), a :class:`StacKeyMap`, a dict,
                or a path to a ``.toml`` / ``.json`` file.

        Returns:
            StacKeyMap: The key map.

        Raises:
            TypeError: For any other type.
        """
        if key_map is None:
            return cls()
        if isinstance(key_map, StacKeyMap):
            return key_map
        if isinstance(key_map, Mapping):
            return cls.from_dict(key_map)
        if isinstance(key_map, (str, os.PathLike)):
            return cls.from_file(key_map)
        raise TypeError(f"key_map must be None, StacKeyMap, dict or a path; got {type(key_map).__name__}")


# ---------------------------------------------------------------------------
# Items
# ---------------------------------------------------------------------------

def _is_url(href: str) -> bool:
    """Return whether ``href`` has a non-file URL scheme (http, s3, ...)."""
    scheme = urlparse(href).scheme
    return len(scheme) > 1 and scheme != "file"  # len > 1 skips "C:" drive letters


def _resolve_local_href(href: str, base: Path) -> str:
    """
    Resolve an href found in the document at ``base``.

    URLs and GDAL virtual paths (``/vsi...``) pass through; ``file://``
    URLs become paths; relative paths resolve against ``base``'s folder.

    Args:
        href (str): Link or asset href.
        base (Path): Path of the document it was found in.

    Returns:
        str: Absolute path, or the unchanged URL / virtual path.
    """
    if href.startswith("/vsi") or _is_url(href):
        return href
    if href.startswith("file://"):
        return unquote(urlparse(href).path)
    return str((base.parent / Path(href).expanduser()).resolve())


@dataclass(frozen=True)
class LocalStacItem:
    """
    One item from a local catalog, read through a :class:`StacKeyMap`.

    Attributes:
        doc (dict[str, Any]): The raw STAC Item.
        path (Path): Where the item JSON lives (hrefs resolve from here).
        key_map (StacKeyMap): The key translation in use.
    """

    doc: dict[str, Any]
    path: Path
    key_map: StacKeyMap

    @property
    def id(self) -> str:
        """str: The item ID."""
        return str(self.doc.get("id", self.path.stem))

    @property
    def location(self) -> str:
        """str: ``"id (path)"``, as used in :class:`StacIssue` locations."""
        return _item_location(self.doc, self.path)

    @property
    def properties(self) -> dict[str, Any]:
        """dict[str, Any]: The item's properties (empty if missing)."""
        props = self.doc.get("properties")
        return props if isinstance(props, dict) else {}

    def asset_href(self, key: str | None) -> str | None:
        """
        Return the resolved href of an asset, or ``None`` if absent.

        Args:
            key (str | None): Asset key as named in the catalog.

        Returns:
            str | None: Absolute path / URL.
        """
        if key is None:
            return None
        asset = (self.doc.get("assets") or {}).get(key)
        href = asset.get("href") if isinstance(asset, dict) else None
        return _resolve_local_href(href, self.path) if isinstance(href, str) and href else None

    @property
    def dem_href(self) -> str | None:
        """str | None: Resolved href of the mapped DEM asset."""
        return self.asset_href(self.key_map.dem_asset)

    @property
    def image_href(self) -> str | None:
        """str | None: Resolved href of the mapped visual-product asset."""
        return self.asset_href(self.key_map.image_asset)

    @property
    def datetime(self) -> _dt | None:
        """datetime | None: Acquisition time (UTC-aware), if parseable."""
        props = self.properties
        value = props.get(self.key_map.datetime)
        if value is None:
            value = props.get("start_datetime")
        return _parse_datetime(value)

    @property
    def epsg(self) -> int | None:
        """int | None: EPSG code from the mapped property, if present."""
        value = self.properties.get(self.key_map.epsg)
        if isinstance(value, str) and value.upper().startswith("EPSG:"):
            value = value[5:]
        try:
            return int(value) if value is not None and not isinstance(value, bool) else None
        except (TypeError, ValueError):
            return None

    @property
    def bbox(self) -> tuple[float, ...] | None:
        """tuple[float, ...] | None: The item's 4- or 6-value bbox."""
        bbox = self.doc.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) in (4, 6):
            try:
                return tuple(float(v) for v in bbox)
            except (TypeError, ValueError):
                return None
        return None


def _item_location(doc: dict[str, Any], path: Path) -> str:
    """Return the issue location string for the item ``doc`` read from ``path``."""
    return f"{doc.get('id', path.stem)} ({path})"


def _parse_datetime(value: Any) -> _dt | None:
    """
    Parse an ISO 8601 timestamp or date into an aware UTC datetime.

    Args:
        value (Any): Candidate value.

    Returns:
        datetime | None: Parsed value, or ``None`` if not parseable.
    """
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = _dt.fromisoformat(value.replace("Z", "+00:00").replace("z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# Catalog walking
# ---------------------------------------------------------------------------

def _root_path(source: str | os.PathLike[str]) -> Path:
    """
    Locate the root document of a local catalog.

    Args:
        source (str | PathLike): A ``catalog.json`` / ``collection.json`` /
            item / ItemCollection file, or a directory containing a
            ``catalog.json`` or ``collection.json``.

    Returns:
        Path: The root JSON file.

    Raises:
        ValueError: If ``source`` is a URL (only local catalogs here).
        FileNotFoundError: If nothing usable exists at ``source``.
    """
    if isinstance(source, str) and _is_url(source):
        raise ValueError(
            f"{source!r} is a URL; this module reads local catalogs. For a STAC API "
            "use TerraTexture.sources.stac_search()."
        )
    path = Path(source).expanduser().resolve()
    if path.is_dir():
        for name in _ROOT_NAMES:
            if (path / name).is_file():
                return path / name
        raise FileNotFoundError(f"No {' or '.join(_ROOT_NAMES)} in directory {path}")
    if not path.is_file():
        raise FileNotFoundError(f"STAC catalog not found: {path}")
    return path


def _read_json(path: Path) -> tuple[dict[str, Any] | None, StacIssue | None]:
    """
    Read one STAC JSON document.

    Args:
        path (Path): The file.

    Returns:
        tuple: ``(doc, None)`` on success, ``(None, issue)`` on failure.
    """
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, StacIssue("error", "broken-link", "Linked document does not exist", str(path))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, StacIssue("error", "unreadable-json", f"Not readable as JSON: {exc}", str(path))
    if not isinstance(doc, dict):
        return None, StacIssue("error", "not-an-object", f"Top level is {type(doc).__name__}, not an object",
                               str(path))
    return doc, None


def _walk(root: Path) -> tuple[list[tuple[dict[str, Any], Path]], list[StacIssue]]:
    """
    Read every document reachable from ``root`` through child/item links.

    ItemCollections (GeoJSON FeatureCollections of items) are expanded
    in place. Remote links are reported, not followed. Each file is read
    once, so link cycles terminate.

    Args:
        root (Path): Root JSON file.

    Returns:
        tuple: ``(documents, issues)`` -- ``documents`` is a list of
            ``(doc, path)``; items from an ItemCollection share its path.
    """
    documents: list[tuple[dict[str, Any], Path]] = []
    issues: list[StacIssue] = []
    seen: set[Path] = set()
    stack = [root]
    while stack:
        path = stack.pop()
        if path in seen:
            continue
        seen.add(path)
        doc, issue = _read_json(path)
        if issue:
            issues.append(issue)
            continue

        if doc.get("type") == "FeatureCollection":
            for feature in doc.get("features") or []:
                if isinstance(feature, dict):
                    documents.append((feature, path))
            continue
        documents.append((doc, path))

        children = []
        for link in doc.get("links") or []:
            if not isinstance(link, dict) or link.get("rel") not in _CHILD_RELS:
                continue
            href = link.get("href")
            if not isinstance(href, str) or not href:
                issues.append(StacIssue("error", "bad-link", f"{link.get('rel')} link has no href", str(path)))
                continue
            resolved = _resolve_local_href(href, path)
            if _is_url(resolved) or resolved.startswith("/vsi"):
                issues.append(StacIssue(
                    "warning", "remote-link-skipped",
                    "Remote child/item link not followed (local catalogs only)", f"{path} -> {href}",
                ))
                continue
            children.append(Path(resolved))
        stack.extend(reversed(children))  # pop() then visits in link order
    return documents, issues


# ---------------------------------------------------------------------------
# Layer 1a: built-in structural STAC check
# ---------------------------------------------------------------------------

def _check_bbox_values(bbox: Any) -> str | None:
    """
    Return why a STAC bbox is invalid, or ``None`` if it's fine.

    Args:
        bbox (Any): Candidate bbox.

    Returns:
        str | None: Problem description.
    """
    if not isinstance(bbox, (list, tuple)) or len(bbox) not in (4, 6):
        return f"bbox must be a list of 4 or 6 numbers; got {bbox!r}"
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in bbox):
        return f"bbox values must be finite numbers; got {bbox!r}"
    half = len(bbox) // 2
    south, north = bbox[1], bbox[half + 1]
    if south > north:
        return f"bbox south ({south}) is greater than north ({north})"
    if not (-90 <= south <= 90 and -90 <= north <= 90):
        return f"bbox latitudes outside [-90, 90] (STAC bboxes are WGS84 lon/lat); got {bbox!r}"
    return None


def _structural_issues(doc: dict[str, Any], location: str) -> list[StacIssue]:
    """
    Check the STAC core fields a document of its type must have.

    A deliberately small, offline subset of the STAC 1.x JSON Schemas:
    it catches "this isn't STAC" and the gaps that break this package,
    not every schema rule (use a schema engine for that).

    Args:
        doc (dict[str, Any]): The document.
        location (str): Path / ID for issue messages.

    Returns:
        list[StacIssue]: Problems found.
    """
    issues: list[StacIssue] = []

    def err(code: str, message: str) -> None:
        issues.append(StacIssue("error", code, message, location))

    stac_type = doc.get("type")
    if stac_type not in ("Catalog", "Collection", "Feature"):
        err("not-stac", f"'type' must be Catalog, Collection or Feature (Item); got {stac_type!r}")
        return issues

    version = doc.get("stac_version")
    if not isinstance(version, str) or not version:
        err("missing-stac-version", "'stac_version' is missing")
    elif not version.startswith("1."):
        issues.append(StacIssue(
            "warning", "old-stac-version", f"stac_version {version!r}; STAC 1.x is expected", location
        ))
    if not isinstance(doc.get("id"), str) or not doc.get("id"):
        err("missing-id", "'id' must be a non-empty string")
    if not isinstance(doc.get("links"), list):
        err("missing-links", "'links' must be a list")

    if stac_type in ("Catalog", "Collection") and not isinstance(doc.get("description"), str):
        err("missing-description", f"{stac_type} needs a 'description' string")
    if stac_type == "Collection":
        if not isinstance(doc.get("license"), str):
            err("missing-license", "Collection needs a 'license' string")
        extent = doc.get("extent")
        if not (isinstance(extent, dict) and isinstance(extent.get("spatial"), dict)
                and isinstance(extent.get("temporal"), dict)):
            err("missing-extent", "Collection needs 'extent' with 'spatial' and 'temporal'")
    if stac_type != "Feature":
        return issues

    geometry = doc.get("geometry", "<missing>")
    if geometry == "<missing>":
        err("missing-geometry", "Item needs 'geometry' (GeoJSON object or null)")
    elif geometry is not None and not (isinstance(geometry, dict) and "type" in geometry):
        err("bad-geometry", "Item 'geometry' must be a GeoJSON geometry object or null")
    if geometry is not None and "bbox" not in doc:
        err("missing-bbox", "Item with a geometry needs a 'bbox'")
    elif "bbox" in doc:
        problem = _check_bbox_values(doc["bbox"])
        if problem:
            err("bad-bbox", problem)

    props = doc.get("properties")
    if not isinstance(props, dict):
        err("missing-properties", "Item needs a 'properties' object")
    elif "datetime" not in props:
        err("missing-datetime", "Item properties need 'datetime' (null only with start/end_datetime)")
    elif props["datetime"] is None:
        if not (props.get("start_datetime") and props.get("end_datetime")):
            err("missing-datetime", "'datetime' is null but start_datetime/end_datetime are missing")
    elif _parse_datetime(props["datetime"]) is None:
        err("bad-datetime", f"'datetime' is not an RFC 3339 timestamp: {props['datetime']!r}")

    assets = doc.get("assets")
    if not isinstance(assets, dict):
        err("missing-assets", "Item needs an 'assets' object")
    else:
        for key, asset in assets.items():
            if not (isinstance(asset, dict) and isinstance(asset.get("href"), str) and asset["href"]):
                err("bad-asset", f"Asset {key!r} has no 'href'")
    return issues


# ---------------------------------------------------------------------------
# Layer 1b: optional JSON-Schema engines
# ---------------------------------------------------------------------------

def _rustac_executable() -> str | None:
    """
    Find the ``rustac`` CLI shipped with the ``rustac`` Python package.

    Returns:
        str | None: Executable path, or ``None`` if not installed.
    """
    beside_python = Path(sys.executable).parent / ("rustac.exe" if os.name == "nt" else "rustac")
    if beside_python.is_file():
        return str(beside_python)
    return shutil.which("rustac")


def _has_stac_validator() -> bool:
    """Return whether the ``stac-validator`` package is importable."""
    import importlib.util

    return importlib.util.find_spec("stac_validator") is not None


def _pick_engine(engine: str) -> str:
    """
    Resolve ``engine="auto"`` and check an explicit engine is installed.

    Args:
        engine (str): One of :data:`_ENGINES`.

    Returns:
        str: The engine to run.

    Raises:
        ValueError: For an unknown engine name.
        ImportError: If an explicitly requested engine isn't installed.
    """
    if engine not in _ENGINES:
        raise ValueError(f"engine must be one of {_ENGINES}; got {engine!r}")
    if engine == "auto":
        if _rustac_executable():
            return "rustac"
        if _has_stac_validator():
            return "stac-validator"
        logger.info(
            "No STAC schema validator installed; ran the built-in checks only. "
            "Install the `stac` (stac-valid) or `stac-rust` (rustac) extra for full schema validation."
        )
        return "builtin"
    if engine == "rustac" and not _rustac_executable():
        raise ImportError("engine='rustac' needs the rustac package: install the `stac-rust` extra.")
    if engine == "stac-validator" and not _has_stac_validator():
        raise ImportError("engine='stac-validator' needs stac-valid: install the `stac` extra.")
    return engine


def _rustac_validate(path: Path) -> list[StacIssue]:
    """
    Validate one file with ``rustac validate`` (stac-rs).

    Args:
        path (Path): A STAC JSON file.

    Returns:
        list[StacIssue]: Schema errors reported for it.
    """
    exe = _rustac_executable()
    try:
        result = subprocess.run(
            [exe, "validate", str(path)], capture_output=True, text=True, timeout=_RUSTAC_TIMEOUT,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return [StacIssue("error", "schema-engine-failed", f"rustac could not run: {exc}", str(path))]
    if result.returncode == 0:
        return []
    message = (result.stderr or result.stdout).strip() or f"rustac exited with {result.returncode}"
    return [StacIssue("error", "schema-invalid", message.replace("ERROR: ", "", 1), str(path))]


def _stac_validator_validate(path: Path) -> list[StacIssue]:
    """
    Validate one file with ``stac-validator`` (core + extension schemas).

    Args:
        path (Path): A STAC JSON file.

    Returns:
        list[StacIssue]: Schema errors reported for it.
    """
    from stac_validator.stac_validator import StacValidate

    validator = StacValidate(str(path))
    try:
        if validator.run():
            return []
    except Exception as exc:  # the library raises assorted network/schema errors
        return [StacIssue("error", "schema-engine-failed", f"stac-validator failed: {exc}", str(path))]
    issues = []
    for message in validator.message or [{}]:
        if message.get("valid_stac", False):
            continue
        text = message.get("error_message") or message.get("error_type") or "schema validation failed"
        issues.append(StacIssue("error", "schema-invalid", str(text).strip(), str(path)))
    return issues


def _schema_issues(paths: Iterable[Path], engine: str) -> list[StacIssue]:
    """
    Run a JSON-Schema engine over every distinct document file.

    Args:
        paths (Iterable[Path]): Files to validate.
        engine (str): ``"rustac"`` or ``"stac-validator"``.

    Returns:
        list[StacIssue]: All schema errors, in file order.
    """
    unique = list(dict.fromkeys(paths))
    if engine == "rustac":
        # One short-lived process per file; overlap them.
        with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
            results = list(pool.map(_rustac_validate, unique))
    else:
        results = [_stac_validator_validate(p) for p in unique]
    return [issue for group in results for issue in group]


# ---------------------------------------------------------------------------
# Layer 2: does the catalog provide what this package needs?
# ---------------------------------------------------------------------------

def _contract_issues(items: Sequence[LocalStacItem], check_files: bool) -> list[StacIssue]:
    """
    Check items against the key map (the "usable here" layer).

    Args:
        items (Sequence[LocalStacItem]): Every item in the catalog.
        check_files (bool): Check that local DEM / image files exist.

    Returns:
        list[StacIssue]: Problems found, plus "did you mean" hints for
            mapped keys missing from every item.
    """
    if not items:
        return [StacIssue("error", "no-items", "Catalog contains no items")]
    key_map = items[0].key_map
    issues: list[StacIssue] = []
    seen_assets: set[str] = set()
    seen_props: set[str] = set()
    dem_hits = image_hits = 0
    prop_hits: dict[str, int] = defaultdict(int)
    tracked_props = [key_map.datetime, key_map.epsg, *key_map.required]
    if key_map.order_by:
        tracked_props.append(key_map.order_by)

    for item in items:
        where = item.location
        assets = item.doc.get("assets") if isinstance(item.doc.get("assets"), dict) else {}
        seen_assets.update(assets)
        seen_props.update(item.properties)
        for key in tracked_props:
            if item.properties.get(key) is not None:
                prop_hits[key] += 1

        dem = item.dem_href
        if dem is None:
            issues.append(StacIssue(
                "error", "missing-dem-asset",
                f"No '{key_map.dem_asset}' DEM asset (set assets.dem in the key map)", where,
            ))
        else:
            dem_hits += 1
            if check_files and not _is_url(dem) and not dem.startswith("/vsi") and not Path(dem).is_file():
                issues.append(StacIssue("error", "dem-file-missing", "DEM asset file does not exist", dem))

        if key_map.image_asset:
            image = item.image_href
            if image is None:
                issues.append(StacIssue(
                    "warning", "missing-image-asset", f"No '{key_map.image_asset}' image asset", where,
                ))
            else:
                image_hits += 1
                if check_files and not _is_url(image) and not image.startswith("/vsi") \
                        and not Path(image).is_file():
                    issues.append(StacIssue("error", "image-file-missing", "Image asset file does not exist",
                                            image))

        if item.bbox is None:
            issues.append(StacIssue(
                "error", "unusable-bbox", "Item has no usable bbox, so it can't be matched to an AOI", where,
            ))
        # The default key is already covered by the structural check.
        if item.datetime is None and key_map.datetime != "datetime":
            issues.append(StacIssue(
                "warning", "missing-datetime-property",
                f"No parseable '{key_map.datetime}' property; excluded by any datetime filter", where,
            ))
        if item.properties.get(key_map.epsg) is not None and item.epsg is None:
            issues.append(StacIssue(
                "warning", "bad-epsg", f"'{key_map.epsg}' is not an EPSG code: "
                f"{item.properties.get(key_map.epsg)!r}", where,
            ))
        for key in key_map.required:
            if key not in item.properties:
                issues.append(StacIssue("error", "missing-required-property",
                                        f"Required property '{key}' is missing", where))
        if key_map.order_by and _order_value(item) is None:
            issues.append(StacIssue(
                "warning", "missing-order-property",
                f"No '{key_map.order_by}' value; item is ranked last in overlaps", where,
            ))

    # Mapped keys that no item uses are almost always key-map typos.
    def hint(kind: str, key: str, pool: set[str]) -> None:
        by_lower = {k.lower(): k for k in sorted(pool)}  # case-insensitive: "dem" -> "DEM"
        close = [by_lower[k] for k in difflib.get_close_matches(key.lower(), list(by_lower), n=3, cutoff=0.5)]
        suggestion = f" Did you mean {close}?" if close else f" Keys present: {sorted(pool)[:15]}"
        issues.append(StacIssue("error", "key-map-unmatched",
                                f"Mapped {kind} key '{key}' appears on no item.{suggestion}"))

    if dem_hits == 0:
        hint("asset", key_map.dem_asset, seen_assets)
    if key_map.image_asset and image_hits == 0:
        hint("asset", key_map.image_asset, seen_assets)
    for key in key_map.required:
        if prop_hits[key] == 0 and key not in seen_props:
            hint("property", key, seen_props)
    if key_map.order_by and key_map.order_by != "datetime" and prop_hits[key_map.order_by] == 0:
        hint("property", key_map.order_by, seen_props)
    return issues


def _order_value(item: LocalStacItem) -> Any:
    """
    Return the value an item is ranked by, or ``None`` if it has none.

    ``"datetime"`` (or the mapped datetime key) sorts by the parsed
    acquisition time; anything else by the raw property value.

    Args:
        item (LocalStacItem): The item.

    Returns:
        Any: A sortable value, or ``None``.
    """
    key = item.key_map.order_by
    if key in ("datetime", item.key_map.datetime):
        return item.datetime
    value = item.properties.get(key)
    return value if isinstance(value, (int, float, str)) and not isinstance(value, bool) else None


# ---------------------------------------------------------------------------
# Scanning (shared by validation and queries)
# ---------------------------------------------------------------------------

def _scan(
    source: str | os.PathLike[str],
    key_map: StacKeyMap,
    check_files: bool,
) -> tuple[StacValidationReport, list[LocalStacItem], list[Path]]:
    """
    Walk a catalog and run the built-in and key-map checks.

    Args:
        source (str | PathLike): Catalog file or directory.
        key_map (StacKeyMap): Key translation.
        check_files (bool): Check that local asset files exist.

    Returns:
        tuple: ``(report, items, document_paths)``. Items with
            structural errors are still returned; the caller decides.
    """
    root = _root_path(source)
    documents, issues = _walk(root)
    items: list[LocalStacItem] = []
    for doc, path in documents:
        location = _item_location(doc, path) if doc.get("type") == "Feature" else str(path)
        issues.extend(_structural_issues(doc, location))
        if doc.get("type") == "Feature":
            items.append(LocalStacItem(doc=doc, path=path, key_map=key_map))
    issues.extend(_contract_issues(items, check_files))
    report = StacValidationReport(
        source=str(root), issues=issues, n_documents=len(documents), n_items=len(items),
    )
    return report, items, [p for _doc, p in documents]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def validate_local_stac(
    source: str | os.PathLike[str],
    key_map: StacKeyMap | Mapping[str, Any] | str | os.PathLike[str] | None = None,
    engine: str = "auto",
    check_files: bool = True,
) -> StacValidationReport:
    """
    Check that a local catalog is valid STAC and usable by this package.

    Never raises for catalog problems: they are all collected in the
    report. Call :meth:`StacValidationReport.raise_for_errors` to fail
    hard, or print :meth:`StacValidationReport.summary`.

    Args:
        source (str | PathLike): ``catalog.json``, ``collection.json``,
            an item / ItemCollection file, or a directory holding a
            ``catalog.json`` / ``collection.json``.
        key_map: How your catalog names things; see :class:`StacKeyMap`.
            A :class:`StacKeyMap`, dict, ``.toml`` / ``.json`` path, or
            ``None`` for STAC-conventional defaults.
        engine (str): JSON-Schema engine on top of the built-in checks:
            ``"auto"`` (rustac if installed, else stac-validator, else
            built-in only), ``"rustac"``, ``"stac-validator"`` or
            ``"builtin"`` (offline, no schema download).
        check_files (bool): Check that local DEM / image files exist.

    Returns:
        StacValidationReport: Every error and warning found.

    Raises:
        FileNotFoundError: If ``source`` doesn't exist.
        ValueError: If ``source`` is a URL, ``engine`` is unknown, or
            ``key_map`` is invalid.
        ImportError: If an explicitly requested engine isn't installed.
    """
    key_map = StacKeyMap.resolve(key_map)
    engine = _pick_engine(engine)
    report, _items, doc_paths = _scan(source, key_map, check_files)
    if engine != "builtin":
        report.issues.extend(_schema_issues(doc_paths, engine))
    report.engine = engine
    log = logger.warning if not report.ok else logger.info
    log("%s", report.summary())
    return report


def _datetime_range(datetime: str | None) -> tuple[_dt | None, _dt | None]:
    """
    Parse a STAC datetime filter: an instant or ``start/end`` (``..`` open).

    Args:
        datetime (str | None): The filter.

    Returns:
        tuple: ``(start, end)``; either may be ``None`` (open).

    Raises:
        ValueError: If the filter can't be parsed.
    """
    if datetime is None:
        return None, None
    parts = datetime.split("/")
    if len(parts) > 2:
        raise ValueError(f"datetime filter must be 'instant' or 'start/end'; got {datetime!r}")
    bounds = []
    for part in parts:
        if part in ("", ".."):
            bounds.append(None)
            continue
        parsed = _parse_datetime(part)
        if parsed is None:
            raise ValueError(f"Cannot parse {part!r} in datetime filter {datetime!r}")
        bounds.append(parsed)
    if len(bounds) == 1:
        return bounds[0], bounds[0]
    start, end = bounds
    if end is not None and len(parts[1]) == 10:  # bare date: include that whole day
        end = end.replace(hour=23, minute=59, second=59, microsecond=999999)
    if start and end and start > end:
        raise ValueError(f"datetime filter start is after its end: {datetime!r}")
    return start, end


def local_stac_items(
    source: str | os.PathLike[str],
    bounds: Sequence[float] | None = None,
    bbox_crs: str = "EPSG:4326",
    datetime: str | None = None,
    key_map: StacKeyMap | Mapping[str, Any] | str | os.PathLike[str] | None = None,
    on_invalid: str = "raise",
) -> list[LocalStacItem]:
    """
    Return the catalog's items intersecting an AOI and date range.

    The catalog is validated with the built-in and key-map checks first
    (fast and offline; run :func:`validate_local_stac` for full schema
    validation). Results are sorted by ``key_map.order_by`` if set.

    Args:
        source (str | PathLike): Catalog file or directory.
        bounds (Sequence[float] | None): AOI ``(min_x, min_y, max_x,
            max_y)`` in ``bbox_crs``. ``None`` matches everything.
        bbox_crs (str): CRS of ``bounds``; reprojected to lon/lat (needs
            rasterio unless already EPSG:4326).
        datetime (str | None): ``"2010-01-01/2015-12-31"``, open-ended
            ``"2018-01-01/.."``, or a single instant.
        key_map: See :func:`validate_local_stac`.
        on_invalid (str): ``"raise"`` raises :class:`StacValidationError`
            on any error; ``"skip"`` logs it and drops the offending
            items (catalog-level errors still raise).

    Returns:
        list[LocalStacItem]: Matching items, in priority order.

    Raises:
        StacValidationError: If the catalog has errors (see
            ``on_invalid``).
        ValueError: For bad ``bounds``, ``datetime`` or ``on_invalid``.
        FileNotFoundError: If ``source`` doesn't exist.
    """
    from .sources import _bbox_intersects, _reproject_bbox_to_4326, _validate_bbox

    if on_invalid not in ("raise", "skip"):
        raise ValueError(f"on_invalid must be 'raise' or 'skip'; got {on_invalid!r}")
    key_map = StacKeyMap.resolve(key_map)
    start, end = _datetime_range(datetime)
    query: BBox | None = None
    if bounds is not None:
        _validate_bbox(bounds, name="bounds")
        query = _reproject_bbox_to_4326(bounds, bbox_crs)

    report, items, _paths = _scan(source, key_map, check_files=True)
    if not report.ok:
        if on_invalid == "raise":
            report.raise_for_errors()
        bad = {issue.location for issue in report.errors}
        kept = [it for it in items if not ({it.location, it.dem_href, it.image_href} & bad)]
        catalog_level = [i for i in report.errors if i.code in ("no-items", "key-map-unmatched")]
        if catalog_level or not kept:
            report.raise_for_errors()
        logger.warning("Skipping %d invalid item(s):\n%s", len(items) - len(kept), report.summary())
        items = kept

    matched = []
    for item in items:
        if query is not None and not _bbox_intersects(item.bbox, query):
            continue
        if start or end:
            when = item.datetime
            if when is None or (start and when < start) or (end and when > end):
                continue
        matched.append(item)

    if key_map.order_by:
        ranked = [it for it in matched if _order_value(it) is not None]
        unranked = [it for it in matched if _order_value(it) is None]
        try:
            ranked.sort(key=_order_value, reverse=key_map.descending)
        except TypeError as exc:  # mixed types, e.g. str and float
            raise ValueError(f"'{key_map.order_by}' values have mixed types and can't be sorted") from exc
        matched = ranked + unranked
    logger.info("%d of %d item(s) match", len(matched), len(items))
    return matched


def local_stac_dem_paths(
    source: str | os.PathLike[str],
    bounds: Sequence[float] | None = None,
    bbox_crs: str = "EPSG:4326",
    datetime: str | None = None,
    key_map: StacKeyMap | Mapping[str, Any] | str | os.PathLike[str] | None = None,
    on_invalid: str = "raise",
) -> list[str]:
    """
    Return DEM file paths for the matching items, in priority order.

    The list goes straight into :func:`TerraTexture.io.load_dem_mosaic`
    or ``plot_dem_basemap_luminosity_relief(dem_path=...)``.

    Args:
        source: See :func:`local_stac_items`.
        bounds: See :func:`local_stac_items`.
        bbox_crs: See :func:`local_stac_items`.
        datetime: See :func:`local_stac_items`.
        key_map: See :func:`local_stac_items`.
        on_invalid: See :func:`local_stac_items`.

    Returns:
        list[str]: One path / URL per matching item.
    """
    items = local_stac_items(source, bounds, bbox_crs, datetime, key_map, on_invalid)
    return [it.dem_href for it in items if it.dem_href]


def local_stac_image_paths(
    source: str | os.PathLike[str],
    bounds: Sequence[float] | None = None,
    bbox_crs: str = "EPSG:4326",
    datetime: str | None = None,
    key_map: StacKeyMap | Mapping[str, Any] | str | os.PathLike[str] | None = None,
    on_invalid: str = "raise",
) -> list[str]:
    """
    Return the mapped visual-product paths (e.g. per-strip ortho images).

    Items without an image asset are left out.

    Args:
        source: See :func:`local_stac_items`.
        bounds: See :func:`local_stac_items`.
        bbox_crs: See :func:`local_stac_items`.
        datetime: See :func:`local_stac_items`.
        key_map: See :func:`local_stac_items`. ``assets.image`` must be set.
        on_invalid: See :func:`local_stac_items`.

    Returns:
        list[str]: Image paths, in the same priority order as the DEMs.

    Raises:
        ValueError: If the key map has no ``image_asset``.
    """
    resolved = StacKeyMap.resolve(key_map)
    if not resolved.image_asset:
        raise ValueError("key_map has no image asset; set assets.image (e.g. 'visual') to list images")
    items = local_stac_items(source, bounds, bbox_crs, datetime, resolved, on_invalid)
    return [it.image_href for it in items if it.image_href]


def local_stac_dem(
    source: str | os.PathLike[str],
    bounds: Sequence[float],
    bbox_crs: str = "EPSG:4326",
    datetime: str | None = None,
    key_map: StacKeyMap | Mapping[str, Any] | str | os.PathLike[str] | None = None,
    target_crs: str | CRS | None = None,
    on_invalid: str = "raise",
) -> MosaicResult:
    """
    Fetch and merge the DEMs from a local catalog for an AOI.

    Overlapping strips are merged "first valid pixel wins" in
    ``key_map.order_by`` order, and only each strip's AOI window is read.
    Strips in different CRSs (e.g. neighbouring UTM zones) are
    reprojected to ``target_crs``.

    Args:
        source: See :func:`local_stac_items`.
        bounds (Sequence[float]): AOI in ``bbox_crs``.
        bbox_crs (str): CRS of ``bounds``.
        datetime: See :func:`local_stac_items`.
        key_map: See :func:`local_stac_items`.
        target_crs (str | CRS | None): CRS to merge into; ``None`` keeps
            the first (highest-priority) strip's CRS.
        on_invalid: See :func:`local_stac_items`.

    Returns:
        MosaicResult: ``(dem, cellsize, transform, crs)``.

    Raises:
        ValueError: If no items intersect ``bounds`` / ``datetime``.
        StacValidationError: If the catalog has errors.
        TerraTexture.io.DEMReadError: If a strip can't be read.
    """
    from .sources import _load_tiles

    paths = local_stac_dem_paths(source, bounds, bbox_crs, datetime, key_map, on_invalid)
    where = f"local STAC {source}" + (f" for datetime {datetime}" if datetime else "")
    return _load_tiles(paths, where, bounds, bbox_crs, target_crs)
