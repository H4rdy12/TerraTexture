"""
Check that TerraTexture.opentopography covers OpenTopography's whole catalog.

Run it to answer "does our module handle every dataset and product
variant OpenTopography publishes -- including ones added since we last
looked?" It talks to the live catalog, so it is a script (and a scheduled
workflow, .github/workflows/opentopography-coverage.yml), not a unit test.

Two passes:

1. **Structure** (always; ~1 minute, metadata only). Every collection and
   every item is fetched and checked against the assumptions the module
   is built on. Anything new is reported:

   - error   -- the module can't handle it: collection/item won't load or
               parse, unknown file format, no data tiles, product kind
               unknown (auto-selection and is_elevation can't work).
   - warning -- handled, but worth a look: a product code not in
               PRODUCT_CODES (classified from its title instead), GeoTIFF
               product without a VRT (falls back to tile merging), tiles
               without bboxes, no footprint geometry.
   - info    -- schema drift: new top-level keys, link relations or asset
               roles that may carry something worth using.

2. **Reads** (``--read sample`` or ``--read all``). For each chosen
   product, an AOI is placed on a tile *inside the surveyed footprint*
   and read with :func:`fetch_dem`. Outcomes:

   - pass    -- valid values returned.
   - empty   -- every candidate AOI came back all-NaN (a data gap, or a
               read problem; strict mode fails on it).
   - suspect -- values returned but implausible: all identical (the
               "silent zeros" failure mode), or heights outside
               -12 km .. +9 km.
   - fail    -- an exception.
   - known-defect -- dataset listed in KNOWN_DEFECTS (broken source data,
               verified by hand); reported, not counted as a failure.

   ``new`` reads only products missing from ``--manifest`` or whose
   tiles/VRT/footprint changed since they last passed -- usually none, so
   this is what the weekly workflow runs. The manifest records each
   passing product's fingerprint; failures aren't recorded, so they're
   retried (and fail the run) until fixed.

   ``sample`` reads a stratified sample (every format x kind combination,
   ``--sample-size`` each, fixed seed) -- minutes. ``all`` reads every
   product -- GeoTIFF products take seconds each, ESRI-grid products up
   to a minute, so budget an hour or two with ``--workers 8``.

Exit status is 1 if there is any structure error or read fail/suspect
(and, with ``--strict``, any warning or empty read), else 0.

Examples:
    Structure only::

        uv run python scripts/check_opentopography_coverage.py

    Stratified read sample, with reports::

        uv run python scripts/check_opentopography_coverage.py --read sample \\
            --report-json coverage.json --report-md coverage.md

    Weekly incremental check (only new or changed products)::

        uv run python scripts/check_opentopography_coverage.py --read new \\
            --manifest scripts/opentopography_manifest.json

    Every product of two datasets::

        uv run python scripts/check_opentopography_coverage.py --read all \\
            --datasets SRTM_GL1 SONOMA_LIDAR
"""

from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import json
import logging
import random
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from TerraTexture import opentopography as ot

# What the module was built against (verified Dec 2026). Anything else
# turns up as "info" schema drift.
KNOWN_COLLECTION_KEYS = {
    "description", "extent", "id", "license", "links", "providers",
    "sci:citation", "sci:doi", "stac_version", "type", "title", "stac_extensions",
}
KNOWN_ITEM_KEYS = {
    "assets", "bbox", "collection", "geometry", "id", "links", "properties",
    "stac_extensions", "stac_version", "type",
}
KNOWN_COLLECTION_RELS = {"root", "parent", "about", "license", "item", "self"}
KNOWN_ASSET_ROLES = {"data", "metadata"}

# Plausible elevations in metres (Mariana Trench .. Everest, with margin).
PLAUSIBLE_METRES = (-12_000.0, 9_000.0)
_METRES_PER = {"metre": 1.0, "US survey foot": 1200 / 3937, "foot": 0.3048}

SEVERITIES = ("error", "known-defect", "warning", "info")

# Problems in OpenTopography's own data that no reader can fix, verified
# by hand. They are reported as "known-defect" (not "error") so the weekly
# run stays green for things we can't act on -- but stays loud if one of
# them changes or a new one appears. Re-check them now and then; delete an
# entry once OpenTopography fixes it.
KNOWN_DEFECTS: dict[str, str] = {
    "NV10_Matsubara": (
        "Rasters (.prj) and tile bboxes say UTM zone 12 (-112.8 lon, Utah) but the footprint, "
        "dataset name and values (~1206 m playa) put the survey in UTM zone 11 (-118.8 lon, "
        "Black Rock Desert, NV). Georeferencing is wrong in the source data. Checked 2026-12."
    ),
}


@dataclass
class Issue:
    """One structural finding."""

    severity: str
    check: str
    dataset: str
    product: str | None
    detail: str


@dataclass
class ProductInfo:
    """What the structure pass learned about one product."""

    @property
    def key(self) -> str:
        """Manifest key, e.g. ``"SONOMA_LIDAR/be"``."""
        return f"{self.dataset}/{self.code}"

    dataset: str
    code: str
    title: str
    kind: str
    file_format: str
    n_tiles: int
    has_vrt: bool
    has_footprint: bool
    fingerprint: str = ""
    product: Any = field(repr=False, default=None)
    tile_bboxes: list[list[float]] = field(repr=False, default_factory=list)


@dataclass
class ReadResult:
    """Outcome of reading one product."""

    dataset: str
    code: str
    kind: str
    file_format: str
    status: str
    detail: str = ""
    seconds: float = 0.0
    aoi: list[float] | None = None
    shape: list[int] | None = None
    value_range: list[float] | None = None
    read_method: str | None = None
    horizontal_units: str | None = None
    vertical_units: str | None = None


# ---------------------------------------------------------------------------
# Pass 1: structure
# ---------------------------------------------------------------------------

def fingerprint(item: dict[str, Any]) -> str:
    """
    Hash everything about an item that affects reading it.

    Tiles (href, bbox, roles, type), the VRT and the footprint. A product
    whose fingerprint matches the manifest was read successfully in that
    exact state and doesn't need reading again.

    Args:
        item (dict[str, Any]): STAC Item.

    Returns:
        str: 16 hex characters.
    """
    assets = sorted(
        (str(a.get("href")), a.get("bbox"), a.get("roles"), a.get("type"))
        for a in (item.get("assets") or {}).values() if isinstance(a, dict)
    )
    blob = json.dumps({"assets": assets, "geometry": item.get("geometry")}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def check_structure(
    collection_urls: list[str], refresh: bool, workers: int,
) -> tuple[list[ProductInfo], list[Issue], collections.Counter]:
    """
    Fetch and check every collection and item.

    Args:
        collection_urls (list[str]): Collections to check.
        refresh (bool): Bypass the catalog cache.
        workers (int): Concurrent fetches.

    Returns:
        tuple: ``(products, issues, stats)``.
    """
    issues: list[Issue] = []
    products: list[ProductInfo] = []
    stats: collections.Counter = collections.Counter()

    def one(url: str) -> tuple[list[ProductInfo], list[Issue]]:
        found: list[ProductInfo] = []
        problems: list[Issue] = []
        name = ot._dataset_name(url)

        def add(severity: str, check: str, detail: str, product: str | None = None) -> None:
            if severity == "error" and name in KNOWN_DEFECTS:
                severity, detail = "known-defect", f"{detail} -- {KNOWN_DEFECTS[name]}"
            problems.append(Issue(severity, check, name, product, detail))

        try:
            doc = ot._get_json(url, refresh)
            dataset = ot._parse_collection(doc, url)
        except Exception as exc:  # report everything; this is a survey
            add("error", "collection-load", f"{type(exc).__name__}: {exc}")
            return found, problems

        for key in sorted(set(doc) - KNOWN_COLLECTION_KEYS):
            add("info", "new-collection-key", key)
        rels = {link.get("rel") for link in doc.get("links") or [] if isinstance(link, dict)}
        for rel in sorted(rels - KNOWN_COLLECTION_RELS, key=str):
            add("info", "new-link-rel", str(rel))
        if not dataset.product_urls:
            add("error", "no-products", "collection has no 'item' links")

        for item_url in dataset.product_urls:
            try:
                item = ot._get_json(item_url, refresh)
                product = ot._parse_product(item, item_url, dataset)
            except Exception as exc:
                add("error", "item-load", f"{item_url}: {type(exc).__name__}: {exc}")
                continue
            code = product.code

            for key in sorted(set(item) - KNOWN_ITEM_KEYS):
                add("info", "new-item-key", key, code)
            roles = {
                role for asset in (item.get("assets") or {}).values() if isinstance(asset, dict)
                for role in asset.get("roles") or []
            }
            for role in sorted(roles - KNOWN_ASSET_ROLES):
                add("info", "new-asset-role", role, code)

            data = ot._data_assets(item)
            if not data:
                add("error", "no-tiles", "item has no data assets", code)
            if product.file_format in ("unknown", "mixed") and data:
                extensions = sorted({str(a["href"]).rsplit(".", 1)[-1].lower() for a in data})
                add("error", "unknown-format", f"tile extensions {extensions}", code)
            if product.kind == "unknown":
                add("error", "unknown-kind", f"can't classify {code!r} titled {product.title!r}", code)
            elif code.lower() not in ot.PRODUCT_CODES and code != dataset.name:
                add("warning", "new-product-code",
                    f"{code!r} not in PRODUCT_CODES; classified as {product.kind!r} from title {product.title!r}",
                    code)
            if product.file_format == "geotiff" and not product.vrt_url:
                add("warning", "no-vrt", "GeoTIFF product without a VRT; reads fall back to tile merging", code)
            listed = [a for a in (item.get("assets") or {}).values() if ot._is_data_asset(a)]
            if len(listed) > len(data):
                add("info", "sidecars-ignored",
                    f"{len(listed) - len(data)} data-role asset(s) without bbox treated as sidecars", code)
            missing_bbox = sum(1 for a in data if not a.get("bbox"))
            if missing_bbox:
                add("warning", "tiles-without-bbox", f"{missing_bbox} of {len(data)} tiles", code)
            if product.footprint is None:
                add("warning", "no-footprint", "item has no Polygon/MultiPolygon geometry", code)
            elif data and not any(a.get("bbox") and product.intersects(a["bbox"]) for a in data):
                # fetch_dem would refuse every AOI that has data.
                add("error", "footprint-misses-tiles", "no tile bbox intersects the footprint", code)

            found.append(ProductInfo(
                dataset=dataset.name, code=code, title=product.title, kind=product.kind,
                file_format=product.file_format, n_tiles=product.n_tiles,
                has_vrt=bool(product.vrt_url), has_footprint=product.footprint is not None,
                fingerprint=fingerprint(item), product=product,
                tile_bboxes=[a["bbox"] for a in data if a.get("bbox")],
            ))
        return found, problems

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for found, problems in pool.map(one, collection_urls):
            products.extend(found)
            issues.extend(problems)

    stats["collections"] = len(collection_urls)
    stats["products"] = len(products)
    for info in products:
        stats[f"format:{info.file_format}"] += 1
        stats[f"kind:{info.kind}"] += 1
    return products, issues, stats


# ---------------------------------------------------------------------------
# Pass 2: reads
# ---------------------------------------------------------------------------

def _inside_footprint(product: Any, x: float, y: float) -> bool:
    """
    Whether a point lies on the product's footprint (or bbox, if none).

    Args:
        product (Any): An OTProduct.
        x (float): Longitude.
        y (float): Latitude.

    Returns:
        bool: ``True`` if a tiny box around the point intersects it.
    """
    eps = 1e-7
    return product.intersects((x - eps, y - eps, x + eps, y + eps))


def candidate_aois(info: ProductInfo, limit: int = 5) -> list[tuple[float, float, float, float]]:
    """
    Pick small AOIs centred on points inside the product's surveyed footprint.

    Tiles are sampled evenly through the item (not just the first few).
    Within each tile a 5 x 5 grid of points is tried, and the first one on
    the footprint becomes an AOI centre -- so shrinking the AOI (for very
    high-resolution products) keeps it on the survey. Thin or irregular
    footprints (river corridors, flight lines) rarely contain a tile's
    exact centre, hence the grid. Up to two tile-based AOIs are followed
    by points taken from the footprint itself (vertices pulled 20%
    towards the polygon's mean), which reach sparse surveys whose tiles
    are mostly empty. If nothing else works, a 15 x 15 grid over the
    product bbox is tried.

    Args:
        info (ProductInfo): Product from the structure pass.
        limit (int): Maximum number of AOIs.

    Returns:
        list: Lon/lat boxes, best first (may be empty).
    """
    def box_around(x: float, y: float, w: float, s: float, e: float, n: float) -> tuple[float, ...]:
        half = min(max(0.0025, 0.01 * (e - w)), (e - w) / 2, (n - s) / 2)
        return (x - half, y - half, x + half, y + half)

    def grid(w: float, s: float, e: float, n: float, k: int) -> list[tuple[float, float]]:
        # Centre first, then the rest of the grid.
        points = [(w + (e - w) * (i + 0.5) / k, s + (n - s) * (j + 0.5) / k) for i in range(k) for j in range(k)]
        return [((w + e) / 2, (s + n) / 2)] + points

    found: list[tuple[float, ...]] = []
    bboxes = info.tile_bboxes or []
    step = max(1, len(bboxes) // 25)
    for bbox in bboxes[::step]:
        w, s, e, n = ot._as_bbox(bbox)
        for x, y in grid(w, s, e, n, 5):
            if _inside_footprint(info.product, x, y):
                found.append(box_around(x, y, w, s, e, n))
                break
        if len(found) >= 2:
            break

    polygons = ot._footprint_polygons(info.product.footprint) or []
    vertices = [v for polygon in polygons for v in polygon[0]]
    if vertices:
        mx = sum(v[0] for v in vertices) / len(vertices)
        my = sum(v[1] for v in vertices) / len(vertices)
        w, s, e, n = info.product.bbox
        for vx, vy in vertices[:: max(1, len(vertices) // 12)]:
            x, y = vx + 0.2 * (mx - vx), vy + 0.2 * (my - vy)
            if _inside_footprint(info.product, x, y):
                found.append(box_around(x, y, x - 0.05, y - 0.05, x + 0.05, y + 0.05))
            if len(found) >= limit:
                return found
    if not found:
        w, s, e, n = info.product.bbox
        for x, y in grid(w, s, e, n, 15):
            if _inside_footprint(info.product, x, y):
                found.append(box_around(x, y, w, s, e, n))
                if len(found) >= limit:
                    break
    return found


def read_one(info: ProductInfo, max_pixels: int) -> ReadResult:
    """
    Read one product at up to three in-footprint AOIs.

    An all-NaN or all-identical read (open ocean is legitimately all 0;
    a white orthophoto patch all 255) moves on to the next AOI; the
    product is only "empty" or "suspect" if no AOI gives varied values.

    Args:
        info (ProductInfo): Product to read.
        max_pixels (int): Passed to fetch_dem.

    Returns:
        ReadResult: The outcome.
    """
    result = ReadResult(info.dataset, info.code, info.kind, info.file_format, status="fail")
    if info.dataset in KNOWN_DEFECTS:
        result.status, result.detail = "known-defect", KNOWN_DEFECTS[info.dataset]
        return result
    aois = candidate_aois(info)
    if not aois:
        result.status, result.detail = "empty", "no point of any tile lies inside the footprint"
        return result

    start = time.time()
    outcomes: list[str] = []
    for aoi in aois:
        try:
            for _ in range(4):  # very high-res products: shrink the AOI until it fits
                result.aoi = [round(v, 6) for v in aoi]
                try:
                    dem = ot.fetch_dem(info.product.dataset, aoi, product=info.code, max_pixels=max_pixels)
                    break
                except ValueError as exc:
                    if "No tiles of" in str(exc):
                        # Footprint says surveyed, but the AOI falls between
                        # tiles: a coverage gap, not a read failure.
                        dem = None
                        break
                    if "max_pixels" not in str(exc):
                        raise
                    cx, cy = (aoi[0] + aoi[2]) / 2, (aoi[1] + aoi[3]) / 2
                    hx, hy = (aoi[2] - aoi[0]) / 8, (aoi[3] - aoi[1]) / 8
                    aoi = (cx - hx, cy - hy, cx + hx, cy + hy)
            else:
                raise ValueError("AOI still exceeds max_pixels after shrinking 4 times")
        except Exception as exc:
            result.status = "fail"
            result.detail = f"{type(exc).__name__}: {exc}"
            result.seconds = round(time.time() - start, 1)
            logging.getLogger("coverage").debug("".join(traceback.format_exception(exc)))
            return result

        if dem is None:
            outcomes.append("no tile at AOI")
            continue
        valid = dem.dem[np.isfinite(dem.dem)]
        result.shape = list(dem.dem.shape)
        result.read_method = dem.read_method
        result.horizontal_units, result.vertical_units = dem.horizontal_units, dem.vertical_units
        result.seconds = round(time.time() - start, 1)
        if not valid.size:
            outcomes.append("all NaN")
            continue
        low, high = float(valid.min()), float(valid.max())
        result.value_range = [round(low, 3), round(high, 3)]
        # All-identical values are suspicious for heights, and all-zero is
        # what the silent-zeros merge bug produced. Uniform non-zero
        # imagery is a plausible saturated patch (white salt flats are 255).
        if valid.size > 1 and low == high and (info.kind in ot.ELEVATION_KINDS or low == 0):
            outcomes.append(f"every valid pixel is {low}")
            continue
        if info.kind in ot.ELEVATION_KINDS and dem.vertical_units in _METRES_PER:
            factor = _METRES_PER[dem.vertical_units]
            if low * factor < PLAUSIBLE_METRES[0] or high * factor > PLAUSIBLE_METRES[1]:
                result.status, result.detail = "suspect", f"heights {low}..{high} {dem.vertical_units}"
                return result
        result.status, result.detail = "pass", ""
        return result

    constant = [o for o in outcomes if o.startswith("every")]
    result.status = "suspect" if constant else "empty"
    result.detail = f"all {len(aois)} in-footprint AOIs: " + "; ".join(outcomes)
    return result


def choose_targets(
    products: list[ProductInfo], mode: str, sample_size: int, formats: set[str],
    manifest: dict[str, dict[str, Any]] | None = None,
) -> list[ProductInfo]:
    """
    Pick which products to read.

    Args:
        products (list[ProductInfo]): All products.
        mode (str): ``"none"``, ``"new"``, ``"sample"`` or ``"all"``.
        sample_size (int): Per (format, kind) group, for ``"sample"``.
        formats (set[str]): Formats to include.
        manifest (dict | None): For ``"new"``: products already checked.

    Returns:
        list[ProductInfo]: Products to read. For ``"new"``, those missing
            from the manifest or whose fingerprint changed.
    """
    pool = [p for p in products if p.file_format in formats and p.product is not None]
    if mode == "none":
        return []
    if mode == "all":
        return pool
    if mode == "new":
        manifest = manifest or {}
        return [p for p in pool if manifest.get(p.key, {}).get("fingerprint") != p.fingerprint]
    groups: dict[tuple[str, str], list[ProductInfo]] = collections.defaultdict(list)
    for info in pool:
        groups[(info.file_format, info.kind)].append(info)
    rng = random.Random(0)
    chosen = []
    for key in sorted(groups):
        members = sorted(groups[key], key=lambda p: (p.dataset, p.code))
        chosen += rng.sample(members, min(sample_size, len(members)))
    return chosen


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def markdown_report(
    stats: collections.Counter, issues: list[Issue], reads: list[ReadResult], args: argparse.Namespace,
) -> str:
    """
    Build a Markdown summary (also used as the GitHub job summary).

    Args:
        stats (collections.Counter): Structure-pass counts.
        issues (list[Issue]): Structure findings.
        reads (list[ReadResult]): Read outcomes.
        args (argparse.Namespace): Script arguments.

    Returns:
        str: The report.
    """
    by_severity = collections.Counter(issue.severity for issue in issues)
    lines = [
        "# OpenTopography coverage report",
        "",
        f"Checked **{stats['collections']}** datasets and **{stats['products']}** products "
        f"(read mode: `{args.read}`).",
        "",
        "| Formats | Count |", "|---|---|",
        *[f"| {key.split(':', 1)[1]} | {n} |" for key, n in sorted(stats.items()) if key.startswith("format:")],
        "",
        "| Kinds | Count |", "|---|---|",
        *[f"| {key.split(':', 1)[1]} | {n} |" for key, n in sorted(stats.items()) if key.startswith("kind:")],
        "",
        "## Structure",
        "",
        f"errors: **{by_severity['error']}**, known catalog defects: **{by_severity['known-defect']}**, "
        f"warnings: **{by_severity['warning']}**, info: **{by_severity['info']}**",
        "",
    ]
    if issues:
        lines += ["| Severity | Check | Dataset | Product | Detail |", "|---|---|---|---|---|"]
        order = {s: i for i, s in enumerate(SEVERITIES)}
        for issue in sorted(issues, key=lambda i: (order[i.severity], i.check, i.dataset)):
            lines.append(
                f"| {issue.severity} | {issue.check} | {issue.dataset} | {issue.product or ''} | "
                f"{issue.detail.replace('|', '/')} |"
            )
        lines.append("")
    if args.read == "new" and not reads:
        lines += ["## Reads", "", "No new or changed products since the last run.", ""]
    if reads:
        outcome = collections.Counter(r.status for r in reads)
        by_format = collections.defaultdict(collections.Counter)
        for r in reads:
            by_format[r.file_format][r.status] += 1
        lines += [
            "## Reads",
            "",
            f"pass: **{outcome['pass']}**, empty: **{outcome['empty']}**, "
            f"suspect: **{outcome['suspect']}**, fail: **{outcome['fail']}**, "
            f"known catalog defect: **{outcome['known-defect']}** (of {len(reads)})",
            "",
            "| Format | pass | empty | suspect | fail | known defect |", "|---|---|---|---|---|---|",
            *[f"| {fmt} | {c['pass']} | {c['empty']} | {c['suspect']} | {c['fail']} | {c['known-defect']} |"
              for fmt, c in sorted(by_format.items())],
            "",
        ]
        problems = [r for r in reads if r.status != "pass"]
        if problems:
            lines += ["| Status | Dataset/product | Format | Detail | AOI |", "|---|---|---|---|---|"]
            for r in sorted(problems, key=lambda r: (r.status, r.dataset)):
                lines.append(
                    f"| {r.status} | {r.dataset}/{r.code} | {r.file_format} | "
                    f"{r.detail.replace('|', '/')[:200]} | {r.aoi} |"
                )
            lines.append("")
        times = collections.defaultdict(list)
        for r in reads:
            if r.status == "pass":
                times[r.file_format].append(r.seconds)
        if times:
            lines += ["| Format | median read (s) | max read (s) |", "|---|---|---|"]
            lines += [f"| {fmt} | {np.median(t):.1f} | {max(t):.1f} |" for fmt, t in sorted(times.items())]
            lines.append("")
    return "\n".join(lines)


def load_manifest(path: str | None) -> dict[str, dict[str, Any]]:
    """
    Load the manifest of already-checked products (empty if absent).

    Args:
        path (str | None): Manifest JSON path.

    Returns:
        dict: ``{"DATASET/code": {"fingerprint", "status", "checked"}}``.
    """
    if not path:
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh).get("products", {})
    except FileNotFoundError:
        return {}


def save_manifest(
    path: str, manifest: dict[str, dict[str, Any]], products: list[ProductInfo],
    reads: list[ReadResult], seed: dict[str, str] | None = None, prune: bool = True,
) -> tuple[int, int]:
    """
    Record products that read successfully; forget ones no longer in the catalog.

    Only ``pass`` and ``known-defect`` reads are recorded, so a new
    product that fails is read again (and fails the run) every week until
    it's fixed.

    Args:
        path (str): Where to write.
        manifest (dict): Current manifest (updated in place).
        products (list[ProductInfo]): Every product in the catalog now.
        reads (list[ReadResult]): This run's reads.
        seed (dict[str, str] | None): ``{key: status}`` from an earlier
            full-run report, recorded without re-reading (``--seed-from``).
        prune (bool): Drop entries for products no longer in the catalog.
            Off when only some datasets were crawled (``--datasets``).

    Returns:
        tuple[int, int]: ``(recorded, removed)`` counts.
    """
    by_key = {p.key: p for p in products}
    today = datetime.date.today().isoformat()
    ok = {f"{r.dataset}/{r.code}": r.status for r in reads if r.status in ("pass", "known-defect")}
    ok.update({key: status for key, status in (seed or {}).items() if status in ("pass", "known-defect")})
    for key, status in ok.items():
        if key in by_key:
            manifest[key] = {"fingerprint": by_key[key].fingerprint, "status": status, "checked": today}
    removed = [key for key in manifest if key not in by_key] if prune else []
    for key in removed:
        del manifest[key]
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"products": dict(sorted(manifest.items()))}, fh, indent=1)
        fh.write("\n")
    return len(ok), len(removed)


def main(argv: list[str] | None = None) -> int:
    """
    Run the coverage check.

    Args:
        argv (list[str] | None): Arguments (default: ``sys.argv[1:]``).

    Returns:
        int: Exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--read", choices=["none", "new", "sample", "all"], default="none",
                        help="new = only products missing from --manifest or changed since they passed.")
    parser.add_argument("--manifest", default=None,
                        help="JSON of products already checked; updated with this run's passes.")
    parser.add_argument("--seed-from", default=None,
                        help="Record products that passed in this earlier --report-json run into --manifest "
                             "without re-reading them (to start a manifest from a verified full run).")
    parser.add_argument("--sample-size", type=int, default=3, help="Products per (format, kind) for --read sample.")
    parser.add_argument("--formats", nargs="+", default=None,
                        help="Only read products of these formats (default: all).")
    parser.add_argument("--datasets", nargs="+", default=None, help="Only these datasets (names).")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--retry-failed", type=int, choices=[0, 1], default=1,
                        help="Retry failed reads once at the end (default 1) to ride out network blips.")
    parser.add_argument("--retry-delay", type=int, default=60, help="Seconds to wait before retrying.")
    parser.add_argument("--max-pixels", type=int, default=5_000_000)
    parser.add_argument("--refresh", action="store_true", help="Ignore the local catalog cache.")
    parser.add_argument("--strict", action="store_true", help="Also fail on warnings and empty reads.")
    parser.add_argument("--report-json", default=None)
    parser.add_argument("--report-md", default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.ERROR, format="%(message)s")
    log = print if not args.verbose else logging.getLogger("coverage").info

    urls = ot._collection_urls(args.refresh)
    if args.datasets:
        wanted = {ot._normalise_name(name) for name in args.datasets}
        urls = [url for url in urls if ot._normalise_name(ot._dataset_name(url)) in wanted]
    log(f"Structure pass: {len(urls)} datasets ...")
    started = time.time()
    products, issues, stats = check_structure(urls, args.refresh, args.workers)
    by_severity = collections.Counter(issue.severity for issue in issues)
    log(f"  {stats['products']} products in {time.time() - started:.0f}s: "
        f"{by_severity['error']} errors, {by_severity['warning']} warnings, {by_severity['info']} info")

    formats = set(args.formats) if args.formats else {p.file_format for p in products}
    manifest = load_manifest(args.manifest)
    if args.read == "new" and not args.manifest:
        parser.error("--read new needs --manifest")
    targets = choose_targets(products, args.read, args.sample_size, formats, manifest)
    if args.read == "new":
        log(f"  {len(targets)} new or changed product(s) since the manifest ({len(manifest)} recorded)")
    reads: list[ReadResult] = []
    if targets:
        log(f"Read pass: {len(targets)} products, {args.workers} at a time ...")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for result in pool.map(lambda info: read_one(info, args.max_pixels), targets):
                reads.append(result)
                log(f"  [{len(reads):>3}/{len(targets)}] {result.status:<7} {result.dataset}/{result.code} "
                    f"({result.file_format}, {result.seconds}s) {result.detail[:120]}")

    failed_targets = [info for info in targets if any(
        r.status == "fail" and r.dataset == info.dataset and r.code == info.code for r in reads)]
    if failed_targets and args.retry_failed:
        # Absorb short network outages (seen as bursts of instant "could not
        # open" failures): retry once after a pause. Real failures fail again.
        log(f"Retrying {len(failed_targets)} failed product(s) in {args.retry_delay}s ...")
        time.sleep(args.retry_delay)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            retried = list(pool.map(lambda info: read_one(info, args.max_pixels), failed_targets))
        by_key = {(r.dataset, r.code): r for r in retried}
        reads = [by_key.get((r.dataset, r.code), r) for r in reads]
        for r in retried:
            log(f"  retry   {r.status:<7} {r.dataset}/{r.code} ({r.file_format}, {r.seconds}s) {r.detail[:120]}")

    if args.manifest:
        seed = None
        if args.seed_from:
            with open(args.seed_from, encoding="utf-8") as fh:
                seed = {f"{r['dataset']}/{r['code']}": r["status"] for r in json.load(fh)["reads"]}
        recorded, removed = save_manifest(
            args.manifest, manifest, products, reads, seed, prune=not args.datasets,
        )
        log(f"Manifest {args.manifest}: {recorded} product(s) recorded, {removed} removed from the catalog")

    report = markdown_report(stats, issues, reads, args)
    print("\n" + report)
    if args.report_md:
        with open(args.report_md, "w", encoding="utf-8") as fh:
            fh.write(report)
    if args.report_json:
        with open(args.report_json, "w", encoding="utf-8") as fh:
            json.dump({
                "stats": dict(stats),
                "issues": [asdict(issue) for issue in issues],
                "products": [{k: v for k, v in asdict(p).items() if k not in ("product", "tile_bboxes")}
                             for p in products],
                "reads": [asdict(r) for r in reads],
            }, fh, indent=1)

    outcome = collections.Counter(r.status for r in reads)
    failed = by_severity["error"] or outcome["fail"] or outcome["suspect"]
    if args.strict:
        failed = failed or by_severity["warning"] or outcome["empty"]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
