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

    Every product of two datasets::

        uv run python scripts/check_opentopography_coverage.py --read all \\
            --datasets SRTM_GL1 SONOMA_LIDAR
"""

from __future__ import annotations

import argparse
import collections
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

SEVERITIES = ("error", "warning", "info")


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

    dataset: str
    code: str
    title: str
    kind: str
    file_format: str
    n_tiles: int
    has_vrt: bool
    has_footprint: bool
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

            found.append(ProductInfo(
                dataset=dataset.name, code=code, title=product.title, kind=product.kind,
                file_format=product.file_format, n_tiles=product.n_tiles,
                has_vrt=bool(product.vrt_url), has_footprint=product.footprint is not None,
                product=product, tile_bboxes=[a["bbox"] for a in data if a.get("bbox")],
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

def candidate_aois(info: ProductInfo, limit: int = 3) -> list[tuple[float, float, float, float]]:
    """
    Pick small AOIs on tiles, inside the product's surveyed footprint.

    Tiles are sampled evenly through the item (not just the first few),
    and each AOI is a box around the tile's centre sized to a few hundred
    pixels for typical resolutions.

    Args:
        info (ProductInfo): Product from the structure pass.
        limit (int): Maximum number of AOIs.

    Returns:
        list: Lon/lat boxes, best first (may be empty).
    """
    bboxes = info.tile_bboxes or [list(info.product.bbox)]
    step = max(1, len(bboxes) // 25)
    found: list[tuple[float, float, float, float]] = []
    for bbox in bboxes[::step]:
        w, s, e, n = ot._as_bbox(bbox)
        half = min(max(0.0025, 0.01 * (e - w)), (e - w) / 2, (n - s) / 2)
        cx, cy = (w + e) / 2, (s + n) / 2
        box = (cx - half, cy - half, cx + half, cy + half)
        if info.product.intersects(box):
            found.append(box)
        if len(found) >= limit:
            break
    return found


def read_one(info: ProductInfo, max_pixels: int) -> ReadResult:
    """
    Read one product at up to three in-footprint AOIs.

    Args:
        info (ProductInfo): Product to read.
        max_pixels (int): Passed to fetch_dem.

    Returns:
        ReadResult: The outcome.
    """
    result = ReadResult(info.dataset, info.code, info.kind, info.file_format, status="fail")
    aois = candidate_aois(info)
    if not aois:
        result.status, result.detail = "empty", "no tile centre lies inside the footprint"
        return result

    start = time.time()
    for aoi in aois:
        try:
            for _ in range(4):  # very high-res products: shrink the AOI until it fits
                result.aoi = [round(v, 6) for v in aoi]
                try:
                    dem = ot.fetch_dem(info.product.dataset, aoi, product=info.code, max_pixels=max_pixels)
                    break
                except ValueError as exc:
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

        valid = dem.dem[np.isfinite(dem.dem)]
        result.shape = list(dem.dem.shape)
        result.read_method = dem.read_method
        result.horizontal_units, result.vertical_units = dem.horizontal_units, dem.vertical_units
        if not valid.size:
            result.status, result.detail = "empty", "all NaN"
            continue
        result.detail = ""
        low, high = float(valid.min()), float(valid.max())
        result.value_range = [round(low, 3), round(high, 3)]
        result.seconds = round(time.time() - start, 1)
        if valid.size > 1 and low == high:
            result.status, result.detail = "suspect", f"every valid pixel is {low}"
        elif info.kind in ot.ELEVATION_KINDS and dem.vertical_units in _METRES_PER:
            factor = _METRES_PER[dem.vertical_units]
            if low * factor < PLAUSIBLE_METRES[0] or high * factor > PLAUSIBLE_METRES[1]:
                result.status, result.detail = "suspect", f"heights {low}..{high} {dem.vertical_units}"
            else:
                result.status = "pass"
        else:
            result.status = "pass"
        return result

    result.seconds = round(time.time() - start, 1)
    result.detail = f"all {len(aois)} in-footprint AOIs were all-NaN"
    return result


def choose_targets(products: list[ProductInfo], mode: str, sample_size: int, formats: set[str]) -> list[ProductInfo]:
    """
    Pick which products to read.

    Args:
        products (list[ProductInfo]): All products.
        mode (str): ``"none"``, ``"sample"`` or ``"all"``.
        sample_size (int): Per (format, kind) group, for ``"sample"``.
        formats (set[str]): Formats to include.

    Returns:
        list[ProductInfo]: Products to read.
    """
    pool = [p for p in products if p.file_format in formats and p.product is not None]
    if mode == "none":
        return []
    if mode == "all":
        return pool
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
        f"errors: **{by_severity['error']}**, warnings: **{by_severity['warning']}**, "
        f"info: **{by_severity['info']}**",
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
    if reads:
        outcome = collections.Counter(r.status for r in reads)
        by_format = collections.defaultdict(collections.Counter)
        for r in reads:
            by_format[r.file_format][r.status] += 1
        lines += [
            "## Reads",
            "",
            f"pass: **{outcome['pass']}**, empty: **{outcome['empty']}**, "
            f"suspect: **{outcome['suspect']}**, fail: **{outcome['fail']}** (of {len(reads)})",
            "",
            "| Format | pass | empty | suspect | fail |", "|---|---|---|---|---|",
            *[f"| {fmt} | {c['pass']} | {c['empty']} | {c['suspect']} | {c['fail']} |"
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


def main(argv: list[str] | None = None) -> int:
    """
    Run the coverage check.

    Args:
        argv (list[str] | None): Arguments (default: ``sys.argv[1:]``).

    Returns:
        int: Exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--read", choices=["none", "sample", "all"], default="none")
    parser.add_argument("--sample-size", type=int, default=3, help="Products per (format, kind) for --read sample.")
    parser.add_argument("--formats", nargs="+", default=None,
                        help="Only read products of these formats (default: all).")
    parser.add_argument("--datasets", nargs="+", default=None, help="Only these datasets (names).")
    parser.add_argument("--workers", type=int, default=8)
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
    targets = choose_targets(products, args.read, args.sample_size, formats)
    reads: list[ReadResult] = []
    if targets:
        log(f"Read pass: {len(targets)} products, {args.workers} at a time ...")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for result in pool.map(lambda info: read_one(info, args.max_pixels), targets):
                reads.append(result)
                log(f"  [{len(reads):>3}/{len(targets)}] {result.status:<7} {result.dataset}/{result.code} "
                    f"({result.file_format}, {result.seconds}s) {result.detail[:120]}")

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
