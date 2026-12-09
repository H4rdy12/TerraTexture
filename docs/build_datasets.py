#!/usr/bin/env python3
"""
Collect every elevation dataset TerraTexture knows about into one table,
including the ones it blocks, with how each was classified.

Writes ``docs/docs_template/datasets.json``, which ``build_docs.py``
inlines into ``datasets.html`` (the docs' "Datasets" tab: two summary
tables plus the detailed table). The JSON is committed, so building the
docs never needs the network; rerun this when a catalog changes:

    uv run python docs/build_datasets.py

One row per dataset:

- every OpenTopography dataset (:func:`TerraTexture.opentopography.catalog_overview`),
  supported or blocked, with its products (type of each), suppliers (the
  catalog's providers and their roles), the license as the catalog
  publishes it, the license TerraTexture applies, the classification
  (:attr:`~TerraTexture.opentopography.OTDataset.license_status`) and
  native resolution read from each product's VRT header;
- the PGC polar mosaics (:mod:`TerraTexture.sources`);
- the national lidar registry (:data:`TerraTexture.lidar.LIDAR_SOURCES`);
- the built-in synthetic demo DEM.

Needs the ``raster`` extra and network access (OpenTopography's STAC
catalog is cached on disk after the first run).
"""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from TerraTexture import opentopography as ot
from TerraTexture.lidar import LIDAR_SOURCES

OUT = Path(__file__).resolve().parent / "docs_template" / "datasets.json"

KIND_LABELS = {
    "dsm": "DSM", "dtm": "DTM", "dem": "DEM", "bathymetry": "Bathymetry",
    "water-surface": "Water surface", "intensity": "Intensity",
    "orthophoto": "Orthophoto", "vegetation": "Vegetation", "unknown": "Other",
}


def _res_metres(vrt_url: str | None, bbox: tuple[float, float, float, float]) -> float | None:
    """Native pixel size in metres from a product VRT, or None."""
    if not vrt_url:
        return None
    import rasterio

    try:
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"), rasterio.open(vrt_url) as src:
            res = abs(src.res[0])
            if src.crs is None:
                return None
            if src.crs.is_geographic:
                lat = (bbox[1] + bbox[3]) / 2
                return res * 111_320 * max(math.cos(math.radians(lat)), 0.01)
            return res * (src.crs.linear_units_factor[1] if src.crs.linear_units_factor else 1.0)
    except Exception:  # noqa: BLE001 -- a missing / unreadable VRT just leaves the cell blank
        return None


def _supplier(providers: tuple[tuple[str, str], ...]) -> str:
    """``"Name (Role); ..."``, producers and collectors first."""
    def rank(item: tuple[str, str]) -> int:
        roles = item[1].lower()
        return 0 if ("producer" in roles or "licensor" in roles or "collector" in roles) else 1

    return "; ".join(f"{name} ({roles})" if roles else name for name, roles in sorted(providers, key=rank))


def _ot_rows() -> list[dict]:
    """One row per OpenTopography dataset, supported or not."""
    overview = ot.catalog_overview()

    def describe(pair: tuple[ot.OTDataset, list[ot.OTProduct]]) -> dict:
        ds, products = pair
        elevation = [p for p in products if p.is_elevation]
        resolutions = [r for r in (_res_metres(p.vrt_url, p.bbox) for p in elevation) if r]
        return {
            "group": "OpenTopography",
            "name": ds.name,
            "title": ds.title,
            "types": sorted({KIND_LABELS.get(p.kind, "Other") for p in elevation}) or ["Other"],
            "products": [{"code": p.code, "kind": KIND_LABELS.get(p.kind, "Other"), "elevation": p.is_elevation}
                         for p in products],
            "res_m": round(min(resolutions), 2) if resolutions else None,
            "bbox": [round(v, 3) for v in ds.bbox],
            "supplier": _supplier(ds.providers),
            "host": "OpenTopography",
            "catalog_license": ds.catalog_license,
            "license": ds.license,
            "status": ds.license_status,
            "link": ds.doi or ds.landing_page,
            "call": f'opentopography.fetch_dem("{ds.name}", bounds)' if ds.is_open else None,
        }

    with ThreadPoolExecutor(12) as pool:
        return list(pool.map(describe, overview))


def _pgc_rows() -> list[dict]:
    """ArcticDEM and REMA mosaics from PGC's STAC API."""
    common = {
        "group": "PGC polar mosaics", "types": ["DSM"], "res_m": 2.0,
        "products": [{"code": "2m / 10m / 32m mosaic", "kind": "DSM", "elevation": True}],
        "supplier": "Polar Geospatial Center, University of Minnesota (Producer)", "host": "PGC STAC API",
        "catalog_license": "CC BY 4.0", "license": "CC BY 4.0", "status": "open",
        "link": "https://www.pgc.umn.edu/data/",
    }
    return [
        common | {"name": "arcticdem", "title": "ArcticDEM mosaic (Arctic, incl. Greenland and Alaska)",
                  "bbox": [-180, 50, 180, 90], "call": "sources.arcticdem_mosaic(bounds, resolution=2|10|32)"},
        common | {"name": "rema", "title": "Reference Elevation Model of Antarctica (REMA) mosaic",
                  "bbox": [-180, -90, 180, -60], "call": "sources.rema_mosaic(bounds, resolution=2|10|32)"},
    ]


def _lidar_rows() -> list[dict]:
    """The national lidar registry."""
    rows = []
    for name, spec in LIDAR_SOURCES.items():
        rows.append({
            "group": "National lidar",
            "name": name,
            "title": spec["title"],
            "types": ["DSM"],
            "products": [{"code": f"DSM ({spec['routine']})", "kind": "DSM", "elevation": True}],
            "res_m": spec["native_res"],
            "bbox": list(spec["coverage"]),
            "supplier": spec["attribution"],
            "host": spec["url"].split("/")[2],
            "catalog_license": spec["license"],
            "license": spec["license"],
            "status": "open" if ot.is_open_license(spec["license"]) else "free-to-use",
            "link": spec["url"],
            "call": f'lidar.fetch_lidar_dsm("{name}", bounds)',
        })
    return rows


def _builtin_rows() -> list[dict]:
    return [{
        "group": "Built-in", "name": "demo", "title": "Synthetic demo DEM (hills, valley and noise)",
        "types": ["DEM"], "products": [{"code": "demo", "kind": "DEM", "elevation": True}], "res_m": None,
        "bbox": None, "supplier": "TerraTexture", "host": "this package",
        "catalog_license": "MIT", "license": "MIT (this package)", "status": "open",
        "link": None, "call": "io.load_dem(None)  /  sources.make_demo_geotiff(path)",
    }]


def main() -> None:
    rows = _lidar_rows() + _pgc_rows() + _ot_rows() + _builtin_rows()
    OUT.write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(rows)} datasets, {sum(len(r['products']) for r in rows)} products -> {OUT}")
    summary: dict[tuple[str, str], int] = {}
    for row in rows:
        summary[(row["group"], row["status"])] = summary.get((row["group"], row["status"]), 0) + 1
    for (group, status), count in sorted(summary.items()):
        print(f"  {group:<20} {status:<15} {count}")


if __name__ == "__main__":
    main()
