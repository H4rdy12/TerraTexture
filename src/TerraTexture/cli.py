"""
Command-line entry point: `terratexture` / `python -m TerraTexture`.

### Subcommands
| Command | Does |
|---|---|
| `terratexture curvature DEM_PATH` | `plot_dem_curvature_softlight()` |
| `terratexture basemap DEM_PATH` | `plot_dem_basemap_luminosity_relief()` |
| `terratexture basemap DEM_PATH --imagery IMG [IMG ...]` | same, draped over your own imagery instead of web tiles |
| `terratexture opentopography list [--aoi ...]` | list OpenTopography datasets (optionally covering an AOI) |
| `terratexture opentopography products DATASET` | list a dataset's product variants (DTM, DSM, ...) |
| `terratexture opentopography fetch DATASET ...` | read an AOI from a dataset into a GeoTIFF |
| `terratexture stac validate CATALOG` | check a local STAC is valid and usable (exit 1 if not) |
| `terratexture stac fetch CATALOG ...` | merge a local STAC's DEMs for an AOI into a GeoTIFF |

`ot` is a short alias for `opentopography`.

Run `curvature` with no `DEM_PATH` to use the synthetic demo DEM (basemap
needs a real georeferenced file since it fetches imagery for an actual
location).
"""

import argparse
import sys


def _run_opentopography(args):
    """
    Run one `opentopography` subcommand.

    Args:
        args (argparse.Namespace): Parsed arguments.

    Returns:
        None
    """
    from . import opentopography as ot

    if args.ot_command == "list":
        datasets = ot.list_datasets(aoi=args.aoi, refresh=args.refresh)
        width = max((len(d.name) for d in datasets), default=4)
        for d in datasets:
            print(f"{d.name:<{width}}  {d.title}  [{d.license}]")
        print(f"\n{len(datasets)} dataset(s). Next: terratexture ot products NAME", file=sys.stderr)

    elif args.ot_command == "products":
        dataset = ot.get_dataset(args.dataset, refresh=args.refresh)
        print(f"{dataset.name}: {dataset.title}")
        print(f"license: {dataset.license}   doi: {dataset.doi}\n")
        for p in ot.list_products(dataset, refresh=args.refresh):
            flag = "" if p.is_elevation else "  (not elevation)"
            print(f"  {p.code:<8} {p.kind:<14} {p.file_format:<10} {p.n_tiles:>6} tile(s)  {p.title}{flag}")

    elif args.ot_command == "fetch":
        import numpy as np
        import rasterio

        from .io import dem_credit_tags

        kwargs = {} if args.max_pixels is None else {"max_pixels": args.max_pixels}
        result = ot.fetch_dem(
            args.dataset, (args.min_x, args.min_y, args.max_x, args.max_y), product=args.product,
            bounds_crs=args.bbox_crs, target_crs=args.target_crs, refresh=args.refresh, **kwargs,
        )
        dem = result.dem
        with rasterio.open(
            args.out_tif, "w", driver="GTiff", height=dem.shape[0], width=dem.shape[1], count=1,
            dtype="float32", crs=result.crs, transform=result.transform, nodata=np.nan,
            compress="deflate", tiled=True,
        ) as dst:
            dst.write(dem, 1)
            dst.update_tags(
                OT_DATASET=result.dataset.name, OT_PRODUCT=result.product.code,
                OT_LICENSE=result.dataset.license, OT_DOI=str(result.dataset.doi),
                OT_CITATION=str(result.dataset.citation),
                VERTICAL_UNITS=result.vertical_units,
                VERTICAL_UNITS_INFERRED=str(result.vertical_units_inferred),
                **dem_credit_tags(result.dataset.license, result.dataset.attribution),
            )
            if not result.vertical_units_inferred:
                dst.units = (result.vertical_units,)
        inferred = " (inferred)" if result.vertical_units_inferred else ""
        print(f"Saved {args.out_tif}: {result.dataset.name}/{result.product.code} {dem.shape[0]}x{dem.shape[1]}")
        print(f"  cellsize {result.cellsize:g} {result.horizontal_units} (~{result.cellsize_m or float('nan'):.2f} m), "
              f"elevations in {result.vertical_units}{inferred}, crs {result.crs}")
        print(f"  license: {result.dataset.license}\n  credit: {result.dataset.attribution}"
              f"\n  cite: {result.dataset.citation}")


def _write_geotiff(path, dem, transform, crs):
    """Write a single-band float32 DEM to a GeoTIFF."""
    import rasterio

    with rasterio.Env(GDAL_NUM_THREADS="ALL_CPUS"):
        with rasterio.open(
            path, "w", driver="GTiff", height=dem.shape[0], width=dem.shape[1],
            count=1, dtype=dem.dtype, crs=crs, transform=transform,
        ) as dst:
            dst.write(dem, 1)


def _run_local_stac(args):
    """Run a `stac` subcommand; returns the process exit code."""
    from .local_stac import local_stac_dem, validate_local_stac

    if args.stac_command == "validate":
        report = validate_local_stac(
            args.catalog, key_map=args.key_map, engine=args.engine, check_files=not args.no_file_check,
        )
        print(report.summary(max_examples=args.examples))
        return 0 if report.ok else 1

    bounds = (args.min_x, args.min_y, args.max_x, args.max_y)
    dem, cellsize, transform, crs = local_stac_dem(
        args.catalog, bounds, bbox_crs=args.bbox_crs, datetime=args.datetime, key_map=args.key_map,
        target_crs=args.target_crs, on_invalid="skip" if args.skip_invalid else "raise",
    )
    _write_geotiff(args.out_tif, dem, transform, crs)
    print(f"Saved merged DEM to {args.out_tif} (cellsize={cellsize}, crs={crs})")
    return 0


def _imagery_stretch(value):
    """Parse --imagery-stretch: a stretch name, or LOW,HIGH for a fixed range."""
    if value in ("auto", "percentile", "minmax", "none"):
        return value
    try:
        low, high = (float(v) for v in value.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected auto, percentile, minmax, none or LOW,HIGH (e.g. 0,4000); got {value!r}"
        ) from None
    if not low < high:
        raise argparse.ArgumentTypeError(f"LOW must be less than HIGH; got {value!r}")
    return low, high


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="terratexture",
        description="DEM curvature analysis + soft-light / luminosity-blended shaded relief.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_curv = sub.add_parser("curvature", help="6-panel curvature + soft-lit relief figure")
    p_curv.add_argument(
        "dem_path", nargs="?", default=None,
        help="Path to a DEM raster (.tif, .tar.gz, ...). Omit for a synthetic demo DEM.",
    )
    p_curv.add_argument(
        "--cellsize", type=float, default=None,
        help="Override cell size (map units/pixel). Auto-detected from raster if omitted.",
    )
    p_curv.add_argument("--out", dest="out_png", default=None, help="Save figure to this PNG path.")
    p_curv.add_argument("--no-show", action="store_true", help="Don't open an interactive window.")

    p_base = sub.add_parser("basemap", help="Luminosity-blended relief draped over basemap imagery")
    p_base.add_argument("dem_path", help="Path to a georeferenced DEM raster (.tif, .tar.gz, ...).")
    p_base.add_argument("--azimuth", type=float, default=315)
    p_base.add_argument("--altitude", type=float, default=45)
    p_base.add_argument("--target-crs", default="EPSG:3413")
    p_base.add_argument("--out", dest="out_png", default=None, help="Save figure to this PNG path.")
    p_base.add_argument("--no-show", action="store_true", help="Don't open an interactive window.")
    p_base.add_argument(
        "--imagery", nargs="+", metavar="IMG", default=None,
        help="Your own imagery file(s) to drape instead of web tiles (any CRS; several are "
             "mosaicked, first valid pixel wins). Doesn't need contextily.",
    )
    p_base.add_argument(
        "--imagery-bands", nargs="+", type=int, metavar="B", default=None,
        help="1-based bands of --imagery to show: three for RGB/false colour (e.g. 3 2 1 for ASTER), "
             "one for greyscale. Default: labelled RGB, else bands 1-3, else band 1.",
    )
    p_base.add_argument(
        "--imagery-stretch", type=_imagery_stretch, default="auto", metavar="{auto,percentile,minmax,none,LOW,HIGH}",
        help="How --imagery values map to brightness (default auto: uint8 as-is, others 2-98%% percentile).",
    )
    p_base.add_argument("--attribution", default=None, help="Credit text drawn on the map for --imagery.")

    p_ot = sub.add_parser(
        "opentopography", aliases=["ot"],
        help="Browse OpenTopography datasets and fetch DEMs from them",
    )
    ot_sub = p_ot.add_subparsers(dest="ot_command", required=True)

    ot_list = ot_sub.add_parser("list", help="List datasets, optionally only those covering an AOI")
    ot_list.add_argument(
        "--aoi", nargs=4, type=float, metavar=("MIN_LON", "MIN_LAT", "MAX_LON", "MAX_LAT"),
        help="Only list datasets whose extent covers this lon/lat box.",
    )
    ot_list.add_argument("--refresh", action="store_true", help="Ignore the local catalog cache.")

    ot_products = ot_sub.add_parser("products", help="List a dataset's product variants")
    ot_products.add_argument("dataset", help="Dataset name from 'list' (e.g. SRTM_GL1), OT id or title.")
    ot_products.add_argument("--refresh", action="store_true", help="Ignore the local catalog cache.")

    ot_fetch = ot_sub.add_parser("fetch", help="Read an AOI from a dataset into a GeoTIFF")
    ot_fetch.add_argument("dataset", help="Dataset name from 'list' (e.g. SRTM_GL1), OT id or title.")
    ot_fetch.add_argument("min_x", type=float, help="West (longitude unless --bbox-crs).")
    ot_fetch.add_argument("min_y", type=float, help="South (latitude unless --bbox-crs).")
    ot_fetch.add_argument("max_x", type=float, help="East.")
    ot_fetch.add_argument("max_y", type=float, help="North.")
    ot_fetch.add_argument(
        "--product", default="auto",
        help="Variant code/kind from 'products' (e.g. be, hh, dsm). Default: best elevation product.",
    )
    ot_fetch.add_argument("--bbox-crs", default="EPSG:4326", help="CRS of the four bounds (default lon/lat).")
    ot_fetch.add_argument("--target-crs", default=None, help="Reproject to this CRS (default: native).")
    ot_fetch.add_argument(
        "--max-pixels", type=int, default=None,
        help="Refuse AOIs larger than this many pixels (default: 100,000,000).",
    )
    ot_fetch.add_argument("--out", dest="out_tif", default="opentopography_dem.tif", help="Output GeoTIFF path.")
    ot_fetch.add_argument("--refresh", action="store_true", help="Ignore the local catalog cache.")

    p_pgc = sub.add_parser(
        "pgc",
        help="Fetch ArcticDEM/REMA mosaic tiles for an AOI from PGC's public STAC API",
    )
    pgc_sub = p_pgc.add_subparsers(dest="pgc_command", required=True)

    pgc_fetch = pgc_sub.add_parser(
        "fetch", help="Fetch + merge ArcticDEM or REMA mosaic tiles intersecting a bbox",
    )
    pgc_fetch.add_argument("product", choices=["arcticdem", "rema"])
    pgc_fetch.add_argument("min_x", type=float)
    pgc_fetch.add_argument("min_y", type=float)
    pgc_fetch.add_argument("max_x", type=float)
    pgc_fetch.add_argument("max_y", type=float)
    pgc_fetch.add_argument("--bbox-crs", default="EPSG:4326", help="CRS of the four bounds above.")
    pgc_fetch.add_argument("--resolution", type=int, default=32, choices=[2, 10, 32])
    pgc_fetch.add_argument("--target-crs", default=None, help="Output CRS (default: product's native CRS).")
    pgc_fetch.add_argument("--out", dest="out_tif", default="pgc_dem.tif")
    pgc_fetch.add_argument("--max-items", type=int, default=None)

    p_stac = sub.add_parser(
        "stac", help="Validate and read your own local (static) STAC catalog of DEMs",
    )
    stac_sub = p_stac.add_subparsers(dest="stac_command", required=True)
    key_map_help = "TOML/JSON file mapping your catalog's keys to TerraTexture's (see local_stac.StacKeyMap)."

    stac_val = stac_sub.add_parser("validate", help="Check the catalog is valid STAC and has the keys we need")
    stac_val.add_argument("catalog", help="catalog.json / collection.json, or a directory holding one.")
    stac_val.add_argument("--key-map", default=None, help=key_map_help)
    stac_val.add_argument(
        "--engine", default="auto", choices=["auto", "builtin", "rustac", "stac-validator"],
        help="JSON-Schema engine on top of the built-in checks (default: best installed).",
    )
    stac_val.add_argument("--no-file-check", action="store_true", help="Don't check asset files exist.")
    stac_val.add_argument("--examples", type=int, default=3, help="Locations listed per issue (default 3).")

    stac_fetch = stac_sub.add_parser("fetch", help="Merge the catalog's DEMs for an AOI into a GeoTIFF")
    stac_fetch.add_argument("catalog", help="catalog.json / collection.json, or a directory holding one.")
    stac_fetch.add_argument("min_x", type=float)
    stac_fetch.add_argument("min_y", type=float)
    stac_fetch.add_argument("max_x", type=float)
    stac_fetch.add_argument("max_y", type=float)
    stac_fetch.add_argument("--bbox-crs", default="EPSG:4326", help="CRS of the four bounds above.")
    stac_fetch.add_argument("--datetime", default=None, help="e.g. 2010-01-01/2015-12-31 or 2018-01-01/..")
    stac_fetch.add_argument("--key-map", default=None, help=key_map_help)
    stac_fetch.add_argument("--target-crs", default=None, help="Output CRS (default: first strip's CRS).")
    stac_fetch.add_argument("--skip-invalid", action="store_true", help="Drop invalid items instead of failing.")
    stac_fetch.add_argument("--out", dest="out_tif", default="local_stac_dem.tif")

    args = parser.parse_args(argv)

    if args.command == "curvature":
        from .io import load_dem
        from .plotting import plot_dem_curvature_softlight

        dem, cellsize = load_dem(args.dem_path)
        if args.cellsize is not None:
            cellsize = args.cellsize
        plot_dem_curvature_softlight(
            dem, cellsize=cellsize, out_png=args.out_png, show=not args.no_show,
        )

    elif args.command == "basemap":
        from .basemap import BasemapFetchError, plot_dem_basemap_luminosity_relief
        from .imagery import ImageryReadError
        from .io import DEMReadError

        if args.imagery is None and (
            args.imagery_bands is not None or args.imagery_stretch != "auto" or args.attribution is not None
        ):
            parser.error("--imagery-bands, --imagery-stretch and --attribution need --imagery")
        try:
            plot_dem_basemap_luminosity_relief(
                dem_path=args.dem_path,
                azimuth=args.azimuth,
                altitude=args.altitude,
                target_crs=args.target_crs,
                out_fig=args.out_png,
                show=not args.no_show,
                imagery=args.imagery,
                imagery_bands=args.imagery_bands,
                imagery_stretch=args.imagery_stretch,
                imagery_attribution=args.attribution,
            )
        except (ValueError, DEMReadError, ImageryReadError, BasemapFetchError) as exc:
            # Bad band numbers, imagery without a CRS, unreadable files, no
            # tiles: one line, no traceback.
            print(f"error: {exc}", file=sys.stderr)
            return 2

    elif args.command in ("opentopography", "ot"):
        from .io import DEMReadError
        from .sources import STACError

        try:
            _run_opentopography(args)
        except (ValueError, STACError, DEMReadError) as exc:
            # Expected, explained failures (unknown dataset, AOI outside
            # coverage, network down): one line, no traceback.
            print(f"error: {exc}", file=sys.stderr)
            return 2

    elif args.command == "stac":
        from .io import DEMReadError

        try:
            return _run_local_stac(args)
        except (ValueError, OSError, ImportError, DEMReadError) as exc:
            # StacValidationError is a ValueError; its message is the summary.
            print(f"error: {exc}", file=sys.stderr)
            return 2

    elif args.command == "pgc":
        from .sources import arcticdem_mosaic, rema_mosaic

        if args.pgc_command == "fetch":
            import rasterio

            fetch = arcticdem_mosaic if args.product == "arcticdem" else rema_mosaic
            bounds = (args.min_x, args.min_y, args.max_x, args.max_y)
            dem, cellsize, transform, crs = fetch(
                bounds, resolution=args.resolution, bbox_crs=args.bbox_crs,
                target_crs=args.target_crs, max_items=args.max_items,
            )
            with rasterio.Env(GDAL_NUM_THREADS="ALL_CPUS"):
                with rasterio.open(
                    args.out_tif, "w", driver="GTiff", height=dem.shape[0], width=dem.shape[1],
                    count=1, dtype=dem.dtype, crs=crs, transform=transform,
                ) as dst:
                    dst.write(dem, 1)
                print(f"Saved merged DEM to {args.out_tif} (cellsize={cellsize}, crs={crs})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
