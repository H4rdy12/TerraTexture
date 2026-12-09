<!-- # TerraTexture -->

<div class="light-mode">
  <img align="center" width="500" height="280" src="https://github.com/H4rdy12/TerraTexture/blob/main/examples/resources/TerraTexture_logo_1.jpg?raw=true#gh-light-mode-only" />
</div>
<div class="dark-mode" style="display:none;">
  <img align="center" width="500" height="280" src="https://github.com/H4rdy12/TerraTexture/blob/main/examples/resources/TerraTexture_logo_1.jpg?raw=true#gh-dark-mode-only"-->
</div>

Tool to generate textured basemaps using open source DEMs and basemap
imagery from Contextily.

Texture is derived from DEM curvature and visualised using soft-light /
luminosity-blended techniques.

![Code Quality](https://github.com/H4rdy12/TerraTexture/actions/workflows/checks.yml/badge.svg)

Computes **profile curvature** (rate of change of slope along the
direction of steepest descent -- controls flow acceleration/deceleration)
and **planform curvature** (curvature of contour lines, perpendicular to
slope direction -- controls flow convergence/divergence) following
Zevenbergen & Thorne (1987), then blends them with a standard analytical
hillshade using Photoshop-style **soft light** and **luminosity** blend
modes to make ridges and channels pop out of the relief -- optionally
draped over real basemap imagery.

## Install

This project is managed with [uv](https://docs.astral.sh/uv/). Install
uv itself first if you don't have it:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # or: pipx install uv / brew install uv
```

Then, from the repo root:

```bash
uv sync                                    # core deps only (numpy/scipy/matplotlib)
uv sync --extra raster                     # + loading real DEM files (rasterio)
uv sync --extra basemap                    # + draping relief over basemap imagery (rasterio + contextily)
uv sync --group dev                        # + pytest, flake8 (dev tooling)
uv sync --group dev --extra raster         # dev tooling + raster extras together (typical local setup)
uv sync --group dev --extra rust         # enables rust backend workflow
uv sync --group dev --extra rust --extra raster --extra basemap # Doms go to!
uv add --dev ipykernel          # or: uv pip install ipykernel
uv run python -m ipykernel install --user --name terratexture --display-name "TerraTexture (uv)"
```

`uv sync` creates/updates a `.venv/` in the repo root and a `uv.lock`
lockfile pinning exact versions -- commit `uv.lock` so CI and everyone
on the project resolve identical dependency versions. Run anything
inside that environment with `uv run`, e.g. `uv run pytest` or
`uv run terratexture curvature`, without manually activating the venv.

The core install (numpy/scipy/matplotlib only) is enough for
`TerraTexture.derivatives`, `TerraTexture.blend`, `TerraTexture.stretch`, and
`TerraTexture.plotting` on an in-memory array or the built-in synthetic
demo DEM. Real raster I/O and basemap imagery need the optional extras
above.

Fetching open-source ArcticDEM/REMA mosaic tiles for an AOI
(`TerraTexture.sources`) additionally needs `requests` -- included in the
`raster`/`basemap` extras above. No signup, API key, or local software
required: it queries PGC's public STAC API directly.

### activate rust on mnted VM...
```
mkdir -p ~/.cargo-targets/terratexture
export CARGO_TARGET_DIR=$HOME/.cargo-targets/terratexture
cd /TerraTexture/rust
maturin develop --release
```

```python
from TerraTexture.sources import arcticdem_mosaic, rema_mosaic

# bounds in EPSG:3413 (ArcticDEM's native CRS); covers the Arctic,
# including Greenland
dem, cellsize, transform, crs = arcticdem_mosaic(
    bounds=(-200000, -2300000, 0, -2100000), resolution=32,
)

# bounds in EPSG:4326 for REMA (Antarctica)
dem, cellsize, transform, crs = rema_mosaic(
    bounds=(-70, -75, -65, -73), resolution=32, bbox_crs="EPSG:4326",
)
```

`plot_dem_basemap_luminosity_relief(aoi_bounds=..., dem_product="arcticdem" | "rema")`
uses the same functions under the hood -- see "Draping relief over
basemap imagery" below.

## Open-data DEM sources

`TerraTexture.sources` (needs `requests`, included in the
`raster`/`basemap` extras above) fetches real elevation data for an AOI
from public, unauthenticated STAC catalogs -- no signup, no API key, no
local software to install. It supports two catalogs today, and each
needs a genuinely different query approach, because STAC catalogs come
in two practically-different flavours:

- **Dynamic STAC APIs** implement the STAC Item Search extension: a
  `POST /search` endpoint that accepts a bbox and does the spatial
  filtering server-side. Fast, and scales to catalogs with millions of
  items.
- **Static (or search-less) STAC catalogs** are just a crawlable tree of
  Catalog → Collection → Item JSON documents with no `/search`
  endpoint at all. Querying means picking a Collection first, then
  fetching its items and filtering by bbox yourself.
`sources.py` has one engine for each, and the product-specific functions
below are thin wrappers around whichever engine fits their catalog.

### PGC (ArcticDEM / REMA): dynamic STAC search

The [Polar Geospatial Center](https://www.pgc.umn.edu) (PGC, University
of Minnesota) publishes ArcticDEM (covers the Arctic, including
Greenland) and REMA (Antarctica) as a fully dynamic, public STAC API at
`https://stac.pgc.umn.edu/api/v1` -- see PGC's own
[STAC access guide](https://www.pgc.umn.edu/guides/stereo-derived-elevation-models/stac-access-static-and-dynamic-api/).
`stac_search()` POSTs a bbox + collection ID and follows pagination;
`arcticdem_mosaic()`/`rema_mosaic()` wrap it with the right collection
naming for each product's mosaic resolutions (2m/10m/32m):

#### Data attribution

ArcticDEM and REMA are published by PGC under **CC BY 4.0** with a
required [acknowledgement policy](https://www.pgc.umn.edu/guides/user-services/acknowledgement-policy/)
— if you use real data fetched via `arcticdem_mosaic()`/`rema_mosaic()`
in a publication, report, or map, you must cite PGC per their policy,
not just this tool. OpenTopography datasets carry their own per-dataset
licensing and citation requirements (`OTDataset.license`, `.citation`,
`.doi`; also written into GeoTIFFs from `terratexture ot fetch`) — check
them before publishing results derived from `opentopography.fetch_dem()`.
```python
from TerraTexture.sources import arcticdem_mosaic, rema_mosaic

# bounds in EPSG:3413 (ArcticDEM's native CRS); covers the Arctic,
# including Greenland
dem, cellsize, transform, crs = arcticdem_mosaic(
    bounds=(-200000, -2300000, 0, -2100000), resolution=32,
)

# bounds in EPSG:4326 for REMA (Antarctica)
dem, cellsize, transform, crs = rema_mosaic(
    bounds=(-70, -75, -65, -73), resolution=32, bbox_crs="EPSG:4326",
)
```

`plot_dem_basemap_luminosity_relief(aoi_bounds=..., dem_product="arcticdem" | "rema")`
uses the same functions under the hood -- see "Draping relief over
basemap imagery" below.

### OpenTopography: every dataset, every product variant

OpenTopography publishes ~280 raster datasets -- global products (SRTM,
COP30, NASADEM, GEBCO, ...) and hundreds of regional lidar surveys -- as
a static STAC catalog (`https://portal.opentopography.org/stac/raster_catalog.json`).
`TerraTexture.opentopography` is built around how that catalog is
actually organised:

```
dataset (collection)  ->  product variants (items)       ->  tiles + a GDAL .vrt mosaic
SONOMA_LIDAR              be  bare-earth DTM                  ESRI grids
                          hh  highest-hit DSM
                          hb  hydro-flattened DTM
                          ia / in / iv  intensity        (not elevation)
                          cd / vh       canopy           (not elevation)
```

The workflow is "what covers my area -> which variants -> fetch":

```python
from TerraTexture import opentopography as ot

aoi = (-121.8, 36.5, -121.6, 36.7)              # lon/lat
for ds in ot.list_datasets(aoi=aoi):            # datasets whose extent covers it
    print(ds.name, "-", ds.title, f"[{ds.license}]")

for p in ot.list_products("SONOMA_LIDAR"):      # variants: code, kind, file format
    print(p.code, p.kind, p.file_format, p.is_elevation)

result = ot.fetch_dem("SRTM_GL1", aoi)          # product="auto": DTM > DEM > DSM
dem, cellsize, transform, crs = result          # unpacks like load_dem_mosaic()
print(result.horizontal_units, result.vertical_units, result.cellsize_m)
print(result.dataset.citation, result.dataset.doi)
```

What `fetch_dem` handles for you:

- **Coverage.** The AOI is checked against the dataset extent, then the
  product's *real footprint polygon* (lidar surveys follow rivers and
  flight lines, so their bboxes are mostly empty), then each tile's bbox.
  Each failure is a specific error rather than an all-NaN array.
- **Every tile format in the catalog.** Cloud Optimized GeoTIFF (most
  products) is read through the product's VRT in one windowed read,
  whether the AOI touches 1 tile or 15,000. ESRI grids (`.adf`), ESRI
  float grids (`.flt`), ERDAS Imagine (`.img`), ASCII grids (`.asc`) and
  `.grd` are supported too -- correct, but slower (tens of seconds to a
  few minutes for a small AOI), since none of them is cloud-optimised.
- **Nodata.** Declared nodata and float sentinels (`±3.4e38`, `1.7e38`)
  become `NaN`.
- **Units are declared, not converted.** `horizontal_units` comes from
  the CRS (`metre`, `US survey foot`, `degree`). No product declares its
  vertical units, so `vertical_units` is inferred (the horizontal unit
  for projected data, metres for lon/lat) and flagged with
  `vertical_units_inferred`; you get a warning when that isn't metres.
  `cellsize_m` is the pixel size in metres, including for lon/lat
  products -- use it for slope/curvature.

Catalog JSON is cached for 7 days under `~/.cache/terratexture/opentopography`
(override with `TERRATEXTURE_CACHE_DIR`, `""` to disable; `refresh=True`
to bypass), so browsing the catalog is only slow the first time.

Via the CLI (`ot` is short for `opentopography`):

```bash
terratexture ot list --aoi -121.8 36.5 -121.6 36.7   # what covers this area?
terratexture ot products SONOMA_LIDAR                 # its variants
terratexture ot fetch SRTM_GL1 -121.8 36.5 -121.6 36.7 --out srtm.tif
terratexture ot fetch SONOMA_LIDAR -122.715 38.435 -122.705 38.445 --product hh --out dsm.tif
```

The GeoTIFF written by `fetch` is tagged with the dataset, product,
license, DOI, citation and vertical units.

#### Checking coverage of the whole catalog

`scripts/check_opentopography_coverage.py` checks the module against the
*live* catalog. Its structure pass validates every collection and item
against the assumptions above (new product codes, file formats, schema
fields...) in ~10 seconds without reading any rasters; its read pass
reads a real AOI, inside the surveyed footprint, from each chosen
product.

Re-reading ~550 known-good products every time would be slow and hard on
OpenTopography's servers, so routine checks are **incremental**: a
manifest records a fingerprint (tiles, VRT, footprint) of every product
that has read successfully, and `--read new` only reads products that
are new or have changed since. Failures aren't recorded, so they're
retried until fixed.

```bash
# routine: structure + only new/changed products (usually none)
uv run python scripts/check_opentopography_coverage.py --read new \
    --manifest scripts/opentopography_manifest.json

uv run python scripts/check_opentopography_coverage.py --read sample   # one read per format x kind
uv run python scripts/check_opentopography_coverage.py --read all      # every product: hours, before a release
```

A GitHub Action (`.github/workflows/opentopography-coverage.yml`) runs
`--read new` weekly and `--read sample` monthly, keeping the manifest in
the Actions cache (falling back to the committed baseline,
`scripts/opentopography_manifest.json`, from a verified full run).

## Your own DEMs: local STAC catalogs

If you produce your own DEMs -- ASTER strip DEMs from
[MMASTER](https://github.com/luc-girod/MMASTER-workflows), drone
surveys, in-house tile archives -- and catalogue them as a **static STAC
on disk**, `TerraTexture.local_stac` reads them like any other source.
Nothing is uploaded and no server is needed.

Every catalog names things differently, so a small **key map** tells
TerraTexture what *your* catalog calls the things it needs (see
[`examples/stac_keys.toml`](examples/stac_keys.toml)):

```toml
[assets]
dem = "DEM"            # asset holding the elevation raster
image = "V123"         # optional per-strip visual product

[order]
by = "datetime"        # where strips overlap, the first valid pixel wins
descending = true      # newest strip on top
```

Check the catalog before using it. Validation runs in two layers:

1. **Is it STAC?** A built-in, offline structural check of the STAC core
   fields, plus full JSON-Schema validation (core + extensions) when a
   schema engine is installed: `rustac` (the Rust stac-rs validator,
   fastest; `--extra stac-rust`) or `stac-valid`, formerly
   `stac-validator` (`--extra stac`).
2. **Is it usable here?** Every item needs the mapped DEM asset (and
   the file must exist), a lon/lat bbox and any properties you mark as
   `required`. A mapped key that no item uses gets a "did you mean?"
   hint, so a typo in the key map is caught straight away.

```bash
terratexture stac validate ~/mmaster/catalog.json --key-map stac_keys.toml
terratexture stac fetch ~/mmaster/catalog.json -50.3 69.0 -49.6 69.3 \
    --key-map stac_keys.toml --datetime 2010-01-01/2015-12-31 --out strips.tif
```

```python
from TerraTexture import local_stac

report = local_stac.validate_local_stac("~/mmaster/catalog.json", key_map="stac_keys.toml")
print(report.summary())          # repeated issues grouped, with counts

dem, cellsize, transform, crs = local_stac.local_stac_dem(
    "~/mmaster/catalog.json",
    bounds=(-50.3, 69.0, -49.6, 69.3),
    datetime="2010-01-01/2015-12-31",
    key_map="stac_keys.toml",
)

# or hand the strips straight to the relief basemap
paths = local_stac.local_stac_dem_paths(catalog, bounds=aoi, key_map="stac_keys.toml")
plot_dem_basemap_luminosity_relief(dem_path=paths)
```

`local_stac_image_paths()` returns the per-strip visual products in the
same priority order as the DEMs.

## Quickstart

```bash
uv run python examples/quickstart.py
```

```python
from TerraTexture.io import load_dem
from TerraTexture.plotting import plot_dem_curvature_softlight

dem, cellsize = load_dem(None)  # synthetic demo DEM
fig, axes, results = plot_dem_curvature_softlight(dem, cellsize=cellsize)
```

Or via the CLI:

```bash
uv run terratexture curvature                       # synthetic demo DEM
uv run terratexture curvature path/to/dem.tif --out relief.png
uv run terratexture basemap path/to/arcticdem_tile.tar.gz --out relief.png
uv run terratexture basemap strip_dem.tif --imagery strip_V123.tif --imagery-bands 3 2 1 \
    --target-crs EPSG:32622 --out strip.png           # your own imagery instead of web tiles
uv run terratexture ot list --aoi -121.8 36.5 -121.6 36.7   # OpenTopography datasets here
uv run terratexture ot fetch SRTM_GL1 -121.8 36.5 -121.6 36.7 --out srtm.tif
```

## Draping relief over basemap imagery

```python
from TerraTexture.basemap import plot_dem_basemap_luminosity_relief

fig, ax, layers = plot_dem_basemap_luminosity_relief(
    dem_path="path/to/15_44_32m_v4.1.tar.gz",   # ArcticDEM mosaic tile, or any GeoTIFF
    out_fig="relief.png",
)

# or, without any local file, straight from PGC's public STAC API --
# aoi_bounds defaults to plain lon/lat (EPSG:4326):
fig, ax, layers = plot_dem_basemap_luminosity_relief(
    aoi_bounds=(-45, 68, -43, 69),   # lon/lat, covers part of Greenland
    dem_product="arcticdem",   # or "rema" for Antarctica
    arcticdem_resolution=32,
    out_fig="relief.png",
)

# aoi_bounds_crs and target_crs are independent -- pass bounds in
# whatever CRS you already have them in, get the DEM back in whatever
# CRS you want, regardless of whether those two match:
fig, ax, layers = plot_dem_basemap_luminosity_relief(
    aoi_bounds=(-200000, -2300000, 0, -2100000),  # already in EPSG:3413
    aoi_bounds_crs="EPSG:3413",
    target_crs="EPSG:3413",
    dem_product="arcticdem",
    arcticdem_resolution=32,
    out_fig="relief.png",
)
```

See `examples/arcticdem_basemap.py` for a runnable version (pass `--dem`
or set `TERRA_TEXTURE_DEMO_TILE`).

### Customizing the basemap and hillshade

`source`, `zoom`, `azimuth`, and `altitude` are ordinary keyword
arguments passed straight through to `contextily.bounds2img()` and the
hillshade calculation respectively -- nothing is hardcoded:

```python
import contextily as ctx
 
fig, ax, layers = plot_dem_basemap_luminosity_relief(
    dem_path="path/to/dem.tif",
    source=ctx.providers.Esri.WorldShadedRelief,  # any contextily/xyzservices provider
    zoom=12,                                       # int, or "auto" (default)
    azimuth=225,                                   # sun direction, degrees (default 315 = NW)
    altitude=30,                                   # sun elevation, degrees (default 45)
    out_fig="relief.png",
)
```

`contextily.providers` has dozens of options nested by family
(`ctx.providers.<Family>.<Variant>`), and some require a personal API
key you'd have to supply yourself (their placeholder value is literally
`"<insert your API key here>"` until you do — including, as of writing,
all of CartoDB's variants). These work with no key or signup at all:

| Provider | Style |
|---|---|
| `Esri.WorldImagery` (default) | Satellite/aerial |
| `Esri.WorldTopoMap` | Topographic |
| `Esri.WorldShadedRelief` | Plain relief shading, no imagery |
| `Esri.WorldTerrain` | Terrain with labels |
| `Esri.NatGeoWorldMap` | National Geographic style |
| `Esri.OceanBasemap` | Bathymetry-focused |
| `OpenStreetMap.Mapnik` | Standard OSM |
| `OpenTopoMap` | Contour-line topographic |

Stadia, Thunderforest, MapBox, MapTiler, and Jawg all require your own
API key (set via the provider object, e.g.
`ctx.providers.Stadia.AlidadeSmooth(api_key="...")`) before they'll
return real tiles.

### Using your own imagery instead of web tiles

Pass `imagery=` to drape your own satellite scenes, orthophotos or
per-strip visual products instead of a contextily basemap. Any
GDAL-readable raster in any CRS works (GeoTIFF, remote COG, JPEG/PNG with
a world file), and contextily isn't needed:

```python
fig, ax, layers = plot_dem_basemap_luminosity_relief(
    dem_path="AST_20100815_Z.tif",
    imagery="AST_20100815_V123.tif",
    imagery_bands=(3, 2, 1),            # ASTER VNIR false colour; None = RGB / bands 1-3
    imagery_attribution="ASTER L1A (c) NASA/METI",
)
```

From the command line:

```bash
terratexture basemap AST_20100815_Z.tif --imagery AST_20100815_V123.tif \
    --imagery-bands 3 2 1 --imagery-stretch 0,4000 \
    --attribution "ASTER L1A (c) NASA/METI" --target-crs EPSG:32622 --out strip.png
```

The imagery is warped onto the DEM grid and converted to RGBA
(`TerraTexture.imagery.load_imagery`), then blended exactly like web
tiles:

- **Bands**: labelled RGB bands are used in the right order; greyscale
  becomes grey; paletted rasters are expanded; `imagery_bands` picks
  any three bands for false colour.
- **Values**: `uint8` is used as-is. `uint16` reflectance or float
  radiance gets a 2-98 % percentile stretch by default
  (`imagery_stretch="minmax"`, `"none"` or a fixed `(low, high)` also
  work).
- **Alpha**: areas outside the imagery's footprint, its nodata / alpha
  pixels and DEM voids are transparent in `layers["final_rgba"]`, which
  is what gets plotted. A strip draped on a larger DEM no longer sits
  in a black frame.

Give a list to mosaic several images: where they overlap, the first one
wins, and a single stretch is shared across all of them so seams stay
consistent.

## Scientific data on relief

`plot_scientific` puts a scientific dataset (elevation change, velocity,
...) on the relief **without washing out its colormap**. Where the data
has values, its colours *replace* the basemap imagery; terrain texture is
then added as gentle lightening / darkening around each colour's own
lightness, so a pale "no change" stays pale and a deep red stays deep
red. Elsewhere you see the normal imagery-draped relief.

The texture is stretched using each dataset's own pixels, so smooth ice
keeps its flow bands and crevasses next to rugged bedrock instead of
being flattened to grey.

```python
from TerraTexture.scientific import plot_scientific

fig, ax, layers = plot_scientific(
    "dhdt_2010_2020.tif",               # GeoTIFF, numpy array, xarray DataArray, Zarr or NetCDF
    dem_path="helheim_dem.tif",         # or aoi_bounds=..., imagery=..., any relief option
    cmap="RdBu", vcenter=0, vmin=-8, vmax=2,
    include="rgi_glaciers.shp",         # only show data on glacier ice
    exclude=debris_mask,                # ...but not here (bool array, raster, polygons)
    nodata=-9999,                       # placeholder values to drop
    label="dh/dt (m/yr)",
)
```

- **Inputs**: numpy arrays (with `transform=` and `crs=`, or already on
  the relief grid), `xarray` DataArrays / Datasets (rioxarray metadata or
  regular x/y coordinates; `variable=` picks from a Dataset), Zarr
  stores, NetCDF files, and any GDAL raster (`band=` for multi-band).
  Large rasters and Zarr cubes are cropped to the map before loading.
- **Masks**: `include=` (show only here) and `exclude=` (never here).
  Each takes a boolean array on the relief grid or the data's own grid,
  an `(array, transform, crs)` tuple, a raster file, a DataArray, or
  polygons: a shapefile / GeoPackage / GeoJSON path, a GeoDataFrame or
  shapely geometries (e.g. RGI outlines).
- **Several datasets**: pass a list of `ScienceLayer`s, each with its own
  colormap, limits, masks and colour bar. Earlier layers win overlaps.
- **Tuning**: `shade_strength` (0-1, default 0.35) sets how strongly
  relief shades the colours; `texture_stretch="scene"` uses the
  whole-scene contrast instead; `shading="soft_light"` is an alternative
  shading mode.
- **Re-use relief**: pass `relief_layers=layers` from an earlier call to
  skip re-fetching the DEM and imagery.

```python
from TerraTexture.scientific import ScienceLayer, plot_scientific

plot_scientific(
    [
        ScienceLayer("dhdt.tif", cmap="RdBu", vcenter=0, include="rgi.shp", label="dh/dt (m/yr)"),
        ScienceLayer("velocity.zarr", variable="v", cmap="viridis", label="speed (m/d)"),
    ],
    relief_layers=layers,
)
```

Install the extras for xarray / Zarr / vector masks with
`uv sync --extra science` (arrays and GeoTIFFs only need `raster`).

## Burning scientific data onto relief

The older approach below *replaces* the data colours' lightness with the
terrain's, which washes out diverging colormaps. Prefer
`plot_scientific` (above) when the colours carry meaning.

```python
from TerraTexture.basemap import add_relief_basemap
from TerraTexture.overlay import burn_data_onto_relief
 
layers = add_relief_basemap(ax, aoi_bounds=my_bounds)
composite, mappable = burn_data_onto_relief(
    layers, dhdt_data, cmap="RdYlBu_r", vmin=-6, vmax=6,
)
ax.imshow(composite, extent=layers["extent"])
```

## License

MIT
