"""
Render the docs' example scenes listed in ``docs/examples/scenes.json``.

For each scene this fetches the elevation data, drapes TerraTexture's
relief over the scene's basemap and writes, into ``--out`` (default
``docs/examples/build/``):

    <slug>_thumb.webp          480 x 360 tile for the scene picker
    <slug>_basemap.webp        the basemap alone, 1400 px  } the slider pair
    <slug>_relief.webp         with TerraTexture's relief   }
    <slug>_basemap_hi.webp     the same pair at 3200 px, loaded only when
    <slug>_relief_hi.webp      a reader zooms in
    manifest.json              image sizes and credits, per scene

Both images in a pair come from the same grid at the same size, so the
page can lay one exactly over the other. Credits (basemap + elevation)
are stamped on every image.

The images are not stored in git. ``--pack`` zips the output folder into
``docs/examples/docs-examples.zip``, which is attached to a GitHub Release
and downloaded by the docs build (see ``docs/examples/README.md``).

Needs the ``basemap`` and ``lidar`` extras and network access
(OpenTopography, the lidar archives in :mod:`TerraTexture.lidar`, web
tiles). No API keys. The lidar scenes stream a few hundred MB each.

    uv sync --extra basemap --extra lidar
    uv run python examples/gallery.py                      # every scene
    uv run python examples/gallery.py edinburgh fuji       # just these
    uv run python examples/gallery.py --list               # scene slugs
    uv run python examples/gallery.py --pack               # zip the output for a release
"""

from __future__ import annotations

import argparse
import datetime
import json
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import contextily as cx
import matplotlib
import matplotlib.font_manager

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import rasterio  # noqa: E402
from PIL import Image  # noqa: E402
from rasterio.enums import Resampling  # noqa: E402
from rasterio.warp import reproject, transform_bounds  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

from TerraTexture import opentopography as ot  # noqa: E402
from TerraTexture.basemap import plot_dem_basemap_luminosity_relief  # noqa: E402
from TerraTexture.io import dem_credit_tags  # noqa: E402
from TerraTexture.lidar import fetch_lidar_dsm  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
SCENES_FILE = REPO_ROOT / "docs" / "examples" / "scenes.json"
DEFAULT_OUT = REPO_ROOT / "docs" / "examples" / "build"
PACK_FILE = REPO_ROOT / "docs" / "examples" / "docs-examples.zip"

# Render grid: DEMs coarser than this are resampled up to it (cubic, then
# lightly smoothed) so the basemap is fetched at a matching tile zoom.
TARGET_SIDE = 3200
# Longest side of the slider pair, and of the zoom pair.
WEB_SIDE = 1400
HI_SIDE = 3200
THUMB_SIZE = (480, 360)  # 4:3, matches the picker tiles
WEBP_QUALITY = 80

# Providers that ask for at most 2 parallel connections.
_POLITE_PROVIDERS = ("OpenTopoMap", "OpenStreetMap")


def load_scenes(path: Path = SCENES_FILE) -> list[dict[str, Any]]:
    """The scene list from ``scenes.json``."""
    return json.loads(path.read_text(encoding="utf-8"))["scenes"]


def _provider(name: str) -> Any:
    """A contextily provider from its dotted name, e.g. ``"Esri.WorldImagery"``."""
    return cx.providers.query_name(name)


# ---------------------------------------------------------------------------
# Elevation
# ---------------------------------------------------------------------------

def _fetch_dem(render: dict[str, Any], out: Path) -> tuple[Path, str]:
    """Write the scene's DEM to ``out`` (tagged with its credit); return (path, label)."""
    if "opentopography" in render:
        spec = render["opentopography"]
        result = ot.fetch_dem(spec["dataset"], tuple(spec["bounds"]), target_crs=spec.get("target_crs"))
        dem = np.asarray(result.dem, dtype="float32")
        with rasterio.open(
            out, "w", driver="GTiff", height=dem.shape[0], width=dem.shape[1], count=1,
            dtype="float32", crs=result.crs, transform=result.transform, nodata=np.nan,
        ) as dst:
            dst.write(dem, 1)
            dst.update_tags(**dem_credit_tags(result.dataset.license, result.dataset.attribution))
        return out, f"{result.dataset.name}/{result.product.code}"

    if "lidar" in render:
        spec = dict(render["lidar"])
        spec["bounds"] = tuple(spec["bounds"])
        fetch_lidar_dsm(**spec, out_tif=out)
        return out, f"lidar:{spec['source']} @ {spec.get('res', 'native')} m"

    if "local" in render:
        spec = render["local"]
        src = REPO_ROOT / spec["path"]
        with rasterio.open(src) as s:
            profile, data, tags = s.profile, s.read(1), s.tags()
        with rasterio.open(out, "w", **profile) as dst:
            dst.write(data, 1)
            dst.update_tags(**tags)
            if spec.get("credit") and "TT_DEM_ATTRIBUTION" not in tags:
                dst.update_tags(**dem_credit_tags(spec.get("license", ""), spec["credit"]))
        return out, src.name

    raise ValueError("render needs one of 'opentopography', 'lidar' or 'local'")


def _upsample(src_path: Path, dst_path: Path, target_side: int) -> Path:
    """
    Cubic-resample a DEM so its longest side is about ``target_side``, then
    smooth lightly. Curvature is a second derivative, so it picks up the
    source grid's cell edges in a cubic-resampled DEM as a blocky pattern; a
    Gaussian about half a source cell wide removes that without adding detail
    the source never had. Returns ``src_path`` if it's already that big.
    """
    with rasterio.open(src_path) as src:
        scale = target_side / max(src.shape)
        if scale <= 1:
            return src_path
        height, width = round(src.height * scale), round(src.width * scale)
        transform = src.transform * src.transform.scale(src.width / width, src.height / height)
        dem = np.full((height, width), np.nan, dtype="float32")
        reproject(
            rasterio.band(src, 1), dem, dst_transform=transform, dst_crs=src.crs,
            dst_nodata=np.nan, resampling=Resampling.cubic,
        )
        valid = np.isfinite(dem)
        filled = np.where(valid, dem, np.nanmean(dem))
        dem = np.where(valid, gaussian_filter(filled, sigma=0.6 * scale), np.nan).astype("float32")
        tags = src.tags()
        profile = src.profile | {
            "height": height, "width": width, "transform": transform,
            "dtype": "float32", "nodata": np.nan, "driver": "GTiff",
        }
    with rasterio.open(dst_path, "w", **profile) as dst:
        dst.write(dem, 1)
        dst.update_tags(**tags)
    return dst_path


def _zoom_for(dem_path: Path, provider: Any, target_side: int) -> int:
    """Tile zoom giving about ``target_side`` px across the DEM, capped at the provider's max."""
    with rasterio.open(dem_path) as src:
        west, south, east, north = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
        px = max(src.shape)
    # Web-mercator width of the area at zoom z is span * 256 * 2**z.
    span_x = (east - west) / 360
    mercator_y = [np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)) for lat in (south, north)]
    span = max(span_x, abs(mercator_y[1] - mercator_y[0]) / (2 * np.pi))
    zoom = int(np.ceil(np.log2(min(target_side, px) / (256 * span))))
    return max(0, min(zoom, int(provider.get("max_zoom", 19))))


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------

def _to_image(arr: np.ndarray) -> Image.Image:
    img = np.clip(np.nan_to_num(arr[..., :3], nan=0.0), 0, 1)
    return Image.fromarray((img * 255).astype("uint8"))


def _fit(im: Image.Image, side: int) -> Image.Image:
    if max(im.size) <= side:
        return im
    ratio = side / max(im.size)
    return im.resize((round(im.width * ratio), round(im.height * ratio)), Image.LANCZOS)


def _stamp_credit(im: Image.Image, credit: str) -> Image.Image:
    """Credit line in the bottom-left corner, wrapped to the image width."""
    import textwrap

    from PIL import ImageDraw, ImageFont

    size = max(10, round(im.width * 0.011))
    # DejaVu Sans ships with matplotlib and covers the accents and macrons
    # in credits (e.g. "Toitū Te Whenua"); Pillow's built-in font doesn't.
    font = ImageFont.truetype(matplotlib.font_manager.findfont("DejaVu Sans"), size)
    text = "\n".join(textwrap.wrap(credit, max(20, int(im.width * 0.96 / (size * 0.55)))))
    overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    pad, spacing = round(size * 0.4), round(size * 0.25)
    _, top, right, bottom = draw.multiline_textbbox((0, 0), text, font=font, spacing=spacing)
    x, y = pad * 2, im.height - (bottom - top) - pad * 3
    draw.rectangle((x - pad, y - pad + top, x + right + pad, y + bottom + pad), fill=(0, 0, 0, 140))
    draw.multiline_text((x, y), text, font=font, fill=(255, 255, 255, 255), spacing=spacing)
    return Image.alpha_composite(im.convert("RGBA"), overlay).convert("RGB")


def _thumbnail(im: Image.Image) -> Image.Image:
    """Centre crop to the picker's 4:3 tile."""
    w, h = im.size
    target = THUMB_SIZE[0] / THUMB_SIZE[1]
    if w / h > target:
        cw, ch = round(h * target), h
    else:
        cw, ch = w, round(w / target)
    left, top = (w - cw) // 2, (h - ch) // 2
    return im.crop((left, top, left + cw, top + ch)).resize(THUMB_SIZE, Image.LANCZOS)


def _save(im: Image.Image, path: Path) -> None:
    im.save(path, "WEBP", quality=WEBP_QUALITY, method=6)


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------

def render(scene: dict[str, Any], out_dir: Path, tile_cache: str) -> dict[str, Any]:
    """Render one scene; return its manifest entry."""
    slug, render_spec = scene["slug"], scene["render"]
    provider = _provider(render_spec["basemap"])

    with tempfile.TemporaryDirectory() as tmp:
        dem_path, label = _fetch_dem(render_spec, Path(tmp) / f"{slug}.tif")
        dem_path = _upsample(dem_path, Path(tmp) / f"{slug}_up.tif", TARGET_SIDE)
        zoom = _zoom_for(dem_path, provider, TARGET_SIDE)
        if render_spec.get("max_zoom") is not None:
            zoom = min(zoom, int(render_spec["max_zoom"]))

        fig, _, layers = plot_dem_basemap_luminosity_relief(
            dem_path=dem_path,
            source=provider,
            zoom=zoom,
            relief_strength=render_spec.get("relief_strength", 1.0),
            azimuth=render_spec.get("azimuth", 315),
            show=False,
            tile_cache_dir=tile_cache,
            tile_connections=2 if provider.get("name", "").startswith(_POLITE_PROVIDERS) else 8,
        )
        plt.close(fig)

    credit = layers["attribution"] or ""
    imagery_credit = getattr(provider, "attribution", None) or ""
    relief, basemap = _to_image(layers["final"]), _to_image(layers["basemap"])

    _save(_thumbnail(relief), out_dir / f"{slug}_thumb.webp")
    sizes = {}
    for suffix, side in (("", WEB_SIDE), ("_hi", HI_SIDE)):
        r, b = _fit(relief, side), _fit(basemap, side)
        _save(_stamp_credit(r, credit) if credit else r, out_dir / f"{slug}_relief{suffix}.webp")
        _save(_stamp_credit(b, imagery_credit) if imagery_credit else b, out_dir / f"{slug}_basemap{suffix}.webp")
        sizes[suffix or "web"] = list(r.size)

    print(f"{slug:<14} {label:<36} grid {layers['shape']}  zoom {zoom}")
    return {
        "width": sizes["web"][0], "height": sizes["web"][1],
        "hi_width": sizes["_hi"][0], "hi_height": sizes["_hi"][1],
        "credit": credit,
        "source": label,
        "rendered": datetime.date.today().isoformat(),
    }


def _read_manifest(out_dir: Path) -> dict[str, Any]:
    path = out_dir / "manifest.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"scenes": {}}


def pack(out_dir: Path, zip_path: Path = PACK_FILE) -> Path:
    """Zip the rendered images and manifest for a GitHub Release."""
    files = sorted(p for p in out_dir.iterdir() if p.suffix in (".webp", ".json"))
    if not any(p.name == "manifest.json" for p in files):
        raise SystemExit(f"No manifest.json in {out_dir}; render some scenes first.")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:  # WebP is already compressed
        for p in files:
            zf.write(p, p.name)
    print(f"Packed {len(files)} files ({zip_path.stat().st_size / 1e6:.1f} MB) -> {zip_path}")
    return zip_path


def main() -> None:
    scenes = load_scenes()
    slugs = [s["slug"] for s in scenes]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenes", nargs="*", help=f"slugs to render (default all): {', '.join(slugs)}")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output folder (default: docs/examples/build)")
    parser.add_argument("--tile-cache", default=str(Path(tempfile.gettempdir()) / "terratexture_tiles"))
    parser.add_argument("--list", action="store_true", help="list the scene slugs and exit")
    parser.add_argument("--pack", action="store_true", help="zip --out into docs/examples/docs-examples.zip "
                                                            "(after rendering any scenes named)")
    args = parser.parse_args()

    if args.list:
        for s in scenes:
            print(f"{s['slug']:<14} {s['page']['name']}")
        return

    unknown = set(args.scenes) - set(slugs)
    if unknown:
        parser.error(f"unknown scene(s): {', '.join(sorted(unknown))}; see --list")

    args.out.mkdir(parents=True, exist_ok=True)
    wanted = args.scenes or ([] if args.pack else slugs)
    if wanted:
        manifest = _read_manifest(args.out)
        for scene in scenes:
            if scene["slug"] in wanted:
                manifest["scenes"][scene["slug"]] = render(scene, args.out, args.tile_cache)
                # Write after every scene, so an interrupted run keeps what finished.
                (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    if args.pack:
        pack(args.out)


if __name__ == "__main__":
    main()
