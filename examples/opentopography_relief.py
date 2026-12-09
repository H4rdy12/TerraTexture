"""
OpenTopography -> curvature + soft-lit relief, end to end.

Finds what OpenTopography has over an area, shows a dataset's product
variants, fetches the best elevation product and renders it. Needs the
`raster` extra (rasterio) and network access; no API key.

    python examples/opentopography_relief.py
"""

from TerraTexture import opentopography as ot
from TerraTexture.plotting import plot_dem_curvature_softlight

# Monterey Bay, California (min_lon, min_lat, max_lon, max_lat).
AOI = (-121.8, 36.5, -121.6, 36.7)

if __name__ == "__main__":
    print("Datasets covering the AOI:")
    for dataset in ot.list_datasets(aoi=AOI):
        print(f"  {dataset.name:<18} {dataset.title}")

    print("\nSRTM_GL1 products:")
    for product in ot.list_products("SRTM_GL1"):
        print(f"  {product.code:<6} {product.kind:<6} {product.file_format:<8} {product.n_tiles} tiles")

    result = ot.fetch_dem("SRTM_GL1", AOI)
    print(
        f"\nRead {result.dem.shape} via {result.read_method}: "
        f"{result.cellsize:g} {result.horizontal_units} pixels (~{result.cellsize_m:.1f} m), "
        f"elevations in {result.vertical_units}"
        + (" (inferred)" if result.vertical_units_inferred else "")
    )

    # SRTM is in lon/lat, so pass the metric cell size for slope/curvature.
    plot_dem_curvature_softlight(
        result.dem, cellsize=result.cellsize_m, out_png="opentopography_relief.png", show=False,
    )
    print("Saved opentopography_relief.png")
    print(f"Cite: {result.dataset.citation}  ({result.dataset.doi})")
