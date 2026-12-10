# Docs example scenes

The docs' **Examples** page is a scene picker with a zoomable
before/after slider (basemap vs TerraTexture relief). It is built from
two things that are stored differently.

| What | Where | Why |
|---|---|---|
| Scene definitions: how to render each scene, and its title, caption and labels | `docs/examples/scenes.json` (in git) | Small text, reviewed like code |
| Rendered images (WebP) and their sizes and credits | `docs-examples.zip`, attached to a GitHub Release | ~20 MB per render; keeping them out of git stops every re-render growing the repo |

The docs build never needs the network. CI downloads the zip from the
release (see the `docs-python` job in `.github/workflows/checks.yml`) and
passes it to `build_docs.py --examples`. If it's missing, the docs still
build and the scenes show as "Render pending".

## Changing the examples

1. **Edit `scenes.json`.** Each scene has:
   - `render`: where the elevation comes from, plus the basemap. Use one of
     - `"opentopography": {"dataset", "bounds" (lon/lat), "target_crs"}`
     - `"lidar": {...}`: keyword arguments for `TerraTexture.lidar.fetch_lidar_dsm`
       (`source`, `bounds`, `bounds_crs`, `res`, ...)
     - `"local": {"path", "credit"}`: a GeoTIFF in the repo checkout

     Then `"basemap"` (a contextily provider name, e.g. `"Esri.WorldImagery"`),
     and optionally `"relief_strength"`, `"azimuth"` and `"max_zoom"`.
   - `page`: `scenario`, `name`, `chips`, `caption`, `elevation`, `basemap`
     (the text shown on the page).

2. **Render.**
   ```bash
   uv sync --extra basemap --extra lidar
   uv run python examples/gallery.py --list           # scene slugs
   uv run python examples/gallery.py edinburgh        # one scene
   uv run python examples/gallery.py                  # all of them
   ```
   Images go to `docs/examples/build/` (git-ignored), and
   `manifest.json` there records each scene's size and credits. Re-rendering
   one scene keeps the others.

3. **Preview the docs locally.**
   ```bash
   uv run --with pdoc python docs/build_docs.py      # uses docs/examples/build/
   open docs/site/examples.html
   ```

4. **Publish.** Pack the images and upload them as a new release, then
   point CI at it:
   ```bash
   uv run python examples/gallery.py --pack          # -> docs/examples/docs-examples.zip
   gh release create docs-examples-v2 docs/examples/docs-examples.zip \
       --title "Docs example images v2" --notes "Re-rendered example scenes"
   ```
   Change `EXAMPLES_RELEASE` in `.github/workflows/checks.yml` to the new
   tag. Old releases stay available, so any earlier docs build can be
   reproduced.

## Licences

Every image has its basemap and elevation credits stamped on it. They
come from the licence tags TerraTexture writes into each DEM. Only use
elevation data that's open or free to use (see the Datasets page), and
check the basemap provider's terms for static map images.
