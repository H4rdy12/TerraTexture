"""
Tests for :mod:`TerraTexture.cli` argument wiring.

The plotting functions are replaced with recorders, but every call is
checked against the *real* function's signature, so a renamed or
misspelt keyword (the CLI once passed ``out_png=`` to a function whose
parameter is ``out_fig``) fails here instead of at a user's terminal.

Examples:
    Run just this file::

        pytest tests/test_cli.py -v
"""

from __future__ import annotations

import inspect
from typing import Any

import pytest

from TerraTexture.cli import main


def _recorder(real: Any, captured: dict[str, Any]) -> Any:
    """
    Build a stand-in for ``real`` that records its call.

    Args:
        real (Any): The function being replaced; its signature is enforced.
        captured (dict[str, Any]): Filled with the bound arguments.

    Returns:
        Any: The stand-in.
    """
    def _fake(*args: Any, **kwargs: Any) -> tuple[None, None, dict[str, Any]]:
        # Raises TypeError, as the real call would, for unknown keywords.
        captured.update(inspect.signature(real).bind(*args, **kwargs).arguments)
        return None, None, {}

    return _fake


def test_basemap_command_saves_with_out_fig(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: `terratexture basemap --out` passes out_fig, not out_png."""
    basemap = pytest.importorskip("TerraTexture.basemap")
    captured: dict[str, Any] = {}
    real = basemap.plot_dem_basemap_luminosity_relief
    monkeypatch.setattr(basemap, "plot_dem_basemap_luminosity_relief", _recorder(real, captured))

    main(["basemap", "dem.tif", "--out", "relief.png", "--no-show", "--azimuth", "300"])

    assert captured["dem_path"] == "dem.tif"
    assert captured["out_fig"] == "relief.png"
    assert captured["azimuth"] == 300 and captured["show"] is False


def test_curvature_command_saves_with_out_png(monkeypatch: pytest.MonkeyPatch) -> None:
    """`terratexture curvature --out` still matches plot_dem_curvature_softlight's out_png."""
    plotting = pytest.importorskip("TerraTexture.plotting")
    captured: dict[str, Any] = {}
    real = plotting.plot_dem_curvature_softlight
    monkeypatch.setattr(plotting, "plot_dem_curvature_softlight", _recorder(real, captured))

    main(["curvature", "--out", "curv.png", "--no-show"])

    assert captured["out_png"] == "curv.png" and captured["show"] is False


# ---------------------------------------------------------------------------
# basemap --imagery
# ---------------------------------------------------------------------------

@pytest.fixture
def basemap_call(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Record what `terratexture basemap` passes to the plot function."""
    basemap = pytest.importorskip("TerraTexture.basemap")
    captured: dict[str, Any] = {}
    real = basemap.plot_dem_basemap_luminosity_relief
    monkeypatch.setattr(basemap, "plot_dem_basemap_luminosity_relief", _recorder(real, captured))
    return captured


def test_basemap_imagery_flags_reach_the_plot_function(basemap_call: dict[str, Any]) -> None:
    assert main([
        "basemap", "dem.tif", "--no-show", "--imagery", "a.tif", "b.tif",
        "--imagery-bands", "3", "2", "1", "--imagery-stretch", "minmax", "--attribution", "ASTER",
    ]) == 0
    assert basemap_call["imagery"] == ["a.tif", "b.tif"]
    assert basemap_call["imagery_bands"] == [3, 2, 1]
    assert basemap_call["imagery_stretch"] == "minmax"
    assert basemap_call["imagery_attribution"] == "ASTER"


def test_basemap_without_imagery_uses_web_tiles(basemap_call: dict[str, Any]) -> None:
    main(["basemap", "dem.tif", "--no-show"])
    assert basemap_call["imagery"] is None
    assert basemap_call["imagery_stretch"] == "auto"


def test_basemap_imagery_stretch_accepts_a_fixed_range(basemap_call: dict[str, Any]) -> None:
    main(["basemap", "dem.tif", "--no-show", "--imagery", "a.tif", "--imagery-stretch", "0,4000"])
    assert basemap_call["imagery_stretch"] == (0.0, 4000.0)


@pytest.mark.parametrize("argv", [
    ["--imagery", "a.tif", "--imagery-stretch", "loud"],
    ["--imagery", "a.tif", "--imagery-stretch", "4000,0"],
    ["--imagery-bands", "3", "2", "1"],          # needs --imagery
    ["--attribution", "x"],                      # needs --imagery
])
def test_basemap_bad_imagery_flags_exit_with_usage_error(
    basemap_call: dict[str, Any], argv: list[str], capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as info:
        main(["basemap", "dem.tif", "--no-show", *argv])
    assert info.value.code == 2 and not basemap_call
    assert "error:" in capsys.readouterr().err


def test_basemap_unreadable_imagery_is_one_line_error(tmp_path: Any, capsys: pytest.CaptureFixture[str]) -> None:
    """End to end (no mocks): a bad imagery file gives `error: ...` and exit 2, not a traceback."""
    rasterio = pytest.importorskip("rasterio")
    import numpy as np
    from rasterio.transform import from_origin

    dem = tmp_path / "dem.tif"
    with rasterio.open(
        dem, "w", driver="GTiff", height=20, width=20, count=1, dtype="float32",
        crs="EPSG:32622", transform=from_origin(500000, 7700000, 10, 10),
    ) as dst:
        dst.write(np.random.default_rng(0).random((1, 20, 20), dtype=np.float32) * 100)
    bad = tmp_path / "bad.tif"
    bad.write_bytes(b"not an image")

    code = main([
        "basemap", str(dem), "--no-show", "--target-crs", "EPSG:32622", "--imagery", str(bad),
    ])
    assert code == 2
    assert "Could not read imagery" in capsys.readouterr().err
