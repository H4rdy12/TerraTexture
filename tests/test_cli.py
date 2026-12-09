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
