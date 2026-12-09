import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# Real OpenTopography catalog responses (tile lists trimmed, footprints
# kept as published); see tests/test_opentopography.py.
_OT_RECORDED = Path(__file__).parent / "data" / "opentopography" / "recorded_responses.json"


@pytest.fixture
def paraboloid_dem():
    """A bowl-shaped DEM: z = x^2 + y^2. Analytically, this surface is
    concave everywhere (accumulating flow) with well-defined constant
    curvature signs, which makes it useful for sanity-checking the
    curvature formulas without needing a full closed-form comparison."""
    n, cellsize = 101, 1.0
    half = n // 2
    y, x = np.mgrid[-half:half + 1, -half:half + 1] * cellsize
    dem = (x.astype(float) ** 2 + y.astype(float) ** 2) * 0.01
    return dem, cellsize


@pytest.fixture
def dome_dem():
    """A dome/hill: z = -(x^2 + y^2). Its circular contour lines curve
    away from the peak, so flow genuinely diverges as it moves downhill
    -- unlike a straight ridge (z = -x^2), whose contours are straight
    lines with zero planform curvature everywhere."""
    n, cellsize = 101, 1.0
    half = n // 2
    y, x = np.mgrid[-half:half + 1, -half:half + 1] * cellsize
    dem = -(x.astype(float) ** 2 + y.astype(float) ** 2) * 0.01
    return dem, cellsize


@pytest.fixture
def flat_dem():
    return np.full((50, 50), 100.0), 1.0


class RecordedCatalog:
    """
    Stand-in for ``opentopography._http_get_json`` serving recorded JSON.

    Attributes:
        docs (dict[str, dict[str, Any]]): URL -> document. Tests may add
            or replace entries.
        calls (list[str]): Every URL requested, in order.
    """

    def __init__(self, docs: dict[str, dict[str, Any]]) -> None:
        """
        Create the router.

        Args:
            docs (dict[str, dict[str, Any]]): URL -> document.
        """
        self.docs = docs
        self.calls: list[str] = []

    def __call__(self, url: str) -> dict[str, Any]:
        """
        Serve one document, or raise as a missing URL would.

        Args:
            url (str): Requested URL.

        Returns:
            dict[str, Any]: A deep copy of the recorded document.

        Raises:
            STACError: HTTP 404 for unrecorded URLs.
        """
        from TerraTexture.sources import STACError

        self.calls.append(url)
        if url not in self.docs:
            raise STACError(f"GET {url} returned HTTP 404 Not Found", url=url, status_code=404)
        return json.loads(json.dumps(self.docs[url]))


@pytest.fixture
def catalog(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> RecordedCatalog:
    """
    Route OpenTopography catalog requests to recorded responses.

    Also points the disk cache at a per-test directory and clears the
    in-memory cache, so tests never share state or touch the network.

    Args:
        monkeypatch (pytest.MonkeyPatch): pytest's monkeypatch fixture.
        tmp_path (Path): Per-test directory used as the disk cache.

    Returns:
        RecordedCatalog: The router (inspect ``calls``, edit ``docs``).
    """
    pytest.importorskip("requests")
    from TerraTexture import opentopography as ot

    router = RecordedCatalog(json.loads(_OT_RECORDED.read_text()))
    monkeypatch.setattr(ot, "_http_get_json", router)
    monkeypatch.setenv("TERRATEXTURE_CACHE_DIR", str(tmp_path / "cache"))
    ot._memory_cache.clear()
    yield router
    ot._memory_cache.clear()


# Recorded collections the live catalog lists as "Not Provided". They're
# kept as fixtures because they exercise parsing paths nothing else does
# (ESRI grids, irregular footprints, eight product variants); tests of
# those paths opt in to treating them as open with this fixture.
_UNLICENSED_FIXTURES = ("SONOMA_LIDAR", "AZ12_USFS")


@pytest.fixture
def licensed_fixtures(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Treat the recorded "Not Provided" collections as openly licensed.

    Args:
        monkeypatch (pytest.MonkeyPatch): pytest's monkeypatch fixture.
    """
    from TerraTexture import opentopography as ot

    for name in _UNLICENSED_FIXTURES:
        monkeypatch.setitem(ot.LICENSE_OVERRIDES, name, "CC BY 4.0 (test fixture)")
