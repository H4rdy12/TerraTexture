"""
Tests for :func:`TerraTexture.imagery.to_rgba` (pure numpy, no rasterio).

Covers shape handling (greyscale, channel-first / channel-last colour,
RGBA), every stretch mode, validity masking (the stretch is fitted only
on valid pixels) and argument validation. File reading, warping and the
basemap integration are in ``tests/test_imagery_raster.py``.

Examples:
    Run just this file::

        pytest tests/test_imagery.py -v
"""

from __future__ import annotations

import numpy as np
import pytest

from TerraTexture.imagery import to_rgba


def _rgb_uint8(shape: tuple[int, int] = (6, 8)) -> np.ndarray:
    """A deterministic (H, W, 3) uint8 image."""
    return (np.random.default_rng(0).random(shape + (3,)) * 255).astype(np.uint8)


def test_uint8_rgb_is_scaled_exactly() -> None:
    image = _rgb_uint8()
    rgba = to_rgba(image)
    assert rgba.shape == (6, 8, 4) and rgba.dtype == np.float32
    np.testing.assert_allclose(rgba[..., :3], image / 255, atol=1e-6)
    assert (rgba[..., 3] == 1).all()


def test_channel_first_and_last_agree() -> None:
    image = _rgb_uint8()
    np.testing.assert_array_equal(to_rgba(image), to_rgba(np.moveaxis(image, -1, 0)))


@pytest.mark.parametrize("grey", [np.arange(12, dtype=np.uint8).reshape(3, 4),
                                  np.arange(12, dtype=np.uint8).reshape(1, 3, 4)])
def test_greyscale_becomes_grey_rgb(grey: np.ndarray) -> None:
    rgba = to_rgba(grey)
    assert rgba.shape == (3, 4, 4)
    np.testing.assert_array_equal(rgba[..., 0], rgba[..., 1])
    np.testing.assert_array_equal(rgba[..., 1], rgba[..., 2])


def test_rgba_input_alpha_masks_pixels() -> None:
    image = np.dstack([_rgb_uint8(), np.full((6, 8), 255, np.uint8)])
    image[0, :, 3] = 0
    rgba = to_rgba(image)
    assert (rgba[0, :, 3] == 0).all() and (rgba[0, :, :3] == 0).all()
    assert (rgba[1:, :, 3] == 1).all()


def test_uint16_auto_uses_percentile_stretch() -> None:
    band = np.linspace(1000, 5000, 101, dtype=np.float64).astype(np.uint16).reshape(1, 1, 101)
    rgba = to_rgba(band)
    grey = rgba[0, :, 0]
    assert grey.min() == 0 and grey.max() == 1
    assert (grey[:2] == 0).all() and (grey[-2:] == 1).all()  # 2 % clipped at each end
    assert 0.45 < grey[50] < 0.55


def test_float_in_unit_range_is_left_alone() -> None:
    band = np.array([[0.1, 0.4], [0.7, 0.9]], dtype=np.float32)
    np.testing.assert_allclose(to_rgba(band)[..., 0], band)


def test_float_outside_unit_range_is_stretched() -> None:
    band = np.array([[-5.0, 0.0], [5.0, 10.0]], dtype=np.float32)
    grey = to_rgba(band, stretch="minmax")[..., 0]
    np.testing.assert_allclose(grey, [[0, 1 / 3], [2 / 3, 1]], atol=1e-6)
    assert to_rgba(band)[..., 0].max() == 1  # auto -> percentile


def test_none_divides_integers_by_full_scale() -> None:
    band = np.array([[0, 65535]], dtype=np.uint16)
    np.testing.assert_allclose(to_rgba(band, stretch="none")[..., 0], [[0, 1]])


def test_fixed_range_applies_to_every_band() -> None:
    bands = np.stack([np.full((2, 2), v, dtype=np.float32) for v in (100, 150, 300)])
    rgba = to_rgba(bands, stretch=(100, 200))
    np.testing.assert_allclose(rgba[0, 0, :3], [0, 0.5, 1])


def test_stretch_fitted_only_on_valid_pixels() -> None:
    band = np.array([[10.0, 20.0], [30.0, 1e9]])  # huge outlier in an invalid pixel
    valid = np.array([[True, True], [True, False]])
    rgba = to_rgba(band, valid=valid, stretch="minmax")
    np.testing.assert_allclose(rgba[..., 0], [[0, 0.5], [1, 0]])
    np.testing.assert_array_equal(rgba[..., 3], valid)


def test_nan_pixels_are_invalid() -> None:
    band = np.array([[np.nan, 0.5]], dtype=np.float32)
    rgba = to_rgba(band)
    assert rgba[0, 0, 3] == 0 and rgba[0, 1, 3] == 1


def test_constant_band_is_mid_grey() -> None:
    rgba = to_rgba(np.full((3, 3), 1234, dtype=np.uint16))
    assert (rgba[..., :3] == 0.5).all()


def test_all_invalid_gives_transparent_black() -> None:
    rgba = to_rgba(np.ones((2, 2), np.uint16), valid=np.zeros((2, 2), bool), stretch="percentile")
    assert not rgba.any()


@pytest.mark.parametrize("kwargs, match", [
    ({"bands": np.zeros((2, 2, 2, 2))}, "shape"),
    ({"bands": np.zeros((2, 3, 5))}, "shape"),  # 2 bands, or 5 channels: neither works
    ({"bands": np.zeros((3, 3)), "valid": np.ones((2, 2), bool)}, "valid has shape"),
    ({"bands": np.zeros((3, 3)), "stretch": "gamma"}, "stretch must be"),
    ({"bands": np.zeros((3, 3)), "stretch": (5, 1)}, "low < high"),
    ({"bands": np.zeros((3, 3)), "percentiles": (98, 2)}, "percentiles"),
    ({"bands": np.zeros((3, 3)), "percentiles": (0, 101)}, "percentiles"),
])
def test_bad_arguments_raise(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        to_rgba(**kwargs)
