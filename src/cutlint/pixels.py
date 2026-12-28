"""Small Pillow helpers shared by the diff engine and its heatmap."""

from __future__ import annotations

from typing import Callable

from PIL import Image, ImageChops


def channel_max(img_rgb: Image.Image) -> Image.Image:
    """Return the strongest of R, G and B per pixel. Grayscale would hide blue changes."""
    r, g, b = img_rgb.split()
    return ImageChops.lighter(ImageChops.lighter(r, g), b)


def spread_5x5(img: Image.Image, pick: Callable[[Image.Image, Image.Image], Image.Image]) -> Image.Image:
    """Apply ImageChops.lighter or darker over a 5x5 window.

    Same result as MaxFilter(5) or MinFilter(5) away from the borders, and many times faster.
    """
    for dx, dy in ((1, 0), (0, 1)):
        two = pick(img, ImageChops.offset(img, dx, dy))
        four = pick(two, ImageChops.offset(two, 2 * dx, 2 * dy))
        five = pick(four, ImageChops.offset(img, 4 * dx, 4 * dy))
        img = ImageChops.offset(five, -2 * dx, -2 * dy)
    return img


def channel_diff(img_a: Image.Image, img_b: Image.Image) -> Image.Image:
    """Return the largest per-channel difference at every pixel of two RGB images."""
    return channel_max(ImageChops.difference(img_a, img_b))
