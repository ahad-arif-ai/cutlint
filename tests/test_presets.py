"""Tests for YAML preset discovery, schema validation, and preview rendering."""

from pathlib import Path

import pytest
from PIL import Image

from cutlint.presets import PresetError, list_presets, load_preset, parse_preset_dict
from cutlint.render.safe_zones import render_preset_preview

EXPECTED_STARTER_PRESETS = {
    "tiktok-9x16",
    "instagram-reels-9x16",
    "youtube-shorts-9x16",
    "youtube-16x9",
    "uk-broadcast-1080p50",
    "us-broadcast-1080p30",
}


def test_all_five_starter_presets_discovered() -> None:
    presets = list_presets()
    names = {p.name for p in presets}
    assert EXPECTED_STARTER_PRESETS.issubset(names)


def test_uk_broadcast_spec_values() -> None:
    preset = load_preset("uk-broadcast-1080p50")
    assert preset.video.fps == 50.0
    assert preset.audio.target_lufs == -23.0
    assert preset.audio.max_true_peak_dbtp == -1.0
    zone_ids = {z.id for z in preset.zones}
    assert {"action_safe", "title_safe"}.issubset(zone_ids)


def test_us_broadcast_spec_values() -> None:
    preset = load_preset("us-broadcast-1080p30")
    assert preset.video.fps == 29.97
    assert preset.audio.target_lufs == -24.0
    assert preset.audio.lufs_tolerance == 2.0
    assert preset.audio.max_true_peak_dbtp == -2.0
    zone_ids = {z.id for z in preset.zones}
    assert {"action_safe", "title_safe"}.issubset(zone_ids)


def test_invalid_preset_coordinates_rejected() -> None:
    with pytest.raises(PresetError):
        parse_preset_dict(
            {
                "name": "bad-zone",
                "zones": [{"id": "oob", "x": 0.8, "y": 0.0, "w": 0.5, "h": 0.2}],
            }
        )


def test_unknown_preset_gives_helpful_error() -> None:
    with pytest.raises(PresetError, match="Available presets"):
        load_preset("does-not-exist-999")


def test_preset_preview_renders_valid_png(tmp_path: Path) -> None:
    for name in ("tiktok-9x16", "uk-broadcast-1080p50"):
        preset = load_preset(name)
        out_png = tmp_path / f"{name}.png"
        render_preset_preview(preset, out_png)
        assert out_png.is_file()
        with Image.open(out_png) as im:
            assert im.width >= 800
            assert im.height >= 400
