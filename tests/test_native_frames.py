"""Frame labels refer to the source, both by default and when analysis runs at half the rate."""

import json
from unittest.mock import patch

import pytest

from PIL import Image

from conftest import _encode_frames_to_mp4
from cutlint import check
from cutlint.cli import main
from cutlint.presets import load_preset
from cutlint.ffmpeg import source_frame
from cutlint.compare import run_compare
from cutlint.diff import run_diff


@pytest.mark.parametrize("rate,last", [(None, 119), (30, 118)])
def test_check_native_flash(high_fps_clips, tmp_path, rate, last):
    _, edited, _ = high_fps_clips
    with (
        patch.object(check, "render_contact_sheet", wraps=check.render_contact_sheet) as sheet,
        patch.object(check, "render_safe_zones_sheet", wraps=check.render_safe_zones_sheet) as zones,
    ):
        report = check.run_check(edited, tmp_path, preset=load_preset("youtube-16x9"), fps=rate)
    for items in (sheet.call_args.kwargs["items"], zones.call_args.kwargs["frames"]):
        assert items
        for item in items:
            assert item["frame"] == round(item["timestamp_sec"] * 60)
            # The black second must still come from the corresponding source frame.
            red = item["image"].getpixel((10, 10))[0]
            assert (red < 20) == (60 <= item["frame"] < 120)
    assert report.sample_fps == (rate or 60)
    data = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    flash = next(f for f in data["findings"] if f["code"] == "BLACK_FLASH")
    run = flash["details"]["runs"][0]
    assert (run["start_frame"], run["end_frame"]) == (60, last)
    assert f"f60..f{last}" in (tmp_path / "summary.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("rate,last", [(None, 119), (30, 118)])
def test_diff_native_segments_and_strips(high_fps_clips, tmp_path, capsys, rate, last):
    original, edited, _ = high_fps_clips
    report = run_diff(original, edited, tmp_path, fps=rate)
    seg = report.segments[0]
    assert (seg.start_frame, seg.end_frame) == (60, last)
    assert seg.peak_max_diff > 240  # Red to black, not capped by the signed difference.
    assert seg.peak_frame == round(seg.peak_sec * 60)
    data = json.loads((tmp_path / "diff_manifest.json").read_text(encoding="utf-8"))
    assert data["selected_strips"]
    for row in data["selected_strips"]:
        assert row["range_label"] == f"f60..f{last}"
        assert row["frame"] == round(row["timestamp_sec"] * 60)
    assert f"f60..f{last}" in (tmp_path / "summary.md").read_text(encoding="utf-8")
    if rate:
        main(["diff", str(original), str(edited), "--fps", str(rate), "--out", str(tmp_path)])
        assert f"f60..f{last}" in capsys.readouterr().out


def test_diff_between_rates_uses_new_video_frames(high_fps_clips, tmp_path):
    original, edited, _ = high_fps_clips
    half = _encode_frames_to_mp4([Image.new("RGB", (320, 180), "red")] * 90, tmp_path / "half.mp4",
                                 fps=30, audio_mode="none")
    seg = run_diff(half, edited, tmp_path / "up").segments[0]
    assert (seg.start_frame, seg.end_frame) == (60, 118)
    seg = run_diff(edited, half, tmp_path / "down").segments[0]
    assert (seg.start_frame, seg.end_frame) == (30, 59)


def test_compare_native_labels(high_fps_clips, tmp_path):
    _, edited, ref = high_fps_clips
    run_compare(edited, ref, tmp_path)
    data = json.loads((tmp_path / "compare_manifest.json").read_text(encoding="utf-8"))
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert data["frames"]
    for row in data["frames"]:
        assert row["frame"] == round(row["timestamp_sec"] * 60)
        assert f"f{row['frame']}" in summary


def test_non_integer_scan_ratio():
    assert source_frame(239, 30, 50) == 398


@pytest.mark.parametrize("rate", [None, 30])
def test_late_freeze_keeps_all_contact_sheet_tiles(late_freeze_clip, tmp_path, rate):
    with patch.object(check, "render_contact_sheet", wraps=check.render_contact_sheet) as sheet:
        report = check.run_check(late_freeze_clip, tmp_path, preset=load_preset("tiktok-9x16"), fps=rate)
    hold = next(f for f in report.findings if f.code == "FROZEN_HOLD").details["holds"][0]
    assert (hold["start_frame"], hold["end_frame"]) == (60, 179)
    items = sheet.call_args.kwargs["items"]
    assert len(items) == 9
    # The middle of the hold is always one of the tiles.
    assert any(item["frame"] in (118, 119, 120) for item in items)


def test_source_frame_falls_back_to_scan_index_for_invalid_rates():
    for sample, source in [(0, 60), (-1, 60), (30, 0), (30, -1)]:
        assert source_frame(7, sample, source) == 7
