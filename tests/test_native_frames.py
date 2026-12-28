"""Frame labels refer to the source even when analysis runs at half the rate."""

import json
from unittest.mock import patch

from cutlint import check
from cutlint.presets import load_preset
from cutlint.ffmpeg import source_frame
from cutlint.compare import run_compare
from cutlint.diff import run_diff


def test_check_native_flash(high_fps_clips, tmp_path):
    _, edited, _ = high_fps_clips
    with (
        patch.object(check, "render_contact_sheet", wraps=check.render_contact_sheet) as sheet,
        patch.object(check, "render_safe_zones_sheet", wraps=check.render_safe_zones_sheet) as zones,
    ):
        report = check.run_check(edited, tmp_path, preset=load_preset("youtube-16x9"))
    for items in (sheet.call_args.kwargs["items"], zones.call_args.kwargs["frames"]):
        assert items
        for item in items:
            assert item["frame"] == round(item["timestamp_sec"] * 60)
            # The black second must still come from the corresponding scan index.
            red = item["image"].getpixel((10, 10))[0]
            assert (red < 20) == (60 <= item["frame"] < 120)
    assert report.sample_fps == 30
    data = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    flash = next(f for f in data["findings"] if f["code"] == "BLACK_FLASH")
    run = flash["details"]["runs"][0]
    assert (run["start_frame"], run["end_frame"]) == (60, 118)
    assert "f60..f118" in (tmp_path / "summary.md").read_text(encoding="utf-8")


def test_diff_native_segments_and_strips(high_fps_clips, tmp_path):
    original, edited, _ = high_fps_clips
    report = run_diff(original, edited, tmp_path)
    seg = report.segments[0]
    assert (seg.start_frame, seg.end_frame) == (60, 118)
    assert seg.peak_frame == round(seg.peak_sec * 60)
    data = json.loads((tmp_path / "diff_manifest.json").read_text(encoding="utf-8"))
    assert data["selected_strips"]
    for row in data["selected_strips"]:
        assert row["range_label"] == "f60..f118"
        assert row["frame"] == round(row["timestamp_sec"] * 60)
    assert "f60..f118" in (tmp_path / "summary.md").read_text(encoding="utf-8")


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


def test_late_freeze_keeps_all_contact_sheet_tiles(late_freeze_clip, tmp_path):
    with patch.object(check, "render_contact_sheet", wraps=check.render_contact_sheet) as sheet:
        report = check.run_check(late_freeze_clip, tmp_path)
    hold = next(f for f in report.findings if f.code == "FROZEN_HOLD").details["holds"][0]
    assert (hold["start_frame"], hold["end_frame"]) == (60, 178)
    items = sheet.call_args.kwargs["items"]
    assert len(items) == 9
    # Scan indices 30..89 have midpoint 59, labelled as source frame 118.
    assert any(item["frame"] == 118 for item in items)


def test_source_frame_falls_back_to_scan_index_for_invalid_rates():
    for sample, source in [(0, 60), (-1, 60), (30, 0), (30, -1)]:
        assert source_frame(7, sample, source) == 7
