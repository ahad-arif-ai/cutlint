"""Tests for frame-by-frame visual regression diff (`cutlint diff`)."""

import json
from pathlib import Path

from PIL import Image

from cutlint.diff import run_diff


def test_diff_detects_moved_text_block(synthetic_videos: dict[str, Path], tmp_path: Path) -> None:
    out_dir = tmp_path / "qa-diff"
    report = run_diff(synthetic_videos["diff_v1"], synthetic_videos["diff_v2"], out_dir)

    assert report.has_changes is True
    assert report.changed_frames >= 25
    assert len(report.segments) == 1
    seg = report.segments[0]
    assert 28 <= seg.start_frame <= 32
    assert 58 <= seg.end_frame <= 62

    manifest_path = out_dir / "diff_manifest.json"
    summary_path = out_dir / "summary.md"
    strips_path = out_dir / "diff_strips.png"
    assert manifest_path.is_file()
    assert summary_path.is_file()
    assert strips_path.is_file()

    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert data["status"] == "CHANGED"
    assert data["has_changes"] is True
    assert len(data["segments"]) == 1

    with Image.open(strips_path) as im:
        assert im.width >= 900
        assert im.height >= 300


def test_diff_ignores_h264_reencode_noise(synthetic_videos: dict[str, Path], tmp_path: Path) -> None:
    out_dir = tmp_path / "qa-diff-reenc"
    report = run_diff(synthetic_videos["diff_v1"], synthetic_videos["diff_v1_reenc"], out_dir)

    assert report.has_changes is False
    assert report.changed_frames == 0
    assert report.segments == []
    assert (out_dir / "diff_strips.png").is_file()
    data = json.loads((out_dir / "diff_manifest.json").read_text(encoding="utf-8"))
    assert data["status"] == "IDENTICAL"


def test_diff_handles_fps_timing_mismatch_cleanly(synthetic_videos: dict[str, Path], tmp_path: Path) -> None:
    out_dir = tmp_path / "qa-diff-fps"
    report = run_diff(synthetic_videos["diff_v1"], synthetic_videos["diff_v1_24fps"], out_dir)

    assert report.sample_fps == 24.0
    assert report.frames_compared >= 70
    assert (out_dir / "diff_strips.png").is_file()
    assert (out_dir / "diff_manifest.json").is_file()

