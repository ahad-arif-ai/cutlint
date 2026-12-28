"""Tests for deterministic QA checks (`cutlint check`)."""

import json
from pathlib import Path

from PIL import Image

from cutlint.check import run_check
from cutlint.presets import load_preset


def test_check_passes_on_clean_video(synthetic_videos: dict[str, Path], tmp_path: Path) -> None:
    out_dir = tmp_path / "qa-clean"
    preset = load_preset("youtube-16x9")
    report = run_check(synthetic_videos["clean_16x9"], out_dir, preset=preset)

    assert report.fail_count == 0
    assert report.status == "PASS"
    assert (out_dir / "manifest.json").is_file()
    assert (out_dir / "summary.md").is_file()
    assert (out_dir / "contact_sheet.png").is_file()
    assert (out_dir / "safe_zones.png").is_file()

    with Image.open(out_dir / "contact_sheet.png") as im:
        assert im.width >= 1000
    with Image.open(out_dir / "safe_zones.png") as im:
        assert im.width >= 1000


def test_check_catches_all_intentional_bugs(synthetic_videos: dict[str, Path], tmp_path: Path) -> None:
    out_dir = tmp_path / "qa-buggy"
    preset = load_preset("tiktok-9x16")
    report = run_check(synthetic_videos["buggy_9x16"], out_dir, preset=preset)

    codes = {f.code for f in report.findings}
    assert report.status == "FAIL"
    assert "OPENING_BLACK_FRAME" in codes
    assert "FROZEN_HOLD" in codes
    assert "AUDIO_CLIPPING" in codes
    assert "SAFE_ZONE_BLEED" in codes

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "FAIL"
    assert manifest["counts"]["fail"] >= 3
    assert manifest["preset"] == "tiktok-9x16"

    # Safe-zone bleed should be evaluated across all non-black contact-sheet frames (consistent badges)
    bleed_finding = next(f for f in report.findings if f.code == "SAFE_ZONE_BLEED")
    assert bleed_finding.details["frames_checked"] == 90
    caption = next(z for z in bleed_finding.details["zones"] if z["zone_id"] == "bottom_caption")
    # Every non-black frame in buggy_9x16 (3..89) has caption bleed, reported as one range
    assert caption["frames_flagged"] == 87
    assert [(r["start_frame"], r["end_frame"]) for r in caption["ranges"]] == [(3, 89)]


def test_ffmpeg_vfr_flag_fallback_for_ffmpeg_4(monkeypatch) -> None:
    import subprocess
    from cutlint import ffmpeg as ff

    ff.get_vfr_mode_args.cache_clear()

    def _fake_old_ffmpeg(*args, **kwargs):
        return subprocess.CompletedProcess(args[0], 0, stdout="-vsync parameter\n", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_old_ffmpeg)
    assert ff.get_vfr_mode_args("fake-ffmpeg-4") == ("-vsync", "0")

    def _fake_new_ffmpeg(*args, **kwargs):
        return subprocess.CompletedProcess(args[0], 0, stdout="-fps_mode parameter\n", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_new_ffmpeg)
    assert ff.get_vfr_mode_args("fake-ffmpeg-6") == ("-fps_mode", "vfr")
    ff.get_vfr_mode_args.cache_clear()


def test_check_missing_audio_behavior(synthetic_videos: dict[str, Path], tmp_path: Path) -> None:
    preset = load_preset("youtube-16x9")
    rep_fail = run_check(synthetic_videos["no_audio"], tmp_path / "no-audio-fail", preset=preset)
    assert "MISSING_AUDIO" in {f.code for f in rep_fail.findings}
    assert rep_fail.status == "FAIL"

    rep_ok = run_check(
        synthetic_videos["no_audio"], tmp_path / "no-audio-ok", preset=preset, no_audio_ok=True
    )
    assert "AUDIO_SKIPPED" in {f.code for f in rep_ok.findings}
    assert rep_ok.fail_count == 0
