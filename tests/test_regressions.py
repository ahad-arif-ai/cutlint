"""Reproduce the review cases from small, deterministic source videos."""

import subprocess
import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from conftest import _draw_clean_card_frame, _encode_frames_to_mp4
from cutlint.check import run_check
from cutlint.cli import main
from cutlint.compare import run_compare
from cutlint.diff import run_diff
from cutlint.ffmpeg import FFmpegError, extract_frames_by_indices, get_vfr_mode_args, probe_video
from cutlint.presets import PresetError, load_preset, parse_preset_dict


def _ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", *args], check=True, timeout=30)


@pytest.fixture(scope="module")
def samples(tmp_path_factory):
    root = tmp_path_factory.mktemp("regressions")
    blue = Image.new("RGB", (320, 180), "#305080")
    black = Image.new("RGB", blue.size)

    def encode(name, frames, fps=60):
        _encode_frames_to_mp4(frames, root / name, fps=fps, crf=0, audio_mode="none")

    encode("base.mp4", [blue] * 60)
    encode("flash.mp4", [blue, black] + [blue] * 58)
    encode("tail.mp4", [blue] * 60 + [black])
    encode("large.mp4", [blue.resize((640, 360))] * 30, 30)
    encode("fade.mp4", [Image.new("RGB", blue.size, (v,) * 3) for v in range(30, 210, 2)], 30)
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=3",
            "-movflags", "+faststart", "-c:v", "libx264", root / "ok.mp4")
    data = (root / "ok.mp4").read_bytes()
    (root / "partial.mp4").write_bytes(data[:len(data) // 3])
    return root


@pytest.mark.parametrize("command", ["check", "compare", "old", "new"])
def test_incomplete_decode_is_an_error(samples, tmp_path, capsys, command):
    good, bad = str(samples / "ok.mp4"), str(samples / "partial.mp4")
    ref = tmp_path / "ref.png"
    Image.new("RGB", (320, 180)).save(ref)
    args = {
        "check": ["check", bad, "--no-audio-ok"],
        "compare": ["compare", bad, "--ref", str(ref)],
        "old": ["diff", bad, good],
        "new": ["diff", good, bad],
    }
    assert main([*args[command], "--out", str(tmp_path)]) == 2
    assert "partial.mp4" in capsys.readouterr().err
    assert not list(tmp_path.glob("*manifest.json"))


def test_missing_requested_frame_is_an_error(samples):
    with pytest.raises(FFmpegError):
        extract_frames_by_indices(samples / "ok.mp4", [0, 100], None, 160, 90)


@pytest.mark.parametrize("rate", [None, 5])
def test_opening_flash_uses_source_indices(samples, tmp_path, rate):
    report = run_check(samples / "flash.mp4", tmp_path, no_audio_ok=True, fps=rate)
    assert report.status == "FAIL"
    assert next(f for f in report.findings if f.code == "OPENING_BLACK_FRAME").details["frames"] == [1]
    assert (report.frames_scanned == 60) == (rate is None)


def test_native_diff_covers_flash_and_threshold_zero(samples, tmp_path):
    base = samples / "base.mp4"
    diff = run_diff(base, samples / "flash.mp4", tmp_path / "flash")
    assert diff.frames_compared == 60 and diff.changed_frames == 1
    assert diff.segments[0].peak_frame == 1
    assert not run_diff(base, base, tmp_path / "same", threshold=0).has_changes


@pytest.mark.parametrize("reverse", [False, True])
def test_added_or_removed_frame(samples, tmp_path, reverse):
    paths = [samples / "base.mp4", samples / "tail.mp4"]
    if reverse:
        paths.reverse()
    report = run_diff(*paths, tmp_path, fps=60)
    assert report.has_changes
    assert report.unmatched_frames == 1
    assert "unmatched" in (tmp_path / "summary.md").read_text(encoding="utf-8").lower()


def test_resolution_change_reaches_png(samples, tmp_path):
    report = run_diff(samples / "base.mp4", samples / "large.mp4", tmp_path)
    assert report.resolution_changed and report.has_changes and not report.changed_frames
    with Image.open(tmp_path / "diff_strips.png") as im:
        red, green, _ = im.getpixel((1, 0))
        assert red > green  # warning header, never green


def test_fade_is_not_a_hold(samples, tmp_path):
    report = run_check(samples / "fade.mp4", tmp_path, no_audio_ok=True)
    assert report.status == "PASS"


@pytest.mark.parametrize("start", [10, 11])
def test_transient_caption_is_checked_and_shown(tmp_path, start):
    frames = []
    caption = _draw_clean_card_frame(360, 640, .5, bleed_tiktok=True).crop((0, 520, 360, 630))
    for i in range(90):
        im = Image.new("RGB", (360, 640), "#162234")
        ImageDraw.Draw(im).rectangle((50 + i, 240, 90 + i, 320), "orange")
        if start <= i < start + 8:
            im.paste(caption, (0, 520))
        frames.append(im)
    path = _encode_frames_to_mp4(frames, tmp_path / "caption.mp4")
    report = run_check(path, tmp_path, preset=load_preset("tiktok-9x16"), strict=True)
    assert report.status == "FAIL"
    detail = next(f.details for f in report.findings if f.code == "SAFE_ZONE_BLEED")
    assert detail["frames_checked"] == 90
    assert any(start <= i < start + 8 for i in detail["preview_frames"])


def test_edge_swap_changes_structure(tmp_path):
    left = Image.new("RGB", (640, 360), "#666666")
    ImageDraw.Draw(left).rectangle((0, 0, 99, 359), "white")
    left.save(tmp_path / "ref.png")
    right = left.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    path = _encode_frames_to_mp4([right] * 30, tmp_path / "right.mp4", audio_mode="none")
    report = run_compare(path, tmp_path / "ref.png", tmp_path, count=1)
    assert report.avg_structure_similarity_pct < 80
    assert report.frames[0].overall_similarity_pct < 95


def test_broadcast_format_and_audio(samples, tmp_path):
    preset = load_preset("us-broadcast-1080p30")
    path = tmp_path / "loud.mp4"
    _ffmpeg("-i", samples / "large.mp4", "-f", "lavfi", "-i",
            "sine=frequency=1000:duration=1,volume=+1dB", "-c:v", "copy", "-c:a", "aac", path)
    report = run_check(path, tmp_path, preset=preset)
    failures = {f.code for f in report.findings if f.severity == "FAIL"}
    assert {"RESOLUTION_MISMATCH", "FPS_MISMATCH", "LOUDNESS_OUT_OF_RANGE"} <= failures
    guide = load_preset("uk-broadcast-1080p50").zones[1]
    assert guide.to_pixel_box(1920, 1080) == (96, 54, 1824, 1026)


def test_timestamp_gap_detected(samples, tmp_path):
    path = tmp_path / "gap.mp4"
    _ffmpeg("-i", samples / "ok.mp4", "-vf", "select='not(eq(n,45))'", *get_vfr_mode_args("ffmpeg"), path)
    report = run_check(path, tmp_path, strict=True, no_audio_ok=True)
    assert report.video.is_vfr and report.status == "FAIL"
    assert report.frames_scanned == 89
    assert report.video.first_irregular_frame == 45
    assert report.video.timestamps[45] == pytest.approx(46 / 30, abs=0.00001)


def test_display_rotation(samples, tmp_path):
    path = tmp_path / "portrait.mp4"
    help_text = subprocess.check_output(["ffmpeg", "-hide_banner", "-h", "full"])
    if b"-display_rotation" in help_text:
        _ffmpeg("-display_rotation", "90", "-i", samples / "ok.mp4", "-c", "copy", path)
    else:
        _ffmpeg("-i", samples / "ok.mp4", "-metadata:s:v:0", "rotate=90", "-c", "copy", path)
    video = probe_video(path)
    assert (video.width, video.height) == (180, 320)
    assert (video.stored_width, video.stored_height) == (320, 180)


@pytest.mark.parametrize("bad", [
    {"name": "../wrong"}, {"video": "wrong"}, {"audio": []}, {"qa": 3}, {"zones": 2},
    {"video": {"pixel_formats": "yuv420p"}}, {"audio": {"required": "false"}},
    {"qa": {"max_freeze_seconds": 0}}, {"video": {"fps": float("nan")}},
    {"zones": [{"x": float("nan"), "w": .2, "h": .1}]},
])
def test_invalid_preset_sections(bad):
    with pytest.raises(PresetError):
        parse_preset_dict({"name": "test", **bad})


def test_bad_yaml_and_nonfinite_fps_exit_two(tmp_path, capsys):
    file = tmp_path / "bad.yaml"
    file.write_text("name: bad\nvideo: wrong\n")
    assert main(["presets", "preview", str(file), "--out", str(tmp_path)]) == 2
    assert "video" in capsys.readouterr().err
    assert main(["check", "missing.mp4", "--fps", "inf"]) == 2
    assert "--fps" in capsys.readouterr().err


@pytest.mark.parametrize("preset,rate,gain", [
    ("uk-broadcast-1080p50", "50", "-2"),
    ("us-broadcast-1080p30", "30000/1001", "-3"),
])
def test_valid_broadcast_delivery(tmp_path, preset, rate, gain):
    path = tmp_path / "delivery.mp4"
    _ffmpeg("-f", "lavfi", "-i", f"color=blue:size=1920x1080:rate={rate}:d=1",
            "-f", "lavfi", "-i", f"sine=frequency=1000:duration=1,volume={gain}dB",
            "-c:v", "libx264", "-preset", "ultrafast", "-color_range", "tv", "-c:a", "aac", path)
    report = run_check(path, tmp_path, preset=load_preset(preset), strict=True)
    assert report.status == "PASS", report.findings
    assert report.frames_scanned == (50 if rate == "50" else 30)


def test_long_clip_scan_and_sample_coverage(tmp_path):
    base, flash = tmp_path / "base.mp4", tmp_path / "long.mp4"
    _ffmpeg("-f", "lavfi", "-i", "color=blue:size=128x72:rate=30:d=21", "-c:v", "libx264", base)
    _ffmpeg("-i", base, "-vf", "drawbox=color=black:t=fill:enable='eq(n,611)'",
            "-c:v", "libx264", flash)
    report = run_check(flash, tmp_path / "check", no_audio_ok=True)
    assert report.frames_scanned == 630
    black = next(f for f in report.findings if f.code == "BLACK_FLASH")
    assert black.details["runs"][0]["start_frame"] == 611
    report = run_diff(base, flash, tmp_path / "all")
    assert report.frames_compared == 630
    assert report.segments[0].peak_frame == 611
    sampled = run_diff(base, flash, tmp_path / "sample", fps=1)
    assert sampled.frames_compared == 21
    data = json.loads((tmp_path / "sample/diff_manifest.json").read_text())
    assert data["comparison"]["index_basis"] == "source" and data["comparison"]["sampled"] is True
    assert data["status"] == "SAMPLES_MATCH"


def test_one_frame_and_shorter_than_opening_window(tmp_path):
    one = _encode_frames_to_mp4([Image.new("RGB", (180, 320), "blue")],
                                tmp_path / "one.mp4", audio_mode="none")
    out = tmp_path / "out"
    report = run_check(one, out, no_audio_ok=True, preset=load_preset("tiktok-9x16"))
    assert report.frames_scanned == 1 and report.status == "PASS"
    assert run_diff(one, one, out).frames_compared == 1


def test_real_decode_error_after_successful_probe(samples, tmp_path, monkeypatch):
    import cutlint.check as checker

    good = probe_video(samples / "ok.mp4")
    monkeypatch.setattr(checker, "probe_video", lambda _: good)
    with pytest.raises(FFmpegError, match="partial.mp4"):
        checker.run_check(samples / "partial.mp4", tmp_path, no_audio_ok=True)


def test_exit_zero_never_hides_runtime_errors(samples, tmp_path):
    base = str(samples / "base.mp4")
    for other, expected in (("flash.mp4", 0), ("partial.mp4", 2)):
        code = main(["diff", base, str(samples / other), "--out", str(tmp_path / other), "--exit-zero"])
        assert code == expected
