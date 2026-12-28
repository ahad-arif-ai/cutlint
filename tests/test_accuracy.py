"""Verdicts that used to be wrong: real changes called identical, and good videos called broken."""

import json
import subprocess

import pytest
from PIL import Image, ImageChops, ImageDraw

from conftest import _encode_frames_to_mp4
from cutlint.check import run_check
from cutlint.cli import main
from cutlint.diff import run_diff
from cutlint.ffmpeg import probe_video
from cutlint.presets import list_presets, load_preset
from cutlint.render.diff_strip import make_amplified_heatmap
from cutlint.render.theme import load_font

NAVY = "#101828"
BLUE = (20, 40, 200)


def _ffmpeg(*args):
    subprocess.run(["ffmpeg", "-y", "-v", "error", *map(str, args)], check=True, timeout=60)


def _text(im, xy, text, size, fill="white"):
    ImageDraw.Draw(im).text(xy, text, font=load_font(size), fill=fill, anchor="mm")
    return im


def _pricing(i, price="$49", card=BLUE, lift=0):
    im = Image.new("RGB", (1280, 720), NAVY)
    draw = ImageDraw.Draw(im)
    draw.rounded_rectangle((120, 120, 620, 420), 24, fill=card)
    draw.rectangle((200 + i * 8, 500, 290 + i * 8, 590), fill="orange")
    _text(im, (370, 230), "Pro plan", 56)
    _text(im, (370, 330), f"{price} / month", 44)
    return Image.eval(im, lambda v: min(255, v + lift)) if lift else im


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    root = tmp_path_factory.mktemp("accuracy")

    def encode(name, frames, **options):
        _encode_frames_to_mp4(frames, root / f"{name}.mp4", **options)

    count = range(20)
    encode("base", [_pricing(i) for i in count])
    encode("price", [_pricing(i, price="$46") for i in count])
    encode("price_brief", [_pricing(i, price="$46" if 8 <= i < 16 else "$49") for i in count])
    encode("navy", [_pricing(i, card=(20, 40, 90)) for i in count])
    encode("purple", [_pricing(i, card=(65, 40, 200)) for i in count])
    encode("brighter", [_pricing(i, lift=15) for i in count])
    encode("reencoded", [_pricing(i) for i in count], crf=33)
    encode("no_audio", [_pricing(i) for i in count], audio_mode="none")
    encode("muted", [_pricing(i) for i in count], audio_mode="silent")
    return root


# --- diff: picture ---------------------------------------------------------------------------


@pytest.mark.parametrize("name,signal", [
    ("price", "small_detail"),
    ("navy", "area"),
    ("purple", "area"),
    ("brighter", "color_or_exposure"),
])
def test_visible_change_is_never_identical(clips, tmp_path, name, signal):
    report = run_diff(clips / "base.mp4", clips / f"{name}.mp4", tmp_path)
    assert report.has_changes and report.changed_frames == 20
    assert signal in report.segments[0].detected_by
    data = json.loads((tmp_path / "diff_manifest.json").read_text(encoding="utf-8"))
    assert (data["status"], data["visual_status"], data["audio_status"]) == ("CHANGED", "CHANGED", "MATCH")


def test_small_edit_is_located(clips, tmp_path):
    segment = run_diff(clips / "base.mp4", clips / "price_brief.mp4", tmp_path).segments[0]
    assert (segment.start_frame, segment.end_frame) == (8, 15)
    x1, y1, x2, y2 = segment.bbox_norm
    # The digit, and nothing else on the card.
    assert 0.15 < x1 < x2 < 0.35 and 0.40 < y1 < y2 < 0.52
    assert x2 - x1 < 0.04


def test_small_edit_ignores_the_area_threshold(clips):
    out = clips / "threshold"
    assert run_diff(clips / "base.mp4", clips / "price.mp4", out, threshold=0.5).has_changes


def test_heavy_reencode_is_still_identical(clips, tmp_path):
    report = run_diff(clips / "base.mp4", clips / "reencoded.mp4", tmp_path)
    assert not report.has_changes and not report.audio.changed


@pytest.mark.parametrize("encoder", [
    ["-c:v", "libx264", "-crf", "35", "-preset", "ultrafast"],
    ["-c:v", "libx264", "-crf", "30"],
])
@pytest.mark.parametrize("source", ["testsrc2=size=1280x720:rate=30:d=1", "gradients=size=1280x720:rate=30:d=1:seed=4,noise=alls=12:allf=t"])
def test_detailed_footage_reencode_is_identical(tmp_path, source, encoder):
    master, copy = tmp_path / "master.mp4", tmp_path / "copy.mp4"
    _ffmpeg("-f", "lavfi", "-i", source, "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", master)
    _ffmpeg("-i", master, *encoder, copy)
    assert not run_diff(master, copy, tmp_path / "out").has_changes


@pytest.mark.parametrize("name", ["price", "navy", "purple", "brighter", "reencoded", "muted"])
def test_heatmap_and_badge_agree(clips, tmp_path, monkeypatch, name):
    import cutlint.render.diff_strip as strip

    highlighted, badges = [], []
    draw_header = strip.draw_header

    def heatmap(old, new, noise_floor, changed=True):
        image = make_amplified_heatmap(old, new, noise_floor, changed=changed)
        r, g, b = image.split()
        highlighted.append(ImageChops.difference(r, b).getbbox() is not None)
        return image

    def header(*args, **options):
        badges.append((options["pill_text"], options["pill_kind"]))
        return draw_header(*args, **options)

    monkeypatch.setattr(strip, "make_amplified_heatmap", heatmap)
    monkeypatch.setattr(strip, "draw_header", header)
    report = run_diff(clips / "base.mp4", clips / f"{name}.mp4", tmp_path)
    assert highlighted and all(shown == bool(report.changed_frames) for shown in highlighted)
    assert badges[0][1] == ("warn" if report.has_changes else "pass")
    if name == "muted":
        assert badges[0][0] == "AUDIO CHANGED"


# --- diff: audio -----------------------------------------------------------------------------


@pytest.mark.parametrize("old,new,words", [
    ("base", "no_audio", "removed"),
    ("no_audio", "base", "added"),
    ("base", "muted", "now silent"),
])
def test_missing_or_muted_audio_is_a_change(clips, tmp_path, capsys, old, new, words):
    assert main(["diff", str(clips / f"{old}.mp4"), str(clips / f"{new}.mp4"), "--out", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "IDENTICAL" not in out and words in out
    data = json.loads((tmp_path / "diff_manifest.json").read_text(encoding="utf-8"))
    assert (data["status"], data["visual_status"], data["audio_status"]) == ("CHANGED", "MATCH", "CHANGED")
    assert words in (tmp_path / "summary.md").read_text(encoding="utf-8")


def test_partial_mute_volume_change_and_reencode(tmp_path):
    base = tmp_path / "base.mkv"
    _ffmpeg("-f", "lavfi", "-i", "color=blue:size=160x90:rate=30:d=4", "-f", "lavfi", "-i",
            "sine=frequency=330:duration=4,tremolo=f=3:d=0.6,volume=6dB", "-c:v", "libx264", "-c:a", "aac", base)

    def compare(name, *audio):
        path = tmp_path / f"{name}.mkv"
        _ffmpeg("-i", base, "-c:v", "copy", *audio, path)
        return run_diff(base, path, tmp_path / name).audio

    assert not compare("reencoded", "-c:a", "aac", "-b:a", "64k").changed
    assert any("loudness" in c for c in compare("quieter", "-af", "volume=-4dB", "-c:a", "aac").changes)
    part = compare("part", "-af", "volume=0:enable='between(t,2,2.8)'", "-c:a", "aac")
    assert part.changed and part.level_ranges[0]["kind"] == "muted"
    assert part.level_ranges[0]["start_sec"] == pytest.approx(2.0, abs=0.15)


# --- check: black frames and fades -----------------------------------------------------------


def _codes(report):
    return {f.code: f.severity for f in report.findings}


def _check(frames, tmp_path, **options):
    path = _encode_frames_to_mp4(frames, tmp_path / "clip.mp4", audio_mode="none")
    return run_check(path, tmp_path / "out", no_audio_ok=True, **options)


def test_thin_white_text_on_black_is_not_a_black_frame(tmp_path):
    text = "e^(iπ) + 1 = 0"
    frames = [_text(Image.new("RGB", (1280, 720)), (640, 360), text[:4 + i // 4], 44) for i in range(45)]
    report = _check(frames, tmp_path)
    assert report.status == "PASS" and "NO_BLANK_FLASHES" in _codes(report)
    # A real dropped frame in the same scene is still caught.
    frames[20] = Image.new("RGB", (1280, 720))
    assert _codes(_check(frames, tmp_path))["BLACK_FLASH"] == "FAIL"


def _scene(i, level=1.0):
    im = Image.new("RGB", (320, 180), "#305080")
    ImageDraw.Draw(im).rectangle((20 + i * 3, 60, 70 + i * 3, 110), fill="orange")
    return Image.eval(im, lambda v: int(v * level))


@pytest.mark.parametrize("rate", [None, 10])
def test_smooth_fades_pass(tmp_path, rate):
    frames = [_scene(i, min(1, i / 15, (74 - i) / 15)) for i in range(75)] + [Image.new("RGB", (320, 180))] * 10
    report = _check(frames, tmp_path, fps=rate)
    assert report.status == "PASS", report.findings
    assert _codes(report)["SMOOTH_FADE"] == "PASS"


def test_abrupt_black_still_fails(tmp_path):
    black = [Image.new("RGB", (320, 180))]
    scene = [_scene(i) for i in range(40)]
    assert _codes(_check(black * 3 + scene, tmp_path))["OPENING_BLACK_FRAME"] == "FAIL"
    assert _codes(_check(scene + black, tmp_path))["ENDING_BLACK"] == "FAIL"
    assert _codes(_check(scene + black * 30, tmp_path))["ENDING_BLACK"] == "WARN"
    flash = _codes(_check(scene[:20] + black * 2 + scene[20:], tmp_path))
    assert flash["BLACK_FLASH"] == "FAIL" and "SMOOTH_FADE" not in flash
    assert _codes(_check(black * 20, tmp_path))["OPENING_BLACK_FRAME"] == "FAIL"


# --- check: trimmed files, holds and --skip --------------------------------------------------


def test_stream_copied_trim_is_accepted_but_damage_is_not(tmp_path):
    source, trim = tmp_path / "source.mp4", tmp_path / "trim.mp4"
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:d=4", "-c:v", "libx264", "-g", "60",
            "-movflags", "+faststart", source)
    _ffmpeg("-ss", "1.5", "-i", source, "-c", "copy", "-movflags", "+faststart", trim)
    stored = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "stream=nb_frames",
                                      "-of", "csv=p=0", str(trim)], text=True)
    video = probe_video(trim)
    assert video.frame_count < int(stored)  # Otherwise this file does not reproduce the problem.
    assert video.frame_count == 75
    assert run_check(trim, tmp_path / "out", no_audio_ok=True).frames_scanned == 75

    data = trim.read_bytes()
    for keep in (0.4, 0.8, 0.97):
        damaged = tmp_path / "damaged.mp4"
        damaged.write_bytes(data[:int(len(data) * keep)])
        assert main(["check", str(damaged), "--no-audio-ok", "--out", str(tmp_path / "bad")]) == 2


def test_title_card_passes_but_dead_hold_fails(tmp_path):
    moving = [_scene(i) for i in range(20)]
    preset = load_preset("youtube-16x9")
    title = [_text(Image.new("RGB", (320, 180), NAVY), (160, 90), "Introducing", 30)]
    assert "FROZEN_HOLD" not in _codes(_check(title * 75 + moving, tmp_path, preset=preset))
    assert _codes(_check(title * 135 + moving, tmp_path, preset=preset))["FROZEN_HOLD"] == "FAIL"
    skipped = _check(title * 135 + moving, tmp_path, preset=preset, skip=["freeze", "safe_zones"])
    assert skipped.status == "PASS" and skipped.skipped == ("freeze", "safe_zones")
    assert not (tmp_path / "out" / "safe_zones.png").exists()
    data = json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8"))
    assert data["skipped_checks"] == ["freeze", "safe_zones"]


def test_skip_names_are_validated(clips, tmp_path, capsys):
    video = str(clips / "no_audio.mp4")
    assert main(["check", video, "--skip", "audio,safe-zones", "--out", str(tmp_path)]) == 0
    assert "Skipped by request: audio, safe_zones" in capsys.readouterr().out
    with pytest.raises(SystemExit) as error:
        main(["check", video, "--skip", "freez"])
    assert error.value.code == 2
    assert "safe_zones" in capsys.readouterr().err


# --- check: safe zones and manifest size -----------------------------------------------------


def _vertical(i, caption=None, size=34):
    im = Image.new("RGB", (720, 1280), "#162234")
    ImageDraw.Draw(im).ellipse((200 + i % 60, 500, 360 + i % 60, 660), fill="orange")
    return _text(im, (360, 1100), caption, size) if caption else im


@pytest.mark.parametrize("size", [22, 34])
def test_small_caption_in_danger_zone_is_flagged(tmp_path, size):
    preset = load_preset("tiktok-9x16")
    report = _check([_vertical(i, "Follow for part two!", size) for i in range(15)], tmp_path, preset=preset)
    finding = next(f for f in report.findings if f.code == "SAFE_ZONE_BLEED")
    assert [z["zone_id"] for z in finding.details["zones"]] == ["bottom_caption"]
    assert finding.details["zones"][0]["text_like"] and "not text recognition" in finding.message


def test_plain_shapes_do_not_look_like_captions(tmp_path):
    frames = []
    for i in range(15):
        im = _vertical(i)
        draw = ImageDraw.Draw(im)
        draw.ellipse((300 + i, 940, 380 + i, 1020), fill="white")
        draw.line((0, 1100, 720, 1100), fill="#40c060", width=4)
        frames.append(im)
    assert "SAFE_ZONES_OK" in _codes(_check(frames, tmp_path, preset=load_preset("tiktok-9x16")))


def test_minute_long_bleed_has_a_compact_manifest(tmp_path):
    path = tmp_path / "minute.mp4"
    second = _encode_frames_to_mp4([_vertical(i, "Follow for part two!").resize((360, 640)) for i in range(30)],
                                   tmp_path / "second.mp4", audio_mode="none")
    _ffmpeg("-stream_loop", "59", "-i", second, "-c", "copy", path)
    report = run_check(path, tmp_path / "out", preset=load_preset("tiktok-9x16"), no_audio_ok=True)
    assert report.frames_scanned == 1800
    text = (tmp_path / "out" / "manifest.json").read_text(encoding="utf-8")
    assert len(text) < 10_000
    finding = next(f for f in json.loads(text)["findings"] if f["code"] == "SAFE_ZONE_BLEED")
    zone = finding["details"]["zones"][0]
    assert zone["frames_flagged"] == 1800
    assert [(r["start_frame"], r["end_frame"]) for r in zone["ranges"]] == [(0, 1799)]
    assert {"frame", "timestamp_tc", "edge_pct"} <= set(zone["worst_frame"])


# --- presets and output folder ---------------------------------------------------------------


def test_unrelated_yaml_in_presets_folder(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "presets"
    folder.mkdir()
    (folder / "colours.yaml").write_text("warm: 1\n", encoding="utf-8")
    (folder / "list.yml").write_text("- a\n- b\n", encoding="utf-8")
    (folder / "broken.yaml").write_text("a: [1\n", encoding="utf-8")
    (folder / "tiktok-9x16.yaml").write_text("name: warm\nlook: soft\n", encoding="utf-8")
    (folder / "studio.yaml").write_text("name: studio\nqa: {max_freeze_seconds: 9}\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert main(["presets", "list"]) == 0
    captured = capsys.readouterr()
    assert "tiktok-9x16" in captured.out and "studio" in captured.out
    assert "colours.yaml" in captured.err and "broken.yaml" in captured.err
    assert len(list_presets()) == 7
    assert load_preset("tiktok-9x16").zones  # The built-in, not the unrelated local file.
    assert main(["check", "x.mp4", "--preset", "nope"]) == 2
    assert "Unknown preset" in capsys.readouterr().err


def test_tiktok_zones_and_uk_wording():
    zones = {z.id: z for z in load_preset("tiktok-9x16").zones}
    assert (zones["bottom_caption"].y, zones["bottom_caption"].h) == pytest.approx((0.66, 0.34))
    assert zones["top_nav"].h == 0.125
    assert zones["right_rail"].y + zones["right_rail"].h == pytest.approx(0.66)
    uk = load_preset("uk-broadcast-1080p50")
    assert "Preflight" in uk.title and "Not DPP AS-11" in uk.description


def test_only_own_stale_reports_are_removed(clips, tmp_path):
    video = clips / "no_audio.mp4"
    keep = ["notes.txt", "diff_strips.png", "contact_sheet_final.png"]
    for name in [*keep, "safe_zones.png", "manifest.json"]:
        (tmp_path / name).write_text("mine", encoding="utf-8")
    # A mistyped path must not cost the user their previous report.
    assert main(["check", "missing.mp4", "--out", str(tmp_path)]) == 2
    assert (tmp_path / "safe_zones.png").is_file()

    run_check(video, tmp_path, no_audio_ok=True)
    assert not (tmp_path / "safe_zones.png").exists()
    assert all((tmp_path / name).read_text(encoding="utf-8") == "mine" for name in keep)

    broken = tmp_path / "broken.mp4"
    broken.write_bytes(video.read_bytes()[:2000])
    assert main(["check", str(broken), "--out", str(tmp_path)]) == 2
    assert not (tmp_path / "contact_sheet.png").exists()
