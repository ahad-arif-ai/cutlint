"""Synthetic FFmpeg + Pillow test video generators (zero binary MP4s committed to Git)."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from cutlint.render.theme import load_font


def _encode_frames_to_mp4(
    frames: list[Image.Image],
    out_path: Path,
    *,
    fps: int = 30,
    crf: int = 18,
    audio_mode: str = "clean",  # "clean" | "clipping" | "silent" | "none"
    pix_fmt: str = "yuv420p",
) -> Path:
    """Pipe Pillow RGB frames directly into FFmpeg (no drawtext needed)."""
    assert frames, "Need at least one frame"
    w, h = frames[0].size
    duration = len(frames) / fps

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
    ]

    if audio_mode == "clean":
        # FFmpeg `sine` defaults to -18 dBFS; +7dB brings it cleanly to ~ -14 LUFS with safe headroom
        cmd.extend(
            [
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency=440:duration={duration:.3f},volume=+7dB",
            ]
        )
    elif audio_mode == "clipping":
        # Loud heavily clipped sine wave (> 0 dBTP, ~ -2 LUFS)
        cmd.extend(
            [
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency=440:duration={duration:.3f},volume=+18dB",
            ]
        )
    elif audio_mode == "silent":
        cmd.extend(
            [
                "-f",
                "lavfi",
                "-i",
                f"anullsrc=r=48000:cl=stereo:d={duration:.3f}",
            ]
        )

    cmd.extend(["-c:v", "libx264", "-preset", "ultrafast", "-crf", str(crf), "-pix_fmt", pix_fmt])
    if audio_mode != "none":
        cmd.extend(["-c:a", "aac", "-b:a", "128k", "-shortest"])
    else:
        cmd.append("-an")
    cmd.append(str(out_path))

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for im in frames:
            proc.stdin.write(im.convert("RGB").tobytes())
        proc.stdin.close()
    except BrokenPipeError:
        pass
    stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"FFmpeg synthetic encode failed ({ret}): {stderr}")
    return out_path


def _draw_clean_card_frame(
    w: int,
    h: int,
    t_norm: float,
    *,
    shift_block: bool = False,
    bleed_tiktok: bool = False,
) -> Image.Image:
    """Render a crisp motion-graphics style frame purely in Pillow."""
    img = Image.new("RGB", (w, h), (15, 22, 34))
    draw = ImageDraw.Draw(img)

    # Subtle studio card backdrop inside safe area
    margin_x = int(w * 0.12)
    margin_y = int(h * 0.18)
    draw.rounded_rectangle(
        (margin_x, margin_y, w - margin_x, h - margin_y),
        radius=14,
        fill=(24, 34, 52),
        outline=(56, 86, 126),
        width=2,
    )

    title_font = load_font(max(18, w // 22), bold=True)
    sub_font = load_font(max(12, w // 38), mono=True)

    # Animated title block (shifts cleanly in v2 during middle section)
    block_x = margin_x + 24 + (int(w * 0.14) if shift_block else 0)
    block_y = margin_y + 26 + (int(h * 0.08) if shift_block else 0)
    accent = (240, 136, 62) if shift_block else (88, 166, 255)
    draw.rounded_rectangle((block_x, block_y, block_x + int(w * 0.42), block_y + 42), radius=8, fill=accent)
    draw.text((block_x + 14, block_y + 10), "RELEASE v0.1", font=title_font, fill=(13, 17, 23))

    # Continuously moving motion-graphics progress pill & wave (prevents false freeze)
    bar_x1 = margin_x + 24
    bar_x2 = w - margin_x - 24
    bar_y = h // 2 + 20
    draw.rounded_rectangle((bar_x1, bar_y, bar_x2, bar_y + 14), radius=7, fill=(36, 48, 68))
    fill_w = max(16, int((bar_x2 - bar_x1) * (0.15 + 0.80 * t_norm)))
    draw.rounded_rectangle((bar_x1, bar_y, bar_x1 + fill_w, bar_y + 14), radius=7, fill=(63, 185, 80))

    # Moving orb indicator
    orb_x = int(bar_x1 + (bar_x2 - bar_x1) * (0.5 + 0.35 * math.sin(t_norm * math.pi * 2)))
    orb_y = bar_y - 24
    draw.ellipse((orb_x - 10, orb_y - 10, orb_x + 10, orb_y + 10), fill=(165, 214, 255))

    draw.text(
        (bar_x1, bar_y + 28),
        f"SCENE 01  //  t={t_norm * 3.0:.2f}s",
        font=sub_font,
        fill=(180, 194, 212),
    )

    # Intentional TikTok safe-zone bleed (bright caption & icon collision)
    if bleed_tiktok:
        # Text bleeding directly into bottom caption zone (y > 0.80)
        draw.rectangle((18, int(h * 0.84), w - 18, int(h * 0.94)), fill=(245, 248, 252))
        draw.text((28, int(h * 0.86)), "CAPTION BLEED BUG!", font=title_font, fill=(16, 20, 28))
        # Badge bleeding into right engagement rail (x > 0.82, y in 0.46..0.75)
        draw.rectangle((int(w * 0.84), int(h * 0.50), w - 6, int(h * 0.72)), fill=(255, 210, 80))
        draw.text((int(w * 0.85), int(h * 0.56)), "UI!", font=title_font, fill=(15, 20, 30))

    return img


@pytest.fixture(scope="session")
def synthetic_videos(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Generate all tiny 3-second synthetic MP4s and reference PNG once per test session."""
    root = tmp_path_factory.mktemp("cutlint_fixtures")
    fps = 30
    total_frames = fps * 3  # 90 frames = 3.0s

    # 1. Clean 16:9 video (passes youtube-16x9 cleanly)
    clean_frames = [_draw_clean_card_frame(640, 360, i / max(1, total_frames - 1)) for i in range(total_frames)]
    clean_16x9 = _encode_frames_to_mp4(clean_frames, root / "clean_16x9.mp4", fps=fps, crf=18, audio_mode="clean")

    # 2. Buggy 9:16 TikTok video:
    #    - frames 0..2 solid black (opening black bug)
    #    - frames 24..83 completely frozen for 2.0s (dead static hold bug)
    #    - loud clipping audio (+18dB)
    #    - high-contrast text bleeding into TikTok bottom caption & right UI rail
    buggy_frames: list[Image.Image] = []
    frozen_frame = _draw_clean_card_frame(360, 640, 0.35, bleed_tiktok=True)
    for i in range(total_frames):
        if i <= 2:
            buggy_frames.append(Image.new("RGB", (360, 640), (0, 0, 0)))
        elif 24 <= i <= 83:
            buggy_frames.append(frozen_frame)
        else:
            buggy_frames.append(_draw_clean_card_frame(360, 640, i / max(1, total_frames - 1), bleed_tiktok=True))
    buggy_9x16 = _encode_frames_to_mp4(buggy_frames, root / "buggy_9x16.mp4", fps=fps, crf=18, audio_mode="clipping")

    # 3. Diff v1 vs v2: moved & recolored title block during frames 30..60 (1.0s..2.0s)
    v2_frames = [
        _draw_clean_card_frame(640, 360, i / max(1, total_frames - 1), shift_block=(30 <= i <= 60))
        for i in range(total_frames)
    ]
    diff_v2 = _encode_frames_to_mp4(v2_frames, root / "diff_v2.mp4", fps=fps, crf=18, audio_mode="clean")

    # 4. Re-encoded v1 (different H.264 CRF=28 -> slight compression noise, should NOT trigger diff!)
    diff_v1_reenc = _encode_frames_to_mp4(clean_frames, root / "diff_v1_crf28.mp4", fps=fps, crf=28, audio_mode="clean")

    # 4b. Slightly mismatched fps/timing version of v1 (24fps vs 30fps static-equivalent timing)
    frames_24 = [_draw_clean_card_frame(640, 360, i / 71.0) for i in range(72)]
    diff_v1_24fps = _encode_frames_to_mp4(frames_24, root / "diff_v1_24fps.mp4", fps=24, crf=20, audio_mode="clean")

    # 5. Missing audio video
    no_audio = _encode_frames_to_mp4(clean_frames, root / "no_audio.mp4", fps=fps, crf=20, audio_mode="none")

    # 6. Reference PNG matching clean style
    ref_png = root / "target_ref.png"
    clean_frames[45].save(ref_png)

    return {
        "root": root,
        "clean_16x9": clean_16x9,
        "buggy_9x16": buggy_9x16,
        "diff_v1": clean_16x9,
        "diff_v2": diff_v2,
        "diff_v1_reenc": diff_v1_reenc,
        "diff_v1_24fps": diff_v1_24fps,
        "no_audio": no_audio,
        "ref_png": ref_png,
    }


@pytest.fixture(scope="module")
def high_fps_clips(tmp_path_factory):
    folder = tmp_path_factory.mktemp("native-fps")
    red = Image.new("RGB", (320, 180), "red")
    black = Image.new("RGB", red.size, "black")
    ref = folder / "ref.png"
    red.save(ref)
    original = _encode_frames_to_mp4([red] * 180, folder / "original.mp4", fps=60, audio_mode="none")
    frames = [red] * 60 + [black] * 60 + [red] * 60
    edited = _encode_frames_to_mp4(frames, folder / "edited.mp4", fps=60, audio_mode="none")
    return original, edited, ref


@pytest.fixture
def late_freeze_clip(tmp_path):
    red = Image.new("RGB", (320, 180), "red")
    blue = Image.new("RGB", red.size, "blue")
    return _encode_frames_to_mp4(
        [red] * 60 + [blue] * 120, tmp_path / "late-freeze.mp4", fps=60, audio_mode="none"
    )
