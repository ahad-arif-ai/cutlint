"""FFmpeg and FFprobe wrappers for probing, streaming proxy frames, extracting exact frames, and EBU R128 loudness."""

from __future__ import annotations

import array
import json
import math
import operator
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field, fields
from functools import lru_cache
from pathlib import Path
from statistics import median
from typing import Iterator

from PIL import Image


class FFmpegError(RuntimeError):
    """Raised when ffmpeg/ffprobe is missing or returns an error."""


@dataclass(slots=True)
class VideoInfo:
    path: str
    width: int
    height: int
    duration: float
    fps: float
    avg_fps: float
    r_fps: float
    frame_count: int
    codec: str
    pix_fmt: str
    color_space: str | None
    color_range: str | None
    is_vfr: bool
    has_audio: bool
    audio_codec: str | None
    audio_sample_rate: int | None
    audio_channels: int | None
    bit_rate: int | None
    stored_width: int = 0
    stored_height: int = 0
    rotation: int = 0
    irregular_intervals: int = 0
    first_irregular_frame: int | None = None
    timestamps: tuple[float, ...] = field(default=(), repr=False)

    @property
    def aspect_ratio_float(self) -> float:
        return self.width / self.height if self.height else 0.0

    @property
    def aspect_label(self) -> str:
        if not self.width or not self.height:
            return "unknown"
        g = math.gcd(self.width, self.height)
        rw, rh = self.width // g, self.height // g
        # Normalize common broadcast/social ratios (e.g. 16:9, 9:16, 4:5, 1:1)
        ratio = self.width / self.height
        common = [
            (16 / 9, "16:9"),
            (9 / 16, "9:16"),
            (4 / 5, "4:5"),
            (1.0, "1:1"),
            (4 / 3, "4:3"),
            (21 / 9, "21:9"),
        ]
        for target, label in common:
            if abs(ratio - target) < 0.02:
                return label
        return f"{rw}:{rh}"

    def to_dict(self) -> dict:
        d = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "timestamps"}
        d["aspect_label"] = self.aspect_label
        return d


@dataclass(slots=True)
class LoudnessResult:
    integrated_lufs: float | None
    lra_lu: float | None
    true_peak_dbtp: float | None
    raw_summary: str = ""

    def to_dict(self) -> dict:
        return {
            "integrated_lufs": self.integrated_lufs,
            "lra_lu": self.lra_lu,
            "true_peak_dbtp": self.true_peak_dbtp,
        }


def check_ffmpeg_available() -> tuple[str, str]:
    """Return (ffmpeg_path, ffprobe_path) or raise a helpful FFmpegError."""
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    missing = []
    if not ffmpeg:
        missing.append("ffmpeg")
    if not ffprobe:
        missing.append("ffprobe")
    if missing:
        names = " and ".join(missing)
        raise FFmpegError(
            f"Could not find {names} on your PATH.\n"
            "Install FFmpeg and make sure both ffmpeg and ffprobe are available:\n"
            "  - Windows: winget install Gyan.FFmpeg\n"
            "  - macOS:   brew install ffmpeg\n"
            "  - Linux:   sudo apt install ffmpeg"
        )
    return ffmpeg, ffprobe


def _parse_rate(rate_str: str | None) -> float:
    if not rate_str or rate_str in ("0/0", "N/A"):
        return 0.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        try:
            d = float(den)
            return float(num) / d if d != 0 else 0.0
        except ValueError:
            return 0.0
    try:
        return float(rate_str)
    except ValueError:
        return 0.0


def _probe_timestamps(ffprobe: str, path: Path, fps: float) -> tuple[float, ...]:
    """Decode the primary video stream in presentation order, retaining only frame times."""
    proc = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
         "frame=best_effort_timestamp_time", "-of", "default=nw=1", str(path)],
        capture_output=True, encoding="utf-8", errors="replace",
    )
    if proc.returncode or proc.stderr.strip():
        raise FFmpegError(f"Cannot decode '{path.name}': {proc.stderr.strip()[:600]}")
    times = []
    for line in proc.stdout.splitlines():
        if line.startswith("best_effort_timestamp_time="):
            value = line.split("=", 1)[1]
            if value == "N/A":
                times.append(times[-1] + 1 / fps if times else 0.0)
            else:
                times.append(float(value))
    if not times:
        raise FFmpegError(f"No decodable video frames in '{path.name}'.")
    return tuple(t - times[0] for t in times)


def _packet_flags(ffprobe: str, path: Path, *options: str) -> list[str]:
    proc = subprocess.run(
        [ffprobe, "-v", "error", *options, "-select_streams", "v:0",
         "-show_entries", "packet=flags", "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, encoding="utf-8", errors="replace",
    )
    if proc.returncode or proc.stderr.strip():
        return []
    return proc.stdout.split()


def _is_trimmed_not_truncated(ffprobe: str, path: Path, declared: int, decoded: int) -> bool:
    """Tell a stream-copied trim from a damaged file when fewer frames decode than are stored.

    A trim made with `-c copy` keeps the frames back to the previous keyframe and adds an edit
    list that hides them. Every stored frame is still readable, and each visible one decodes.
    """
    stored = _packet_flags(ffprobe, path, "-ignore_editlist", "1")
    if len(stored) < declared or any("C" in flags for flags in stored):
        return False
    visible = [flags for flags in _packet_flags(ffprobe, path) if "D" not in flags]
    return 0 < len(visible) <= decoded


def require_file(path: str | Path) -> Path:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Video file not found: {p}")
    return p


def probe_video(path: str | Path) -> VideoInfo:
    """Inspect a video file using ffprobe."""
    _, ffprobe = check_ffmpeg_available()
    p = require_file(path)

    cmd = [
        ffprobe,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(p),
    ]
    proc = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        err = proc.stderr.strip() or "unknown ffprobe error"
        raise FFmpegError(f"ffprobe failed on '{p.name}': {err}")

    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise FFmpegError(f"Could not parse ffprobe output for '{p.name}': {exc}") from exc

    streams = data.get("streams", [])
    fmt = data.get("format", {})

    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if v_stream is None:
        raise FFmpegError(f"No video stream found in '{p.name}'.")

    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    width = int(v_stream.get("width") or 0)
    height = int(v_stream.get("height") or 0)
    if width <= 0 or height <= 0:
        raise FFmpegError(f"Invalid video dimensions ({width}x{height}) in '{p.name}'.")

    stored_width, stored_height = width, height
    rotation = next((d["rotation"] for d in v_stream.get("side_data_list", []) if "rotation" in d),
                    v_stream.get("tags", {}).get("rotate", 0))
    rotation = round(float(rotation)) % 360
    if rotation in (90, 270):
        width, height = height, width

    r_fps = _parse_rate(v_stream.get("r_frame_rate"))
    avg_fps = _parse_rate(v_stream.get("avg_frame_rate"))
    fps = avg_fps if avg_fps > 0 else (r_fps if r_fps > 0 else 30.0)

    timestamps = _probe_timestamps(ffprobe, p, fps)
    intervals = [b - a for a, b in zip(timestamps, timestamps[1:])]
    # Allow adjacent time-base ticks (e.g. 33/34 ms in Matroska), but catch one dropped frame.
    tick = _parse_rate(v_stream.get("time_base"))
    period = median(intervals) if intervals else 1 / fps
    tolerance = max(tick + 0.000002, period * 0.01)
    irregular = [i for i, dt in enumerate(intervals, start=1) if dt <= 0 or abs(dt - period) > tolerance]
    is_vfr = bool(irregular)

    # Duration: prefer stream duration, fall back to container format duration
    dur_raw = v_stream.get("duration") or fmt.get("duration") or 0.0
    try:
        duration = float(dur_raw)
    except (TypeError, ValueError):
        duration = 0.0

    frame_count = len(timestamps)
    declared = v_stream.get("nb_frames")
    if (
        declared and str(declared).isdigit() and int(declared) > frame_count
        and not _is_trimmed_not_truncated(ffprobe, p, int(declared), frame_count)
    ):
        raise FFmpegError(f"Incomplete video '{p.name}': decoded {frame_count} of {declared} frames.")
    if duration <= 0:
        duration = timestamps[-1] + 1 / fps

    bit_rate_raw = fmt.get("bit_rate") or v_stream.get("bit_rate")
    bit_rate = int(bit_rate_raw) if bit_rate_raw and str(bit_rate_raw).isdigit() else None

    sample_rate_raw = a_stream.get("sample_rate") if a_stream else None
    audio_sample_rate = (
        int(sample_rate_raw) if sample_rate_raw and str(sample_rate_raw).isdigit() else None
    )

    return VideoInfo(
        path=str(p.resolve()),
        width=width,
        height=height,
        duration=round(duration, 4),
        fps=round(fps, 3),
        avg_fps=round(avg_fps, 3),
        r_fps=round(r_fps, 3),
        frame_count=frame_count,
        codec=str(v_stream.get("codec_name") or "unknown"),
        pix_fmt=str(v_stream.get("pix_fmt") or "unknown"),
        color_space=v_stream.get("color_space"),
        color_range=v_stream.get("color_range"),
        is_vfr=is_vfr,
        has_audio=a_stream is not None,
        audio_codec=str(a_stream.get("codec_name")) if a_stream else None,
        audio_sample_rate=audio_sample_rate,
        audio_channels=int(a_stream.get("channels")) if a_stream and a_stream.get("channels") else None,
        bit_rate=bit_rate,
        stored_width=stored_width,
        stored_height=stored_height,
        rotation=rotation,
        irregular_intervals=len(irregular),
        first_irregular_frame=irregular[0] if irregular else None,
        timestamps=timestamps,
    )


def compute_scaled_size(
    src_w: int, src_h: int, max_width: int = 320, max_height: int | None = None
) -> tuple[int, int]:
    """Compute even width/height preserving aspect ratio within bounds."""
    scale = min(1.0, max_width / src_w) if src_w > 0 else 1.0
    if max_height is not None and src_h > 0:
        scale = min(scale, max_height / src_h)
    w = max(2, int(round(src_w * scale)) & ~1)
    h = max(2, int(round(src_h * scale)) & ~1)
    return w, h


def _rgb_frames(path: str | Path, vf: str, width: int, height: int) -> Iterator[Image.Image]:
    """Only a consumer closing early may cancel decoding. Normal EOF must be verified."""
    ffmpeg, _ = check_ffmpeg_available()
    mode = get_vfr_mode_args(ffmpeg)
    if mode[0] == "-fps_mode":
        mode = ("-fps_mode", "passthrough")
    cmd = [
        ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror",
        "-i", str(path), "-map", "0:v:0", "-vf", vf, *mode,
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    size = width * height * 3
    # A separate file avoids a full stderr pipe blocking the stdout reader.
    with tempfile.TemporaryFile() as log, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log) as proc:
        assert proc.stdout is not None
        try:
            while chunk := proc.stdout.read(size):
                if len(chunk) != size:
                    raise FFmpegError(f"Incomplete RGB frame in '{Path(path).name}'.")
                yield Image.frombytes("RGB", (width, height), chunk)
            status = proc.wait()
            log.seek(0)
            diagnostic = log.read(1024).decode("utf-8", errors="replace").strip()
            if status or diagnostic:
                raise FFmpegError(f"FFmpeg failed on '{Path(path).name}' ({status}): {diagnostic}")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def iter_proxy_frames(
    path: str | Path,
    sample_fps: float | None,
    width: int,
    height: int,
    max_frames: int | None = None,
    *,
    timestamps: tuple[float, ...] = (),
) -> Iterator[tuple[int, float, Image.Image]]:
    """Use native frame order when sample_fps is None, otherwise a shared CFR timeline."""
    prefix = f"setpts=PTS-STARTPTS,fps={sample_fps:.9f}," if sample_fps else ""
    vf = f"{prefix}scale={width}:{height}:flags=bilinear"
    frames = _rgb_frames(path, vf, width, height)
    count = 0
    try:
        for idx, img in enumerate(frames):
            if sample_fps is None and idx >= len(timestamps):
                raise FFmpegError(f"Unexpected extra frame in '{Path(path).name}'.")
            count += 1
            yield idx, idx / sample_fps if sample_fps else timestamps[idx], img
            if max_frames is not None and count >= max_frames:
                return
    finally:
        frames.close()
    if not count or (sample_fps is None and count != len(timestamps)):
        raise FFmpegError(f"Incomplete scan of '{Path(path).name}' ({count} frames).")


@lru_cache(maxsize=4)
def get_vfr_mode_args(ffmpeg_bin: str) -> tuple[str, ...]:
    """Return ('-fps_mode', 'vfr') on FFmpeg 5.1+, falling back to ('-vsync', '0') on FFmpeg 4.x."""
    try:
        proc = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-h", "long"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        help_text = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if "fps_mode" in help_text:
            return ("-fps_mode", "vfr")
        if "-vsync" in help_text:
            return ("-vsync", "0")
    except Exception:
        pass
    return ("-fps_mode", "vfr")


def extract_frames_by_indices(
    path: str | Path,
    frame_indices: list[int],
    sample_fps: float | None,
    out_width: int,
    out_height: int,
) -> dict[int, Image.Image]:
    """Extract indices on the same native or CFR timeline as the scan."""
    if not frame_indices:
        return {}
    indices = sorted(set(frame_indices))
    if indices[0] < 0:
        raise ValueError("Frame indices cannot be negative.")
    select_expr = "+".join(f"eq(n,{i})" for i in indices)
    prefix = f"setpts=PTS-STARTPTS,fps={sample_fps:.9f}," if sample_fps else ""
    vf = f"{prefix}select='{select_expr}',scale={out_width}:{out_height}:flags=lanczos"
    images = list(_rgb_frames(path, vf, out_width, out_height))
    if len(images) != len(indices):
        raise FFmpegError(
            f"Incomplete extraction from '{Path(path).name}': got {len(images)} of {len(indices)} requested frames."
        )
    return dict(zip(indices, images))


def iter_selected_frames(
    path: str | Path,
    ranges: list[tuple[int, int, int]],
    sample_fps: float | None,
    width: int,
    height: int,
) -> Iterator[Image.Image]:
    """Yield frames from ascending (first, last, step) ranges on the same timeline as the scan."""
    prefix = f"setpts=PTS-STARTPTS,fps={sample_fps:.9f}," if sample_fps else ""
    # Windows limits a command line to about 32,000 characters.
    for i in range(0, len(ranges), 300):
        batch = ranges[i:i + 300]
        chosen = "+".join(
            f"eq(n,{a})" if a == b else f"between(n,{a},{b})*not(mod(n-{a},{step}))" for a, b, step in batch
        )
        expected = sum((b - a) // step + 1 for a, b, step in batch)
        count = 0
        for img in _rgb_frames(path, f"{prefix}select='{chosen}',scale={width}:{height}:flags=bilinear", width, height):
            count += 1
            yield img
        if count != expected:
            raise FFmpegError(f"Incomplete extraction from '{Path(path).name}': got {count} of {expected} frames.")


def measure_audio_loudness(path: str | Path) -> LoudnessResult:
    """Measure EBU R128 integrated loudness (LUFS), LRA (LU), and true peak (dBTP)."""
    ffmpeg, _ = check_ffmpeg_available()
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-nostats",
        "-xerror",
        "-i",
        str(path),
        "-map", "0:a:0",
        "-vn",
        "-af",
        "ebur128=peak=true:framelog=quiet",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace")
    stderr = proc.stderr or ""
    if proc.returncode != 0 or "Summary:" not in stderr:
        raise FFmpegError(
            f"FFmpeg audio loudness analysis failed for '{Path(path).name}': {stderr.strip()}"
        )

    summary_idx = stderr.rfind("Summary:")
    summary_block = stderr[summary_idx:] if summary_idx != -1 else stderr

    def _extract_float(pattern: str) -> float | None:
        m = re.search(pattern, summary_block)
        if not m:
            return None
        val_str = m.group(1).strip()
        if val_str.lower() in ("-inf", "inf", "nan"):
            return None
        try:
            return round(float(val_str), 2)
        except ValueError:
            return None

    integrated = _extract_float(r"Integrated loudness:.*?\bI:\s*([+-]?\d+(?:\.\d+)?|-inf)\s*LUFS")
    if integrated is None:
        integrated = _extract_float(r"\bI:\s*([+-]?\d+(?:\.\d+)?|-inf)\s*LUFS")
    lra = _extract_float(r"\bLRA:\s*([+-]?\d+(?:\.\d+)?)\s*LU")
    true_peak = _extract_float(r"True peak:.*?\bPeak:\s*([+-]?\d+(?:\.\d+)?|-inf)\s*dBFS")
    if true_peak is None:
        true_peak = _extract_float(r"\bPeak:\s*([+-]?\d+(?:\.\d+)?|-inf)\s*dB")

    return LoudnessResult(
        integrated_lufs=integrated,
        lra_lu=lra,
        true_peak_dbtp=true_peak,
        raw_summary=summary_block.strip(),
    )


def measure_audio_windows(path: str | Path, window_sec: float) -> list[float]:
    """Return the RMS level in dBFS of each short window of the first audio track, mixed to mono."""
    ffmpeg, _ = check_ffmpeg_available()
    rate = 8000
    cmd = [
        ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror",
        "-i", str(path), "-map", "0:a:0", "-vn",
        # Keep a late-starting track at its real position on the timeline.
        "-af", f"aresample={rate}:async=1:first_pts=0", "-ac", "1", "-f", "s16le", "-",
    ]
    size = round(rate * window_sec) * 2
    levels: list[float] = []
    with tempfile.TemporaryFile() as log, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log) as proc:
        assert proc.stdout is not None
        while chunk := proc.stdout.read(size):
            samples = array.array("h", chunk[:len(chunk) & ~1])
            if sys.byteorder == "big":
                samples.byteswap()
            power = sum(map(operator.mul, samples, samples)) / max(1, len(samples))
            levels.append(10 * math.log10(power / 32768**2) if power else -120.0)
        status = proc.wait()
        log.seek(0)
        diagnostic = log.read(1024).decode("utf-8", errors="replace").strip()
    if status or diagnostic:
        raise FFmpegError(f"Cannot decode audio in '{Path(path).name}' ({status}): {diagnostic}")
    return levels


def source_frame(scan_index: int, sample_fps: float, source_fps: float) -> int:
    """Map a sample time to the nearest zero-based frame on the source timeline."""
    if sample_fps > 0 and source_fps > 0:
        return round(scan_index / sample_fps * source_fps)
    return scan_index


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS.mmm or HH:MM:SS.mmm."""
    if seconds < 0:
        seconds = 0.0
    total_ms = int(round(seconds * 1000))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"
    return f"{m:02d}:{s:02d}.{ms:03d}"
