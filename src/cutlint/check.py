"""Deterministic video QA check runner (black flashes, frozen holds, audio LUFS/TP, format, safe zones)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageFilter

from cutlint.ffmpeg import (
    LoudnessResult,
    VideoInfo,
    compute_scaled_size,
    extract_frames_by_indices,
    format_timestamp,
    iter_proxy_frames,
    measure_audio_loudness,
    probe_video,
)
from cutlint.presets import Preset, ZoneSpec
from cutlint.render.contact_sheet import render_contact_sheet
from cutlint.render.safe_zones import render_safe_zones_sheet
from cutlint.reports import write_check_manifest, write_check_summary


@dataclass(slots=True)
class CheckFinding:
    code: str
    category: str  # format | black_frames | freeze | audio | safe_zones
    severity: str  # PASS | WARN | FAIL
    title: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ZoneBleedResult:
    zone_id: str
    zone_label: str
    frame: int
    timestamp_sec: float
    edge_ratio: float
    bleed_detected: bool


@dataclass(slots=True)
class CheckReport:
    video: VideoInfo
    preset: Preset | None
    sample_fps: float
    frames_scanned: int
    scanned_indices: list[int]
    loudness: LoudnessResult | None
    findings: list[CheckFinding]
    status: str  # PASS | WARN | FAIL
    fail_count: int
    warn_count: int
    pass_count: int
    artifacts: dict[str, str]


def _luma_stats(img_rgb: Image.Image) -> tuple[float, float, int]:
    """Compute (mean_luma, std_luma, p99_luma) purely from Pillow's C histogram."""
    luma = img_rgb.convert("L")
    hist = luma.histogram()
    total = img_rgb.width * img_rgb.height
    if total == 0:
        return 0.0, 0.0, 0

    mean = sum(i * c for i, c in enumerate(hist)) / total
    var = sum(((i - mean) ** 2) * c for i, c in enumerate(hist)) / total
    std = math.sqrt(max(0.0, var))

    target_99 = int(total * 0.99)
    acc = 0
    p99 = 255
    for i, c in enumerate(hist):
        acc += c
        if acc >= target_99:
            p99 = i
            break

    return mean, std, p99


def _frame_delta(blur_prev: Image.Image, blur_curr: Image.Image) -> tuple[float, int]:
    """Return (changed_ratio_above_10, max_diff) between two blurred proxy frames."""
    diff_l = ImageChops.difference(blur_prev, blur_curr).convert("L")
    hist = diff_l.histogram()
    total = blur_prev.width * blur_prev.height
    if total == 0:
        return 0.0, 0
    changed = sum(hist[11:])
    max_d = 0
    for i in range(255, -1, -1):
        if hist[i] > 0:
            max_d = i
            break
    return changed / total, max_d


def _check_format_and_color(video: VideoInfo, preset: Preset | None) -> list[CheckFinding]:
    findings: list[CheckFinding] = []

    if video.is_vfr:
        idx = video.first_irregular_frame
        detail = ""
        if idx is not None:
            start, end = video.timestamps[idx - 1:idx + 1]
            detail = f" First irregular interval at f{idx - 1}..f{idx} ({start:.6f}s to {end:.6f}s)."
        findings.append(
            CheckFinding(
                code="VFR_DETECTED",
                category="format",
                severity="FAIL" if preset and preset.video.fps is not None else "WARN",
                title="Variable frame rate detected",
                message=(
                    f"Detected {video.irregular_intervals} irregular frame interval(s).{detail} "
                    "Export at a constant frame rate for predictable timing."
                ),
                details={"r_fps": video.r_fps, "avg_fps": video.avg_fps, "first_irregular_frame": idx},
            )
        )

    if preset is not None:
        vs = preset.video
        expected_ar = vs.expected_aspect_float()
        if expected_ar is not None:
            actual_ar = video.aspect_ratio_float
            if abs(actual_ar - expected_ar) > 0.04:
                findings.append(
                    CheckFinding(
                        code="ASPECT_RATIO_MISMATCH",
                        category="format",
                        severity="FAIL",
                        title="Aspect ratio does not match preset",
                        message=(
                            f"Video is {video.width}x{video.height} ({video.aspect_label}), "
                            f"but preset '{preset.name}' expects {vs.aspect_ratio}."
                        ),
                        details={
                            "actual": f"{video.width}x{video.height}",
                            "actual_aspect": video.aspect_label,
                            "expected_aspect": vs.aspect_ratio,
                        },
                    )
                )

        size = (video.width, video.height)
        if vs.require_resolution and size != vs.recommended_resolution:
            w, h = vs.recommended_resolution
            findings.append(CheckFinding(
                code="RESOLUTION_MISMATCH", category="format", severity="FAIL",
                title="Incorrect delivery resolution",
                message=f"Video is {video.width}x{video.height}. Preset requires {w}x{h}.",
                details={"actual": size, "required": vs.recommended_resolution},
            ))

        if vs.fps is not None:
            # The probe rounds to 3 decimals. Keep 30000/1001 distinct from 30.
            if abs(video.fps - vs.fps) > 0.001:
                findings.append(
                    CheckFinding(
                        code="FPS_MISMATCH",
                        category="format",
                        severity="FAIL",
                        title="Frame rate does not match preset",
                        message=(
                            f"Video is {video.fps} fps, but preset '{preset.name}' requires {vs.fps} fps."
                        ),
                        details={"actual_fps": video.fps, "expected_fps": vs.fps},
                    )
                )
        else:
            if vs.min_fps is not None and video.fps < vs.min_fps - 0.1:
                findings.append(
                    CheckFinding(
                        code="FPS_TOO_LOW",
                        category="format",
                        severity="WARN",
                        title="Frame rate below preset recommendation",
                        message=f"Video is {video.fps} fps (recommended minimum: {vs.min_fps} fps).",
                        details={"actual_fps": video.fps, "min_fps": vs.min_fps},
                    )
                )
            if vs.max_fps is not None and video.fps > vs.max_fps + 0.1:
                findings.append(
                    CheckFinding(
                        code="FPS_TOO_HIGH",
                        category="format",
                        severity="WARN",
                        title="Frame rate above preset recommendation",
                        message=f"Video is {video.fps} fps (recommended maximum: {vs.max_fps} fps).",
                        details={"actual_fps": video.fps, "max_fps": vs.max_fps},
                    )
                )

        if vs.pixel_formats and video.pix_fmt not in vs.pixel_formats:
            findings.append(
                CheckFinding(
                    code="PIXEL_FORMAT_WARNING",
                    category="format",
                    severity="WARN",
                    title="Non-standard pixel format",
                    message=(
                        f"Pixel format is '{video.pix_fmt}'; preset '{preset.name}' recommends "
                        f"{', '.join(vs.pixel_formats)} for broad player compatibility."
                    ),
                    details={"actual_pix_fmt": video.pix_fmt, "allowed": vs.pixel_formats},
                )
            )

        if vs.color_range and video.color_range and video.color_range != vs.color_range:
            findings.append(
                CheckFinding(
                    code="COLOR_RANGE_MISMATCH",
                    category="format",
                    severity="WARN",
                    title="Color range mismatch",
                    message=(
                        f"Color range is '{video.color_range}', but preset '{preset.name}' expects "
                        f"'{vs.color_range}' (limited/broadcast range)."
                    ),
                    details={"actual": video.color_range, "expected": vs.color_range},
                )
            )
    else:
        if video.pix_fmt not in ("yuv420p", "yuv420p10le"):
            findings.append(
                CheckFinding(
                    code="PIXEL_FORMAT_WARNING",
                    category="format",
                    severity="WARN",
                    title="Pixel format may fail in web browsers",
                    message=f"Pixel format '{video.pix_fmt}' can fail in Safari/QuickTime; prefer 'yuv420p'.",
                    details={"actual_pix_fmt": video.pix_fmt},
                )
            )

    if not findings:
        findings.append(
            CheckFinding(
                code="FORMAT_OK",
                category="format",
                severity="PASS",
                title="Video format & frame rate clean",
                message=(
                    f"{video.width}x{video.height} ({video.aspect_label}) @ {video.fps} fps, "
                    f"{video.codec} / {video.pix_fmt}."
                ),
                details={
                    "resolution": f"{video.width}x{video.height}",
                    "fps": video.fps,
                    "pix_fmt": video.pix_fmt,
                },
            )
        )
    return findings


def _check_audio(
    video: VideoInfo,
    preset: Preset | None,
    no_audio_ok: bool,
) -> tuple[LoudnessResult | None, list[CheckFinding]]:
    findings: list[CheckFinding] = []
    audio_required = (preset.audio.required if preset else True) and not no_audio_ok

    if not video.has_audio:
        sev = "FAIL" if audio_required else "PASS"
        findings.append(
            CheckFinding(
                code="MISSING_AUDIO" if audio_required else "AUDIO_SKIPPED",
                category="audio",
                severity=sev,
                title="Missing audio stream" if audio_required else "No audio stream (allowed)",
                message=(
                    "No audio track detected in file. Pass --no-audio-ok for intentionally silent renders."
                    if audio_required
                    else "Video has no audio stream (--no-audio-ok set)."
                ),
                details={},
            )
        )
        return None, findings

    loudness = measure_audio_loudness(video.path)
    target_lufs = preset.audio.target_lufs if preset else -14.0
    tol = preset.audio.lufs_tolerance if preset else 3.0
    max_tp = preset.audio.max_true_peak_dbtp if preset else -1.0
    fail_on_deviation = preset is not None and preset.audio.fail_on_deviation

    # Check silent audio track
    if loudness.integrated_lufs is None or loudness.integrated_lufs <= -60.0:
        # Very short clips (<0.4s) can return -70 LUFS from EBU R128 gating; check peak too
        if loudness.true_peak_dbtp is None or loudness.true_peak_dbtp <= -50.0:
            peak_label = f"{loudness.true_peak_dbtp} dBTP" if loudness.true_peak_dbtp is not None else "unmeasurable"
            findings.append(
                CheckFinding(
                    code="SILENT_AUDIO",
                    category="audio",
                    severity="FAIL",
                    title="Audio track is effectively silent",
                    message=(
                        f"Integrated loudness is {loudness.integrated_lufs} LUFS "
                        f"(true peak {peak_label})."
                    ),
                    details=loudness.to_dict(),
                )
            )
            return loudness, findings

    # True peak clipping check
    if loudness.true_peak_dbtp is not None:
        if loudness.true_peak_dbtp >= 0.0:
            findings.append(
                CheckFinding(
                    code="AUDIO_CLIPPING",
                    category="audio",
                    severity="FAIL",
                    title="Audio true-peak clipping detected",
                    message=(
                        f"True peak hit {loudness.true_peak_dbtp:+.2f} dBTP (ceiling {max_tp:+.1f} dBTP). "
                        "Apply a true-peak limiter before delivery."
                    ),
                    details={**loudness.to_dict(), "ceiling_dbtp": max_tp},
                )
            )
        elif loudness.true_peak_dbtp > max_tp:
            findings.append(
                CheckFinding(
                    code="TRUE_PEAK_EXCEEDED",
                    category="audio",
                    severity="FAIL" if fail_on_deviation else "WARN",
                    title="True peak exceeds ceiling",
                    message=(
                        f"True peak is {loudness.true_peak_dbtp:+.2f} dBTP, above ceiling {max_tp:+.1f} dBTP."
                    ),
                    details={**loudness.to_dict(), "ceiling_dbtp": max_tp},
                )
            )

    # Integrated loudness target check
    if loudness.integrated_lufs is not None and loudness.integrated_lufs > -60.0:
        low_ok = target_lufs - tol
        high_ok = target_lufs + tol
        if loudness.integrated_lufs < low_ok or loudness.integrated_lufs > high_ok:
            delta = loudness.integrated_lufs - target_lufs
            sev = "FAIL" if (fail_on_deviation or abs(delta) > tol + 4.0) else "WARN"
            direction = "too loud" if delta > 0 else "too quiet"
            findings.append(
                CheckFinding(
                    code="LOUDNESS_OUT_OF_RANGE",
                    category="audio",
                    severity=sev,
                    title=f"Audio loudness {direction}",
                    message=(
                        f"Integrated loudness is {loudness.integrated_lufs:.1f} LUFS "
                        f"(target {target_lufs:.1f} ± {tol:.1f} LUFS)."
                    ),
                    details={
                        **loudness.to_dict(),
                        "target_lufs": target_lufs,
                        "tolerance_lu": tol,
                    },
                )
            )

    if not findings:
        i_txt = f"{loudness.integrated_lufs:.1f} LUFS" if loudness.integrated_lufs is not None else "N/A"
        tp_txt = f"{loudness.true_peak_dbtp:+.1f} dBTP" if loudness.true_peak_dbtp is not None else "N/A"
        findings.append(
            CheckFinding(
                code="AUDIO_OK",
                category="audio",
                severity="PASS",
                title="Audio loudness & true peak clean",
                message=f"Integrated {i_txt} (target {target_lufs:.1f} ± {tol:.1f}), true peak {tp_txt}.",
                details=loudness.to_dict(),
            )
        )

    return loudness, findings


def _edge_ratio_in_box(edge_img: Image.Image, box: tuple[int, int, int, int], edge_thresh: int = 42) -> float:
    x1, y1, x2, y2 = box
    if x2 - x1 < 4 or y2 - y1 < 4:
        return 0.0
    crop = edge_img.crop((x1, y1, x2, y2))
    # Shave 2px off internal border to avoid FIND_EDGES 1px image-edge artifact
    cw, ch = crop.size
    if cw > 6 and ch > 6:
        crop = crop.crop((2, 2, cw - 2, ch - 2))
    hist = crop.histogram()
    total = crop.width * crop.height
    if total == 0:
        return 0.0
    strong = sum(hist[edge_thresh:])
    return strong / total


def _measure_zone_bleed(
    edges: Image.Image,
    zone: ZoneSpec,
    bleed_threshold: float = 0.015,
) -> tuple[float, bool]:
    """Detect high-contrast text/graphic edges bleeding into a danger zone (or outside a title-safe guide)."""
    w, h = edges.size
    box = zone.to_pixel_box(w, h)

    if zone.kind == "danger":
        ratio = _edge_ratio_in_box(edges, box)
        return round(ratio, 4), ratio >= bleed_threshold

    if zone.kind == "guide" and zone.check_outside:
        x1, y1, x2, y2 = box
        # Inspect the 4 outer margin bands outside the safe box
        strips = [
            (0, 0, w, y1),          # top margin
            (0, y2, w, h),          # bottom margin
            (0, y1, x1, y2),        # left margin
            (x2, y1, w, y2),        # right margin
        ]
        ratios = [_edge_ratio_in_box(edges, s) for s in strips if (s[2] - s[0]) >= 6 and (s[3] - s[1]) >= 6]
        peak_ratio = max(ratios) if ratios else 0.0
        return round(peak_ratio, 4), peak_ratio >= bleed_threshold

    return 0.0, False


def _pick_even_indices(total_frames: int, count: int) -> list[int]:
    if total_frames <= count:
        return list(range(total_frames))
    return [round(i * (total_frames - 1) / max(1, count - 1)) for i in range(count)]


def run_check(
    video_path: str | Path,
    out_dir: str | Path,
    *,
    preset: Preset | None = None,
    strict: bool = False,
    no_audio_ok: bool = False,
    fps: float | None = None,
) -> CheckReport:
    """Run all deterministic QA checks and generate manifest.json, summary.md, contact_sheet.png, and safe_zones.png."""
    video = probe_video(video_path)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    findings: list[CheckFinding] = []

    # 1. Format / FPS / Color checks
    findings.extend(_check_format_and_color(video, preset))

    # Keep source indices and presentation times, including the actual opening frames.
    sample_fps = min(fps, video.fps) if fps else video.fps
    times = video.timestamps
    opening_window = min(video.frame_count, preset.qa.opening_black_frames if preset else 4)
    max_freeze_sec = preset.qa.max_freeze_seconds if preset else 2.0
    is_vertical = video.height > video.width
    disp_w, disp_h = compute_scaled_size(
        video.width, video.height, max_width=420 if is_vertical else 540, max_height=760
    )
    proxy_w, proxy_h = compute_scaled_size(video.width, video.height, max_width=256, max_height=256)
    zones = [z for z in preset.zones if z.kind == "danger" or z.check_outside] if preset else []
    scan_w, scan_h = (disp_w, disp_h) if zones else (proxy_w, proxy_h)
    hits: list[ZoneBleedResult] = []
    bleed_by_frame: dict[int, set[str]] = {}
    scanned: list[int] = []

    opening_blacks: list[int] = []
    mid_blacks: list[int] = []
    white_flashes: list[int] = []
    black_set: set[int] = set()

    freeze_runs: list[tuple[int, int]] = []  # (start_frame, end_frame)
    cur_freeze_start: int | None = None
    prev_blur: Image.Image | None = None
    anchor: Image.Image | None = None
    next_tick = 0
    for idx, ts, img in iter_proxy_frames(video_path, None, scan_w, scan_h, timestamps=times):
        if fps and fps < video.fps:
            tick = math.floor((ts + 1e-6) * fps)
            if tick < next_tick and idx >= opening_window and idx != video.frame_count - 1:
                continue
            next_tick = tick + 1
        scanned.append(idx)
        if zones:
            edges = img.convert("L").filter(ImageFilter.FIND_EDGES)
            for zone in zones:
                ratio, hit = _measure_zone_bleed(edges, zone)
                if hit:
                    hits.append(ZoneBleedResult(zone.id, zone.label, idx, round(ts, 6), ratio, True))
                    bleed_by_frame.setdefault(idx, set()).add(zone.id)
            img = img.resize((proxy_w, proxy_h), Image.Resampling.BILINEAR)
        mean_l, std_l, p99_l = _luma_stats(img)
        is_black = mean_l < 8.0 and p99_l < 24
        is_white = mean_l > 246.0 and std_l < 2.5

        if is_black:
            black_set.add(idx)
            if idx < opening_window:
                opening_blacks.append(idx)
            else:
                mid_blacks.append(idx)
        elif is_white:
            white_flashes.append(idx)

        curr_blur = img.filter(ImageFilter.GaussianBlur(radius=1.0))
        if prev_blur is not None:
            changed_ratio, max_d = _frame_delta(prev_blur, curr_blur)
            is_static = (changed_ratio < 0.001) and (max_d < 12)
            if is_static and anchor is not None:
                # A gradual fade can be nearly unchanged in every adjacent pair.
                drift, peak = _frame_delta(anchor, curr_blur)
                is_static = drift < 0.001 and peak < 12
            if is_static and cur_freeze_start is None:
                cur_freeze_start = scanned[-2]
                anchor = prev_blur
            elif not is_static and cur_freeze_start is not None:
                freeze_runs.append((cur_freeze_start, scanned[-2]))
                cur_freeze_start = None
                anchor = None
        prev_blur = curr_blur

    frames_scanned = len(scanned)
    if cur_freeze_start is not None:
        freeze_runs.append((cur_freeze_start, scanned[-1]))

    # Report black/blank flash findings
    if opening_blacks:
        f_list = ", ".join(str(f) for f in opening_blacks)
        findings.append(
            CheckFinding(
                code="OPENING_BLACK_FRAME",
                category="black_frames",
                severity="FAIL",
                title="Black/blank opening frame detected",
                message=(
                    f"Opening frame(s) [{f_list}] are solid black (checked frames 0..{opening_window - 1}). "
                    "Thumbnails and autoplay previews will look broken."
                ),
                details={
                    "frames": opening_blacks,
                    "timestamps": [format_timestamp(times[f]) for f in opening_blacks],
                },
            )
        )

    if mid_blacks:
        # Group consecutive mid-black runs
        runs: list[tuple[int, int]] = []
        s = e = mid_blacks[0]
        for f in mid_blacks[1:]:
            if f == e + 1:
                e = f
            else:
                runs.append((s, e))
                s = e = f
        runs.append((s, e))
        run_strs = [
            f"f{a}..f{b} ({format_timestamp(times[a])})" if a != b else f"f{a} ({format_timestamp(times[a])})"
            for a, b in runs[:5]
        ]
        findings.append(
            CheckFinding(
                code="BLACK_FLASH",
                category="black_frames",
                severity="FAIL",
                title="Mid-video black flash detected",
                message=f"Detected {len(mid_blacks)} black frame(s) after intro: {', '.join(run_strs)}.",
                details={
                    "frame_count": len(mid_blacks),
                    "runs": [{"start_frame": a, "end_frame": b, "start_tc": format_timestamp(times[a])} for a, b in runs],
                },
            )
        )

    if white_flashes:
        findings.append(
            CheckFinding(
                code="BLANK_WHITE_FLASH",
                category="black_frames",
                severity="WARN",
                title="Solid white flash frame detected",
                message=f"Detected {len(white_flashes)} solid white frame(s) starting at f{white_flashes[0]} ({format_timestamp(times[white_flashes[0]])}).",
                details={"frames": white_flashes[:10]},
            )
        )

    if not opening_blacks and not mid_blacks and not white_flashes:
        findings.append(
            CheckFinding(
                code="NO_BLANK_FLASHES",
                category="black_frames",
                severity="PASS",
                title="No black or blank flashes",
                message=f"Scanned {frames_scanned} of {video.frame_count} frames, including {opening_window} opening frames.",
                details={"frames_scanned": frames_scanned},
            )
        )

    # Report frozen/static holds
    freeze_frame_set: set[int] = set()
    long_freezes: list[dict[str, Any]] = []
    for start_f, end_f in freeze_runs:
        end_time = times[end_f + 1] if end_f + 1 < len(times) else video.duration
        dur_sec = round(end_time - times[start_f], 6)
        if dur_sec >= max_freeze_sec:
            long_freezes.append(
                {
                    "start_frame": start_f,
                    "end_frame": end_f,
                    "start_tc": format_timestamp(times[start_f]),
                    "end_tc": format_timestamp(times[end_f]),
                    "duration_sec": round(dur_sec, 2),
                }
            )
            for f in range(start_f, end_f + 1):
                freeze_frame_set.add(f)

    if long_freezes:
        desc = "; ".join(
            f"{z['duration_sec']:.2f}s ({z['start_tc']} -> {z['end_tc']}, f{z['start_frame']}..f{z['end_frame']})"
            for z in long_freezes[:4]
        )
        findings.append(
            CheckFinding(
                code="FROZEN_HOLD",
                category="freeze",
                severity="FAIL",
                title="Frozen / dead static hold detected",
                message=(
                    f"Frame stayed completely static longer than {max_freeze_sec:.1f}s limit: {desc}."
                ),
                details={"max_freeze_seconds": max_freeze_sec, "holds": long_freezes},
            )
        )
    else:
        findings.append(
            CheckFinding(
                code="NO_FROZEN_HOLDS",
                category="freeze",
                severity="PASS",
                title="No dead static holds",
                message=f"No static holds exceeded {max_freeze_sec:.1f}s.",
                details={"max_freeze_seconds": max_freeze_sec},
            )
        )

    # 3. Audio loudness & true peak checks
    loudness, audio_findings = _check_audio(video, preset, no_audio_ok=no_audio_ok)
    findings.extend(audio_findings)

    # Select illustrations only after the scan. Always show the worst collision per zone if possible.
    def preview_indices(count: int, priority: list[int], skip_black: bool = False) -> list[int]:
        candidates = [i for i in scanned if not skip_black or i not in black_set] or scanned
        # Replace the closest unreserved tile so a hit near the start does not
        # crowd out the rest of the timeline.
        choices = {candidates[i] for i in _pick_even_indices(len(candidates), count)}
        reserved: set[int] = set()
        for frame in priority:
            if frame not in choices:
                remaining = choices - reserved
                if not remaining:
                    break
                choices.remove(min(remaining, key=lambda i: (abs(i - frame), i)))
                choices.add(frame)
            reserved.add(frame)
        return sorted(choices)

    peaks: dict[str, ZoneBleedResult] = {}
    for hit in hits:
        if hit.zone_id not in peaks or hit.edge_ratio > peaks[hit.zone_id].edge_ratio:
            peaks[hit.zone_id] = hit
    peak_indices = [h.frame for h in sorted(peaks.values(), key=lambda h: -h.edge_ratio)]
    safe_indices = preview_indices(4, peak_indices, skip_black=True) if preset and preset.zones else []
    priority = [0, scanned[-1], *opening_blacks[:1], *mid_blacks[:1], *white_flashes[:1]]
    if long_freezes:
        mid = (long_freezes[0]["start_frame"] + long_freezes[0]["end_frame"]) / 2
        priority.append(min(scanned, key=lambda i: abs(i - mid)))
    sheet_indices = preview_indices(10 if is_vertical else 9, priority + peak_indices)
    all_needed = sorted(set(sheet_indices + safe_indices))
    extracted = extract_frames_by_indices(video_path, all_needed, None, disp_w, disp_h)

    if zones:
        if hits:
            zone_summaries = []
            for peak in peaks.values():
                zone_summaries.append(
                    f"'{peak.zone_label}' at f{peak.frame} ({format_timestamp(peak.timestamp_sec)}, edge density {peak.edge_ratio*100:.1f}%)"
                )
            findings.append(
                CheckFinding(
                    code="SAFE_ZONE_BLEED",
                    category="safe_zones",
                    severity="WARN",
                    title="Content bleeds into UI / caption safe zone",
                    message="High-contrast content detected inside restricted zone(s): " + "; ".join(zone_summaries) + ".",
                    details={
                        "preset": preset.name,
                        "frames_checked": scanned,
                        "preview_frames": safe_indices,
                        "violations": [
                            {
                                "zone_id": h.zone_id,
                                "zone_label": h.zone_label,
                                "frame": h.frame,
                                "timestamp_tc": format_timestamp(h.timestamp_sec),
                                "edge_pct": round(h.edge_ratio * 100.0, 2),
                            }
                            for h in hits
                        ],
                    },
                )
            )
        else:
            findings.append(
                CheckFinding(
                    code="SAFE_ZONES_OK",
                    category="safe_zones",
                    severity="PASS",
                    title="Safe zones clear",
                    message=f"No edge density above threshold in {frames_scanned} of {video.frame_count} frames checked.",
                    details={"preset": preset.name, "frames_checked": scanned, "preview_frames": safe_indices},
                )
            )

    # Summarize overall status
    fail_count = sum(1 for f in findings if f.severity == "FAIL")
    warn_count = sum(1 for f in findings if f.severity == "WARN")
    pass_count = sum(1 for f in findings if f.severity == "PASS")
    if fail_count > 0 or (strict and warn_count > 0):
        status = "FAIL"
    elif warn_count > 0:
        status = "WARN"
    else:
        status = "PASS"

    # Build frame badges for contact sheet
    sheet_items: list[dict[str, Any]] = []
    for fidx in sheet_indices:
        img = extracted.get(fidx)
        if img is None:
            continue
        badges: list[tuple[str, str]] = []  # (text, kind)
        if fidx in black_set:
            badges.append(("BLACK", "fail"))
        if fidx in freeze_frame_set:
            badges.append(("FREEZE", "warn"))
        if fidx in bleed_by_frame:
            badges.append(("BLEED", "warn"))
        sheet_items.append(
            {
                "frame": fidx,
                "timestamp_sec": times[fidx],
                "timestamp_tc": format_timestamp(times[fidx]),
                "image": img,
                "badges": badges,
            }
        )

    contact_path = out_path / "contact_sheet.png"
    render_contact_sheet(
        output_path=contact_path,
        video=video,
        preset=preset,
        items=sheet_items,
        frames_scanned=frames_scanned,
        findings=findings,
        status=status,
        fail_count=fail_count,
        warn_count=warn_count,
        loudness=loudness,
    )

    artifacts: dict[str, str] = {
        "manifest": str((out_path / "manifest.json").resolve()),
        "summary": str((out_path / "summary.md").resolve()),
        "contact_sheet": str(contact_path.resolve()),
    }

    if preset is not None and preset.zones:
        safe_frames = [
            {
                "frame": fidx,
                "timestamp_sec": times[fidx],
                "timestamp_tc": format_timestamp(times[fidx]),
                "image": extracted[fidx],
                "bleed_zones": bleed_by_frame.get(fidx, set()),
            }
            for fidx in safe_indices
            if fidx in extracted
        ]
        safe_path = out_path / "safe_zones.png"
        render_safe_zones_sheet(
            output_path=safe_path,
            video=video,
            preset=preset,
            frames=safe_frames,
            bleed_results=hits,
            frames_checked=frames_scanned if zones else 0,
        )
        artifacts["safe_zones"] = str(safe_path.resolve())

    report = CheckReport(
        video=video,
        preset=preset,
        sample_fps=sample_fps,
        frames_scanned=frames_scanned,
        scanned_indices=scanned,
        loudness=loudness,
        findings=findings,
        status=status,
        fail_count=fail_count,
        warn_count=warn_count,
        pass_count=pass_count,
        artifacts=artifacts,
    )

    write_check_manifest(report, out_path / "manifest.json")
    write_check_summary(report, out_path / "summary.md")
    return report
