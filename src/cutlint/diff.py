"""Frame-by-frame visual regression diff engine (pure Pillow + FFmpeg)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import zip_longest
from pathlib import Path

from PIL import Image, ImageChops, ImageFilter

from cutlint.ffmpeg import (
    VideoInfo,
    compute_scaled_size,
    extract_frames_by_indices,
    format_timestamp,
    iter_proxy_frames,
    probe_video,
)
from cutlint.render.diff_strip import render_diff_strips
from cutlint.reports import write_diff_manifest, write_diff_summary


@dataclass(slots=True)
class FrameDiffMetric:
    frame: int
    timestamp_sec: float
    changed_ratio: float
    mean_diff: float
    max_diff: int
    changed: bool
    bbox_norm: tuple[float, float, float, float] | None = None


@dataclass(slots=True)
class ChangeSegment:
    segment_id: int
    start_frame: int
    end_frame: int
    start_sec: float
    end_sec: float
    peak_frame: int
    peak_sec: float
    peak_changed_pct: float
    peak_max_diff: int
    frame_count: int
    bbox_norm: tuple[float, float, float, float] | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["start_tc"] = format_timestamp(self.start_sec)
        d["end_tc"] = format_timestamp(self.end_sec)
        d["peak_tc"] = format_timestamp(self.peak_sec)
        return d


@dataclass(slots=True)
class DiffReport:
    old_video: VideoInfo
    new_video: VideoInfo
    sample_fps: float
    frames_compared: int
    changed_frames: int
    has_changes: bool
    duration_delta_sec: float
    resolution_changed: bool
    unmatched_frames: int
    sampled: bool
    metadata_changes: list[str]
    noise_floor: int
    area_threshold: float
    segments: list[ChangeSegment]
    selected_frames: list[dict]
    artifacts: dict[str, str]


def _analyze_frame_pair(
    img_a: Image.Image,
    img_b: Image.Image,
    noise_floor: int,
    area_threshold: float,
) -> tuple[float, float, int, bool, tuple[float, float, float, float] | None]:
    """Compare two proxy frames with a 1px blur to suppress H.264 4:2:0 / block noise."""
    blur_a = img_a.filter(ImageFilter.GaussianBlur(radius=1.0))
    blur_b = img_b.filter(ImageFilter.GaussianBlur(radius=1.0))
    diff_l = ImageChops.difference(blur_a, blur_b).convert("L")
    hist = diff_l.histogram()  # 256 bins in C

    total_pixels = img_a.width * img_a.height
    if total_pixels == 0:
        return 0.0, 0.0, 0, False, None

    changed_pixels = sum(hist[noise_floor + 1 :])
    changed_ratio = changed_pixels / total_pixels
    mean_diff = sum(i * c for i, c in enumerate(hist)) / total_pixels

    max_diff = 0
    for i in range(255, -1, -1):
        if hist[i] > 0:
            max_diff = i
            break

    # Detect either noticeable area change OR small crisp localized edit (like tiny text moving)
    small_crisp_threshold = max(0.0004, area_threshold * 0.25)
    is_changed = (changed_pixels > 0 and changed_ratio >= area_threshold) or (
        max_diff >= max(36, noise_floor * 2 + 10) and changed_ratio >= small_crisp_threshold
    )

    bbox_norm = None
    if is_changed:
        mask = diff_l.point(lambda p: 255 if p > noise_floor else 0)
        bbox = mask.getbbox()
        if bbox:
            w, h = img_a.width, img_a.height
            bbox_norm = (
                round(bbox[0] / w, 4),
                round(bbox[1] / h, 4),
                round(bbox[2] / w, 4),
                round(bbox[3] / h, 4),
            )

    return changed_ratio, mean_diff, max_diff, is_changed, bbox_norm


def _cluster_segments(metrics: list[FrameDiffMetric], max_gap: int = 1) -> list[ChangeSegment]:
    """Group contiguous changed frames (bridging tiny 1-frame gaps) into clean segments."""
    changed_indices = [i for i, m in enumerate(metrics) if m.changed]
    if not changed_indices:
        return []

    groups: list[list[FrameDiffMetric]] = []
    current: list[FrameDiffMetric] = [metrics[changed_indices[0]]]

    for idx in changed_indices[1:]:
        m = metrics[idx]
        if m.frame - current[-1].frame <= max_gap + 1:
            current.append(m)
        else:
            groups.append(current)
            current = [m]
    groups.append(current)

    segments: list[ChangeSegment] = []
    for seg_i, grp in enumerate(groups, start=1):
        peak = max(grp, key=lambda x: (x.changed_ratio, x.max_diff))
        segments.append(
            ChangeSegment(
                segment_id=seg_i,
                start_frame=grp[0].frame,
                end_frame=grp[-1].frame,
                start_sec=round(grp[0].timestamp_sec, 4),
                end_sec=round(grp[-1].timestamp_sec, 4),
                peak_frame=peak.frame,
                peak_sec=round(peak.timestamp_sec, 4),
                peak_changed_pct=round(peak.changed_ratio * 100.0, 2),
                peak_max_diff=peak.max_diff,
                frame_count=len(grp),
                bbox_norm=peak.bbox_norm,
            )
        )
    return segments


def _select_strip_frames(
    segments: list[ChangeSegment],
    metrics_by_frame: dict[int, FrameDiffMetric],
    max_strips: int,
) -> list[dict]:
    """Pick representative changed moments without duplicating identical consecutive frames."""
    if not segments:
        return []

    selected: list[dict] = []

    if len(segments) >= max_strips:
        # Pick top segments by impact while preserving chronological order
        top = sorted(
            segments,
            key=lambda s: (s.peak_changed_pct, s.peak_max_diff),
            reverse=True,
        )[:max_strips]
        top.sort(key=lambda s: s.peak_frame)
        for seg in top:
            selected.append(
                {
                    "segment_id": seg.segment_id,
                    "frame": seg.peak_frame,
                    "timestamp_sec": seg.peak_sec,
                    "timestamp_tc": format_timestamp(seg.peak_sec),
                    "changed_pct": seg.peak_changed_pct,
                    "max_diff": seg.peak_max_diff,
                    "range_label": (
                        f"f{seg.start_frame}..f{seg.end_frame}"
                        if seg.start_frame != seg.end_frame
                        else f"f{seg.start_frame}"
                    ),
                }
            )
        return selected

    # Include peak of every segment first
    chosen_frames: set[int] = set()
    for seg in segments:
        chosen_frames.add(seg.peak_frame)
        selected.append(
            {
                "segment_id": seg.segment_id,
                "frame": seg.peak_frame,
                "timestamp_sec": seg.peak_sec,
                "timestamp_tc": format_timestamp(seg.peak_sec),
                "changed_pct": seg.peak_changed_pct,
                "max_diff": seg.peak_max_diff,
                "range_label": (
                    f"f{seg.start_frame}..f{seg.end_frame}"
                    if seg.start_frame != seg.end_frame
                    else f"f{seg.start_frame}"
                ),
            }
        )

    # If we have spare slots and a long segment spans > 12 frames with evolving visual changes,
    # optionally add start/end points if their changed_ratio or bbox meaningfully shifted.
    if len(selected) < max_strips:
        for seg in segments:
            if len(selected) >= max_strips:
                break
            if seg.end_frame - seg.start_frame < 12:
                continue
            for candidate_f in (seg.start_frame, seg.end_frame):
                if len(selected) >= max_strips:
                    break
                if candidate_f in chosen_frames:
                    continue
                cm = metrics_by_frame.get(candidate_f)
                pm = metrics_by_frame.get(seg.peak_frame)
                if not cm or not pm or not cm.changed:
                    continue
                # Only add extra sample from same segment if the diff area or bbox meaningfully differs
                area_delta = abs(cm.changed_ratio - pm.changed_ratio)
                bbox_shifted = cm.bbox_norm != pm.bbox_norm and (
                    cm.bbox_norm is not None
                    and pm.bbox_norm is not None
                    and sum(abs(a - b) for a, b in zip(cm.bbox_norm, pm.bbox_norm)) > 0.08
                )
                if area_delta > 0.015 or bbox_shifted:
                    chosen_frames.add(candidate_f)
                    selected.append(
                        {
                            "segment_id": seg.segment_id,
                            "frame": cm.frame,
                            "timestamp_sec": round(cm.timestamp_sec, 4),
                            "timestamp_tc": format_timestamp(cm.timestamp_sec),
                            "changed_pct": round(cm.changed_ratio * 100.0, 2),
                            "max_diff": cm.max_diff,
                            "range_label": f"f{seg.start_frame}..f{seg.end_frame}",
                        }
                    )

    selected.sort(key=lambda item: item["frame"])
    return selected


def run_diff(
    old_path: str | Path,
    new_path: str | Path,
    out_dir: str | Path,
    *,
    fps: float | None = None,
    threshold: float = 0.002,
    noise_floor: int = 16,
    max_strips: int = 8,
) -> DiffReport:
    """Compare two videos frame-by-frame and generate diff_manifest.json, summary.md, and diff_strips.png."""
    old_info = probe_video(old_path)
    new_info = probe_video(new_path)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Native order preserves even a single-frame edit. Only normalize if the
    # timelines differ or the caller explicitly asks for a different cadence.
    same_rate = old_info.fps == new_info.fps
    same_timing = same_rate and (
        not (old_info.is_vfr or new_info.is_vfr)
        or old_info.timestamps == new_info.timestamps
    )
    sample_fps = fps or min(old_info.fps, new_info.fps)
    sampled = not same_timing or sample_fps != old_info.fps
    timeline_fps = sample_fps if sampled else None
    proxy_w, proxy_h = compute_scaled_size(new_info.width, new_info.height, max_width=320, max_height=320)

    metrics: list[FrameDiffMetric] = []
    gen_old = iter_proxy_frames(old_path, timeline_fps, proxy_w, proxy_h, timestamps=old_info.timestamps)
    gen_new = iter_proxy_frames(new_path, timeline_fps, proxy_w, proxy_h, timestamps=new_info.timestamps)
    unmatched = 0
    extra_side = ""
    try:
        # Exhaust both streams, including errors and extra frames after the shared prefix.
        for old_frame, new_frame in zip_longest(gen_old, gen_new):
            if old_frame is None or new_frame is None:
                extra_side = "new" if old_frame is None else "original"
                unmatched += 1
                continue
            idx_a, ts_a, img_a = old_frame
            _, _, img_b = new_frame
            changed_ratio, mean_diff, max_diff, is_changed, bbox_norm = _analyze_frame_pair(
                img_a, img_b, noise_floor=noise_floor, area_threshold=threshold
            )
            metrics.append(
                FrameDiffMetric(
                    frame=idx_a,
                    timestamp_sec=round(ts_a, 4),
                    changed_ratio=changed_ratio,
                    mean_diff=round(mean_diff, 3),
                    max_diff=max_diff,
                    changed=is_changed,
                    bbox_norm=bbox_norm,
                )
            )
    finally:
        gen_old.close()
        gen_new.close()

    segments = _cluster_segments(metrics)
    metrics_by_frame = {m.frame: m for m in metrics}
    selected = _select_strip_frames(segments, metrics_by_frame, max_strips=max_strips)

    duration_delta = round(new_info.duration - old_info.duration, 3)
    resolution_changed = (old_info.width != new_info.width) or (old_info.height != new_info.height)
    changed_frames = sum(1 for m in metrics if m.changed)
    if same_timing:
        # Resampling can hide or duplicate a trailing frame.
        unmatched = abs(new_info.frame_count - old_info.frame_count)
        extra_side = "new" if new_info.frame_count > old_info.frame_count else "original"
    reasons = []
    if resolution_changed:
        reasons.append(f"Resolution {old_info.width}x{old_info.height} -> {new_info.width}x{new_info.height}")
    if unmatched:
        unit = "frame" if same_timing else "sample"
        if unmatched != 1:
            unit += "s"
        reasons.append(f"{unmatched} unmatched {unit} in the {extra_side} video")
    if abs(duration_delta) > 0.5 / max(old_info.fps, new_info.fps):
        reasons.append(f"Duration {duration_delta:+.3f}s")
    has_changes = changed_frames > 0 or bool(reasons)

    disp_w, disp_h = compute_scaled_size(new_info.width, new_info.height, max_width=520, max_height=460)
    midpoint = metrics[len(metrics) // 2]
    indices = [item["frame"] for item in selected] or [midpoint.frame]
    old_frames = extract_frames_by_indices(old_path, indices, timeline_fps, disp_w, disp_h)
    new_frames = extract_frames_by_indices(new_path, indices, timeline_fps, disp_w, disp_h)
    strip_rows = [
        {**item, "old_img": old_frames[item["frame"]], "new_img": new_frames[item["frame"]]}
        for item in selected
    ]
    preview_pair = None if selected else (
        old_frames[midpoint.frame], new_frames[midpoint.frame], midpoint.frame, midpoint.timestamp_sec
    )

    strips_path = out_path / "diff_strips.png"
    render_diff_strips(
        output_path=strips_path,
        old_info=old_info,
        new_info=new_info,
        rows=strip_rows,
        sample_fps=sample_fps,
        frames_compared=len(metrics),
        changed_frames=changed_frames,
        noise_floor=noise_floor,
        has_changes=has_changes,
        sampled=sampled,
        change_reasons=reasons,
        preview_pair=preview_pair,
    )

    manifest_path = out_path / "diff_manifest.json"
    summary_path = out_path / "summary.md"

    artifacts = {
        "manifest": str(manifest_path.resolve()),
        "summary": str(summary_path.resolve()),
        "diff_strips": str(strips_path.resolve()),
    }

    report = DiffReport(
        old_video=old_info,
        new_video=new_info,
        sample_fps=sample_fps,
        frames_compared=len(metrics),
        changed_frames=changed_frames,
        has_changes=has_changes,
        duration_delta_sec=duration_delta,
        resolution_changed=resolution_changed,
        sampled=sampled,
        unmatched_frames=unmatched,
        metadata_changes=reasons,
        noise_floor=noise_floor,
        area_threshold=threshold,
        segments=segments,
        selected_frames=selected,
        artifacts=artifacts,
    )

    write_diff_manifest(report, manifest_path)
    write_diff_summary(report, summary_path)
    return report
