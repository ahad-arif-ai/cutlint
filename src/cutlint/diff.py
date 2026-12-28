"""Frame-by-frame visual regression diff engine (pure Pillow + FFmpeg)."""

from __future__ import annotations

from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from itertools import zip_longest
from pathlib import Path
from typing import Callable, Iterator

from PIL import Image, ImageChops, ImageFilter, ImageStat

from cutlint.audio_diff import AudioDiff, compare_audio
from cutlint.ffmpeg import (
    VideoInfo,
    compute_scaled_size,
    extract_frames_by_indices,
    format_timestamp,
    iter_proxy_frames,
    iter_selected_frames,
    probe_video,
    require_file,
    source_frame,
)
from cutlint.pixels import channel_max, spread_5x5
from cutlint.render.diff_strip import render_diff_strips
from cutlint.reports import clear_artifacts, write_diff_manifest, write_diff_summary


# Limits measured against H.264, H.265 and VP9 re-encodes, and scaled by --noise-floor (default 16).
COLOR_FLOOR_SCALE = 1.5   # 24/255 in one colour channel
TONE_FLOOR_SCALE = 0.75   # 12/255 average shift of a frame region
TONE_MIN_AREA = 0.02
DRIFT_FLOOR_SCALE = 0.25  # 4/255 average shift of the whole frame
DETAIL_FLOOR_SCALE = 2.5  # 40/255 inside a small cluster
DETAIL_MIN_PIXELS = 12
DETAIL_DENSITY = 0.45
DETAIL_MIN_SHARE = 0.25
DETAIL_MIN_FRAMES = 3
DETAIL_CHECKS_PER_SEC = 8
SCAN_MAX_SIDE = 640

DIFF_ARTIFACTS = ("diff_manifest.json", "summary.md", "diff_strips.png")


@dataclass(slots=True)
class FrameDiffMetric:
    frame: int
    timestamp_sec: float
    changed_ratio: float
    mean_diff: float
    max_diff: int
    changed: bool
    bbox_norm: tuple[float, float, float, float] | None = None
    detected_by: tuple[str, ...] = ()
    suspect: bool = False  # Needs a closer look for a small edit.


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
    detected_by: list[str] = field(default_factory=list)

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
    audio: AudioDiff
    noise_floor: int
    area_threshold: float
    segments: list[ChangeSegment]
    selected_frames: list[dict]
    artifacts: dict[str, str]


def _hot(diff: Image.Image, floor: float) -> Image.Image:
    return diff.point([255 if v > floor else 0 for v in range(256)] * len(diff.getbands()))


def _magnitude(signed: Image.Image) -> Image.Image:
    """Turn a difference stored around 128 into its absolute size."""
    return signed.point([abs(v - 128) for v in range(256)] * len(signed.getbands()))


def _bbox_norm(mask: Image.Image) -> tuple[float, float, float, float] | None:
    box = mask.getbbox()
    if not box:
        return None
    w, h = mask.size
    return (round(box[0] / w, 4), round(box[1] / h, 4), round(box[2] / w, 4), round(box[3] / h, 4))


def _local_contrast(img: Image.Image) -> Image.Image:
    return channel_max(ImageChops.difference(
        spread_5x5(img, ImageChops.lighter), spread_5x5(img, ImageChops.darker)
    ))


def _find_detail_change(
    img_a: Image.Image, img_b: Image.Image, floor: float
) -> tuple[int, int, tuple[float, float, float, float]] | None:
    """Return (pixels, peak, bbox) for dense, crisp changes such as one edited character, or None.

    Compression error is scattered, and small next to the contrast of the edge that caused it.
    A changed glyph is a tight cluster whose difference is comparable with that contrast.
    """
    # Eight bits cannot hold a full signed difference, and white text on a dark card needs one.
    halves = ImageChops.subtract(img_b, img_a, scale=2, offset=128)
    diff = channel_max(_magnitude(halves.filter(ImageFilter.GaussianBlur(radius=0.8))))
    diff = diff.point([min(255, v * 2) for v in range(256)])
    hot = _hot(diff, floor)
    if hot.histogram()[255] < DETAIL_MIN_PIXELS:
        return None
    window = ImageFilter.BoxBlur(2)
    candidates = _hot(hot.filter(window), 255 * DETAIL_DENSITY).getbbox()
    if not candidates:
        return None
    # The contrast filters are slow, so only run them around the candidates.
    w, h = diff.size
    x0, y0 = max(0, candidates[0] - 8), max(0, candidates[1] - 8)
    crop = (x0, y0, min(w, candidates[2] + 8), min(h, candidates[3] + 8))
    diff, hot = diff.crop(crop), hot.crop(crop)
    contrast = ImageChops.lighter(_local_contrast(img_a.crop(crop)), _local_contrast(img_b.crop(crop)))
    strong = ImageChops.subtract(diff, contrast.point([v // 2 for v in range(256)]))
    hot = ImageChops.multiply(hot, _hot(strong, 0))
    dense = _hot(hot.filter(window), 255 * DETAIL_DENSITY)
    # Grow back to the whole 5px window that was dense, then keep the changed pixels in it.
    mask = ImageChops.multiply(hot, spread_5x5(dense, ImageChops.lighter))
    kept = mask.histogram()[255]
    # Clusters that merely stand among similar speckle everywhere are texture noise.
    if not kept or kept < hot.histogram()[255] * DETAIL_MIN_SHARE:
        return None
    box = mask.getbbox()
    bbox = (round((x0 + box[0]) / w, 4), round((y0 + box[1]) / h, 4),
            round((x0 + box[2]) / w, 4), round((y0 + box[3]) / h, 4))
    return kept, ImageChops.multiply(diff, mask).getextrema()[1], bbox


def _analyze_frame_pair(
    img_a: Image.Image,
    img_b: Image.Image,
    noise_floor: int,
    area_threshold: float,
) -> tuple[float, float, int, tuple[str, ...], tuple[float, float, float, float] | None, bool]:
    """Compare two RGB frames.

    Returns (changed_ratio, mean_diff, max_diff, detected_by, bbox, suspect). A suspect frame has a
    small cluster of strong differences, which needs a closer look to tell from compression error.
    """
    # One signed difference serves every check below, because averaging and blurring are linear.
    signed = ImageChops.subtract(img_b, img_a, scale=1, offset=128)
    if all(low == high == 128 for low, high in signed.getextrema()):
        return 0.0, 0.0, 0, (), None, False

    found: list[str] = []
    boxes: list[tuple[float, float, float, float] | None] = []
    ratios: list[float] = []

    # 1. Area: a small, blurred copy hides block noise. Chroma is noisier than luma, so a
    #    single colour channel has to move further than overall brightness does.
    size = compute_scaled_size(img_a.width, img_a.height, max_width=320, max_height=320)
    small = signed.resize(size, Image.Resampling.BOX)
    blurred = small.filter(ImageFilter.GaussianBlur(radius=1.0))
    luma, color = _magnitude(blurred.convert("L")), channel_max(_magnitude(blurred))
    area_mask = ImageChops.lighter(_hot(luma, noise_floor), _hot(color, noise_floor * COLOR_FLOOR_SCALE))
    area_ratio = area_mask.histogram()[255] / (size[0] * size[1])
    max_diff = color.getextrema()[1]
    if max_diff >= 127:
        # The signed copy stops at 127. That is plenty for a verdict, but report the real peak.
        full = ImageChops.difference(img_a, img_b).resize(size, Image.Resampling.BOX)
        max_diff = channel_max(full).getextrema()[1]
    if area_ratio > 0 and area_ratio >= area_threshold or (
        luma.getextrema()[1] >= max(36, noise_floor * 2 + 10)
        and area_ratio >= max(0.0004, area_threshold * 0.25)
    ):
        found.append("area")
        boxes.append(_bbox_norm(area_mask))
        ratios.append(area_ratio)

    # 2. Tone: block averages cancel compression noise, which leaves colour and exposure shifts.
    grid = (32, 18) if img_a.width >= img_a.height else (18, 32)
    tone = channel_max(_magnitude(small.resize(grid, Image.Resampling.BOX)))
    tone_mask = _hot(tone, max(2, noise_floor * TONE_FLOOR_SCALE))
    tone_ratio = tone_mask.histogram()[255] / (grid[0] * grid[1])
    drift = max(abs(mean - 128) for mean in ImageStat.Stat(small).mean)
    if tone_ratio >= TONE_MIN_AREA or drift > max(1, noise_floor * DRIFT_FLOOR_SCALE):
        found.append("color_or_exposure")
        if not tone_mask.getbbox():
            # A faint shift over the whole frame need not stand out in any one block.
            tone_mask = _hot(tone, tone.getextrema()[1] / 2)
            tone_ratio = tone_mask.histogram()[255] / (grid[0] * grid[1])
        boxes.append(_bbox_norm(tone_mask))
        ratios.append(tone_ratio)

    # 3. Detail: flag anything that might be a small edit, for `_confirm_details` to examine.
    hot = _hot(channel_max(_magnitude(signed)), min(120, max(8, noise_floor * DETAIL_FLOOR_SCALE)))
    suspect = bool(hot.getbbox()) and hot.filter(ImageFilter.BoxBlur(1)).getextrema()[1] >= 255 * 0.5

    known = [box for box in boxes if box]
    bbox = None
    if known:
        bbox = (min(b[0] for b in known), min(b[1] for b in known),
                max(b[2] for b in known), max(b[3] for b in known))
    return max(ratios, default=area_ratio), ImageStat.Stat(color).mean[0], max_diff, tuple(found), bbox, suspect


def _confirm_details(
    metrics: list[FrameDiffMetric],
    read: Callable[[list[tuple[int, int, int]]], Iterator[tuple[Image.Image, Image.Image]]],
    fps: float,
    noise_floor: int,
) -> None:
    """Re-examine suspect frames at higher resolution and mark those with a real small edit.

    An edit has to appear in the same place in two checks, because codecs often drop or smear a
    tiny detail for a single frame.
    """
    runs: list[list[FrameDiffMetric]] = []
    for prev, m in zip([None, *metrics], metrics):
        if not m.suspect or m.changed:
            continue
        if runs and runs[-1][-1] is prev:
            runs[-1].append(m)
        else:
            runs.append([m])
    runs = [run for run in runs if len(run) >= min(DETAIL_MIN_FRAMES, len(metrics))]
    if not runs:
        return

    step = max(2, round(fps / DETAIL_CHECKS_PER_SEC))
    checks: list[list[int]] = []  # Positions inside each run.
    ranges: list[tuple[int, int, int]] = []
    for run in runs:
        picks = list(range(0, len(run), step))
        ranges.append((run[0].frame, run[picks[-1]].frame, step))
        if picks[-1] != len(run) - 1:
            picks.append(len(run) - 1)
            ranges.append((run[-1].frame, run[-1].frame, 1))
        checks.append(picks)

    floor = max(8, noise_floor * DETAIL_FLOOR_SCALE)
    images = read(ranges)
    for run, picks in zip(runs, checks):
        results = []
        for _ in picks:
            img_a, img_b = next(images)
            hit = _find_detail_change(img_a, img_b, floor)
            results.append(hit and (hit[0] / (img_a.width * img_a.height), hit[1], hit[2]))
        solid = [False] * len(picks)
        if len(picks) == 1:
            solid[0] = bool(results[0])
        for i in range(len(picks) - 1):
            if results[i] and results[i + 1] and _near(results[i][2], results[i + 1][2]):
                solid[i] = solid[i + 1] = True
        for pos, m in enumerate(run):
            low = min(pos // step, len(picks) - 1)
            high = min(low + 1, len(picks) - 1)
            i = low if pos - picks[low] <= picks[high] - pos else high  # The nearest check decides.
            if solid[i]:
                ratio, peak, box = results[i]
                m.changed, m.detected_by, m.bbox_norm = True, ("small_detail",), box
                m.changed_ratio, m.max_diff = max(m.changed_ratio, ratio), max(m.max_diff, peak)


def _near(a: tuple[float, ...], b: tuple[float, ...], slack: float = 0.03) -> bool:
    return (a[0] <= b[2] + slack and b[0] <= a[2] + slack and a[1] <= b[3] + slack and b[1] <= a[3] + slack)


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
                peak_changed_pct=max(0.01, round(peak.changed_ratio * 100.0, 2)),
                peak_max_diff=peak.max_diff,
                frame_count=len(grp),
                bbox_norm=peak.bbox_norm,
                detected_by=sorted({name for m in grp for name in m.detected_by}),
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
    require_file(old_path)
    require_file(new_path)
    out_path = clear_artifacts(out_dir, DIFF_ARTIFACTS)
    with ThreadPoolExecutor(2) as pool:
        old_info, new_info = pool.map(probe_video, (old_path, new_path))
    audio = compare_audio(old_path, new_path, old_info, new_info)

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
    # Never enlarge either side: a softer, upscaled frame would look like an edit.
    smaller = min((old_info, new_info), key=lambda v: v.width * v.height)
    longest = max(smaller.width, smaller.height)

    def size_within(limit: int) -> tuple[int, int]:
        limit = min(limit, longest)
        return compute_scaled_size(new_info.width, new_info.height, max_width=limit, max_height=limit)

    metrics: list[FrameDiffMetric] = []
    scan_size = size_within(SCAN_MAX_SIDE)
    gen_old = iter_proxy_frames(old_path, timeline_fps, *scan_size, timestamps=old_info.timestamps)
    gen_new = iter_proxy_frames(new_path, timeline_fps, *scan_size, timestamps=new_info.timestamps)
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
            changed_ratio, mean_diff, max_diff, detected_by, bbox_norm, suspect = _analyze_frame_pair(
                img_a, img_b, noise_floor=noise_floor, area_threshold=threshold
            )
            metrics.append(
                FrameDiffMetric(
                    frame=idx_a,
                    timestamp_sec=round(ts_a, 4),
                    changed_ratio=changed_ratio,
                    mean_diff=round(mean_diff, 3),
                    max_diff=max_diff,
                    changed=bool(detected_by),
                    bbox_norm=bbox_norm,
                    detected_by=detected_by,
                    suspect=suspect,
                )
            )
    finally:
        gen_old.close()
        gen_new.close()

    # Half size within 1280 to 1920 pixels still resolves one character of a small caption.
    detail_size = size_within(max(1280, min(1920, longest // 2)))
    _confirm_details(
        metrics,
        lambda ranges: zip(
            iter_selected_frames(old_path, ranges, timeline_fps, *detail_size),
            iter_selected_frames(new_path, ranges, timeline_fps, *detail_size),
        ),
        sample_fps,
        noise_floor,
    )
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
    has_changes = changed_frames > 0 or bool(reasons) or audio.changed

    disp_w, disp_h = compute_scaled_size(new_info.width, new_info.height, max_width=520, max_height=460)
    midpoint = metrics[len(metrics) // 2]
    indices = [item["frame"] for item in selected] or [midpoint.frame]
    old_frames = extract_frames_by_indices(old_path, indices, timeline_fps, disp_w, disp_h)
    new_frames = extract_frames_by_indices(new_path, indices, timeline_fps, disp_w, disp_h)

    # Everything above works on the scan timeline. Reports show real frame numbers of the new video.
    def native(index: int) -> int:
        if not sampled:
            return index
        if new_info.is_vfr:
            times = new_info.timestamps
            after = min(bisect_left(times, index / sample_fps), len(times) - 1)
            before = max(0, after - 1)
            return min(before, after, key=lambda i: abs(times[i] - index / sample_fps))
        return min(source_frame(index, sample_fps, new_info.fps), new_info.frame_count - 1)

    segments = [
        replace(seg, start_frame=native(seg.start_frame), end_frame=native(seg.end_frame),
                peak_frame=native(seg.peak_frame))
        for seg in segments
    ]
    range_labels = {
        seg.segment_id: (
            f"f{seg.start_frame}..f{seg.end_frame}" if seg.start_frame != seg.end_frame else f"f{seg.start_frame}"
        )
        for seg in segments
    }
    preview_pair = None if selected else (
        old_frames[midpoint.frame], new_frames[midpoint.frame], native(midpoint.frame), midpoint.timestamp_sec
    )
    strip_rows = []
    for item in selected:
        index = item["frame"]
        item["frame"] = native(index)
        item["range_label"] = range_labels[item["segment_id"]]
        strip_rows.append({**item, "old_img": old_frames[index], "new_img": new_frames[index]})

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
        change_reasons=reasons + audio.changes,
        audio_status=audio.status,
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
        audio=audio,
        noise_floor=noise_floor,
        area_threshold=threshold,
        segments=segments,
        selected_frames=selected,
        artifacts=artifacts,
    )

    write_diff_manifest(report, manifest_path)
    write_diff_summary(report, summary_path)
    return report
