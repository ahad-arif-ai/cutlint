"""Reference-frame style comparison engine (`cutlint compare`)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image, ImageChops, ImageFilter, ImageOps

from cutlint.ffmpeg import (
    VideoInfo,
    compute_scaled_size,
    extract_frames_by_indices,
    format_timestamp,
    source_frame,
    probe_video,
)
from cutlint.render.compare_strip import render_compare_strip
from cutlint.reports import write_compare_manifest, write_compare_summary


@dataclass(slots=True)
class CompareFrameMetric:
    frame: int
    timestamp_sec: float
    timestamp_tc: str
    color_similarity_pct: float
    structure_similarity_pct: float
    overall_similarity_pct: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(slots=True)
class CompareReport:
    video: VideoInfo
    ref_path: str
    ref_size: tuple[int, int]
    frames: list[CompareFrameMetric]
    avg_color_similarity_pct: float
    avg_structure_similarity_pct: float
    artifacts: dict[str, str]


def _color_histogram_similarity(img_a: Image.Image, img_b: Image.Image) -> float:
    """Compute RGB 16-bin histogram intersection similarity (0.0 - 100.0) in pure Pillow."""
    a_small = img_a.convert("RGB").resize((160, 160), Image.Resampling.BILINEAR)
    b_small = img_b.convert("RGB").resize((160, 160), Image.Resampling.BILINEAR)
    ha = a_small.histogram()  # 768 bins (256 R + 256 G + 256 B)
    hb = b_small.histogram()

    total_pixels = 160 * 160
    inter = 0.0
    for ch in range(3):
        base = ch * 256
        # Group into 16 coarse bins per channel (robust to tiny grading/compression shifts)
        for b in range(16):
            sa = sum(ha[base + b * 16 : base + (b + 1) * 16]) / total_pixels
            sb = sum(hb[base + b * 16 : base + (b + 1) * 16]) / total_pixels
            inter += min(sa, sb)
    return round((inter / 3.0) * 100.0, 1)


def _structure_similarity(img_a: Image.Image, img_b: Image.Image) -> float:
    """Compute blurred luminance + color structural similarity (0.0 - 100.0)."""
    a = ImageOps.fit(img_a.convert("RGB"), (160, 160), method=Image.Resampling.BILINEAR)
    b = ImageOps.fit(img_b.convert("RGB"), (160, 160), method=Image.Resampling.BILINEAR)
    a = a.filter(ImageFilter.GaussianBlur(radius=1.5))
    b = b.filter(ImageFilter.GaussianBlur(radius=1.5))
    diff = ImageChops.difference(a, b).convert("L")
    hist = diff.histogram()
    mean_diff = sum(i * c for i, c in enumerate(hist)) / (160 * 160)
    score = max(0.0, 1.0 - (mean_diff / 128.0)) * 100.0
    return round(score, 1)


def run_compare(
    video_path: str | Path,
    ref_path: str | Path,
    out_dir: str | Path,
    *,
    count: int = 4,
) -> CompareReport:
    """Extract key frames from video and build a clean side-by-side strip against the reference image."""
    ref_file = Path(ref_path)
    if not ref_file.is_file():
        raise FileNotFoundError(f"Reference image not found: {ref_file}")

    ref_img = Image.open(ref_file).convert("RGB")
    video = probe_video(video_path)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    sample_fps = min(round(video.fps or 30.0, 3), 30.0)
    est_frames = max(1, int(round(video.duration * sample_fps)))
    count = max(1, min(count, 6))

    # Pick key moments at 12%, 37%, 63%, 88% (avoiding dead frame-0 fade-in)
    if count == 1:
        fracs = [0.5]
    else:
        fracs = [0.12 + i * (0.76 / (count - 1)) for i in range(count)]

    indices = sorted(set(min(est_frames - 1, max(0, int(round(f * (est_frames - 1))))) for f in fracs))

    is_vertical = video.height > video.width
    disp_w, disp_h = compute_scaled_size(
        video.width, video.height, max_width=460 if not is_vertical else 340, max_height=600
    )
    extracted = extract_frames_by_indices(video_path, indices, sample_fps, disp_w, disp_h)

    frame_metrics: list[CompareFrameMetric] = []
    strip_frames: list[dict] = []
    for fidx in indices:
        img = extracted.get(fidx)
        if img is None:
            continue
        c_sim = _color_histogram_similarity(ref_img, img)
        s_sim = _structure_similarity(ref_img, img)
        overall = round(0.55 * c_sim + 0.45 * s_sim, 1)
        ts = round(fidx / sample_fps, 4)
        tc = format_timestamp(ts)
        m = CompareFrameMetric(
            frame=source_frame(fidx, sample_fps, video.fps),
            timestamp_sec=ts,
            timestamp_tc=tc,
            color_similarity_pct=c_sim,
            structure_similarity_pct=s_sim,
            overall_similarity_pct=overall,
        )
        frame_metrics.append(m)
        strip_frames.append({"metric": m, "image": img})

    avg_color = (
        round(sum(m.color_similarity_pct for m in frame_metrics) / len(frame_metrics), 1)
        if frame_metrics
        else 0.0
    )
    avg_struct = (
        round(sum(m.structure_similarity_pct for m in frame_metrics) / len(frame_metrics), 1)
        if frame_metrics
        else 0.0
    )

    strip_path = out_path / "compare_strip.png"
    render_compare_strip(
        output_path=strip_path,
        video=video,
        ref_path=ref_file,
        ref_img=ref_img,
        frames=strip_frames,
        avg_color_sim=avg_color,
        avg_struct_sim=avg_struct,
    )

    manifest_path = out_path / "compare_manifest.json"
    summary_path = out_path / "summary.md"

    report = CompareReport(
        video=video,
        ref_path=str(ref_file.resolve()),
        ref_size=ref_img.size,
        frames=frame_metrics,
        avg_color_similarity_pct=avg_color,
        avg_structure_similarity_pct=avg_struct,
        artifacts={
            "manifest": str(manifest_path.resolve()),
            "summary": str(summary_path.resolve()),
            "compare_strip": str(strip_path.resolve()),
        },
    )

    write_compare_manifest(report, manifest_path)
    write_compare_summary(report, summary_path)
    return report
