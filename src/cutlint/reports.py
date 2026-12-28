"""JSON manifest and Markdown summary writers for diff, check, and compare commands."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from cutlint import __version__
from cutlint.ffmpeg import format_timestamp

if TYPE_CHECKING:
    from cutlint.check import CheckReport
    from cutlint.compare import CompareReport
    from cutlint.diff import DiffReport


def _iso_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def clear_artifacts(out_dir: str | Path, names: tuple[str, ...]) -> Path:
    """Create the output folder and remove only the named reports left there by an earlier run."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    for name in names:
        stale = out_path / name
        if stale.is_file():
            stale.unlink()
    return out_path


def write_diff_manifest(report: DiffReport, path: Path) -> None:
    payload = {
        "schema_version": 2,
        "tool": "cutlint",
        "tool_version": __version__,
        "command": "diff",
        "generated_at": _iso_now(),
        "status": "CHANGED" if report.has_changes else ("SAMPLES_MATCH" if report.sampled else "IDENTICAL"),
        "has_changes": report.has_changes,
        "visual_status": "CHANGED" if report.changed_frames else "MATCH",
        "audio_status": report.audio.status,
        "old_video": report.old_video.to_dict(),
        "new_video": report.new_video.to_dict(),
        "comparison": {
            "sample_fps": report.sample_fps,
            "frames_compared": report.frames_compared,
            "sampled": report.sampled,
            "index_basis": "source",
            "frame_numbers_from": "new_video",
            "unmatched_frames": report.unmatched_frames,
            "metadata_changes": report.metadata_changes,
            "changed_frames": report.changed_frames,
            "duration_delta_sec": report.duration_delta_sec,
            "resolution_changed": report.resolution_changed,
            "noise_floor": report.noise_floor,
            "area_threshold": report.area_threshold,
        },
        "audio": report.audio.to_dict(),
        "segments": [s.to_dict() for s in report.segments],
        "selected_strips": report.selected_frames,
        "artifacts": report.artifacts,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _audio_line(report: DiffReport) -> str:
    audio = report.audio
    if audio.changes:
        return "; ".join(audio.changes)
    if audio.status == "NO_AUDIO":
        return "neither video has an audio track"
    return "matches in loudness and level over time"


def write_diff_summary(report: DiffReport, path: Path) -> None:
    old_name = Path(report.old_video.path).name
    new_name = Path(report.new_video.path).name
    status_label = "CHANGES DETECTED" if report.has_changes else "NO CHANGES"

    unit = "timeline samples" if report.sampled else "source frames"
    if report.sampled and not report.has_changes:
        status_label = "SAMPLED FRAMES MATCH"
    lines = [
        f"# cutlint diff — {status_label}",
        "",
        f"- **Before:** `{old_name}` ({report.old_video.width}x{report.old_video.height}, {report.old_video.fps} fps, {report.old_video.duration:.2f}s)",
        f"- **After:** `{new_name}` ({report.new_video.width}x{report.new_video.height}, {report.new_video.fps} fps, {report.new_video.duration:.2f}s)",
        f"- **Scanned:** {report.frames_compared} {unit} @ {report.sample_fps} fps (`{report.changed_frames}` changed)",
    ]
    lines.extend(f"- {reason}" for reason in report.metadata_changes)
    visual = f"{len(report.segments)} changed segment(s)" if report.segments else "no changes above the thresholds"
    lines.append(f"- **Picture:** {visual}")
    lines.append(f"- **Audio:** {_audio_line(report)}")
    if report.sampled:
        lines.append(f"- Source frames before and after: {report.old_video.frame_count} and {report.new_video.frame_count}")
        lines.append("- Frame numbers are the source frames of the after video nearest to each sample.")

    lines.extend(["", "## Changed Segments", ""])
    if not report.segments:
        lines.append("No pixel changes exceeded the thresholds in the compared pairs.")
    else:
        counted = " samples" if report.sampled else ""
        lines.append(f"| # | Time Range | Frames | Peak Moment | Peak Area Changed | Max Pixel Delta | Detected By |")
        lines.append("|---|---|---|---|---|---|---|")
        for seg in report.segments:
            lines.append(
                f"| {seg.segment_id} | `{format_timestamp(seg.start_sec)}` -> `{format_timestamp(seg.end_sec)}` "
                f"| `f{seg.start_frame}..f{seg.end_frame}` ({seg.frame_count}{counted}) "
                f"| `f{seg.peak_frame}` (`{format_timestamp(seg.peak_sec)}`) "
                f"| {seg.peak_changed_pct:.2f}% | {seg.peak_max_diff}/255 "
                f"| {', '.join(name.replace('_', ' ') for name in seg.detected_by)} |"
            )

    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            f"- `diff_strips.png` — side-by-side Before | After | Amplified Change Heatmap",
            f"- `diff_manifest.json` — full machine-readable diff data",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def write_check_manifest(report: CheckReport, path: Path) -> None:
    payload = {
        "schema_version": 2,
        "tool": "cutlint",
        "tool_version": __version__,
        "command": "check",
        "generated_at": _iso_now(),
        "status": report.status,
        "counts": {
            "fail": report.fail_count,
            "warn": report.warn_count,
            "pass": report.pass_count,
        },
        "skipped_checks": list(report.skipped),
        "video": report.video.to_dict(),
        "preset": report.preset.name if report.preset else None,
        "scan": {
            "sample_fps": report.sample_fps,
            "frames_scanned": report.frames_scanned,
            "coverage": "full" if report.frames_scanned == report.video.frame_count else "sampled",
            "index_basis": "source",
            "sampled_indices": report.scanned_indices if report.frames_scanned < report.video.frame_count else None,
        },
        "audio_loudness": report.loudness.to_dict() if report.loudness else None,
        "findings": [f.to_dict() for f in report.findings],
        "artifacts": report.artifacts,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def write_check_summary(report: CheckReport, path: Path) -> None:
    v = report.video
    name = Path(v.path).name
    preset_txt = report.preset.name if report.preset else "none (generic checks)"

    lines = [
        f"# cutlint check — {report.status}",
        "",
        f"- **File:** `{name}`",
        f"- **Preset:** `{preset_txt}`",
        f"- **Video:** {v.width}x{v.height} ({v.aspect_label}) @ {v.fps} fps, {v.duration:.2f}s, `{v.codec}` / `{v.pix_fmt}`",
        f"- **Coverage:** {report.frames_scanned}/{v.frame_count} source frames checked",
        f"- **Summary:** **{report.fail_count} FAIL** · **{report.warn_count} WARN** · **{report.pass_count} PASS**",
    ]
    if report.skipped:
        lines.append(f"- **Skipped by request:** {', '.join(report.skipped)}")
    if report.status == "FAIL" and not report.fail_count:
        lines.append("- Strict mode treats warnings as failures.")
    if report.loudness is not None:
        i_val = f"{report.loudness.integrated_lufs:.1f} LUFS" if report.loudness.integrated_lufs is not None else "N/A"
        tp_val = f"{report.loudness.true_peak_dbtp:+.2f} dBTP" if report.loudness.true_peak_dbtp is not None else "N/A"
        lines.append(f"- **Audio (EBU R128):** `{i_val}` · True Peak `{tp_val}`")

    lines.extend(["", "## Findings", ""])
    lines.append("| Severity | Check | Details |")
    lines.append("|---|---|---|")
    # Order FAIL -> WARN -> PASS
    order = {"FAIL": 0, "WARN": 1, "PASS": 2}
    for f in sorted(report.findings, key=lambda x: order.get(x.severity, 9)):
        lines.append(f"| **{f.severity}** | `{f.code}` — {f.title} | {f.message} |")

    lines.extend(["", "## Artifacts", ""])
    lines.append("- `contact_sheet.png` — labeled timeline overview grid")
    if "safe_zones" in report.artifacts:
        lines.append("- `safe_zones.png` — platform/broadcast safe-zone audit overlays")
    lines.append("- `manifest.json` — structured JSON report")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_compare_manifest(report: CompareReport, path: Path) -> None:
    payload = {
        "schema_version": 1,
        "tool": "cutlint",
        "tool_version": __version__,
        "command": "compare",
        "generated_at": _iso_now(),
        "video": report.video.to_dict(),
        "reference": {
            "path": report.ref_path,
            "width": report.ref_size[0],
            "height": report.ref_size[1],
        },
        "summary_metrics": {
            "avg_color_similarity_pct": report.avg_color_similarity_pct,
            "avg_structure_similarity_pct": report.avg_structure_similarity_pct,
        },
        "frames": [f.to_dict() for f in report.frames],
        "artifacts": report.artifacts,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def write_compare_summary(report: CompareReport, path: Path) -> None:
    v_name = Path(report.video.path).name
    r_name = Path(report.ref_path).name
    lines = [
        f"# cutlint compare — `{v_name}` vs `{r_name}`",
        "",
        f"- **Video:** `{v_name}` ({report.video.width}x{report.video.height}, {report.video.fps} fps, {report.video.duration:.2f}s)",
        f"- **Reference:** `{r_name}` ({report.ref_size[0]}x{report.ref_size[1]})",
        f"- **Average Color Similarity:** `{report.avg_color_similarity_pct:.1f}%`",
        f"- **Average Structural Similarity:** `{report.avg_structure_similarity_pct:.1f}%`",
        "",
        "## Extracted Key Frames",
        "",
        "| Frame | Timestamp | Color Match | Structure Match | Overall |",
        "|---|---|---|---|---|",
    ]
    for f in report.frames:
        lines.append(
            f"| `f{f.frame}` | `{f.timestamp_tc}` | {f.color_similarity_pct:.1f}% "
            f"| {f.structure_similarity_pct:.1f}% | {f.overall_similarity_pct:.1f}% |"
        )
    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            "- `compare_strip.png` — side-by-side strip (Reference + key frames)",
            "- `compare_manifest.json` — structured JSON metrics",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")
