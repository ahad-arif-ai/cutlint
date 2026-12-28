"""Command-line interface for cutlint."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from PIL import UnidentifiedImageError

from cutlint import __version__
from cutlint.check import CHECK_NAMES, run_check
from cutlint.compare import run_compare
from cutlint.diff import run_diff
from cutlint.ffmpeg import FFmpegError
from cutlint.presets import PresetError, list_presets, load_preset
from cutlint.render.safe_zones import render_preset_preview


def _safe_console_encoding() -> None:
    """Prevent UnicodeEncodeError on legacy Windows cp1252 consoles."""
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(errors="replace")
            except Exception:
                pass


def _parse_skip(value: str) -> tuple[str, ...]:
    names = tuple(part.strip().lower().replace("-", "_") for part in value.split(",") if part.strip())
    unknown = [name for name in names if name not in CHECK_NAMES]
    if unknown or not names:
        raise argparse.ArgumentTypeError(
            f"unknown check '{', '.join(unknown)}' (choose from {', '.join(CHECK_NAMES)})"
        )
    return names


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cutlint",
        description=(
            "Visual regression testing, frame-diff, and QA runner for code-generated video.\n"
            "Exit codes: 0 = pass/identical, 1 = QA failure or visual diff found, 2 = CLI/runtime error."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"cutlint {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    # 1. cutlint diff
    p_diff = sub.add_parser(
        "diff",
        help="Compare two video versions frame-by-frame and render changed moments.",
        description=(
            "Compare the picture and audio of two versions of a video (tolerating re-encode noise "
            "and minor VFR timing jitter). Writes diff_manifest.json, summary.md, and diff_strips.png."
        ),
    )
    p_diff.add_argument("old_video", help="Path to the baseline / older video file.")
    p_diff.add_argument("new_video", help="Path to the updated / newer video file.")
    p_diff.add_argument(
        "--out",
        default="./cutlint-diff",
        help="Output directory for diff artifacts (default: ./cutlint-diff).",
    )
    p_diff.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Optional common sampling rate. Matching timelines use every frame by default.",
    )
    p_diff.add_argument(
        "--threshold",
        type=float,
        default=0.002,
        help=(
            "Minimum fraction of pixels changed per frame (default: 0.002 = 0.2%%). "
            "Small crisp edits and overall colour shifts are reported below it."
        ),
    )
    p_diff.add_argument(
        "--noise-floor",
        type=int,
        default=16,
        help="Per-pixel difference (0-255) treated as compression noise. Scales every picture check (default: 16).",
    )
    p_diff.add_argument(
        "--max-strips",
        type=int,
        default=8,
        help="Maximum changed moment strips rendered in diff_strips.png (default: 8).",
    )
    p_diff.add_argument(
        "--exit-zero",
        action="store_true",
        help="Always exit 0 even when visual differences are detected.",
    )

    # 2. cutlint check
    p_check = sub.add_parser(
        "check",
        help="Run deterministic QA checks (black flashes, freezes, loudness, safe zones).",
        description=(
            "Inspect a video for opening/mid black flashes, frozen static holds, EBU R128 audio "
            "loudness & clipping, format/color issues, and platform safe-zone bleed."
        ),
    )
    p_check.add_argument("video", help="Path to the video file to audit.")
    p_check.add_argument(
        "--preset",
        default=None,
        help="Preset name (e.g. tiktok-9x16, uk-broadcast-1080p50) or path to a custom .yaml file.",
    )
    p_check.add_argument(
        "--out",
        default="./cutlint-qa",
        help="Output directory for QA artifacts (default: ./cutlint-qa).",
    )
    p_check.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Sample checks at this rate, keeping the opening and last frames (default: every frame).",
    )
    p_check.add_argument(
        "--strict",
        action="store_true",
        help="Treat warnings (e.g. safe-zone bleed, non-fatal loudness drift) as failures (exit 1).",
    )
    p_check.add_argument(
        "--no-audio-ok",
        action="store_true",
        help="Allow videos with no audio track without failing.",
    )

    p_check.add_argument(
        "--skip",
        type=_parse_skip,
        default=(),
        metavar="CHECKS",
        help=f"Comma-separated checks to turn off: {', '.join(CHECK_NAMES)}.",
    )

    # 3. cutlint compare
    p_cmp = sub.add_parser(
        "compare",
        help="Build a side-by-side strip comparing video keyframes against a reference PNG.",
        description=(
            "Extract key frames from a video and place them next to a target reference image "
            "so humans or AI reviewers can spot style, color, or layout drift instantly."
        ),
    )
    p_cmp.add_argument("video", help="Path to the rendered video file.")
    p_cmp.add_argument("--ref", required=True, help="Path to the target reference image (PNG/JPG/WebP).")
    p_cmp.add_argument(
        "--out",
        default="./cutlint-compare",
        help="Output directory for comparison artifacts (default: ./cutlint-compare).",
    )
    p_cmp.add_argument(
        "--frames",
        type=int,
        default=4,
        help="Number of key frames to extract from the video (1-6, default: 4).",
    )

    # 4. cutlint presets
    p_presets = sub.add_parser(
        "presets",
        help="List available platform/broadcast presets or render a preset safe-zone preview.",
    )
    p_presets_sub = p_presets.add_subparsers(dest="presets_action", metavar="<action>")

    p_presets_sub.add_parser("list", help="List all built-in and local ./presets YAML presets.")

    p_prev = p_presets_sub.add_parser(
        "preview",
        help="Render a clean PNG preview of a preset's safe zones and specs.",
    )
    p_prev.add_argument("name", help="Preset name or path to a custom .yaml file.")
    p_prev.add_argument(
        "--out",
        default=None,
        help="Output PNG path or directory (default: ./<preset-name>-preview.png).",
    )

    return parser


def _cmd_diff(args: argparse.Namespace) -> int:
    if args.fps is not None and (not math.isfinite(args.fps) or args.fps <= 0):
        raise ValueError("--fps must be a positive number.")
    if not (0.0 <= args.threshold <= 1.0):
        raise ValueError("--threshold must be between 0.0 and 1.0.")
    if not (0 <= args.noise_floor <= 255):
        raise ValueError("--noise-floor must be between 0 and 255.")
    if args.max_strips < 1:
        raise ValueError("--max-strips must be at least 1.")

    report = run_diff(
        args.old_video,
        args.new_video,
        args.out,
        fps=args.fps,
        threshold=args.threshold,
        noise_floor=args.noise_floor,
        max_strips=args.max_strips,
    )
    unit = "samples" if report.sampled else "frames"
    if report.has_changes:
        if report.changed_frames:
            print(
                f"[CHANGED] {report.changed_frames}/{report.frames_compared} {unit} changed "
                f"across {len(report.segments)} segment(s)."
            )
        else:
            print(f"[CHANGED] Picture matches in all {report.frames_compared} compared {unit}.")
        for reason in report.metadata_changes + report.audio.changes:
            print(f"  - {reason}")
        prefix = "s" if report.sampled else "f"
        for seg in report.segments[:6]:
            print(
                f"  - segment #{seg.segment_id}: {prefix}{seg.start_frame}..{prefix}{seg.end_frame} "
                f"(peak {prefix}{seg.peak_frame}, {seg.peak_changed_pct:.2f}% area, delta {seg.peak_max_diff}/255)"
            )
    else:
        label = "SAMPLES MATCH" if report.sampled else "IDENTICAL"
        print(f"[{label}] {report.frames_compared} {unit} matched within configured thresholds. "
              + ("Audio matched." if report.audio.status == "MATCH" else "Neither video has audio."))
    print(f"Artifacts saved to: {Path(args.out).resolve()}")
    if report.has_changes and not args.exit_zero:
        return 1
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    if args.fps is not None and (not math.isfinite(args.fps) or args.fps <= 0):
        raise ValueError("--fps must be a positive number.")
    preset = load_preset(args.preset) if args.preset else None
    report = run_check(
        args.video,
        args.out,
        preset=preset,
        strict=args.strict,
        no_audio_ok=args.no_audio_ok,
        fps=args.fps,
        skip=args.skip,
    )
    print(
        f"[{report.status}] {Path(report.video.path).name} "
        f"({report.fail_count} fail, {report.warn_count} warn, {report.pass_count} pass)"
    )
    print(f"Coverage: {report.frames_scanned}/{report.video.frame_count} source frames checked.")
    if report.skipped:
        print(f"Skipped by request: {', '.join(report.skipped)}.")
    if report.status == "FAIL" and not report.fail_count:
        print("Strict mode treats warnings as failures.")
    for f in report.findings:
        if f.severity in ("FAIL", "WARN"):
            # Legacy Windows pipes encode the plus-minus glyph as a lone 0xB1.
            message = f.message.replace("±", "+/-")
            print(f"  [{f.severity}] {f.code}: {message}")
    print(f"Artifacts saved to: {Path(args.out).resolve()}")
    return 1 if report.status == "FAIL" else 0


def _cmd_compare(args: argparse.Namespace) -> int:
    if not (1 <= args.frames <= 6):
        raise ValueError("--frames must be between 1 and 6.")
    report = run_compare(args.video, args.ref, args.out, count=args.frames)
    print(
        f"[COMPARE] {Path(report.video.path).name} vs {Path(report.ref_path).name} "
        f"(avg color match {report.avg_color_similarity_pct:.1f}%, "
        f"structure {report.avg_structure_similarity_pct:.1f}%)"
    )
    print(f"Artifacts saved to: {Path(args.out).resolve()}")
    return 0


def _cmd_presets(args: argparse.Namespace) -> int:
    if args.presets_action == "list":
        warnings: list[str] = []
        presets = list_presets(warnings)
        for warning in warnings:
            print(f"cutlint warning: {warning}", file=sys.stderr)
        if not presets:
            print("No presets found.")
            return 0
        print(f"{'PRESET':<24} {'ASPECT':<8} {'LUFS':<10} {'ZONES':<6} DESCRIPTION")
        print("-" * 88)
        for p in presets:
            ar = p.video.aspect_ratio or "-"
            lufs = f"{p.audio.target_lufs:.0f} LUFS"
            print(f"{p.name:<24} {ar:<8} {lufs:<10} {len(p.zones):<6} {p.description}")
        return 0

    if args.presets_action == "preview":
        preset = load_preset(args.name)
        if args.out:
            out_p = Path(args.out)
            if out_p.suffix.lower() != ".png":
                out_p.mkdir(parents=True, exist_ok=True)
                out_p = out_p / f"{preset.name}-preview.png"
            else:
                out_p.parent.mkdir(parents=True, exist_ok=True)
        else:
            out_p = Path(f"{preset.name}-preview.png")
        render_preset_preview(preset, out_p)
        print(f"[PREVIEW] Rendered preset '{preset.name}' to: {out_p.resolve()}")
        return 0

    print("Specify a presets subcommand: `cutlint presets list` or `cutlint presets preview <name>`.", file=sys.stderr)
    return 2


def main(argv: list[str] | None = None) -> int:
    _safe_console_encoding()
    parser = _build_parser()
    args = parser.parse_args(argv)

    if not args.command:
        parser.print_help()
        return 0

    try:
        if args.command == "diff":
            return _cmd_diff(args)
        if args.command == "check":
            return _cmd_check(args)
        if args.command == "compare":
            return _cmd_compare(args)
        if args.command == "presets":
            return _cmd_presets(args)
        parser.print_help()
        return 2
    except UnidentifiedImageError as exc:
        print(f"cutlint error: Reference file is not a supported image ({exc}).", file=sys.stderr)
        return 2
    except (FileNotFoundError, PresetError, FFmpegError, ValueError, OSError) as exc:
        print(f"cutlint error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("cutlint interrupted.", file=sys.stderr)
        return 130
