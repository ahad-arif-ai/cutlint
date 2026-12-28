"""Editorial renderer for `contact_sheet.png` (AI-vision-friendly overview grid)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from cutlint import __version__
from cutlint.ffmpeg import LoudnessResult, VideoInfo
from cutlint.presets import Preset
from cutlint.render.theme import (
    BG,
    BORDER,
    BORDER_SUBTLE,
    PILL_STYLES,
    SURFACE,
    SURFACE_ALT,
    TEXT,
    TEXT_MUTED,
    draw_footer,
    draw_header,
    draw_pill,
    draw_text_centered_y,
    load_font,
    measure_text,
    paste_rounded_frame,
)

_FINDING_SHORT_LABELS: dict[str, str] = {
    "OPENING_BLACK_FRAME": "OPENING BLACK FRAME",
    "BLACK_FLASH": "BLACK FLASH",
    "ENDING_BLACK": "BLACK ENDING",
    "BLANK_WHITE_FLASH": "WHITE FLASH",
    "FROZEN_HOLD": "FROZEN HOLD",
    "AUDIO_CLIPPING": "AUDIO CLIPPING",
    "TRUE_PEAK_EXCEEDED": "TRUE PEAK HIGH",
    "LOUDNESS_OUT_OF_RANGE": "LOUDNESS RANGE",
    "MISSING_AUDIO": "MISSING AUDIO",
    "SILENT_AUDIO": "SILENT AUDIO",
    "SAFE_ZONE_BLEED": "SAFE-ZONE BLEED",
    "VFR_DETECTED": "VFR TIMING",
    "ASPECT_RATIO_MISMATCH": "ASPECT MISMATCH",
    "RESOLUTION_MISMATCH": "RESOLUTION",
    "FPS_MISMATCH": "FPS MISMATCH",
    "FPS_TOO_LOW": "LOW FPS",
    "FPS_TOO_HIGH": "HIGH FPS",
    "PIXEL_FORMAT_WARNING": "PIXEL FORMAT",
    "COLOR_RANGE_MISMATCH": "COLOR RANGE",
}


def render_contact_sheet(
    *,
    output_path: Path,
    video: VideoInfo,
    preset: Preset | None,
    items: list[dict[str, Any]],
    frames_scanned: int,
    findings: list[Any] | None = None,
    status: str,
    fail_count: int,
    warn_count: int,
    loudness: LoudnessResult | None,
    skipped: tuple[str, ...] = (),
) -> None:
    """Render a crisp, generously spaced labeled contact sheet sized for humans & AI vision models."""
    pad_x = 28
    gap_x = 16
    gap_y = 16
    card_pad = 10
    caption_h = 34
    header_h = 84
    meta_bar_h = 40
    footer_h = 38

    issue_findings = [
        f for f in (findings or []) if getattr(f, "severity", "") in ("FAIL", "WARN")
    ]
    issue_findings.sort(key=lambda f: 0 if f.severity == "FAIL" else 1)
    issues_bar_h = 40 if issue_findings else 0
    issues_bar_gap = 12 if issue_findings else 0

    is_vertical = video.height > video.width
    cols = 5 if is_vertical else 3
    if items:
        cols = min(cols, len(items))
    cols = max(1, cols)
    rows = (len(items) + cols - 1) // cols if items else 1

    # Target crisp tile size so total image lands ~1500-1650px wide
    target_w = 276 if is_vertical else 470
    aspect = video.height / max(1, video.width)
    tile_w = target_w
    tile_h = max(120, int(round(tile_w * aspect)))

    card_w = tile_w + card_pad * 2
    card_h = tile_h + card_pad + caption_h
    canvas_w = max(920, pad_x * 2 + cols * card_w + (cols - 1) * gap_x)
    canvas_h = (
        header_h
        + 16
        + meta_bar_h
        + issues_bar_gap
        + issues_bar_h
        + 16
        + rows * card_h
        + (rows - 1) * gap_y
        + 24
        + footer_h
    )

    canvas = Image.new("RGB", (canvas_w, canvas_h), BG)
    draw = ImageDraw.Draw(canvas)

    pill_kind = {"PASS": "pass", "WARN": "warn", "FAIL": "fail"}.get(status, "neutral")
    if status == "PASS":
        pill_text = "ALL CHECKS PASSED" if frames_scanned == video.frame_count else "SAMPLED PASS"
        if skipped:
            pill_text = f"PASSED · {len(skipped)} SKIPPED"
    else:
        parts = []
        if fail_count:
            parts.append(f"{fail_count} FAIL")
        if warn_count:
            parts.append(f"{warn_count} WARN")
        pill_text = " · ".join(parts) or status
        if status == "FAIL" and not fail_count:
            pill_text = f"STRICT FAIL · {pill_text}"

    file_name = Path(video.path).name
    preset_lbl = preset.name if preset else "generic"
    subtitle = (
        f"{file_name}  |  preset: {preset_lbl}  |  "
        f"{video.width}x{video.height} ({video.aspect_label}) @ {video.fps} fps  |  {video.duration:.2f}s"
    )
    draw_header(
        draw,
        canvas_w,
        tag="CUTLINT CHECK",
        title="Timeline Contact Sheet",
        subtitle=subtitle,
        pill_text=pill_text,
        pill_kind=pill_kind,
        pad_x=pad_x,
    )

    # Compact technical telemetry strip
    bar_y = header_h + 16
    draw.rounded_rectangle(
        (pad_x, bar_y, canvas_w - pad_x, bar_y + meta_bar_h),
        radius=8,
        fill=SURFACE_ALT,
        outline=BORDER_SUBTLE,
        width=1,
    )
    audio_color = TEXT
    if loudness and loudness.integrated_lufs is not None:
        audio_txt = f"{loudness.integrated_lufs:.1f} LUFS"
        if loudness.true_peak_dbtp is not None:
            audio_txt += f" / {loudness.true_peak_dbtp:+.1f} dBTP"
            if loudness.true_peak_dbtp >= 0.0:
                audio_color = PILL_STYLES["fail"][2]
            elif preset and loudness.true_peak_dbtp > preset.audio.max_true_peak_dbtp:
                audio_color = PILL_STYLES["warn"][2]
    elif not video.has_audio:
        audio_txt = "NO AUDIO"
        audio_color = PILL_STYLES["warn"][2]
    elif "audio" in skipped:
        audio_txt = "NOT CHECKED"
    else:
        audio_txt = "SILENT / N/A"
        audio_color = PILL_STYLES["fail"][2]

    telemetry = [
        ("VIDEO", f"{video.codec} · {video.pix_fmt}", TEXT),
        ("RATE", f"{video.fps} fps" + (" (VFR)" if video.is_vfr else " CFR"), PILL_STYLES["warn"][2] if video.is_vfr else TEXT),
        ("AUDIO", audio_txt, audio_color),
        ("FRAMES", f"{frames_scanned}/{video.frame_count} checked", TEXT),
    ]
    chip_k_font = load_font(11, bold=True, mono=True)
    chip_v_font = load_font(12, mono=True)
    tx = pad_x + 16
    bar_cy = bar_y + meta_bar_h // 2
    for idx_t, (k, v, val_col) in enumerate(telemetry):
        kw = draw_text_centered_y(draw, tx, bar_cy, k, chip_k_font, TEXT_MUTED)
        tx += kw + 8
        vw = draw_text_centered_y(draw, tx, bar_cy, v, chip_v_font, val_col)
        tx += vw + 22
        if idx_t < len(telemetry) - 1:
            draw.line((tx - 11, bar_y + 10, tx - 11, bar_y + meta_bar_h - 10), fill=BORDER, width=1)

    # Optional compact one-line summary strip of failing/warning checks
    grid_y = bar_y + meta_bar_h + 16
    if issue_findings:
        ib_y = bar_y + meta_bar_h + issues_bar_gap
        draw.rounded_rectangle(
            (pad_x, ib_y, canvas_w - pad_x, ib_y + issues_bar_h),
            radius=8,
            fill=SURFACE,
            outline=BORDER_SUBTLE,
            width=1,
        )
        ib_cy = ib_y + issues_bar_h // 2
        ix = pad_x + 16
        lbl_w = draw_text_centered_y(draw, ix, ib_cy, "FLAGGED", chip_k_font, TEXT_MUTED)
        ix += lbl_w + 12

        issue_pill_font = load_font(11, bold=True, mono=True)
        max_x = canvas_w - pad_x - 16
        for idx_f, finding in enumerate(issue_findings):
            short = _FINDING_SHORT_LABELS.get(finding.code, finding.code.replace("_", " "))
            pill_lbl = f"{finding.severity}: {short}"
            p_kind = "fail" if finding.severity == "FAIL" else "warn"
            tw, _ = measure_text(draw, pill_lbl, issue_pill_font)
            need_w = tw + 18
            remaining = len(issue_findings) - idx_f
            # Reserve room for "+N MORE" badge if needed
            reserve = 82 if remaining > 1 else 0
            if ix + need_w + reserve > max_x:
                draw_pill(
                    draw,
                    ix,
                    ib_cy,
                    f"+{remaining} MORE",
                    "neutral",
                    font=issue_pill_font,
                    pad_x=8,
                    height=22,
                )
                break
            pw, _ = draw_pill(
                draw,
                ix,
                ib_cy,
                pill_lbl,
                p_kind,
                font=issue_pill_font,
                pad_x=9,
                height=22,
            )
            ix += pw + 8
        grid_y = ib_y + issues_bar_h + 16

    # Grid of frame cards
    ts_font = load_font(12, bold=True, mono=True)
    badge_font = load_font(10, bold=True, mono=True)

    for i, item in enumerate(items):
        r = i // cols
        c = i % cols
        cx = pad_x + c * (card_w + gap_x)
        cy = grid_y + r * (card_h + gap_y)

        badges: list[tuple[str, str]] = item.get("badges") or []
        has_fail = any(kind == "fail" for _, kind in badges)
        has_warn = any(kind == "warn" for _, kind in badges)
        card_border = (
            PILL_STYLES["fail"][1]
            if has_fail
            else (PILL_STYLES["warn"][1] if has_warn else BORDER)
        )

        draw.rounded_rectangle(
            (cx, cy, cx + card_w, cy + card_h),
            radius=8,
            fill=SURFACE,
            outline=card_border,
            width=1,
        )

        # Subtle top severity bar on flagged frames
        if has_fail or has_warn:
            draw.rectangle((cx + 1, cy + 1, cx + card_w - 1, cy + 4), fill=card_border)

        img = item["image"]
        if img.size != (tile_w, tile_h):
            img = img.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        paste_rounded_frame(canvas, img, cx + card_pad, cy + card_pad)

        # Caption row beneath image (zero overlap on video!)
        cap_cy = cy + card_pad + tile_h + caption_h // 2
        label = f"f{item['frame']:04d} · {item['timestamp_tc']}"
        draw_text_centered_y(draw, cx + card_pad, cap_cy, label, ts_font, TEXT)

        # Right-aligned issue pills (at most 2 so they never collide with timestamp)
        rx = cx + card_w - card_pad
        for b_text, b_kind in badges[:2]:
            bw, _ = draw_pill(
                draw,
                rx,
                cap_cy,
                b_text,
                b_kind,
                font=badge_font,
                pad_x=7,
                height=19,
                right_align=True,
            )
            rx -= bw + 5

    draw_footer(
        draw,
        canvas_w,
        canvas_h,
        f"cutlint v{__version__}  ·  deterministic QA contact sheet",
        f"{video.width}x{video.height}  ·  {preset_lbl}",
        pad_x=pad_x,
    )
    canvas.save(output_path, format="PNG", optimize=True)
