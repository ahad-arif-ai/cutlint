"""Editorial renderer for `diff_strips.png` (Before | After | Amplified Change Heatmap)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from cutlint import __version__
from cutlint.ffmpeg import VideoInfo, format_timestamp
from cutlint.pixels import channel_diff
from cutlint.render.theme import (
    BG,
    BORDER,
    BORDER_SUBTLE,
    SURFACE,
    SURFACE_ALT,
    TEXT,
    TEXT_DIM,
    TEXT_MUTED,
    draw_footer,
    draw_header,
    draw_pill,
    draw_text_centered_y,
    load_font,
    paste_rounded_frame,
    truncate_text,
)


def _build_heatmap_luts(noise_floor: int) -> tuple[list[int], list[int], list[int], list[int]]:
    """Precompute smooth 256-entry RGB+Alpha LUTs for a refined editorial amber->coral->white heatmap."""
    r_lut: list[int] = []
    g_lut: list[int] = []
    b_lut: list[int] = []
    a_lut: list[int] = []

    # Color stops (t in 0..1): muted gold -> warm orange -> coral red -> hot ivory
    stops = [
        (0.00, (227, 179, 65)),
        (0.35, (240, 136, 62)),
        (0.72, (248, 81, 73)),
        (1.00, (255, 226, 214)),
    ]

    def _interp(t: float) -> tuple[int, int, int]:
        for i in range(len(stops) - 1):
            t0, c0 = stops[i]
            t1, c1 = stops[i + 1]
            if t <= t1:
                u = (t - t0) / max(1e-6, (t1 - t0))
                return (
                    int(round(c0[0] + (c1[0] - c0[0]) * u)),
                    int(round(c0[1] + (c1[1] - c0[1]) * u)),
                    int(round(c0[2] + (c1[2] - c0[2]) * u)),
                )
        return stops[-1][1]

    span = max(1, 140 - noise_floor)
    for v in range(256):
        if v <= noise_floor:
            r_lut.append(0)
            g_lut.append(0)
            b_lut.append(0)
            a_lut.append(0)
        else:
            # Amplify subtle changes cleanly (gamma curve so even delta=25 pops clearly)
            norm = min(1.0, (v - noise_floor) / span)
            amp = norm ** 0.65
            r, g, b = _interp(amp)
            alpha = int(round(120 + 135 * amp))
            r_lut.append(r)
            g_lut.append(g)
            b_lut.append(b)
            a_lut.append(min(255, alpha))
    return r_lut, g_lut, b_lut, a_lut


def make_amplified_heatmap(
    old_img: Image.Image, new_img: Image.Image, noise_floor: int = 16, *, changed: bool = True
) -> Image.Image:
    """Create a dimmed-context + amplified editorial change heatmap purely in Pillow.

    The diff engine decides `changed`. A matching frame is never highlighted, and a changed frame
    always is, so the heatmap cannot contradict the verdict.
    """
    # Dim and desaturate the "After" frame so changed hotspots have immediate spatial context
    bg_gray = new_img.convert("L").convert("RGB")
    bg_dim = ImageEnhance.Brightness(bg_gray).enhance(0.42).convert("RGBA")

    if not changed:
        return bg_dim.convert("RGB")

    # Compute blurred diff to suppress H.264 compression speckles
    blur_a = old_img.filter(ImageFilter.GaussianBlur(radius=1.0))
    blur_b = new_img.filter(ImageFilter.GaussianBlur(radius=1.0))
    diff_l = channel_diff(blur_a, blur_b)
    peak = diff_l.getextrema()[1]
    if peak <= noise_floor * 1.5:
        # A faint overall shift can sit below the per-pixel floor. Show it anyway.
        noise_floor = peak // 2

    # Slight dilation (MaxFilter(3)) so crisp 1px text shifts read clearly at thumbnail scale
    diff_vis = diff_l.filter(ImageFilter.MaxFilter(3))

    r_lut, g_lut, b_lut, a_lut = _build_heatmap_luts(noise_floor)
    r_ch = diff_vis.point(r_lut)
    g_ch = diff_vis.point(g_lut)
    b_ch = diff_vis.point(b_lut)
    a_ch = diff_vis.point(a_lut)
    heat_rgba = Image.merge("RGBA", (r_ch, g_ch, b_ch, a_ch))

    composed = Image.alpha_composite(bg_dim, heat_rgba).convert("RGB")

    # Draw a subtle hairline focus box around changed bounding box (padded by 6px)
    mask = diff_l.point(lambda p: 255 if p > noise_floor else 0)
    bbox = mask.getbbox()
    if bbox:
        pad = 6
        x1 = max(2, bbox[0] - pad)
        y1 = max(2, bbox[1] - pad)
        x2 = min(composed.width - 3, bbox[2] + pad)
        y2 = min(composed.height - 3, bbox[3] + pad)
        # Only draw focus box if it doesn't cover almost the entire frame
        area_frac = ((x2 - x1) * (y2 - y1)) / max(1, composed.width * composed.height)
        if area_frac < 0.85:
            d = ImageDraw.Draw(composed)
            d.rectangle((x1, y1, x2, y2), outline=(255, 161, 152), width=1)

    return composed


def render_diff_strips(
    *,
    output_path: Path,
    old_info: VideoInfo,
    new_info: VideoInfo,
    rows: list[dict[str, Any]],
    sample_fps: float,
    frames_compared: int,
    changed_frames: int,
    noise_floor: int,
    has_changes: bool,
    sampled: bool,
    change_reasons: list[str],
    audio_status: str,
    preview_pair: tuple[Image.Image | None, Image.Image | None, int, float] | None = None,
) -> None:
    """Render `diff_strips.png` showing changed moments as Before | After | Amplified Change Heatmap."""
    old_name = Path(old_info.path).name
    new_name = Path(new_info.path).name

    pad_x = 28
    col_gap = 14
    card_pad = 14
    card_header_h = 38
    row_gap = 18
    col_bar_h = 34
    footer_h = 38

    if rows:
        fw, fh = rows[0]["old_img"].size
    elif preview_pair and preview_pair[0] is not None:
        fw, fh = preview_pair[0].size
    else:
        fw, fh = 420, 236

    # Ensure comfortable minimum canvas width for clean headers & column titles
    min_panel_w = 320
    if fw < min_panel_w:
        scale = min_panel_w / fw
        fw = int(round(fw * scale))
        fh = int(round(fh * scale))

    card_inner_w = fw * 3 + col_gap * 2
    card_w = card_inner_w + card_pad * 2
    canvas_w = card_w + pad_x * 2

    header_h = 84
    top_gap = 18

    if rows:
        card_h = card_header_h + 12 + fh + 12
        body_h = col_bar_h + 12 + len(rows) * card_h + (len(rows) - 1) * row_gap
    else:
        card_h = card_header_h + 12 + fh + 12
        body_h = 62 + card_h

    canvas_h = header_h + top_gap + body_h + 24 + footer_h
    canvas = Image.new("RGB", (canvas_w, canvas_h), BG)
    draw = ImageDraw.Draw(canvas)

    unit = "samples" if sampled else "frames"
    if audio_status == "CHANGED" and not rows:
        pill_text = "AUDIO CHANGED"
    elif change_reasons:
        pill_text = "VIDEO CHANGED"
    elif has_changes:
        pill_text = f"{len(rows)} MOMENT{'S' if len(rows) != 1 else ''} CHANGED"
    else:
        pill_text = "SAMPLES MATCH" if sampled else "NO DIFF FOUND"
    pill_kind = "warn" if has_changes else "pass"

    coverage = f"{frames_compared} {unit} @ {sample_fps:g} fps ({changed_frames} changed)"
    detail = f"{old_name}  ->  {new_name}  |  {new_info.width}x{new_info.height}"
    if rows and change_reasons:
        detail = " / ".join(change_reasons)
    subtitle = f"{coverage}  |  {detail}"
    draw_header(
        draw,
        canvas_w,
        tag="CUTLINT DIFF",
        title="Visual Regression Strips",
        subtitle=subtitle,
        pill_text=pill_text,
        pill_kind=pill_kind,
        pad_x=pad_x,
    )

    y = header_h + top_gap

    index_label = "sample" if sampled else "frame"
    if not rows:
        # Matching overlap can still have a format or duration change.
        banner_h = 46
        draw.rounded_rectangle(
            (pad_x, y, canvas_w - pad_x, y + banner_h),
            radius=8,
            fill=(51, 39, 15) if has_changes else (17, 42, 27),
            outline=(210, 153, 34) if has_changes else (46, 160, 67),
            width=1,
        )
        msg_font = load_font(14, bold=True)
        draw_text_centered_y(
            draw,
            pad_x + 16,
            y + banner_h // 2,
            " / ".join(change_reasons) or (
                f"{frames_compared} {unit} matched within the configured thresholds."
                + (" Audio matched too." if audio_status == "MATCH" else " Neither video has audio.")
            ),
            msg_font,
            (255, 210, 105) if has_changes else (126, 231, 135),
        )
        y += banner_h + 16

        if preview_pair and preview_pair[0] is not None and preview_pair[1] is not None:
            old_p = preview_pair[0].resize((fw, fh), Image.Resampling.LANCZOS)
            new_p = preview_pair[1].resize((fw, fh), Image.Resampling.LANCZOS)
            heat_p = make_amplified_heatmap(old_p, new_p, noise_floor=noise_floor, changed=False)
            mid_f, mid_ts = preview_pair[2], preview_pair[3]

            draw.rounded_rectangle(
                (pad_x, y, pad_x + card_w, y + card_h),
                radius=10,
                fill=SURFACE,
                outline=BORDER,
                width=1,
            )
            mf = load_font(13, bold=True, mono=True)
            draw_text_centered_y(
                draw,
                pad_x + card_pad,
                y + card_header_h // 2,
                f"MIDPOINT SANITY CHECK  ·  {format_timestamp(mid_ts)}  ·  {index_label} {mid_f:04d}",
                mf,
                TEXT_MUTED,
            )
            draw_pill(
                draw,
                pad_x + card_w - card_pad,
                y + card_header_h // 2,
                "SHARED TIMELINE",
                "neutral",
                right_align=True,
            )
            img_y = y + card_header_h + 12
            for col_i, panel in enumerate((old_p, new_p, heat_p)):
                px = pad_x + card_pad + col_i * (fw + col_gap)
                paste_rounded_frame(canvas, panel, px, img_y)
    else:
        # Column header strip
        draw.rounded_rectangle(
            (pad_x, y, pad_x + card_w, y + col_bar_h),
            radius=8,
            fill=SURFACE_ALT,
            outline=BORDER_SUBTLE,
            width=1,
        )
        col_font = load_font(12, bold=True, mono=True)
        col_titles = [
            f"01  BEFORE  ({old_name})",
            f"02  AFTER   ({new_name})",
            "03  AMPLIFIED CHANGE HEATMAP",
        ]
        for col_i, label in enumerate(col_titles):
            cx = pad_x + card_pad + col_i * (fw + col_gap)
            lbl = truncate_text(draw, label, col_font, fw)
            draw_text_centered_y(draw, cx, y + col_bar_h // 2, lbl, col_font, TEXT_MUTED)
        y += col_bar_h + 12

        idx_font = load_font(13, bold=True, mono=True)
        meta_font = load_font(12, mono=True)

        for row_num, row in enumerate(rows, start=1):
            old_im = row["old_img"]
            new_im = row["new_img"]
            if old_im.size != (fw, fh):
                old_im = old_im.resize((fw, fh), Image.Resampling.LANCZOS)
            if new_im.size != (fw, fh):
                new_im = new_im.resize((fw, fh), Image.Resampling.LANCZOS)
            heat_im = make_amplified_heatmap(old_im, new_im, noise_floor=noise_floor)

            # Card background
            draw.rounded_rectangle(
                (pad_x, y, pad_x + card_w, y + card_h),
                radius=10,
                fill=SURFACE,
                outline=BORDER,
                width=1,
            )
            # Subtle header divider
            draw.line(
                (pad_x + 1, y + card_header_h - 1, pad_x + card_w - 1, y + card_header_h - 1),
                fill=BORDER_SUBTLE,
                width=1,
            )

            cy = y + card_header_h // 2
            lx = pad_x + card_pad
            pw, _ = draw_pill(draw, lx, cy, f"CHANGE #{row_num}", "fail" if row["changed_pct"] >= 5.0 else "warn")
            lx += pw + 12

            ts_txt = f"{row['timestamp_tc']}   {index_label} {row['frame']}"
            tw = draw_text_centered_y(draw, lx, cy, ts_txt, idx_font, TEXT)
            lx += tw + 14

            range_txt = f"segment {row['range_label']}"
            if sampled:
                range_txt = range_txt.replace("f", "s")
            draw_text_centered_y(draw, lx, cy, range_txt, meta_font, TEXT_MUTED)

            # Right side metrics
            metric_txt = f"{row['changed_pct']:.2f}% pixels changed  ·  peak delta {row['max_diff']}/255"
            draw_text_centered_y(
                draw,
                pad_x + card_w - card_pad,
                cy,
                metric_txt,
                meta_font,
                TEXT_MUTED,
                right_align=True,
            )

            img_y = y + card_header_h + 12
            for col_i, panel in enumerate((old_im, new_im, heat_im)):
                px = pad_x + card_pad + col_i * (fw + col_gap)
                paste_rounded_frame(canvas, panel, px, img_y)

            y += card_h + row_gap

    # Footer with subtle heatmap legend
    left_foot = f"cutlint v{__version__}  ·  noise floor {noise_floor}/255  ·  changes below the thresholds are not highlighted"
    right_foot = "Heatmap: dim = unchanged  |  gold -> coral -> white = change intensity"
    draw_footer(draw, canvas_w, canvas_h, left_foot, right_foot, pad_x=pad_x)

    canvas.save(output_path, format="PNG", optimize=True)
