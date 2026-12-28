"""Editorial renderer for `compare_strip.png` (Reference Image | Key Video Frames)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageOps

from cutlint import __version__
from cutlint.ffmpeg import VideoInfo
from cutlint.render.theme import (
    ACCENT,
    BG,
    BORDER,
    BORDER_SUBTLE,
    SURFACE,
    TEXT,
    TEXT_MUTED,
    draw_footer,
    draw_header,
    draw_pill,
    draw_text_centered_y,
    load_font,
    paste_rounded_frame,
    truncate_text,
)


def render_compare_strip(
    *,
    output_path: Path,
    video: VideoInfo,
    ref_path: Path,
    ref_img: Image.Image,
    frames: list[dict[str, Any]],
    avg_color_sim: float,
    avg_struct_sim: float,
) -> None:
    """Render a side-by-side comparison strip anchored by the target reference image."""
    pad_x = 28
    gap = 14
    card_pad = 10
    card_top_h = 30
    card_bot_h = 46
    header_h = 84
    footer_h = 38

    is_vertical = video.height > video.width
    tile_w = 430 if len(frames) == 1 else (260 if is_vertical else 310)
    aspect = video.height / max(1, video.width)
    tile_h = max(140, int(round(tile_w * aspect)))

    total_cards = 1 + len(frames)
    card_w = tile_w + card_pad * 2
    card_h = card_top_h + tile_h + card_bot_h
    divider_w = 24
    canvas_w = pad_x * 2 + total_cards * card_w + max(0, total_cards - 2) * gap + divider_w + gap
    canvas_h = header_h + 22 + card_h + 24 + footer_h

    canvas = Image.new("RGB", (canvas_w, canvas_h), BG)
    draw = ImageDraw.Draw(canvas)

    avg_overall = round(0.55 * avg_color_sim + 0.45 * avg_struct_sim, 1)
    pill_kind = "info"
    pill_text = f"SIMILARITY {avg_overall:.1f}% · REVIEW VISUALLY"

    subtitle = (
        f"ref: {ref_path.name} ({ref_img.width}x{ref_img.height})  vs  "
        f"{Path(video.path).name} ({video.width}x{video.height}, {video.duration:.2f}s)"
    )
    draw_header(
        draw,
        canvas_w,
        tag="CUTLINT COMPARE",
        title="Reference Style & Frame Comparison",
        subtitle=subtitle,
        pill_text=pill_text,
        pill_kind=pill_kind,
        pad_x=pad_x,
    )

    y = header_h + 22
    top_font = load_font(11, bold=True, mono=True)
    meta_font = load_font(11, mono=True)
    val_font = load_font(12, bold=True, mono=True)

    # 1. Reference Card (leftmost, subtly accented)
    rx = pad_x
    draw.rounded_rectangle(
        (rx, y, rx + card_w, y + card_h),
        radius=9,
        fill=SURFACE,
        outline=ACCENT,
        width=2,
    )
    draw_pill(
        draw,
        rx + card_pad,
        y + card_top_h // 2 + 1,
        "REFERENCE",
        "info",
        font=load_font(10, bold=True, mono=True),
        pad_x=8,
        height=19,
    )
    ref_dim = f"{ref_img.width}x{ref_img.height}"
    draw_text_centered_y(draw, rx + card_w - card_pad, y + card_top_h // 2 + 1, ref_dim, meta_font, TEXT_MUTED, right_align=True)

    # Letterbox/contain reference cleanly inside (tile_w, tile_h) so nothing is cropped
    ref_fitted = ImageOps.pad(ref_img, (tile_w, tile_h), method=Image.Resampling.LANCZOS, color=(10, 13, 18))
    paste_rounded_frame(canvas, ref_fitted, rx + card_pad, y + card_top_h, border_color=(56, 139, 253))

    ref_name_lbl = truncate_text(draw, ref_path.name, val_font, tile_w)
    draw_text_centered_y(draw, rx + card_pad, y + card_top_h + tile_h + 15, ref_name_lbl, val_font, TEXT)
    draw_text_centered_y(draw, rx + card_pad, y + card_top_h + tile_h + 33, "Target look & palette", meta_font, TEXT_MUTED)

    # Vertical divider between Reference and Video Keyframes
    div_x = rx + card_w + (gap + divider_w) // 2
    draw.line((div_x, y + 16, div_x, y + card_h - 16), fill=BORDER, width=1)

    # 2. Video Keyframe Cards
    fx = rx + card_w + gap + divider_w
    for idx_f, item in enumerate(frames):
        m = item["metric"]
        img = item["image"]
        if img.size != (tile_w, tile_h):
            img = img.resize((tile_w, tile_h), Image.Resampling.LANCZOS)

        draw.rounded_rectangle(
            (fx, y, fx + card_w, y + card_h),
            radius=9,
            fill=SURFACE,
            outline=BORDER,
            width=1,
        )
        draw_text_centered_y(
            draw,
            fx + card_pad,
            y + card_top_h // 2 + 1,
            f"FRAME {idx_f + 1}  ·  f{m.frame:04d}",
            top_font,
            TEXT,
        )
        draw_text_centered_y(
            draw,
            fx + card_w - card_pad,
            y + card_top_h // 2 + 1,
            m.timestamp_tc,
            meta_font,
            TEXT_MUTED,
            right_align=True,
        )

        paste_rounded_frame(canvas, img, fx + card_pad, y + card_top_h)

        # Similarity readouts
        by1 = y + card_top_h + tile_h + 15
        by2 = y + card_top_h + tile_h + 33
        draw_text_centered_y(
            draw,
            fx + card_pad,
            by1,
            f"Color {m.color_similarity_pct:.0f}%  ·  Struct {m.structure_similarity_pct:.0f}%",
            meta_font,
            TEXT_MUTED,
        )
        draw_pill(
            draw,
            fx + card_w - card_pad,
            by2 - 6,
            f"{m.overall_similarity_pct:.1f}%",
            "neutral",
            font=load_font(10, bold=True, mono=True),
            pad_x=7,
            height=18,
            right_align=True,
        )
        # Neutral steel-blue informational bar on bottom-left (no pass/fail green bias)
        bar_w = tile_w - 68
        bar_x = fx + card_pad
        bar_y = by2 - 3
        draw.rounded_rectangle((bar_x, bar_y, bar_x + bar_w, bar_y + 5), radius=2, fill=BORDER_SUBTLE)
        fill_w = max(3, int(round(bar_w * min(1.0, m.overall_similarity_pct / 100.0))))
        draw.rounded_rectangle((bar_x, bar_y, bar_x + fill_w, bar_y + 5), radius=2, fill=ACCENT)

        fx += card_w + gap

    draw_footer(
        draw,
        canvas_w,
        canvas_h,
        f"cutlint v{__version__}  ·  avg color {avg_color_sim:.1f}%  ·  avg structure {avg_struct_sim:.1f}%",
        "Review typography, framing and color",
        pad_x=pad_x,
    )
    canvas.save(output_path, format="PNG", optimize=True)
