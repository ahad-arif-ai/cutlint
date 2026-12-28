"""Editorial renderers for `safe_zones.png` (QA audit) and `cutlint presets preview`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from cutlint import __version__
from cutlint.ffmpeg import VideoInfo
from cutlint.presets import Preset, ZoneSpec
from cutlint.render.theme import (
    BG,
    BORDER,
    BORDER_SUBTLE,
    PILL_STYLES,
    SURFACE,
    SURFACE_ALT,
    TEXT,
    TEXT_DIM,
    TEXT_MUTED,
    draw_dashed_rect,
    draw_footer,
    draw_header,
    draw_pill,
    draw_text_centered_y,
    hex_to_rgb,
    load_font,
    measure_text,
    paste_rounded_frame,
    truncate_text,
)


def _draw_diagonal_hatch(
    overlay_draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    color_rgba: tuple[int, int, int, int],
    spacing: int = 14,
) -> None:
    """Draw subtle 45-degree architectural hatch lines clipped strictly to `box`."""
    x1, y1, x2, y2 = box
    w = x2 - x1
    h = y2 - y1
    if w <= 2 or h <= 2:
        return
    # Line equations: y - y1 = (x - x1) - offset  -> start along top & left edges
    for d in range(-h, w, spacing):
        # Segment inside [0, w] x [0, h] for x - y = d
        pts: list[tuple[int, int]] = []
        # Intersect with x=0 -> y=-d
        if 0 <= -d <= h:
            pts.append((x1, y1 - d))
        # Intersect with y=0 -> x=d
        if 0 <= d <= w:
            pts.append((x1 + d, y1))
        # Intersect with x=w -> y=w-d
        if 0 <= w - d <= h:
            pts.append((x2, y1 + w - d))
        # Intersect with y=h -> x=h+d
        if 0 <= h + d <= w:
            pts.append((x1 + h + d, y2))
        if len(pts) >= 2:
            overlay_draw.line((pts[0], pts[-1]), fill=color_rgba, width=1)


def _fmt_coord(v: float) -> str:
    """Format normalized 0-1 coordinate cleanly (keeps 3rd decimal like 0.035, trims trailing zero)."""
    s = f"{v:.3f}"
    if s.endswith("0"):
        return f"{v:.2f}"
    return s


def _draw_micro_tag(
    overlay_draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    accent_rgb: tuple[int, int, int],
    max_width: int,
    right_align: bool = False,
    fallback_short: str | None = None,
) -> None:
    """Draw a high-contrast dark frosted tag pill on top of an overlay region without ugly ellipsis."""
    if max_width < 34:
        return
    font = load_font(10, bold=True, mono=True)
    chosen = text
    tw, _ = measure_text(overlay_draw, chosen, font)
    if tw + 12 > max_width and fallback_short:
        chosen = fallback_short
        tw, _ = measure_text(overlay_draw, chosen, font)
    if tw + 12 > max_width:
        font = load_font(9, bold=True, mono=True)
        tw, _ = measure_text(overlay_draw, chosen, font)
    if tw + 10 > max_width:
        chosen = truncate_text(overlay_draw, chosen, font, max_width - 10)
        if not chosen or chosen.endswith("...") and len(chosen) <= 5:
            return
        tw, _ = measure_text(overlay_draw, chosen, font)

    pad_x = 5 if (tw + 12 > max_width) else 6
    pw = tw + pad_x * 2
    ph = 18
    x1 = (x - pw) if right_align else x
    y1 = y
    x2 = x1 + pw
    y2 = y1 + ph
    overlay_draw.rounded_rectangle(
        (x1, y1, x2, y2),
        radius=4,
        fill=(13, 17, 23, 224),
        outline=(*accent_rgb, 235),
        width=1,
    )
    draw_text_centered_y(overlay_draw, x1 + pad_x, y1 + ph // 2, chosen, font, (240, 245, 250))


def compose_safe_zone_overlay(
    base_rgb: Image.Image,
    zones: list[ZoneSpec],
    bleed_zone_ids: set[str] | None = None,
) -> Image.Image:
    """Draw translucent safe-zone masks & dashed broadcast guides in clean layered passes."""
    bleed_ids = bleed_zone_ids or set()
    w, h = base_rgb.size
    composed = base_rgb.convert("RGBA")

    # Layer 1: Outer safe-guide veils (composited first so they NEVER dim or clip inner borders/tags)
    veil_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    vd = ImageDraw.Draw(veil_layer)
    for zone in zones:
        if zone.kind != "guide" or not zone.check_outside:
            continue
        x1, y1, x2, y2 = zone.to_pixel_box(w, h)
        is_bleed = zone.id in bleed_ids
        rgb = (242, 204, 96) if is_bleed else hex_to_rgb(zone.color, (210, 153, 34))
        veil = (*rgb, 74 if is_bleed else 42)
        if y1 > 0:
            vd.rectangle((0, 0, w, y1), fill=veil)
        if y2 < h:
            vd.rectangle((0, y2, w, h), fill=veil)
        if x1 > 0:
            vd.rectangle((0, y1, x1, y2), fill=veil)
        if x2 < w:
            vd.rectangle((x2, y1, w, y2), fill=veil)
    composed = Image.alpha_composite(composed, veil_layer)

    # Layer 2: Danger zone translucent fills + subtle diagonal hatches + crisp borders
    danger_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dd = ImageDraw.Draw(danger_layer)
    for zone in zones:
        if zone.kind != "danger":
            continue
        box = zone.to_pixel_box(w, h)
        is_bleed = zone.id in bleed_ids
        rgb = (242, 204, 96) if is_bleed else hex_to_rgb(zone.color, (248, 81, 73))
        dd.rectangle(box, fill=(*rgb, 88 if is_bleed else 54))
        _draw_diagonal_hatch(dd, box, (*rgb, 65 if is_bleed else 34), spacing=14)
        dd.rectangle(box, outline=(*rgb, 235 if is_bleed else 190), width=2 if is_bleed else 1)
    composed = Image.alpha_composite(composed, danger_layer)

    # Layer 3: Dashed guide rectangles (Action Safe, Title Safe, 4:5 Grid) — always crisp on top of veils
    guide_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gd = ImageDraw.Draw(guide_layer)
    for zone in zones:
        if zone.kind != "guide":
            continue
        box = zone.to_pixel_box(w, h)
        is_bleed = zone.id in bleed_ids
        rgb = (242, 204, 96) if is_bleed else hex_to_rgb(zone.color, (88, 166, 255))
        draw_dashed_rect(gd, box, (*rgb, 235), width=2 if is_bleed else 1, dash=9, gap=6)
    composed = Image.alpha_composite(composed, guide_layer)

    # Layer 4: All frosted micro-tag pills drawn LAST so nothing ever overlaps or clips them
    tag_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    td = ImageDraw.Draw(tag_layer)
    for zone in zones:
        if zone.kind != "danger":
            continue
        x1, y1, x2, y2 = zone.to_pixel_box(w, h)
        zw, zh = x2 - x1, y2 - y1
        if zh < 24 or zw < 40:
            continue
        is_bleed = zone.id in bleed_ids
        rgb = (242, 204, 96) if is_bleed else hex_to_rgb(zone.color, (248, 81, 73))
        tag_txt = f"{zone.short_label} · BLEED" if is_bleed else zone.short_label
        fallback = "BLEED" if is_bleed else zone.short_label.split()[0]
        _draw_micro_tag(
            td,
            x1 + 6,
            y1 + 6,
            tag_txt,
            rgb,
            max_width=zw - 10,
            fallback_short=fallback,
        )

    guide_index = 0
    for zone in zones:
        if zone.kind != "guide":
            continue
        x1, y1, x2, y2 = zone.to_pixel_box(w, h)
        zw = x2 - x1
        is_bleed = zone.id in bleed_ids
        rgb = (242, 204, 96) if is_bleed else hex_to_rgb(zone.color, (88, 166, 255))
        tag_txt = f"{zone.short_label} · BLEED" if is_bleed else zone.short_label
        if guide_index % 2 == 0:
            # First guide (e.g. Action Safe): top-left inside box
            _draw_micro_tag(td, x1 + 8, y1 + 6, tag_txt, rgb, max_width=zw // 2 - 12, right_align=False)
        else:
            # Second guide (e.g. Title Safe): top-right inside box so tags never collide
            _draw_micro_tag(td, x2 - 8, y1 + 6, tag_txt, rgb, max_width=zw // 2 - 12, right_align=True)
        guide_index += 1

    composed = Image.alpha_composite(composed, tag_layer)
    return composed.convert("RGB")


def render_safe_zones_sheet(
    *,
    output_path: Path,
    video: VideoInfo,
    preset: Preset,
    frames: list[dict[str, Any]],
    bleed_results: list[Any],
    frames_checked: int,
) -> None:
    """Render `safe_zones.png` showing 4 key frames with preset overlays + clean zone audit legend."""
    pad_x = 28
    gap = 16
    card_pad = 10
    caption_h = 34
    header_h = 84
    footer_h = 38

    is_vertical = video.height > video.width
    cols = min(4, max(1, len(frames))) if is_vertical else min(2, max(1, len(frames)))
    rows = (len(frames) + cols - 1) // cols if frames else 1

    tile_w = 328 if is_vertical else 660
    aspect = video.height / max(1, video.width)
    tile_h = max(160, int(round(tile_w * aspect)))

    card_w = tile_w + card_pad * 2
    card_h = tile_h + card_pad + caption_h
    canvas_w = max(1040, pad_x * 2 + cols * card_w + (cols - 1) * gap)

    # Legend table height
    legend_row_h = 32
    legend_h = 44 + len(preset.zones) * legend_row_h + 12

    canvas_h = (
        header_h
        + 20
        + rows * card_h
        + (rows - 1) * gap
        + 20
        + legend_h
        + 22
        + footer_h
    )

    canvas = Image.new("RGB", (canvas_w, canvas_h), BG)
    draw = ImageDraw.Draw(canvas)

    # Aggregate bleed status per zone
    bleed_by_zone: dict[str, list[Any]] = {}
    for br in bleed_results:
        if br.bleed_detected:
            bleed_by_zone.setdefault(br.zone_id, []).append(br)

    total_bleed_zones = len(bleed_by_zone)
    pill_text = (
        f"{total_bleed_zones} ZONE{'S' if total_bleed_zones != 1 else ''} BLEEDING"
        if total_bleed_zones
        else "NO BLEED DETECTED" if frames_checked else "VISUAL GUIDES"
    )
    pill_kind = "warn" if total_bleed_zones else "pass"

    subtitle = (
        f"{frames_checked}/{video.frame_count} frames checked  |  {Path(video.path).name}  |  preset: {preset.name} ({preset.title})  |  "
        f"{video.width}x{video.height} ({video.aspect_label})"
    )
    draw_header(
        draw,
        canvas_w,
        tag="SAFE ZONES",
        title="Platform & Broadcast Safe-Zone Audit",
        subtitle=subtitle,
        pill_text=pill_text,
        pill_kind=pill_kind,
        pad_x=pad_x,
    )

    y = header_h + 20
    ts_font = load_font(12, bold=True, mono=True)
    badge_font = load_font(10, bold=True, mono=True)

    for i, item in enumerate(frames):
        r = i // cols
        c = i % cols
        cx = pad_x + c * (card_w + gap)
        cy = y + r * (card_h + gap)
        bleed_ids: set[str] = item.get("bleed_zones") or set()

        card_border = PILL_STYLES["warn"][1] if bleed_ids else BORDER
        draw.rounded_rectangle(
            (cx, cy, cx + card_w, cy + card_h),
            radius=8,
            fill=SURFACE,
            outline=card_border,
            width=1,
        )

        img = item["image"]
        if img.size != (tile_w, tile_h):
            img = img.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        annotated = compose_safe_zone_overlay(img, preset.zones, bleed_zone_ids=bleed_ids)
        paste_rounded_frame(canvas, annotated, cx + card_pad, cy + card_pad)

        cap_cy = cy + card_pad + tile_h + caption_h // 2
        draw_text_centered_y(
            draw,
            cx + card_pad,
            cap_cy,
            f"f{item['frame']:04d} · {item['timestamp_tc']}",
            ts_font,
            TEXT,
        )
        if bleed_ids:
            draw_pill(
                draw,
                cx + card_w - card_pad,
                cap_cy,
                f"{len(bleed_ids)} BLEED",
                "warn",
                font=badge_font,
                pad_x=8,
                height=19,
                right_align=True,
            )
        else:
            draw_pill(
                draw,
                cx + card_w - card_pad,
                cap_cy,
                "CLEAR",
                "pass",
                font=badge_font,
                pad_x=8,
                height=19,
                right_align=True,
            )

    # Legend & zone audit table
    leg_y = y + rows * card_h + (rows - 1) * gap + 20
    draw.rounded_rectangle(
        (pad_x, leg_y, canvas_w - pad_x, leg_y + legend_h),
        radius=10,
        fill=SURFACE,
        outline=BORDER,
        width=1,
    )
    draw.rounded_rectangle(
        (pad_x + 1, leg_y + 1, canvas_w - pad_x - 1, leg_y + 36),
        radius=9,
        fill=SURFACE_ALT,
    )
    draw.line((pad_x + 1, leg_y + 36, canvas_w - pad_x - 1, leg_y + 36), fill=BORDER_SUBTLE, width=1)

    hdr_font = load_font(11, bold=True, mono=True)
    draw_text_centered_y(draw, pad_x + 16, leg_y + 18, "ZONE LEGEND & BLEED AUDIT", hdr_font, TEXT_MUTED)
    draw_text_centered_y(
        draw,
        canvas_w - pad_x - 16,
        leg_y + 18,
        "NORMALIZED COORDS (0.0-1.0)  ·  STATUS",
        hdr_font,
        TEXT_MUTED,
        right_align=True,
    )

    row_font = load_font(12, bold=True)
    coord_font = load_font(12, mono=True)
    ry = leg_y + 44
    for idx_z, zone in enumerate(preset.zones):
        rcy = ry + legend_row_h // 2
        if idx_z > 0:
            draw.line((pad_x + 16, ry, canvas_w - pad_x - 16, ry), fill=BORDER_SUBTLE, width=1)

        rgb = hex_to_rgb(zone.color)
        # Color swatch
        sw_box = (pad_x + 16, rcy - 6, pad_x + 28, rcy + 6)
        if zone.kind == "danger":
            draw.rounded_rectangle(sw_box, radius=3, fill=rgb)
        else:
            draw.rounded_rectangle(sw_box, radius=3, outline=rgb, width=2)

        kind_txt = "DANGER" if zone.kind == "danger" else ("SAFE GUIDE" if zone.check_outside else "GUIDE")
        draw_text_centered_y(draw, pad_x + 38, rcy, f"{zone.label}", row_font, TEXT)

        # Status pill on far right
        hits = bleed_by_zone.get(zone.id)
        if zone.kind == "guide" and not zone.check_outside:
            st_text, st_kind = "VISUAL GUIDE", "neutral"
        elif hits:
            peak = max(hits, key=lambda h: h.edge_ratio)
            st_text, st_kind = f"BLEED ({peak.edge_ratio*100:.1f}%)", "warn"
        else:
            st_text, st_kind = "CLEAR", "pass"

        pw, _ = draw_pill(
            draw,
            canvas_w - pad_x - 16,
            rcy,
            st_text,
            st_kind,
            font=badge_font,
            pad_x=9,
            height=20,
            right_align=True,
        )

        coord_txt = (
            f"[{kind_txt}]  x={_fmt_coord(zone.x)} y={_fmt_coord(zone.y)} "
            f"w={_fmt_coord(zone.w)} h={_fmt_coord(zone.h)}"
        )
        draw_text_centered_y(
            draw,
            canvas_w - pad_x - 16 - pw - 16,
            rcy,
            coord_txt,
            coord_font,
            TEXT_MUTED,
            right_align=True,
        )
        ry += legend_row_h

    draw_footer(
        draw,
        canvas_w,
        canvas_h,
        f"cutlint v{__version__}  ·  preset {preset.name}",
        "Hatched areas = UI / caption danger zones  ·  Dashed lines = safe guides",
        pad_x=pad_x,
    )
    canvas.save(output_path, format="PNG", optimize=True)


def render_preset_preview(preset: Preset, output_path: Path) -> None:
    """Render a crisp standalone preview PNG for `cutlint presets preview <name>`."""
    pad_x = 28
    header_h = 84
    footer_h = 38

    rec = preset.video.recommended_resolution or (1920, 1080)
    aspect = rec[1] / max(1, rec[0])
    is_vertical = rec[1] > rec[0]

    if is_vertical:
        mock_w = 420
        mock_h = int(round(mock_w * aspect))
        side_w = 500
    else:
        mock_w = 720
        mock_h = int(round(mock_w * aspect))
        side_w = 440

    gap = 24
    canvas_w = pad_x * 2 + mock_w + gap + side_w
    panel_h = max(mock_h, 300 + len(preset.zones) * 56)
    canvas_h = header_h + 24 + panel_h + 24 + footer_h

    canvas = Image.new("RGB", (canvas_w, canvas_h), BG)
    draw = ImageDraw.Draw(canvas)

    ar_lbl = preset.video.aspect_ratio or f"{rec[0]}x{rec[1]}"
    subtitle = f"{preset.description or preset.title}  |  {rec[0]}x{rec[1]} ({ar_lbl})"
    draw_header(
        draw,
        canvas_w,
        tag="PRESET PREVIEW",
        title=preset.title,
        subtitle=subtitle,
        pill_text=preset.name.upper(),
        pill_kind="info",
        pad_x=pad_x,
    )

    top_y = header_h + 24

    # Build a refined dark-slate studio mockup frame with subtle rule-of-thirds grid & center reticle
    mock = Image.new("RGB", (mock_w, mock_h), (20, 26, 35))
    md = ImageDraw.Draw(mock)
    # Subtle gradient-like horizontal banding for depth
    for yy in range(0, mock_h, 4):
        shade = int(18 + 10 * (yy / max(1, mock_h)))
        md.rectangle((0, yy, mock_w, yy + 4), fill=(shade, shade + 6, shade + 14))
    # Rule of thirds hairlines
    for frac in (1 / 3, 2 / 3):
        gx = int(round(mock_w * frac))
        gy = int(round(mock_h * frac))
        md.line((gx, 0, gx, mock_h), fill=(38, 48, 62), width=1)
        md.line((0, gy, mock_w, gy), fill=(38, 48, 62), width=1)
    # Subtle center crosshair
    cx, cy = mock_w // 2, mock_h // 2
    md.line((cx - 18, cy, cx + 18, cy), fill=(62, 76, 94), width=1)
    md.line((cx, cy - 18, cx, cy + 18), fill=(62, 76, 94), width=1)
    cf = load_font(12, mono=True)
    draw_text_centered_y(md, cx - 44, cy + 28, f"{rec[0]} x {rec[1]}", cf, (106, 122, 142))

    # Overlay the preset's zones
    mock_annotated = compose_safe_zone_overlay(mock, preset.zones)
    paste_rounded_frame(canvas, mock_annotated, pad_x, top_y, border_color=BORDER)

    # Right-hand specification panel
    sx = pad_x + mock_w + gap
    draw.rounded_rectangle(
        (sx, top_y, sx + side_w, top_y + panel_h),
        radius=10,
        fill=SURFACE,
        outline=BORDER,
        width=1,
    )

    sec_font = load_font(11, bold=True, mono=True)
    k_font = load_font(12, mono=True)
    v_font = load_font(12, bold=True, mono=True)
    z_title_font = load_font(13, bold=True)
    z_meta_font = load_font(11, mono=True)

    py = top_y + 18
    draw_text_centered_y(draw, sx + 18, py, "DELIVERY SPECIFICATIONS", sec_font, TEXT_MUTED)
    py += 18
    draw.line((sx + 18, py, sx + side_w - 18, py), fill=BORDER_SUBTLE, width=1)
    py += 18

    fps_str = (
        f"{preset.video.fps:g} fps exact CFR"
        if preset.video.fps is not None
        else f"{int(preset.video.min_fps or 24)}-{int(preset.video.max_fps or 60)} fps CFR"
    )
    specs = [
        ("Aspect Ratio", ar_lbl),
        ("Required size" if preset.video.require_resolution else "Suggested size", f"{rec[0]} x {rec[1]}"),
        ("Frame Rate", fps_str),
        ("Pixel Format", ", ".join(preset.video.pixel_formats)),
        ("Audio Loudness", f"{preset.audio.target_lufs:.1f} ± {preset.audio.lufs_tolerance:.1f} LUFS"),
        ("True Peak Max", f"{preset.audio.max_true_peak_dbtp:+.1f} dBTP"),
        ("Max Freeze Hold", f"{preset.qa.max_freeze_seconds:.1f}s"),
    ]
    for k, v in specs:
        draw_text_centered_y(draw, sx + 18, py, k, k_font, TEXT_MUTED)
        draw_text_centered_y(draw, sx + side_w - 18, py, v, v_font, TEXT, right_align=True)
        py += 26

    py += 12
    draw_text_centered_y(draw, sx + 18, py, f"SAFE & DANGER ZONES ({len(preset.zones)})", sec_font, TEXT_MUTED)
    py += 18
    draw.line((sx + 18, py, sx + side_w - 18, py), fill=BORDER_SUBTLE, width=1)
    py += 16

    for zone in preset.zones:
        rgb = hex_to_rgb(zone.color)
        # Compact zone card
        box_h = 46
        draw.rounded_rectangle(
            (sx + 16, py, sx + side_w - 16, py + box_h),
            radius=6,
            fill=SURFACE_ALT,
            outline=BORDER_SUBTLE,
            width=1,
        )
        # Left color bar
        draw.rectangle((sx + 16, py + 1, sx + 21, py + box_h - 1), fill=rgb)
        lbl = truncate_text(draw, zone.label, z_title_font, side_w - 130)
        draw_text_centered_y(draw, sx + 30, py + 15, lbl, z_title_font, TEXT)
        coords = (
            f"x:{_fmt_coord(zone.x)}  y:{_fmt_coord(zone.y)}  "
            f"w:{_fmt_coord(zone.w)}  h:{_fmt_coord(zone.h)}"
        )
        draw_text_centered_y(draw, sx + 30, py + 33, coords, z_meta_font, TEXT_MUTED)

        kind_pill = "DANGER" if zone.kind == "danger" else ("TITLE SAFE" if zone.check_outside else "GUIDE")
        draw_pill(
            draw,
            sx + side_w - 24,
            py + 23,
            kind_pill,
            "fail" if zone.kind == "danger" else "info",
            font=load_font(10, bold=True, mono=True),
            pad_x=7,
            height=19,
            right_align=True,
        )
        py += box_h + 10

    draw_footer(
        draw,
        canvas_w,
        canvas_h,
        f"cutlint v{__version__}  ·  presets/{preset.name}.yaml",
        "Coordinates normalized 0.0-1.0 from top-left",
        pad_x=pad_x,
    )
    canvas.save(output_path, format="PNG", optimize=True)
