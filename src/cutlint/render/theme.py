"""Editorial dark-slate theme, cross-platform fonts, and crisp UI drawing primitives."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw, ImageFont

# Editorial dark-slate palette (GitHub-dark / modern studio dev-tool aesthetic)
BG = (13, 17, 23)               # #0D1117 canvas
SURFACE = (22, 27, 34)          # #161B22 card surface
SURFACE_ALT = (28, 34, 43)      # #1C222B header / table bar
BORDER = (45, 53, 64)           # #2D3540 crisp card outline
BORDER_SUBTLE = (33, 40, 49)    # #212831 hairline divider
FRAME_BG = (8, 11, 15)          # #080B0F inset media well

TEXT = (232, 238, 244)          # #E8EEF4 primary text
TEXT_MUTED = (142, 152, 164)    # #8E98A4 secondary metadata
TEXT_DIM = (99, 110, 123)       # #636E7B subtle captions

ACCENT = (88, 166, 255)         # #58A6FF cool steel blue

# Semantic pill palettes: (fill_rgb, border_rgb, text_rgb)
PILL_STYLES: dict[str, tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]] = {
    "pass": ((17, 42, 27), (46, 160, 67), (126, 231, 135)),
    "warn": ((46, 34, 12), (210, 153, 34), (242, 204, 96)),
    "fail": ((51, 21, 23), (248, 81, 73), (255, 161, 152)),
    "info": ((18, 35, 58), (56, 139, 253), (165, 214, 255)),
    "neutral": ((33, 39, 48), (68, 76, 86), (186, 195, 205)),
}

_SANS_REGULAR_CANDIDATES = [
    # Windows
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    # macOS
    "/System/Library/Fonts/SFNS.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/Library/Fonts/Arial.ttf",
    # Linux
    "/usr/share/fonts/truetype/inter/Inter-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
]

_SANS_BOLD_CANDIDATES = [
    # Windows
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\segoeuisl.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    # macOS
    "/System/Library/Fonts/SFNS.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/Library/Fonts/Arial Bold.ttf",
    # Linux
    "/usr/share/fonts/truetype/inter/Inter-SemiBold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf",
]

_MONO_REGULAR_CANDIDATES = [
    # Windows
    r"C:\Windows\Fonts\consola.ttf",
    r"C:\Windows\Fonts\CascadiaMono.ttf",
    r"C:\Windows\Fonts\cour.ttf",
    # macOS
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/SFNSMono.ttf",
    # Linux
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
]

_MONO_BOLD_CANDIDATES = [
    # Windows
    r"C:\Windows\Fonts\consolab.ttf",
    r"C:\Windows\Fonts\consola.ttf",
    # macOS
    "/System/Library/Fonts/Menlo.ttc",
    # Linux
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
]


def _pick_font_path(candidates: Iterable[str]) -> str | None:
    for path in candidates:
        if Path(path).is_file():
            return path
    return None


@lru_cache(maxsize=64)
def load_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if mono:
        candidates = _MONO_BOLD_CANDIDATES if bold else _MONO_REGULAR_CANDIDATES
    else:
        candidates = _SANS_BOLD_CANDIDATES if bold else _SANS_REGULAR_CANDIDATES

    font_path = _pick_font_path(candidates)
    if font_path:
        try:
            return ImageFont.truetype(font_path, size=size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def hex_to_rgb(hex_color: str, fallback: tuple[int, int, int] = ACCENT) -> tuple[int, int, int]:
    s = hex_color.strip().lstrip("#")
    if len(s) == 6:
        try:
            return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
        except ValueError:
            return fallback
    return fallback


def measure_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])


def draw_text_centered_y(
    draw: ImageDraw.ImageDraw,
    x: int,
    center_y: int,
    text: str,
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int],
    right_align: bool = False,
) -> int:
    """Draw text vertically centered around center_y and return its width."""
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = (x - tw) if right_align else x
    ty = int(round(center_y - th / 2 - bbox[1]))
    draw.text((tx, ty), text, font=font, fill=fill)
    return int(tw)


def truncate_text(
    draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int
) -> str:
    if max_width <= 20:
        return ""
    w, _ = measure_text(draw, text, font)
    if w <= max_width:
        return text
    ell = "..."
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        tw, _ = measure_text(draw, text[:mid] + ell, font)
        if tw <= max_width:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo] + ell


def draw_pill(
    draw: ImageDraw.ImageDraw,
    x: int,
    center_y: int,
    text: str,
    kind: str = "neutral",
    *,
    font: ImageFont.ImageFont | None = None,
    pad_x: int = 10,
    height: int = 24,
    right_align: bool = False,
) -> tuple[int, int]:
    """Draw a rounded semantic status badge and return (width, height)."""
    f = font or load_font(12, bold=True, mono=True)
    fill_rgb, border_rgb, text_rgb = PILL_STYLES.get(kind, PILL_STYLES["neutral"])
    tw, _ = measure_text(draw, text, f)
    pw = tw + pad_x * 2
    x1 = (x - pw) if right_align else x
    y1 = int(round(center_y - height / 2))
    x2 = x1 + pw
    y2 = y1 + height
    draw.rounded_rectangle((x1, y1, x2, y2), radius=height // 2, fill=fill_rgb, outline=border_rgb, width=1)
    draw_text_centered_y(draw, x1 + pad_x, center_y, text, f, text_rgb)
    return pw, height


def draw_header(
    draw: ImageDraw.ImageDraw,
    width: int,
    *,
    tag: str,
    title: str,
    subtitle: str,
    pill_text: str,
    pill_kind: str,
    pad_x: int = 28,
) -> int:
    """Draw a clean editorial header bar and return its height in pixels."""
    header_h = 84
    draw.rectangle((0, 0, width, header_h), fill=SURFACE)
    # Subtle top 3px accent bar
    _, accent_border, _ = PILL_STYLES.get(pill_kind, PILL_STYLES["info"])
    draw.rectangle((0, 0, width, 3), fill=accent_border)
    # Bottom hairline
    draw.line((0, header_h - 1, width, header_h - 1), fill=BORDER, width=1)

    # Right status pill first so we know max width for title/subtitle
    pill_font = load_font(13, bold=True, mono=True)
    pill_w, _ = draw_pill(
        draw,
        width - pad_x,
        header_h // 2,
        pill_text,
        pill_kind,
        font=pill_font,
        pad_x=14,
        height=30,
        right_align=True,
    )

    max_left_w = width - pad_x * 2 - pill_w - 24

    # Top row: `cutlint` mono brand chip + Title
    brand_font = load_font(12, bold=True, mono=True)
    bw, _ = draw_pill(draw, pad_x, 30, tag, "info", font=brand_font, pad_x=9, height=22)

    title_font = load_font(20, bold=True)
    title_clean = truncate_text(draw, title, title_font, max_left_w - bw - 12)
    draw_text_centered_y(draw, pad_x + bw + 12, 30, title_clean, title_font, TEXT)

    # Bottom row: crisp monospace subtitle
    sub_font = load_font(13, mono=True)
    sub_clean = truncate_text(draw, subtitle, sub_font, max_left_w)
    draw_text_centered_y(draw, pad_x, 58, sub_clean, sub_font, TEXT_MUTED)

    return header_h


def draw_footer(
    draw: ImageDraw.ImageDraw,
    width: int,
    height: int,
    left_text: str,
    right_text: str,
    pad_x: int = 28,
) -> int:
    """Draw a subtle 38px footer bar at the bottom of the canvas."""
    footer_h = 38
    y0 = height - footer_h
    draw.rectangle((0, y0, width, height), fill=SURFACE)
    draw.line((0, y0, width, y0), fill=BORDER_SUBTLE, width=1)

    f = load_font(11, mono=True)
    cy = y0 + footer_h // 2
    available = width - 2 * pad_x - 20
    left_text = truncate_text(draw, left_text, f, max(0, available - measure_text(draw, right_text, f)[0]))
    right_text = truncate_text(draw, right_text, f, max(0, available - measure_text(draw, left_text, f)[0]))
    draw_text_centered_y(draw, pad_x, cy, left_text, f, TEXT_DIM)
    draw_text_centered_y(draw, width - pad_x, cy, right_text, f, TEXT_DIM, right_align=True)
    return footer_h


def draw_dashed_rect(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    color: tuple[int, int, int] | tuple[int, int, int, int],
    width: int = 2,
    dash: int = 8,
    gap: int = 6,
) -> None:
    """Draw a crisp architectural dashed rectangle."""
    x1, y1, x2, y2 = box
    step = dash + gap
    # Top and bottom edges
    x = x1
    while x < x2:
        nx = min(x + dash, x2)
        draw.line((x, y1, nx, y1), fill=color, width=width)
        draw.line((x, y2, nx, y2), fill=color, width=width)
        x += step
    # Left and right edges
    y = y1
    while y < y2:
        ny = min(y + dash, y2)
        draw.line((x1, y, x1, ny), fill=color, width=width)
        draw.line((x2, y, x2, ny), fill=color, width=width)
        y += step


def paste_rounded_frame(
    canvas: Image.Image,
    frame: Image.Image,
    x: int,
    y: int,
    border_color: tuple[int, int, int] = BORDER,
) -> None:
    """Paste a frame cleanly inside a 1px crisp hairline border."""
    draw = ImageDraw.Draw(canvas)
    w, h = frame.size
    draw.rectangle((x - 1, y - 1, x + w, y + h), fill=FRAME_BG, outline=border_color, width=1)
    canvas.paste(frame, (x, y))
