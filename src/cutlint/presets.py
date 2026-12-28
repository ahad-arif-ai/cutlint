"""YAML preset loader, validator, and discovery engine."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import yaml


class PresetError(ValueError):
    """Raised when a preset file cannot be found or has invalid schema."""


@dataclass(slots=True)
class ZoneSpec:
    id: str
    label: str
    short_label: str
    kind: str  # "danger" or "guide"
    x: float
    y: float
    w: float
    h: float
    color: str = "#F85149"
    check_outside: bool = False

    def to_pixel_box(self, img_w: int, img_h: int) -> tuple[int, int, int, int]:
        """Return (x1, y1, x2, y2) pixel coordinates clamped to image dimensions."""
        x1 = max(0, min(img_w, int(round(self.x * img_w))))
        y1 = max(0, min(img_h, int(round(self.y * img_h))))
        x2 = max(x1, min(img_w, int(round((self.x + self.w) * img_w))))
        y2 = max(y1, min(img_h, int(round((self.y + self.h) * img_h))))
        return (x1, y1, x2, y2)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class VideoSpec:
    aspect_ratio: str | None = None
    recommended_resolution: tuple[int, int] | None = None
    fps: float | None = None
    min_fps: float | None = None
    max_fps: float | None = None
    pixel_formats: list[str] = field(default_factory=lambda: ["yuv420p"])
    color_range: str | None = None
    require_resolution: bool = False

    def expected_aspect_float(self) -> float | None:
        if not self.aspect_ratio or ":" not in self.aspect_ratio:
            return None
        try:
            a, b = self.aspect_ratio.split(":", 1)
            return float(a) / float(b)
        except (ValueError, ZeroDivisionError):
            return None


@dataclass(slots=True)
class AudioSpec:
    required: bool = True
    target_lufs: float = -14.0
    lufs_tolerance: float = 3.0
    max_true_peak_dbtp: float = -1.0
    fail_on_deviation: bool = False


@dataclass(slots=True)
class QASpec:
    max_freeze_seconds: float = 3.0
    opening_black_frames: int = 4


@dataclass(slots=True)
class Preset:
    name: str
    title: str
    description: str
    version: int
    video: VideoSpec
    audio: AudioSpec
    qa: QASpec
    zones: list[ZoneSpec]
    source_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "version": self.version,
            "video": asdict(self.video),
            "audio": asdict(self.audio),
            "qa": asdict(self.qa),
            "zones": [z.to_dict() for z in self.zones],
            "source_path": self.source_path,
        }


def _validate_unit(name: str, value: Any, allow_zero: bool = True) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise PresetError(f"Zone field '{name}' must be a number between 0.0 and 1.0.") from exc
    if not math.isfinite(v) or v < 0.0 or v > 1.0 or (not allow_zero and v <= 0.0):
        raise PresetError(f"Zone field '{name}'={v} is out of valid range (0.0 to 1.0).")
    return v


def _number(value: Any, key: str) -> float:
    try:
        if isinstance(value, bool):
            raise ValueError
        result = float(value)
        if not math.isfinite(result):
            raise ValueError
        return result
    except (ValueError, TypeError, OverflowError) as exc:
        raise PresetError(f"'{key}' must be a finite number.") from exc


def _integer(value: Any, key: str, minimum: int = 1) -> int:
    result = _number(value, key)
    if not result.is_integer() or result < minimum:
        raise PresetError(f"'{key}' must be an integer >= {minimum}.")
    return int(result)


def _flag(section: dict, key: str, default: bool = False) -> bool:
    value = section.get(key, default)
    if not isinstance(value, bool):
        raise PresetError(f"'{key}' must be true or false.")
    return value


def parse_preset_dict(data: dict[str, Any], source_path: str | None = None) -> Preset:
    """Validate and construct a Preset from a parsed YAML dictionary."""
    if not isinstance(data, dict):
        raise PresetError("Preset YAML must be a mapping/dictionary at the top level.")

    name = str(data.get("name") or "").strip()
    if not name:
        raise PresetError("Preset YAML is missing required field 'name'.")
    if not isinstance(data.get("name"), str) or any(c in name for c in ("/", "\\", ":", "\x00")):
        raise PresetError("Preset name must be a plain name without a path.")

    title = str(data.get("title") or name)
    description = str(data.get("description") or "")
    version = _integer(data.get("version", 1), "version")
    for key in ("video", "audio", "qa"):
        if key in data and not isinstance(data[key], dict):
            raise PresetError(f"Preset section '{key}' must be a mapping.")
    if not isinstance(data.get("zones", []), list):
        raise PresetError("Preset 'zones' must be a list.")

    v_raw = data.get("video", {})
    rec = v_raw.get("recommended_resolution")
    rec_res = None
    if rec is not None:
        if not isinstance(rec, (list, tuple)) or len(rec) != 2:
            raise PresetError("recommended_resolution must be [width, height].")
        rec_res = (_integer(rec[0], "width"), _integer(rec[1], "height"))
    require_resolution = _flag(v_raw, "require_resolution")
    if require_resolution and rec_res is None:
        raise PresetError("require_resolution needs a recommended_resolution.")
    formats = v_raw.get("pixel_formats", ["yuv420p"])
    if not isinstance(formats, list) or not all(isinstance(fmt, str) for fmt in formats):
        raise PresetError("pixel_formats must be a list of format names.")

    def rate(key: str) -> float | None:
        if v_raw.get(key) is None:
            return None
        value = _number(v_raw[key], key)
        if value <= 0:
            raise PresetError(f"'{key}' must be positive.")
        return value

    video = VideoSpec(
        aspect_ratio=v_raw.get("aspect_ratio"),
        recommended_resolution=rec_res,
        require_resolution=require_resolution,
        fps=rate("fps"),
        min_fps=rate("min_fps"),
        max_fps=rate("max_fps"),
        pixel_formats=formats,
        color_range=v_raw.get("color_range"),
    )
    if video.aspect_ratio is not None:
        if not isinstance(video.aspect_ratio, str) or not re.fullmatch(r"[1-9]\d*:[1-9]\d*", video.aspect_ratio):
            raise PresetError("aspect_ratio must be a quoted ratio such as '16:9'.")
    if video.min_fps and video.max_fps and video.min_fps > video.max_fps:
        raise PresetError("min_fps cannot exceed max_fps.")

    a_raw = data.get("audio", {})
    audio = AudioSpec(
        required=_flag(a_raw, "required", True),
        fail_on_deviation=_flag(a_raw, "fail_on_deviation"),
        target_lufs=_number(a_raw.get("target_lufs", -14.0), "target_lufs"),
        lufs_tolerance=_number(a_raw.get("lufs_tolerance", 3.0), "lufs_tolerance"),
        max_true_peak_dbtp=_number(a_raw.get("max_true_peak_dbtp", -1.0), "max_true_peak_dbtp"),
    )
    if audio.lufs_tolerance < 0:
        raise PresetError("lufs_tolerance cannot be negative.")
    q_raw = data.get("qa", {})
    qa = QASpec(
        max_freeze_seconds=_number(q_raw.get("max_freeze_seconds", QASpec().max_freeze_seconds), "max_freeze_seconds"),
        opening_black_frames=_integer(q_raw.get("opening_black_frames", 4), "opening_black_frames", 0),
    )
    if qa.max_freeze_seconds <= 0:
        raise PresetError("max_freeze_seconds must be positive.")

    zones: list[ZoneSpec] = []
    for idx, z_raw in enumerate(data.get("zones") or []):
        if not isinstance(z_raw, dict):
            raise PresetError(f"Zone #{idx + 1} in preset '{name}' must be a mapping.")
        zid = str(z_raw.get("id") or f"zone_{idx + 1}")
        if any(z.id == zid for z in zones):
            raise PresetError(f"Duplicate zone id: {zid}")
        label = str(z_raw.get("label") or zid)
        short_label = str(z_raw.get("short_label") or label[:12].upper())
        kind = str(z_raw.get("kind") or "danger").lower()
        if kind not in ("danger", "guide"):
            raise PresetError(
                f"Zone '{zid}' in preset '{name}' has invalid kind '{kind}' (use 'danger' or 'guide')."
            )
        x = _validate_unit("x", z_raw.get("x", 0.0))
        y = _validate_unit("y", z_raw.get("y", 0.0))
        w = _validate_unit("w", z_raw.get("w", 0.0), allow_zero=False)
        h = _validate_unit("h", z_raw.get("h", 0.0), allow_zero=False)
        if x + w > 1 + 1e-9 or y + h > 1 + 1e-9:
            raise PresetError(
                f"Zone '{zid}' in preset '{name}' exceeds 1.0 bounds (x+w={x+w:.3f}, y+h={y+h:.3f})."
            )
        zones.append(
            ZoneSpec(
                id=zid,
                label=label,
                short_label=short_label,
                kind=kind,
                x=x,
                y=y,
                w=min(w, 1.0 - x),
                h=min(h, 1.0 - y),
                color=str(z_raw.get("color") or ("#F85149" if kind == "danger" else "#58A6FF")),
                check_outside=_flag(z_raw, "check_outside"),
            )
        )

    return Preset(
        name=name,
        title=title,
        description=description,
        version=version,
        video=video,
        audio=audio,
        qa=qa,
        zones=zones,
        source_path=source_path,
    )


def _is_unrelated_yaml(path: Path) -> bool:
    """True for valid YAML that is not a cutlint preset. Many projects keep a presets/ folder of their own."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (yaml.YAMLError, ValueError, OSError):
        return False  # Possibly a preset with a typo, so let the loader report the problem.
    return not (
        isinstance(data, dict) and "name" in data and any(key in data for key in ("video", "audio", "qa", "zones"))
    )


def _iter_preset_files(ignored: list[Path] | None = None) -> list[tuple[str, Path]]:
    """Discover built-in and local ./presets YAML files. Local overrides built-in by name."""
    found: dict[str, Path] = {}

    # 1. Bundled package presets (works when installed via pip/uvx wheel)
    try:
        pkg_presets = resources.files("cutlint") / "presets"
        if pkg_presets.is_dir():
            for entry in pkg_presets.iterdir():
                if entry.name.endswith((".yaml", ".yml")):
                    p = Path(str(entry))
                    if p.is_file():
                        found[p.stem.lower()] = p
    except Exception:
        pass

    # 2. Editable / source checkout repo-root presets/ folder
    repo_presets = Path(__file__).resolve().parents[2] / "presets"
    if repo_presets.is_dir():
        for p in sorted(repo_presets.iterdir()):
            if p.suffix.lower() in (".yaml", ".yml") and p.is_file():
                found[p.stem.lower()] = p

    # 3. Current working directory ./presets/ (allows user drop-in custom presets)
    cwd_presets = Path.cwd() / "presets"
    if cwd_presets.is_dir():
        for p in sorted(cwd_presets.iterdir()):
            if p.suffix.lower() in (".yaml", ".yml") and p.is_file():
                if _is_unrelated_yaml(p):
                    if ignored is not None:
                        ignored.append(p)
                    continue
                found[p.stem.lower()] = p

    return sorted(found.items(), key=lambda kv: kv[0])


def list_presets(warnings: list[str] | None = None) -> list[Preset]:
    """Return all usable presets sorted by name. Skipped files are described in `warnings`."""
    presets: list[Preset] = []
    notes = warnings if warnings is not None else []
    ignored: list[Path] = []
    for _, path in _iter_preset_files(ignored):
        try:
            presets.append(load_preset_file(path))
        except PresetError as exc:
            notes.append(f"Skipped {path.name}: {str(exc).splitlines()[0]}")
    notes.extend(f"Skipped {path.name}: not a cutlint preset." for path in ignored)
    return sorted(presets, key=lambda p: p.name)


def load_preset_file(path: str | Path) -> Preset:
    p = Path(path)
    if not p.is_file():
        raise PresetError(f"Preset file not found: {p}")
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    except (yaml.YAMLError, UnicodeDecodeError) as exc:
        raise PresetError(f"Failed to parse YAML in '{p}': {exc}") from exc
    return parse_preset_dict(raw, source_path=str(p.resolve()))


def load_preset(name_or_path: str) -> Preset:
    """Load a preset by short name (e.g. 'tiktok-9x16') or explicit YAML file path."""
    candidate = Path(name_or_path)
    if candidate.is_file():
        return load_preset_file(candidate)

    normalized = name_or_path.strip().lower()
    if normalized.endswith((".yaml", ".yml")):
        normalized = normalized.rsplit(".", 1)[0]

    discovered = dict(_iter_preset_files())
    if normalized in discovered:
        return load_preset_file(discovered[normalized])

    # Also match by `name:` field inside YAML
    for p in discovered.values():
        try:
            preset = load_preset_file(p)
        except PresetError:
            continue
        if preset.name.lower() == normalized:
            return preset

    available = ", ".join(sorted(discovered.keys())) or "(none found)"
    raise PresetError(
        f"Unknown preset '{name_or_path}'.\n"
        f"Available presets: {available}\n"
        "Run `cutlint presets list` to see details, or pass a path to a custom .yaml file."
    )
