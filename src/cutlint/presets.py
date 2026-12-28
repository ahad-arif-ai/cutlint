"""YAML preset loader, validator, and discovery engine."""

from __future__ import annotations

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


@dataclass(slots=True)
class QASpec:
    max_freeze_seconds: float = 2.0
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
    except (TypeError, ValueError) as exc:
        raise PresetError(f"Zone field '{name}' must be a number between 0.0 and 1.0.") from exc
    if v < 0.0 or v > 1.0 or (not allow_zero and v <= 0.0):
        raise PresetError(f"Zone field '{name}'={v} is out of valid range (0.0 to 1.0).")
    return v


def parse_preset_dict(data: dict[str, Any], source_path: str | None = None) -> Preset:
    """Validate and construct a Preset from a parsed YAML dictionary."""
    if not isinstance(data, dict):
        raise PresetError("Preset YAML must be a mapping/dictionary at the top level.")

    name = str(data.get("name") or "").strip()
    if not name:
        raise PresetError("Preset YAML is missing required field 'name'.")

    title = str(data.get("title") or name)
    description = str(data.get("description") or "")
    version = int(data.get("version") or 1)

    v_raw = data.get("video") or {}
    rec_res_raw = v_raw.get("recommended_resolution")
    rec_res = None
    if isinstance(rec_res_raw, (list, tuple)) and len(rec_res_raw) == 2:
        rec_res = (int(rec_res_raw[0]), int(rec_res_raw[1]))

    video = VideoSpec(
        aspect_ratio=v_raw.get("aspect_ratio"),
        recommended_resolution=rec_res,
        fps=float(v_raw["fps"]) if v_raw.get("fps") is not None else None,
        min_fps=float(v_raw["min_fps"]) if v_raw.get("min_fps") is not None else None,
        max_fps=float(v_raw["max_fps"]) if v_raw.get("max_fps") is not None else None,
        pixel_formats=[str(x) for x in (v_raw.get("pixel_formats") or ["yuv420p"])],
        color_range=v_raw.get("color_range"),
    )

    a_raw = data.get("audio") or {}
    audio = AudioSpec(
        required=bool(a_raw.get("required", True)),
        target_lufs=float(a_raw.get("target_lufs", -14.0)),
        lufs_tolerance=float(a_raw.get("lufs_tolerance", 3.0)),
        max_true_peak_dbtp=float(a_raw.get("max_true_peak_dbtp", -1.0)),
    )

    q_raw = data.get("qa") or {}
    qa = QASpec(
        max_freeze_seconds=float(q_raw.get("max_freeze_seconds", 2.0)),
        opening_black_frames=int(q_raw.get("opening_black_frames", 4)),
    )

    zones: list[ZoneSpec] = []
    for idx, z_raw in enumerate(data.get("zones") or []):
        if not isinstance(z_raw, dict):
            raise PresetError(f"Zone #{idx + 1} in preset '{name}' must be a mapping.")
        zid = str(z_raw.get("id") or f"zone_{idx + 1}")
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
        if x + w > 1.005 or y + h > 1.005:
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
                check_outside=bool(z_raw.get("check_outside", False)),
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


def _iter_preset_files() -> list[tuple[str, Path]]:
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
                found[p.stem.lower()] = p

    return sorted(found.items(), key=lambda kv: kv[0])


def list_presets() -> list[Preset]:
    """Return all available presets sorted by name."""
    presets: list[Preset] = []
    for _, path in _iter_preset_files():
        presets.append(load_preset_file(path))
    return sorted(presets, key=lambda p: p.name)


def load_preset_file(path: str | Path) -> Preset:
    p = Path(path)
    if not p.is_file():
        raise PresetError(f"Preset file not found: {p}")
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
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
    for _, p in discovered.items():
        preset = load_preset_file(p)
        if preset.name.lower() == normalized:
            return preset

    available = ", ".join(sorted(discovered.keys())) or "(none found)"
    raise PresetError(
        f"Unknown preset '{name_or_path}'.\n"
        f"Available presets: {available}\n"
        "Run `cutlint presets list` to see details, or pass a path to a custom .yaml file."
    )
