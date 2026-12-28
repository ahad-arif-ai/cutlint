"""Audio comparison for `cutlint diff`: track presence, loudness and level over time."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from cutlint.ffmpeg import (
    LoudnessResult,
    VideoInfo,
    format_timestamp,
    measure_audio_loudness,
    measure_audio_windows,
)

WINDOW_SEC = 0.1
SILENCE_DBFS = -50.0      # Anything quieter is treated as silence.
LEVEL_TOLERANCE_DB = 6.0
LOUDNESS_TOLERANCE_LU = 1.0
MIN_RUN_WINDOWS = 3       # Ignore blips shorter than about 0.3 seconds.


@dataclass(slots=True)
class AudioSide:
    has_audio: bool
    silent: bool = True
    loudness: LoudnessResult | None = None
    levels: list[float] = field(default_factory=list, repr=False)

    def to_dict(self) -> dict:
        measured = self.loudness.to_dict() if self.loudness else {}
        return {"has_audio": self.has_audio, "silent": self.silent if self.has_audio else None, **measured}


@dataclass(slots=True)
class AudioDiff:
    status: str  # NO_AUDIO | MATCH | CHANGED
    old: AudioSide
    new: AudioSide
    changes: list[str]
    loudness_delta_lu: float | None = None
    level_ranges: list[dict] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return self.status == "CHANGED"

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "changes": self.changes,
            "loudness_delta_lu": self.loudness_delta_lu,
            "level_changed_ranges": self.level_ranges,
            "tolerances": {
                "loudness_lu": LOUDNESS_TOLERANCE_LU,
                "level_db": LEVEL_TOLERANCE_DB,
                "silence_dbfs": SILENCE_DBFS,
            },
            "old": self.old.to_dict(),
            "new": self.new.to_dict(),
        }


def _measure(path: str | Path, info: VideoInfo) -> AudioSide:
    if not info.has_audio:
        return AudioSide(has_audio=False)
    levels = [max(SILENCE_DBFS, v) for v in measure_audio_windows(path, WINDOW_SEC)]
    return AudioSide(
        has_audio=True,
        silent=all(v <= SILENCE_DBFS for v in levels),
        loudness=measure_audio_loudness(path),
        levels=levels,
    )


def _level_changes(old: list[float], new: list[float]) -> list[dict]:
    """Find sustained level changes, allowing one window of codec delay in either direction."""
    count = max(len(old), len(new))
    a = old + [SILENCE_DBFS] * (count - len(old))
    b = new + [SILENCE_DBFS] * (count - len(new))

    def outside(value: float, other: list[float], i: int) -> bool:
        near = other[max(0, i - 1):i + 2]
        return value < min(near) - LEVEL_TOLERANCE_DB or value > max(near) + LEVEL_TOLERANCE_DB

    ranges: list[dict] = []
    start: int | None = None
    for i in range(count + 1):
        differs = i < count and (outside(a[i], b, i) or outside(b[i], a, i))
        if differs and start is None:
            start = i
        elif not differs and start is not None:
            if i - start >= MIN_RUN_WINDOWS:
                begin, end = start * WINDOW_SEC, i * WINDOW_SEC
                before, after = max(a[start:i]), max(b[start:i])
                ranges.append({
                    "start_sec": round(begin, 2),
                    "end_sec": round(end, 2),
                    "start_tc": format_timestamp(begin),
                    "end_tc": format_timestamp(end),
                    "old_peak_level_dbfs": round(before, 1),
                    "new_peak_level_dbfs": round(after, 1),
                    "kind": "muted" if after <= SILENCE_DBFS else "added" if before <= SILENCE_DBFS else "level",
                })
            start = None
    return ranges


def compare_audio(old_path: str | Path, new_path: str | Path, old_info: VideoInfo, new_info: VideoInfo) -> AudioDiff:
    """Compare the first audio track of each video. This does not identify different sounds at equal levels."""
    with ThreadPoolExecutor(2) as pool:
        old, new = pool.map(_measure, (old_path, new_path), (old_info, new_info))
    if not old.has_audio and not new.has_audio:
        return AudioDiff("NO_AUDIO", old, new, [])
    if old.has_audio != new.has_audio:
        side = old if old.has_audio else new
        note = " (it was silent)" if side.silent and old.has_audio else " (it is silent)" if side.silent else ""
        change = "Audio track removed" if old.has_audio else "Audio track added"
        return AudioDiff("CHANGED", old, new, [change + note])
    if old.silent != new.silent:
        change = "Audio is now silent" if new.silent else "Audio was silent and now has sound"
        return AudioDiff("CHANGED", old, new, [change])

    changes: list[str] = []
    delta = None
    if not old.silent:
        before, after = old.loudness.integrated_lufs, new.loudness.integrated_lufs
        # EBU R128 reports -70 for clips that are too short or quiet to measure.
        if before is not None and after is not None and min(before, after) > -70.0:
            delta = round(after - before, 2)
            if abs(delta) >= LOUDNESS_TOLERANCE_LU:
                changes.append(f"Audio loudness {before:.1f} -> {after:.1f} LUFS ({delta:+.1f} LU)")
    if old_info.audio_channels != new_info.audio_channels:
        changes.append(f"Audio channels {old_info.audio_channels} -> {new_info.audio_channels}")
    ranges = _level_changes(old.levels, new.levels)
    if ranges:
        first = ranges[0]
        verb = {"muted": "Audio muted", "added": "Audio added", "level": "Audio level changed"}[first["kind"]]
        extra = f" and {len(ranges) - 1} more range(s)" if len(ranges) > 1 else ""
        changes.append(f"{verb} at {first['start_tc']}..{first['end_tc']}{extra}")
    return AudioDiff("CHANGED" if changes else "MATCH", old, new, changes, delta, ranges)
