# Contributing to cutlint

Thanks for helping make `cutlint` better! The fastest way to contribute is adding or refining a platform/broadcast preset — no Python code needed.

## Add a new preset in 10 minutes (zero Python)

Every preset is a plain YAML file in [`presets/`](presets/) using normalized `0.0` to `1.0` coordinates (where `0.0, 0.0` is the top-left corner of the frame and `1.0, 1.0` is the bottom-right).

### 1. Copy this template into `presets/<your-preset>.yaml`

```yaml
name: my-platform-9x16
title: "My Platform (9:16 Vertical)"
description: "Short one-line description of what this preset checks."
version: 1

video:
  aspect_ratio: "9:16"               # e.g. "9:16", "16:9", "1:1", "4:5"
  recommended_resolution: [1080, 1920]
  require_resolution: false          # true makes a size mismatch fail
  fps: null                          # Exact CFR fps (e.g. 50.0 for broadcast) or null
  min_fps: 24
  max_fps: 60
  pixel_formats: ["yuv420p"]
  color_range: null                  # Optional: "tv" (limited broadcast) or "pc"

audio:
  required: true
  fail_on_deviation: false           # true fails any loudness or peak violation
  target_lufs: -14.0
  lufs_tolerance: 3.0
  max_true_peak_dbtp: -1.0

qa:
  max_freeze_seconds: 1.5
  opening_black_frames: 4

# Zones use normalized 0.0-1.0 coordinates from top-left
# kind: "danger" -> UI/captions cover this box (warns if text/graphics bleed inside)
# kind: "guide"  -> safe-area guide box (set check_outside: true to warn on outer bleed)
zones:
  - id: top_bar
    label: "Top Header Bar"
    short_label: "TOP BAR"
    kind: danger
    x: 0.00
    y: 0.00
    w: 1.00
    h: 0.10
    color: "#F85149"

  - id: bottom_ui
    label: "Bottom Captions & Controls"
    short_label: "CAPTIONS"
    kind: danger
    x: 0.00
    y: 0.80
    w: 1.00
    h: 0.20
    color: "#F0883E"
```

### 2. Preview your preset visually

Run `cutlint presets preview` to inspect your zones before opening a pull request:

```bash
cutlint presets preview presets/my-platform-9x16.yaml --out ./preview.png
```

Check that:
- `x + w <= 1.0` and `y + h <= 1.0`
- Labels are crisp and don't overlap
- Coordinates match the real platform UI or published broadcast spec (link your source in the PR description!)

### 3. Run the test suite

```bash
pip install -e ".[dev]"
pytest
```

All tests generate tiny synthetic MP4 files on the fly using FFmpeg. Please do **not** commit binary `.mp4` / `.mov` files to Git.
