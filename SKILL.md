---
name: cutlint
description: Run automated visual regression testing, frame-diff, and QA checks on code-generated videos (Motion Canvas, Remotion, Manim, Blender, After Effects) using the `cutlint` CLI.
---

# cutlint Agent QA Loop

Use `cutlint` whenever you generate, modify, or re-render a video file to help catch black opening frames, frozen holds, clipping audio, caption/UI bleed, or accidental visual regressions.

## Prerequisites

- `cutlint` installed (`pip install cutlint` or run via `uvx cutlint`)
- `ffmpeg` and `ffprobe` available on `PATH`

## Standard Automated QA Loop

### 1. Always run `cutlint check` after rendering a video

Pick the closest platform/broadcast preset (`cutlint presets list`):

```bash
cutlint check path/to/render.mp4 --preset tiktok-9x16 --out ./qa/
```

1. Check the exit code:
   - `0` = passed (`PASS` or non-fatal `WARN`)
   - `1` = failed (`FAIL`, or `WARN` when `--strict` is set)
   - `2` = bad arguments, missing file/preset, or FFmpeg error
2. Confirm `scan.coverage` is `full` and `skipped_checks` is empty for delivery. By default all source frames are checked. An explicit lower `--fps` can miss brief problems. Treat exit code 2 as an incomplete run.
3. Read `./qa/manifest.json` (or `./qa/summary.md`) for exact failing frame numbers, timestamps, LUFS/dBTP loudness metrics, and safe-zone bleed. Bleed is grouped per zone as `ranges` with a `worst_frame`.
4. Visually inspect `./qa/contact_sheet.png` and `./qa/safe_zones.png` using your image-reading tool to catch layout, typography, or framing issues that deterministic checks don't know about. `SAFE_ZONE_BLEED` is a hint for this review, not text recognition: it can flag a busy background and miss faint text.
5. Fix the video source code, re-render, and re-run `cutlint check`. Only use `--skip` (`format,black,freeze,audio,safe_zones`) when the user confirms that a flagged result is intentional.

### 2. Run `cutlint diff` after every edit to verify visual regressions

Keep the previous render as `prev.mp4` and diff against the new render:

```bash
cutlint diff prev.mp4 new.mp4 --out ./qa-diff/
```

1. Read `./qa-diff/diff_manifest.json` to see which timestamp ranges changed (`segments`, with `detected_by`) and whether the sound changed (`audio_status`, `audio.changes`).
2. Check `audio.changes` and `comparison.metadata_changes` even when there are no changed segments. Matching timelines use every frame. Different rates, different variable timelines or an explicit rate override may produce a shared sampling timeline. In that case `comparison.sampled` is `true` and a successful match reports `SAMPLES_MATCH`. Frame numbers are always source frames of the new video. Inspect the source around critical cuts.
3. Inspect `./qa-diff/diff_strips.png` (Before | After | Amplified Change Heatmap) to verify:
   - Your intended fix actually landed on the expected frames.
   - Unrelated scenes did not shift or regress.
   - Note: `diff` exits `1` when the picture, audio, or format differs and `0` when everything compared matches within tolerance (pass `--exit-zero` if running in a script that should not stop on expected edits). A match does not rule out edits to very small text or a different recording at the same loudness.

### 3. Run `cutlint compare` when matching a storyboard or style frame

```bash
cutlint compare render.mp4 --ref target_style.png --out ./qa-ref/
```

Inspect `./qa-ref/compare_strip.png` and `./qa-ref/compare_manifest.json` to verify color palette, framing, and typography match the reference.

## Quick Reference

| Goal | Command |
|---|---|
| List all presets | `cutlint presets list` |
| Render a preset safe-zone diagram | `cutlint presets preview uk-broadcast-1080p50 --out ./preview.png` |
| Full QA check (strict mode) | `cutlint check out.mp4 --preset youtube-16x9 --strict --out ./qa/` |
| Allow an intentional still or hold | `cutlint check out.mp4 --preset youtube-16x9 --skip freeze --out ./qa/` |
| Silent animation check | `cutlint check out.mp4 --preset youtube-16x9 --no-audio-ok --out ./qa/` |
| Picture and audio regression diff | `cutlint diff old.mp4 new.mp4 --out ./qa-diff/` |
| Reference style comparison | `cutlint compare out.mp4 --ref ref.png --out ./qa-ref/` |
