# cutlint

**Visual regression testing, frame-diff, and QA checks for code-generated video.**

Built for anyone shipping video from Motion Canvas, Remotion, Manim, Blender, or After Effects who is tired of scrubbing MP4s by eye only to miss a shifted headline, a black opening frame, clipped audio, a 2-second dead freeze, or captions hidden behind TikTok buttons.

![cutlint visual regression diff demo](docs/images/diff-demo.png)

### Run it in one command

```bash
# Latest release from PyPI:
uvx cutlint diff v1.mp4 v2.mp4 --out ./qa-diff/

# Or the current code straight from GitHub:
uvx --from git+https://github.com/ahad-arif-ai/cutlint cutlint diff v1.mp4 v2.mp4 --out ./qa-diff/
```

*(Requires Python 3.11+ and `ffmpeg`/`ffprobe` on your PATH. Zero OpenCV, NumPy, or PyTorch bloat — just `Pillow` and `PyYAML`.)*

---

## Three commands, zero guesswork

### 1. See only what actually changed (`cutlint diff`)
Cutlint compares every frame on matching timelines, plus the audio, while ignoring normal re-encoding noise. It groups changes by time and writes `diff_manifest.json`, `summary.md`, and `diff_strips.png` with a before frame, an after frame, and an amplified heatmap. It reports the following changes.

- **Changed areas** in brightness or in any single colour channel, so blue turning navy or purple is caught
- **Overall colour or exposure shifts**, even faint ones across the whole frame
- **Small crisp edits** such as `$49` becoming `$46`, regardless of `--threshold`
- **Audio** that is added, removed, muted for part of the video, or about 1 LU louder or quieter
- **Resolution, duration, and frame count**

```bash
cutlint diff v1.mp4 v2.mp4 --out ./qa-diff/
```

For different frame rates or mismatched variable timelines, Cutlint aligns the videos at the lower average frame rate. Use `--fps` to choose a common rate. A sampled comparison can miss a brief change. Frame numbers in the reports are always real source frames of the new video, taken from the nearest frame to each sample. The manifest sets `comparison.sampled` when a sampled timeline was used. Sampled matches report `SAMPLES_MATCH` and full matches report `IDENTICAL`. Both exit 0. Scripts can use `has_changes` for either mode, or `visual_status` and `audio_status` to tell the two apart.

**Limits:** "Identical" means nothing exceeded the thresholds, not that the files match bit for bit. In our tests on 1080p clips, a one-digit edit was caught at a font size of 40 px and missed at 32 px. A small edit must also stay on screen for at least three frames. The audio check compares loudness over time, so it cannot tell two different recordings with the same loudness pattern apart. One frame inserted early shifts everything after it, and Cutlint reports all of those moving frames as changed.

### 2. Catch render bugs before you ship (`cutlint check`)
By default Cutlint checks every decoded frame, including long clips and high frame rates. Frame numbers are zero-based and times follow presentation timestamps. It uses the displayed orientation for rotated videos. Cutlint checks the following issues.

- **Abrupt black frames** at the start, middle, or end. Smooth fades and thin white text on black are not flagged
- **Dead static holds** (4 seconds or longer in the 16:9 presets, 2 in the vertical ones, 3 with no preset)
- **Audio loudness & clipping** (EBU R128 LUFS, true-peak dBTP ceiling, silent or missing audio)
- **Safe-zone content bleed** (flags busy areas and small caption-like clusters behind platform icons or outside EBU R95 title safe)
- **Format & frame rate** (VFR drift, wrong aspect ratio, non-web pixel formats)

For a quicker review, `--fps 5` samples the visual checks while retaining the opening window and last frame. The full decode is still validated. Reports show how many source frames were inspected. `--strict` makes warnings fail without changing coverage. Safe-zone warnings are a prompt for visual review, not text recognition. A detailed background can trigger one, and faint or tiny text can be missed, so look at `safe_zones.png`. Platform overlays also change with caption length.

Turn off checks that don't apply with `--skip`, using any of `format`, `black`, `freeze`, `audio`, and `safe_zones`:

```bash
cutlint check render.mp4 --preset youtube-16x9 --skip freeze,safe_zones
```

Outputs `manifest.json`, `summary.md`, `contact_sheet.png`, and `safe_zones.png`:

```bash
cutlint check render.mp4 --preset tiktok-9x16 --out ./qa/
```

Clips trimmed with FFmpeg's `-c copy` are accepted. If a file is truncated or fails to decode, Cutlint exits 2. Each run first removes that command's own earlier report files from the `--out` folder and leaves everything else there alone.

![cutlint TikTok safe-zone audit demo](docs/images/safe-zones-demo.png)

### 3. Check style drift against a reference frame (`cutlint compare`)
Places up to four evenly spaced interior frames beside a reference image by default. Use `--frames 1` through `--frames 6` to set the count. Scores summarize color distribution and blurred full-frame similarity. Review the images for typography and small details.

```bash
cutlint compare render.mp4 --ref storyboard.png --out ./qa-ref/
```

---

## Built-in presets (and 10-minute YAML contributions)

```bash
cutlint presets list
cutlint presets preview uk-broadcast-1080p50 --out ./uk-preview.png
```

![cutlint UK broadcast preset preview](docs/images/preset-broadcast-demo.png)

Six starter presets ship out of the box:
- `tiktok-9x16` — cautious TikTok In-Feed UI masks (top 12.5%, bottom 34%) + `-14 LUFS`
- `instagram-reels-9x16` — Reels UI masks + 4:5 feed crop guide + `-14 LUFS`
- `youtube-shorts-9x16` — Shorts UI masks + `-14 LUFS`
- `youtube-16x9` — Widescreen controls/CC & info card zones + `-14 LUFS`
- `uk-broadcast-1080p50` — a 1080p50 preflight guide: EBU R128 `-23 LUFS` / `-1.0 dBTP`, EBU R95 action & title safe
- `us-broadcast-1080p30` — 1080p29.97 CFR, ATSC A/85 (CALM Act) `-24 LUFS` / `-2.0 dBTP`, SMPTE ST 2046-1 action & title safe

Both broadcast presets require 1920×1080 at the specified constant rate and fail for out-of-tolerance loudness or peak levels. The UK graphics guide uses the 5% margins in [EBU R95, page 4](https://tech.ebu.ch/docs/r/r095.pdf#page=4). These checks cover selected requirements only. In particular, the UK preset does not check compliance with DPP AS-11 HD delivery (1080i/25). Verify the rest against your broadcaster’s specification.

Want to add LinkedIn, X, or your studio's broadcast spec? Drop a 30-line YAML file in [`presets/`](presets/) — zero Python edits required. PRs that touch `presets/*.yaml` automatically validate and render a preview PNG. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Exit codes

| Code | Meaning |
|---|---|
| `0` | Passed checks (or picture and audio matched in `diff`) |
| `1` | QA failure (`FAIL`, or `WARN` with `--strict`) or a picture, audio, or format change found in `diff` |
| `2` | Invalid arguments, missing file/preset, or FFmpeg error |

## Using with coding agents

Drop [SKILL.md](SKILL.md) into your project or agent skills folder to teach Claude Code, Codex, or Antigravity how to run `cutlint` automatically after every render.

## License

MIT — see [LICENSE](LICENSE).
