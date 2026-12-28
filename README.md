# cutlint

**Visual regression testing, frame-diff, and QA checks for code-generated video.**

Built for anyone shipping video from Motion Canvas, Remotion, Manim, Blender, or After Effects who is tired of scrubbing MP4s by eye only to miss a shifted headline, a black opening frame, clipped audio, a 2-second dead freeze, or captions hidden behind TikTok buttons.

![cutlint visual regression diff demo](docs/images/diff-demo.png)

### Run it in one command

```bash
# Once published to PyPI:
uvx cutlint diff v1.mp4 v2.mp4 --out ./qa-diff/

# Or run straight from GitHub right now:
uvx --from git+https://github.com/ahad-arif-ai/cutlint cutlint diff v1.mp4 v2.mp4 --out ./qa-diff/
```

*(Requires Python 3.11+ and `ffmpeg`/`ffprobe` on your PATH. Zero OpenCV, NumPy, or PyTorch bloat — just `Pillow` and `PyYAML`.)*

---

## Three commands, zero guesswork

### 1. See only what actually changed (`cutlint diff`)
Compares two renders frame-by-frame while ignoring H.264 re-encode noise and minor VFR/FPS timing jitter. Outputs `diff_manifest.json`, `summary.md`, and `diff_strips.png` showing **only** the moments that changed as side-by-side triplets: **Before | After | Amplified Change Heatmap**.

```bash
cutlint diff v1.mp4 v2.mp4 --out ./qa-diff/
```

### 2. Catch render bugs before you ship (`cutlint check`)
Runs fast, deterministic checks on a rendered video:
- **Opening & mid-video black flashes** (especially frames 0–3 that break thumbnails and autoplay)
- **Dead static holds** (catches accidental PowerPoint-style freezes)
- **Audio loudness & clipping** (EBU R128 LUFS, true-peak dBTP ceiling, silent or missing audio)
- **Safe-zone content bleed** (flags high-contrast text/UI bleeding behind platform icons or outside EBU R95 broadcast title safe)
- **Format & frame rate** (VFR drift, wrong aspect ratio, non-web pixel formats)

Outputs `manifest.json`, `summary.md`, `contact_sheet.png`, and `safe_zones.png`:

```bash
cutlint check render.mp4 --preset tiktok-9x16 --out ./qa/
```

![cutlint TikTok safe-zone audit demo](docs/images/safe-zones-demo.png)

### 3. Check style drift against a reference frame (`cutlint compare`)
Pulls key frames from your video and puts them right beside your target PNG so you (or a fresh AI reviewer) can spot color, framing, or typography drift in two seconds.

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
- `tiktok-9x16` — TikTok vertical UI masks + `-14 LUFS`
- `instagram-reels-9x16` — Reels UI masks + 4:5 feed crop guide + `-14 LUFS`
- `youtube-shorts-9x16` — Shorts UI masks + `-14 LUFS`
- `youtube-16x9` — Widescreen controls/CC & info card zones + `-14 LUFS`
- `uk-broadcast-1080p50` — 1080p50 CFR, EBU R128 `-23 LUFS` / `-1.0 dBTP`, EBU R95 action & title safe
- `us-broadcast-1080p30` — 1080p29.97 CFR, ATSC A/85 (CALM Act) `-24 LUFS` / `-2.0 dBTP`, SMPTE ST 2046-1 action & title safe

Want to add LinkedIn, X, or your studio's broadcast spec? Drop a 30-line YAML file in [`presets/`](presets/) — zero Python edits required. PRs that touch `presets/*.yaml` automatically validate and render a preview PNG. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Exit codes

| Code | Meaning |
|---|---|
| `0` | Passed checks (or videos matched in `diff`) |
| `1` | QA failure (`FAIL`, or `WARN` with `--strict`) or visual diff found in `diff` |
| `2` | Invalid arguments, missing file/preset, or FFmpeg error |

## Using with coding agents

Drop [SKILL.md](SKILL.md) into your project or agent skills folder to teach Claude Code, Codex, or Antigravity how to run `cutlint` automatically after every render.

## License

MIT — see [LICENSE](LICENSE).
