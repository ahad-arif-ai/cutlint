"""Tests for reference comparison (`cutlint compare`) and end-to-end CLI execution."""

import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

from cutlint.compare import run_compare


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        # A parent started with -X utf8 does not pass that flag to child Python.
        [sys.executable, "-X", "utf8", "-m", "cutlint", *args],
        capture_output=True,
        encoding="utf-8",
    )


def test_compare_engine(synthetic_videos: dict[str, Path], tmp_path: Path) -> None:
    out_dir = tmp_path / "qa-ref"
    report = run_compare(synthetic_videos["clean_16x9"], synthetic_videos["ref_png"], out_dir)

    assert len(report.frames) == 4
    assert report.avg_color_similarity_pct >= 80.0
    assert (out_dir / "compare_strip.png").is_file()
    assert (out_dir / "compare_manifest.json").is_file()
    assert (out_dir / "summary.md").is_file()

    with Image.open(out_dir / "compare_strip.png") as im:
        assert im.width >= 1000


def test_cli_end_to_end_exit_codes_and_windows_paths(
    synthetic_videos: dict[str, Path], tmp_path: Path
) -> None:
    # 1. presets list -> exit 0
    r_list = _run_cli("presets", "list")
    assert r_list.returncode == 0
    assert "tiktok-9x16" in r_list.stdout
    assert "uk-broadcast-1080p50" in r_list.stdout

    # 2. presets preview -> exit 0
    preview_out = tmp_path / "nested dir" / "uk-preview.png"
    r_prev = _run_cli("presets", "preview", "uk-broadcast-1080p50", "--out", str(preview_out))
    assert r_prev.returncode == 0, r_prev.stderr
    assert preview_out.is_file()

    # 3. diff changed -> exit 1; identical re-encode -> exit 0
    diff_out = tmp_path / "cli diff out"
    r_diff_chg = _run_cli(
        "diff", str(synthetic_videos["diff_v1"]), str(synthetic_videos["diff_v2"]), "--out", str(diff_out)
    )
    assert r_diff_chg.returncode == 1, r_diff_chg.stderr
    assert (diff_out / "diff_strips.png").is_file()
    assert json.loads((diff_out / "diff_manifest.json").read_text(encoding="utf-8"))["has_changes"] is True

    r_diff_same = _run_cli(
        "diff",
        str(synthetic_videos["diff_v1"]),
        str(synthetic_videos["diff_v1_reenc"]),
        "--out",
        str(tmp_path / "cli-diff-same"),
    )
    assert r_diff_same.returncode == 0, r_diff_same.stderr

    # 4. check clean -> exit 0; check buggy -> exit 1
    r_chk_ok = _run_cli(
        "check",
        str(synthetic_videos["clean_16x9"]),
        "--preset",
        "youtube-16x9",
        "--out",
        str(tmp_path / "cli-chk-ok"),
    )
    assert r_chk_ok.returncode == 0, r_chk_ok.stderr

    r_chk_bad = _run_cli(
        "check",
        str(synthetic_videos["buggy_9x16"]),
        "--preset",
        "tiktok-9x16",
        "--out",
        str(tmp_path / "cli-chk-bad"),
    )
    assert r_chk_bad.returncode == 1, r_chk_bad.stderr
    assert "OPENING_BLACK_FRAME" in r_chk_bad.stdout
    assert "FROZEN_HOLD" in r_chk_bad.stdout
    assert "AUDIO_CLIPPING" in r_chk_bad.stdout

    # 5. compare -> exit 0
    r_cmp = _run_cli(
        "compare",
        str(synthetic_videos["clean_16x9"]),
        "--ref",
        str(synthetic_videos["ref_png"]),
        "--out",
        str(tmp_path / "cli-cmp"),
    )
    assert r_cmp.returncode == 0, r_cmp.stderr
    assert (tmp_path / "cli-cmp" / "compare_strip.png").is_file()

    # 6. Error handling -> exit 2 with friendly message (no raw Python tracebacks)
    r_err = _run_cli("check", str(tmp_path / "missing.mp4"))
    assert r_err.returncode == 2
    assert "cutlint error:" in r_err.stderr
    assert "Traceback" not in r_err.stderr

    # 7. Corrupt / non-image --ref -> friendly exit 2
    bad_ref = tmp_path / "not_an_image.txt"
    bad_ref.write_text("hello world", encoding="utf-8")
    r_bad_ref = _run_cli("compare", str(synthetic_videos["clean_16x9"]), "--ref", str(bad_ref))
    assert r_bad_ref.returncode == 2
    assert "cutlint error:" in r_bad_ref.stderr
    assert "Traceback" not in r_bad_ref.stderr

    # 8. Generic check without --preset -> exit 0
    r_generic = _run_cli("check", str(synthetic_videos["clean_16x9"]), "--out", str(tmp_path / "cli-generic"))
    assert r_generic.returncode == 0, r_generic.stderr
    assert (tmp_path / "cli-generic" / "contact_sheet.png").is_file()
    assert not (tmp_path / "cli-generic" / "safe_zones.png").exists()
