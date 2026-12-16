"""End-to-end tests for non-destructive FCPXML action trimming, speech-gated voice leveling, Apple DTD validation, and CLI."""

from __future__ import annotations

import json
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from PIL import Image
from typer.testing import CliRunner

from stagecraft.cli import app
from stagecraft.fcpxml.action_trim import (
    analyze_clip_action_trim,
    insert_lane1_reaction_bridge_no_overlap,
)
from stagecraft.fcpxml.compiler import (
    TimelineClipSpec,
    compile_episode_fcpxml,
    normalize_fcpxml_dialogue_lufs,
    validate_fcpxml_dtd,
)

EXAMPLE_MANIFEST = Path(__file__).resolve().parents[1] / "examples" / "studio_dialogue_manifest.json"
runner = CliRunner()


def _make_synthetic_talking_mov(
    out_path: Path,
    freq_hz: float,
    amplitude: float,
    dur_sec: float = 2.5,
    fps: int = 24,
) -> Path:
    """Generate a real 48 kHz PCM + video `.mov` clip with leading/trailing silence handles via FFmpeg."""
    ffmpeg = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    # Speech active between 0.35s and (dur_sec - 0.45s) so action-trimmer detects real onset/offset handles
    end_speech = max(0.8, dur_sec - 0.45)
    af = f"volume='if(between(t,0.35,{end_speech:.2f}),{amplitude:.4f},0.0001)':eval=frame"
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size=320x180:rate={fps}:duration={dur_sec:.2f}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={freq_hz:.1f}:sample_rate=48000:duration={dur_sec:.2f}",
            "-af",
            af,
            "-c:v",
            "mpeg4",
            "-q:v",
            "4",
            "-c:a",
            "pcm_s16le",
            "-ac",
            "2",
            "-ar",
            "48000",
            str(out_path),
        ],
        check=True,
    )
    return out_path


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None and not Path("/opt/homebrew/bin/ffmpeg").is_file(),
    reason="FFmpeg binary required for synthetic .mov FCPXML integration test",
)
def test_end_to_end_fcpxml_trim_lane1_bridge_bs1770_level_and_apple_dtd(tmp_path: Path) -> None:
    ffmpeg_bin = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    ffprobe_bin = shutil.which("ffprobe") or "/opt/homebrew/bin/ffprobe"

    loud_mov = _make_synthetic_talking_mov(tmp_path / "s01_host_loud.mov", freq_hz=440.0, amplitude=1.80, fps=60)
    quiet_mov = _make_synthetic_talking_mov(tmp_path / "s02_guest_quiet.mov", freq_hz=520.0, amplitude=0.45, fps=60)
    silent_rx = _make_synthetic_talking_mov(tmp_path / "s03_cutaway_rx.mov", freq_hz=300.0, amplitude=0.0001, fps=60)

    chyron_png = tmp_path / "chyron_host.png"
    Image.new("RGBA", (320, 180), (0, 0, 0, 0)).save(chyron_png)

    tr1 = analyze_clip_action_trim(loud_mov, fps=60, ffmpeg_bin=ffmpeg_bin, ffprobe_bin=ffprobe_bin)
    tr2 = analyze_clip_action_trim(quiet_mov, fps=60, ffmpeg_bin=ffmpeg_bin, ffprobe_bin=ffprobe_bin)
    tr3 = analyze_clip_action_trim(silent_rx, is_silent=True, fps=60, ffmpeg_bin=ffmpeg_bin, ffprobe_bin=ffprobe_bin)
    assert tr1["in_f"] > 0 and tr1["out_f"] <= tr1["total_f"]

    fcpxml_p = compile_episode_fcpxml(
        episode_title="Test 60p Broadcast Panel",
        clips=[
            TimelineClipSpec(
                shot_id="s01_host_loud",
                media_path=loud_mov,
                total_frames=tr1["total_f"],
                in_frame=tr1["in_f"],
                out_frame=tr1["out_f"],
                chyron_png=chyron_png,
            ),
            TimelineClipSpec(
                shot_id="s02_guest_quiet",
                media_path=quiet_mov,
                total_frames=tr2["total_f"],
                in_frame=tr2["in_f"],
                out_frame=tr2["out_f"],
            ),
            TimelineClipSpec(
                shot_id="s03_cutaway_rx",
                media_path=silent_rx,
                total_frames=tr3["total_f"],
                in_frame=tr3["in_f"],
                out_frame=tr3["out_f"],
                is_silent=True,
            ),
        ],
        out_fcpxml=tmp_path / "panel_60p.fcpxml",
        fps=60,
        attach_60p_crt_adjustment_layer=True,
    )

    # Verify Lane +3 CRT Motion Adjustment Layer is attached on 60p timelines
    tree = ET.parse(fcpxml_p)
    titles = tree.getroot().findall(".//title[@lane='3']")
    assert len(titles) == 1

    # Verify collision-free Lane +1 reaction bridge prevents overlapping cutaways
    spine_clips = tree.getroot().findall(".//sequence/spine/asset-clip")
    rx_asset_id = tree.getroot().findall("./resources/asset")[-1].attrib["id"]
    ok_ins, end_f = insert_lane1_reaction_bridge_no_overlap(
        spine_clips[1],
        rx_asset_id=rx_asset_id,
        rx_name="rx_bridge",
        rx_total_frames=120,
        parent_in_f=tr2["in_f"],
        timeline_cur_off_f=90,
        prev_lane1_end_f=10,
        fps=60,
    )
    assert ok_ins is True
    ok_collide, _ = insert_lane1_reaction_bridge_no_overlap(
        spine_clips[2],
        rx_asset_id=rx_asset_id,
        rx_name="rx_collide",
        rx_total_frames=120,
        parent_in_f=tr3["in_f"],
        timeline_cur_off_f=end_f + 5,  # Too close -> rejected to guarantee 0 lane overlaps!
        prev_lane1_end_f=end_f,
        fps=60,
    )
    assert ok_collide is False

    # Run idempotent BS.1770-4 speech-gated voice leveling twice and verify convergence + backup
    rep_a = normalize_fcpxml_dialogue_lufs(fcpxml_p, target_lufs=-16.80, ffmpeg_bin=ffmpeg_bin)
    rep_b = normalize_fcpxml_dialogue_lufs(fcpxml_p, target_lufs=-16.80, ffmpeg_bin=ffmpeg_bin)
    assert rep_a["clips_leveled"] == 2
    assert rep_a["post_lufs_spread_db"] <= 0.35
    assert rep_a["clips"] == rep_b["clips"]
    assert Path(rep_a["backup"]).is_file()

    # Validate output against Apple's official FCPXMLv1_11.dtd via xmllint (runs live when Final Cut Pro is installed)
    dtd_ok, dtd_msg = validate_fcpxml_dtd(fcpxml_p)
    assert dtd_ok is True, f"Apple FCPXML DTD validation failed: {dtd_msg}"


def test_typer_cli_validate_audit_plan_and_schema(tmp_path: Path) -> None:
    r_val = runner.invoke(app, ["validate", str(EXAMPLE_MANIFEST)])
    assert r_val.exit_code == 0
    assert json.loads(r_val.stdout)["ok"] is True

    r_aud = runner.invoke(app, ["audit-180", str(EXAMPLE_MANIFEST)])
    assert r_aud.exit_code == 0
    assert json.loads(r_aud.stdout)["ok"] is True

    r_plan = runner.invoke(app, ["plan", str(EXAMPLE_MANIFEST), "--cloud-balance-usd", "20.0"])
    assert r_plan.exit_code == 0
    plan_json = json.loads(r_plan.stdout)
    assert plan_json["delivery_fps"] == 60
    assert plan_json["total_dag_nodes"] > 10

    schema_out = tmp_path / "schema.json"
    r_sch = runner.invoke(app, ["export-schema", "--out", str(schema_out)])
    assert r_sch.exit_code == 0 and schema_out.is_file()
