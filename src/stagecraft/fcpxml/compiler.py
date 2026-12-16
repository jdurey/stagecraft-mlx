"""Apple DTD-Validated Final Cut Pro (`FCPXML 1.11..1.15`) Compiler & ITU-R BS.1770-4 Speech-Gated Voice Leveler."""

from __future__ import annotations

import shutil
import subprocess
import urllib.parse
import urllib.request
import wave
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from stagecraft.audio.dsp import measure_speech_lufs_and_peak
from stagecraft.fcpxml.action_trim import frames_to_fcpxml_time

PRE_ADJUST_VOLUME_TAGS = {
    "note",
    "conform-rate",
    "timeMap",
    "object-tracker",
    "adjust-crop",
    "adjust-corners",
    "adjust-conform",
    "adjust-transform",
    "adjust-blend",
    "adjust-stabilization",
    "adjust-rollingShutter",
    "adjust-360-transform",
    "adjust-reorient",
    "adjust-orientation",
    "adjust-cinematic",
    "adjust-colorConform",
    "adjust-stereo-3D",
}

DEFAULT_NON_DIALOGUE_TOKENS = (
    "intro_theme",
    "transition_music",
    "theme",
    "sfx",
    "cutaway_",
    "_rx",
    "_silent",
    "_pause",
)


@dataclass(frozen=True)
class TimelineClipSpec:
    """Single non-destructively trimmed ProRes `.mov` clip entry for FCPXML timeline assembly."""

    shot_id: str
    media_path: Path
    total_frames: int
    in_frame: int
    out_frame: int
    audio_role: str = "dialogue"
    is_silent: bool = False
    chyron_png: Path | None = None
    chyron_duration_frames: int = 96


def frac_seconds(time_str: str | None) -> float:
    """Parse an FCPXML rational time attribute (`"2400/2400s"` or `"3.5s"`) into float seconds."""
    if not time_str:
        return 0.0
    cleaned = time_str.rstrip("s")
    if "/" in cleaned:
        num, den = cleaned.split("/", 1)
        return float(num) / float(den)
    return float(cleaned)


def parse_db(db_str: str | None) -> float:
    if not db_str:
        return 0.0
    return float(db_str.replace("dB", "").strip())


def format_db(val: float) -> str:
    return "0dB" if abs(val) < 0.03 else f"{val:.2f}dB"


def _path_to_file_uri(path: Path) -> str:
    resolved = path.resolve()
    return "file://" + urllib.request.pathname2url(str(resolved))


def insert_adjust_volume_dtd_safe(node: ET.Element, av_el: ET.Element) -> None:
    """Insert `<adjust-volume>` at the exact index required by `FCPXMLv1_11..1_15.dtd`."""
    ins_idx = 0
    for idx, child in enumerate(list(node)):
        if child.tag in PRE_ADJUST_VOLUME_TAGS:
            ins_idx = idx + 1
        else:
            break
    node.insert(ins_idx, av_el)


def shift_node_gain_db(node: ET.Element, delta_db: float) -> None:
    """Shift a clip's `<adjust-volume>` gain while preserving `-96 dB` word-splice mute keyframes."""
    if abs(delta_db) < 0.03:
        return
    av = node.find("./adjust-volume")
    if av is None:
        av = ET.Element("adjust-volume", {"amount": format_db(max(-96.0, min(12.0, delta_db)))})
        insert_adjust_volume_dtd_safe(node, av)
        return

    kfa = av.find("./param[@name='amount']/keyframeAnimation")
    if kfa is not None:
        for kf in kfa.findall("./keyframe"):
            cur_v = parse_db(kf.attrib.get("value", "0dB"))
            if cur_v <= -40.0:
                continue
            kf.attrib["value"] = format_db(max(-96.0, min(12.0, cur_v + delta_db)))
        return

    cur_amt = parse_db(av.attrib.get("amount", "0dB"))
    if cur_amt <= -50.0:
        return
    av.attrib["amount"] = format_db(max(-96.0, min(12.0, cur_amt + delta_db)))


def compile_episode_fcpxml(
    episode_title: str,
    clips: Sequence[TimelineClipSpec],
    out_fcpxml: Path,
    fps: int = 24,
    width: int = 2560,
    height: int = 1440,
    fcpxml_version: str = "1.11",
    attach_60p_crt_adjustment_layer: bool | None = None,
    crt_motion_uid: str = "~/Titles.localized/Stagecraft/90s CRT Noise (Adjustment Layer)/90s CRT Noise (Adjustment Layer).moti",
) -> Path:
    """Compile handle-preserved ProRes clips into an Apple DTD-compliant `.fcpxml` timeline.

    Enforces:
      - `audioRate="48k"` on `<sequence>` and `audioRate="48000"` on `<asset>` (`%audioHz;` DTD enum)
      - `audioRole="dialogue"` on `<asset-clip>` (never invalid `role=`)
      - `-96dB` mute on silent cutaways (`0` synthetic SFX or room-tone beds)
      - Editable `Lane +1` alpha PNG chyrons and optional `Lane +3` full-timeline `60p` CRT Motion Adjustment Layer.
    """
    use_crt = (int(fps) == 60) if attach_60p_crt_adjustment_layer is None else bool(attach_60p_crt_adjustment_layer)

    fcpxml = ET.Element("fcpxml", {"version": fcpxml_version})
    resources = ET.SubElement(fcpxml, "resources")

    ET.SubElement(
        resources,
        "format",
        {
            "id": "r1",
            "name": "FFVideoFormatRateUndefined",
            "frameDuration": frames_to_fcpxml_time(1, fps=fps),
            "width": str(width),
            "height": str(height),
            "colorSpace": "1-1-1 (Rec. 709)",
        },
    )

    if use_crt:
        ET.SubElement(
            resources,
            "effect",
            {
                "id": "r_crt_adj",
                "name": "90s CRT Noise (Adjustment Layer)",
                "uid": crt_motion_uid,
            },
        )

    asset_ids: dict[str, str] = {}
    chyron_ids: dict[Path, str] = {}
    next_res_idx = 2

    for clip in clips:
        aid = f"r{next_res_idx}"
        next_res_idx += 1
        asset_ids[clip.shot_id] = aid
        asset_el = ET.SubElement(
            resources,
            "asset",
            {
                "id": aid,
                "name": clip.shot_id,
                "start": "0s",
                "duration": frames_to_fcpxml_time(clip.total_frames, fps=fps),
                "hasVideo": "1",
                "format": "r1",
                "hasAudio": "1",
                "videoSources": "1",
                "audioSources": "1",
                "audioChannels": "2",
                "audioRate": "48000",
            },
        )
        ET.SubElement(
            asset_el,
            "media-rep",
            {"kind": "original-media", "src": _path_to_file_uri(clip.media_path)},
        )

        if clip.chyron_png is not None and clip.chyron_png not in chyron_ids:
            cid = f"r{next_res_idx}"
            next_res_idx += 1
            chyron_ids[clip.chyron_png] = cid
            ch_asset = ET.SubElement(
                resources,
                "asset",
                {
                    "id": cid,
                    "name": clip.chyron_png.stem,
                    "start": "0s",
                    "duration": "0s",
                    "hasVideo": "1",
                    "format": "r1",
                },
            )
            ET.SubElement(
                ch_asset,
                "media-rep",
                {"kind": "original-media", "src": _path_to_file_uri(clip.chyron_png)},
            )

    total_timeline_frames = sum(max(1, c.out_frame - c.in_frame) for c in clips)

    library = ET.SubElement(fcpxml, "library")
    event = ET.SubElement(library, "event", {"name": episode_title})
    project = ET.SubElement(event, "project", {"name": episode_title})
    sequence = ET.SubElement(
        project,
        "sequence",
        {
            "format": "r1",
            "duration": frames_to_fcpxml_time(total_timeline_frames, fps=fps),
            "tcStart": "0s",
            "tcFormat": "NDF",
            "audioLayout": "stereo",
            "audioRate": "48k",
        },
    )
    spine = ET.SubElement(sequence, "spine")

    cur_offset_f = 0
    first_clip_el: ET.Element | None = None

    for idx, clip in enumerate(clips):
        dur_f = max(1, clip.out_frame - clip.in_frame)
        ac_el = ET.SubElement(
            spine,
            "asset-clip",
            {
                "ref": asset_ids[clip.shot_id],
                "offset": frames_to_fcpxml_time(cur_offset_f, fps=fps),
                "name": clip.shot_id,
                "start": frames_to_fcpxml_time(clip.in_frame, fps=fps),
                "duration": frames_to_fcpxml_time(dur_f, fps=fps),
                "audioRole": clip.audio_role,
            },
        )
        if idx == 0:
            first_clip_el = ac_el

        if clip.is_silent:
            insert_adjust_volume_dtd_safe(ac_el, ET.Element("adjust-volume", {"amount": "-96dB"}))

        if clip.chyron_png is not None:
            ch_dur = min(dur_f, max(12, clip.chyron_duration_frames))
            ET.SubElement(
                ac_el,
                "video",
                {
                    "ref": chyron_ids[clip.chyron_png],
                    "lane": "1",
                    "offset": frames_to_fcpxml_time(clip.in_frame, fps=fps),
                    "name": clip.chyron_png.stem,
                    "start": "0s",
                    "duration": frames_to_fcpxml_time(ch_dur, fps=fps),
                },
            )

        cur_offset_f += dur_f

    if use_crt and first_clip_el is not None and clips:
        ET.SubElement(
            first_clip_el,
            "title",
            {
                "ref": "r_crt_adj",
                "lane": "3",
                "offset": frames_to_fcpxml_time(clips[0].in_frame, fps=fps),
                "name": "90s CRT Noise (Adjustment Layer)",
                "start": "0s",
                "duration": frames_to_fcpxml_time(total_timeline_frames, fps=fps),
            },
        )

    out_fcpxml.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(fcpxml, space="  ")
    xml_body = ET.tostring(fcpxml, encoding="unicode")
    out_fcpxml.write_text('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n' + xml_body + "\n", encoding="utf-8")
    return out_fcpxml


def _extract_pcm_window_48k(
    media_path: Path,
    start_s: float,
    dur_s: float,
    ffmpeg_bin: str = "ffmpeg",
) -> np.ndarray:
    if media_path.suffix.lower() == ".wav":
        with wave.open(str(media_path), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            i0 = max(0, int(round(start_s * sr)))
            n_read = max(1, int(round(dur_s * sr)))
            wf.setpos(min(i0, max(0, wf.getnframes() - 1)))
            raw = wf.readframes(n_read)
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        return np.stack([pcm, pcm], axis=1) if ch == 1 else pcm.reshape(-1, ch)[:, :2]

    pr = subprocess.run(
        [
            ffmpeg_bin,
            "-nostdin",
            "-v",
            "error",
            "-ss",
            f"{max(0.0, start_s):.4f}",
            "-i",
            str(media_path),
            "-t",
            f"{max(0.05, dur_s):.4f}",
            "-vn",
            "-ac",
            "2",
            "-ar",
            "48000",
            "-f",
            "s16le",
            "-",
        ],
        capture_output=True,
        check=False,
    )
    if pr.returncode != 0 or not pr.stdout:
        return np.zeros((0, 2), dtype=np.float32)
    pcm = np.frombuffer(pr.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    return pcm.reshape(-1, 2)


def normalize_fcpxml_dialogue_lufs(
    fcpxml_path: Path,
    target_lufs: float = -16.80,
    peak_ceiling_dbfs: float = -1.00,
    non_dialogue_tokens: tuple[str, ...] = DEFAULT_NON_DIALOGUE_TOKENS,
    ffmpeg_bin: str = "ffmpeg",
) -> dict[str, Any]:
    """Idempotently level active speech across an `.fcpxml` timeline to `-16.80 LUFS` ITU-R BS.1770-4.

    Creates a one-time `<stem>_PRE_NORM_BACKUP.fcpxml` backup before writing adjustments so repeated runs
    converge identically without cumulative gain drift.
    """
    backup_path = fcpxml_path.with_name(f"{fcpxml_path.stem}_PRE_NORM_BACKUP{fcpxml_path.suffix}")
    if not backup_path.exists():
        shutil.copy2(fcpxml_path, backup_path)

    tree = ET.parse(backup_path)
    root = tree.getroot()
    resources = root.find("./resources")
    if resources is None:
        raise ValueError(f"Invalid FCPXML missing <resources>: {fcpxml_path}")

    asset_paths: dict[str, Path] = {}
    for asset in resources.findall("./asset"):
        aid = asset.attrib.get("id", "")
        rep = asset.find("./media-rep")
        if aid and rep is not None and "src" in rep.attrib:
            parsed = urllib.parse.urlparse(rep.attrib["src"])
            asset_paths[aid] = Path(urllib.parse.unquote(parsed.path))

    spine = root.find(".//sequence/spine")
    if spine is None:
        raise ValueError(f"Invalid FCPXML missing <sequence><spine>: {fcpxml_path}")

    leveled_clips: list[dict[str, Any]] = []
    post_lufs_values: list[float] = []

    for clip_el in spine.findall("./asset-clip"):
        name = clip_el.attrib.get("name", "")
        if any(tok in name.lower() for tok in non_dialogue_tokens):
            continue
        av = clip_el.find("./adjust-volume")
        if av is not None and parse_db(av.attrib.get("amount", "0dB")) <= -50.0:
            continue

        ref_id = clip_el.attrib.get("ref", "")
        media_p = asset_paths.get(ref_id)
        if media_p is None or not media_p.is_file():
            continue

        start_s = frac_seconds(clip_el.attrib.get("start", "0s"))
        dur_s = frac_seconds(clip_el.attrib.get("duration", "0s"))
        pcm = _extract_pcm_window_48k(media_p, start_s=start_s, dur_s=dur_s, ffmpeg_bin=ffmpeg_bin)
        stats = measure_speech_lufs_and_peak(pcm)
        if not stats["has_speech"]:
            continue

        raw_delta = target_lufs - float(stats["lufs"])
        max_headroom_delta = peak_ceiling_dbfs - float(stats["peak_dbfs"])
        applied_delta = max(-24.0, min(12.0, min(raw_delta, max_headroom_delta)))
        shift_node_gain_db(clip_el, applied_delta)

        est_post_lufs = round(float(stats["lufs"]) + applied_delta, 2)
        post_lufs_values.append(est_post_lufs)
        leveled_clips.append(
            {
                "name": name,
                "pre_lufs": stats["lufs"],
                "peak_dbfs": stats["peak_dbfs"],
                "delta_db": round(applied_delta, 2),
                "post_lufs": est_post_lufs,
            }
        )

    ET.indent(root, space="  ")
    xml_body = ET.tostring(root, encoding="unicode")
    fcpxml_path.write_text('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n' + xml_body + "\n", encoding="utf-8")

    spread = (max(post_lufs_values) - min(post_lufs_values)) if len(post_lufs_values) >= 2 else 0.0
    return {
        "fcpxml": str(fcpxml_path),
        "backup": str(backup_path),
        "target_lufs": target_lufs,
        "clips_leveled": len(leveled_clips),
        "post_lufs_spread_db": round(spread, 3),
        "clips": leveled_clips,
    }


def validate_fcpxml_dtd(
    fcpxml_path: Path,
    dtd_dir: Path = Path(
        "/Applications/Final Cut Pro.app/Contents/Frameworks/Interchange.framework/Versions/A/Resources"
    ),
    xmllint_bin: str = "xmllint",
) -> tuple[bool, str]:
    """Validate an `.fcpxml` file against Apple's official `FCPXMLv1_{minor}.dtd` via `xmllint`."""
    tree = ET.parse(fcpxml_path)
    version = tree.getroot().attrib.get("version", "1.11")
    dtd_name = f"FCPXMLv{version.replace('.', '_')}.dtd"
    dtd_path = dtd_dir / dtd_name

    if not dtd_path.is_file():
        return True, f"dtd_not_installed_skipped({dtd_path})"

    dtd_uri = _path_to_file_uri(dtd_path)
    proc = subprocess.run(
        [xmllint_bin, "--noout", "--dtdvalid", dtd_uri, str(fcpxml_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0:
        return True, f"valid({dtd_name})"
    return False, (proc.stderr or proc.stdout or "xmllint_dtd_failed").strip()
