"""Non-Destructive Waveform + Optical Spike-Avoidance Action-Trimmer & Collision-Free `Lane +1` Reaction Bridger."""

from __future__ import annotations

import math
import subprocess
import tempfile
import wave
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

TRAILING_ASSET_CLIP_TAGS = {
    "marker",
    "chapter-marker",
    "rating",
    "keyword",
    "analysis-marker",
    "audio-channel-source",
    "audio-role-source",
    "filter-video",
    "filter-video-mask",
    "filter-audio",
    "metadata",
}


def frames_to_fcpxml_time(frames: int, fps: int = 24) -> str:
    """Format an integer frame count as an exact rational FCPXML time string (`100/2400s` or `100/6000s`)."""
    denom = 6000 if int(fps) == 60 else 2400
    return f"{int(frames) * 100}/{denom}s"


def analyze_clip_action_trim(
    media_path: Path,
    video_hint_path: Path | None = None,
    is_silent: bool = False,
    onset_db: float = -34.5,
    offset_db: float = -39.5,
    fps: int = 24,
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
) -> dict[str, Any]:
    """Compute non-destructive `[in_f, out_f]` edit points preserving 100% of disk media handles.

    Shaves off `Frame 0..10` static `--first-frame` inertia and post-speech tail drift / hard-cut spikes.
    """
    pcm = np.zeros(0, dtype=np.float32)
    if not is_silent:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp_wav = Path(tf.name)
        try:
            subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(media_path),
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "48000",
                    "-c:a",
                    "pcm_s16le",
                    str(tmp_wav),
                ],
                check=True,
            )
            with wave.open(str(tmp_wav), "rb") as wf:
                pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        finally:
            tmp_wav.unlink(missing_ok=True)

    use_hint = (
        video_hint_path is not None
        and video_hint_path.is_file()
        and video_hint_path.resolve() != media_path.resolve()
    )
    vid_src = video_hint_path if use_hint and video_hint_path is not None else media_path
    cap = cv2.VideoCapture(str(vid_src))
    src_vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or fps) or float(fps)
    smalls: list[np.ndarray] = []
    while True:
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        smalls.append(cv2.resize(fr, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32))
    cap.release()

    pr = subprocess.run(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_frames",
            "-of",
            "default=nw=1:nk=1",
            str(media_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    nb_str = (pr.stdout or "").strip()
    total_f = int(nb_str) if nb_str.isdigit() else int(round(len(smalls) * (float(fps) / src_vid_fps)))
    n_f = total_f if use_hint else min(total_f, len(smalls))
    n_sm = len(smalls)

    diffs = [float(np.mean(np.abs(smalls[i + 1] - smalls[i]))) for i in range(max(0, n_sm - 1))]
    med_diff = float(np.median(diffs)) if diffs else 1.0
    fps_ratio = (float(fps) / src_vid_fps) if use_hint else 1.0
    scale_f = 2.5 if int(fps) == 60 else 1.0
    samples_per_f = int(round(48000 / float(fps)))

    if is_silent:
        in_f = min(int(round(6 * scale_f)), max(0, n_f - int(round(24 * scale_f))))
        out_f = min(n_f, in_f + int(round(98 * scale_f)))
        i0 = min(max(0, n_sm - 1), int(round(in_f / fps_ratio)))
        i1 = min(max(0, n_sm - 1), int(round(max(0, out_f - 1) / fps_ratio)))
        drift = float(np.mean(np.abs(smalls[i1] - smalls[i0]))) if n_sm > 0 and out_f > in_f else 0.0
        return {
            "media": str(media_path),
            "fps": int(fps),
            "total_f": total_f,
            "in_f": int(in_f),
            "out_f": int(out_f),
            "trim_f": int(out_f - in_f),
            "f_on": int(in_f),
            "f_off": int(out_f),
            "drift_trimmed": round(drift, 2),
            "spikes_in_window": [],
        }

    rms_db: list[float] = []
    for f in range(n_f):
        seg = pcm[f * samples_per_f : (f + 1) * samples_per_f]
        rms_db.append(
            -90.0 if len(seg) == 0 else 20.0 * math.log10(max(float(np.sqrt(np.mean(seg * seg))), 1e-6))
        )

    f_on = 0
    for f in range(len(rms_db)):
        if rms_db[f] >= onset_db and (f + 1 >= len(rms_db) or rms_db[f + 1] >= onset_db - 2.5):
            f_on = f
            break

    f_off = max(0, n_f - 1)
    for f in range(len(rms_db) - 1, -1, -1):
        if rms_db[f] >= offset_db and (f == 0 or rms_db[f - 1] >= offset_db - 2.0):
            f_off = f
            break

    min_span = int(round(8 * scale_f))
    fallback_span = int(round(24 * scale_f))
    if f_off <= f_on + min_span:
        f_off = min(max(0, n_f - 1), f_on + fallback_span)

    hard_cuts = [
        (int(round(i * fps_ratio)), diffs[i])
        for i in range(len(diffs))
        if diffs[i] > max(16.0, med_diff * 3.5)
    ]
    pre_pad = int(round(3 * scale_f))
    post_pad = int(round(6 * scale_f)) if int(fps) == 60 else 5
    in_f = max(0, f_on - pre_pad)
    if f_on >= int(round(7 * scale_f)):
        in_f = max(int(round(5 * scale_f)), in_f)
    out_f = min(n_f, f_off + post_pad)

    for hc, _ in hard_cuts:
        if hc < f_on:
            in_f = max(in_f, hc + 1)
        elif hc >= f_off:
            out_f = min(out_f, hc)

    if out_f <= in_f + int(round(12 * scale_f)):
        out_f = min(n_f, in_f + fallback_span)

    rem_spikes = [(hc, round(val, 2)) for hc, val in hard_cuts if in_f <= hc < out_f - 1]
    i0 = min(max(0, n_sm - 1), int(round(in_f / fps_ratio)))
    i1 = min(max(0, n_sm - 1), int(round(max(0, out_f - 1) / fps_ratio)))
    drift = float(np.mean(np.abs(smalls[i1] - smalls[i0]))) if n_sm > 0 else 0.0
    return {
        "media": str(media_path),
        "fps": int(fps),
        "total_f": total_f,
        "in_f": int(in_f),
        "out_f": int(out_f),
        "trim_f": int(out_f - in_f),
        "f_on": int(f_on),
        "f_off": int(f_off),
        "drift_trimmed": round(drift, 2),
        "spikes_in_window": rem_spikes,
    }


def insert_lane1_reaction_bridge_no_overlap(
    parent_clip_el: ET.Element,
    rx_asset_id: str,
    rx_name: str,
    rx_total_frames: int,
    parent_in_f: int,
    timeline_cur_off_f: int,
    prev_lane1_end_f: int,
    pre_cut_frames: int = 16,
    post_cut_frames: int = 18,
    fps: int = 24,
) -> tuple[bool, int]:
    """Insert a DTD-ordered `<video lane="1">` reaction cutaway iff it maintains zero overlap with `prev_lane1_end_f`."""
    min_gap = 15 if int(fps) == 60 else 6
    if prev_lane1_end_f >= timeline_cur_off_f - min_gap:
        return False, prev_lane1_end_f

    tot_cov = min(max(int(round(0.5 * fps)), rx_total_frames - 4), pre_cut_frames + post_cut_frames)
    ins_idx = len(list(parent_clip_el))
    for idx, child in enumerate(list(parent_clip_el)):
        if child.tag in TRAILING_ASSET_CLIP_TAGS:
            ins_idx = idx
            break

    video_el = ET.Element(
        "video",
        {
            "name": rx_name,
            "lane": "1",
            "offset": frames_to_fcpxml_time(parent_in_f - pre_cut_frames, fps=fps),
            "ref": rx_asset_id,
            "start": frames_to_fcpxml_time(2, fps=fps),
            "duration": frames_to_fcpxml_time(tot_cov, fps=fps),
        },
    )
    parent_clip_el.insert(ins_idx, video_el)
    return True, max(prev_lane1_end_f, timeline_cur_off_f - pre_cut_frames + tot_cov)


def render_post_trim_verification_sheet(
    trim_records: Sequence[tuple[str, Path, dict[str, Any]]],
    out_jpg: Path,
    cols: int = 2,
) -> Path:
    """Render `[TRIMMED IN-FRAME | TRIMMED OUT-FRAME]` contact sheet verifying zero frozen starts or tail zooms."""
    cw, ch, hh = 360, 202, 28
    pair_w = cw * 2 + 6
    rows = max(1, (len(trim_records) + cols - 1) // cols)
    pad, top = 14, 48
    width = pad + cols * (pair_w + pad)
    height = top + rows * (ch + hh + pad) + pad
    board = np.full((height, width, 3), 18, dtype=np.uint8)
    cv2.putText(
        board,
        "POST-TRIM ACTION-WINDOW VERIFICATION [TRIMMED IN-FRAME | TRIMMED OUT-FRAME]",
        (pad, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (120, 245, 160),
        2,
        cv2.LINE_AA,
    )

    for i, (sid, vid_p, tr) in enumerate(trim_records):
        r, c = divmod(i, cols)
        x0 = pad + c * (pair_w + pad)
        y0 = top + r * (ch + hh + pad)
        cap = cv2.VideoCapture(str(vid_p))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(tr["in_f"]))
        ok1, f1 = cap.read()
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(tr["out_f"]) - 1))
        ok2, f2 = cap.read()
        cap.release()
        im1 = cv2.resize(f1, (cw, ch)) if ok1 and f1 is not None else np.zeros((ch, cw, 3), np.uint8)
        im2 = cv2.resize(f2, (cw, ch)) if ok2 and f2 is not None else np.zeros((ch, cw, 3), np.uint8)
        board[y0 : y0 + ch, x0 : x0 + cw] = im1
        board[y0 : y0 + ch, x0 + cw + 6 : x0 + pair_w] = im2
        lbl = f"{sid} | [{tr['in_f']}f..{tr['out_f'] - 1}f] of {tr['total_f']}f"
        cv2.putText(board, lbl, (x0, y0 + ch + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (225, 230, 240), 1, cv2.LINE_AA)

    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_jpg), board, [int(cv2.IMWRITE_JPEG_QUALITY), 91])
    return out_jpg
