"""Tests for post-render OpenCV continuity QA and pre-flight worker/asset hygiene scanners."""

from __future__ import annotations

import os
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from stagecraft.qc.clip_cv import check_visual_continuity_cv
from stagecraft.qc.preflight import (
    audit_prores_cache_freshness,
    audit_worker_code_hygiene,
    check_rig_corner_vignette,
)


def _write_mp4(path: Path, frames_bgr: list[np.ndarray]) -> Path:
    h, w = frames_bgr[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (w, h))
    for frame in frames_bgr:
        vw.write(frame)
    vw.release()
    return path


def test_clip_cv_catches_grey_bleed_mid_cut_vignette_and_prop_sparkles(tmp_path: Path) -> None:
    base = np.full((180, 320, 3), (65, 85, 125), dtype=np.uint8)

    # 1. Clean steady shot passes
    good_frames = []
    for i in range(30):
        f = base.copy()
        cv2.circle(f, (160 + (i % 3), 90), 30, (120, 160, 210), -1)
        good_frames.append(f)
    ok, why = check_visual_continuity_cv(_write_mp4(tmp_path / "good.mp4", good_frames))
    assert ok is True and why == "ok"

    # 2. #808080 grey border bleed
    bleed_frames = []
    for i in range(30):
        f = base.copy()
        if i >= 12:
            f[:24, :] = (128, 128, 128)
            f[-24:, :] = (128, 128, 128)
        bleed_frames.append(f)
    ok_b, why_b = check_visual_continuity_cv(_write_mp4(tmp_path / "bleed.mp4", bleed_frames))
    assert ok_b is False and "grey_bleed" in why_b

    # 3. Same-palette mid-clip jump cut
    cut_frames = []
    for i in range(30):
        f = base.copy()
        if i < 15:
            cv2.rectangle(f, (25, 25), (140, 160), (185, 195, 215), -1)
        else:
            cv2.rectangle(f, (180, 20), (298, 158), (185, 195, 215), -1)
        cut_frames.append(f)
    ok_c, why_c = check_visual_continuity_cv(_write_mp4(tmp_path / "cut.mp4", cut_frames))
    assert ok_c is False and "mid_cut" in why_c

    # 4. Prop macro insert stray hot sparkles
    spark_frames = []
    for i in range(30):
        f = base.copy()
        if i >= 12:
            for k in range(14):
                cv2.circle(f, (55 + (k * 13) % 210, 45 + (k * 19) % 85), 2, (255, 255, 255), -1)
        spark_frames.append(f)
    ok_s, why_s = check_visual_continuity_cv(
        _write_mp4(tmp_path / "sparkles.mp4", spark_frames),
        is_prop_insert=True,
    )
    assert ok_s is False and ("stray_sparkles" in why_s or "mid_cut" in why_s)


def test_worker_hygiene_vignette_and_prores_cache_freshness(tmp_path: Path) -> None:
    bad_worker = tmp_path / "bad_worker.py"
    bad_worker.write_text(
        'prompt = prompt.replace(" target ", " bad-phonetic ")\n'
        "raw_mp4.unlink()\n"
        'argv.extend(["--reference-size", "1024"])\n'
        "frames = max(base_f, 137)\n"
        'cmd = "python wgp.py --bf16 --attention auto"\n'
        'sh = "cd /dev/shm/app && python wgp.py"\n',
        encoding="utf-8",
    )
    violations = audit_worker_code_hygiene([bad_worker], banned_phonetic_tokens=("bad-phonetic",))
    rules = {v["rule"] for v in violations}
    assert "WORKER_HIDDEN_PHONETIC_MUTATION" in rules
    assert "UNARCHIVED_MEDIA_UNLINK" in rules
    assert "BLOATED_REFERENCE_SIZE_1024" in rules
    assert "FORCED_FRAME_FLOOR_INFLATION" in rules
    assert "CLOUD_MISSING_SAGEATTENTION" in rules
    assert "DEV_SHM_NOEXEC_CODE_PATH" in rules

    # Dark-corner vignetted rig check
    vig = np.full((200, 320), 110, dtype=np.uint8)
    vig[:30, :45] = 2
    vig[:30, -45:] = 2
    vig_p = tmp_path / "vignetted_rig.png"
    Image.fromarray(vig, mode="L").save(vig_p)
    v_ok, v_reason = check_rig_corner_vignette(vig_p)
    assert v_ok is False and "dark_corner_vignette" in v_reason

    # ProRes .mov cache freshness check
    clips_d = tmp_path / "clips"
    audio_d = tmp_path / "audio"
    movs_d = tmp_path / "movs"
    for d in (clips_d, audio_d, movs_d):
        d.mkdir()
    mp4 = clips_d / "s01.mp4"
    wav = audio_d / "s01.wav"
    mov = movs_d / "s01_1440p60.mov"
    mp4.write_bytes(b"mp4")
    wav.write_bytes(b"wav")
    mov.write_bytes(b"mov")
    now = time.time()
    os.utime(mov, (now - 30.0, now - 30.0))
    os.utime(wav, (now, now))

    stale = audit_prores_cache_freshness(["s01"], clips_d, audio_d, movs_d)
    assert len(stale) == 1 and stale[0]["rule"] == "STALE_PRORES_MOV_CACHE"
