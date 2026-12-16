"""Tests for ITU-R BS.1770-4 speech-gated loudness, <145 Hz hum detection, FFmpeg sample-rate safety, and stutter detection."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from stagecraft.audio.dsp import (
    assert_safe_loudnorm_filtergraph,
    audit_voice_references,
    build_clip_loudnorm_filter,
    measure_speech_lufs_and_peak,
)
from stagecraft.audio.stutter_gate import detect_clip_acoustic_stutter


def test_bs1770_speech_gating_is_invariant_to_trailing_silence_padding() -> None:
    sr = 48000
    t = np.arange(sr * 2, dtype=np.float64) / sr
    voice = (0.18 * np.sin(2 * np.pi * 440.0 * t) + 0.09 * np.sin(2 * np.pi * 880.0 * t)).astype(np.float32)
    unpadded = np.stack([voice, voice], axis=1)
    padded_4s_silence = np.vstack([unpadded, np.zeros((sr * 4, 2), dtype=np.float32)])

    m_unpadded = measure_speech_lufs_and_peak(unpadded)
    m_padded = measure_speech_lufs_and_peak(padded_4s_silence)
    assert m_unpadded["has_speech"] is True
    assert abs(m_unpadded["lufs"] - m_padded["lufs"]) <= 0.15


def test_voice_reference_hum_and_rvc_dataset_auditor(tmp_path: Path) -> None:
    sr = 48000
    t = np.linspace(0.0, 4.0, sr * 4, endpoint=False)

    # Voice ref contaminated with 80 Hz low-frequency set hum during speech pause
    sig_hum = np.zeros_like(t)
    sig_hum[: sr * 2] = 0.24 * np.sin(2 * np.pi * 220.0 * t[: sr * 2])
    sig_hum += 0.05 * np.sin(2 * np.pi * 80.0 * t)
    hum_wav = tmp_path / "ref_hum_bad.wav"
    with wave.open(str(hum_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((sig_hum * 32767.0).astype(np.int16).tobytes())

    _, violations = audit_voice_references(
        [hum_wav],
        rvc_routes={"SPEAKER_A": ("rvc", "tiny_model_48k")},
        rvc_dataset_seconds={"tiny_model_48k": 42.0},
    )
    rules = {v["rule"] for v in violations}
    assert "VOICE_REF_HUM_CONTAMINATION" in rules
    assert "UNDERFIT_TINY_RVC_MODEL_BAN" in rules

    # Clean 48 kHz dry voice ref + >= 300s RVC model passes with 0 violations
    sig_clean = np.zeros_like(t)
    sig_clean[: sr * 2] = 0.22 * np.sin(2 * np.pi * 220.0 * t[: sr * 2])
    clean_wav = tmp_path / "ref_clean_ok.wav"
    with wave.open(str(clean_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((sig_clean * 32767.0).astype(np.int16).tobytes())

    _, ok_violations = audit_voice_references(
        [clean_wav],
        rvc_routes={"SPEAKER_A": ("rvc", "full_model_48k")},
        rvc_dataset_seconds={"full_model_48k": 620.0},
    )
    assert ok_violations == []


def test_ffmpeg_loudnorm_192khz_sample_rate_and_pre_apad_guards() -> None:
    safe_af = build_clip_loudnorm_filter(target_lufs=-18.0, sample_rate_hz=48000, post_pad_sec=0.75)
    assert_safe_loudnorm_filtergraph(safe_af)

    with pytest.raises(ValueError, match="LOUDNORM_192KHZ_ATRIM_TRUNCATION"):
        assert_safe_loudnorm_filtergraph("highpass=f=85,loudnorm=I=-18:TP=-1.5:LRA=7,atrim=end_sample=96000")

    with pytest.raises(ValueError, match="PRE_LOUDNORM_APAD_INFLATION_BAN"):
        assert_safe_loudnorm_filtergraph("highpass=f=85,apad=pad_dur=2.0,loudnorm=I=-18:TP=-1.5:LRA=7,aresample=48000")


def test_acoustic_stutter_detector_catches_collapsed_word_pickup_and_dead_air(tmp_path: Path) -> None:
    sr = 48000
    # 1. Collapsed 6-attack stutter on single ASR token ("conf-fr-t-t-confront")
    stut_sig = np.zeros(sr * 4, dtype=np.float32)
    for b_i in range(6):
        i0 = int((0.55 + b_i * 0.27) * sr)
        i1 = i0 + int(0.13 * sr)
        t_seg = np.arange(i1 - i0) / float(sr)
        stut_sig[i0:i1] = 0.24 * np.sin(2 * np.pi * 210.0 * t_seg)
    stut_wav = tmp_path / "collapsed_stutter.wav"
    with wave.open(str(stut_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((stut_sig * 32767.0).astype(np.int16).tobytes())

    v_collapsed = detect_clip_acoustic_stutter(stut_wav, [{"w": "confront", "s": 0.50, "e": 2.35}])
    assert any(v["rule"] == "COLLAPSED_WORD_STUTTER" for v in v_collapsed)

    # 2. Pickup consonant bursts in inter-word gap + mid-line dead-air freeze
    gap_sig = np.zeros(sr * 5, dtype=np.float32)
    for start_s, dur_s in ((0.20, 0.30), (0.72, 0.05), (0.86, 0.05), (1.10, 0.35), (3.40, 0.35)):
        i0 = int(start_s * sr)
        i1 = i0 + int(dur_s * sr)
        gap_sig[i0:i1] = 0.20 * np.sin(2 * np.pi * 220.0 * (np.arange(i1 - i0) / float(sr)))
    gap_wav = tmp_path / "pickup_and_freeze.wav"
    with wave.open(str(gap_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((gap_sig * 32767.0).astype(np.int16).tobytes())

    v_gap = detect_clip_acoustic_stutter(
        gap_wav,
        [
            {"w": "please", "s": 0.20, "e": 0.50},
            {"w": "check", "s": 1.10, "e": 1.45},
            {"w": "now", "s": 3.40, "e": 3.75},
        ],
    )
    gap_rules = {v["rule"] for v in v_gap}
    assert "PICKUP_CONSONANT_STUTTER" in gap_rules
    assert "MID_LINE_DEAD_AIR_FREEZE" in gap_rules

    # 3. Clean speech with leading silence on word 0 -> 0 false positives
    clean_sig = np.zeros(sr * 2, dtype=np.float32)
    t_sm = np.arange(int(0.42 * sr)) / float(sr)
    clean_sig[int(0.60 * sr) : int(1.02 * sr)] = 0.22 * np.sin(2 * np.pi * 210.0 * t_sm)
    clean_wav = tmp_path / "smooth_speech.wav"
    with wave.open(str(clean_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((clean_sig * 32767.0).astype(np.int16).tobytes())

    assert detect_clip_acoustic_stutter(clean_wav, [{"w": "confront", "s": 0.00, "e": 1.04}]) == []
