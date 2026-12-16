"""Broadcast DSP: ITU-R BS.1770-4 speech-gated loudness, <145 Hz pause-hum gate, FFmpeg sample-rate safety, and acoustic stutter detection."""

from stagecraft.audio.dsp import (
    assert_safe_loudnorm_filtergraph,
    audit_voice_references,
    build_clip_loudnorm_filter,
    k_weight_1d,
    measure_speech_lufs_and_peak,
    measure_wav_hum_and_peak,
)
from stagecraft.audio.stutter_gate import detect_clip_acoustic_stutter

__all__ = [
    "assert_safe_loudnorm_filtergraph",
    "audit_voice_references",
    "build_clip_loudnorm_filter",
    "detect_clip_acoustic_stutter",
    "k_weight_1d",
    "measure_speech_lufs_and_peak",
    "measure_wav_hum_and_peak",
]
