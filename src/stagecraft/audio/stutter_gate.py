"""Deterministic Acoustic Anti-Stutter & Mid-Clip Dead-Air Freeze Gate.

ASR models (including Whisper large-v3-turbo) routinely collapse multi-attack syllable stutters
(`"conf-fr-t-t-confront"`) into a single clean word token (`"confront"`). This gate inspects
`25 ms` RMS vocal envelopes inside and between ASR word timestamps to catch:
  1. `COLLAPSED_WORD_STUTTER`: single word spans exceeding syllable budget with multiple RMS re-attacks.
  2. `PICKUP_CONSONANT_STUTTER`: `>= 2` isolated consonant bursts inside inter-word pauses (`>= 0.38s`),
     skipping the initial `150 ms` fricative/sibilant decay tail after a preceding word.
  3. `MID_LINE_DEAD_AIR_FREEZE`: intra-clip pauses exceeding `max_mid_pause_sec` (`1.55s` default).
"""

from __future__ import annotations

import re
import subprocess
import wave
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np


def detect_clip_acoustic_stutter(
    media_path: Path,
    whisper_words: Sequence[Mapping[str, Any]],
    max_mid_pause_sec: float = 1.55,
    ffmpeg_bin: str = "ffmpeg",
) -> list[dict[str, Any]]:
    """Inspect mono PCM vocal envelopes alongside ASR word timestamps for hidden stutters and dead-air freezes."""
    if not whisper_words or not media_path.is_file():
        return []

    if media_path.suffix.lower() == ".wav":
        with wave.open(str(media_path), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
            if ch > 1:
                pcm = pcm.reshape(-1, ch).mean(axis=1)
    else:
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(media_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "s16le",
                "-",
            ],
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            return []
        sr = 16000
        pcm = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0

    if len(pcm) < sr // 4:
        return []

    win = max(128, int(0.025 * sr))
    hop = max(64, win // 2)

    def _count_attacks_and_active_span(t0: float, t1: float) -> tuple[int, float, float]:
        i0 = max(0, int(round(t0 * sr)))
        i1 = min(len(pcm), int(round(t1 * sr)))
        seg = pcm[i0:i1]
        if len(seg) < win * 2:
            return 1, max(0.0, t1 - t0), 0.0
        env = np.array(
            [float(np.sqrt(np.mean(seg[k : k + win] ** 2))) for k in range(0, len(seg) - win + 1, hop)]
        )
        peak = float(np.max(np.abs(seg)))
        p70 = float(np.percentile(env, 70))
        dip_thr = max(0.014, p70 * 0.34)
        act_thr = max(0.008, p70 * 0.14)
        above_dip = (env > dip_thr).astype(int)
        above_act = (env > act_thr).astype(int)
        if not np.any(above_act):
            return 0, 0.0, peak
        idx_on = np.where(above_act == 1)[0]
        active_span = float((idx_on[-1] - idx_on[0] + 1) * hop + win) / float(sr)
        attacks = int(np.sum((above_dip[1:] == 1) & (above_dip[:-1] == 0))) + (1 if above_dip[0] == 1 else 0)
        return attacks, active_span, peak

    violations: list[dict[str, Any]] = []
    for idx, word_entry in enumerate(whisper_words):
        wtxt = str(word_entry.get("w") or word_entry.get("word") or "").strip()
        ws = float(word_entry.get("s") if "s" in word_entry else word_entry.get("start", 0.0))
        we = float(word_entry.get("e") if "e" in word_entry else word_entry.get("end", ws))
        raw_span = we - ws

        syl = max(1, len(re.findall(r"[aeiouyAEIOUY]+", re.sub(r"[^A-Za-z]", "", wtxt))))
        if re.search(r"\d", wtxt):
            n_dig = len(re.findall(r"\d", wtxt))
            syl = max(syl, 3, int(round(1.3 * n_dig)) + (1 if wtxt.rstrip(".,!?").lower().endswith("s") else 0))

        attacks, active_dur, _ = _count_attacks_and_active_span(ws, we)
        max_clean_dur = max(0.88, 0.30 * syl + 0.32)
        is_non_initial_stretch = idx > 0 and raw_span >= max(1.22, 0.36 * syl + 0.48)
        if (
            (active_dur >= max_clean_dur and attacks >= syl + 2)
            or (active_dur >= 1.02 and attacks >= max(3, syl + 1))
            or (active_dur >= 1.32 and attacks >= 2)
            or is_non_initial_stretch
        ):
            violations.append(
                {
                    "rule": "COLLAPSED_WORD_STUTTER",
                    "word": wtxt,
                    "t_start": round(ws, 2),
                    "t_end": round(we, 2),
                    "active_dur_s": round(max(active_dur, raw_span if idx > 0 else active_dur), 2),
                    "attacks": attacks,
                    "detail": f"Stutter on '{wtxt}' ({ws:.2f}-{we:.2f}s, active={active_dur:.2f}s, attacks={attacks}).",
                }
            )

        if idx > 0:
            prev_word = whisper_words[idx - 1]
            prev_e = float(prev_word.get("e") if "e" in prev_word else prev_word.get("end", ws))
            gap = ws - prev_e
            if gap >= max_mid_pause_sec:
                violations.append(
                    {
                        "rule": "MID_LINE_DEAD_AIR_FREEZE",
                        "word": wtxt,
                        "gap_s": round(gap, 2),
                        "detail": f"Mid-clip dead-air freeze ({gap:.2f}s > {max_mid_pause_sec:.2f}s) before '{wtxt}'.",
                    }
                )
            elif gap >= 0.38:
                g_att, _, g_pk = _count_attacks_and_active_span(prev_e + 0.15, ws - 0.04)
                if g_att >= 2 and g_pk >= 0.08:
                    violations.append(
                        {
                            "rule": "PICKUP_CONSONANT_STUTTER",
                            "word": wtxt,
                            "gap_s": round(gap, 2),
                            "attacks": g_att,
                            "detail": f"Consonant pickup stutter ({g_att} bursts, pk={g_pk:.2f}) before '{wtxt}'.",
                        }
                    )

    return violations
