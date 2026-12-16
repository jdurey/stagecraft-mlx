"""Zero-Delete Outtake & Blooper Vault Router.

Preserves 100% of vocal slurs, visual ghosts, and superseded alternate takes with sidecar JSON
provenance rather than calling `.unlink()` on rejected media artifacts.
"""

from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path
from typing import Any

_VISUAL_TOKENS = (
    "wall_ghost",
    "ghost",
    "camera_drift",
    "scene_drift",
    "grey_bleed",
    "dyn_vignette",
    "stray_sparkles",
    "closed_mouth",
    "mid_cut",
    "eyeline",
    "visual",
)

_AUDIO_TOKENS = (
    "coverage",
    "proper_noun",
    "babble",
    "stutter",
    "hallucination",
    "prompt_leak",
    "tail_cutoff",
    "f0_gender",
    "kv_rescue",
    "audio",
    "blooper",
)


def classify_reject_category(reason: str) -> str:
    """Classify a QA rejection reason into canonical BTS vault subdirectories."""
    low = (reason or "").lower()
    if any(tok in low for tok in _VISUAL_TOKENS):
        return "02_visual_glitches_and_ghosts"
    if any(tok in low for tok in _AUDIO_TOKENS):
        return "01_audio_bloopers_and_slurs"
    return "03_alternate_and_superseded_takes"


def archive_rejected_take(
    src_media: Path | None,
    vault_root: Path,
    shot_id: str,
    reason: str,
    qa_meta: dict[str, Any] | None = None,
    speaker: str = "NONE",
    expected_text: str = "",
    min_bytes: int = 1024,
) -> Path | None:
    """Move a rejected or superseded take into `<vault_root>/<category>/` alongside a `.json` receipt."""
    if src_media is None or not src_media.is_file():
        return None
    if src_media.stat().st_size < min_bytes:
        return None

    category = classify_reject_category(reason)
    dest_dir = vault_root / category
    dest_dir.mkdir(parents=True, exist_ok=True)

    reason_slug = re.sub(r"[^A-Za-z0-9_]+", "_", reason or "alt_take")[:42].strip("_") or "alt_take"
    speaker_slug = re.sub(r"[^A-Za-z0-9]+", "", speaker or "NONE")[:12] or "NONE"
    stamp = time.strftime("%m%d_%H%M%S")
    ext = src_media.suffix or ".mp4"

    dest_path = dest_dir / f"{shot_id}__{speaker_slug}__{reason_slug}__{stamp}{ext}"
    idx = 1
    while dest_path.exists():
        dest_path = dest_dir / f"{shot_id}__{speaker_slug}__{reason_slug}__{stamp}_{idx}{ext}"
        idx += 1

    shutil.move(str(src_media), str(dest_path))
    receipt = dict(qa_meta or {})
    receipt.update(
        {
            "shot_id": shot_id,
            "speaker": speaker,
            "expected_text": expected_text,
            "vault_category": category,
            "vault_reason": reason,
            "archived_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    )
    dest_path.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return dest_path
