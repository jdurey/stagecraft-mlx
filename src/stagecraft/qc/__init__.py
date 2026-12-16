"""Pre-flight worker/asset hygiene gates and post-render OpenCV visual continuity QA."""

from stagecraft.qc.clip_cv import check_visual_continuity_cv
from stagecraft.qc.preflight import (
    audit_headless_torso_cards,
    audit_prores_cache_freshness,
    audit_worker_code_hygiene,
    check_rig_corner_vignette,
)

__all__ = [
    "audit_headless_torso_cards",
    "audit_prores_cache_freshness",
    "audit_worker_code_hygiene",
    "check_rig_corner_vignette",
    "check_visual_continuity_cv",
]
