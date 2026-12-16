"""Broadcast Multi-Camera Dialogue Cinematography & 180-Degree Continuity Auditor."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from stagecraft.schemas.manifest import (
    CameraSide,
    ConditioningMode,
    EpisodeManifest,
    ScreenDirection,
    ShotTask,
)


@dataclass
class Audit180Report:
    """Structured report emitted by `audit_episode_dialogue_180`."""

    episode_id: str
    passed: bool
    shots_audited: int
    rigs_verified_on_disk: int = 0
    violations: list[dict[str, Any]] = field(default_factory=list)


def _is_valid_multicam_scale_cut(rig_a: str, rig_b: str) -> bool:
    """Permit same-speaker cuts ONLY when accompanied by an authentic focal-scale jump (MCU/OTS <-> Tight)."""
    if not rig_a or not rig_b or rig_a == rig_b:
        return False
    a_low, b_low = rig_a.lower(), rig_b.lower()
    is_med_a = any(k in a_low for k in ("_mcu", "_ots", "_wide", "_med"))
    is_tgt_a = any(k in a_low for k in ("_tight", "_cu", "_close"))
    is_med_b = any(k in b_low for k in ("_mcu", "_ots", "_wide", "_med"))
    is_tgt_b = any(k in b_low for k in ("_tight", "_cu", "_close"))
    return (is_med_a and is_tgt_b) or (is_tgt_a and is_med_b)


def _rig_identifier(shot: ShotTask) -> str:
    if shot.rig_stem:
        return shot.rig_stem
    if shot.first_frame:
        return Path(shot.first_frame).stem
    if shot.references:
        return Path(shot.references[0]).stem
    return ""


def audit_episode_dialogue_180(
    manifest: EpisodeManifest,
    base_dir: Path | None = None,
    require_files_on_disk: bool = False,
) -> Audit180Report:
    """Verify the 8 Laws of Broadcast Dialogue Cinematography across an `EpisodeManifest`."""
    violations: list[dict[str, Any]] = []
    shared_two_shots = set(manifest.shared_two_shot_rigs)
    valid_cross_looks = {
        (z, p.value, a.value) for z, p, a in manifest.valid_cross_zone_looks
    }
    rigs_checked = 0

    def _resolve(path_str: str | None) -> Path | None:
        if not path_str:
            return None
        p = Path(path_str)
        return p if p.is_absolute() or base_dir is None else (base_dir / p)

    # 1. Optional on-disk rig geometry & resolution checks
    seen_rigs: set[Path] = set()
    for shot in manifest.shots:
        for attr_name, path_val in (("first_frame", shot.first_frame), ("last_frame", shot.last_frame)):
            rp = _resolve(path_val)
            if rp is None:
                continue
            if not rp.is_file():
                if require_files_on_disk:
                    violations.append(
                        {
                            "rule": f"MISSING_{attr_name.upper()}_RIG",
                            "shot_id": shot.shot_id,
                            "detail": f"{attr_name} missing on disk: {rp}",
                        }
                    )
                continue
            if rp not in seen_rigs:
                seen_rigs.add(rp)
                with Image.open(rp) as im:
                    w, h = im.size
                if (w, h) not in {
                    (manifest.native_width, manifest.native_height),
                    (manifest.master_width, manifest.master_height),
                }:
                    violations.append(
                        {
                            "rule": "RIG_ASPECT_MISMATCH",
                            "shot_id": shot.shot_id,
                            "detail": f"Rig '{rp.name}' has resolution {w}x{h} (expected 1344x768 or 2560x1440).",
                        }
                    )
                rigs_checked += 1

    # 2. Sequence-level 180-degree, seating, occupancy, gaze-ref, and jump-cut laws
    shots = manifest.shots
    for i, cur in enumerate(shots):
        sid = cur.shot_id
        zone_cfg = manifest.zones.get(cur.zone)
        slots = zone_cfg.slots_left_to_right if zone_cfg else []
        slot_idx = {ch: idx for idx, ch in enumerate(slots)}
        room_x = zone_cfg.room_x if zone_cfg else {}
        cam_side = zone_cfg.camera_side if zone_cfg else {}

        # Law 1A: Invariant left-to-right 3D seating order
        vis_slots = cur.visible_slots_left_to_right
        if vis_slots and room_x:
            known = [ch for ch in vis_slots if ch in room_x]
            sides = {cam_side.get(ch, CameraSide.NORTH) for ch in known}
            if len(sides) == 1 and known:
                side_dir = next(iter(sides))
                coords = [(-room_x[ch] if side_dir == CameraSide.SOUTH else room_x[ch]) for ch in known]
                if coords != sorted(coords) or len(known) != len(set(known)):
                    violations.append(
                        {
                            "rule": "SEATING_SLOT_INVARIANCE",
                            "shot_id": sid,
                            "detail": f"Visible order {vis_slots} violates {side_dir}-camera room_x seating in '{cur.zone}'.",
                        }
                    )
        elif vis_slots and slots:
            known = [ch for ch in vis_slots if ch in slot_idx]
            indices = [slot_idx[ch] for ch in known]
            if indices != sorted(indices) or len(indices) != len(set(known)):
                violations.append(
                    {
                        "rule": "SEATING_SLOT_INVARIANCE",
                        "shot_id": sid,
                        "detail": f"Visible order {vis_slots} violates canonical seating {slots} in '{cur.zone}'.",
                    }
                )

        # Law 1B: Chapter stand/lectern occupancy clone ban
        vacated = set(cur.vacated_table_actors)
        if cur.active_stand_actor:
            vacated.add(cur.active_stand_actor)
        if vacated and vis_slots:
            cloned = [ch for ch in vis_slots if ch in vacated]
            if cloned:
                violations.append(
                    {
                        "rule": "CHAPTER_OCCUPANCY_CLONE_BAN",
                        "shot_id": sid,
                        "detail": f"Cloned actor(s) {cloned} seated at table while active at stand/lectern.",
                    }
                )

        # Law 2: Multi-target eyeline vector & reference gaze alignment
        actor = cur.on_screen_actor or cur.speaker
        target = cur.target
        has_valid_neighbor_look = False

        if target and actor and ((room_x and actor in room_x) or (slots and actor in slot_idx)):
            if target == "CAM":
                if cur.arrow_dir != ScreenDirection.CAMERA:
                    violations.append(
                        {
                            "rule": "MULTI_TARGET_EYELINE_VECTOR",
                            "shot_id": sid,
                            "detail": f"{actor} addresses CAM but arrow_dir is '{cur.arrow_dir.value}'.",
                        }
                    )
            elif target != actor and ((room_x and target in room_x) or (not room_x and target in slot_idx)):
                if room_x:
                    actor_cam = cam_side.get(actor, CameraSide.NORTH)
                    if actor_cam == CameraSide.SOUTH:
                        expected = ScreenDirection.RIGHT if room_x[target] < room_x[actor] else ScreenDirection.LEFT
                    else:
                        expected = ScreenDirection.RIGHT if room_x[target] > room_x[actor] else ScreenDirection.LEFT
                else:
                    expected = ScreenDirection.LEFT if slot_idx[target] < slot_idx[actor] else ScreenDirection.RIGHT

                has_valid_neighbor_look = True
                if cur.arrow_dir != expected:
                    violations.append(
                        {
                            "rule": "MULTI_TARGET_EYELINE_VECTOR",
                            "shot_id": sid,
                            "detail": f"{actor} -> {target} in '{cur.zone}' requires arrow_dir='{expected.value}', got '{cur.arrow_dir.value}'.",
                        }
                    )
                if cur.rig_gaze_dir and cur.rig_gaze_dir not in (expected, ScreenDirection.TWO_SHOT):
                    violations.append(
                        {
                            "rule": "MULTI_TARGET_EYELINE_VECTOR",
                            "shot_id": sid,
                            "detail": f"Rig gaze '{cur.rig_gaze_dir.value}' conflicts with required '{expected.value}'.",
                        }
                    )
                if cur.rig_gaze_dir != ScreenDirection.TWO_SHOT:
                    for ref_p in cur.references:
                        stem_low = Path(ref_p).stem.lower()
                        if expected == ScreenDirection.LEFT and "_right" in stem_low:
                            violations.append(
                                {
                                    "rule": "GAZE_REF_MISMATCH",
                                    "shot_id": sid,
                                    "detail": f"Left-gazing shot '{sid}' feeds right-gazing reference '{Path(ref_p).name}'.",
                                }
                            )
                        elif expected == ScreenDirection.RIGHT and "_left" in stem_low:
                            violations.append(
                                {
                                    "rule": "GAZE_REF_MISMATCH",
                                    "shot_id": sid,
                                    "detail": f"Right-gazing shot '{sid}' feeds left-gazing reference '{Path(ref_p).name}'.",
                                }
                            )

        # Law 3: Unexplained outward wall-stare ban
        if (
            cur.screen_pos in (ScreenDirection.LEFT, ScreenDirection.RIGHT)
            and cur.arrow_dir == cur.screen_pos
            and not has_valid_neighbor_look
            and (cur.zone, cur.screen_pos.value, cur.arrow_dir.value) not in valid_cross_looks
        ):
            violations.append(
                {
                    "rule": "OUTWARD_WALL_STARE",
                    "shot_id": sid,
                    "detail": f"{actor} at screen '{cur.screen_pos.value}' looks outward '{cur.arrow_dir.value}' toward frame edge.",
                }
            )

        if i == len(shots) - 1:
            continue

        nxt = shots[i + 1]
        rig_cur = _rig_identifier(cur)
        rig_nxt = _rig_identifier(nxt)

        # Law 4: Continuous single-angle exchanges require FL2VA bridges (never hard-cut two Ref2VA clips)
        if (
            cur.render_mode == ConditioningMode.TOMATER_REF2VA
            and nxt.render_mode == ConditioningMode.TOMATER_REF2VA
            and rig_cur
            and rig_cur == rig_nxt
            and (cur.is_voiceover or nxt.is_voiceover or cur.is_silent or nxt.is_silent)
        ):
            violations.append(
                {
                    "rule": "CONTINUOUS_SHOT_NEEDS_FL2VA_BRIDGE",
                    "shot_id": nxt.shot_id,
                    "detail": (
                        f"Hard cut between identical Ref2VA setup '{rig_cur}' ({cur.shot_id} -> {nxt.shot_id}); "
                        "insert a pixel-locked CONTINUOUS_FL2VA_BRIDGE."
                    ),
                }
            )

        # Law 5: Consecutive on-camera same-speaker jump-cut ban
        if (
            cur.speaker not in ("NONE", "")
            and cur.speaker == nxt.speaker
            and not cur.is_voiceover
            and not nxt.is_voiceover
            and not cur.is_silent
            and not nxt.is_silent
            and not _is_valid_multicam_scale_cut(rig_cur, rig_nxt)
        ):
            violations.append(
                {
                    "rule": "SAME_SPEAKER_JUMP_CUT",
                    "shot_id": nxt.shot_id,
                    "detail": (
                        f"Back-to-back on-camera speaking shots by '{cur.speaker}' ({cur.shot_id} -> {nxt.shot_id}) "
                        "without listener reaction, prop insert, or MCU/Tight scale jump."
                    ),
                }
            )
        elif (
            rig_cur
            and rig_cur == rig_nxt
            and rig_cur not in shared_two_shots
            and cur.continuous_group is None
            and nxt.continuous_group is None
        ):
            violations.append(
                {
                    "rule": "IDENTICAL_RIG_JUMP_CUT",
                    "shot_id": nxt.shot_id,
                    "detail": f"Consecutive shots {cur.shot_id} -> {nxt.shot_id} share identical single rig '{rig_cur}'.",
                }
            )

    return Audit180Report(
        episode_id=manifest.episode_id,
        passed=len(violations) == 0,
        shots_audited=len(manifest.shots),
        rigs_verified_on_disk=rigs_checked,
        violations=violations,
    )
