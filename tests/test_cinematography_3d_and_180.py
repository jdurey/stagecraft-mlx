"""Tests for 3D pinhole projection, neck-turn reciprocity, straight-table V-kink math, kinematics, and 180-degree audit."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from stagecraft.cinematography.audit_180 import audit_episode_dialogue_180
from stagecraft.cinematography.eyeline_drawer import (
    OnFrameGazeVector,
    OverheadActorSpec,
    OverheadRaySpec,
    ShotEyelineSpec,
    render_onframe_eyeline_storyboard,
    render_overhead_eyeline_blueprint,
)
from stagecraft.cinematography.geometry_3d import (
    actor_face_resolvable_in_lens,
    audit_layer1_kinematics,
    clamp_state_swap_outside_roi,
    verify_neck_turn_reciprocity,
    verify_straight_table_eye_level,
)
from stagecraft.schemas.manifest import (
    ActorPose3D,
    Camera3DSpec,
    CameraSide,
    ConditioningMode,
    EpisodeManifest,
    PostureType,
    ScreenDirection,
    ShotTask,
    ZoneSpec,
)

EXAMPLE_MANIFEST = Path(__file__).resolve().parents[1] / "examples" / "studio_dialogue_manifest.json"


def test_example_manifest_passes_180_and_kinematics_cleanly() -> None:
    manifest = EpisodeManifest.model_validate_json(EXAMPLE_MANIFEST.read_text(encoding="utf-8"))
    rep_180 = audit_episode_dialogue_180(manifest)
    assert rep_180.passed is True, f"Unexpected 180 violations: {rep_180.violations}"

    rep_kin = audit_layer1_kinematics(manifest)
    assert rep_kin["passed"] is True, f"Unexpected kinematic violations: {rep_kin['violations']}"


def test_pinhole_frustum_resolvability_and_telephoto_distance_gate() -> None:
    cam = Camera3DSpec(cam_id="cam_85", pos=(0.0, -2.5, 1.22), look=(0.0, 0.0, 1.21), lens_mm=85.0)
    shot = ShotTask(
        shot_id="s_pin",
        zone="Z1",
        render_mode=ConditioningMode.HYBRID_FL2VA,
        frames=97,
        first_frame="rig.png",
        actors_3d={
            "FRONT_CENTER": ActorPose3D(pos=(0.0, 0.0), posture=PostureType.SIT),
            "OFF_FRAME_LEFT": ActorPose3D(pos=(-3.5, 0.0), posture=PostureType.SIT),
            "TOO_FAR_BACKGROUND": ActorPose3D(pos=(0.0, 7.5), posture=PostureType.SIT),
        },
        prompt="Seated medium shot. <d>[English] Checking camera frustum bounds.</d>",
    )
    assert actor_face_resolvable_in_lens(shot, cam, "FRONT_CENTER") is True
    assert actor_face_resolvable_in_lens(shot, cam, "OFF_FRAME_LEFT") is False
    assert actor_face_resolvable_in_lens(shot, cam, "TOO_FAR_BACKGROUND") is False


def test_anatomical_neck_turn_reciprocity_law() -> None:
    # Speaker A faces East (0 deg) and turns anatomical LEFT (+25 deg -> 25 deg)
    # Speaker B faces West (180 deg) and turns anatomical LEFT (+25 deg -> -155 deg)
    ok_same, _ = verify_neck_turn_reciprocity(0.0, 25.0, 180.0, -155.0)
    assert ok_same is True

    # Broken reciprocity: A turns anatomical LEFT (+25 deg) while B turns anatomical RIGHT (-25 deg -> 155 deg)
    ok_opp, _ = verify_neck_turn_reciprocity(0.0, 25.0, 180.0, 155.0)
    assert ok_opp is False


def test_straight_table_pinhole_vkink_slope_law() -> None:
    # High pitch (-20 deg) at 40 deg diagonal yaw creates severe >12 deg table tilt (26 deg V-kink across reverse cuts)
    ok_high, tilt_high = verify_straight_table_eye_level(camera_pitch_deg=-20.0, camera_yaw_deg=40.0)
    assert ok_high is False and tilt_high > 12.0

    # Low seated eye-level (-1.5 deg pitch) keeps tabletop within <= 2.0 deg of horizontal
    ok_low, tilt_low = verify_straight_table_eye_level(camera_pitch_deg=-1.5, camera_yaw_deg=40.0)
    assert ok_low is True and tilt_low <= 2.0


def test_clamp_state_swap_maintains_exact_zero_mse_outside_roi() -> None:
    rng = np.random.default_rng(7)
    base = rng.integers(20, 220, size=(200, 300, 3), dtype=np.uint8)
    edited = np.full_like(base, 250)  # Global unwanted shift outside ROI
    roi = (80, 50, 180, 140)
    clamped = clamp_state_swap_outside_roi(base, edited, roi, feather_px=8)

    outside_mask = np.ones((200, 300), dtype=bool)
    outside_mask[50:140, 80:180] = False
    mse_outside = float(np.mean((clamped[outside_mask].astype(np.float64) - base[outside_mask].astype(np.float64)) ** 2))
    assert mse_outside == 0.0


def test_180_auditor_catches_seating_swap_clone_gaze_mismatch_and_jump_cuts() -> None:
    bad_manifest = EpisodeManifest(
        episode_id="ep_violations",
        title="Violation Matrix",
        zones={
            "Z_COURT": ZoneSpec(
                zone_id="Z_COURT",
                slots_left_to_right=["COUNSEL_A", "COUNSEL_B", "JUDGE"],
                room_x={"COUNSEL_A": 2.0, "COUNSEL_B": 0.8, "JUDGE": -1.8},
                camera_side={
                    "COUNSEL_A": CameraSide.SOUTH,
                    "COUNSEL_B": CameraSide.SOUTH,
                    "JUDGE": CameraSide.SOUTH,
                },
            )
        },
        shots=[
            ShotTask(
                shot_id="s1",
                zone="Z_COURT",
                cam_id="cam_table",
                render_mode=ConditioningMode.HYBRID_FL2VA,
                frames=109,
                speaker="COUNSEL_A",
                on_screen_actor="COUNSEL_A",
                target="JUDGE",
                screen_pos=ScreenDirection.LEFT,
                arrow_dir=ScreenDirection.LEFT,  # Wrong! COUNSEL_A (x=2.0) -> JUDGE (x=-1.8) from SOUTH needs 'R'
                first_frame="rig_table.png",
                visible_slots_left_to_right=["COUNSEL_B", "COUNSEL_A"],  # Swapped seating order!
                active_stand_actor="COUNSEL_B",  # Cloned at stand AND table!
                actors_3d={"COUNSEL_A": ActorPose3D(pos=(0.0, 0.0), posture=PostureType.SIT)},
                prompt="Seated table two-shot. <d>[English] We object to the exhibit.</d>",
            ),
            ShotTask(
                shot_id="s2",
                zone="Z_COURT",
                cam_id="cam_table",  # Back-to-back camera jump cut!
                render_mode=ConditioningMode.TOMATER_REF2VA,
                frames=109,
                speaker="COUNSEL_A",  # Same-speaker jump cut without scale change!
                on_screen_actor="COUNSEL_A",
                target="JUDGE",
                screen_pos=ScreenDirection.LEFT,
                arrow_dir=ScreenDirection.RIGHT,
                rig_stem="rig_table",
                references=[
                    "plate_west.jpg",
                    "counsel_a_face_left.jpg",  # Wrong gaze ref (_left fed into R-gazing shot)!
                    "counsel_a_torso.jpg",
                ],
                third_person_aside_about="JUDGE",
                actors_3d={
                    "COUNSEL_A": ActorPose3D(pos=(9.0, 0.0), posture=PostureType.STAND),  # Teleported 9m + instant stand!
                    "JUDGE": ActorPose3D(pos=(9.5, 0.0), posture=PostureType.SIT),  # Within 0.5m earshot!
                },
                prompt="Single shot facing right. <d>[English] Nobody noticed the ledger.</d>",
            ),
        ],
    )

    rep_180 = audit_episode_dialogue_180(bad_manifest)
    rules_180 = {v["rule"] for v in rep_180.violations}
    assert "SEATING_SLOT_INVARIANCE" in rules_180
    assert "CHAPTER_OCCUPANCY_CLONE_BAN" in rules_180
    assert "MULTI_TARGET_EYELINE_VECTOR" in rules_180
    assert "GAZE_REF_MISMATCH" in rules_180
    assert "SAME_SPEAKER_JUMP_CUT" in rules_180

    rep_kin = audit_layer1_kinematics(bad_manifest)
    rules_kin = {v["rule"] for v in rep_kin["violations"]}
    assert "BACK_TO_BACK_CAMERA_JUMP_CUT" in rules_kin
    assert "ACTOR_TELEPORT_SPEED_EXCEEDED" in rules_kin
    assert "THIRD_PERSON_ASIDE_WITHIN_EARSHOT" in rules_kin


def test_eyeline_blueprint_and_storyboard_drawers(tmp_path: Path) -> None:
    bp = render_overhead_eyeline_blueprint(
        "ZONE 1 STUDIO PANEL",
        actors=[
            OverheadActorSpec("GUEST_A", 320, 250, 35.0),
            OverheadActorSpec("HOST", 980, 260, 145.0),
        ],
        rays=[OverheadRaySpec("GUEST_A", "HOST", label="180-deg sightline")],
        out_path=tmp_path / "OVERHEAD_EYELINES.png",
    )
    assert bp.is_file() and bp.stat().st_size > 10_000

    sb = render_onframe_eyeline_storyboard(
        shots=[
            ShotEyelineSpec(
                shot_id="s01",
                title="Host MCU -> Guest A",
                rig_path=tmp_path / "nonexistent_placeholder.png",
                vectors=[OnFrameGazeVector("HOST", (820, 260), (260, 275), "HOST looks Screen-Left")],
            )
        ],
        out_path=tmp_path / "STORYBOARD_WITH_EYELINES.jpg",
    )
    assert sb.is_file() and sb.stat().st_size > 10_000
