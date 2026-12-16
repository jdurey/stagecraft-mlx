"""Tests for Pydantic v2 EpisodeManifest, Two-Tier Conditioning rules, and prompt hygiene firewall."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from stagecraft.schemas.manifest import (
    CharacterVoiceSpec,
    ConditioningMode,
    EpisodeManifest,
    RvcMode,
    ShotTask,
)

EXAMPLE_MANIFEST = Path(__file__).resolve().parents[1] / "examples" / "studio_dialogue_manifest.json"


def test_example_studio_manifest_validates_cleanly() -> None:
    manifest = EpisodeManifest.model_validate_json(EXAMPLE_MANIFEST.read_text(encoding="utf-8"))
    assert manifest.episode_id == "ep01_studio_panel"
    assert manifest.delivery_fps == 60
    assert len(manifest.shots) == 6


def test_tomater_ref2va_rejects_first_frame_or_wrong_ref_count() -> None:
    with pytest.raises(ValidationError, match="TOMATER_REF2VA_FIRST_FRAME_MUST_BE_NULL"):
        ShotTask(
            shot_id="s_bad_tom1",
            zone="Z1",
            render_mode=ConditioningMode.TOMATER_REF2VA,
            frames=97,
            first_frame="rig.png",
            references=["a.jpg", "b.jpg", "c.jpg"],
            prompt="Chest-up single. <d>[English] Hello there.</d>",
        )

    with pytest.raises(ValidationError, match="TOMATER_REF2VA_INGREDIENT_LOCK"):
        ShotTask(
            shot_id="s_bad_tom2",
            zone="Z1",
            render_mode=ConditioningMode.TOMATER_REF2VA,
            frames=97,
            references=["a.jpg", "b.jpg"],
            prompt="Chest-up single. <d>[English] Hello there.</d>",
        )


def test_hybrid_fl2va_blocks_grey_reference_bleed_and_frozen_se_speech() -> None:
    with pytest.raises(ValidationError, match="FL2VA_GREY_REFERENCE_BLEED_BAN"):
        ShotTask(
            shot_id="s_bleed",
            zone="Z1",
            render_mode=ConditioningMode.HYBRID_FL2VA,
            frames=97,
            first_frame="rig_table.png",
            references=["face_cutout_808080.jpg"],
            prompt="Seated table shot. <d>[English] Check the report.</d>",
        )

    with pytest.raises(ValidationError, match="FROZEN_SE_SPEECH_CLAMP"):
        ShotTask(
            shot_id="s_frozen",
            zone="Z1",
            render_mode=ConditioningMode.HYBRID_FL2VA,
            frames=97,
            first_frame="rig_table.png",
            last_frame="rig_table.png",
            references=[],
            prompt="Seated table shot. <d>[English] Check the report.</d>",
        )


def test_continuous_fl2va_bridge_blocks_dialogue_tags() -> None:
    with pytest.raises(ValidationError, match="BRIDGE_DIALOGUE_TAG_BAN"):
        ShotTask(
            shot_id="s_bridge_bad",
            zone="Z1",
            render_mode=ConditioningMode.CONTINUOUS_FL2VA_BRIDGE,
            frames=85,
            first_frame="a_LAST.png",
            last_frame="b_FIRST.png",
            prompt="Host listens quietly. <d>[English] Accidental on-camera line.</d>",
        )


def test_prompt_hygiene_blocks_lens_tokens_closed_mouth_offcam_names_and_sparkles() -> None:
    with pytest.raises(ValidationError, match="PROMPT_LITERAL_LENS_TEXT_BAN"):
        ShotTask(
            shot_id="s_lens",
            zone="Z1",
            render_mode=ConditioningMode.HYBRID_FL2VA,
            frames=97,
            first_frame="rig.png",
            prompt="Shot on 85mm T2.2 cinema lens. <d>[English] Good morning.</d>",
        )

    with pytest.raises(ValidationError, match="SPEAKING_PROMPT_CLOSED_MOUTH_BAN"):
        ShotTask(
            shot_id="s_mouth",
            zone="Z1",
            render_mode=ConditioningMode.HYBRID_FL2VA,
            frames=97,
            first_frame="rig.png",
            prompt="Two actors seated with closed mouths. <d>[English] Good morning.</d>",
        )

    with pytest.raises(ValidationError, match="OFF_CAMERA_TARGET_MIDCLIP_CUT_BAN"):
        ShotTask(
            shot_id="s_offcam",
            zone="Z1",
            render_mode=ConditioningMode.HYBRID_FL2VA,
            frames=97,
            first_frame="rig.png",
            prompt="Speaker leans forward gesturing toward Marcus. <d>[English] Listen closely.</d>",
        )

    with pytest.raises(ValidationError, match="MUNDANE_PROP_SPARKLE_GROUNDING_GATE"):
        ShotTask(
            shot_id="s_PROP_clipboard",
            zone="Z1",
            render_mode=ConditioningMode.HYBRID_FL2VA,
            frames=57,
            first_frame="rig_prop_clipboard.png",
            is_silent=True,
            prompt="Macro close-up of a brass clipboard on a wooden desk.",
        )


def test_syllable_rate_rush_and_underfit_rvc_floors() -> None:
    with pytest.raises(ValidationError, match="SYLLABLE_RATE_RUSH_AND_TRUNCATION_BAN"):
        ShotTask(
            shot_id="s_rush",
            zone="Z1",
            render_mode=ConditioningMode.HYBRID_FL2VA,
            frames=45,
            first_frame="rig.png",
            prompt="Tight shot. <d>[English] Unquestionably the entire administrative investigation discovered seven unauthorized financial transactions yesterday afternoon.</d>",
        )

    with pytest.raises(ValidationError, match="UNDERFIT_TINY_RVC_MODEL_BAN"):
        CharacterVoiceSpec(
            character_id="GUEST_X",
            voice_ref_wav="guest_x.wav",
            rvc_mode=RvcMode.RVC,
            rvc_model_name="tiny_35s_model",
            rvc_dataset_seconds=35.0,
        )
