"""Strict Pydantic v2 schemas and Two-Tier Conditioning validators for Stagecraft-MLX episodes."""

from __future__ import annotations

import math
import re
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

_LENS_RE = re.compile(r"\b(?:\d{2,3}\s?mm|T\d(?:\.\d)?|f/\d+(?:\.\d+)?)\b", re.IGNORECASE)
_DIALOGUE_TAG_RE = re.compile(r"<d>(.*?)</d>", re.DOTALL)
_OFFCAM_TARGET_RE = re.compile(
    r"\b(?:toward|towards|across\s+(?:the\s+\w+\s+)?from|nods\s+to(?:ward)?|turns\s+to\s+confront)\s+"
    r"(?!(?:screen|the\s+(?:left|right|camera|door|window|front|curb|sidewalk|ceiling|floor)|his\s+(?:left|right)|her\s+(?:left|right)|camera)\b)"
    r"(?:his\s+teammates|her\s+teammates|[A-Z][a-z]{2,})"
)


class BroadcastFormat(StrEnum):
    """Master delivery cadence and grading lane rule."""

    FILM_24P = "24p_film"
    DAYTIME_60P_CRT = "60p_crt_daytime"


class ConditioningMode(StrEnum):
    """Locked shot-level conditioning decision table."""

    TOMATER_REF2VA = "TOMATER_REF2VA"
    HYBRID_FL2VA = "HYBRID_FL2VA"
    BOOKENDED_FL2VA = "BOOKENDED_FL2VA"
    CONTINUOUS_FL2VA_BRIDGE = "CONTINUOUS_FL2VA_BRIDGE"
    PIL_PROP_INSERT = "PIL_PROP_INSERT"
    VO_OVER_SILENT_CLIP = "VO_OVER_SILENT_CLIP"
    TIER3_VIGGLE_REMAKE = "TIER3_VIGGLE_REMAKE"
    TIER3_REFRAME_INPAINT = "TIER3_REFRAME_INPAINT"


class ScreenDirection(StrEnum):
    """Pure screen-space sightline alignment across the 180-degree axis."""

    LEFT = "L"
    RIGHT = "R"
    CAMERA = "CAM"
    TWO_SHOT = "2SHOT"


class CameraSide(StrEnum):
    """Which side of the room's 180-degree axis the camera pit sits on."""

    NORTH = "NORTH"
    SOUTH = "SOUTH"


class PostureType(StrEnum):
    """Actor physical posture for 3D eye-height projection and transition timing."""

    SIT = "sit"
    STAND = "stand"


class RvcMode(StrEnum):
    """Post-render vocal timbre conversion route."""

    RVC = "rvc"
    DENOISE_ONLY = "denoise_only"


def estimate_syllables(text: str) -> int:
    """Deterministic English syllable estimator for speech frame-budget verification."""
    words = re.findall(r"[A-Za-z]+", text.lower())
    total = 0
    for word in words:
        groups = re.findall(r"[aeiouy]+", word)
        count = len(groups)
        if word.endswith("e") and count > 1:
            count -= 1
        total += max(1, count)
    return total


class CharacterVoiceSpec(BaseModel):
    """Per-character dry -16.0 LUFS voice reference, cadence, and RVC routing metadata."""

    model_config = ConfigDict(extra="forbid")

    character_id: str
    height_m: float = Field(default=1.78, ge=1.10, le=2.40)
    voice_ref_wav: str
    ref_words_per_sec: float = Field(default=2.6, ge=1.2, le=5.0)
    rvc_mode: RvcMode = RvcMode.RVC
    rvc_model_name: str | None = None
    rvc_dataset_seconds: float = Field(default=600.0, ge=0.0)

    @model_validator(mode="after")
    def _enforce_rvc_floor(self) -> CharacterVoiceSpec:
        if self.rvc_mode == RvcMode.RVC and self.rvc_dataset_seconds < 300.0:
            raise ValueError(
                f"UNDERFIT_TINY_RVC_MODEL_BAN: Character '{self.character_id}' routed to RVC with only "
                f"{self.rvc_dataset_seconds:.0f}s training data (< 300s floor); use rvc_mode='denoise_only'."
            )
        return self


class ZoneSpec(BaseModel):
    """Canonical left-to-right seating/standing order and 3D room coordinates per zone."""

    model_config = ConfigDict(extra="forbid")

    zone_id: str
    slots_left_to_right: list[str] = Field(default_factory=list)
    room_x: dict[str, float] = Field(default_factory=dict)
    camera_side: dict[str, CameraSide] = Field(default_factory=dict)


class Camera3DSpec(BaseModel):
    """36x20.25mm full-frame 16:9 pinhole camera specification in meters."""

    model_config = ConfigDict(extra="forbid")

    cam_id: str
    pos: tuple[float, float, float]
    look: tuple[float, float, float]
    lens_mm: float = Field(default=85.0, ge=14.0, le=200.0)


class ActorPose3D(BaseModel):
    """Actor world XY position (meters), posture, and torso heading (degrees)."""

    model_config = ConfigDict(extra="forbid")

    pos: tuple[float, float]
    posture: PostureType = PostureType.SIT
    torso_yaw_deg: float = 0.0


class ShotTask(BaseModel):
    """Single shot contract binding spatial blocking, conditioning ingredients, and audio timing."""

    model_config = ConfigDict(extra="forbid")

    shot_id: str
    zone: str
    cam_id: str | None = None
    render_mode: ConditioningMode
    frames: int = Field(ge=16, le=345)
    seed: int = Field(default=101, ge=0)
    prompt: str

    speaker: str = "NONE"
    on_screen_actor: str | None = None
    target: str | None = None
    screen_pos: ScreenDirection = ScreenDirection.LEFT
    arrow_dir: ScreenDirection = ScreenDirection.RIGHT
    rig_gaze_dir: ScreenDirection | None = None

    first_frame: str | None = None
    last_frame: str | None = None
    references: list[str] = Field(default_factory=list)
    reference_audio: str | None = None
    vo_spoken_dialogue: str | None = None
    rig_stem: str | None = None
    chyron_png: str | None = None

    is_voiceover: bool = False
    is_silent: bool = False
    is_prop_insert: bool = False
    is_exterior: bool = False
    continuous_group: str | None = None
    allow_same_cam_state_cut: bool = False
    bridged_walk: bool = False

    visible_slots_left_to_right: list[str] = Field(default_factory=list)
    vacated_table_actors: list[str] = Field(default_factory=list)
    active_stand_actor: str | None = None
    third_person_aside_about: str | None = None
    actors_3d: dict[str, ActorPose3D] = Field(default_factory=dict)

    max_syllables_per_sec: float = Field(default=4.6, gt=1.0, le=8.0)
    breath_pad_sec: float = Field(default=1.10, ge=0.2, le=3.0)

    @property
    def duration_24p_sec(self) -> float:
        return self.frames / 24.0

    @property
    def spoken_text(self) -> str:
        match = _DIALOGUE_TAG_RE.search(self.prompt)
        if match:
            return re.sub(r"\[[^\]]+\]", "", match.group(1)).strip()
        return (self.vo_spoken_dialogue or "").strip()

    @model_validator(mode="after")
    def _enforce_conditioning_and_prompt_hygiene(self) -> ShotTask:
        if "\u2014" in self.prompt:
            raise ValueError(f"EM_DASH_BAN: Shot '{self.shot_id}' prompt contains a banned em-dash.")

        # 1. Locked Two-Tier Conditioning rules
        if self.render_mode == ConditioningMode.TOMATER_REF2VA:
            if self.first_frame is not None or self.last_frame is not None:
                raise ValueError(
                    f"TOMATER_REF2VA_FIRST_FRAME_MUST_BE_NULL: Shot '{self.shot_id}' must set "
                    "first_frame=None and last_frame=None."
                )
            if len(self.references) != 3:
                raise ValueError(
                    f"TOMATER_REF2VA_INGREDIENT_LOCK: Shot '{self.shot_id}' requires exactly 3 "
                    f"references [plate, collarfree_face, headless_torso], got {len(self.references)}."
                )

        elif self.render_mode == ConditioningMode.HYBRID_FL2VA:
            if not self.first_frame:
                raise ValueError(f"MISSING_FIRST_FRAME_RIG: HYBRID_FL2VA shot '{self.shot_id}' requires first_frame.")
            if self.references:
                raise ValueError(
                    f"FL2VA_GREY_REFERENCE_BLEED_BAN: Shot '{self.shot_id}' passes non-empty references "
                    "alongside first_frame in HYBRID_FL2VA; references must be []."
                )
            if self.spoken_text and self.last_frame is not None:
                raise ValueError(
                    f"FROZEN_SE_SPEECH_CLAMP: Speaking HYBRID_FL2VA shot '{self.shot_id}' must set last_frame=None."
                )

        elif self.render_mode in (ConditioningMode.BOOKENDED_FL2VA, ConditioningMode.CONTINUOUS_FL2VA_BRIDGE):
            if not self.first_frame or not self.last_frame:
                raise ValueError(
                    f"MISSING_BOOKEND_FRAMES: Shot '{self.shot_id}' ({self.render_mode}) requires both "
                    "first_frame and last_frame."
                )
            if self.references:
                raise ValueError(
                    f"FL2VA_GREY_REFERENCE_BLEED_BAN: Bookended FL2VA shot '{self.shot_id}' must set references=[]."
                )
            if self.render_mode == ConditioningMode.CONTINUOUS_FL2VA_BRIDGE and _DIALOGUE_TAG_RE.search(self.prompt):
                raise ValueError(
                    f"BRIDGE_DIALOGUE_TAG_BAN: Silent bridge '{self.shot_id}' must not contain <d> speech tags."
                )

        # 2. Visual prompt token hygiene (outside <d>...</d>)
        vis_prompt = _DIALOGUE_TAG_RE.sub(" ", self.prompt)
        lens_hit = _LENS_RE.search(vis_prompt)
        if lens_hit and self.render_mode != ConditioningMode.PIL_PROP_INSERT:
            raise ValueError(
                f"PROMPT_LITERAL_LENS_TEXT_BAN: Shot '{self.shot_id}' contains literal lens spec "
                f"'{lens_hit.group(0)}' in video prompt (stamps literal text artifacts on video)."
            )

        offcam_hit = _OFFCAM_TARGET_RE.search(vis_prompt)
        if offcam_hit:
            raise ValueError(
                f"OFF_CAMERA_TARGET_MIDCLIP_CUT_BAN: Shot '{self.shot_id}' names off-camera target "
                f"'{offcam_hit.group(0)}' (use pure screen-space 'toward screen-left/screen-right')."
            )

        is_prop = (
            self.is_prop_insert
            or "_PROP_" in self.shot_id
            or "_INSERT_" in self.shot_id
            or (self.first_frame is not None and "rig_prop_" in Path(self.first_frame).name.lower())
        )
        if is_prop and self.render_mode != ConditioningMode.PIL_PROP_INSERT:
            low_vp = vis_prompt.lower()
            if not any(tok in low_vp for tok in ("zero spark", "no spark", "zero glow", "no glow", "mundane")):
                raise ValueError(
                    f"MUNDANE_PROP_SPARKLE_GROUNDING_GATE: Prop shot '{self.shot_id}' requires explicit "
                    "'ZERO glowing lights, ZERO sparks' grounding."
                )

        if _DIALOGUE_TAG_RE.search(self.prompt):
            low_vis = vis_prompt.lower()
            for poison in ("closed mouth", "closed mouths", "mouth closed", "mouths closed", "silent listener"):
                if poison in low_vis:
                    raise ValueError(
                        f"SPEAKING_PROMPT_CLOSED_MOUTH_BAN: Speaking shot '{self.shot_id}' visual prompt "
                        f"contains '{poison}', which freezes lips shut."
                    )

        if self.is_exterior and "zero people" not in vis_prompt.lower():
            raise ValueError(
                f"EXTERIOR_TRANSITION_HUMAN_LEAK_BAN: Exterior shot '{self.shot_id}' must specify 'ZERO people, ZERO faces'."
            )

        # 3. Syllable rate & truncation guard
        spoken = self.spoken_text
        if spoken and not self.is_voiceover:
            syl = estimate_syllables(spoken)
            avail_s = max(0.35, (self.frames / 24.0) - self.breath_pad_sec)
            sps = syl / avail_s
            if sps > self.max_syllables_per_sec:
                needed_f = int(math.ceil(((syl / self.max_syllables_per_sec) + self.breath_pad_sec) * 24.0))
                raise ValueError(
                    f"SYLLABLE_RATE_RUSH_AND_TRUNCATION_BAN: Shot '{self.shot_id}' packs {syl} syllables into "
                    f"{self.frames}f ({sps:.2f} syl/s > {self.max_syllables_per_sec:.2f} syl/s); need >= {needed_f}f."
                )

        return self


class EpisodeManifest(BaseModel):
    """Top-level declarative episode specification driving Stagecraft-MLX."""

    model_config = ConfigDict(extra="forbid")

    episode_id: str
    title: str
    broadcast_format: BroadcastFormat = BroadcastFormat.FILM_24P
    fcpxml_version: str = Field(default="1.11", pattern=r"^1\.(1[1-5])$")
    native_width: int = 1344
    native_height: int = 768
    master_width: int = 2560
    master_height: int = 1440
    sample_rate_hz: int = 48000
    target_episode_lufs: float = -16.80

    characters: dict[str, CharacterVoiceSpec] = Field(default_factory=dict)
    zones: dict[str, ZoneSpec] = Field(default_factory=dict)
    cameras_3d: dict[str, Camera3DSpec] = Field(default_factory=dict)
    shared_two_shot_rigs: list[str] = Field(default_factory=list)
    valid_cross_zone_looks: list[tuple[str, ScreenDirection, ScreenDirection]] = Field(default_factory=list)
    shots: list[ShotTask] = Field(min_length=1)

    @property
    def delivery_fps(self) -> int:
        return 60 if self.broadcast_format == BroadcastFormat.DAYTIME_60P_CRT else 24

    @model_validator(mode="after")
    def _validate_unique_shot_ids_and_zones(self) -> EpisodeManifest:
        seen: set[str] = set()
        for shot in self.shots:
            if shot.shot_id in seen:
                raise ValueError(f"DUPLICATE_SHOT_ID: '{shot.shot_id}' appears multiple times in manifest.")
            seen.add(shot.shot_id)
            if self.zones and shot.zone not in self.zones:
                raise ValueError(f"UNKNOWN_ZONE: Shot '{shot.shot_id}' references undeclared zone '{shot.zone}'.")
        return self
