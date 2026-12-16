# Technical Specification: `stagecraft-mlx`

## 1. Design Goals

`stagecraft-mlx` decouples multi-camera AI narrative video production into deterministic, cache-keyed stages with mathematical verification gates at every boundary:

1. **Pre-GPU Spatial & Cinematography Firewall:** Zero GPU compute is spent until 3D pinhole frustum visibility, Layer 1 actor kinematics, anatomical neck-turn reciprocity, Two-Tier conditioning hygiene, and `180°` broadcast dialogue continuity pass with `0` violations.
2. **Joint Video-Audio Diffusion & Surgical Rescue Routing:** Models co-resident `33B bf16` joint video-audio generation alongside decoupled `~40s` `--video-to-audio` keeper-video re-voicing and `#808080` cell inpainting, archiving 100% of superseded takes to a structured outtake vault.
3. **Non-Destructive NLE Delivery:** Preserves physical slip/roll handles inside `2560x1440` ProRes 422 `.mov` segments while writing tight waveform/optical edit trims, speech-gated `-16.80 LUFS` ITU-R BS.1770-4 gain adjustments, editable `Lane +1` alpha chyrons, and `Lane +3` `60p` Motion adjustment layers into Apple DTD-validated `FCPXML 1.11..1.15`.

---

## 2. Stage Contracts & Invariants

### Stage 1: Manifest & Conditioning Validation (`stagecraft.schemas.manifest`)
- **`TOMATER_REF2VA` (Tier 1 Solo Setups):** `first_frame = None`, `last_frame = None`, and `len(references) == 3` (`[empty_single_chair_plate, collarfree_gaze_face, headless_808080_torso]`).
- **`HYBRID_FL2VA` (Tier 2 Multi-Actor / OTS Setups):** `first_frame = <rig.png>`, `last_frame = None` on speaking shots, and `references = []` (`FL2VA_GREY_REFERENCE_BLEED_BAN`).
- **`CONTINUOUS_FL2VA_BRIDGE` (Unbroken Multi-Beat Takes):** `first_frame = <prev_LAST.png>`, `last_frame = <next_FIRST.png>`, `references = []`, and zero `<d>` speech tags.
- **Prompt & Cadence Rules:** Strips literal lens tokens (`85mm`, `T2.2`, `f/2.8`) from video prompts, bans `"closed mouth"` tokens in `<d>...</d>` speaking prompts, bans em-dashes and off-camera named target cut triggers, requires anti-sparkle grounding on macro prop shots, and enforces `syllables / (frames / 24.0 - 1.10) <= 4.6 syl/s`.

### Stage 2: 3D Pinhole Geometry, Kinematics & `180°` Audit (`stagecraft.cinematography`)
- **Pinhole Sensor Model (`36.0 x 20.25 mm`):** Verifies front-hemisphere projection (`depth > 0.25m`, `u, v in [0.03, 0.97]`) and `2.4x` focal distance ceiling on `>= 85mm` lenses.
- **Anatomical Neck-Turn Reciprocity:** Opposing speakers facing `+F` and `-F` across an oblique sightline must exhibit identical anatomical neck-rotation signs (`sgn(gaze_A - torso_A) == sgn(gaze_B - torso_B)`).
- **Straight-Table Pinhole Tilt:** Enforces `|atan(tan(pitch) * sin(yaw))| <= 2.0 deg` across multi-chair straight tables to eliminate reverse-angle V-kinks.
- **Layer 1 Kinematics:** Asserts actor walk speed `<= 1.35 m/s`, posture transitions `>= 1.80s`, third-person aside earshot `>= 2.00m`, and zero back-to-back identical camera IDs.
- **8 Laws of `180°` Continuity:** Enforces `SEATING_SLOT_INVARIANCE`, `CHAPTER_OCCUPANCY_CLONE_BAN`, `MULTI_TARGET_EYELINE_VECTOR`, `GAZE_REF_MISMATCH`, `OUTWARD_WALL_STARE`, `CONTINUOUS_SHOT_NEEDS_FL2VA_BRIDGE`, `SAME_SPEAKER_JUMP_CUT`, and `IDENTICAL_RIG_JUMP_CUT`.

### Stage 3: Content-Addressed DAG & Cooperative Unified-Memory Lease (`stagecraft.planner`, `stagecraft.inference`)
- Computes deterministic SHA-256 cache keys over shot parameters, model step/resolution settings, and input asset digests.
- Coordinates exclusive multi-stage Apple Silicon Metal pipeline ownership via crash-safe `flock` leases (`StudioPipelineLease`) with ancestor-PID awareness.
- Stitches continuous `24p` anchor + bridge groups (`bridge[1:-1]` with `<= 14`-frame bidirectional RGB Video-VAE bias easing) *before* `24p -> 60p` bidirectional optical-flow sharding.

### Stage 4: Multimodal Clip QA & Acoustic Anti-Stutter Gate (`stagecraft.qc`, `stagecraft.audio`)
- **OpenCV Continuity Gate:** Rejects `#808080` border grey-bleed (`delta >= 0.08`), HSV histogram drift (`corr < 0.58`), same-palette mid-clip jump-cuts (`L1 >= 21.0` and `ratio >= 4.5`), dynamic corner vignettes (`drop >= 0.55`), and prop hot-pixel sparkles (`>= 10` connected blobs).
- **Acoustic Anti-Stutter Gate:** Measures `25 ms` RMS vocal attack envelopes inside and between ASR word spans to catch `COLLAPSED_WORD_STUTTER`, `PICKUP_CONSONANT_STUTTER`, and `MID_LINE_DEAD_AIR_FREEZE`.
- **Voice Reference Purity:** Enforces `48 kHz` sample rate, zero digital clipping, `<145 Hz` pause-window hum `<= -38.0 dBFS`, and `>= 300s` clean RVC training datasets.

### Stage 5: Sample-Rate-Safe Mastering & Apple DTD `FCPXML` Compilation (`stagecraft.fcpxml`)
- Enforces `loudnorm=I=-18.0:TP=-1.5:LRA=7,aresample=48000` immediately after `loudnorm` (preventing FFmpeg's internal `192 kHz` upsampling from truncating sample-based trims) and forbids pre-`loudnorm` silence padding on speaking clips.
- Computes non-destructive `[in_f, out_f]` waveform + optical spike-avoidance trims, inserts collision-free DTD-ordered `<video lane="1">` reaction cutaways, normalizes active timeline speech idempotently to `-16.80 LUFS` ITU-R BS.1770-4 (`_PRE_NORM_BACKUP` preservation), and validates output XML via `xmllint --dtdvalid`.
