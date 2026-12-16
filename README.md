# `stagecraft-mlx`

[![CI](https://github.com/jdurey/stagecraft-mlx/actions/workflows/ci.yml/badge.svg)](https://github.com/jdurey/stagecraft-mlx/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Deterministic 3D Spatial Continuity, Apple Silicon MLX `33B bf16` Joint Video-Audio Diffusion Orchestration & Non-Destructive Broadcast `FCPXML` Mastering Engine**

`stagecraft-mlx` is a schema-driven Python 3.12+ library and CLI that compiles declarative multi-camera dialogue manifests into content-addressed GPU execution DAGs, enforces pre-render 3D pinhole & `180°` broadcast cinematography laws, runs multimodal computer-vision and acoustic verification gates, and emits non-destructive, Apple DTD-validated Final Cut Pro (`FCPXML 1.11..1.15`) timelines.

---

## Why `stagecraft-mlx` Exists

Joint video-audio diffusion transformers (`33B bf16` DiT + multimodal VLM conditioning + dual Video/Audio VAEs on `256 GB` Unified-Memory Apple Silicon) generate photorealistic lip-synced dialogue shots, but naive prompt-to-MP4 wrappers fail in multi-camera narrative production due to:

1. **Spatial & `180°` Continuity Breakdowns:** Crossed eyelines, reverse-angle straight-table V-kinks, actor seating swaps, and cloned witnesses appearing simultaneously at a lectern and a table.
2. **Conditioning Bleed & Frozen Endpoints:** Passing `#808080` portrait cutouts alongside `--first-frame` keyframes (`FL2VA` grey-oval dissolves), or clamping `--last-frame` on speaking shots (frozen mouths).
3. **ASR-Masked Stutters & FFmpeg Sample-Rate Traps:** Whisper ASR collapses multi-attack syllable stutters (`"conf-fr-t-t-confront"`) into single clean word tokens, while FFmpeg's `loudnorm` filter internally upsamples `48 kHz` audio to `192 kHz` (`4x`), silently truncating downstream sample-based trims and over-boosting silence-padded lines by `+3.8 dB`.
4. **Destructive Flattened MP4 Exports:** Baking episodes into flat `.mp4` masters destroys slip/roll edit handles, editable alpha chyrons, and full-timeline color/CRT adjustment layers.

`stagecraft-mlx` eliminates each failure class deterministically before and after GPU execution.

---

## Architecture Overview

```mermaid
flowchart TD
    M["EpisodeManifest (Pydantic v2)"] --> A1["3D Pinhole, Kinematics & 180-Deg Dialogue Audit"]
    A1 --> A2["Content-Addressed SHA-256 DAG & Compute Estimator"]
    A2 --> R{"Locked Two-Tier Conditioning Router"}
    R -- "Solo Chairs / Podiums" --> T1["Tier 1: Pure Ref2VA (first_frame=null + [Plate, Face, Headless Torso])"]
    R -- "Multi-Chair Tables / OTS" --> T2["Tier 2: Hybrid FL2VA (--first-frame rig.png, references=[])"]
    R -- "Continuous Unbroken Takes" --> T3["Bookended FL2VA Bridges + 14-Frame Video-VAE RGB Seam Easing"]
    T1 --> QA["Multimodal Clip QA (OpenCV Continuity + 25ms RMS Anti-Stutter Gate)"]
    T2 --> QA
    T3 --> QA
    QA -- "10/10 Video, Audio Slur" --> KV["~40s Surgical --video-to-audio KV Re-Voice (Zero-Delete Vault)"]
    QA -- "Pass" --> FCP["ProRes 422 Handle Bake + Waveform/Optical Trim + BS.1770-4 (-16.80 LUFS) FCPXML"]
    KV --> FCP
```

---

## Core Engineering Guarantees

- **3D Pinhole Frustum, Neck-Turn Reciprocity & V-Kink Geometry (`stagecraft.cinematography`):**
  - Projects 3D actor eye coordinates onto a `36.0 x 20.25 mm` 16:9 sensor to verify frustum framing (`u, v in [0.03, 0.97]`) and `>= 85mm` telephoto focal-plane resolvability.
  - Enforces universal anatomical neck-turn reciprocity (`sgn(gaze_A - torso_A) == sgn(gaze_B - torso_B)`) for opposing speakers and low seated eye-level camera pitch (`|atan(tan(pitch) * sin(yaw))| <= 2.0 deg`) across straight multi-seat tables.
  - Audits physical Layer 1 kinematics (`<= 1.35 m/s` actor speed, `>= 1.80s` posture transitions, `>= 2.00m` third-person aside earshot) and pixel-exact `MSE == 0.0` outside-ROI state clamping.
- **Locked Two-Tier Conditioning & Prompt Hygiene (`stagecraft.schemas`, `stagecraft.qc`):**
  - Enforces strict `TOMATER_REF2VA` (`3` separate `--reference` cards with headless torso verification) vs. `HYBRID_FL2VA` (`--first-frame` with `references=[]`), literal numeric lens-token stripping, syllable-rate budgets (`<= 4.6 syl/s` + `1.10s` breath pad), and worker source hygiene scanning.
- **Seamless Continuous Bridges & Cooperative Unified-Memory Leases (`stagecraft.inference`):**
  - Quantizes silent `FL2VA` reaction/VO bridges onto the `1 + 4k` temporal VAE lattice, drops duplicated bookends, eases bidirectional RGB decode bias across `<= 14` boundary frames, and coordinates exclusive Apple Silicon Metal pipeline priority via crash-safe OS `flock` leases (`StudioPipelineLease`).
- **Multimodal CV, Acoustic Stutter & ITU-R BS.1770-4 FCPXML Mastering (`stagecraft.audio`, `stagecraft.fcpxml`):**
  - Fast OpenCV clip QA (`~0.15s/clip`) rejects `#808080` border bleed, HSV histogram drift, same-palette mid-clip jump-cuts, dynamic corner vignettes, and stray prop sparkles, routing every superseded take to a zero-delete outtake vault with JSON provenance.
  - `25 ms` RMS envelope analysis catches collapsed multi-attack stutters and consonant pickup loops invisible to ASR text transcripts.
  - Compiles handle-preserved `2560x1440` ProRes `.mov` timelines (`24p` native film or distributed `60p` bidirectional optical-flow + `Lane +3` Motion CRT Adjustment Layer) with non-destructive waveform/optical action trims, idempotent `-16.80 LUFS` ITU-R BS.1770-4 speech-gated dialogue leveling, and `xmllint --dtdvalid` verification against Apple's `FCPXMLv1_11..1_15.dtd`.

---

## Quickstart

```bash
# Install with uv (Python 3.12+)
uv sync --extra dev

# 1. Validate a declarative episode manifest against Two-Tier Conditioning & prompt rules
uv run stagecraft validate examples/studio_dialogue_manifest.json

# 2. Run the 8 Laws of Broadcast Dialogue Cinematography & Layer 1 3D kinematics audit
uv run stagecraft audit-180 examples/studio_dialogue_manifest.json

# 3. Compile the content-addressed SHA-256 execution DAG & compute budget
uv run stagecraft plan examples/studio_dialogue_manifest.json --cloud-balance-usd 25.00

# 4. Export the Pydantic v2 JSON Schema for editor/CI validation
uv run stagecraft export-schema --out docs/episode_manifest.schema.json

# 5. Run the full lint + deterministic test suite
uv run ruff check src tests
uv run pytest -v
```

---

## Repository Structure

```text
stagecraft-mlx/
├── docs/SPECIFICATION.md              # Detailed stage contracts & mathematical invariants
├── examples/studio_dialogue_manifest.json
├── ROADMAP.md                         # Active development milestones & open engineering tasks
├── src/stagecraft/
│   ├── config.py                      # Environment-driven StagecraftSettings (STAGECRAFT_*)
│   ├── cli.py                         # Typer CLI entrypoint (`stagecraft`)
│   ├── schemas/manifest.py            # Pydantic v2 EpisodeManifest & conditioning firewall
│   ├── planner/
│   │   ├── dag.py                     # SHA-256 content-addressed DAG & compute cost planner
│   │   └── vault.py                   # Zero-delete outtake classifier & sidecar archiver
│   ├── cinematography/
│   │   ├── geometry_3d.py             # 3D pinhole frustum, neck-turn reciprocity, table tilt & kinematics
│   │   ├── audit_180.py               # 8 Laws of Broadcast Dialogue Cinematography auditor
│   │   ├── eyeline_drawer.py          # 2D overhead blueprint & on-frame iris gaze vector drawers
│   │   └── set_lock.py                # T2.2 shallow-DoF verifier, elliptical bokeh & 4mm pin synthesis
│   ├── inference/
│   │   ├── lease.py                   # OS flock pipeline lease & ancestor-aware Metal lock
│   │   ├── mlx_engine.py              # 33B bf16 MLX command builder & ~40s surgical KV re-voice adapter
│   │   ├── bridge_fl2va.py            # Bookended FL2VA bridge planner & 14-frame RGB seam easer
│   │   └── fleet_optflow.py           # Distributed 24p -> 60p optical-flow shard builder & load guard
│   ├── audio/
│   │   ├── dsp.py                     # ITU-R BS.1770-4 speech-gated LUFS meter, hum gate & FFmpeg filter safety
│   │   └── stutter_gate.py            # Multi-attack collapsed word & consonant pickup stutter detector
│   ├── fcpxml/
│   │   ├── action_trim.py             # Non-destructive waveform/optical trimmer & Lane +1 reaction bridger
│   │   └── compiler.py                # FCPXML v1.11..1.15 compiler, speech-gated voice leveler & DTD validator
│   └── qc/
│       ├── preflight.py               # Worker hygiene scanner, rig vignette gate & ProRes cache freshness
│       └── clip_cv.py                 # OpenCV grey-bleed, HSV drift, jump-cut, vignette & sparkle QA
└── tests/                             # Deterministic unit & integration test suite
```

See [ROADMAP.md](ROADMAP.md) and [docs/SPECIFICATION.md](docs/SPECIFICATION.md) for active milestones and formal stage contracts.

---

## License

MIT License. Copyright (c) 2026 Joshua Durey.
