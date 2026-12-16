"""Pre-Flight Worker Code Hygiene, Static Rig Corner-Vignette, Headless Torso & ProRes Cache Freshness Gates."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

_VISION_FACE_SWIFT = """
import Foundation
import Vision
import AppKit

for path in CommandLine.arguments.dropFirst() {
    guard let img = NSImage(contentsOfFile: path),
          let tiff = img.tiffRepresentation,
          let rep = NSBitmapImageRep(data: tiff),
          let cg = rep.cgImage else {
        print("\\(path)\\t-1")
        continue
    }
    let req = VNDetectFaceRectanglesRequest()
    let handler = VNImageRequestHandler(cgImage: cg, options: [:])
    try? handler.perform([req])
    let n = req.results?.count ?? 0
    print("\\(path)\\t\\(n)")
}
"""


def audit_worker_code_hygiene(
    py_files: Sequence[Path],
    banned_phonetic_tokens: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Scan worker scripts for unarchived media `.unlink()`, `--reference-size 1024`, forced frame floors,
    missing `SageAttention`, or `/dev/shm` (`noexec`) code execution paths.
    """
    violations: list[dict[str, Any]] = []
    for pf in py_files:
        if not pf.is_file():
            continue
        src = pf.read_text(encoding="utf-8", errors="ignore")
        has_vault_archiver = any(tok in src for tok in ("archive_rejected_take", "archive_bts_reject"))

        for lineno, line in enumerate(src.splitlines(), start=1):
            code_part = line.split("#", 1)[0].strip()
            if not code_part:
                continue
            low = code_part.lower()

            for bad_tok in banned_phonetic_tokens:
                if bad_tok.lower() in low:
                    violations.append(
                        {
                            "rule": "WORKER_HIDDEN_PHONETIC_MUTATION",
                            "file": pf.name,
                            "line": lineno,
                            "detail": f"Banned runtime phonetic mutation '{bad_tok}' in {pf.name}:{lineno}.",
                        }
                    )

            if (
                not has_vault_archiver
                and ".unlink(" in code_part
                and any(k in low for k in ("out_mp4", "raw_mp4", "best_mp4", "cand_mp4"))
            ):
                violations.append(
                    {
                        "rule": "UNARCHIVED_MEDIA_UNLINK",
                        "file": pf.name,
                        "line": lineno,
                        "detail": f"{pf.name}:{lineno} calls .unlink() on media without archive_rejected_take.",
                    }
                )

            if "--reference-size" in low and "1024" in low:
                violations.append(
                    {
                        "rule": "BLOATED_REFERENCE_SIZE_1024",
                        "file": pf.name,
                        "line": lineno,
                        "detail": f"{pf.name}:{lineno} passes --reference-size 1024 (+3,100 grey attention tokens; use 768).",
                    }
                )

            if "max(base_f, 137)" in low or "max(base_f, 121)" in low:
                violations.append(
                    {
                        "rule": "FORCED_FRAME_FLOOR_INFLATION",
                        "file": pf.name,
                        "line": lineno,
                        "detail": f"{pf.name}:{lineno} overrides speaker cadence with forced frame floor.",
                    }
                )

            if "wgp.py" in low and "--attention auto" in low:
                violations.append(
                    {
                        "rule": "CLOUD_MISSING_SAGEATTENTION",
                        "file": pf.name,
                        "line": lineno,
                        "detail": f"{pf.name}:{lineno} launches wgp.py with --attention auto (must enforce --attention sage).",
                    }
                )

            if "/dev/shm/" in low and "python" in low and "wgp.py" in low:
                violations.append(
                    {
                        "rule": "DEV_SHM_NOEXEC_CODE_PATH",
                        "file": pf.name,
                        "line": lineno,
                        "detail": f"{pf.name}:{lineno} executes code from noexec /dev/shm (stage code in /tmp, weights in /dev/shm).",
                    }
                )

    return violations


def check_rig_corner_vignette(image_path: Path) -> tuple[bool, str]:
    """Detect dark-corner vignetted keyframe PNGs (`upper_corners < 10.0 and top_mid > 55.0 and ratio < 0.14`)."""
    if not image_path.is_file():
        return False, f"missing({image_path})"
    with Image.open(image_path) as im:
        arr = np.asarray(im.convert("L"), dtype=np.float32)
    h, w = arr.shape
    ch, cw = max(1, int(h * 0.12)), max(1, int(w * 0.12))
    upper_corners = 0.5 * (float(arr[:ch, :cw].mean()) + float(arr[:ch, -cw:].mean()))
    top_mid = float(arr[:ch, int(w * 0.35) : max(int(w * 0.35) + 1, int(w * 0.65))].mean())
    ratio = upper_corners / max(1.0, top_mid)
    if upper_corners < 10.0 and top_mid > 55.0 and ratio < 0.14:
        return False, f"dark_corner_vignette(uc={upper_corners:.1f},tm={top_mid:.1f},ratio={ratio:.3f})"
    return True, "ok"


def audit_prores_cache_freshness(
    shot_ids: Sequence[str],
    clips_dir: Path,
    upgraded_audio_dir: Path,
    movs_dir: Path,
) -> list[dict[str, Any]]:
    """Verify `mov.mtime >= max(mp4.mtime, wav.mtime)` across 100% of assembled ProRes `.mov` segments."""
    stale: list[dict[str, Any]] = []
    for sid in shot_ids:
        mp4 = clips_dir / f"{sid}.mp4"
        wav = upgraded_audio_dir / f"{sid}.wav"
        if not mp4.is_file():
            continue
        latest_src = max(mp4.stat().st_mtime, wav.stat().st_mtime if wav.is_file() else 0.0)
        for suffix in ("_1440p24.mov", "_1440p60.mov"):
            mov = movs_dir / f"{sid}{suffix}"
            if mov.is_file() and mov.stat().st_mtime + 0.05 < latest_src:
                stale.append(
                    {
                        "rule": "STALE_PRORES_MOV_CACHE",
                        "shot_id": sid,
                        "detail": f"{mov.name} is older than updated source MP4/WAV (dt={latest_src - mov.stat().st_mtime:.1f}s).",
                    }
                )
    return stale


def audit_headless_torso_cards(torso_paths: Sequence[Path]) -> list[dict[str, Any]]:
    """Verify `100%` of `*_torso*.{jpg,png}` cards are strictly headless (`0` faces) so `Ref2VA` never clones twin heads."""
    valid = [p for p in torso_paths if p.is_file()]
    if not valid:
        return []

    counts: dict[str, int] = {}
    if Path("/usr/bin/swift").is_file():
        res = subprocess.run(
            ["/usr/bin/swift", "-e", _VISION_FACE_SWIFT, *[str(p) for p in valid]],
            capture_output=True,
            text=True,
            check=False,
        )
        for line in (res.stdout or "").splitlines():
            if "\t" in line:
                fp_s, cnt_s = line.rsplit("\t", 1)
                counts[fp_s] = int(cnt_s.strip()) if cnt_s.strip().lstrip("-").isdigit() else 0
    else:
        cascade_path = str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
        detector = cv2.CascadeClassifier(cascade_path)
        for p in valid:
            im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            faces = detector.detectMultiScale(im, scaleFactor=1.1, minNeighbors=5) if im is not None else ()
            counts[str(p)] = len(faces)

    violations: list[dict[str, Any]] = []
    for fp_s, cnt in counts.items():
        if cnt > 0:
            p = Path(fp_s)
            violations.append(
                {
                    "rule": "TORSO_CARD_CONTAINS_SECOND_FACE",
                    "file": p.name,
                    "faces_detected": cnt,
                    "detail": f"Torso card '{p.name}' contains {cnt} visible face(s); crop strictly headless below chin.",
                }
            )
    return violations
