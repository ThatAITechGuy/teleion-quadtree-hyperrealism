#!/usr/bin/env python3
"""
Automated Verification Suite for Capstone 06 & Extra Full-3D 720p24 HD Videos (#9 & #10)
========================================================================================
Pure Python 3.10+ stdlib unittest verifying:
  1. Capstone 06 CLI (`capstone_06_vision_fidelity_threejs_hdr_and_aerospace_3d.py`):
       - Executes cleanly with zero pip dependencies and passes every fidelity gate
         (DISTS -98.56%, Gabor angle 0.38 deg, physics wear R^2 = 0.9928, 1:1 aerospace
         fleet mean error <= 0.5%, TeleionHyperrealPipeline.js & 9/9 offline studios).
       - Produces valid 640x360 PNG proof chart, deterministic JSON summary, and identical
         SHA-256 hashes across back-to-back runs.
  2. Capstone 06 Jupyter/Colab Notebook (`06_vision_fidelity_threejs_hdr_and_aerospace_3d.ipynb`):
       - Valid nbformat v4 schema and every code cell executes with zero errors.
  3. Master Capstone Runner & Documentation (`recreate_all_capstones.sh`, `capstones/README.md`,
     `PROCEDURE_06_vision_fidelity_threejs_hdr_and_aerospace_3d.md`) include Capstone 06 (`1..6`),
     and committed/generated outputs under `capstones/outputs/capstone_06/` report PASS.
  4. Extra Full-3D 720p24 HD Videos & Inline GIF Previews (#9 B-2A Spirit Stealth Canyon Run
     & #10 SR-71A Macro 1x->64x Octant/Wear Vision Reveal):
       - Both MP4s exist, non-empty, < 1.8 MiB (strict target < 1.5 MiB), valid ISO BMFF
         with `moov` atom preceding `mdat` (faststart).
       - Both GIFs exist, non-empty, < 1.8 MiB (strict target < 1.2 MiB), valid GIF89a header.
  5. Path & Offline Hygiene:
       - Zero hardcoded `/Users/` or `/home/<user>/` paths across all Track G deliverables.
"""
from __future__ import annotations

import json
import os
import re
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from capstones.capstone_06_vision_fidelity_threejs_hdr_and_aerospace_3d import (
    recreate_capstone_06,
)

MAX_MEDIA_HARD_BYTES = int(1.8 * 1024 * 1024)
MAX_MP4_TARGET_BYTES = int(1.5 * 1024 * 1024)
MAX_GIF_TARGET_BYTES = int(1.2 * 1024 * 1024)

LOCAL_HOME_PATH_RE = re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+/")

MP4_FILES = [
    ROOT / "media" / "videos" / "3d_flight_03_b2_spirit_stealth_run.mp4",
    ROOT / "media" / "videos" / "3d_vision_04_macro_octant_wear_reveal.mp4",
]

GIF_FILES = [
    ROOT / "media" / "videos" / "3d_flight_03_b2_spirit_preview.gif",
    ROOT / "media" / "videos" / "3d_vision_04_macro_octant_preview.gif",
]

TEXT_DELIVERABLES = [
    ROOT / "aerospace_3d" / "render_b2_and_vision_zoom_videos.py",
    ROOT / "capstones" / "capstone_06_vision_fidelity_threejs_hdr_and_aerospace_3d.py",
    ROOT / "capstones" / "notebooks" / "06_vision_fidelity_threejs_hdr_and_aerospace_3d.ipynb",
    ROOT / "capstones" / "procedures" / "PROCEDURE_06_vision_fidelity_threejs_hdr_and_aerospace_3d.md",
    ROOT / "capstones" / "recreate_all_capstones.sh",
    ROOT / "capstones" / "README.md",
    ROOT / "tests" / "test_capstone_06_and_extra_videos.py",
]


def _check_mp4_moov_before_mdat(mp4_path: Path) -> Optional[bool]:
    """Pure-stdlib MP4 top-level atom parser verifying `-movflags +faststart`."""
    file_size = mp4_path.stat().st_size
    pos = 0
    moov_pos: Optional[int] = None
    mdat_pos: Optional[int] = None
    with mp4_path.open("rb") as fh:
        while pos + 8 <= file_size:
            fh.seek(pos)
            hdr = fh.read(8)
            if len(hdr) < 8:
                break
            size, box_type = struct.unpack(">I4s", hdr)
            if size == 1:
                ext = fh.read(8)
                if len(ext) < 8:
                    break
                size = struct.unpack(">Q", ext)[0]
            elif size == 0:
                size = file_size - pos
            if size < 8:
                break
            if box_type == b"moov" and moov_pos is None:
                moov_pos = pos
            elif box_type == b"mdat" and mdat_pos is None:
                mdat_pos = pos
            if moov_pos is not None and mdat_pos is not None:
                break
            pos += size
    if moov_pos is None or mdat_pos is None:
        return None
    return moov_pos < mdat_pos


class TestCapstone06AndExtraVideos(unittest.TestCase):
    def test_capstone_06_cli_and_deterministic_double_run(self) -> None:
        with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
            r1 = recreate_capstone_06(td1)
            r2 = recreate_capstone_06(td2)

            self.assertEqual(r1["status"], "PASS")
            self.assertGreater(r1["vision_dists_reduction_pct"], 95.0)
            self.assertLess(r1["vision_gabor_angle_error_deg"], 1.0)
            self.assertGreater(r1["vision_wear_r2"], 0.98)
            self.assertEqual(r1["aerospace_aircraft_verified"], 5)
            self.assertLessEqual(r1["aerospace_fleet_mean_error_pct"], 0.5)
            self.assertTrue(r1["threejs_leadr_pipeline_verified"])
            self.assertEqual(r1["offline_studios_verified"], 9)
            self.assertTrue(r1["offline_zero_cdn_verified"])

            # Deterministic SHA-256 match across back-to-back runs
            self.assertEqual(r1["deterministic_results_sha256"], r2["deterministic_results_sha256"])
            self.assertEqual(r1["artifact_sha256_prefix"], r2["artifact_sha256_prefix"])

            # Verify valid PNG signature & 640x360 dimensions
            png_bytes = (Path(td1) / "capstone_06_proof_chart.png").read_bytes()
            self.assertEqual(png_bytes[:8], b"\x89PNG\r\n\x1a\n")
            w, h = struct.unpack(">II", png_bytes[16:24])
            self.assertEqual((w, h), (640, 360))

    def test_capstone_06_notebook_executes_cleanly(self) -> None:
        nb_path = ROOT / "capstones" / "notebooks" / "06_vision_fidelity_threejs_hdr_and_aerospace_3d.ipynb"
        self.assertTrue(nb_path.is_file(), f"Missing notebook: {nb_path}")
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 3)

        prev_cwd = os.getcwd()
        os.chdir(ROOT)
        try:
            ns = {"__name__": "__main__"}
            for idx, cell in enumerate(code_cells):
                src = "".join(cell.get("source", []))
                exec(compile(src, f"nb06:cell_{idx}", "exec"), ns)
            self.assertEqual(ns["receipt"]["status"], "PASS")
            self.assertEqual(ns["receipt"]["offline_studios_verified"], 9)
        finally:
            os.chdir(prev_cwd)

    def test_capstone_06_outputs_docs_and_runner_wiring(self) -> None:
        out_dir = ROOT / "capstones" / "outputs" / "capstone_06"
        receipt_p = out_dir / "verification_receipt.json"
        results_p = out_dir / "capstone_06_results.json"
        chart_p = out_dir / "capstone_06_proof_chart.png"
        self.assertTrue(receipt_p.is_file(), f"Missing Capstone 06 receipt: {receipt_p}")
        self.assertTrue(results_p.is_file(), f"Missing Capstone 06 results JSON: {results_p}")
        self.assertTrue(chart_p.is_file(), f"Missing Capstone 06 proof chart PNG: {chart_p}")

        rcp = json.loads(receipt_p.read_text(encoding="utf-8"))
        self.assertEqual(rcp["status"], "PASS")

        sh_text = (ROOT / "capstones" / "recreate_all_capstones.sh").read_text(encoding="utf-8")
        self.assertIn("6|06)", sh_text)
        self.assertIn("capstone_06_vision_fidelity_threejs_hdr_and_aerospace_3d.py", sh_text)

        readme_text = (ROOT / "capstones" / "README.md").read_text(encoding="utf-8")
        self.assertIn("Capstone 06", readme_text)
        self.assertIn("06_vision_fidelity_threejs_hdr_and_aerospace_3d.ipynb", readme_text)

        proc_p = ROOT / "capstones" / "procedures" / "PROCEDURE_06_vision_fidelity_threejs_hdr_and_aerospace_3d.md"
        self.assertTrue(proc_p.is_file())
        self.assertIn("0.9928", proc_p.read_text(encoding="utf-8"))

    def test_extra_videos_and_gifs_exist_and_within_budget(self) -> None:
        for mp4 in MP4_FILES:
            self.assertTrue(mp4.is_file(), f"Missing MP4 video: {mp4}")
            sz = mp4.stat().st_size
            self.assertGreater(sz, 40_000, f"MP4 suspiciously small ({sz} bytes): {mp4}")
            self.assertLess(sz, MAX_MEDIA_HARD_BYTES, f"MP4 exceeds 1.8 MiB ({sz} bytes): {mp4}")
            self.assertLess(sz, MAX_MP4_TARGET_BYTES, f"MP4 exceeds 1.5 MiB target ({sz} bytes): {mp4}")
            self.assertTrue(
                _check_mp4_moov_before_mdat(mp4),
                f"MP4 missing faststart (moov atom must precede mdat): {mp4}",
            )

        for gif in GIF_FILES:
            self.assertTrue(gif.is_file(), f"Missing preview GIF: {gif}")
            sz = gif.stat().st_size
            self.assertGreater(sz, 20_000, f"GIF suspiciously small ({sz} bytes): {gif}")
            self.assertLess(sz, MAX_MEDIA_HARD_BYTES, f"GIF exceeds 1.8 MiB ({sz} bytes): {gif}")
            self.assertLess(sz, MAX_GIF_TARGET_BYTES, f"GIF exceeds 1.2 MiB target ({sz} bytes): {gif}")
            hdr = gif.read_bytes()[:6]
            self.assertIn(hdr, (b"GIF89a", b"GIF87a"), f"Invalid GIF signature {hdr!r}: {gif}")

    def test_zero_hardcoded_local_home_paths(self) -> None:
        for path in TEXT_DELIVERABLES:
            self.assertTrue(path.is_file(), f"Missing deliverable: {path}")
            txt = path.read_text(encoding="utf-8")
            matches = LOCAL_HOME_PATH_RE.findall(txt)
            self.assertEqual(
                matches,
                [],
                f"Hardcoded local home path found in {path.name}: {matches}",
            )


if __name__ == "__main__":
    unittest.main()
