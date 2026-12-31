#!/usr/bin/env python3
"""Milestone M3 Acceptance Test on Real Headless Blender 4.0.2 + ffmpeg.

Verifies the end-to-end M3 pipeline:
  1. Generate & convert Map01.xodr (600 m 4-lane road crossing 256 m & 512 m seams)
     via C++ `map_converter`.
  2. Invoke REAL `blender --background --factory-startup --python-exit-code 1
     --python tools/blender/generate_map.py -- ...` using real CC0 Asphalt020L
     PBR textures and real `sky_sunny_partly_cloudy.hdr` HDRI sky.
  3. Assert zero unhandled Python errors, 5 strict collections, BMesh local verification,
     portable `.blend` re-openable from an isolated directory in a second Blender process
     with metric scale and ENU bounds intact.
  4. Assert valid binary glTF 2.0 `.glb` export (excluding Inspection_Cameras) with clean
     re-import round-trip scale & axis verification.
  5. Assert Cycles CPU rendered driving-view PNG frames (4 frames along centerline) and
     top-down 256 m seam crop PNG are valid non-blank RGB images (verified via PIL),
     and ffmpeg produced a valid non-empty `.mp4` driving-view video.

Run with:
  GS_TOOLS_BIN_DIR=build/tools python3 -m unittest -v tests/test_blender_m3.py
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image, ImageChops, ImageStat

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.blender.generate_map import REQUIRED_COLLECTIONS
from tools.map_generator.orchestrator import find_cpp_tool


def _clean_blender_env() -> Dict[str, str]:
    """Strip pyenv shims/vars so system /usr/bin/blender loads its own matching CPython stdlib."""
    env = os.environ.copy()
    path_parts = [p for p in env.get("PATH", "").split(":") if "/pyenv" not in p]
    env["PATH"] = ":".join(path_parts)
    for k in list(env.keys()):
        if "PYENV" in k:
            env.pop(k, None)
    return env


def _find_blender_bin() -> str:
    for cand in ("/usr/bin/blender", shutil.which("blender")):
        if cand and Path(cand).is_file():
            return str(cand)
    raise FileNotFoundError("Real Blender executable not found on system")


def _run_cmd(args: List[str], *, env: Dict[str, str] | None = None, check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(args, capture_output=True, text=True, env=env)
    if check and proc.returncode != 0:
        raise AssertionError(
            f"Command failed (rc={proc.returncode}): {' '.join(args)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def _parse_glb_json(glb_path: Path) -> Dict[str, Any]:
    raw = glb_path.read_bytes()
    if len(raw) < 20:
        raise AssertionError(f"GLB too small ({len(raw)} bytes): {glb_path}")
    magic, version, total_len = struct.unpack_from("<III", raw, 0)
    if magic != 0x46546C67:
        raise AssertionError(f"Invalid GLB magic 0x{magic:08x} (expected 0x46546C67)")
    if version != 2:
        raise AssertionError(f"Invalid glTF version {version} (expected 2)")
    if total_len != len(raw):
        raise AssertionError(f"GLB total length mismatch header={total_len} actual={len(raw)}")
    clen, ctype = struct.unpack_from("<II", raw, 12)
    if ctype != 0x4E4F534A:
        raise AssertionError(f"First GLB chunk is not JSON (0x{ctype:08x})")
    return json.loads(raw[20 : 20 + clen].decode("utf-8"))


class TestBlenderMilestoneM3(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp_root = Path(tempfile.mkdtemp(prefix="gs_test_m3_blender_"))
        cls.blender_bin = _find_blender_bin()
        cls.blender_env = _clean_blender_env()
        cls.map_converter = find_cpp_tool("map_converter")

        cls.asphalt_dir = REPO_ROOT / "asset_library" / "materials" / "asphalt" / "Asphalt020L" / "r1"
        cls.hdri_path = (
            REPO_ROOT / "asset_library" / "hdri" / "sky_sunny_partly_cloudy" / "r1" / "sky_sunny_partly_cloudy.hdr"
        )
        cls.script_path = REPO_ROOT / "tools" / "blender" / "generate_map.py"

        if not cls.asphalt_dir.is_dir():
            raise AssertionError(f"Missing CC0 Asphalt020L directory: {cls.asphalt_dir}")
        if not cls.hdri_path.is_file():
            raise AssertionError(f"Missing CC0 HDRI file: {cls.hdri_path}")

        # Generate & convert Map01.xodr via C++ map_converter
        cls.std_maps_dir = cls.tmp_root / "std_maps"
        cls.converted_dir = cls.tmp_root / "map01_converted"
        _run_cmd([str(cls.map_converter), "--generate-standard-maps", str(cls.std_maps_dir)])
        cls.map01_xodr = cls.std_maps_dir / "Map01.xodr"
        _run_cmd(
            [
                str(cls.map_converter),
                "--input",
                str(cls.map01_xodr),
                "--output",
                str(cls.converted_dir),
                "--map-id",
                "Map01",
            ]
        )

        cls.scene_json = cls.converted_dir / "editor" / "scene.json"
        cls.whitebox_glb = cls.converted_dir / "editor" / "whitebox.glb"

        # Output targets for the real headless Blender 4.0.2 production run
        cls.out_dir = cls.tmp_root / "blender_m3_out"
        cls.out_blend = cls.out_dir / "Map01_m3.blend"
        cls.out_glb = cls.out_dir / "Map01_m3.glb"
        cls.render_dir = cls.out_dir / "preview"
        cls.out_video = cls.out_dir / "preview" / "Map01_driving_preview.mp4"

        cls.blender_proc = _run_cmd(
            [
                cls.blender_bin,
                "--background",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python",
                str(cls.script_path),
                "--",
                "--scene-json",
                str(cls.scene_json),
                "--whitebox-glb",
                str(cls.whitebox_glb),
                "--output-dir",
                str(cls.out_dir),
                "--asphalt-dir",
                str(cls.asphalt_dir),
                "--hdri",
                str(cls.hdri_path),
                "--output-blend",
                str(cls.out_blend),
                "--output-glb",
                str(cls.out_glb),
                "--render-dir",
                str(cls.render_dir),
                "--render-frames",
                "4",
                "--render-res",
                "640x360",
                "--cycles-samples",
                "12",
                "--output-video",
                str(cls.out_video),
                "--video-fps",
                "4",
                "--map-seed",
                "42",
                "--surface-variant",
                "0",
            ],
            env=cls.blender_env,
        )
        cls.report_path = cls.out_dir / "blender_job_report.json"
        cls.report = json.loads(cls.report_path.read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp_root, ignore_errors=True)

    def test_01_blender_exits_cleanly_with_valid_report(self) -> None:
        self.assertEqual(self.blender_proc.returncode, 0)
        self.assertNotIn("Traceback (most recent call last)", self.blender_proc.stderr)
        self.assertEqual(self.report["status"], "ok")
        self.assertEqual(self.report["mode"], "bpy")
        self.assertTrue(self.report["bpy_available"])
        bver = str(self.report["blender_version"])
        major_str = bver.split(".", 1)[0]
        self.assertTrue(major_str.isdigit() and int(major_str) >= 4,
                        f"Expected Blender >= 4.0, got '{bver}'")

        # Verify CC0 Asphalt020L PBR + HDRI world + BMesh verification + Auto_Generated props
        self.assertTrue(self.report["asphalt_material"]["has_cc0_pbr"])
        self.assertIn("base_color", self.report["asphalt_material"]["loaded_textures"])
        self.assertIn("normal", self.report["asphalt_material"]["loaded_textures"])
        self.assertIn("roughness", self.report["asphalt_material"]["loaded_textures"])
        self.assertEqual(self.report["world_lighting"]["mode"], "hdri")
        self.assertEqual(self.report["bmesh_verification"]["degenerate_normals"], 0)
        self.assertTrue(self.report["bmesh_verification"]["scale_ok"])
        self.assertGreater(self.report["auto_generated_props"]["auto_prop_objects"], 10)

    def test_02_portable_blend_reopens_with_collections_scale_and_enu_bounds(self) -> None:
        self.assertTrue(self.out_blend.is_file(), f"Missing .blend output: {self.out_blend}")
        self.assertGreater(self.out_blend.stat().st_size, 100_000)

        # Copy .blend to an isolated directory to verify standalone portability
        iso_dir = self.tmp_root / "isolated_reopen"
        iso_dir.mkdir(parents=True, exist_ok=True)
        copied_blend = iso_dir / "relocated_map01.blend"
        shutil.copy2(self.out_blend, copied_blend)

        verify_json = iso_dir / "reopen_check.json"
        expr = f"""
import bpy, json, mathutils
scene = bpy.context.scene
cols = sorted(c.name for c in scene.collection.children)
base_col = bpy.data.collections.get('Base_ReadOnly')
mins = [float('inf')] * 3
maxs = [float('-inf')] * 3
mesh_count = 0
for obj in (base_col.objects if base_col else []):
    if obj.type != 'MESH':
        continue
    mesh_count += 1
    for c in obj.bound_box:
        w = obj.matrix_world @ mathutils.Vector(c)
        for k in range(3):
            mins[k] = min(mins[k], float(w[k]))
            maxs[k] = max(maxs[k], float(w[k]))
packed_images = sum(1 for img in bpy.data.images if img.packed_file is not None)
out = {{
    'collections': cols,
    'unit_system': scene.unit_settings.system,
    'scale_length': float(scene.unit_settings.scale_length),
    'base_mesh_count': mesh_count,
    'base_min_enu': [round(v, 4) for v in mins],
    'base_max_enu': [round(v, 4) for v in maxs],
    'auto_count': len(bpy.data.collections['Auto_Generated'].objects),
    'cam_count': len(bpy.data.collections['Inspection_Cameras'].objects),
    'packed_images': packed_images,
}}
with open({str(verify_json)!r}, 'w', encoding='utf-8') as f:
    json.dump(out, f)
"""
        proc = _run_cmd(
            [
                self.blender_bin,
                "--background",
                "--factory-startup",
                "--python-exit-code",
                "1",
                str(copied_blend),
                "--python-expr",
                expr,
            ],
            env=self.blender_env,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertTrue(verify_json.is_file())
        info = json.loads(verify_json.read_text(encoding="utf-8"))

        for cname in REQUIRED_COLLECTIONS:
            self.assertIn(cname, info["collections"], f"Missing collection {cname} in reopened .blend")
        self.assertEqual(info["unit_system"], "METRIC")
        self.assertAlmostEqual(info["scale_length"], 1.0, places=6)
        self.assertGreaterEqual(info["base_mesh_count"], 1)
        self.assertGreater(info["auto_count"], 10)
        self.assertGreaterEqual(info["cam_count"], 4)
        self.assertGreaterEqual(info["packed_images"], 4)

        # Verify Map01 ENU bounds: 600 m along +X, ~17.6 m along +Y (1.2..18.8),
        # +Z spans from road surface (0.0 m) to procedural 3D roadside signal/pole props (~6.15 m).
        mn = info["base_min_enu"]
        mx = info["base_max_enu"]
        self.assertAlmostEqual(mn[0], 0.0, delta=0.05)
        self.assertAlmostEqual(mx[0], 600.0, delta=0.05)
        self.assertAlmostEqual(mn[1], 1.2, delta=0.05)
        self.assertAlmostEqual(mx[1], 18.8, delta=0.05)
        self.assertAlmostEqual(mn[2], 0.0, delta=0.02)
        self.assertAlmostEqual(mx[2], 6.15, delta=0.25)

    def test_03_exported_glb_is_valid_gltf2_and_passes_roundtrip(self) -> None:
        self.assertTrue(self.out_glb.is_file(), f"Missing GLB output: {self.out_glb}")
        self.assertGreater(self.out_glb.stat().st_size, 50_000)

        gltf = _parse_glb_json(self.out_glb)
        self.assertEqual(gltf.get("asset", {}).get("version"), "2.0")
        self.assertGreater(len(gltf.get("meshes", [])), 0)
        # Inspection_Cameras must be strictly excluded from runtime GLB export
        self.assertEqual(len(gltf.get("cameras", [])), 0)
        node_names = [n.get("name", "") for n in gltf.get("nodes", [])]
        for bad_cam in ("cam_front_1080p", "cam_side_1080p", "cam_fisheye_1280x1080", "cam_topdown_seam_256m"):
            self.assertNotIn(bad_cam, node_names)

        # Confirm Blender re-import round-trip verification passed with tight scale/axis tolerances
        rt = self.report["roundtrip_verification"]
        self.assertTrue(rt["passed"], f"Round-trip verification failed: {rt}")
        self.assertEqual(rt["cameras_leaked"], 0)
        self.assertLessEqual(rt["max_axis_bound_error_m"], 0.01)
        self.assertLessEqual(rt["max_scale_error"], 1e-3)

    def test_04_cycles_rendered_frames_seam_crop_and_ffmpeg_mp4_valid(self) -> None:
        render_rep = self.report["render"]
        self.assertIsNotNone(render_rep)
        self.assertEqual(render_rep["engine"], "CYCLES")
        self.assertEqual(render_rep["device"], "CPU")
        self.assertEqual(render_rep["resolution"], [640, 360])
        self.assertEqual(len(render_rep["driving_frames"]), 4)

        driving_imgs: List[Image.Image] = []
        for idx in range(1, 5):
            fpath = self.render_dir / f"driving_{idx:04d}.png"
            self.assertTrue(fpath.is_file(), f"Missing rendered frame: {fpath}")
            img = Image.open(fpath)
            img.load()
            self.assertEqual(img.mode, "RGB")
            self.assertEqual(img.size, (640, 360))
            stat = ImageStat.Stat(img)
            mean_luma = sum(stat.mean) / 3.0
            max_std = max(stat.stddev)
            self.assertGreater(mean_luma, 10.0, f"{fpath.name} appears too dark/blank (mean={mean_luma:.2f})")
            self.assertLess(mean_luma, 250.0, f"{fpath.name} appears washed out/blank (mean={mean_luma:.2f})")
            self.assertGreater(max_std, 5.0, f"{fpath.name} appears flat/single-color (stddev={max_std:.2f})")
            driving_imgs.append(img)

        # Ensure camera moved along centerline (frame 1 and frame 4 differ visibly)
        diff = ImageChops.difference(driving_imgs[0], driving_imgs[-1])
        diff_mean = sum(ImageStat.Stat(diff).mean) / 3.0
        self.assertGreater(diff_mean, 0.5, f"Driving frames appear static/identical (diff_mean={diff_mean:.3f})")

        # Top-down 256 m seam crop PNG
        seam_path = self.render_dir / "topdown_seam_256m.png"
        self.assertTrue(seam_path.is_file(), f"Missing top-down seam crop: {seam_path}")
        seam_img = Image.open(seam_path)
        seam_img.load()
        self.assertEqual(seam_img.mode, "RGB")
        self.assertEqual(seam_img.size, (640, 360))
        seam_stat = ImageStat.Stat(seam_img)
        seam_mean = sum(seam_stat.mean) / 3.0
        seam_std = max(seam_stat.stddev)
        self.assertGreater(seam_mean, 10.0, f"Seam crop too dark (mean={seam_mean:.2f})")
        self.assertLess(seam_mean, 250.0, f"Seam crop washed out (mean={seam_mean:.2f})")
        self.assertGreater(seam_std, 5.0, f"Seam crop flat (stddev={seam_std:.2f})")

        # Verify ffmpeg produced a valid non-empty MP4 driving-view video
        self.assertTrue(self.out_video.is_file(), f"Missing ffmpeg MP4 output: {self.out_video}")
        mp4_bytes = self.out_video.read_bytes()
        self.assertGreater(len(mp4_bytes), 2048, "MP4 video file unexpectedly tiny")
        self.assertEqual(mp4_bytes[4:8], b"ftyp", "MP4 missing ISO BMFF 'ftyp' signature")

        ffprobe = shutil.which("ffprobe")
        if ffprobe:
            probe = _run_cmd(
                [
                    ffprobe,
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=codec_name,width,height,nb_frames",
                    "-of",
                    "json",
                    str(self.out_video),
                ]
            )
            pinfo = json.loads(probe.stdout)
            streams = pinfo.get("streams", [])
            self.assertEqual(len(streams), 1)
            self.assertEqual(streams[0]["codec_name"], "h264")
            self.assertEqual(int(streams[0]["width"]), 640)
            self.assertEqual(int(streams[0]["height"]), 360)
            self.assertEqual(int(streams[0]["nb_frames"]), 4)


if __name__ == "__main__":
    unittest.main()
