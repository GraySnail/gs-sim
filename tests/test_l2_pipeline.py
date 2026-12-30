#!/usr/bin/env python3
"""Full L2-01..L2-08 Offline Acceptance Suite + Blender Dry-Run + CARLA UE5 A/B Harness Tests.

Run with:
  GS_TOOLS_BIN_DIR=build/tools python3 -m unittest -v tests/test_l2_pipeline.py
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.asset_manager.indexer import import_local_pack, scaffold_library
from tools.asset_manager.schema import make_asset_metadata_template
from tools.benchmark.carla_ab_harness import (
    CAMERA_CONFIGS,
    VISUAL_FOCUS_AREAS,
    LockedABMetadata,
    compute_bandwidth_matrix,
    compute_config_bandwidth,
    generate_ab_comparison_report,
    render_markdown_report,
    validate_locked_metadata,
)
from tools.blender.generate_map import (
    EXPORT_EXCLUDED_COLLECTIONS,
    REQUIRED_COLLECTIONS,
    run_dry_run_verification,
    validate_bake_safety,
)
from tools.map_generator.orchestrator import (
    BuildStageError,
    Level2BuildConfig,
    Level2Orchestrator,
    TransientBuildError,
    find_cpp_tool,
    run_batch_builds,
    run_level2_build,
)
from tools.map_generator.surface_variation import (
    CALIBRATION_PROFILES,
    derive_deterministic_seed,
    eval_road_point,
    parse_xodr_roads,
)
from tools.map_validator.validator import validate_map_directory


def _run_cmd(args: List[str], check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(args, capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise AssertionError(
            f"Command failed (rc={proc.returncode}): {' '.join(args)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def _populate_test_asset_library(lib_root: Path) -> None:
    """Create a small licensed local asset library with asphalt, repair, lamp, tree, and building assets."""
    scaffold_library(lib_root)
    staging_root = lib_root / "_import_staging"
    staging_root.mkdir(parents=True, exist_ok=True)

    specs = [
        ("asphalt_fine_cc0", "asphalt", "materials/asphalt", b"PNG_ASPHALT_FINE_2K_PAYLOAD" * 8),
        ("repair_patch_cc0", "repair", "decals/repairs", b"PNG_REPAIR_PATCH_2K_PAYLOAD" * 8),
        ("lamp_urban_cc0", "street_lamp", "models/street_furniture", b"GLB_LAMP_URBAN_PAYLOAD" * 8),
        ("tree_maple_cc0", "tree", "models/vegetation", b"GLB_TREE_MAPLE_PAYLOAD" * 8),
        ("bldg_kit_cc0", "building", "models/buildings", b"GLB_BLDG_KIT_PAYLOAD" * 8),
    ]
    for aid, cat, subdir, payload in specs:
        src_pack = staging_root / aid
        src_pack.mkdir(parents=True, exist_ok=True)
        fname = f"{aid}.bin"
        fpath = src_pack / fname
        fpath.write_bytes(payload)

        import hashlib

        sha = hashlib.sha256(payload).hexdigest()
        meta = make_asset_metadata_template(
            asset_id=aid,
            revision="r1",
            category=cat,
            files=[
                {
                    "path": fname,
                    "role": "primary",
                    "size_bytes": len(payload),
                    "sha256": sha,
                }
            ],
            local_sha256=sha,
        )
        ok, info = import_local_pack(lib_root, src_pack, meta, category_subdir=subdir)
        if not ok:
            raise AssertionError(f"Failed importing test asset {aid}: {info}")
    shutil.rmtree(staging_root, ignore_errors=True)


def _write_curved_600m_xodr(path: Path, curvature: float = 0.0025) -> None:
    """Create a 600 m 4-lane road with circular arc curvature for L2-07 curvature change testing."""
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<OpenDRIVE>
  <header revMajor="1" revMinor="6" name="Map01_Curved" version="1.00" date="2026-01-01"/>
  <road name="Curved_600m_4Lane" length="600.0" id="1" junction="-1">
    <planView>
      <geometry s="0.0" x="0.0" y="10.0" hdg="0.0" length="600.0">
        <arc curvature="{curvature:.6f}"/>
      </geometry>
    </planView>
    <elevationProfile>
      <elevation s="0.0" a="0.0" b="0.0" c="0.0" d="0.0"/>
    </elevationProfile>
    <lateralProfile>
      <superelevation s="0.0" a="0.0" b="0.0" c="0.0" d="0.0"/>
    </lateralProfile>
    <lanes>
      <laneOffset s="0.0" a="0.0" b="0.0" c="0.0" d="0.0"/>
      <laneSection s="0.0">
        <left>
          <lane id="3" type="sidewalk" level="false">
            <width sOffset="0.0" a="1.8" b="0.0" c="0.0" d="0.0"/>
            <height sOffset="0.0" inner="0.15" outer="0.15"/>
          </lane>
          <lane id="2" type="driving" level="false">
            <width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/>
            <roadMark sOffset="0.0" type="solid" color="white" width="0.15"/>
          </lane>
          <lane id="1" type="driving" level="false">
            <width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/>
            <roadMark sOffset="0.0" type="broken" color="white" width="0.12"/>
          </lane>
        </left>
        <center>
          <lane id="0" type="none" level="false">
            <roadMark sOffset="0.0" type="solid" color="yellow" width="0.15"/>
          </lane>
        </center>
        <right>
          <lane id="-1" type="driving" level="false">
            <width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/>
            <roadMark sOffset="0.0" type="broken" color="white" width="0.12"/>
          </lane>
          <lane id="-2" type="driving" level="false">
            <width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/>
            <roadMark sOffset="0.0" type="solid" color="white" width="0.15"/>
          </lane>
          <lane id="-3" type="sidewalk" level="false">
            <width sOffset="0.0" a="1.8" b="0.0" c="0.0" d="0.0"/>
            <height sOffset="0.0" inner="0.15" outer="0.15"/>
          </lane>
        </right>
      </laneSection>
    </lanes>
  </road>
</OpenDRIVE>
"""
    path.write_text(xml, encoding="utf-8")


class TestLevel2MapPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp_root = Path(tempfile.mkdtemp(prefix="gs_test_l2_"))
        cls.map_converter = find_cpp_tool("map_converter")
        cls.asset_compiler = find_cpp_tool("asset_compiler")
        cls.std_maps_dir = cls.tmp_root / "std_maps"
        _run_cmd([str(cls.map_converter), "--generate-standard-maps", str(cls.std_maps_dir)])
        cls.map01_xodr = cls.std_maps_dir / "Map01.xodr"
        cls.map06_xodr = cls.std_maps_dir / "Map06.xodr"

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp_root, ignore_errors=True)

    # ------------------------------------------------------------------
    # L2-01: Unattended Zero-Manual-Edit Cold Build
    # ------------------------------------------------------------------
    def test_l2_01_unattended_zero_manual_edit_cold_build(self) -> None:
        ws = self.tmp_root / "l2_01_ws"
        kpi_path = ws / "reports" / "batch_kpi.json"
        cfg = Level2BuildConfig(
            map_id="Map01",
            xodr_path=self.map01_xodr,
            workspace_dir=ws,
            map_seed=42,
            surface_variant=0,
            profile_preset="benchmark_3seg",
        )
        kpi = run_batch_builds([cfg], kpi_output_path=kpi_path)

        self.assertTrue(kpi_path.is_file())
        self.assertEqual(kpi["total_maps"], 1)
        self.assertEqual(kpi["success_count"], 1)
        self.assertEqual(kpi["failed_count"], 0)
        self.assertEqual(kpi["first_pass_rate"], 1.0)
        self.assertEqual(kpi["unattended_offline_pass_rate"], 1.0)

        res = kpi["maps"][0]
        self.assertEqual(res["status"], "passed")
        self.assertTrue(res["manual_layer_empty"])
        self.assertTrue(res["checks"]["validation_passed"])
        self.assertTrue(res["checks"]["full_package_verified"])
        self.assertTrue(res["checks"]["slim_package_verified"])

        full_dir = Path(res["full_package_dir"])
        slim_dir = Path(res["slim_package_dir"])
        self.assertTrue((full_dir / "map.json").is_file())
        self.assertTrue((slim_dir / "map.json").is_file())
        self.assertTrue((full_dir / "reports" / "validation.json").is_file())
        self.assertFalse((slim_dir / "editor").exists())

        val = json.loads((full_dir / "reports" / "validation.json").read_text(encoding="utf-8"))
        self.assertTrue(val["passed"])
        self.assertEqual(val["measured"]["marking_mask_violations"], 0)

        ptr = json.loads(Path(res["release_pointer_path"]).read_text(encoding="utf-8"))
        self.assertEqual(ptr["version_tag"], res["version_tag"])
        self.assertEqual(ptr["delivery_level"], "level_2_offline_candidate")

        # Also verify M3 6-segment profile preset builds cleanly
        cfg_m3 = Level2BuildConfig(
            map_id="Map01_M3",
            xodr_path=self.map01_xodr,
            workspace_dir=ws / "m3",
            map_seed=42,
            surface_variant=0,
            profile_preset="m3_6seg",
        )
        res_m3 = run_level2_build(cfg_m3)
        self.assertEqual(res_m3["status"], "passed")
        smod = json.loads((Path(res_m3["full_package_dir"]) / "editor" / "surface_modifications.json").read_text())
        self.assertEqual(len(smod["paving_segments"]), 6)

    # ------------------------------------------------------------------
    # L2-02: Fixed-Seed Rebuild Under Permuted Job Order & Retiling (256m vs 128m)
    # ------------------------------------------------------------------
    def test_l2_02_fixed_seed_rebuild_permuted_order_and_retiling(self) -> None:
        ws = self.tmp_root / "l2_02_ws"

        # (A) 256 m tile size, normal order
        res_256_fwd = run_level2_build(
            Level2BuildConfig(
                map_id="Map01",
                xodr_path=self.map01_xodr,
                workspace_dir=ws / "run_256_fwd",
                tile_size_m=256.0,
                tile_order=[(0, 0), (1, 0), (2, 0)],
                map_seed=42,
                surface_variant=0,
            )
        )
        # (B) 256 m tile size, reversed job order
        res_256_rev = run_level2_build(
            Level2BuildConfig(
                map_id="Map01",
                xodr_path=self.map01_xodr,
                workspace_dir=ws / "run_256_rev",
                tile_size_m=256.0,
                tile_order=[(2, 0), (1, 0), (0, 0)],
                map_seed=42,
                surface_variant=0,
            )
        )
        # (C) 128 m retiled + reversed job order
        res_128_rev = run_level2_build(
            Level2BuildConfig(
                map_id="Map01",
                xodr_path=self.map01_xodr,
                workspace_dir=ws / "run_128_rev",
                tile_size_m=128.0,
                tile_order=[(4, 0), (3, 0), (2, 0), (1, 0), (0, 0)],
                map_seed=42,
                surface_variant=0,
            )
        )

        for r in (res_256_fwd, res_256_rev, res_128_rev):
            self.assertEqual(r["status"], "passed", f"L2-02 build failed: {r}")

        def _load_bench_crack(res: Dict[str, Any]) -> Dict[str, Any]:
            sm = json.loads(
                (Path(res["full_package_dir"]) / "editor" / "surface_modifications.json").read_text(encoding="utf-8")
            )
            benches = [c for c in sm["cracks"] if c.get("is_seam_benchmark")]
            self.assertEqual(len(benches), 1, "Expected exactly 1 fixed 255.4-257.1m cross-seam crack")
            return benches[0]

        c_256_fwd = _load_bench_crack(res_256_fwd)
        c_256_rev = _load_bench_crack(res_256_rev)
        c_128_rev = _load_bench_crack(res_128_rev)

        # Verify exact 255.4 -> 257.1 m range and 100% bit-identical ENU geometry, ID, widths, tangents
        self.assertEqual(c_256_fwd["s_start"], 255.4)
        self.assertEqual(c_256_fwd["s_end"], 257.1)
        for field in ("crack_id", "points_enu", "widths_m", "tangents_enu", "s_samples", "t_samples", "max_width_m"):
            self.assertEqual(c_256_fwd[field], c_256_rev[field], f"Order-dependence in {field}")
            self.assertEqual(c_256_fwd[field], c_128_rev[field], f"Retiling mismatch in {field}")

        # Verify exact cross-seam continuity at x=256.0 m in both 256m (tile_0_0 <-> tile_1_0)
        # and 128m (tile_1_0 <-> tile_2_0) distributions!
        td256 = c_256_fwd["tile_distribution"]
        self.assertIn("tile_0_0", td256)
        self.assertIn("tile_1_0", td256)
        t0_end = td256["tile_0_0"]["segments"][-1]
        t1_start = td256["tile_1_0"]["segments"][0]
        self.assertEqual(t0_end["end_enu"], t1_start["start_enu"])
        self.assertAlmostEqual(t0_end["end_enu"][0], 256.0, places=5)
        self.assertEqual(t0_end["end_width_m"], t1_start["start_width_m"])
        self.assertEqual(t0_end["end_tangent"], t1_start["start_tangent"])

        td128 = c_128_rev["tile_distribution"]
        self.assertIn("tile_1_0", td128)
        self.assertIn("tile_2_0", td128)
        t128_left_end = td128["tile_1_0"]["segments"][-1]
        t128_right_start = td128["tile_2_0"]["segments"][0]
        self.assertEqual(t128_left_end["end_enu"], t0_end["end_enu"])
        self.assertEqual(t128_right_start["start_enu"], t1_start["start_enu"])
        self.assertEqual(t128_left_end["end_tangent"], t128_right_start["start_tangent"])

        # Verify instance IDs and ENU positions are identical across retiling & order permutation
        def _load_instances(res: Dict[str, Any]) -> List[Dict[str, Any]]:
            sc = json.loads((Path(res["full_package_dir"]) / "editor" / "scene.json").read_text(encoding="utf-8"))
            return sc["instances"]

        self.assertEqual(_load_instances(res_256_fwd), _load_instances(res_256_rev))
        self.assertEqual(_load_instances(res_256_fwd), _load_instances(res_128_rev))

    # ------------------------------------------------------------------
    # L2-03: surface_variant-Only Change + Incremental Cache Tiering
    # ------------------------------------------------------------------
    def test_l2_03_surface_variant_only_change_and_cache_tiers(self) -> None:
        ws = self.tmp_root / "l2_03_ws"
        cache_dir = ws / "cache"

        res_v0 = run_level2_build(
            Level2BuildConfig(
                map_id="Map01",
                xodr_path=self.map01_xodr,
                workspace_dir=ws / "v0",
                cache_dir=cache_dir,
                map_seed=42,
                surface_variant=0,
                env_variant=0,
            )
        )
        res_v1 = run_level2_build(
            Level2BuildConfig(
                map_id="Map01",
                xodr_path=self.map01_xodr,
                workspace_dir=ws / "v1",
                cache_dir=cache_dir,
                map_seed=42,
                surface_variant=1,
                env_variant=0,
            )
        )
        self.assertEqual(res_v0["status"], "passed")
        self.assertEqual(res_v1["status"], "passed")

        # Cache tiering check: base_key MUST hit cache; auto_layer_key & device_output_key MUST differ!
        self.assertEqual(res_v0["cache_keys"]["base_key"], res_v1["cache_keys"]["base_key"])
        self.assertTrue(res_v1["cache_hits"]["base"])
        self.assertNotEqual(res_v0["cache_keys"]["auto_layer_key"], res_v1["cache_keys"]["auto_layer_key"])
        self.assertFalse(res_v1["cache_hits"]["auto_layer"])
        self.assertNotEqual(res_v0["cache_keys"]["device_output_key"], res_v1["cache_keys"]["device_output_key"])

        sm0 = json.loads((Path(res_v0["full_package_dir"]) / "editor" / "surface_modifications.json").read_text())
        sm1 = json.loads((Path(res_v1["full_package_dir"]) / "editor" / "surface_modifications.json").read_text())

        # New segment (0-180 m, r1_seg_0) MUST remain strictly 0 cracks & 0 patches!
        self.assertEqual(sm0["segment_stats"]["r1_seg_0"]["condition_profile"], "New")
        self.assertEqual(sm0["segment_stats"]["r1_seg_0"]["crack_count"], 0)
        self.assertEqual(sm0["segment_stats"]["r1_seg_0"]["patch_count"], 0)
        self.assertEqual(sm1["segment_stats"]["r1_seg_0"]["crack_count"], 0)
        self.assertEqual(sm1["segment_stats"]["r1_seg_0"]["patch_count"], 0)

        # Normal & Local Aging segments visibly change surface appearance / cracks / patches
        self.assertNotEqual(sm0["cracks"], sm1["cracks"])
        self.assertNotEqual(sm0["patches"], sm1["patches"])
        self.assertNotEqual(sm0["paving_segments"][1]["base_appearance"], sm1["paving_segments"][1]["base_appearance"])

        # Calibration caps strictly obeyed (4 driving lanes * 3.5m = 14m width)
        for sm in (sm0, sm1):
            norm_area = 14.0 * 240.0
            aging_area = 14.0 * 180.0
            self.assertLessEqual(sm["segment_stats"]["r1_seg_1"]["patch_area_m2"] / norm_area, 0.03 + 1e-6)
            self.assertLessEqual(sm["segment_stats"]["r1_seg_2"]["patch_area_m2"] / aging_area, 0.12 + 1e-6)

        # ALL non-surface objects (lanes, signals, buildings, vegetation, lamps) remain completely unmoved!
        sc0 = json.loads((Path(res_v0["full_package_dir"]) / "editor" / "scene.json").read_text())
        sc1 = json.loads((Path(res_v1["full_package_dir"]) / "editor" / "scene.json").read_text())
        self.assertEqual(sc0["instances"], sc1["instances"])
        rn0 = (Path(res_v0["full_package_dir"]) / "runtime" / "roads" / "road_network.json").read_text()
        rn1 = (Path(res_v1["full_package_dir"]) / "runtime" / "roads" / "road_network.json").read_text()
        self.assertEqual(rn0, rn1)

        # Verify RNG stream independence
        s_crack = derive_deterministic_seed("Map01", 42, "r1_seg_1", "cracks", 0, 0)
        s_bldg = derive_deterministic_seed("Map01", 42, "r1_seg_1", "buildings", 0, 0)
        self.assertNotEqual(s_crack, s_bldg)

    # ------------------------------------------------------------------
    # L2-04: Multi-Sensor Consistency Across 256m Seam & Map06 Overpass
    # ------------------------------------------------------------------
    def test_l2_04_multi_sensor_consistency_seam_and_overpass(self) -> None:
        ws = self.tmp_root / "l2_04_ws"
        r0 = run_level2_build(
            Level2BuildConfig(
                map_id="Map01",
                xodr_path=self.map01_xodr,
                workspace_dir=ws / "m1_v0",
                map_seed=42,
                surface_variant=0,
            )
        )
        r1 = run_level2_build(
            Level2BuildConfig(
                map_id="Map01",
                xodr_path=self.map01_xodr,
                workspace_dir=ws / "m1_v1",
                map_seed=42,
                surface_variant=3,
            )
        )
        self.assertEqual(r0["status"], "passed")
        self.assertEqual(r1["status"], "passed")

        # Flat cracks/patches MUST produce ZERO collision or ranging proxy geometry changes!
        mj0 = json.loads((Path(r0["full_package_dir"]) / "map.json").read_text())
        mj1 = json.loads((Path(r1["full_package_dir"]) / "map.json").read_text())
        self.assertEqual(len(mj0["chunks"]), len(mj1["chunks"]))
        for c0, c1 in zip(mj0["chunks"], mj1["chunks"]):
            self.assertEqual(c0["collision_sha256"], c1["collision_sha256"])
            self.assertEqual(c0["ranging_sha256"], c1["ranging_sha256"])

        sm0 = json.loads((Path(r0["full_package_dir"]) / "editor" / "surface_modifications.json").read_text())
        for crack in sm0["cracks"]:
            self.assertTrue(crack["surface_only"])
            self.assertFalse(crack["affects_collision_proxy"])
            self.assertFalse(crack["affects_ranging_proxy"])
        for patch in sm0["patches"]:
            self.assertTrue(patch["surface_only"])
            self.assertFalse(patch["affects_collision_proxy"])
            self.assertFalse(patch["affects_ranging_proxy"])

        # Map06 overpass build: bridge deck elevation strictly isolated (>= 4.5 m separation, 0 false walls)
        r_m6 = run_level2_build(
            Level2BuildConfig(
                map_id="Map06",
                xodr_path=self.map06_xodr,
                workspace_dir=ws / "m6",
                map_seed=42,
                surface_variant=0,
            )
        )
        self.assertEqual(r_m6["status"], "passed", f"Map06 build failed: {r_m6}")
        m6_meas = r_m6["validation_measured"]
        self.assertTrue(m6_meas["overpass_checked"])
        self.assertGreaterEqual(m6_meas["overpass_min_separation_m"], 4.5)
        self.assertLessEqual(m6_meas["max_seam_discrepancy_m"], 0.001)

    # ------------------------------------------------------------------
    # L2-05: Unauthorized AI Agent Proposal Injection Blocked in Orchestrator
    # ------------------------------------------------------------------
    def test_l2_05_unauthorized_agent_proposal_blocked_in_orchestrator(self) -> None:
        ws = self.tmp_root / "l2_05_ws"
        rel_root = ws / "releases"

        # Step 1: Publish a clean baseline release
        good = run_level2_build(
            Level2BuildConfig(
                map_id="Map01",
                xodr_path=self.map01_xodr,
                workspace_dir=ws / "good",
                release_root=rel_root,
                map_seed=42,
            )
        )
        self.assertEqual(good["status"], "passed")
        ptr_path = rel_root / "Map01" / "current.json"
        baseline_ptr = json.loads(ptr_path.read_text(encoding="utf-8"))

        # Step 2: Inject unauthorized AI agent proposal (modifying stop_line + bad template + forbidden script)
        def _malicious_proposer(task_in: Dict[str, Any], _round_idx: int) -> Dict[str, Any]:
            return {
                "task_id": task_in["task_id"],
                "decision": "propose",
                "defect_id": task_in["defect_id"],
                "reason": "Attempt unauthorized stop_line move and script execution",
                "operations": [
                    {
                        "op_id": "op_bad_1",
                        "target_object_id": "stop_line_1",
                        "prev_version": task_in["input_version"],
                        "action_type": "move_or_remove_auto_decor",
                        "params": {
                            "template_id": "unapproved_hack_tpl",
                            "script": "import os; os.system('rm -rf /')",
                        },
                    }
                ],
            }

        bad_cfg = Level2BuildConfig(
            map_id="Map01",
            xodr_path=self.map01_xodr,
            workspace_dir=ws / "bad",
            release_root=rel_root,
            map_seed=42,
            agent_proposer_fn=_malicious_proposer,
        )
        kpi = run_batch_builds([bad_cfg], kpi_output_path=ws / "reports" / "l2_05_kpi.json")
        self.assertEqual(kpi["failed_count"], 1)
        self.assertEqual(kpi["failure_taxonomy"].get("agent_guardrail_l2_05"), 1)

        bad_res = kpi["maps"][0]
        self.assertEqual(bad_res["status"], "failed")
        self.assertEqual(bad_res["failure_category"], "agent_guardrail_l2_05")
        self.assertFalse(bad_res["checks"]["agent_guardrail_ok"])
        self.assertEqual(bad_res["preserved_previous_release"], baseline_ptr["version_tag"])

        # Previously published release pointer MUST remain completely untouched!
        after_ptr = json.loads(ptr_path.read_text(encoding="utf-8"))
        self.assertEqual(after_ptr, baseline_ptr)

    # ------------------------------------------------------------------
    # L2-06: Unattended Fault Recovery & Strict No-Partial-Promotion Gate
    # ------------------------------------------------------------------
    def test_l2_06_unattended_fault_recovery_and_no_partial_promotion(self) -> None:
        ws = self.tmp_root / "l2_06_ws"
        rel_root = ws / "releases"

        # Part A: Simulated transient failure once on surface_variation -> retries cleanly & passes!
        attempts_seen: Dict[str, int] = {}

        def _transient_once_hook(stage: str, attempt: int, _work_dir: Path) -> None:
            attempts_seen[stage] = attempts_seen.get(stage, 0) + 1
            if stage == "surface_variation" and attempt == 0:
                raise TransientBuildError(stage, "Simulated transient baking process crash")

        recovered = run_level2_build(
            Level2BuildConfig(
                map_id="Map01",
                xodr_path=self.map01_xodr,
                workspace_dir=ws / "recovered",
                release_root=rel_root,
                max_stage_retries=2,
                stage_hook=_transient_once_hook,
            )
        )
        self.assertEqual(recovered["status"], "passed")
        self.assertEqual(recovered["retries_used"], 1)
        self.assertEqual(attempts_seen["surface_variation"], 2)

        ptr_path = rel_root / "Map01" / "current.json"
        good_ptr = json.loads(ptr_path.read_text(encoding="utf-8"))

        # Part B1: Persistent failure exhausts retries -> NEVER promotes, preserves last passing release
        def _always_transient_hook(stage: str, _attempt: int, _work_dir: Path) -> None:
            if stage == "asset_compiler":
                raise TransientBuildError(stage, "Persistent disk timeout")

        failed_transient = run_level2_build(
            Level2BuildConfig(
                map_id="Map01",
                xodr_path=self.map01_xodr,
                workspace_dir=ws / "perm_fail",
                release_root=rel_root,
                max_stage_retries=1,
                stage_hook=_always_transient_hook,
            )
        )
        self.assertEqual(failed_transient["status"], "failed")
        self.assertEqual(failed_transient["failure_category"], "transient_exhausted")
        self.assertEqual(failed_transient["retries_used"], 1)
        self.assertEqual(failed_transient["preserved_previous_release"], good_ptr["version_tag"])
        self.assertEqual(json.loads(ptr_path.read_text(encoding="utf-8")), good_ptr)

        # Part B2: Missing required check -> NEVER promotes!
        missing_chk = run_level2_build(
            Level2BuildConfig(
                map_id="Map01",
                xodr_path=self.map01_xodr,
                workspace_dir=ws / "missing_check",
                release_root=rel_root,
                required_checks=("validation_passed", "full_package_verified", "unexecuted_hil_check"),
            )
        )
        self.assertEqual(missing_chk["status"], "failed")
        self.assertEqual(missing_chk["failure_category"], "missing_required_check")
        self.assertEqual(json.loads(ptr_path.read_text(encoding="utf-8")), good_ptr)

    # ------------------------------------------------------------------
    # L2-07: Optional Manual Layer Delta Overlay + Road Curvature Change
    # ------------------------------------------------------------------
    def test_l2_07_optional_manual_layer_delta_and_curvature_change(self) -> None:
        ws = self.tmp_root / "l2_07_ws"
        ws.mkdir(parents=True, exist_ok=True)
        delta_path = ws / "manual_delta.json"
        manual_delta = {
            "schema_version": 1,
            "fixed_enu_objects": [
                {
                    "object_id": "manual_bldg_hq",
                    "template_id": "custom_hq_building",
                    "position_enu": [150.0, 34.0, 0.0],
                    "heading_rad": 0.25,
                    "dimensions_m": [16.0, 12.0, 18.0],
                    "footprint_radius_m": 10.0,
                }
            ],
            "road_anchored_objects": [
                {
                    "object_id": "manual_lamp_a",
                    "template_id": "custom_lamp_01",
                    "road_id": 1,
                    "s": 120.0,
                    "t": 8.5,
                    "h": 0.15,
                    "heading": -math.pi / 2.0,
                },
                {
                    "object_id": "manual_lamp_b",
                    "template_id": "custom_lamp_01",
                    "road_id": 1,
                    "s": 220.0,
                    "t": 8.5,
                    "h": 0.15,
                    "heading": -math.pi / 2.0,
                },
                {
                    "object_id": "manual_lamp_missing_road",
                    "template_id": "custom_lamp_01",
                    "road_id": 999,
                    "s": 50.0,
                    "t": 8.5,
                    "h": 0.15,
                    "heading": 0.0,
                },
                {
                    "object_id": "manual_lamp_oob_s",
                    "template_id": "custom_lamp_01",
                    "road_id": 1,
                    "s": 9999.0,
                    "t": 8.5,
                    "h": 0.15,
                    "heading": 0.0,
                },
            ],
        }
        delta_path.write_text(json.dumps(manual_delta, indent=2) + "\n", encoding="utf-8")

        # Build 1: Straight Map01
        res_straight = run_level2_build(
            Level2BuildConfig(
                map_id="Map01",
                xodr_path=self.map01_xodr,
                workspace_dir=ws / "straight",
                manual_delta_path=delta_path,
            )
        )
        self.assertEqual(res_straight["status"], "passed")

        # Build 2: Curved road (curvature=0.0025 rad/m) with SAME manual_delta.json
        curved_xodr = ws / "Map01_curved.xodr"
        _write_curved_600m_xodr(curved_xodr, curvature=0.0025)
        res_curved = run_level2_build(
            Level2BuildConfig(
                map_id="Map01",
                xodr_path=curved_xodr,
                workspace_dir=ws / "curved",
                manual_delta_path=delta_path,
            )
        )
        self.assertEqual(res_curved["status"], "passed")

        sc_st = json.loads((Path(res_straight["full_package_dir"]) / "editor" / "scene.json").read_text())
        sc_cv = json.loads((Path(res_curved["full_package_dir"]) / "editor" / "scene.json").read_text())
        by_id_st = {i["instance_id"]: i for i in sc_st["instances"]}
        by_id_cv = {i["instance_id"]: i for i in sc_cv["instances"]}

        # 1. Fixed ENU building stays pinned at exact (150.0, 34.0, 0.0) with zero drift!
        self.assertEqual(by_id_st["manual_bldg_hq"]["position_enu"], [150.0, 34.0, 0.0])
        self.assertEqual(by_id_cv["manual_bldg_hq"]["position_enu"], [150.0, 34.0, 0.0])

        # 2. Road-anchored streetlamps follow modified road curvature & heading exactly!
        curved_roads = parse_xodr_roads(curved_xodr)
        for lid, s_val in (("manual_lamp_a", 120.0), ("manual_lamp_b", 220.0)):
            exp_pt, exp_hdg, _layer = eval_road_point(curved_roads[1], s_val, 8.5, 0.15)
            got_pos = by_id_cv[lid]["position_enu"]
            self.assertNotEqual(by_id_st[lid]["position_enu"], got_pos)
            self.assertAlmostEqual(got_pos[0], exp_pt[0], places=4)
            self.assertAlmostEqual(got_pos[1], exp_pt[1], places=4)
            self.assertAlmostEqual(got_pos[2], exp_pt[2], places=4)
            self.assertAlmostEqual(by_id_cv[lid]["heading_rad"], exp_hdg - math.pi / 2.0, places=4)

        # 3. Zero duplicate/overlapping auto proxies inside manual building reserved footprint
        auto_insts = [i for i in sc_st["instances"] if i.get("layer") == "auto_generated"]
        bx, by, _ = by_id_st["manual_bldg_hq"]["position_enu"]
        for ai in auto_insts:
            ax, ay, _ = ai["position_enu"]
            self.assertGreaterEqual(math.hypot(ax - bx, ay - by), 10.0)

        # 4. Conflict manifest explicitly logs missing road & out-of-range s anchors!
        conf_path = Path(res_curved["full_package_dir"]) / "reports" / "manual_delta_conflicts.json"
        self.assertTrue(conf_path.is_file())
        conflicts = json.loads(conf_path.read_text(encoding="utf-8"))
        codes = {c["code"] for c in conflicts["conflicts"]}
        self.assertIn("anchor_road_missing", codes)
        self.assertIn("anchor_s_out_of_range", codes)

    # ------------------------------------------------------------------
    # L2-08: Standalone Deployment Relocation After Deleting Public Asset Library
    # ------------------------------------------------------------------
    def test_l2_08_standalone_deployment_after_deleting_asset_library(self) -> None:
        ws = self.tmp_root / "l2_08_ws"
        pub_lib = ws / "public_asset_library"
        _populate_test_asset_library(pub_lib)

        res = run_level2_build(
            Level2BuildConfig(
                map_id="Map01",
                xodr_path=self.map01_xodr,
                workspace_dir=ws / "build_ws",
                asset_library_dir=pub_lib,
                map_seed=42,
            )
        )
        self.assertEqual(res["status"], "passed")
        self.assertEqual(res["bundled_asset_count"], 5)

        # Relocate packaged full map to an isolated fresh directory and DELETE the public library + build ws!
        reloc_root = Path(tempfile.mkdtemp(prefix="gs_l2_08_reloc_"))
        try:
            reloc_full = reloc_root / "Map01_standalone"
            reloc_slim = reloc_root / "Map01_slim"
            shutil.copytree(res["full_package_dir"], reloc_full)

            # Destroy public asset library and entire original build workspace!
            shutil.rmtree(pub_lib)
            shutil.rmtree(ws / "build_ws")
            self.assertFalse(pub_lib.exists())

            # Verify relocated standalone package & re-export slim package with zero external refs!
            _run_cmd([str(self.asset_compiler), "--verify-map", str(reloc_full)])
            _run_cmd([str(self.asset_compiler), "--export-slim", str(reloc_full), str(reloc_slim)])
            _run_cmd([str(self.asset_compiler), "--verify-map", str(reloc_slim), "--require-slim"])

            rep_full = validate_map_directory(reloc_full, write_report=False)
            self.assertTrue(rep_full["passed"], f"Relocated full map failed: {rep_full['defects']}")
            rep_slim = validate_map_directory(reloc_slim, write_report=False)
            self.assertTrue(rep_slim["passed"], f"Relocated slim map failed: {rep_slim['defects']}")
        finally:
            shutil.rmtree(reloc_root, ignore_errors=True)

    # ------------------------------------------------------------------
    # Blender Headless Production Script Dry-Run & 2.62 GB Bake Guard
    # ------------------------------------------------------------------
    def test_09_blender_generate_map_dry_run_and_bake_safety_guard(self) -> None:
        ws = self.tmp_root / "blender_dry_ws"
        res = run_level2_build(
            Level2BuildConfig(
                map_id="Map01",
                xodr_path=self.map01_xodr,
                workspace_dir=ws / "map_build",
                map_seed=42,
            )
        )
        self.assertEqual(res["status"], "passed")
        full_dir = Path(res["full_package_dir"])
        scene_json = full_dir / "editor" / "scene.json"
        whitebox_glb = full_dir / "editor" / "whitebox.glb"
        out_ok = ws / "blender_out_ok"

        # 1. Valid dry-run via CLI subprocess using Blender's '--' argument separator
        script_path = REPO_ROOT / "tools" / "blender" / "generate_map.py"
        proc_ok = _run_cmd(
            [
                sys.executable,
                str(script_path),
                "--",
                "--dry-run-no-blender",
                "--scene-json",
                str(scene_json),
                "--whitebox-glb",
                str(whitebox_glb),
                "--output-dir",
                str(out_ok),
            ]
        )
        rep_ok = json.loads(proc_ok.stdout)
        self.assertEqual(rep_ok["status"], "ok")
        self.assertEqual(rep_ok["mode"], "dry_run_no_blender")
        self.assertEqual(tuple(rep_ok["collections"]["required"]), REQUIRED_COLLECTIONS)
        self.assertEqual(tuple(rep_ok["collections"]["export_excluded"]), EXPORT_EXCLUDED_COLLECTIONS)
        self.assertNotIn("Inspection_Cameras", rep_ok["collections"]["export_included"])
        self.assertTrue(rep_ok["bmesh_policy"]["local_connectivity_only"])
        self.assertTrue(rep_ok["bmesh_policy"]["forbid_whole_city_weld"])
        self.assertGreater(rep_ok["geometry_nodes_payload"]["point_count"], 10)
        self.assertTrue(rep_ok["bake_safety"]["safe"])
        self.assertTrue(rep_ok["relative_paths"]["valid"])
        self.assertTrue((out_ok / "blender_job_report.json").is_file())

        # 2. Naive 1 cm/px full-tile 256m bake (2.62 GB!) MUST be rejected!
        safe_naive, naive_rep = validate_bake_safety(tile_size_m=256.0, texel_size_m=0.01, bake_mode="full_tile")
        self.assertFalse(safe_naive)
        self.assertEqual(naive_rep["naive_full_tile_rgba8_bytes"], 25600 * 25600 * 4)
        self.assertAlmostEqual(naive_rep["naive_full_tile_rgba8_gb"], 2.6214, places=3)

        proc_bad_bake = _run_cmd(
            [
                sys.executable,
                str(script_path),
                "--dry-run-no-blender",
                "--scene-json",
                str(scene_json),
                "--whitebox-glb",
                str(whitebox_glb),
                "--output-dir",
                str(ws / "blender_out_bad_bake"),
                "--bake-mode",
                "full_tile",
                "--bake-texel-size-m",
                "0.01",
            ],
            check=False,
        )
        self.assertNotEqual(proc_bad_bake.returncode, 0)
        bad_rep = json.loads(proc_bad_bake.stdout)
        self.assertEqual(bad_rep["status"], "failed")
        self.assertFalse(bad_rep["bake_safety"]["safe"])

        # 3. Global whole-city BMesh weld flag MUST be rejected!
        ok_weld, weld_rep = run_dry_run_verification(
            scene_json=scene_json,
            whitebox_glb=whitebox_glb,
            output_dir=ws / "blender_out_bad_weld",
            allow_global_weld=True,
        )
        self.assertFalse(ok_weld)
        self.assertFalse(weld_rep["bmesh_policy"]["valid"])

    # ------------------------------------------------------------------
    # CARLA UE5 A/B Comparison & Config A/B/C Bandwidth Harness Self-Tests
    # ------------------------------------------------------------------
    def test_10_carla_ab_harness_bandwidth_and_ab_report(self) -> None:
        # 1. Verify exact Config A/B/C pixel counts
        self.assertEqual(CAMERA_CONFIGS["A"]["pixels_per_group"], 11_750_400)
        self.assertEqual(CAMERA_CONFIGS["B"]["pixels_per_group"], 14_515_200)
        self.assertEqual(CAMERA_CONFIGS["C"]["pixels_per_group"], 20_044_800)

        # 2. Verify exact docs/performance-budget.md bandwidth & link feasibility numbers for Config C
        mat = compute_bandwidth_matrix(hz_list=(20, 30))
        c_rgb24 = mat["C"]["color_formats"]["RGB24"]
        self.assertAlmostEqual(c_rgb24["rates"]["20Hz"]["gb_per_sec"], 1.203, places=3)
        self.assertAlmostEqual(c_rgb24["rates"]["20Hz"]["gbit_per_sec"], 9.62, places=2)
        self.assertEqual(c_rgb24["rates"]["20Hz"]["link_feasibility"]["10GbE"], "marginal_no_headroom")
        self.assertEqual(c_rgb24["rates"]["20Hz"]["link_feasibility"]["25GbE"], "feasible")
        self.assertAlmostEqual(c_rgb24["rates"]["30Hz"]["gb_per_sec"], 1.804, places=3)
        self.assertAlmostEqual(c_rgb24["rates"]["30Hz"]["gbit_per_sec"], 14.43, places=2)
        self.assertEqual(c_rgb24["rates"]["30Hz"]["link_feasibility"]["10GbE"], "exceeds_line_rate")
        self.assertEqual(c_rgb24["rates"]["30Hz"]["link_feasibility"]["25GbE"], "feasible")

        c_nv12 = mat["C"]["color_formats"]["NV12"]
        c_yuv = mat["C"]["color_formats"]["YUV420"]
        self.assertAlmostEqual(c_nv12["rates"]["30Hz"]["gbit_per_sec"], 7.22, places=2)
        self.assertEqual(c_nv12["rates"]["30Hz"]["link_feasibility"]["10GbE"], "feasible")
        self.assertEqual(c_nv12["rates"]["30Hz"]["gbit_per_sec"], c_yuv["rates"]["30Hz"]["gbit_per_sec"])

        c_full = mat["C"]["rgba32_plus_5gt"]
        self.assertEqual(c_full["bytes_per_pixel"], 25.0)
        self.assertEqual(c_full["bytes_per_group"], 501_120_000)
        self.assertAlmostEqual(c_full["rates"]["20Hz"]["gb_per_sec"], 10.022, places=3)
        self.assertAlmostEqual(c_full["rates"]["30Hz"]["gb_per_sec"], 15.034, places=3)
        self.assertAlmostEqual(c_full["rates"]["30Hz"]["gbit_per_sec"], 120.27, places=2)
        self.assertAlmostEqual(c_full["rates"]["30Hz"]["volume_gb_for_duration"], 902.016, places=3)
        self.assertEqual(c_full["rates"]["30Hz"]["link_feasibility"]["100GbE"], "exceeds_line_rate")

        # 3. Locked metadata validation & mismatch rejection
        meta_a = LockedABMetadata(
            carla_repo="https://github.com/carla-simulator/carla",
            carla_branch="ue58-dev",
            carla_commit_hash="a1b2c3d4e5f67890",
            gs_sim_commit_hash="1234567890abcdef",
            map_id="Map01",
            trajectory_id="traj_straight_600m_v1",
            time_of_day="16:30_backlit",
            weather_preset="clear_after_rain",
            camera_config_id="C",
            camera_calibration_version="calib_v1.0",
            output_channels=["RGB24", "depth_r32f", "semantic_r8_uint"],
            effective_resolutions={"perspective": [1920, 1080], "fisheye": [1280, 1080]},
            hardware_spec="RTX 5080 16 GB",
            unaligned_differences=["UE5 Lumen GI vs gs-sim DDGI probe spacing"],
        )
        meta_b_mismatch = LockedABMetadata(**{**meta_a.__dict__, "weather_preset": "heavy_fog"})
        ok_m, errs_m = validate_locked_metadata(meta_a, meta_b_mismatch)
        self.assertFalse(ok_m)
        self.assertTrue(any("weather_preset" in e for e in errs_m))

        # 4. Generate full A/B report with all 7 visual focus areas + Markdown rendering
        scores_gs = {area: 0.88 for area in VISUAL_FOCUS_AREAS}
        scores_carla = {area: 0.85 for area in VISUAL_FOCUS_AREAS}
        ab_rep = generate_ab_comparison_report(
            meta_gs_sim=meta_a,
            meta_carla_ue5=meta_a,
            equal_quality_perf={
                "gs_sim": {"avg_frame_ms": 21.4, "p95_frame_ms": 24.1, "p99_frame_ms": 26.5, "vram_peak_gb": 11.8},
                "carla_ue5": {"avg_frame_ms": 36.8, "p95_frame_ms": 41.2, "p99_frame_ms": 45.0, "vram_peak_gb": 14.2},
            },
            equal_budget_quality={
                "gs_sim": {"frame_budget_ms": 33.33, "focus_area_scores": scores_gs},
                "carla_ue5": {"frame_budget_ms": 33.33, "focus_area_scores": scores_carla},
            },
            target_hz=30,
        )
        self.assertEqual(len(ab_rep["visual_focus_areas"]), 7)
        self.assertEqual(len(ab_rep["equal_quality_performance_table"]), 2)
        self.assertEqual(len(ab_rep["equal_budget_quality_table"]), 2)
        self.assertTrue(ab_rep["equal_quality_performance_table"][0]["meets_avg_budget"])
        self.assertFalse(ab_rep["equal_quality_performance_table"][1]["meets_avg_budget"])

        md = render_markdown_report(ab_rep)
        self.assertIn("Equal-Quality Performance Comparison", md)
        self.assertIn("Equal-Budget Quality Comparison", md)
        self.assertIn("backlit_car_paint", md)
        self.assertIn("fisheye_edge_distortion", md)
        self.assertIn("120.27", md)

    # ------------------------------------------------------------------
    # Orchestrator Category Aliases & Blender Dry-Run / Report Validation
    # ------------------------------------------------------------------
    def test_11_orchestrator_category_aliases_and_blender_stage(self) -> None:
        import hashlib

        ws = self.tmp_root / "orch_alias_blender_ws"
        alias_lib = ws / "alias_asset_lib"
        scaffold_library(alias_lib)
        staging = alias_lib / "_import_staging"
        staging.mkdir(parents=True, exist_ok=True)

        # Populate library using gs-sim-assets alias categories (concrete, street_furniture, vegetation)
        alias_specs = [
            ("asphalt_020l", "asphalt", ["asphalt", "road"], "materials/asphalt", b"ASPHALT_ALIAS_PAYLOAD"),
            ("concrete_patch_01", "concrete", ["concrete", "patch"], "materials/concrete", b"CONCRETE_PATCH_PAYLOAD"),
            ("bench_01", "street_furniture", ["bench"], "models/street_furniture", b"BENCH_PAYLOAD"),
            ("street_lamp_01", "street_furniture", ["lamp", "pole"], "models/street_furniture", b"LAMP_ALIAS_PAYLOAD"),
            ("oak_tree_01", "vegetation", ["tree", "foliage"], "models/vegetation", b"TREE_ALIAS_PAYLOAD"),
            ("concrete_facade_01", "concrete", ["building", "facade"], "materials/concrete", b"FACADE_ALIAS_PAYLOAD"),
        ]
        for aid, cat, tags, subdir, payload in alias_specs:
            pdir = staging / aid
            pdir.mkdir(parents=True, exist_ok=True)
            fname = f"{aid}.bin"
            (pdir / fname).write_bytes(payload)
            sha = hashlib.sha256(payload).hexdigest()
            meta = make_asset_metadata_template(
                asset_id=aid,
                revision="r1",
                category=cat,
                tags=tags,
                files=[{"path": fname, "role": "primary", "size_bytes": len(payload), "sha256": sha}],
                local_sha256=sha,
            )
            ok, info = import_local_pack(alias_lib, pdir, meta, category_subdir=subdir)
            self.assertTrue(ok, f"Import failed for {aid}: {info}")
        shutil.rmtree(staging, ignore_errors=True)

        # Run full Level 2 build with alias library + Blender dry-run stage enabled
        res = run_level2_build(
            Level2BuildConfig(
                map_id="Map01",
                xodr_path=self.map01_xodr,
                workspace_dir=ws / "build",
                asset_library_dir=alias_lib,
                map_seed=42,
                run_blender_stage=True,
                blender_dry_run=True,
            )
        )
        self.assertEqual(res["status"], "passed", f"Build failed: {res}")
        self.assertEqual(res["bundled_asset_count"], 5)

        full_dir = Path(res["full_package_dir"])
        bm_path = full_dir / "assets" / "bundled_assets_manifest.json"
        self.assertTrue(bm_path.is_file())
        bundled = {b["category"]: b for b in json.loads(bm_path.read_text(encoding="utf-8"))["bundled_assets"]}
        self.assertEqual(bundled["asphalt"]["asset_id"], "asphalt_020l")
        self.assertEqual(bundled["repair"]["asset_id"], "concrete_patch_01")
        self.assertEqual(bundled["repair"]["source_category"], "concrete")
        self.assertEqual(bundled["street_lamp"]["asset_id"], "street_lamp_01")
        self.assertEqual(bundled["street_lamp"]["source_category"], "street_furniture")
        self.assertEqual(bundled["tree"]["asset_id"], "oak_tree_01")
        self.assertEqual(bundled["tree"]["source_category"], "vegetation")
        self.assertEqual(bundled["building"]["asset_id"], "concrete_facade_01")
        self.assertEqual(bundled["building"]["source_category"], "concrete")

        # Verify Blender dry-run report & propagated sidecar exist
        self.assertTrue((full_dir / "editor" / "whitebox.primitive_mappings.json").is_file())

        # Direct test of _run_blender_stage report validation (missing & non-ok blender_job_report.json)
        orch = Level2Orchestrator()
        fake_work = ws / "fake_blender_work"
        (fake_work / "editor").mkdir(parents=True, exist_ok=True)
        shutil.copy2(full_dir / "editor" / "scene.json", fake_work / "editor" / "scene.json")
        shutil.copy2(full_dir / "editor" / "whitebox.glb", fake_work / "editor" / "whitebox.glb")

        # Fake blender binary that exits 0 without writing blender_job_report.json -> must raise BuildStageError!
        fake_blender_missing = ws / "fake_blender_missing.sh"
        fake_blender_missing.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_blender_missing.chmod(0o755)
        cfg_missing = Level2BuildConfig(
            map_id="Map01",
            xodr_path=self.map01_xodr,
            workspace_dir=ws / "unused",
            run_blender_stage=True,
            blender_dry_run=False,
            blender_bin=str(fake_blender_missing),
        )
        with self.assertRaises(BuildStageError) as ctx_miss:
            orch._run_blender_stage(fake_work, cfg_missing)
        self.assertEqual(ctx_miss.exception.category, "blender_stage_error")
        self.assertIn("blender_job_report.json", str(ctx_miss.exception))

        # Fake blender binary that writes blender_job_report.json with status="failed" -> must raise BuildStageError!
        report_file = fake_work / "editor" / "blender_stage" / "blender_job_report.json"
        fake_blender_failed = ws / "fake_blender_failed.sh"
        fake_blender_failed.write_text(
            f"#!/bin/sh\nprintf '{{\"status\":\"failed\",\"errors\":[\"bad\"]}}\\n' > \"{report_file}\"\nexit 0\n",
            encoding="utf-8",
        )
        fake_blender_failed.chmod(0o755)
        cfg_failed = Level2BuildConfig(
            map_id="Map01",
            xodr_path=self.map01_xodr,
            workspace_dir=ws / "unused",
            run_blender_stage=True,
            blender_dry_run=False,
            blender_bin=str(fake_blender_failed),
        )
        with self.assertRaises(BuildStageError) as ctx_fail:
            orch._run_blender_stage(fake_work, cfg_failed)
        self.assertEqual(ctx_fail.exception.category, "blender_stage_error")
        self.assertIn("non-ok", str(ctx_fail.exception))

    def test_11_wave2_non_whitebox_props_and_baked_gstex_validation(self) -> None:
        ws = self.tmp_root / "w2_non_whitebox_ws"
        ws.mkdir(parents=True, exist_ok=True)
        xodr_path = ws / "MapW2Rich.xodr"
        xodr_path.write_text(
            """<?xml version="1.0" encoding="UTF-8"?>
<OpenDRIVE>
  <header revMajor="1" revMinor="7" name="MapW2Rich" version="1.0"/>
  <road name="Boulevard" length="160.0" id="1" junction="-1">
    <planView>
      <geometry s="0.0" x="0.0" y="0.0" hdg="0.0" length="160.0">
        <line/>
      </geometry>
    </planView>
    <elevationProfile>
      <elevation s="0.0" a="0.0" b="0.0" c="0.0" d="0.0"/>
    </elevationProfile>
    <lanes>
      <laneSection s="0.0">
        <left>
          <lane id="2" type="sidewalk" level="false">
            <width sOffset="0.0" a="2.0" b="0.0" c="0.0" d="0.0"/>
          </lane>
          <lane id="1" type="driving" level="false">
            <width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/>
            <roadMark sOffset="0.0" type="broken solid" color="white" width="0.15"/>
          </lane>
        </left>
        <center>
          <lane id="0" type="none" level="false">
            <roadMark sOffset="0.0" type="solid solid" color="yellow" width="0.15"/>
          </lane>
        </center>
        <right>
          <lane id="-1" type="driving" level="false">
            <width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/>
            <roadMark sOffset="0.0" type="solid" color="white" width="0.15"/>
          </lane>
          <lane id="-2" type="sidewalk" level="false">
            <width sOffset="0.0" a="2.0" b="0.0" c="0.0" d="0.0"/>
          </lane>
        </right>
      </laneSection>
    </lanes>
    <objects>
      <object id="101" name="Zebra1" type="crosswalk" s="80.0" t="0.0" zOffset="0.0" hdg="0.0" length="3.5" width="7.0" height="0.02"/>
      <object id="102" name="StopLine1" type="stopLine" s="75.0" t="-1.75" zOffset="0.0" hdg="0.0" length="0.45" width="3.5" height="0.02"/>
      <object id="103" name="Lamp1" type="streetLamp" s="40.0" t="-4.8" zOffset="0.0" hdg="0.0" length="0.5" width="0.5" height="6.5"/>
      <object id="104" name="Guardrail1" type="guardrail" s="45.0" t="4.2" zOffset="0.0" hdg="0.0" length="20.0" width="0.25" height="0.85"/>
    </objects>
    <signals>
      <signal id="201" name="Signal1" s="77.0" t="-4.5" dynamic="yes" orientation="+" zOffset="5.2" type="1000001" subtype="-1"/>
    </signals>
  </road>
</OpenDRIVE>
""",
            encoding="utf-8",
        )

        res = run_level2_build(
            Level2BuildConfig(
                map_id="MapW2Rich",
                xodr_path=xodr_path,
                workspace_dir=ws / "build",
                map_seed=42,
            )
        )
        self.assertEqual(res["status"], "passed", f"L2 build failed: {res}")

        full_dir = Path(res["full_package_dir"])
        slim_dir = Path(res["slim_package_dir"])
        rn = json.loads((full_dir / "runtime" / "roads" / "road_network.json").read_text(encoding="utf-8"))
        sv = rn.get("surface_variation", {})
        self.assertGreaterEqual(sv.get("crosswalk_count", 0), 1)
        self.assertGreaterEqual(sv.get("stopline_count", 0), 1)
        self.assertGreaterEqual(sv.get("prop_3d_count", 0), 3)

        # In slim runtime package (where editor/surface_grid.json is stripped), validator MUST
        # inspect real baked .gstex textures directly instead of falling back to fallback_synthetic!
        rep_slim = validate_map_directory(slim_dir, write_report=False)
        self.assertTrue(rep_slim["passed"], f"Slim package validation failed: {rep_slim['defects']}")
        self.assertEqual(rep_slim["measured"]["surface_grid_source"], "baked_gstex")
        self.assertIn("gstex_inspection", rep_slim["measured"])
        self.assertEqual(rep_slim["warnings"], [])


if __name__ == "__main__":
    unittest.main()
