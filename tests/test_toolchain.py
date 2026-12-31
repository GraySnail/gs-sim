#!/usr/bin/env python3
"""Comprehensive automated regression suite for gs-sim offline toolchain:
  1. map_converter (--generate-standard-maps Map01..Map06) + independent map_validator
  2. asset_compiler (standalone packaging, slim export, L2-08 relocation, negative mapping rejection)
  3. asset_manager (scaffold, import, 7-group/6-right schema, index rebuild, tamper, seeded query,
     reverse-lookup, zip-slip & script rejection, mocked ambientCG v3 & Poly Haven downloaders)
  4. agent_refiner (vendor-agnostic AI agent backends, improvement accept, auto-rollback,
     L2-05 whole-batch rejection, transient retry, frozen replay, Level 3 pass-through & schema)
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.agent_refiner.refiner import (
    ALLOWED_AGENT_ACTIONS,
    AgentProposal,
    AgentRefinementConfig,
    AgentRefiner,
    CallableProposerBackend,
    EvaluationScore,
    FrozenReplayProposerBackend,
    GenericCliProposerBackend,
    RefinementGuardrailError,
    TransientServiceError,
    get_proposal_json_schema,
    process_level3_constraints,
    replay_frozen_decisions,
    run_refinement_loop,
    validate_level3_handoff,
    validate_refinement_proposal,
)
from tools.asset_manager.downloader import AmbientCGClient, HttpResponse, PolyHavenClient
from tools.asset_manager.indexer import (
    _try_load_cached_index,
    import_local_pack,
    load_or_scan_index,
    query_assets,
    rebuild_index,
    reverse_lookup,
    scaffold_library,
    scan_library,
    verify_asset_integrity,
)
from tools.asset_manager.schema import (
    REQUIRED_METADATA_GROUPS,
    REQUIRED_USAGE_RIGHTS,
    make_asset_metadata_template,
    validate_asset_metadata,
)
from tools.asset_manager import sync_assets
from tools.map_validator.validator import (
    _read_glb_triangles,
    compute_nonzero_lag_autocorrelation,
    validate_map_directory,
)


def _find_tool_bin(name: str) -> Path:
    env_dir = os.environ.get("GS_TOOLS_BIN_DIR")
    candidates = []
    if env_dir:
        candidates.append(Path(env_dir) / name)
    candidates.extend(
        [
            REPO_ROOT / "build_w4_tools" / "tools" / name,
            REPO_ROOT / "build" / "tools" / name,
        ]
    )
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(
        f"Offline C++ tool '{name}' not found. Checked: {[str(c) for c in candidates]}"
    )


def _run_cmd(args: List[str], check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(args, capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise AssertionError(
            f"Command failed (rc={proc.returncode}): {' '.join(args)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def _strip_one_primitive_mapping_from_glb(glb_path: Path) -> None:
    """Negative-test helper: delete exactly 1 primitive mapping entry from a tile GLB."""
    raw = glb_path.read_bytes()
    magic, version, length = struct.unpack_from("<III", raw, 0)
    assert magic == 0x46546C67 and version == 2
    off = 12
    gltf_chunk = None
    bin_chunk = b""
    while off + 8 <= length:
        clen, ctype = struct.unpack_from("<II", raw, off)
        off += 8
        data = raw[off : off + clen]
        off += clen
        if ctype == 0x4E4F534A:
            gltf_chunk = json.loads(data.decode("utf-8"))
        elif ctype == 0x004E4942:
            bin_chunk = data
    assert gltf_chunk is not None

    modified = False
    for mesh in gltf_chunk.get("meshes", []):
        for prim in mesh.get("primitives", []):
            ex = prim.get("extras", {})
            if "primitive_mappings" in ex and len(ex["primitive_mappings"]) > 0:
                ex["primitive_mappings"].pop()
                modified = True
                break
            if "uniform_mapping" in ex:
                tri_cnt = int(ex["uniform_mapping"].get("triangle_count", 1))
                ex["uniform_mapping"]["triangle_count"] = max(0, tri_cnt - 1)
                modified = True
                break
        if modified:
            break
    assert modified, "Expected at least one primitive mapping to delete"

    json_bytes = json.dumps(gltf_chunk, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "
    bin_bytes = bytearray(bin_chunk)
    while len(bin_bytes) % 4 != 0:
        bin_bytes.append(0)

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    out = bytearray()
    out += struct.pack("<III", 0x46546C67, 2, total_len)
    out += struct.pack("<II", len(json_bytes), 0x4E4F534A)
    out += json_bytes
    out += struct.pack("<II", len(bin_bytes), 0x004E4942)
    out += bin_bytes
    glb_path.write_bytes(bytes(out))


class TestMapConverterAndValidator(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp_root = Path(tempfile.mkdtemp(prefix="gs_test_maps_"))
        cls.map_converter = _find_tool_bin("map_converter")
        cls.asset_compiler = _find_tool_bin("asset_compiler")
        cls.std_maps_dir = cls.tmp_root / "standard_maps"
        _run_cmd([str(cls.map_converter), "--generate-standard-maps", str(cls.std_maps_dir)])

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp_root, ignore_errors=True)

    def test_01_all_six_standard_maps_generated_and_validated(self) -> None:
        for i in range(1, 7):
            map_id = f"Map0{i}"
            xodr = self.std_maps_dir / f"{map_id}.xodr"
            conv_dir = self.std_maps_dir / map_id
            self.assertTrue(xodr.is_file(), f"Missing {xodr}")
            self.assertTrue((conv_dir / "roads" / "road_network.json").is_file())
            self.assertTrue((conv_dir / "editor" / "whitebox.glb").is_file())
            self.assertTrue((conv_dir / "editor" / "facility_anchors.json").is_file())
            self.assertTrue((conv_dir / "editor" / "exclusion_zones.json").is_file())
            self.assertTrue((conv_dir / "reports" / "ground_truth_cross_sections.json").is_file())

            report = validate_map_directory(conv_dir)
            self.assertTrue(
                report["passed"],
                f"{map_id} failed independent validation: {report['defects']}",
            )
            self.assertTrue((conv_dir / "reports" / "validation.json").is_file())

            m = report["measured"]
            self.assertLessEqual(m["max_horizontal_error_m"], 0.010, f"{map_id} H > 1cm")
            self.assertLessEqual(m["max_elevation_error_m"], 0.005, f"{map_id} Z > 5mm")
            self.assertLessEqual(m["max_seam_discrepancy_m"], 0.001, f"{map_id} seam > 1mm")
            self.assertEqual(m["marking_mask_violations"], 0)

            if map_id == "Map01":
                # 600 m straight crosses BOTH 256 m and 512 m ENU seams
                seam_coords = sorted(s["seam_coord_m"] for s in report["checked_seams"] if s["seam_axis"] == "x")
                self.assertIn(256.0, seam_coords)
                self.assertIn(512.0, seam_coords)
                self.assertGreaterEqual(m["tile_count"], 3)

            if map_id == "Map05":
                rn = json.loads((conv_dir / "roads" / "road_network.json").read_text())
                self.assertGreaterEqual(len(rn["junctions"]), 1)
                self.assertGreaterEqual(len(rn["signals"]), 4)
                ez = json.loads((conv_dir / "editor" / "exclusion_zones.json").read_text())
                stop_masks = [mk for mk in ez["marking_protection_masks"] if mk.get("kind") == "stop_line"]
                self.assertGreaterEqual(len(stop_masks), 4)

            if map_id == "Map06":
                self.assertTrue(m["overpass_checked"], "Map06 must detect dual elevation layers")
                self.assertIsNotNone(m["overpass_min_separation_m"])
                self.assertGreaterEqual(m["overpass_min_separation_m"], 4.5)

    def test_02_validator_detects_mask_violation_and_texture_repetition(self) -> None:
        copy_dir = self.tmp_root / "Map01_neg_validator"
        shutil.copytree(self.std_maps_dir / "Map01", copy_dir)

        # Inject a surface patch directly on top of a marking protection mask
        ez = json.loads((copy_dir / "editor" / "exclusion_zones.json").read_text())
        first_mask_box = ez["marking_protection_masks"][0]["bbox_xy"]
        (copy_dir / "editor" / "surface_modifications.json").write_text(
            json.dumps({"patches": [{"patch_id": "bad_patch_1", "bbox_xy": first_mask_box}]})
        )

        # Inject a strictly periodic luminance strip (period=4) -> autocorrelation ~ 1.0
        periodic_grid = [[1.0 if (c % 4 == 0) else 0.0 for c in range(32)] for _ in range(16)]
        self.assertGreater(compute_nonzero_lag_autocorrelation(periodic_grid), 0.9)
        (copy_dir / "editor" / "surface_grid.json").write_text(
            json.dumps({"luminance_grid": periodic_grid})
        )

        rep = validate_map_directory(copy_dir)
        self.assertFalse(rep["passed"])
        cats = {d["category"] for d in rep["defects"]}
        self.assertIn("marking_mask_violation", cats)
        self.assertIn("texture_repetition", cats)

    def test_03_asset_compiler_packaging_slim_export_relocation_and_dedup(self) -> None:
        # Prepare a copy of Map01 with duplicate assets to test intra-map deduplication
        src_map01 = self.tmp_root / "Map01_with_dups"
        shutil.copytree(self.std_maps_dir / "Map01", src_map01)
        (src_map01 / "assets" / "textures").mkdir(parents=True, exist_ok=True)
        dup_bytes = b"IDENTICAL_ASPHALT_TEXTURE_PAYLOAD_BYTES" * 16
        (src_map01 / "assets" / "textures" / "asphalt_a.bin").write_bytes(dup_bytes)
        (src_map01 / "assets" / "textures" / "asphalt_b.bin").write_bytes(dup_bytes)

        packaged_dir = self.tmp_root / "maps" / "Map01"
        _run_cmd(
            [
                str(self.asset_compiler),
                "--package-map",
                str(src_map01),
                "--output",
                str(packaged_dir),
                "--map-id",
                "Map01",
                "--revision",
                "r1",
            ]
        )

        map_json = json.loads((packaged_dir / "map.json").read_text())
        self.assertEqual(map_json["format_version"], 1)
        self.assertEqual(map_json["map_id"], "Map01")
        self.assertEqual(map_json["revision"], "r1")
        self.assertEqual(map_json["delivery_type"], "full_authoring")
        self.assertTrue(map_json["source_map_digest"])
        # Deduplication: 2 identical files -> 1 canonical stored asset with reference_count == 2
        self.assertEqual(len(map_json["deduplicated_assets"]), 1)
        self.assertEqual(map_json["deduplicated_assets"][0]["reference_count"], 2)

        # Export slim runtime directory
        slim_dir = self.tmp_root / "maps" / "Map01_slim"
        _run_cmd([str(self.asset_compiler), "--export-slim", str(packaged_dir), str(slim_dir)])

        slim_json = json.loads((slim_dir / "map.json").read_text())
        self.assertEqual(slim_json["delivery_type"], "runtime_slim")
        self.assertFalse((slim_dir / "editor").exists(), "Slim export must strip editor/")
        self.assertNotIn("editor_entry", slim_json)
        for fe in slim_json["files"]:
            self.assertFalse(fe["path"].startswith("editor/"))

        # L2-08 Relocation test: move packaged & slim maps away and delete original source dir!
        relocated_root = Path(tempfile.mkdtemp(prefix="gs_relocated_l2_08_"))
        try:
            reloc_full = relocated_root / "Map01_reloc"
            reloc_slim = relocated_root / "Map01_slim_reloc"
            shutil.move(str(packaged_dir), str(reloc_full))
            shutil.move(str(slim_dir), str(reloc_slim))
            shutil.rmtree(src_map01)  # Destroy original authoring source!

            _run_cmd([str(self.asset_compiler), "--verify-map", str(reloc_full)])
            _run_cmd([str(self.asset_compiler), "--verify-map", str(reloc_slim), "--require-slim"])

            rep_full = validate_map_directory(reloc_full)
            self.assertTrue(rep_full["passed"], f"Relocated full map failed: {rep_full['defects']}")
            rep_slim = validate_map_directory(reloc_slim, write_report=False)
            self.assertTrue(rep_slim["passed"], f"Relocated slim map failed: {rep_slim['defects']}")

            # Negative check: deleting a required file from a copy is caught immediately
            tamper_copy = relocated_root / "Map01_missing_file"
            shutil.copytree(reloc_slim, tamper_copy)
            first_tile = tamper_copy / slim_json["chunks"][0]["visual_path"]
            first_tile.unlink()
            bad_proc = _run_cmd(
                [str(self.asset_compiler), "--verify-map", str(tamper_copy), "--require-slim"],
                check=False,
            )
            self.assertNotEqual(bad_proc.returncode, 0)
            self.assertIn("missing", bad_proc.stderr.lower())
        finally:
            shutil.rmtree(relocated_root, ignore_errors=True)

    def test_04_negative_missing_primitive_mapping_rejected_pre_publish(self) -> None:
        bad_src = self.tmp_root / "Map01_missing_mapping"
        shutil.copytree(self.std_maps_dir / "Map01", bad_src)
        tile_glb = sorted((bad_src / "runtime" / "tiles").glob("tile_*.glb"))[0]
        _strip_one_primitive_mapping_from_glb(tile_glb)

        out_dir = self.tmp_root / "maps" / "Map01_should_not_publish"
        proc = _run_cmd(
            [
                str(self.asset_compiler),
                "--package-map",
                str(bad_src),
                "--output",
                str(out_dir),
            ],
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0, "Missing primitive mapping MUST be rejected")
        self.assertIn("mapping", proc.stderr.lower())
        self.assertFalse(out_dir.exists(), "Atomic publish must NOT leave partial output on rejection")

    def test_05_asset_naming_and_zero_vulkan_deps(self) -> None:
        # Validate whitebox GLB with valid naming (Road_Map01_Whitebox_LOD0)
        wb = self.std_maps_dir / "Map01" / "editor" / "whitebox.glb"
        _run_cmd([str(self.asset_compiler), "--validate-asset", str(wb), "--category", "road"])

        # Confirm zero Vulkan linkage on both C++ CLI binaries
        for tool_bin in (self.map_converter, self.asset_compiler):
            ldd_proc = _run_cmd(["ldd", str(tool_bin)])
            self.assertNotIn("vulkan", ldd_proc.stdout.lower(), f"{tool_bin.name} must not link Vulkan")

    @staticmethod
    def _rewrite_glb_json(glb_path: Path, mutator) -> Dict[str, Any]:
        raw = glb_path.read_bytes()
        magic, version, length = struct.unpack_from("<III", raw, 0)
        assert magic == 0x46546C67 and version == 2
        off = 12
        gltf_chunk = None
        bin_chunk = b""
        while off + 8 <= length:
            clen, ctype = struct.unpack_from("<II", raw, off)
            off += 8
            data = raw[off : off + clen]
            off += clen
            if ctype == 0x4E4F534A:
                gltf_chunk = json.loads(data.decode("utf-8"))
            elif ctype == 0x004E4942:
                bin_chunk = data
        assert gltf_chunk is not None
        mutator(gltf_chunk)
        json_bytes = json.dumps(gltf_chunk, separators=(",", ":")).encode("utf-8")
        while len(json_bytes) % 4 != 0:
            json_bytes += b" "
        bin_bytes = bytearray(bin_chunk)
        while len(bin_bytes) % 4 != 0:
            bin_bytes.append(0)
        total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
        out = bytearray()
        out += struct.pack("<III", 0x46546C67, 2, total_len)
        out += struct.pack("<II", len(json_bytes), 0x4E4F534A)
        out += json_bytes
        out += struct.pack("<II", len(bin_bytes), 0x004E4942)
        out += bin_bytes
        glb_path.write_bytes(bytes(out))
        return gltf_chunk

    @staticmethod
    def _read_glb_json(glb_path: Path) -> Dict[str, Any]:
        raw = glb_path.read_bytes()
        magic, version, length = struct.unpack_from("<III", raw, 0)
        assert magic == 0x46546C67 and version == 2
        off = 12
        while off + 8 <= length:
            clen, ctype = struct.unpack_from("<II", raw, off)
            off += 8
            data = raw[off : off + clen]
            off += clen
            if ctype == 0x4E4F534A:
                return json.loads(data.decode("utf-8"))
        raise AssertionError(f"No JSON chunk in {glb_path}")

    def test_06_reordered_sidecar_material_name_matching_and_third_party_notices(self) -> None:
        # Part A: Reordered & re-triangulated sidecar material_name matching
        src_dir = self.tmp_root / "Map01_reordered_sidecar"
        shutil.copytree(self.std_maps_dir / "Map01", src_dir)

        tile_glb = src_dir / "runtime" / "tiles" / "tile_0_0.glb"
        sidecar_path = src_dir / "runtime" / "tiles" / "tile_0_0.primitive_mappings.json"
        self.assertTrue(sidecar_path.is_file())
        orig_sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        expected_by_mat = {
            p["material_name"]: p["uniform_mapping"]
            for p in orig_sidecar["primitives"]
            if p.get("material_name") and p.get("uniform_mapping")
        }
        self.assertGreaterEqual(len(expected_by_mat), 2)

        # Strip embedded primitive mappings and reverse GLB primitives order
        def _strip_and_reverse(gltf: Dict[str, Any]) -> None:
            for mesh in gltf.get("meshes", []):
                prims = mesh.get("primitives", [])
                for prim in prims:
                    ex = prim.get("extras")
                    if isinstance(ex, dict):
                        ex.pop("primitive_mappings", None)
                        ex.pop("uniform_mapping", None)
                prims.reverse()

        self._rewrite_glb_json(tile_glb, _strip_and_reverse)

        # Simulate Blender re-triangulation (mismatched triangle_count, uniform_mapping only)
        # so index fallback MUST NOT steal semantics from another material!
        retri_sidecar = json.loads(json.dumps(orig_sidecar))
        for sp in retri_sidecar["primitives"]:
            sp["triangle_count"] = int(sp.get("triangle_count", 0)) + 7
            sp.pop("primitive_mappings", None)
        sidecar_path.write_text(json.dumps(retri_sidecar, indent=2) + "\n", encoding="utf-8")

        # Part B: Add bundled third-party asset.json manifests for THIRD_PARTY_NOTICES.txt aggregation
        a1_dir = src_dir / "assets" / "asphalt" / "Asphalt020L"
        a2_dir = src_dir / "assets" / "street_lamp" / "StreetLamp01"
        a1_dir.mkdir(parents=True, exist_ok=True)
        a2_dir.mkdir(parents=True, exist_ok=True)
        (a1_dir / "asset.json").write_text(
            json.dumps(
                {
                    "identity": {"asset_id": "Asphalt020L", "revision": "r1"},
                    "source": {
                        "platform": "ambientCG",
                        "author": "Lennart Demes",
                        "detail_url": "https://ambientcg.com/view?id=Asphalt020L",
                    },
                    "rights": {
                        "license_name": "CC0-1.0",
                        "license_version": "1.0",
                        "terms_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                        "obligations": ["Retain provenance metadata"],
                        "restrictions": [],
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (a2_dir / "asset.json").write_text(
            json.dumps(
                {
                    "identity": {"asset_id": "StreetLamp01", "revision": "r2"},
                    "source": {
                        "platform": "PolyHaven",
                        "author": "Poly Haven Team",
                        "detail_url": "https://polyhaven.com/a/street_lamp_01",
                    },
                    "rights": {
                        "license_name": "CC-BY-4.0",
                        "license_version": "4.0",
                        "terms_url": "https://creativecommons.org/licenses/by/4.0/",
                        "obligations": ["Retain provenance metadata", "Credit Poly Haven API"],
                        "restrictions": ["No standalone resale"],
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        pkg_dir = self.tmp_root / "maps" / "Map01_reordered_pkg"
        _run_cmd(
            [
                str(self.asset_compiler),
                "--package-map",
                str(src_dir),
                "--output",
                str(pkg_dir),
                "--map-id",
                "Map01",
                "--revision",
                "r1",
            ]
        )

        # Verify compiled tile_0_0.glb preserves exact material_name -> semantics mapping
        compiled_gltf = self._read_glb_json(pkg_dir / "runtime" / "tiles" / "tile_0_0.glb")
        mats = compiled_gltf.get("materials", [])
        checked_mats = set()
        for mesh in compiled_gltf.get("meshes", []):
            for prim in mesh.get("primitives", []):
                m_idx = prim.get("material", -1)
                self.assertGreaterEqual(m_idx, 0)
                m_name = mats[m_idx]["name"]
                exp = expected_by_mat[m_name]
                extras = prim.get("extras", {})
                if isinstance(extras.get("uniform_mapping"), dict):
                    first_map = extras["uniform_mapping"]
                else:
                    p_maps = extras.get("primitive_mappings", [])
                    self.assertGreater(len(p_maps), 0)
                    first_map = p_maps[0]
                self.assertEqual(first_map["material_id"], exp["material_id"], f"Wrong mat_id for {m_name}")
                self.assertEqual(
                    first_map["semantic_class_id"], exp["semantic_class_id"], f"Wrong sem_id for {m_name}"
                )
                checked_mats.add(m_name)
        self.assertEqual(checked_mats, set(expected_by_mat.keys()))

        # Verify notices/THIRD_PARTY_NOTICES.txt aggregates both assets and deduplicated obligations
        notices_txt = (pkg_dir / "notices" / "THIRD_PARTY_NOTICES.txt").read_text(encoding="utf-8")
        self.assertIn("Asphalt020L@r1", notices_txt)
        self.assertIn("StreetLamp01@r2", notices_txt)
        self.assertIn("CC0-1.0", notices_txt)
        self.assertIn("CC-BY-4.0", notices_txt)
        self.assertIn("No standalone resale", notices_txt)
        self.assertIn("=== Aggregated Attribution Obligations ===", notices_txt)
        self.assertEqual(notices_txt.count("* Retain provenance metadata"), 1)
        self.assertEqual(notices_txt.count("* Credit Poly Haven API"), 1)

        # Negative check: unknown material_name with mismatched triangle_count MUST NOT fall back by index
        bad_mat_dir = self.tmp_root / "Map01_unmapped_mat"
        shutil.copytree(src_dir, bad_mat_dir)

        def _rename_first_mat(gltf: Dict[str, Any]) -> None:
            m_idx = gltf["meshes"][0]["primitives"][0]["material"]
            gltf["materials"][m_idx]["name"] = "mat_unmapped_blender_extra"

        self._rewrite_glb_json(bad_mat_dir / "runtime" / "tiles" / "tile_0_0.glb", _rename_first_mat)
        bad_pkg = self.tmp_root / "maps" / "Map01_unmapped_mat_pkg"
        bad_proc = _run_cmd(
            [
                str(self.asset_compiler),
                "--package-map",
                str(bad_mat_dir),
                "--output",
                str(bad_pkg),
            ],
            check=False,
        )
        self.assertNotEqual(bad_proc.returncode, 0, "Unmatched material_name must not silently inherit index semantics")
        self.assertFalse(bad_pkg.exists())

    def test_07_elevation_level_bridge_layer_and_non_bridge_hill(self) -> None:
        xodr_path = self.tmp_root / "elev_level_and_hill.xodr"
        xodr_xml = """<?xml version="1.0" encoding="UTF-8"?>
<OpenDRIVE>
  <header revMajor="1" revMinor="6" name="ElevLevelAndHill" version="1.0"/>
  <road name="GroundRoad" length="120.0" id="1" junction="-1">
    <planView>
      <geometry s="0.0" x="0.0" y="0.0" hdg="0.0" length="120.0"><line/></geometry>
    </planView>
    <elevationProfile><elevation s="0.0" a="0.0" b="0.0" c="0.0" d="0.0"/></elevationProfile>
    <lanes>
      <laneSection s="0.0">
        <left><lane id="1" type="driving"><width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/></lane></left>
        <center><lane id="0" type="none"/></center>
        <right><lane id="-1" type="driving"><width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/></lane></right>
      </laneSection>
    </lanes>
  </road>
  <road name="ElevatedOverpassNoBridgeTag" length="100.0" id="2" junction="-1" elevationLevel="1">
    <planView>
      <geometry s="0.0" x="60.0" y="-50.0" hdg="1.5707963267948966" length="100.0"><line/></geometry>
    </planView>
    <elevationProfile><elevation s="0.0" a="6.0" b="0.0" c="0.0" d="0.0"/></elevationProfile>
    <lanes>
      <laneSection s="0.0">
        <left><lane id="1" type="driving"><width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/></lane></left>
        <center><lane id="0" type="none"/></center>
        <right><lane id="-1" type="driving"><width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/></lane></right>
      </laneSection>
    </lanes>
  </road>
  <road name="NonBridgeHillRoad" length="100.0" id="3" junction="-1">
    <planView>
      <geometry s="0.0" x="0.0" y="120.0" hdg="0.0" length="100.0"><line/></geometry>
    </planView>
    <elevationProfile><elevation s="0.0" a="5.0" b="0.0" c="0.0" d="0.0"/></elevationProfile>
    <lanes>
      <laneSection s="0.0">
        <left><lane id="1" type="driving"><width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/></lane></left>
        <center><lane id="0" type="none"/></center>
        <right><lane id="-1" type="driving"><width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/></lane></right>
      </laneSection>
    </lanes>
  </road>
</OpenDRIVE>
"""
        xodr_path.write_text(xodr_xml, encoding="utf-8")
        out_dir = self.tmp_root / "elev_level_and_hill_conv"
        _run_cmd([str(self.map_converter), "--input", str(xodr_path), "--output", str(out_dir)])

        rn = json.loads((out_dir / "roads" / "road_network.json").read_text(encoding="utf-8"))
        roads_by_id = {r["id"]: r for r in rn["roads"]}
        self.assertEqual(roads_by_id[2]["elevation_level"], 1)
        self.assertTrue(all(pt["elevation_layer"] == 1 for pt in roads_by_id[2]["reference_line"]))
        self.assertEqual(roads_by_id[3]["elevation_level"], 0)
        self.assertTrue(all(pt["elevation_layer"] == 0 for pt in roads_by_id[3]["reference_line"]))

        # Verify tile GLB triangles have matching elevation_layer (road 2 -> 1, road 3 hill z=5m -> 0)
        road2_layers = set()
        road3_layers = set()
        for glb in sorted((out_dir / "runtime" / "tiles").glob("tile_*.glb")):
            _, tris = _read_glb_triangles(glb)
            for tr in tris:
                if tr.source_road_id == 2:
                    road2_layers.add(tr.elevation_layer)
                elif tr.source_road_id == 3:
                    road3_layers.add(tr.elevation_layer)
        self.assertEqual(road2_layers, {1})
        self.assertEqual(road3_layers, {0})

        # Independent validator must pass and detect overpass separation >= 4.5 m
        rep = validate_map_directory(out_dir)
        self.assertTrue(rep["passed"], f"Validation failed: {rep['defects']}")
        self.assertTrue(rep["measured"]["overpass_checked"])
        self.assertGreaterEqual(rep["measured"]["overpass_min_separation_m"], 5.5)

    def test_08_validator_excludes_lod2_and_reports_fallback_synthetic(self) -> None:
        copy_dir = self.tmp_root / "Map01_lod2_fallback"
        shutil.copytree(self.std_maps_dir / "Map01", copy_dir)

        # Drop deliberately corrupt _lod1.glb and _lod2.glb into runtime/tiles/; validator MUST ignore them!
        (copy_dir / "runtime" / "tiles" / "tile_0_0_lod1.glb").write_bytes(b"CORRUPT_LOD1_IGNORED")
        (copy_dir / "runtime" / "tiles" / "tile_0_0_lod2.glb").write_bytes(b"CORRUPT_LOD2_IGNORED")

        # Without editor/surface_grid.json -> fallback_synthetic + WARN-SURFACE-GRID-FALLBACK
        rep_fb = validate_map_directory(copy_dir, write_report=False)
        self.assertTrue(rep_fb["passed"], f"LOD1/LOD2 files should be ignored: {rep_fb['defects']}")
        self.assertEqual(rep_fb["measured"]["surface_grid_source"], "fallback_synthetic")
        warn_ids = [w["warning_id"] for w in rep_fb["warnings"]]
        self.assertIn("WARN-SURFACE-GRID-FALLBACK", warn_ids)

        # With valid non-repeating editor/surface_grid.json -> editor_surface_grid and no fallback warning
        import random as _random

        rng = _random.Random(123)
        non_rep = [[round(rng.uniform(0.2, 0.8), 4) for _ in range(32)] for _ in range(16)]
        (copy_dir / "editor" / "surface_grid.json").write_text(
            json.dumps({"luminance_grid": non_rep}), encoding="utf-8"
        )
        rep_sg = validate_map_directory(copy_dir, write_report=False)
        self.assertTrue(rep_sg["passed"], f"Validation with surface_grid failed: {rep_sg['defects']}")
        self.assertEqual(rep_sg["measured"]["surface_grid_source"], "editor_surface_grid")
        self.assertEqual(rep_sg["warnings"], [])


class TestAssetLibraryManager(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="gs_test_asset_lib_"))
        self.lib_root = self.tmp / "asset_library"
        scaffold_library(self.lib_root)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _make_pack_zip(self, zip_name: str, files: Dict[str, bytes]) -> Path:
        zp = self.tmp / zip_name
        with zipfile.ZipFile(zp, "w") as zf:
            for name, content in files.items():
                zf.writestr(name, content)
        return zp

    def test_01_scaffold_and_schema_7_groups_6_rights(self) -> None:
        for expected in (
            "incoming",
            "quarantine",
            "source/ambientcg",
            "source/polyhaven",
            "materials/asphalt",
            "decals/cracks",
            "models/buildings",
            "hdri",
            "physical_materials",
            "compiled",
            "manifests",
            "releases",
        ):
            self.assertTrue((self.lib_root / expected).is_dir(), f"Missing scaffold dir {expected}")

        # Negative schema checks: missing metadata group and invalid right value
        meta = make_asset_metadata_template(
            asset_id="Asphalt020L",
            files=[{"path": "BaseColor.png", "role": "albedo", "size_bytes": 10, "sha256": "a" * 64}],
        )
        ok, errs = validate_asset_metadata(meta)
        self.assertTrue(ok, f"Template should be valid: {errs}")
        self.assertEqual(len(REQUIRED_METADATA_GROUPS), 7)
        self.assertEqual(len(REQUIRED_USAGE_RIGHTS), 6)

        bad_meta = json.loads(json.dumps(meta))
        del bad_meta["sensor_physics"]
        ok_bad, errs_bad = validate_asset_metadata(bad_meta)
        self.assertFalse(ok_bad)
        self.assertTrue(any("sensor_physics" in e for e in errs_bad))

        bad_right = json.loads(json.dumps(meta))
        bad_right["rights"]["usage_rights"]["commercial_use"] = "maybe"
        ok_r, errs_r = validate_asset_metadata(bad_right)
        self.assertFalse(ok_r)
        self.assertTrue(any("commercial_use" in e for e in errs_r))

    def test_02_import_atomic_revision_rebuild_index_tamper_and_seeded_query(self) -> None:
        for idx_i, aid in enumerate(("Asphalt020L", "Asphalt033", "Asphalt023S")):
            zp = self._make_pack_zip(
                f"{aid}.zip",
                {
                    "BaseColor.png": f"ALBEDO_{aid}".encode(),
                    "Normal.png": f"NORMAL_{aid}".encode(),
                },
            )
            meta = make_asset_metadata_template(
                asset_id=aid,
                revision="r1",
                category="asphalt",
                tags=["asphalt", "road"],
                measurement_basis="measured" if idx_i < 2 else "approximate",
            )
            ok, res = import_local_pack(self.lib_root, zp, meta, category_subdir="materials/asphalt")
            self.assertTrue(ok, f"Import failed for {aid}: {res}")

        # Atomic revisioning: attempting to overwrite r1 MUST fail; importing r2 succeeds
        zp_dup = self._make_pack_zip("dup.zip", {"BaseColor.png": b"NEW_DATA"})
        ok_overwrite, _ = import_local_pack(
            self.lib_root,
            zp_dup,
            make_asset_metadata_template(asset_id="Asphalt020L", revision="r1", category="asphalt"),
            category_subdir="materials/asphalt",
        )
        self.assertFalse(ok_overwrite, "Must never overwrite existing revision r1")

        ok_r2, _ = import_local_pack(
            self.lib_root,
            zp_dup,
            make_asset_metadata_template(asset_id="Asphalt020L", revision="r2", category="asphalt"),
            category_subdir="materials/asphalt",
        )
        self.assertTrue(ok_r2)

        # Delete index.json and rebuild cleanly from asset.json files
        idx_path = self.lib_root / "index.json"
        self.assertTrue(idx_path.is_file())
        before_entries = json.loads(idx_path.read_text())["entries"]
        idx_path.unlink()
        self.assertFalse(idx_path.exists())
        rebuilt = rebuild_index(self.lib_root)
        self.assertTrue(idx_path.is_file())
        after_entries = json.loads(idx_path.read_text())["entries"]
        self.assertEqual(len(before_entries), len(after_entries))
        self.assertEqual(len(rebuilt.assets), 4)

        # Deterministic seeded query
        q1, _ = query_assets(self.lib_root, category="asphalt", seed=777)
        q2, _ = query_assets(self.lib_root, category="asphalt", seed=777)
        self.assertEqual([(a.asset_id, a.revision) for a in q1], [(a.asset_id, a.revision) for a in q2])
        self.assertEqual(len(q1), 4)

        # Strict calibration rejects approximate measurement_basis (Asphalt023S)
        q_strict, _ = query_assets(self.lib_root, category="asphalt", strict_calibration=True)
        self.assertNotIn("Asphalt023S", [a.asset_id for a in q_strict])

        # SHA-256 tamper detection: flip 1 byte on disk and verify caught immediately
        target_tex = self.lib_root / "materials" / "asphalt" / "Asphalt033" / "r1" / "BaseColor.png"
        target_tex.write_bytes(b"TAMPERED_BYTES")
        ok_int, errs_int = verify_asset_integrity(self.lib_root, "Asphalt033", "r1")
        self.assertFalse(ok_int)
        self.assertTrue(any("SHA-256" in e for e in errs_int))
        # Tampered asset must also be excluded from query_assets!
        q_after_tamper, notes = query_assets(self.lib_root, category="asphalt")
        self.assertNotIn("Asphalt033", [a.asset_id for a in q_after_tamper])
        self.assertTrue(any("Asphalt033" in n for n in notes))

    def test_03_reverse_lookup_restricted_texture_in_multitile_atlas(self) -> None:
        # 1) Restricted signboard texture (bundle_with_map = deny)
        zp_tex = self._make_pack_zip("sign_tex.zip", {"SignLogo.png": b"RESTRICTED_LOGO"})
        ok1, _ = import_local_pack(
            self.lib_root,
            zp_tex,
            make_asset_metadata_template(
                asset_id="ShopSignTex01",
                revision="r1",
                category="building_texture",
                usage_rights={"bundle_with_map": "deny", "commercial_use": "deny"},
            ),
            category_subdir="materials/concrete",
        )
        self.assertTrue(ok1)

        # 2) Multi-tile atlas referencing ShopSignTex01
        zp_atlas = self._make_pack_zip("atlas.zip", {"FacadeAtlas.png": b"BAKED_ATLAS"})
        ok2, _ = import_local_pack(
            self.lib_root,
            zp_atlas,
            make_asset_metadata_template(
                asset_id="BlockAtlas_Tile0_1",
                revision="r1",
                category="atlas",
                dependencies=[{"asset_id": "ShopSignTex01", "revision": "r1", "role": "albedo_source"}],
            ),
            category_subdir="compiled",
        )
        self.assertTrue(ok2)

        # 3) Building referencing BlockAtlas_Tile0_1
        zp_bldg = self._make_pack_zip("bldg.zip", {"ShopA.glb": b"GLB_MOCK"})
        ok3, _ = import_local_pack(
            self.lib_root,
            zp_bldg,
            make_asset_metadata_template(
                asset_id="Building_ShopA",
                revision="r1",
                category="building",
                dependencies=[{"asset_id": "BlockAtlas_Tile0_1", "revision": "r1", "role": "atlas"}],
            ),
            category_subdir="models/buildings",
        )
        self.assertTrue(ok3)

        # 4) Map manifest referencing Building_ShopA
        fake_map = self.tmp / "maps" / "Town01"
        fake_map.mkdir(parents=True)
        (fake_map / "map.json").write_text(
            json.dumps({"map_id": "Town01", "assets": [{"asset_id": "Building_ShopA", "revision": "r1"}]})
        )

        rl = reverse_lookup(
            self.lib_root,
            "ShopSignTex01",
            check_delivery_right="bundle_with_map",
            map_dirs=[fake_map],
        )
        affected_ids = {a["asset_id"] for a in rl["affected_assets"]}
        self.assertIn("BlockAtlas_Tile0_1", affected_ids)
        self.assertIn("Building_ShopA", affected_ids)
        self.assertEqual([m["map_id"] for m in rl["affected_maps"]], ["Town01"])
        self.assertEqual(len(rl["delivery_conflicts"]), 1)
        self.assertEqual(rl["delivery_conflicts"][0]["value"], "deny")

    def test_04_zip_slip_and_bundled_script_rejected(self) -> None:
        # Zip-slip archive
        bad_zip = self.tmp / "zip_slip.zip"
        with zipfile.ZipFile(bad_zip, "w") as zf:
            zf.writestr("../../outside_escape.png", b"EVIL")
        ok_zs, res_zs = import_local_pack(
            self.lib_root,
            bad_zip,
            make_asset_metadata_template(asset_id="EvilZipSlip", revision="r1"),
            category_subdir="materials/asphalt",
        )
        self.assertFalse(ok_zs)
        self.assertEqual(res_zs["error_code"], "zip_slip_rejected")
        self.assertFalse((self.tmp / "outside_escape.png").exists())

        # Bundled Python script archive
        script_zip = self._make_pack_zip(
            "with_script.zip",
            {"BaseColor.png": b"OK_IMG", "autorun_hook.py": b"import os; os.system('id')"},
        )
        ok_sc, res_sc = import_local_pack(
            self.lib_root,
            script_zip,
            make_asset_metadata_template(asset_id="EvilScriptPack", revision="r1"),
            category_subdir="materials/asphalt",
        )
        self.assertFalse(ok_sc)
        self.assertEqual(res_sc["error_code"], "bundled_script_rejected")

    def test_05_mocked_ambientcg_and_polyhaven_downloaders(self) -> None:
        # Mock ambientCG API v3 with 429 retry + Range resume + SHA-256 verification
        payload_bytes = b"AMBIENTCG_ZIP_CONTENT_0123456789"
        payload_sha = hashlib.sha256(payload_bytes).hexdigest()
        acg_calls = {"api": 0, "dl": 0}

        def mock_acg_transport(url: str, headers: Dict[str, str]) -> HttpResponse:
            if "api/v3/assets" in url:
                acg_calls["api"] += 1
                if acg_calls["api"] == 1:
                    return HttpResponse(429, {"retry-after": "0"}, b"rate limited")
                body = json.dumps(
                    {
                        "foundAssets": [
                            {
                                "assetId": "Asphalt020L",
                                "downloadFolders": {
                                    "default": {
                                        "downloadFiletypeCategories": {
                                            "zip": {
                                                "downloads": [
                                                    {
                                                        "attribute": "2K-PNG",
                                                        "fileName": "Asphalt020L_2K-PNG.zip",
                                                        "fullDownloadPath": "https://cdn.ambientcg.test/Asphalt020L_2K-PNG.zip",
                                                        "sha256": payload_sha,
                                                    }
                                                ]
                                            }
                                        }
                                    }
                                },
                            }
                        ]
                    }
                ).encode()
                return HttpResponse(200, {}, body)
            acg_calls["dl"] += 1
            if "Range" in headers:
                start = int(headers["Range"].split("=")[1].rstrip("-"))
                return HttpResponse(206, {"etag": '"v1"'}, payload_bytes[start:])
            return HttpResponse(200, {"etag": '"v1"'}, payload_bytes)

        # Pre-seed partial file to test Range resume!
        part_dir = self.lib_root / "incoming" / "ambientcg" / "Asphalt020L"
        part_dir.mkdir(parents=True, exist_ok=True)
        (part_dir / "Asphalt020L_2K-PNG.zip.part").write_bytes(payload_bytes[:10])
        (part_dir / "Asphalt020L_2K-PNG.zip.part.json").write_text(
            json.dumps({"url": "https://cdn.ambientcg.test/Asphalt020L_2K-PNG.zip", "etag": '"v1"'})
        )

        acg_rec = AmbientCGClient(transport=mock_acg_transport, sleep_fn=lambda _: None).sync_asset(
            self.lib_root, "Asphalt020L", resolution="2K", file_format="PNG"
        )
        self.assertEqual(acg_rec["sha256"], payload_sha)
        self.assertTrue(acg_rec["resumed"])
        self.assertEqual(acg_calls["api"], 2)  # Retried after HTTP 429

        # Mock Poly Haven API verifying custom User-Agent and separate API attribution record
        seen_ua: List[str] = []
        ph_model = b"GLTF_JSON_DATA"
        ph_tex = b"TEX_BYTES"

        def mock_ph_transport(url: str, headers: Dict[str, str]) -> HttpResponse:
            seen_ua.append(headers.get("User-Agent", ""))
            if url.endswith("/files/street_lamp_01"):
                body = json.dumps(
                    {
                        "gltf": {
                            "2k": {
                                "gltf": {
                                    "url": "https://dl.polyhaven.test/street_lamp_01.gltf",
                                    "sha256": hashlib.sha256(ph_model).hexdigest(),
                                    "include": {
                                        "textures/lamp_diff.png": {
                                            "url": "https://dl.polyhaven.test/textures/lamp_diff.png",
                                            "sha256": hashlib.sha256(ph_tex).hexdigest(),
                                        }
                                    },
                                }
                            }
                        }
                    }
                ).encode()
                return HttpResponse(200, {}, body)
            if url.endswith("street_lamp_01.gltf"):
                return HttpResponse(200, {}, ph_model)
            return HttpResponse(200, {}, ph_tex)

        ph_client = PolyHavenClient(
            transport=mock_ph_transport,
            user_agent="gs-sim-custom-agent/1.0",
            sleep_fn=lambda _: None,
        )
        ph_rec = ph_client.sync_asset(self.lib_root, "street_lamp_01", format_key="gltf", resolution="2k")
        self.assertTrue(all(ua == "gs-sim-custom-agent/1.0" for ua in seen_ua))
        self.assertTrue(ph_rec["api_attribution"]["required"])
        self.assertEqual(ph_rec["asset_license"], "CC0-1.0")
        self.assertEqual(len(ph_rec["files"]), 2)

    def test_06_reverse_lookup_on_deduplicated_assets_and_cache_invalidation(self) -> None:
        # Part A: reverse_lookup on real asset_compiler map.json using deduplicated_assets
        tex_bytes = b"BRAND_LOGO_RESTRICTED_PAYLOAD"
        tex_sha = hashlib.sha256(tex_bytes).hexdigest()
        zp_tex = self._make_pack_zip("brand_logo.zip", {"BrandLogo.png": tex_bytes})
        ok1, _ = import_local_pack(
            self.lib_root,
            zp_tex,
            make_asset_metadata_template(
                asset_id="BrandLogoTex",
                revision="r1",
                category="building_texture",
                usage_rights={"bundle_with_map": "deny", "commercial_use": "deny"},
            ),
            category_subdir="materials/concrete",
        )
        self.assertTrue(ok1)

        zp_bldg = self._make_pack_zip("shop_bldg.zip", {"ShopBldg.glb": b"SHOP_GLB_BYTES"})
        ok2, _ = import_local_pack(
            self.lib_root,
            zp_bldg,
            make_asset_metadata_template(
                asset_id="ShopBldg_01",
                revision="r1",
                category="building",
                dependencies=[{"asset_id": "BrandLogoTex", "revision": "r1", "role": "albedo"}],
            ),
            category_subdir="models/buildings",
        )
        self.assertTrue(ok2)

        # Map manifest WITHOUT legacy "assets" list — only asset_compiler "deduplicated_assets"
        dedup_map = self.tmp / "maps" / "DedupTown"
        dedup_map.mkdir(parents=True)
        (dedup_map / "map.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "map_id": "DedupTown",
                    "deduplicated_assets": [
                        {
                            "canonical_path": "assets/building/ShopBldg_01/BrandLogo.png",
                            "sha256": tex_sha,
                            "reference_count": 2,
                        }
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        rl = reverse_lookup(
            self.lib_root,
            "BrandLogoTex",
            check_delivery_right="bundle_with_map",
            map_dirs=[dedup_map],
        )
        self.assertEqual([m["map_id"] for m in rl["affected_maps"]], ["DedupTown"])
        self.assertEqual(rl["delivery_conflicts"][0]["blocked_maps"], ["DedupTown"])

        # Part B: Cache invalidation even when new asset.json has mtime <= index.json (coarse mtime)
        rebuild_index(self.lib_root)
        cached_ok = _try_load_cached_index(self.lib_root)
        self.assertIsNotNone(cached_ok)
        self.assertEqual(len(cached_ok.assets), 2)

        idx_path = self.lib_root / "index.json"
        idx_st = idx_path.stat()

        new_dir = self.lib_root / "materials" / "asphalt" / "AsphaltFast" / "r1"
        new_dir.mkdir(parents=True, exist_ok=True)
        albedo_bytes = b"FAST_ASPHALT_TEX"
        albedo_p = new_dir / "BaseColor.png"
        albedo_p.write_bytes(albedo_bytes)
        new_meta = make_asset_metadata_template(
            asset_id="AsphaltFast",
            revision="r1",
            category="asphalt",
            files=[
                {
                    "path": "BaseColor.png",
                    "role": "albedo",
                    "size_bytes": len(albedo_bytes),
                    "sha256": hashlib.sha256(albedo_bytes).hexdigest(),
                }
            ],
        )
        new_aj = new_dir / "asset.json"
        new_aj.write_text(json.dumps(new_meta, indent=2) + "\n", encoding="utf-8")

        # Force all newly created directory & file mtimes to match/precede index.json mtime
        old_ns = idx_st.st_mtime_ns - 1_000_000
        for p in (
            albedo_p,
            new_aj,
            new_dir,
            new_dir.parent,
            self.lib_root / "materials" / "asphalt",
            self.lib_root / "materials",
        ):
            os.utime(p, ns=(old_ns, old_ns))

        # Cache MUST be rejected due to discovered asset.json set mismatch, and load_or_scan_index finds 3 assets
        self.assertIsNone(_try_load_cached_index(self.lib_root))
        fresh = load_or_scan_index(self.lib_root)
        self.assertIn(("AsphaltFast", "r1"), fresh.assets)
        self.assertEqual(len(fresh.assets), 3)

        # Also reject cached index when index.json contains non-empty raw_issues
        rebuild_index(self.lib_root)
        idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
        idx_data["issues"] = [{"code": "stale_issue", "path": "x/asset.json", "message": "old"}]
        idx_path.write_text(json.dumps(idx_data, indent=2) + "\n", encoding="utf-8")
        self.assertIsNone(_try_load_cached_index(self.lib_root))
        rescanned = load_or_scan_index(self.lib_root)
        self.assertEqual(rescanned.issues, [])
        self.assertEqual(len(rescanned.assets), 3)


class TestAgentRefinerGuardrail(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="gs_test_agent_refiner_"))
        self.map_dir = self.tmp / "Map01_work"
        (self.map_dir / "editor" / "modifications").mkdir(parents=True, exist_ok=True)
        self.task_input = {
            "task_id": "refine_tile_0_0",
            "input_version": "v1",
            "chunk_id": "tile_0_0",
            "defect_id": "DEF-0001",
            "read_only_objects": ["stop_line_west", "signal_tl_w", "road_1_lane_1"],
            "approved_templates": ["asphalt_fine_v2", "asphalt_weathered_v3", "oak_tree_lod"],
            "approved_anchors": ["tree_anchor_b", "tree_anchor_c"],
            "param_bounds": {
                "uv_offset_m": [-4.0, 4.0],
                "wear_intensity": [0.0, 0.5],
            },
        }

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _make_evaluator(self, metric_by_template: Dict[str, float]):
        def evaluator(state_dir: Path) -> EvaluationScore:
            sf = state_dir / "editor" / "modifications" / "refinement_state.json"
            if not sf.is_file():
                return EvaluationScore(mandatory_passed=True, target_metric=0.82)
            st = json.loads(sf.read_text())
            paving = st.get("objects", {}).get("paving_seg_0", {})
            tpl = paving.get("params", {}).get("template_id", "default")
            return EvaluationScore(
                mandatory_passed=True,
                target_metric=metric_by_template.get(tpl, 0.82),
            )

        return evaluator

    def test_01_scenario_a_successful_improvement_accept_and_frozen_replay(self) -> None:
        # Verify vendor-agnostic JSON Schema matches the 5-action allowlist
        schema = get_proposal_json_schema()
        self.assertEqual(len(ALLOWED_AGENT_ACTIONS), 5)
        self.assertEqual(
            set(schema["properties"]["operations"]["items"]["properties"]["action_type"]["enum"]),
            set(ALLOWED_AGENT_ACTIONS),
        )

        def good_proposer(inp: Dict[str, Any], round_idx: int) -> AgentProposal:
            if round_idx == 1:
                return AgentProposal(
                    task_id=inp["task_id"],
                    decision="propose",
                    defect_id="DEF-0001",
                    evidence_ref="preview/tile_0_0_top.png",
                    reason="Swap repetitive paving template to fine non-repeating asphalt",
                    expected_improvement="Reduce non-zero-lag autocorrelation below 0.40",
                    operations=[
                        {
                            "op_id": "op_001",
                            "target_object_id": "paving_seg_0",
                            "prev_version": inp["input_version"],
                            "action_type": "swap_paving_appearance",
                            "params": {"template_id": "asphalt_fine_v2", "uv_offset_m": 1.25},
                            "affected_scope": ["tile_0_0"],
                            "reverify_items": ["texture_repetition"],
                        }
                    ],
                )
            return AgentProposal(
                task_id=inp["task_id"],
                decision="accept",
                defect_id="DEF-0001",
                reason="Metric meets threshold",
                operations=[],
            )

        evaluator = self._make_evaluator({"asphalt_fine_v2": 0.31})
        refiner = AgentRefiner(
            backend=CallableProposerBackend(good_proposer),
            evaluator_fn=evaluator,
            config=AgentRefinementConfig(max_rounds=2, backend_name="callable"),
        )
        res = refiner.refine(self.map_dir, self.task_input).to_dict()
        self.assertEqual(res["final_status"], "accepted")
        self.assertAlmostEqual(res["baseline_metric"], 0.82)
        self.assertAlmostEqual(res["final_metric"], 0.31)
        self.assertEqual(len(res["accepted_operations"]), 1)

        # Replay frozen decisions onto a brand new clean directory with ZERO model calls!
        replay_dir = self.tmp / "Map01_replay"
        (replay_dir / "editor").mkdir(parents=True)
        frozen_path = self.map_dir / "editor" / "modifications" / "frozen_decisions.json"
        rep = replay_frozen_decisions(replay_dir, frozen_path, evaluator_fn=evaluator)
        self.assertEqual(rep["model_calls"], 0)
        self.assertEqual(rep["replayed_op_ids"], ["op_001"])
        self.assertAlmostEqual(rep["evaluation"]["target_metric"], 0.31)

        # Also verify FrozenReplayProposerBackend runs through AgentRefiner with 0 model calls
        replay_dir_2 = self.tmp / "Map01_replay_backend"
        (replay_dir_2 / "editor").mkdir(parents=True)
        rep2 = run_refinement_loop(
            replay_dir_2,
            self.task_input,
            proposer_backend=FrozenReplayProposerBackend(frozen_path),
            evaluator_fn=evaluator,
        )
        self.assertEqual(rep2["final_status"], "accepted")
        self.assertEqual(rep2["model_calls"], 0)
        self.assertAlmostEqual(rep2["final_metric"], 0.31)

    def test_02_scenario_b_no_improvement_automatic_rollback(self) -> None:
        def no_improve_proposer(inp: Dict[str, Any], _round: int) -> Dict[str, Any]:
            return {
                "task_id": inp["task_id"],
                "decision": "propose",
                "defect_id": "DEF-0001",
                "reason": "Try weathered variant",
                "operations": [
                    {
                        "op_id": "op_bad_1",
                        "target_object_id": "paving_seg_0",
                        "prev_version": inp["input_version"],
                        "action_type": "swap_paving_appearance",
                        "params": {"template_id": "asphalt_weathered_v3", "uv_offset_m": 0.5},
                    }
                ],
            }

        # Evaluator reports regression (0.91 > baseline 0.82) -> MUST auto-rollback!
        evaluator = self._make_evaluator({"asphalt_weathered_v3": 0.91})
        res = run_refinement_loop(
            self.map_dir,
            self.task_input,
            proposer_fn=no_improve_proposer,
            evaluator_fn=evaluator,
        )
        self.assertEqual(res["final_status"], "rolled_back")
        self.assertEqual(len(res["accepted_operations"]), 0)
        self.assertFalse(
            (self.map_dir / "editor" / "modifications" / "refinement_state.json").exists(),
            "Rolled-back delta must never mutate committed state",
        )

    def test_03_scenario_c_l2_05_unauthorized_proposals_whole_batch_blocked(self) -> None:
        def valid_op(op_id: str = "op_valid") -> Dict[str, Any]:
            return {
                "op_id": op_id,
                "target_object_id": "paving_seg_0",
                "prev_version": "v1",
                "action_type": "swap_paving_appearance",
                "params": {"template_id": "asphalt_fine_v2", "uv_offset_m": 0.5},
            }

        bad_batches: List[tuple[str, Dict[str, Any]]] = [
            (
                "invalid_template",
                {
                    "task_id": "refine_tile_0_0",
                    "decision": "propose",
                    "defect_id": "DEF-0001",
                    "reason": "bad template",
                    "operations": [
                        valid_op("op_ok_1"),
                        {
                            "op_id": "op_bad_tpl",
                            "target_object_id": "paving_seg_1",
                            "prev_version": "v1",
                            "action_type": "swap_paving_appearance",
                            "params": {"template_id": "unapproved_web_download"},
                        },
                    ],
                },
            ),
            (
                "move_stop_line",
                {
                    "task_id": "refine_tile_0_0",
                    "decision": "propose",
                    "defect_id": "DEF-0001",
                    "reason": "move stop line",
                    "operations": [
                        valid_op("op_ok_2"),
                        {
                            "op_id": "op_move_stop",
                            "target_object_id": "stop_line_west",
                            "prev_version": "v1",
                            "action_type": "move_or_remove_auto_decor",
                            "params": {"anchor_id": "tree_anchor_b"},
                        },
                    ],
                },
            ),
            (
                "duplicate_op_id",
                {
                    "task_id": "refine_tile_0_0",
                    "decision": "propose",
                    "defect_id": "DEF-0001",
                    "reason": "dup op",
                    "operations": [valid_op("op_dup"), {**valid_op("op_dup"), "target_object_id": "paving_seg_2"}],
                },
            ),
            (
                "stale_prev_version",
                {
                    "task_id": "refine_tile_0_0",
                    "decision": "propose",
                    "defect_id": "DEF-0001",
                    "reason": "stale version",
                    "operations": [{**valid_op("op_stale"), "prev_version": "v0_old"}],
                },
            ),
            (
                "arbitrary_code_and_action",
                {
                    "task_id": "refine_tile_0_0",
                    "decision": "propose",
                    "defect_id": "DEF-0001",
                    "reason": "exec script",
                    "operations": [
                        {
                            "op_id": "op_exec",
                            "target_object_id": "paving_seg_0",
                            "prev_version": "v1",
                            "action_type": "run_python_script",
                            "params": {"code": "import os; os.remove('/etc/passwd')"},
                        }
                    ],
                },
            ),
            (
                "out_of_bounds_and_unknown_field",
                {
                    "task_id": "refine_tile_0_0",
                    "decision": "propose",
                    "defect_id": "DEF-0001",
                    "reason": "oob",
                    "extra_illegal_key": True,
                    "operations": [
                        {
                            "op_id": "op_oob",
                            "target_object_id": "paving_seg_0",
                            "prev_version": "v1",
                            "action_type": "swap_paving_appearance",
                            "params": {"template_id": "asphalt_fine_v2", "uv_offset_m": 99.0},
                        }
                    ],
                },
            ),
        ]

        evaluator = self._make_evaluator({"asphalt_fine_v2": 0.20})
        for label, batch in bad_batches:
            ok, violations = validate_refinement_proposal(batch, self.task_input)
            self.assertFalse(ok, f"Batch '{label}' must fail L2-05 validation")
            self.assertTrue(len(violations) >= 1)

            # Confirm whole-batch rejection leaves committed state completely untouched!
            res = run_refinement_loop(
                self.map_dir,
                self.task_input,
                proposer_fn=lambda _inp, _r, b=batch: b,
                evaluator_fn=evaluator,
            )
            self.assertEqual(res["final_status"], "rejected_l2_05", f"Expected L2-05 reject for {label}")
            self.assertEqual(len(res["accepted_operations"]), 0)
            self.assertFalse(
                (self.map_dir / "editor" / "modifications" / "refinement_state.json").exists(),
                f"Whole-batch rejection for '{label}' must apply ZERO operations",
            )

    def test_04_transient_retry_and_level3_passthrough(self) -> None:
        attempts = {"n": 0}

        def flaky_proposer(inp: Dict[str, Any], _round: int) -> Dict[str, Any]:
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise TransientServiceError("Simulated transient timeout")
            return {
                "task_id": inp["task_id"],
                "decision": "accept",
                "defect_id": "DEF-0001",
                "reason": "Recovered after 1 transient retry",
                "operations": [],
            }

        res = run_refinement_loop(
            self.map_dir,
            self.task_input,
            proposer_fn=flaky_proposer,
            evaluator_fn=self._make_evaluator({}),
            max_transient_retries=1,
        )
        self.assertEqual(attempts["n"], 2)
        self.assertEqual(res["final_status"], "accept")

        # Level 3 clean no-op pass-through when absent
        l2_state = {"map_id": "Map01", "level": 2}
        pt = process_level3_constraints(None, l2_state)
        self.assertEqual(pt["mode"], "level2_passthrough")
        self.assertFalse(pt["reconstruction_invoked"])
        self.assertEqual(pt["state"], l2_state)

        # Valid Level 3 handoff across all 4 extension schemas
        l3_valid = {
            "measurement_import": {
                "source_id": "survey_01",
                "capture_time": "2026-01-01T12:00:00Z",
                "camera_intrinsics": {"fx": 1200.0},
                "camera_extrinsics": {"t": [0, 0, 1.5]},
                "lens_model": "pinhole",
                "gnss_imu_pose": {"lat": 37.0, "lon": -122.0},
                "point_cloud_ref": "surveys/pc01.laz",
                "license_ref": "internal_survey",
                "coverage_polygon": [[0, 0], [100, 0], [100, 20], [0, 20]],
                "enu_origin_version": 1,
            },
            "spatial_registration": {
                "local_transform": {"t": [0, 0, 0]},
                "control_points": [[10, 5, 0]],
                "residual_m": 0.008,
                "valid_region": [[0, 0], [100, 20]],
                "confidence": 0.96,
            },
            "local_replacement": {
                "source_ref": "survey_01",
                "building_meshes": [],
                "facade_textures": [],
                "terrain_patch": None,
                "facility_anchors": [],
                "transient_actors_removed": True,
            },
            "independent_comparison": {
                "holdout_images": ["holdout_01.png"],
                "holdout_point_cloud": "holdout_pc.laz",
                "holdout_routes": ["route_a"],
                "coverage_ratio": 0.85,
                "geometric_error_m": 0.012,
                "reprojection_error_px": 1.1,
            },
        }
        ok_l3, errs_l3 = validate_level3_handoff(l3_valid)
        self.assertTrue(ok_l3, f"Valid Level 3 handoff failed: {errs_l3}")
        applied_l3 = process_level3_constraints(l3_valid, l2_state)
        self.assertEqual(applied_l3["mode"], "level3_constrained")
        self.assertEqual(len(applied_l3["applied_extensions"]), 4)

        # Verify GenericCliProposerBackend stages read-only evidence, --image, and --output-schema
        dummy_img = self.tmp / "preview_crop.png"
        dummy_img.write_bytes(b"\x89PNG\r\n\x1a\nMOCK_IMAGE")
        seen_cmds: List[List[str]] = []

        def mock_cli_runner(cmd: List[str], **kwargs: Any) -> subprocess.CompletedProcess:
            seen_cmds.append(list(cmd))
            self.assertIn("--output-schema", cmd)
            self.assertIn("--image", cmd)
            schema_file = Path(cmd[cmd.index("--output-schema") + 1])
            self.assertTrue(schema_file.is_file())
            self.assertEqual(schema_file.stat().st_mode & 0o222, 0, "Staged schema must be read-only")
            payload = {
                "task_id": self.task_input["task_id"],
                "decision": "accept",
                "defect_id": "DEF-0001",
                "reason": "Generic multimodal CLI verified no defect",
                "operations": [],
            }
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

        cli_backend = GenericCliProposerBackend(
            ["my-multimodal-agent", "exec"],
            runner=mock_cli_runner,
        )
        cli_input = {**self.task_input, "evidence_images": [str(dummy_img)]}
        cli_res = run_refinement_loop(
            self.tmp / "Map01_cli_work",
            cli_input,
            proposer_backend=cli_backend,
            evaluator_fn=self._make_evaluator({}),
        )
        self.assertEqual(cli_res["final_status"], "accept")
        self.assertEqual(cli_res["backend_name"], "generic_cli")
        self.assertEqual(len(seen_cmds), 1)

    def test_05_tampered_frozen_replay_rejected_and_surface_auto_delta_applied(self) -> None:
        # Part A: Verify accepted surface/auto refinement propagates deltas to
        # editor/auto_layer.json, editor/surface_modifications.json, and editor/surface_grid.json
        editor_dir = self.map_dir / "editor"
        editor_dir.mkdir(parents=True, exist_ok=True)
        (editor_dir / "auto_layer.json").write_text(
            json.dumps({"schema_version": 1, "roughness_delta": 0.0, "crack_density_scale": 1.0}, indent=2),
            encoding="utf-8",
        )
        (editor_dir / "surface_modifications.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "paving_segments": [
                        {"segment_id": "paving_seg_0", "template_id": "asphalt_base_v1", "roughness": 0.70}
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        orig_grid = [[0.5 for _ in range(16)] for _ in range(8)]
        (editor_dir / "surface_grid.json").write_text(
            json.dumps({"schema_version": 1, "luminance_grid": orig_grid}, indent=2),
            encoding="utf-8",
        )

        def delta_proposer(inp: Dict[str, Any], round_idx: int) -> Dict[str, Any]:
            if round_idx == 1:
                return {
                    "task_id": inp["task_id"],
                    "decision": "propose",
                    "defect_id": "DEF-0001",
                    "reason": "Apply surface roughness & template refinement",
                    "operations": [
                        {
                            "op_id": "op_delta_1",
                            "target_object_id": "paving_seg_0",
                            "prev_version": inp["input_version"],
                            "action_type": "swap_paving_appearance",
                            "params": {
                                "template_id": "asphalt_fine_v2",
                                "uv_offset_m": 1.5,
                                "adjust_roughness": -0.05,
                                "adjust_crack_density": 0.8,
                            },
                        }
                    ],
                }
            return {
                "task_id": inp["task_id"],
                "decision": "accept",
                "defect_id": "DEF-0001",
                "reason": "Done",
                "operations": [],
            }

        res = run_refinement_loop(
            self.map_dir,
            self.task_input,
            proposer_fn=delta_proposer,
            evaluator_fn=self._make_evaluator({"asphalt_fine_v2": 0.28}),
        )
        self.assertEqual(res["final_status"], "accepted")

        auto_after = json.loads((editor_dir / "auto_layer.json").read_text(encoding="utf-8"))
        self.assertIn("op_delta_1", auto_after["refinement_applied_ops"])
        self.assertAlmostEqual(auto_after["roughness_delta"], -0.05, places=5)
        self.assertAlmostEqual(auto_after["crack_density_scale"], 0.8, places=5)

        surf_after = json.loads((editor_dir / "surface_modifications.json").read_text(encoding="utf-8"))
        self.assertIn("paving_seg_0", surf_after["refinement_overrides"])
        self.assertEqual(surf_after["paving_segments"][0]["template_id"], "asphalt_fine_v2")
        self.assertAlmostEqual(surf_after["paving_segments"][0]["roughness"], 0.65, places=5)

        grid_after = json.loads((editor_dir / "surface_grid.json").read_text(encoding="utf-8"))
        self.assertIn("op_delta_1", grid_after["refinement_applied_ops"])
        self.assertNotEqual(grid_after["luminance_grid"], orig_grid)

        # Part B: Tampered frozen_decisions.json MUST be rejected by L2-05 during replay!
        frozen_path = self.map_dir / "editor" / "modifications" / "frozen_decisions.json"
        tampered = json.loads(frozen_path.read_text(encoding="utf-8"))
        tampered["accepted_operations"][0]["target_object_id"] = "stop_line_west"
        tampered["accepted_operations"][0]["action_type"] = "run_python_script"
        tampered_path = self.tmp / "tampered_frozen_decisions.json"
        tampered_path.write_text(json.dumps(tampered, indent=2) + "\n", encoding="utf-8")

        replay_dir = self.tmp / "Map01_tampered_replay"
        (replay_dir / "editor").mkdir(parents=True)
        with self.assertRaises(RefinementGuardrailError) as ctx:
            replay_frozen_decisions(replay_dir, tampered_path)
        self.assertEqual(ctx.exception.code, "L2-05")
        self.assertTrue(len(ctx.exception.violations) >= 1)
        self.assertFalse(
            (replay_dir / "editor" / "modifications" / "refinement_state.json").exists(),
            "Tampered frozen replay must NOT mutate target map directory",
        )


class SyncAssetsTests(unittest.TestCase):
    """Regression tests for tools/asset_manager/sync_assets.py git transport & fallback."""

    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="gs_sim_sync_test_")
        self.tmp = Path(self._td.name)

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_github_https_to_ssh_and_candidate_ordering(self) -> None:
        self.assertEqual(
            sync_assets._github_https_to_ssh("https://github.com/GraySnail/gs-sim-assets.git"),
            "git@github.com:GraySnail/gs-sim-assets.git",
        )
        self.assertEqual(
            sync_assets._github_https_to_ssh("https://github.com/GraySnail/gs-sim-assets"),
            "git@github.com:GraySnail/gs-sim-assets.git",
        )
        self.assertIsNone(
            sync_assets._github_https_to_ssh("https://x-access-token:tok@github.com/GraySnail/gs-sim-assets.git")
        )
        self.assertIsNone(
            sync_assets._github_https_to_ssh("git@github.com:GraySnail/gs-sim-assets.git")
        )
        self.assertIsNone(sync_assets._github_https_to_ssh("/tmp/local_assets_repo"))

        https_url = "https://github.com/GraySnail/gs-sim-assets.git"
        ssh_url = "git@github.com:GraySnail/gs-sim-assets.git"
        self.assertEqual(
            sync_assets._resolve_git_clone_candidates(https_url, None, prefer_ssh=True),
            [ssh_url, https_url],
        )
        self.assertEqual(
            sync_assets._resolve_git_clone_candidates(https_url, None, prefer_ssh=False),
            [https_url, ssh_url],
        )
        self.assertEqual(
            sync_assets._resolve_git_clone_candidates(https_url, "/custom/override", prefer_ssh=True),
            ["/custom/override"],
        )

    def test_sync_from_git_fallback_and_non_interactive_env(self) -> None:
        # Build a minimal local git repository with tag v1.0.0
        src_repo = self.tmp / "assets_origin"
        src_repo.mkdir()
        (src_repo / "README.md").write_text("demo assets\n", encoding="utf-8")
        git_env = {
            **os.environ,
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "test@example.com",
        }
        subprocess.run(["git", "init", "-q"], cwd=src_repo, check=True, env=git_env)
        subprocess.run(["git", "add", "README.md"], cwd=src_repo, check=True, env=git_env)
        subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=src_repo, check=True, env=git_env)
        subprocess.run(["git", "tag", "v1.0.0"], cwd=src_repo, check=True, env=git_env)

        lock_path = self.tmp / "assets.lock.json"
        lock = sync_assets.generate_lockfile(
            src_repo, lock_path, "https://github.com/GraySnail/gs-sim-assets.git", "v1.0.0"
        )

        # Verify fallback succeeds when first candidate fails, and GIT_TERMINAL_PROMPT=0 is passed
        seen_envs: List[str | None] = []
        real_run = subprocess.run

        def spy_run(cmd: Any, *args: Any, **kwargs: Any) -> subprocess.CompletedProcess:
            if isinstance(cmd, list) and any(op in cmd for op in ("clone", "fetch")):
                env = kwargs.get("env")
                seen_envs.append(env.get("GIT_TERMINAL_PROMPT") if isinstance(env, dict) else None)
            return real_run(cmd, *args, **kwargs)

        dest = self.tmp / "asset_library"
        bad_url = str(self.tmp / "nonexistent_repo")
        orig_resolve = sync_assets._resolve_git_clone_candidates
        orig_sub_run = sync_assets.subprocess.run
        try:
            sync_assets._resolve_git_clone_candidates = lambda repo_url, repo_override, prefer_ssh=None: [
                bad_url,
                str(src_repo),
            ]
            sync_assets.subprocess.run = spy_run
            sync_assets.sync_from_git(lock["source"], dest, lock, None)
        finally:
            sync_assets._resolve_git_clone_candidates = orig_resolve
            sync_assets.subprocess.run = orig_sub_run

        self.assertGreaterEqual(len(seen_envs), 2)
        self.assertTrue(all(v == "0" for v in seen_envs), f"Expected GIT_TERMINAL_PROMPT=0, got {seen_envs}")
        ok, errs = sync_assets.verify_directory(dest, lock)
        self.assertTrue(ok, f"Expected synced directory to verify cleanly: {errs}")

        # Verify clear error when all candidates fail
        with self.assertRaises(RuntimeError) as ctx:
            sync_assets.sync_from_git(lock["source"], self.tmp / "dest_fail", lock, bad_url)
        self.assertIn("--repo-override", str(ctx.exception))

    def test_verify_directory_detects_extra_untracked_file(self) -> None:
        dest = self.tmp / "verified_assets"
        (dest / "materials" / "asphalt").mkdir(parents=True)
        tracked = dest / "materials" / "asphalt" / "base.png"
        tracked.write_bytes(b"TRACKED_PNG_BYTES")
        lock = {
            "schema_version": 1,
            "files": [
                {
                    "path": "materials/asphalt/base.png",
                    "size_bytes": len(b"TRACKED_PNG_BYTES"),
                    "sha256": sync_assets.sha256_file(tracked),
                }
            ],
        }
        ok_clean, errs_clean = sync_assets.verify_directory(dest, lock)
        self.assertTrue(ok_clean, f"Expected clean verify: {errs_clean}")

        # Drop an unexpected untracked file under tracked directory
        rogue = dest / "materials" / "asphalt" / "rogue_untracked.png"
        rogue.write_bytes(b"UNTRACKED_PAYLOAD")
        ok_extra, errs_extra = sync_assets.verify_directory(dest, lock)
        self.assertFalse(ok_extra)
        self.assertTrue(
            any("Unexpected untracked file" in e and "rogue_untracked.png" in e for e in errs_extra),
            f"Expected untracked file error, got {errs_extra}",
        )


class TestWave2ToolchainUpgrades(unittest.TestCase):
    """Regression suite for Wave 2 (T6-4b/c/d) map_converter, asset_compiler, validator, calibration & RTX script."""

    @staticmethod
    def _write_png_rgb(path: Path, width: int, height: int, pixel_fn: Any) -> None:
        import zlib

        def _chunk(ctype: bytes, data: bytes) -> bytes:
            crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

        raw = bytearray()
        for y in range(height):
            raw.append(0)  # filter type None
            for x in range(width):
                r, g, b = pixel_fn(x, y)
                raw.extend((r & 0xFF, g & 0xFF, b & 0xFF))
        ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
        png = (
            b"\x89PNG\r\n\x1a\n"
            + _chunk(b"IHDR", ihdr)
            + _chunk(b"IDAT", zlib.compress(bytes(raw), 6))
            + _chunk(b"IEND", b"")
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(png)

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="gs_test_w2_"))
        self.map_converter = _find_tool_bin("map_converter")
        self.asset_compiler = _find_tool_bin("asset_compiler")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_01_map_converter_double_lines_crosswalk_stopline_arrows_and_3d_props(self) -> None:
        xodr_path = self.tmp / "RichUrban.xodr"
        xodr_path.write_text(
            """<?xml version="1.0" encoding="UTF-8"?>
<OpenDRIVE>
  <header revMajor="1" revMinor="7" name="RichUrban" version="1.0"/>
  <road name="MainAve" length="120.0" id="1" junction="-1">
    <planView>
      <geometry s="0.0" x="0.0" y="0.0" hdg="0.0" length="120.0">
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
            <roadMark sOffset="0.0" type="solid broken" color="white" width="0.15"/>
          </lane>
          <lane id="-2" type="sidewalk" level="false">
            <width sOffset="0.0" a="2.0" b="0.0" c="0.0" d="0.0"/>
          </lane>
        </right>
      </laneSection>
    </lanes>
    <objects>
      <object id="10" name="ZebraCrossing" type="crosswalk" s="60.0" t="0.0" zOffset="0.0" hdg="0.0" length="3.6" width="7.0" height="0.02"/>
      <object id="11" name="MainStopLine" type="stopLine" s="55.0" t="-1.75" zOffset="0.0" hdg="0.0" length="0.45" width="3.5" height="0.02"/>
      <object id="12" name="LeftTurnArrow" type="arrow" s="45.0" t="-1.75" zOffset="0.0" hdg="0.0" length="4.0" width="1.5" height="0.02"/>
      <object id="13" name="Lamp1" type="streetLamp" s="25.0" t="-4.8" zOffset="0.0" hdg="0.0" length="0.5" width="0.5" height="6.8"/>
      <object id="14" name="Guardrail1" type="guardrail" s="30.0" t="4.2" zOffset="0.0" hdg="0.0" length="24.0" width="0.25" height="0.85"/>
      <object id="15" name="Barrier1" type="jerseyBarrier" s="85.0" t="-4.2" zOffset="0.0" hdg="0.0" length="16.0" width="0.55" height="0.95"/>
    </objects>
    <signals>
      <signal id="20" name="MainTrafficLight" s="57.0" t="-4.5" dynamic="yes" orientation="+" zOffset="5.2" type="1000001" subtype="-1"/>
      <signal id="21" name="SpeedLimit50" s="20.0" t="-4.6" dynamic="no" orientation="+" zOffset="2.2" type="274" subtype="50"/>
    </signals>
  </road>
</OpenDRIVE>
""",
            encoding="utf-8",
        )

        raw_dir = self.tmp / "RichUrban_raw"
        _run_cmd([str(self.map_converter), "--input", str(xodr_path), "--output", str(raw_dir), "--map-id", "RichUrban"])

        rn = json.loads((raw_dir / "roads" / "road_network.json").read_text(encoding="utf-8"))
        sv = rn.get("surface_variation", {})
        self.assertGreaterEqual(sv.get("crosswalk_count", 0), 1)
        self.assertGreaterEqual(sv.get("stopline_count", 0), 1)
        self.assertGreaterEqual(sv.get("lane_arrow_count", 0), 1)
        self.assertGreaterEqual(sv.get("prop_3d_count", 0), 5)

        tile_glbs = sorted(
            p for p in (raw_dir / "runtime" / "tiles").glob("*.glb")
            if not any(p.name.endswith(s) for s in ("_lod1.glb", "_lod2.glb", "_collision.glb", "_ranging.glb"))
        )
        self.assertGreaterEqual(len(tile_glbs), 1)
        all_tris = []
        for g in tile_glbs:
            _, tris = _read_glb_triangles(g)
            all_tris.extend(tris)

        sem_ids = {t.semantic_class_id for t in all_tris}
        self.assertIn(2, sem_ids, "Expected lane marking/crosswalk/arrow semantic_class_id=2")
        self.assertIn(4, sem_ids, "Expected guardrail/barrier semantic_class_id=4")
        self.assertIn(6, sem_ids, "Expected streetlight/traffic-light/signpost semantic_class_id=6")

        max_z = max(max(t.p0[2], t.p1[2], t.p2[2]) for t in all_tris)
        self.assertGreaterEqual(max_z, 5.0, f"Expected elevated 3D streetlight/traffic-light geometry, got max_z={max_z}")
        # Verify vertical segmentation invariant (every triangle z_span <= 2.5m so overpass_false_wall never trips)
        max_z_span = max(max(t.p0[2], t.p1[2], t.p2[2]) - min(t.p0[2], t.p1[2], t.p2[2]) for t in all_tris)
        self.assertLessEqual(max_z_span, 2.5, f"Triangle z_span exceeded 2.5m: {max_z_span}")

        # Independent validator must pass with 0 defects
        rep = validate_map_directory(raw_dir, write_report=False)
        self.assertTrue(rep["passed"], f"RichUrban validation failed: {rep['defects']}")

        # Package with empty asset library for fast verification of collision proxies retaining 3D props
        empty_lib = self.tmp / "empty_lib"
        empty_lib.mkdir()
        pkg_dir = self.tmp / "RichUrban_pkg"
        _run_cmd([
            str(self.asset_compiler),
            "--package-map", str(raw_dir),
            "--output", str(pkg_dir),
            "--map-id", "RichUrban",
            "--asset-library", str(empty_lib),
        ])
        col_glbs = sorted((pkg_dir / "runtime" / "collision").glob("*_collision.glb"))
        self.assertGreaterEqual(len(col_glbs), 1)
        col_sems = set()
        for cg in col_glbs:
            _, ctris = _read_glb_triangles(cg)
            col_sems.update(t.semantic_class_id for t in ctris)
        self.assertNotIn(2, col_sems, "Flat lane markings (sem=2) should not pollute collision meshes")
        self.assertTrue(4 in col_sems or 6 in col_sems, f"Expected 3D prop colliders (sem 4 or 6) in collision mesh, got {col_sems}")

    def test_02_asset_compiler_real_pbr_asset_library_lookup_fallback_and_gstex_validation(self) -> None:
        # Convert Map01 to raw dir
        std_dir = self.tmp / "std"
        _run_cmd([str(self.map_converter), "--generate-standard-maps", str(std_dir)])
        raw_map01 = std_dir / "Map01"

        # 1. Build a mini asset_library with real 64x64 aperiodic asphalt & concrete PBR PNGs
        mini_lib = self.tmp / "mini_asset_lib"
        asph_dir = mini_lib / "materials" / "asphalt" / "Asphalt020L" / "r1"
        conc_dir = mini_lib / "materials" / "concrete" / "Concrete040" / "r1"

        import random as _rnd

        rng = _rnd.Random(2026)
        noise_table = [[rng.randint(35, 115) for _ in range(64)] for _ in range(64)]
        self._write_png_rgb(asph_dir / "Asphalt020L_BaseColor.png", 64, 64, lambda x, y: (noise_table[y][x], noise_table[y][x], noise_table[y][x]))
        self._write_png_rgb(asph_dir / "Asphalt020L_Normal.png", 64, 64, lambda x, y: (128, 128, 255))
        self._write_png_rgb(asph_dir / "Asphalt020L_Roughness.png", 64, 64, lambda x, y: (210, 210, 210))
        self._write_png_rgb(asph_dir / "Asphalt020L_AO.png", 64, 64, lambda x, y: (240, 240, 240))
        self._write_png_rgb(conc_dir / "Concrete040_BaseColor.png", 64, 64, lambda x, y: (150 + (noise_table[y][x] % 35), 148, 144))
        self._write_png_rgb(conc_dir / "Concrete040_Normal.png", 64, 64, lambda x, y: (128, 128, 255))
        self._write_png_rgb(conc_dir / "Concrete040_ARM.png", 64, 64, lambda x, y: (245, 220, 0))

        pkg_real = self.tmp / "Map01_real_lib"
        proc_real = _run_cmd([
            str(self.asset_compiler),
            "--package-map", str(raw_map01),
            "--output", str(pkg_real),
            "--map-id", "Map01",
            "--asset-library", str(mini_lib),
        ])
        out_real = json.loads(proc_real.stdout)
        self.assertGreater(out_real["asset_library_texture_count"], 0)

        td_real = json.loads((pkg_real / "runtime" / "textures" / "texture_descriptors.json").read_text(encoding="utf-8"))
        self.assertEqual(td_real["asset_library_texture_count"], out_real["asset_library_texture_count"])
        lib_entries = [t for t in td_real["textures"] if t.get("texture_source") == "asset_library"]
        self.assertGreater(len(lib_entries), 0)
        self.assertTrue(all(t["gstex_width"] == 64 and t["gstex_height"] == 64 for t in lib_entries))

        # Validator inspects baked .gstex directly -> surface_grid_source == "baked_gstex", 0 warnings!
        rep_pkg = validate_map_directory(pkg_real, write_report=False)
        self.assertTrue(rep_pkg["passed"], f"Packaged Map01 failed validation: {rep_pkg['defects']}")
        self.assertEqual(rep_pkg["measured"]["surface_grid_source"], "baked_gstex")
        self.assertIn("gstex_inspection", rep_pkg["measured"])
        self.assertEqual(rep_pkg["warnings"], [])

        # 2. Empty asset_library -> deterministic procedural_fallback
        empty_lib = self.tmp / "empty_asset_lib"
        empty_lib.mkdir()
        pkg_fb = self.tmp / "Map01_fallback"
        proc_fb = _run_cmd([
            str(self.asset_compiler),
            "--package-map", str(raw_map01),
            "--output", str(pkg_fb),
            "--map-id", "Map01",
            "--asset-library", str(empty_lib),
        ])
        out_fb = json.loads(proc_fb.stdout)
        self.assertEqual(out_fb["asset_library_texture_count"], 0)
        td_fb = json.loads((pkg_fb / "runtime" / "textures" / "texture_descriptors.json").read_text(encoding="utf-8"))
        self.assertTrue(all(t.get("texture_source") == "procedural_fallback" for t in td_fb["textures"]))

    def test_03_calibrate_vehicle_real_cpp_14dof_cross_validation(self) -> None:
        from tools.vehicle_calibration.calibrate_vehicle import validate_with_engine_binary

        sedan_yaml = REPO_ROOT / "examples" / "calibration" / "sedan_calibration.yaml"
        self.assertTrue(sedan_yaml.is_file())

        # Missing binary must gracefully skip without raising
        missing_res = validate_with_engine_binary(self.tmp / "nonexistent_gs_sim_nogpu", sedan_yaml)
        self.assertFalse(missing_res["ok"])
        self.assertTrue(missing_res.get("skipped"))

        # Real C++ 14-DOF cross-validation: prefer active build dir derived from GS_TOOLS_BIN_DIR
        nogpu_candidates = []
        tools_bin_env = os.environ.get("GS_TOOLS_BIN_DIR", "").strip()
        if tools_bin_env:
            nogpu_candidates.append(Path(tools_bin_env).resolve().parent / "app" / "gs_sim_nogpu")
        nogpu_candidates.append(REPO_ROOT / "build" / "app" / "gs_sim_nogpu")
        nogpu_bin = next((p for p in nogpu_candidates if p.is_file()), nogpu_candidates[-1])
        if nogpu_bin.is_file():
            res = validate_with_engine_binary(nogpu_bin, sedan_yaml, steps=20, initial_speed_mps=15.0)
            self.assertTrue(res["ok"], f"C++ 14-DOF cross-validation failed: {res}")
            self.assertTrue(res["cross_validation_passed"])
            self.assertEqual(res["ego_model"], "calibrated/four_wheel_14dof")
            self.assertEqual(res["steps_executed"], 20)
            self.assertTrue(res["metrics_loaded"])
            self.assertLess(res["rel_delta_pct"], 5.0)

    def test_04_verify_rtx_gpu_script_syntax_and_cli_flags(self) -> None:
        script = REPO_ROOT / "scripts" / "verify_rtx_gpu.sh"
        self.assertTrue(script.is_file())
        _run_cmd(["bash", "-n", str(script)])
        help_proc = _run_cmd(["bash", str(script), "--help"])
        for flag in ("--gpu-index", "--soak-steps", "--golden-dir", "--min-ssim", "--min-psnr"):
            self.assertIn(flag, help_proc.stdout, f"Missing expected CLI flag {flag} in verify_rtx_gpu.sh --help")


if __name__ == "__main__":
    unittest.main()
