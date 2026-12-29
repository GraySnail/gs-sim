#!/usr/bin/env python3
"""Portable Headless Blender 4.0+ Production Script for gs-sim Level 2 Map Generation.

Designed for deterministic background execution on real Blender 4.0.2+:
  blender --background --factory-startup --python-exit-code 1 \
      --python tools/blender/generate_map.py -- \
      --scene-json <path/to/editor/scene.json> \
      --whitebox-glb <path/to/editor/whitebox.glb> \
      --output-dir <path/to/out_dir> \
      --asphalt-dir asset_library/materials/asphalt/Asphalt020L/r1 \
      --hdri asset_library/hdri/sky_sunny_partly_cloudy/r1/sky_sunny_partly_cloudy.hdr \
      --output-blend <path/to/Map01_level2.blend> \
      --output-glb <path/to/Map01_level2.glb> \
      --render-frames 4 --render-res 640x360 --cycles-samples 12 \
      --output-video <path/to/driving_preview.mp4>

Also supports pure-Python CI verification without Blender installed:
  python3 tools/blender/generate_map.py --dry-run-no-blender \
      --scene-json <path/to/editor/scene.json> \
      --whitebox-glb <path/to/editor/whitebox.glb> \
      --output-dir <path/to/out_dir>

Enforces docs/ai-agent-blender-map-pipeline.md & Milestone M3:
  - 5 strict collections: Base_ReadOnly, Auto_Generated, Manual_Delta, Proxies, Inspection_Cameras
  - Inspection_Cameras & temporary helpers strictly excluded from runtime GLB export
  - BMesh local repair & verification policy ONLY (same-road, same-elevation-layer,
    attribute-compatible; forbids global whole-city welding, global smoothing, or decimation)
  - Real CC0 PBR Asphalt Shader Nodes (BaseColor sRGB, Normal Non-Color, Roughness Non-Color,
    optional AO) + Blender 4.0 Principled BSDF socket compatibility + deterministic procedural
    cracks (including cross-256m seam benchmark crack) & road markings + real HDRI sky world
  - Geometry Nodes `Instance on Points` deterministic payloads + roadside curbs/props
  - Cycles baking safety guard (explicitly rejects naive 1 cm/px full-tile 2.62 GB RGBA8 baking!)
  - Portable packed `.blend`, cleaned GLB export with clean re-import round-trip scale/axis check
  - Headless Cycles CPU driving-view frames + top-down 256 m seam crop + ffmpeg `.mp4` encoding
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REQUIRED_COLLECTIONS: Tuple[str, ...] = (
    "Base_ReadOnly",
    "Auto_Generated",
    "Manual_Delta",
    "Proxies",
    "Inspection_Cameras",
)

EXPORT_EXCLUDED_COLLECTIONS: Tuple[str, ...] = ("Inspection_Cameras",)

# 128 MB max single-tile raw RGBA8 budget (naive 256m @ 1cm/px = 2.62 GB -> rejected!)
DEFAULT_BAKE_BUDGET_BYTES = 128 * 1024 * 1024

INSPECTION_CAMERA_SPECS: Tuple[Dict[str, Any], ...] = (
    {
        "name": "cam_front_1080p",
        "kind": "perspective",
        "resolution": [1920, 1080],
        "fov_deg": 60.0,
        "offset_enu": [0.0, 0.0, 1.55],
    },
    {
        "name": "cam_side_1080p",
        "kind": "perspective",
        "resolution": [1920, 1080],
        "fov_deg": 100.0,
        "offset_enu": [0.0, 1.2, 1.45],
    },
    {
        "name": "cam_fisheye_1280x1080",
        "kind": "fisheye_approx",
        "resolution": [1280, 1080],
        "fov_deg": 190.0,
        "offset_enu": [0.0, 0.0, 1.1],
        "lens_note": "Blender approximate projection; not a substitute for target-engine calibration",
    },
)


def _extract_script_argv(raw_argv: Optional[List[str]] = None) -> List[str]:
    argv = list(sys.argv[1:] if raw_argv is None else raw_argv)
    if "--" in argv:
        idx = argv.index("--")
        return argv[idx + 1 :]
    return argv


def _parse_resolution(res_str: str) -> Tuple[int, int]:
    cleaned = res_str.strip().lower().replace("*", "x")
    parts = cleaned.split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid --render-res {res_str!r}; expected WxH such as '640x360'")
    w, h = int(parts[0]), int(parts[1])
    if w < 64 or h < 64:
        raise ValueError(f"Render resolution too small: {w}x{h}")
    # Ensure even dimensions for H.264 yuv420p encoding
    w = w if w % 2 == 0 else w + 1
    h = h if h % 2 == 0 else h + 1
    return w, h


def _ensure_blender_system_python_paths() -> None:
    """Guard against pyenv PATH pollution breaking Ubuntu system Blender's embedded CPython 3.12."""
    if any("/pyenv" in p for p in sys.path) and Path("/usr/lib/python3.12").is_dir():
        cleaned = [p for p in sys.path if "/pyenv" not in p]
        for sys_p in (
            "/usr/lib/python3.12",
            "/usr/lib/python3.12/lib-dynload",
            "/usr/local/lib/python3.12/dist-packages",
            "/usr/lib/python3/dist-packages",
        ):
            if Path(sys_p).exists() and sys_p not in cleaned:
                cleaned.append(sys_p)
        sys.path[:] = cleaned


def _normalize_and_check_relative_path(rel_path: str) -> Tuple[bool, str, str]:
    """Validate and normalize a relative asset/tile path inside the map root."""
    if not rel_path or not isinstance(rel_path, str):
        return False, "", "Empty or non-string path"
    norm = rel_path.replace("\\", "/")
    if norm.startswith("/") or (len(norm) >= 2 and norm[1] == ":"):
        return False, norm, f"Absolute path forbidden: {rel_path}"
    parts = [p for p in norm.split("/") if p and p != "."]
    if any(p == ".." for p in parts):
        return False, norm, f"Parent traversal '..' forbidden: {rel_path}"
    return True, "/".join(parts), ""


def _validate_glb_header(glb_path: Path) -> Tuple[bool, Dict[str, Any], str]:
    """Read and validate binary GLB v2 header & JSON chunk (pure Python stdlib)."""
    if not glb_path.is_file():
        return False, {}, f"Whitebox GLB not found: {glb_path}"
    raw = glb_path.read_bytes()
    if len(raw) < 20:
        return False, {}, f"GLB too small ({len(raw)} bytes): {glb_path}"
    magic, version, total_len = struct.unpack_from("<III", raw, 0)
    if magic != 0x46546C67 or version != 2:
        return False, {}, f"Invalid GLB header magic=0x{magic:08x} version={version}"
    if total_len != len(raw):
        return False, {}, f"GLB length mismatch header={total_len} actual={len(raw)}"
    clen, ctype = struct.unpack_from("<II", raw, 12)
    if ctype != 0x4E4F534A:
        return False, {}, f"GLB first chunk is not JSON (0x{ctype:08x})"
    gltf = json.loads(raw[20 : 20 + clen].decode("utf-8"))
    mesh_count = len(gltf.get("meshes", []))
    prim_count = sum(len(m.get("primitives", [])) for m in gltf.get("meshes", []))
    return (
        True,
        {
            "file_size_bytes": len(raw),
            "mesh_count": mesh_count,
            "primitive_count": prim_count,
            "asset_extras": gltf.get("asset", {}).get("extras", {}),
        },
        "",
    )


def extract_primitive_mappings_from_glb(glb_path: Path) -> Optional[Dict[str, Any]]:
    """Extract per-primitive mapping metadata from a GLB (or its existing sidecar JSON).

    Blender's glTF exporter strips custom `extras.primitive_mappings` arrays on round-trip
    export; preserving them in a companion `<stem>.primitive_mappings.json` sidecar lets
    `asset_compiler` consume Blender-exported geometry without losing semantic/material IDs.
    """
    existing_sidecar = glb_path.with_suffix(".primitive_mappings.json")
    if existing_sidecar.is_file():
        try:
            data = json.loads(existing_sidecar.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("primitives"), list) and data["primitives"]:
                return data
        except Exception:
            pass

    if not glb_path.is_file():
        return None
    raw = glb_path.read_bytes()
    if len(raw) < 20:
        return None
    magic, version, total_len = struct.unpack_from("<III", raw, 0)
    if magic != 0x46546C67 or version != 2 or total_len > len(raw):
        return None
    clen, ctype = struct.unpack_from("<II", raw, 12)
    if ctype != 0x4E4F534A:
        return None
    gltf = json.loads(raw[20 : 20 + clen].decode("utf-8"))
    materials = gltf.get("materials", [])
    accessors = gltf.get("accessors", [])

    prim_records: List[Dict[str, Any]] = []
    prim_idx = 0
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            ex = prim.get("extras", {}) or {}
            mappings = ex.get("primitive_mappings")
            uniform = ex.get("uniform_mapping")
            if not mappings and not uniform:
                prim_idx += 1
                continue
            mat_i = prim.get("material", -1)
            mat_name = (
                str(materials[mat_i].get("name", ""))
                if isinstance(mat_i, int) and 0 <= mat_i < len(materials)
                else ""
            )
            idx_acc = prim.get("indices")
            tri_count = (
                int(accessors[idx_acc]["count"]) // 3
                if isinstance(idx_acc, int) and 0 <= idx_acc < len(accessors)
                else (len(mappings) if isinstance(mappings, list) else 0)
            )
            rec: Dict[str, Any] = {
                "primitive_index": prim_idx,
                "name": mat_name or f"prim_{prim_idx}",
                "material_name": mat_name,
                "triangle_count": tri_count,
            }
            if isinstance(mappings, list) and mappings:
                rec["primitive_mappings"] = mappings
                rec["uniform_mapping"] = mappings[0]
            elif isinstance(uniform, dict):
                rec["uniform_mapping"] = uniform
            prim_records.append(rec)
            prim_idx += 1

    if not prim_records:
        return None
    return {
        "schema_version": 1,
        "source_glb": glb_path.name,
        "glb_file": glb_path.name,
        "primitives": prim_records,
    }


def save_primitive_mappings_sidecar(source_glb: Path, target_glb: Path) -> Optional[Path]:
    """Save a companion `<target_glb>.primitive_mappings.json` sidecar next to target_glb."""
    payload = extract_primitive_mappings_from_glb(source_glb)
    if payload is None:
        return None
    out_payload = dict(payload)
    out_payload["source_glb"] = source_glb.name
    out_payload["glb_file"] = target_glb.name
    sidecar_path = target_glb.with_suffix(".primitive_mappings.json")
    sidecar_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar_path.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
    return sidecar_path


def validate_bake_safety(
    *,
    tile_size_m: float,
    texel_size_m: float = 0.01,
    bake_mode: str = "sparse_hybrid",
    max_single_tile_bytes: int = DEFAULT_BAKE_BUDGET_BYTES,
    low_freq_mask_res: int = 1024,
    tileable_pbr_res: int = 2048,
    sparse_decal_atlas_res: int = 2048,
) -> Tuple[bool, Dict[str, Any]]:
    """Verify Cycles baking configuration against the 2.62 GB full-tile trap.

    Per docs/ai-agent-blender-map-pipeline.md:
      A naive 256 m tile baked at 1 cm/px RGBA8 requires
      25,600 * 25,600 * 4 = 2,621,440,000 bytes (~2.62 GB) BEFORE mipmaps!
      Full-tile uniform dense baking is strictly rejected; production must use
      `sparse_hybrid` (small high-frequency tileable PBR + low-freq segment mask
      + sparse crack/patch decal atlas).
    """
    if tile_size_m <= 0.0 or texel_size_m <= 0.0:
        return False, {"error": "tile_size_m and texel_size_m must be > 0"}

    naive_px_side = int(round(tile_size_m / texel_size_m))
    naive_rgba8_bytes = naive_px_side * naive_px_side * 4
    naive_with_mips_bytes = int(round(naive_rgba8_bytes * (4.0 / 3.0)))

    # Hybrid budget calculation (RGBA8 / R8 linear masks)
    tileable_bytes = tileable_pbr_res * tileable_pbr_res * 4
    low_freq_bytes = low_freq_mask_res * low_freq_mask_res * 4
    decal_atlas_bytes = sparse_decal_atlas_res * sparse_decal_atlas_res * 4
    hybrid_total_bytes = tileable_bytes + low_freq_bytes + decal_atlas_bytes

    errors: List[str] = []
    if bake_mode == "full_tile":
        if naive_rgba8_bytes > max_single_tile_bytes:
            errors.append(
                f"Rejected naive full-tile bake: {tile_size_m:.0f}m @ {texel_size_m * 100.0:.2f}cm/px "
                f"requires {naive_px_side}x{naive_px_side} RGBA8 = "
                f"{naive_rgba8_bytes / 1e9:.2f} GB ({naive_rgba8_bytes} bytes, "
                f"{naive_with_mips_bytes / 1e9:.2f} GB with mipmaps), exceeding "
                f"{max_single_tile_bytes / (1024 * 1024):.1f} MB safety cap!"
            )
    elif bake_mode == "sparse_hybrid":
        if hybrid_total_bytes > max_single_tile_bytes:
            errors.append(
                f"Hybrid bake textures ({hybrid_total_bytes / (1024 * 1024):.1f} MB) exceed "
                f"{max_single_tile_bytes / (1024 * 1024):.1f} MB safety cap"
            )
    else:
        errors.append(f"Unsupported bake_mode '{bake_mode}'; expected 'sparse_hybrid' or 'full_tile'")

    report = {
        "safe": len(errors) == 0,
        "bake_mode": bake_mode,
        "tile_size_m": float(tile_size_m),
        "texel_size_m": float(texel_size_m),
        "naive_full_tile_resolution": [naive_px_side, naive_px_side],
        "naive_full_tile_rgba8_bytes": naive_rgba8_bytes,
        "naive_full_tile_rgba8_gb": round(naive_rgba8_bytes / 1e9, 4),
        "naive_full_tile_with_mipmaps_gb": round(naive_with_mips_bytes / 1e9, 4),
        "hybrid_budget_bytes": hybrid_total_bytes,
        "hybrid_budget_mb": round(hybrid_total_bytes / (1024 * 1024), 2),
        "max_single_tile_bytes": max_single_tile_bytes,
        "color_spaces": {
            "albedo": "sRGB",
            "normal": "Non-Color (Linear)",
            "roughness": "Non-Color (Linear)",
            "wear_mask": "Non-Color (Linear)",
        },
        "errors": errors,
    }
    return len(errors) == 0, report


def _validate_bmesh_policy(allow_global_weld: bool = False) -> Tuple[bool, Dict[str, Any]]:
    """Enforce local-only BMesh geometry repair rules (docs/ai-agent-blender-map-pipeline.md)."""
    policy = {
        "local_connectivity_only": True,
        "merge_scope": "same_source_road_and_same_elevation_layer_only",
        "preserve_uv_material_normal_seams": True,
        "forbid_whole_city_weld": not allow_global_weld,
        "forbid_global_smooth_or_decimate": True,
        "forbid_cross_elevation_layer_merge": True,
        "forbid_curb_step_collapse": True,
        "merge_distance_m": 0.0005,
        "valid": not allow_global_weld,
    }
    return (not allow_global_weld), policy


def _validate_scene_and_build_plan(
    scene_json_path: Path,
    whitebox_glb_path: Path,
    *,
    bake_mode: str = "sparse_hybrid",
    bake_texel_size_m: float = 0.01,
    allow_global_weld: bool = False,
) -> Tuple[bool, Dict[str, Any], List[str]]:
    """Validate scene.json, whitebox.glb, collections, BMesh policy, Geometry Nodes payloads,
    Cycles baking safety, and relative path rewriting."""
    errors: List[str] = []

    if not scene_json_path.is_file():
        return False, {}, [f"scene.json not found: {scene_json_path}"]
    scene = json.loads(scene_json_path.read_text(encoding="utf-8"))

    # 1. Core coordinate & unit checks
    if scene.get("unit") != "meters":
        errors.append(f"Expected unit='meters', got {scene.get('unit')!r}")
    if scene.get("coord_frame") != "enu":
        errors.append(f"Expected coord_frame='enu', got {scene.get('coord_frame')!r}")
    tile_size_m = float(scene.get("tile_size_m", 256.0))
    map_id = str(scene.get("map_id", "unknown_map"))

    # 2. Whitebox GLB integrity
    wb_ok, wb_info, wb_err = _validate_glb_header(whitebox_glb_path)
    if not wb_ok:
        errors.append(wb_err)

    # 3. 5-Collection separation verification
    col_map: Dict[str, List[str]] = {c: [] for c in REQUIRED_COLLECTIONS}
    declared_cols = scene.get("collections", {})
    if isinstance(declared_cols, dict):
        for cname in REQUIRED_COLLECTIONS:
            if cname in declared_cols and isinstance(declared_cols[cname], list):
                col_map[cname] = [str(x) for x in declared_cols[cname]]

    # Populate from instances if collections not explicitly declared
    instances = scene.get("instances", [])
    gn_points: List[Dict[str, Any]] = []
    seen_inst_ids: set[str] = set()
    for idx, inst in enumerate(instances):
        iid = str(inst.get("instance_id", ""))
        if not iid:
            errors.append(f"instances[{idx}] missing stable instance_id")
            continue
        if iid in seen_inst_ids:
            errors.append(f"Duplicate instance_id '{iid}' in scene.json")
        seen_inst_ids.add(iid)

        pos = inst.get("position_enu")
        if not isinstance(pos, list) or len(pos) != 3:
            errors.append(f"Instance '{iid}' invalid position_enu")
            continue
        layer = str(inst.get("layer", "base"))
        if layer == "manual_delta":
            target_col = "Manual_Delta"
        elif layer == "auto_generated":
            target_col = "Auto_Generated"
        else:
            target_col = "Base_ReadOnly"
        if iid not in col_map[target_col]:
            col_map[target_col].append(iid)

        gn_points.append(
            {
                "stable_id": iid,
                "template_id": str(inst.get("template_id", "generic")),
                "collection": target_col,
                "position_enu": [float(pos[0]), float(pos[1]), float(pos[2])],
                "rotation_z_rad": float(inst.get("heading_rad", 0.0)),
                "scale": [float(s) for s in inst.get("scale", [1.0, 1.0, 1.0])],
                "material_variant": int(inst.get("material_variant", 0)),
            }
        )

    if not col_map["Inspection_Cameras"]:
        col_map["Inspection_Cameras"] = [c["name"] for c in INSPECTION_CAMERA_SPECS]
    if not col_map["Proxies"]:
        col_map["Proxies"] = [f"{t.get('chunk_id', 'tile')}_collision" for t in scene.get("tiles", [])]

    export_collections = [c for c in REQUIRED_COLLECTIONS if c not in EXPORT_EXCLUDED_COLLECTIONS]

    # 4. BMesh local repair policy check
    bmesh_ok, bmesh_policy = _validate_bmesh_policy(allow_global_weld=allow_global_weld)
    if not bmesh_ok:
        errors.append("BMesh policy violation: global whole-city welding is strictly forbidden")

    # 5. Cycles baking safety check
    bake_ok, bake_report = validate_bake_safety(
        tile_size_m=tile_size_m,
        texel_size_m=bake_texel_size_m,
        bake_mode=bake_mode,
    )
    if not bake_ok:
        errors.extend(bake_report["errors"])

    # 6. Relative path validation & rewriting
    rewritten_paths: Dict[str, str] = {}
    path_errors: List[str] = []

    def _check_rel(label: str, raw_p: str) -> None:
        if not raw_p:
            return
        ok, norm, err = _normalize_and_check_relative_path(raw_p)
        if not ok:
            path_errors.append(f"{label}: {err}")
        else:
            rewritten_paths[label] = norm

    _check_rel("source_xodr", str(scene.get("source_xodr", "")))
    for i, t in enumerate(scene.get("tiles", [])):
        _check_rel(f"tiles[{i}].glb_path", str(t.get("glb_path", "")))
        _check_rel(f"tiles[{i}].meta_path", str(t.get("meta_path", "")))
    for i, inst in enumerate(instances):
        if inst.get("asset_path"):
            _check_rel(f"instances[{i}].asset_path", str(inst["asset_path"]))

    if path_errors:
        errors.extend(path_errors)

    plan = {
        "schema_version": 1,
        "map_id": map_id,
        "unit": scene.get("unit"),
        "coord_frame": scene.get("coord_frame"),
        "tile_size_m": tile_size_m,
        "whitebox_glb": wb_info,
        "collections": {
            "required": list(REQUIRED_COLLECTIONS),
            "export_included": export_collections,
            "export_excluded": list(EXPORT_EXCLUDED_COLLECTIONS),
            "counts": {k: len(v) for k, v in col_map.items()},
        },
        "bmesh_policy": bmesh_policy,
        "geometry_nodes_payload": {
            "node_type": "GeometryNodeInstanceOnPoints",
            "upstream_conflict_resolved": True,
            "point_count": len(gn_points),
            "sample_points": gn_points[:5],
        },
        "inspection_cameras": list(INSPECTION_CAMERA_SPECS),
        "bake_safety": bake_report,
        "relative_paths": {
            "valid": len(path_errors) == 0,
            "checked_count": len(rewritten_paths),
            "rewritten_paths": rewritten_paths,
        },
        "errors": errors,
    }
    return (len(errors) == 0), plan, errors


def run_dry_run_verification(
    *,
    scene_json: str | Path,
    whitebox_glb: str | Path,
    output_dir: str | Path,
    bake_mode: str = "sparse_hybrid",
    bake_texel_size_m: float = 0.01,
    allow_global_weld: bool = False,
) -> Tuple[bool, Dict[str, Any]]:
    """Run full pure-Python verification without requiring Blender `bpy`."""
    ok, plan, errors = _validate_scene_and_build_plan(
        Path(scene_json).resolve(),
        Path(whitebox_glb).resolve(),
        bake_mode=bake_mode,
        bake_texel_size_m=bake_texel_size_m,
        allow_global_weld=allow_global_weld,
    )
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sidecar_path = None
    if ok:
        target_glb_stub = out_dir / f"{plan.get('map_id', 'map')}_level2.glb"
        sidecar_path = save_primitive_mappings_sidecar(Path(whitebox_glb).resolve(), target_glb_stub)
    report = {
        "status": "ok" if ok else "failed",
        "mode": "dry_run_no_blender",
        "bpy_available": False,
        "primitive_mappings_sidecar": str(sidecar_path) if sidecar_path else None,
        **plan,
    }
    report_path = out_dir / "blender_job_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return ok, report


# ---------------------------------------------------------------------------
# Blender 4.0+ Safe Helpers (invoked only when `bpy` is available)
# ---------------------------------------------------------------------------

def _set_bsdf_input(bsdf: Any, candidates: Sequence[str], value: Any) -> Optional[str]:
    """Safely set a Principled BSDF socket across Blender 3.x and 4.0+ socket renames."""
    for name in candidates:
        sock = bsdf.inputs.get(name)
        if sock is not None:
            sock.default_value = value
            return name
    return None


def _get_bsdf_input(bsdf: Any, candidates: Sequence[str]) -> Any:
    """Safely fetch a Principled BSDF input socket across Blender 3.x and 4.0+."""
    for name in candidates:
        sock = bsdf.inputs.get(name)
        if sock is not None:
            return sock
    return None


def _find_texture_file(tex_dir: Path, stems: Sequence[str]) -> Optional[Path]:
    """Find a PBR texture file matching any stem with common image extensions."""
    for stem in stems:
        for ext in (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".exr"):
            cand = tex_dir / f"{stem}{ext}"
            if cand.is_file():
                return cand
    return None


def _load_image_with_colorspace(bpy: Any, path: Path, colorspace: str) -> Any:
    img = bpy.data.images.load(str(path), check_existing=True)
    try:
        img.colorspace_settings.name = colorspace
    except Exception:
        # Fallback if a specific OCIO config uses a different alias
        if colorspace == "Non-Color":
            for alt in ("Linear", "Raw", "Linear Rec.709"):
                try:
                    img.colorspace_settings.name = alt
                    break
                except Exception:
                    continue
    return img


def _deterministic_seed_offset(map_id: str, map_seed: int, surface_variant: int) -> Tuple[float, float]:
    digest = hashlib.sha256(f"{map_id}:{map_seed}:{surface_variant}:asphalt".encode("utf-8")).digest()
    a = int.from_bytes(digest[0:4], "little") / float(2**32)
    b = int.from_bytes(digest[4:8], "little") / float(2**32)
    return round(a * 100.0, 4), round(b * 100.0, 4)


def _compute_meshes_world_bounds(objs: Sequence[Any]) -> Dict[str, Any]:
    """Compute world-space ENU axis-aligned bounding box across mesh objects."""
    import mathutils  # type: ignore

    mins = [float("inf"), float("inf"), float("inf")]
    maxs = [float("-inf"), float("-inf"), float("-inf")]
    mesh_count = 0
    for obj in objs:
        if obj.type != "MESH" or not obj.data.vertices:
            continue
        mesh_count += 1
        for corner in obj.bound_box:
            wc = obj.matrix_world @ mathutils.Vector(corner)
            for k in range(3):
                mins[k] = min(mins[k], float(wc[k]))
                maxs[k] = max(maxs[k], float(wc[k]))
    if mesh_count == 0:
        return {"mesh_count": 0, "min": [0.0, 0.0, 0.0], "max": [0.0, 0.0, 0.0], "size": [0.0, 0.0, 0.0]}
    return {
        "mesh_count": mesh_count,
        "min": [round(v, 5) for v in mins],
        "max": [round(v, 5) for v in maxs],
        "size": [round(maxs[k] - mins[k], 5) for k in range(3)],
    }


def _configure_asphalt_material(
    bpy: Any,
    mat: Any,
    *,
    asphalt_dir: Optional[Path],
    map_id: str,
    map_seed: int,
    surface_variant: int,
    road_center_y: float,
) -> Dict[str, Any]:
    """Build Blender 4.0 PBR Asphalt Shader Node graph with real CC0 textures + deterministic cracks."""
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (1100, 0)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (800, 0)
    _set_bsdf_input(bsdf, ("Metallic",), 0.0)
    _set_bsdf_input(bsdf, ("Specular IOR Level", "Specular"), 0.38)
    _set_bsdf_input(bsdf, ("Coat Weight", "Clearcoat"), 0.0)
    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-1200, 0)

    # Physical coverage from asset.json (default 4.6 m for Asphalt020L; road_builder UV is 4.0 m/unit)
    cov_x, cov_y = 4.6, 4.6
    loaded_textures: Dict[str, str] = {}
    if asphalt_dir is not None and asphalt_dir.is_dir():
        asset_meta_path = asphalt_dir / "asset.json"
        if asset_meta_path.is_file():
            try:
                ameta = json.loads(asset_meta_path.read_text(encoding="utf-8"))
                pc = ameta.get("scale_placement", {}).get("physical_coverage_m")
                if isinstance(pc, list) and len(pc) == 2:
                    cov_x = max(0.1, float(pc[0]))
                    cov_y = max(0.1, float(pc[1]))
            except Exception:
                pass

    seed_ox, seed_oy = _deterministic_seed_offset(map_id, map_seed, surface_variant)

    # UV mapping scaled from road_builder's 4.0 m/UV unit to real-world physical texture coverage
    uv_map = nt.nodes.new("ShaderNodeMapping")
    uv_map.location = (-950, 250)
    uv_map.inputs["Location"].default_value = (seed_ox * 0.01, seed_oy * 0.01, 0.0)
    uv_map.inputs["Scale"].default_value = (4.0 / cov_x, 4.0 / cov_y, 1.0)
    nt.links.new(tex_coord.outputs["UV"], uv_map.inputs["Vector"])

    # Resolve real CC0 PBR textures when provided
    base_tex_path = _find_texture_file(asphalt_dir, ("BaseColor", "Color", "Albedo")) if asphalt_dir else None
    norm_tex_path = _find_texture_file(asphalt_dir, ("Normal", "NormalGL")) if asphalt_dir else None
    rough_tex_path = _find_texture_file(asphalt_dir, ("Roughness",)) if asphalt_dir else None
    ao_tex_path = _find_texture_file(asphalt_dir, ("AO", "AmbientOcclusion")) if asphalt_dir else None

    # 1. Base Color branch
    if base_tex_path is not None:
        tex_base = nt.nodes.new("ShaderNodeTexImage")
        tex_base.location = (-650, 420)
        tex_base.image = _load_image_with_colorspace(bpy, base_tex_path, "sRGB")
        nt.links.new(uv_map.outputs["Vector"], tex_base.inputs["Vector"])
        base_color_socket = tex_base.outputs["Color"]
        loaded_textures["base_color"] = str(base_tex_path)
    else:
        # Procedural asphalt grain fallback
        grain = nt.nodes.new("ShaderNodeTexNoise")
        grain.location = (-650, 420)
        grain.inputs["Scale"].default_value = 35.0
        grain.inputs["Detail"].default_value = 8.0
        nt.links.new(tex_coord.outputs["Object"], grain.inputs["Vector"])
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.location = (-420, 420)
        ramp.color_ramp.elements[0].position = 0.25
        ramp.color_ramp.elements[0].color = (0.09, 0.095, 0.10, 1.0)
        ramp.color_ramp.elements[1].position = 0.78
        ramp.color_ramp.elements[1].color = (0.18, 0.185, 0.195, 1.0)
        nt.links.new(grain.outputs["Fac"], ramp.inputs["Fac"])
        base_color_socket = ramp.outputs["Color"]

    # Optional AO multiply into Base Color
    if ao_tex_path is not None:
        tex_ao = nt.nodes.new("ShaderNodeTexImage")
        tex_ao.location = (-650, 150)
        tex_ao.image = _load_image_with_colorspace(bpy, ao_tex_path, "Non-Color")
        nt.links.new(uv_map.outputs["Vector"], tex_ao.inputs["Vector"])
        mix_ao = nt.nodes.new("ShaderNodeMix")
        mix_ao.data_type = "RGBA"
        mix_ao.blend_type = "MULTIPLY"
        mix_ao.location = (-320, 360)
        mix_ao.inputs["Factor"].default_value = 0.35
        nt.links.new(base_color_socket, mix_ao.inputs["A"])
        nt.links.new(tex_ao.outputs["Color"], mix_ao.inputs["B"])
        base_color_socket = mix_ao.outputs["Result"]
        loaded_textures["ao"] = str(ao_tex_path)

    # Low-frequency macro weathering / anti-tiling variation in continuous ENU Object space
    obj_offset = nt.nodes.new("ShaderNodeMapping")
    obj_offset.location = (-950, -180)
    obj_offset.inputs["Location"].default_value = (seed_ox, seed_oy, 0.0)
    nt.links.new(tex_coord.outputs["Object"], obj_offset.inputs["Vector"])

    macro_noise = nt.nodes.new("ShaderNodeTexNoise")
    macro_noise.location = (-680, -140)
    macro_noise.inputs["Scale"].default_value = 0.045
    macro_noise.inputs["Detail"].default_value = 4.0
    macro_noise.inputs["Roughness"].default_value = 0.6
    nt.links.new(obj_offset.outputs["Vector"], macro_noise.inputs["Vector"])

    macro_ramp = nt.nodes.new("ShaderNodeValToRGB")
    macro_ramp.location = (-440, -140)
    macro_ramp.color_ramp.elements[0].position = 0.25
    macro_ramp.color_ramp.elements[0].color = (0.78, 0.79, 0.80, 1.0)
    macro_ramp.color_ramp.elements[1].position = 0.78
    macro_ramp.color_ramp.elements[1].color = (1.08, 1.08, 1.06, 1.0)
    nt.links.new(macro_noise.outputs["Fac"], macro_ramp.inputs["Fac"])

    mix_macro = nt.nodes.new("ShaderNodeMix")
    mix_macro.data_type = "RGBA"
    mix_macro.blend_type = "MULTIPLY"
    mix_macro.location = (-100, 340)
    mix_macro.inputs["Factor"].default_value = 0.45
    nt.links.new(base_color_socket, mix_macro.inputs["A"])
    nt.links.new(macro_ramp.outputs["Color"], mix_macro.inputs["B"])

    # Deterministic continuous ENU cracks:
    # (a) Organic Voronoi edge cracks gated by BOTH s-age ramp AND localized 2D wear patch mask
    #     (per docs/ai-agent-blender-map-pipeline.md: never cover the whole road in a uniform Voronoi grid!)
    warp_noise = nt.nodes.new("ShaderNodeTexNoise")
    warp_noise.location = (-820, -360)
    warp_noise.inputs["Scale"].default_value = 1.6
    warp_noise.inputs["Detail"].default_value = 5.0
    nt.links.new(obj_offset.outputs["Vector"], warp_noise.inputs["Vector"])

    warp_mix = nt.nodes.new("ShaderNodeMix")
    warp_mix.data_type = "VECTOR"
    warp_mix.location = (-740, -380)
    warp_mix.inputs["Factor"].default_value = 0.22
    nt.links.new(obj_offset.outputs["Vector"], warp_mix.inputs["A"])
    nt.links.new(warp_noise.outputs["Color"], warp_mix.inputs["B"])

    crack_vor = nt.nodes.new("ShaderNodeTexVoronoi")
    crack_vor.location = (-600, -400)
    crack_vor.feature = "DISTANCE_TO_EDGE"
    crack_vor.inputs["Scale"].default_value = 0.55
    nt.links.new(warp_mix.outputs["Result"], crack_vor.inputs["Vector"])

    crack_edge = nt.nodes.new("ShaderNodeValToRGB")
    crack_edge.location = (-400, -400)
    crack_edge.color_ramp.elements[0].position = 0.0
    crack_edge.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)
    crack_edge.color_ramp.elements[1].position = 0.014
    crack_edge.color_ramp.elements[1].color = (0.0, 0.0, 0.0, 1.0)
    nt.links.new(crack_vor.outputs["Distance"], crack_edge.inputs["Fac"])

    # Localized 2D aging patch mask so cracks only appear in sporadic worn pockets (~15% area)
    wear_patch_noise = nt.nodes.new("ShaderNodeTexNoise")
    wear_patch_noise.location = (-680, -640)
    wear_patch_noise.inputs["Scale"].default_value = 0.09
    wear_patch_noise.inputs["Detail"].default_value = 3.0
    nt.links.new(obj_offset.outputs["Vector"], wear_patch_noise.inputs["Vector"])

    wear_patch_mask = nt.nodes.new("ShaderNodeMapRange")
    wear_patch_mask.location = (-440, -640)
    wear_patch_mask.clamp = True
    wear_patch_mask.inputs["From Min"].default_value = 0.62
    wear_patch_mask.inputs["From Max"].default_value = 0.72
    wear_patch_mask.inputs["To Min"].default_value = 0.0
    wear_patch_mask.inputs["To Max"].default_value = 0.85
    nt.links.new(wear_patch_noise.outputs["Fac"], wear_patch_mask.inputs["Value"])

    # Gate procedural cracks to s >= 120 m (new 0-100m stays clean) using ENU X coordinate
    sep_xyz = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_xyz.location = (-950, -540)
    nt.links.new(tex_coord.outputs["Object"], sep_xyz.inputs["Vector"])

    age_mask = nt.nodes.new("ShaderNodeMapRange")
    age_mask.location = (-680, -520)
    age_mask.clamp = True
    age_mask.inputs["From Min"].default_value = 120.0
    age_mask.inputs["From Max"].default_value = 300.0
    age_mask.inputs["To Min"].default_value = 0.0
    age_mask.inputs["To Max"].default_value = 1.0
    nt.links.new(sep_xyz.outputs["X"], age_mask.inputs["Value"])

    combined_age_mask = nt.nodes.new("ShaderNodeMath")
    combined_age_mask.operation = "MULTIPLY"
    combined_age_mask.location = (-260, -580)
    nt.links.new(age_mask.outputs["Result"], combined_age_mask.inputs[0])
    nt.links.new(wear_patch_mask.outputs["Result"], combined_age_mask.inputs[1])

    # (b) Explicit deterministic cross-256m seam benchmark crack (x in [255.4, 257.1], y near center_y - 1.75)
    dx_256 = nt.nodes.new("ShaderNodeMath")
    dx_256.operation = "SUBTRACT"
    dx_256.location = (-680, -780)
    dx_256.inputs[1].default_value = 256.25
    nt.links.new(sep_xyz.outputs["X"], dx_256.inputs[0])

    abs_dx = nt.nodes.new("ShaderNodeMath")
    abs_dx.operation = "ABSOLUTE"
    abs_dx.location = (-500, -780)
    nt.links.new(dx_256.outputs["Value"], abs_dx.inputs[0])

    x_band = nt.nodes.new("ShaderNodeMapRange")
    x_band.location = (-320, -780)
    x_band.clamp = True
    x_band.inputs["From Min"].default_value = 0.70
    x_band.inputs["From Max"].default_value = 0.90
    x_band.inputs["To Min"].default_value = 1.0
    x_band.inputs["To Max"].default_value = 0.0
    nt.links.new(abs_dx.outputs["Value"], x_band.inputs["Value"])

    dy_lane = nt.nodes.new("ShaderNodeMath")
    dy_lane.operation = "SUBTRACT"
    dy_lane.location = (-680, -960)
    dy_lane.inputs[1].default_value = road_center_y - 1.75
    nt.links.new(sep_xyz.outputs["Y"], dy_lane.inputs[0])

    abs_dy = nt.nodes.new("ShaderNodeMath")
    abs_dy.operation = "ABSOLUTE"
    abs_dy.location = (-500, -960)
    nt.links.new(dy_lane.outputs["Value"], abs_dy.inputs[0])

    y_band = nt.nodes.new("ShaderNodeMapRange")
    y_band.location = (-320, -960)
    y_band.clamp = True
    y_band.inputs["From Min"].default_value = 0.015
    y_band.inputs["From Max"].default_value = 0.055
    y_band.inputs["To Min"].default_value = 1.0
    y_band.inputs["To Max"].default_value = 0.0
    nt.links.new(abs_dy.outputs["Value"], y_band.inputs["Value"])

    seam_crack = nt.nodes.new("ShaderNodeMath")
    seam_crack.operation = "MULTIPLY"
    seam_crack.location = (-120, -860)
    nt.links.new(x_band.outputs["Result"], seam_crack.inputs[0])
    nt.links.new(y_band.outputs["Result"], seam_crack.inputs[1])

    gated_vor_crack = nt.nodes.new("ShaderNodeMath")
    gated_vor_crack.operation = "MULTIPLY"
    gated_vor_crack.location = (-80, -520)
    nt.links.new(crack_edge.outputs["Color"], gated_vor_crack.inputs[0])
    nt.links.new(combined_age_mask.outputs["Value"], gated_vor_crack.inputs[1])

    total_crack = nt.nodes.new("ShaderNodeMath")
    total_crack.operation = "MAXIMUM"
    total_crack.use_clamp = True
    total_crack.location = (120, -520)
    nt.links.new(gated_vor_crack.outputs["Value"], total_crack.inputs[0])
    nt.links.new(seam_crack.outputs["Value"], total_crack.inputs[1])

    # Darken asphalt along deterministic cracks
    mix_crack = nt.nodes.new("ShaderNodeMix")
    mix_crack.data_type = "RGBA"
    mix_crack.blend_type = "MIX"
    mix_crack.location = (380, 320)
    mix_crack.inputs["B"].default_value = (0.025, 0.025, 0.028, 1.0)
    nt.links.new(total_crack.outputs["Value"], mix_crack.inputs["Factor"])
    nt.links.new(mix_macro.outputs["Result"], mix_crack.inputs["A"])
    nt.links.new(mix_crack.outputs["Result"], bsdf.inputs["Base Color"])

    # 2. Roughness branch
    if rough_tex_path is not None:
        tex_rough = nt.nodes.new("ShaderNodeTexImage")
        tex_rough.location = (-650, -10)
        tex_rough.image = _load_image_with_colorspace(bpy, rough_tex_path, "Non-Color")
        nt.links.new(uv_map.outputs["Vector"], tex_rough.inputs["Vector"])
        rough_in_sock = tex_rough.outputs["Color"]
        loaded_textures["roughness"] = str(rough_tex_path)
    else:
        rough_val = nt.nodes.new("ShaderNodeValue")
        rough_val.location = (-440, -10)
        rough_val.outputs["Value"].default_value = 0.84
        rough_in_sock = rough_val.outputs["Value"]

    # Slightly increase roughness in cracks
    rough_mix = nt.nodes.new("ShaderNodeMix")
    rough_mix.data_type = "FLOAT"
    rough_mix.location = (380, 60)
    rough_mix.inputs["B"].default_value = 0.96
    nt.links.new(total_crack.outputs["Value"], rough_mix.inputs["Factor"])
    nt.links.new(rough_in_sock, rough_mix.inputs["A"])
    nt.links.new(rough_mix.outputs["Result"], bsdf.inputs["Roughness"])

    # 3. Normal + Crack Bump branch
    normal_out_sock = None
    if norm_tex_path is not None:
        tex_norm = nt.nodes.new("ShaderNodeTexImage")
        tex_norm.location = (-650, -240)
        tex_norm.image = _load_image_with_colorspace(bpy, norm_tex_path, "Non-Color")
        nt.links.new(uv_map.outputs["Vector"], tex_norm.inputs["Vector"])

        norm_map = nt.nodes.new("ShaderNodeNormalMap")
        norm_map.location = (120, -240)
        norm_map.space = "TANGENT"
        norm_map.inputs["Strength"].default_value = 0.85
        nt.links.new(tex_norm.outputs["Color"], norm_map.inputs["Color"])
        normal_out_sock = norm_map.outputs["Normal"]
        loaded_textures["normal"] = str(norm_tex_path)

    crack_bump = nt.nodes.new("ShaderNodeBump")
    crack_bump.location = (480, -240)
    crack_bump.invert = True
    crack_bump.inputs["Strength"].default_value = 0.45
    crack_bump.inputs["Distance"].default_value = 0.012
    nt.links.new(total_crack.outputs["Value"], crack_bump.inputs["Height"])
    if normal_out_sock is not None:
        nt.links.new(normal_out_sock, crack_bump.inputs["Normal"])
    nt.links.new(crack_bump.outputs["Normal"], bsdf.inputs["Normal"])

    return {
        "material": mat.name,
        "physical_coverage_m": [cov_x, cov_y],
        "loaded_textures": loaded_textures,
        "has_cc0_pbr": len(loaded_textures) >= 3,
        "deterministic_seam_crack_256m": True,
    }


def _configure_marking_material(
    mat: Any,
    *,
    base_rgba: Tuple[float, float, float, float],
    seed_offset: Tuple[float, float],
) -> None:
    """Procedural weathered road paint material (white/yellow lane markings)."""
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (600, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (300, 0)
    _set_bsdf_input(bsdf, ("Metallic",), 0.0)
    _set_bsdf_input(bsdf, ("Specular IOR Level", "Specular"), 0.42)
    _set_bsdf_input(bsdf, ("Coat Weight", "Clearcoat"), 0.0)
    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-600, 0)
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.location = (-400, 0)
    mapping.inputs["Location"].default_value = (seed_offset[0], seed_offset[1], 0.0)
    nt.links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])

    wear = nt.nodes.new("ShaderNodeTexNoise")
    wear.location = (-180, 120)
    wear.inputs["Scale"].default_value = 3.5
    wear.inputs["Detail"].default_value = 6.0
    nt.links.new(mapping.outputs["Vector"], wear.inputs["Vector"])

    # Slight paint darkening in worn patches without obscuring marking legibility
    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    mix_col.location = (60, 140)
    mix_col.inputs["A"].default_value = base_rgba
    mix_col.inputs["B"].default_value = (
        base_rgba[0] * 0.72,
        base_rgba[1] * 0.72,
        base_rgba[2] * 0.70,
        1.0,
    )
    wear_fac = nt.nodes.new("ShaderNodeMapRange")
    wear_fac.location = (-10, -40)
    wear_fac.clamp = True
    wear_fac.inputs["From Min"].default_value = 0.52
    wear_fac.inputs["From Max"].default_value = 0.85
    wear_fac.inputs["To Min"].default_value = 0.0
    wear_fac.inputs["To Max"].default_value = 0.30
    nt.links.new(wear.outputs["Fac"], wear_fac.inputs["Value"])
    nt.links.new(wear_fac.outputs["Result"], mix_col.inputs["Factor"])
    nt.links.new(mix_col.outputs["Result"], bsdf.inputs["Base Color"])

    rough_rng = nt.nodes.new("ShaderNodeMapRange")
    rough_rng.location = (60, -140)
    rough_rng.clamp = True
    rough_rng.inputs["From Min"].default_value = 0.2
    rough_rng.inputs["From Max"].default_value = 0.8
    rough_rng.inputs["To Min"].default_value = 0.42
    rough_rng.inputs["To Max"].default_value = 0.65
    nt.links.new(wear.outputs["Fac"], rough_rng.inputs["Value"])
    nt.links.new(rough_rng.outputs["Result"], bsdf.inputs["Roughness"])


def _configure_concrete_material(
    mat: Any,
    *,
    base_rgb: Tuple[float, float, float],
    roughness: float = 0.85,
    joint_spacing_m: float = 2.0,
) -> None:
    """Procedural concrete sidewalk / curb PBR shader with realistic expansion joints."""
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (650, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (350, 0)
    _set_bsdf_input(bsdf, ("Metallic",), 0.0)
    _set_bsdf_input(bsdf, ("Roughness",), roughness)
    _set_bsdf_input(bsdf, ("Specular IOR Level", "Specular"), 0.35)
    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-600, 0)

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.location = (-320, 140)
    noise.inputs["Scale"].default_value = 12.0
    noise.inputs["Detail"].default_value = 7.0
    nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])

    # Expansion joints along X
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-360, -160)
    nt.links.new(tex_coord.outputs["Object"], sep.inputs["Vector"])

    mod = nt.nodes.new("ShaderNodeMath")
    mod.operation = "MODULO"
    mod.location = (-160, -160)
    mod.inputs[1].default_value = joint_spacing_m
    nt.links.new(sep.outputs["X"], mod.inputs[0])

    joint = nt.nodes.new("ShaderNodeMapRange")
    joint.location = (20, -160)
    joint.clamp = True
    joint.inputs["From Min"].default_value = 0.0
    joint.inputs["From Max"].default_value = 0.035
    joint.inputs["To Min"].default_value = 0.65
    joint.inputs["To Max"].default_value = 1.0
    nt.links.new(mod.outputs["Value"], joint.inputs["Value"])

    col_ramp = nt.nodes.new("ShaderNodeValToRGB")
    col_ramp.location = (-60, 140)
    col_ramp.color_ramp.elements[0].position = 0.25
    col_ramp.color_ramp.elements[0].color = (base_rgb[0] * 0.82, base_rgb[1] * 0.82, base_rgb[2] * 0.82, 1.0)
    col_ramp.color_ramp.elements[1].position = 0.78
    col_ramp.color_ramp.elements[1].color = (min(1.0, base_rgb[0] * 1.1), min(1.0, base_rgb[1] * 1.1), min(1.0, base_rgb[2] * 1.08), 1.0)
    nt.links.new(noise.outputs["Fac"], col_ramp.inputs["Fac"])

    mix_joint = nt.nodes.new("ShaderNodeMix")
    mix_joint.data_type = "RGBA"
    mix_joint.blend_type = "MULTIPLY"
    mix_joint.location = (160, 120)
    mix_joint.inputs["Factor"].default_value = 1.0
    nt.links.new(col_ramp.outputs["Color"], mix_joint.inputs["A"])
    nt.links.new(joint.outputs["Result"], mix_joint.inputs["B"])
    nt.links.new(mix_joint.outputs["Result"], bsdf.inputs["Base Color"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (160, -140)
    bump.inputs["Strength"].default_value = 0.15
    bump.inputs["Distance"].default_value = 0.005
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])


def _make_simple_pbr_material(
    bpy: Any,
    name: str,
    rgba: Tuple[float, float, float, float],
    *,
    metallic: float = 0.0,
    roughness: float = 0.7,
) -> Any:
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is None:
        nt.nodes.clear()
        out_n = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])
    _set_bsdf_input(bsdf, ("Base Color",), rgba)
    _set_bsdf_input(bsdf, ("Metallic",), metallic)
    _set_bsdf_input(bsdf, ("Roughness",), roughness)
    _set_bsdf_input(bsdf, ("Specular IOR Level", "Specular"), 0.4)
    return mat


def _setup_world_hdri(bpy: Any, scene: Any, hdri_path: Optional[Path]) -> Dict[str, Any]:
    """Configure real HDRI sky world lighting (or Nishita sky fallback)."""
    world = bpy.data.worlds.new("GS_Sky_World")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out_w = nt.nodes.new("ShaderNodeOutputWorld")
    out_w.location = (400, 0)
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.location = (160, 0)
    nt.links.new(bg.outputs["Background"], out_w.inputs["Surface"])

    if hdri_path is not None and hdri_path.is_file():
        tc = nt.nodes.new("ShaderNodeTexCoord")
        tc.location = (-600, 0)
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.location = (-400, 0)
        mp.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(35.0))
        env = nt.nodes.new("ShaderNodeTexEnvironment")
        env.location = (-140, 0)
        env.image = _load_image_with_colorspace(bpy, hdri_path, "Linear")
        bg.inputs["Strength"].default_value = 1.0
        nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
        nt.links.new(env.outputs["Color"], bg.inputs["Color"])
        return {"mode": "hdri", "hdri_path": str(hdri_path), "strength": 1.0}

    # Physical daylight sky fallback
    try:
        sky = nt.nodes.new("ShaderNodeTexSky")
        sky.location = (-140, 0)
        sky.sky_type = "NISHITA"
        sky.sun_elevation = math.radians(38.0)
        sky.sun_rotation = math.radians(125.0)
        bg.inputs["Strength"].default_value = 0.65
        nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
        return {"mode": "nishita_sky", "hdri_path": None, "strength": 0.65}
    except Exception:
        bg.inputs["Color"].default_value = (0.45, 0.62, 0.88, 1.0)
        bg.inputs["Strength"].default_value = 1.2
        return {"mode": "constant_daylight", "hdri_path": None, "strength": 1.2}


def _create_box_object(
    bpy: Any,
    bmesh: Any,
    name: str,
    center: Tuple[float, float, float],
    size: Tuple[float, float, float],
    col: Any,
    mat: Optional[Any] = None,
) -> Any:
    import mathutils  # type: ignore

    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    scale_mat = mathutils.Matrix.Diagonal((size[0], size[1], size[2], 1.0))
    bmesh.ops.transform(bm, matrix=scale_mat, verts=bm.verts)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    if mat is not None:
        mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = center
    col.objects.link(obj)
    return obj


def _create_cylinder_object(
    bpy: Any,
    bmesh: Any,
    name: str,
    center: Tuple[float, float, float],
    radius: float,
    depth: float,
    col: Any,
    mat: Optional[Any] = None,
    segments: int = 12,
) -> Any:
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segments,
        radius1=radius,
        radius2=radius,
        depth=depth,
    )
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    if mat is not None:
        mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = center
    col.objects.link(obj)
    return obj


def _add_curbs_and_roadside_props(
    bpy: Any,
    bmesh: Any,
    col_auto: Any,
    road_bounds: Dict[str, Any],
) -> Dict[str, Any]:
    """Add deterministic roadside verge ground, curb edging, manhole covers, and lamp/bollard props."""
    mn = road_bounds["min"]
    mx = road_bounds["max"]
    x_min, y_min = float(mn[0]), float(mn[1])
    x_max, y_max = float(mx[0]), float(mx[1])
    x_len = max(10.0, x_max - x_min)
    x_mid = 0.5 * (x_min + x_max)
    y_mid = 0.5 * (y_min + y_max)

    mat_verge = _make_simple_pbr_material(bpy, "mat_roadside_verge", (0.16, 0.23, 0.12, 1.0), roughness=0.92)
    mat_curb_cap = _make_simple_pbr_material(bpy, "mat_curb_cap_auto", (0.52, 0.52, 0.50, 1.0), roughness=0.78)
    mat_pole = _make_simple_pbr_material(bpy, "mat_lamp_pole_steel", (0.28, 0.30, 0.33, 1.0), metallic=0.75, roughness=0.38)
    mat_luminaire = _make_simple_pbr_material(bpy, "mat_lamp_luminaire", (0.85, 0.86, 0.88, 1.0), metallic=0.2, roughness=0.25)
    mat_manhole = _make_simple_pbr_material(bpy, "mat_manhole_cast_iron", (0.12, 0.12, 0.13, 1.0), metallic=0.65, roughness=0.58)
    mat_bollard = _make_simple_pbr_material(bpy, "mat_roadside_bollard", (0.78, 0.78, 0.76, 1.0), roughness=0.6)

    created = 0

    # 1. Flanking ground verge planes outside sidewalks (no overlap with driving lanes)
    verge_w = 24.0
    _create_box_object(
        bpy,
        bmesh,
        "Auto_Verge_South",
        (x_mid, y_min - 0.5 * verge_w - 0.05, -0.05),
        (x_len + 40.0, verge_w, 0.10),
        col_auto,
        mat_verge,
    )
    _create_box_object(
        bpy,
        bmesh,
        "Auto_Verge_North",
        (x_mid, y_max + 0.5 * verge_w + 0.05, -0.05),
        (x_len + 40.0, verge_w, 0.10),
        col_auto,
        mat_verge,
    )
    created += 2

    # 2. Outer sidewalk curb stone edging strips along both sides
    for side_label, y_edge in (("South", y_min + 0.08), ("North", y_max - 0.08)):
        _create_box_object(
            bpy,
            bmesh,
            f"Auto_OuterCurb_{side_label}",
            (x_mid, y_edge, 0.16),
            (x_len, 0.16, 0.06),
            col_auto,
            mat_curb_cap,
        )
        created += 1

    # 3. Periodic roadside streetlamps + bollards along outer sidewalks (outside drivable road!)
    lamp_spacing = 50.0
    x_cursor = x_min + 25.0
    lamp_idx = 0
    while x_cursor < x_max - 15.0:
        for side_sign, side_label, y_pos in ((-1.0, "S", y_min + 0.45), (1.0, "N", y_max - 0.45)):
            # Vertical pole (6.0 m tall seated on 0.15 m sidewalk)
            _create_cylinder_object(
                bpy,
                bmesh,
                f"Auto_LampPole_{side_label}_{lamp_idx:02d}",
                (x_cursor, y_pos, 0.15 + 3.0),
                radius=0.09,
                depth=6.0,
                col=col_auto,
                mat=mat_pole,
                segments=10,
            )
            # Horizontal cantilever arm extending slightly toward road edge
            _create_box_object(
                bpy,
                bmesh,
                f"Auto_LampArm_{side_label}_{lamp_idx:02d}",
                (x_cursor, y_pos - side_sign * 0.75, 0.15 + 5.9),
                (0.12, 1.5, 0.10),
                col_auto,
                mat_luminaire,
            )
            # Roadside safety bollard midway between lamps
            if x_cursor + 25.0 < x_max - 10.0:
                _create_cylinder_object(
                    bpy,
                    bmesh,
                    f"Auto_Bollard_{side_label}_{lamp_idx:02d}",
                    (x_cursor + 25.0, y_pos, 0.15 + 0.42),
                    radius=0.075,
                    depth=0.84,
                    col=col_auto,
                    mat=mat_bollard,
                    segments=10,
                )
                created += 1
            created += 2
        lamp_idx += 1
        x_cursor += lamp_spacing

    # 4. Flush cast-iron manhole covers (visual surface detail at z=0.0025 m, clear of lane markings)
    manhole_xs = [85.0, 195.0, 252.0, 340.0, 470.0]
    for idx, mx_pos in enumerate(manhole_xs):
        if x_min + 10.0 < mx_pos < x_max - 10.0:
            _create_cylinder_object(
                bpy,
                bmesh,
                f"Auto_Manhole_{idx:02d}",
                (mx_pos, y_mid - 5.2, 0.0025),
                radius=0.35,
                depth=0.005,
                col=col_auto,
                mat=mat_manhole,
                segments=16,
            )
            created += 1

    return {"auto_prop_objects": created, "lamp_pairs": lamp_idx}


def _aim_object_at(obj: Any, target: Tuple[float, float, float]) -> None:
    import mathutils  # type: ignore

    direction = mathutils.Vector(target) - obj.location
    if direction.length < 1e-6:
        return
    rot_quat = direction.to_track_quat("-Z", "Y")
    obj.rotation_euler = rot_quat.to_euler()


def _verify_glb_roundtrip(
    bpy: Any,
    glb_path: Path,
    ref_bounds: Dict[str, Any],
) -> Dict[str, Any]:
    """Import exported GLB into a clean isolated Blender scene and measure axis/scale round-trip error."""
    orig_scene = bpy.context.scene
    pre_objs = set(bpy.data.objects)
    pre_meshes = set(bpy.data.meshes)
    pre_mats = set(bpy.data.materials)
    pre_cams = set(bpy.data.cameras)
    pre_imgs = set(bpy.data.images)

    rt_scene = bpy.data.scenes.new("GS_RoundTrip_Verify")
    rt_scene.unit_settings.system = "METRIC"
    rt_scene.unit_settings.scale_length = 1.0
    bpy.context.window.scene = rt_scene

    try:
        bpy.ops.import_scene.gltf(filepath=str(glb_path))
        new_objs = [o for o in bpy.data.objects if o not in pre_objs]
        rt_meshes = [o for o in new_objs if o.type == "MESH"]
        rt_cameras = [o for o in new_objs if o.type == "CAMERA"]
        rt_bounds = _compute_meshes_world_bounds(rt_meshes)

        # Find the Base_ReadOnly road mesh (matched by name prefix or largest X span)
        road_rt = [o for o in rt_meshes if "Whitebox" in o.name or "Road_" in o.name]
        road_rt_bounds = _compute_meshes_world_bounds(road_rt if road_rt else rt_meshes)

        axis_diffs = [
            abs(road_rt_bounds["min"][k] - ref_bounds["min"][k])
            for k in range(3)
        ] + [
            abs(road_rt_bounds["max"][k] - ref_bounds["max"][k])
            for k in range(3)
        ]
        max_axis_err = max(axis_diffs) if axis_diffs else 0.0

        scale_errs = []
        for k in range(3):
            ref_s = float(ref_bounds["size"][k])
            rt_s = float(road_rt_bounds["size"][k])
            if ref_s > 1e-3:
                scale_errs.append(abs((rt_s / ref_s) - 1.0))
        max_scale_err = max(scale_errs) if scale_errs else 0.0

        result = {
            "passed": (max_axis_err <= 0.01 and max_scale_err <= 1e-3 and len(rt_cameras) == 0 and len(rt_meshes) > 0),
            "imported_object_count": len(new_objs),
            "imported_mesh_count": len(rt_meshes),
            "cameras_leaked": len(rt_cameras),
            "reference_road_bounds_enu": ref_bounds,
            "roundtrip_road_bounds_enu": road_rt_bounds,
            "roundtrip_all_bounds_enu": rt_bounds,
            "max_axis_bound_error_m": round(max_axis_err, 6),
            "max_scale_error": round(max_scale_err, 6),
        }
    finally:
        # Clean up temporary round-trip scene and imported data blocks
        bpy.context.window.scene = orig_scene
        for o in list(bpy.data.objects):
            if o not in pre_objs:
                bpy.data.objects.remove(o, do_unlink=True)
        for m in list(bpy.data.meshes):
            if m not in pre_meshes:
                bpy.data.meshes.remove(m, do_unlink=True)
        for c in list(bpy.data.cameras):
            if c not in pre_cams:
                bpy.data.cameras.remove(c, do_unlink=True)
        for mat in list(bpy.data.materials):
            if mat not in pre_mats:
                bpy.data.materials.remove(mat, do_unlink=True)
        for img in list(bpy.data.images):
            if img not in pre_imgs:
                bpy.data.images.remove(img, do_unlink=True)
        bpy.data.scenes.remove(rt_scene)

    return result


def _render_cycles_inspection_and_video(
    bpy: Any,
    scene: Any,
    *,
    cam_front: Any,
    cam_topdown: Any,
    road_bounds: Dict[str, Any],
    render_dir: Path,
    render_frames: int,
    render_res: Tuple[int, int],
    cycles_samples: int,
    output_video: Optional[Path],
    video_fps: int,
) -> Dict[str, Any]:
    """Render headless Cycles CPU driving-view trajectory + 256m top-down seam crop + optional ffmpeg mp4."""
    render_dir.mkdir(parents=True, exist_ok=True)
    w, h = render_res

    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = max(1, int(cycles_samples))
    if hasattr(scene.cycles, "use_adaptive_sampling"):
        scene.cycles.use_adaptive_sampling = True
    if hasattr(scene.cycles, "use_denoising"):
        scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 2
    scene.cycles.transparent_max_bounces = 2

    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    try:
        scene.view_settings.view_transform = "AgX"
    except Exception:
        try:
            scene.view_settings.view_transform = "Filmic"
        except Exception:
            pass
    scene.view_settings.exposure = 0.0

    mn = road_bounds["min"]
    mx = road_bounds["max"]
    x_min, x_max = float(mn[0]), float(mx[0])
    y_center = 0.5 * (float(mn[1]) + float(mx[1]))
    lane_y = y_center - 1.75  # Right-hand driving lane # -1 centerline

    x_start = min(x_min + 25.0, x_max - 20.0)
    x_end = max(x_start + 10.0, x_max - 80.0)

    driving_frames: List[str] = []
    scene.camera = cam_front
    for idx in range(render_frames):
        frac = 0.0 if render_frames == 1 else (idx / float(render_frames - 1))
        x_pos = x_start + frac * (x_end - x_start)
        cam_front.location = (x_pos, lane_y, 1.55)
        _aim_object_at(cam_front, (x_pos + 32.0, lane_y, 0.55))

        frame_path = render_dir / f"driving_{idx + 1:04d}.png"
        scene.render.filepath = str(frame_path)
        bpy.ops.render.render(write_still=True)
        driving_frames.append(str(frame_path))

    # Top-down 256 m seam inspection crop
    seam_x = 256.0 if (x_min <= 256.0 <= x_max) else 0.5 * (x_min + x_max)
    cam_topdown.location = (seam_x, y_center, 30.0)
    cam_topdown.rotation_euler = (0.0, 0.0, 0.0)
    scene.camera = cam_topdown
    seam_path = render_dir / "topdown_seam_256m.png"
    scene.render.filepath = str(seam_path)
    bpy.ops.render.render(write_still=True)

    # Restore front camera
    scene.camera = cam_front

    video_info: Optional[Dict[str, Any]] = None
    if output_video is not None and driving_frames:
        output_video.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg_bin = shutil.which("ffmpeg") or "/usr/bin/ffmpeg"
        cmd = [
            ffmpeg_bin,
            "-y",
            "-framerate",
            str(max(1, int(video_fps))),
            "-i",
            str(render_dir / "driving_%04d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output_video),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"ffmpeg encoding failed (rc={proc.returncode}): {' '.join(cmd)}\nSTDERR:\n{proc.stderr}"
            )
        video_info = {
            "path": str(output_video),
            "size_bytes": output_video.stat().st_size if output_video.is_file() else 0,
            "fps": max(1, int(video_fps)),
            "frame_count": len(driving_frames),
        }

    return {
        "engine": "CYCLES",
        "device": "CPU",
        "resolution": [w, h],
        "samples": max(1, int(cycles_samples)),
        "driving_frames": driving_frames,
        "topdown_seam_256m": str(seam_path),
        "video": video_info,
    }


def _run_blender_production(
    *,
    scene_json: Path,
    whitebox_glb: Path,
    output_dir: Path,
    bake_mode: str = "sparse_hybrid",
    bake_texel_size_m: float = 0.01,
    allow_global_weld: bool = False,
    asphalt_dir: Optional[Path] = None,
    hdri_path: Optional[Path] = None,
    output_blend: Optional[Path] = None,
    output_glb: Optional[Path] = None,
    render_frames: int = 0,
    render_dir: Optional[Path] = None,
    render_res: Tuple[int, int] = (640, 360),
    cycles_samples: int = 12,
    output_video: Optional[Path] = None,
    video_fps: int = 4,
    map_seed: int = 42,
    surface_variant: int = 0,
) -> Tuple[bool, Dict[str, Any]]:
    """Execute full Level 2 / M3 production inside real headless Blender 4.0+ (`bpy` + `bmesh`)."""
    _ensure_blender_system_python_paths()

    import bpy  # type: ignore
    import bmesh  # type: ignore
    import mathutils  # type: ignore

    ok, plan, errors = _validate_scene_and_build_plan(
        scene_json,
        whitebox_glb,
        bake_mode=bake_mode,
        bake_texel_size_m=bake_texel_size_m,
        allow_global_weld=allow_global_weld,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    if not ok:
        report = {"status": "failed", "mode": "bpy", "bpy_available": True, **plan}
        (output_dir / "blender_job_report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        return False, report

    # 1. Clean factory scene, disable external auto-run scripts, enforce METRIC meters
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.use_scripts_auto_execute = False
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    if hasattr(scene.unit_settings, "length_unit"):
        scene.unit_settings.length_unit = "METERS"

    # 2. Enforce exact 5-collection hierarchy
    cols: Dict[str, Any] = {}
    for cname in REQUIRED_COLLECTIONS:
        col = bpy.data.collections.new(cname)
        scene.collection.children.link(col)
        cols[cname] = col

    # 3. Import whitebox GLB into Base_ReadOnly & enforce ENU Z-up frame
    bpy.ops.import_scene.gltf(filepath=str(whitebox_glb))
    imported_objs = list(bpy.context.selected_objects)
    if not imported_objs:
        imported_objs = [o for o in bpy.data.objects]

    wb_coord_frame = str(plan["whitebox_glb"].get("asset_extras", {}).get("coord_frame", "")).lower()
    rot_enu_fix = mathutils.Matrix.Rotation(-math.pi / 2.0, 4, "X")
    coord_fix_applied = False

    for obj in imported_objs:
        for old_col in list(obj.users_collection):
            old_col.objects.unlink(obj)
        cols["Base_ReadOnly"].objects.link(obj)
        obj["gs_read_only"] = True
        if wb_coord_frame == "enu":
            # map_converter WriteGlb stores raw ENU Z-up coordinates; Blender's glTF importer
            # applies Y-up -> Z-up (+90 deg X), so undo that single rotation once into true ENU Z-up.
            if obj.type == "MESH":
                obj.data.transform(rot_enu_fix)
                obj.data.update()
                coord_fix_applied = True
            else:
                obj.matrix_world = rot_enu_fix @ obj.matrix_world

    bpy.context.view_layer.update()

    # 4. Local-only BMesh verification & non-destructive degenerate face check (NO whole-city weld!)
    repaired_meshes = 0
    meshes_checked = 0
    total_faces = 0
    degenerate_normals = 0
    scale_ok = True
    for obj in imported_objs:
        if obj.type != "MESH":
            continue
        meshes_checked += 1
        if any(abs(float(s) - 1.0) > 1e-4 for s in obj.scale):
            scale_ok = False
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.normal_update()
        # Only remove truly degenerate zero-area slivers without merging across road/layer boundaries
        degen = [f for f in bm.faces if f.calc_area() < 1e-10]
        if degen:
            bmesh.ops.delete(bm, geom=degen, context="FACES")
            bm.normal_update()
            bm.to_mesh(obj.data)
            obj.data.update()
            repaired_meshes += 1
        total_faces += len(bm.faces)
        degenerate_normals += sum(1 for f in bm.faces if f.normal.length < 0.5)
        bm.free()

    road_bounds = _compute_meshes_world_bounds(imported_objs)
    road_center_y = 0.5 * (float(road_bounds["min"][1]) + float(road_bounds["max"][1]))

    bmesh_verification = {
        "meshes_checked": meshes_checked,
        "repaired_meshes": repaired_meshes,
        "total_faces": total_faces,
        "degenerate_normals": degenerate_normals,
        "scale_ok": scale_ok,
        "coord_frame_enu_fixed": coord_fix_applied,
        "bounds_enu": road_bounds,
    }

    # 5. Apply real CC0 PBR Asphalt020L + procedural lane markings & concrete materials
    seed_off = _deterministic_seed_offset(plan["map_id"], map_seed, surface_variant)
    asphalt_info: Dict[str, Any] = {}
    for mat in bpy.data.materials:
        mname = mat.name.lower()
        if "asphalt" in mname:
            asphalt_info = _configure_asphalt_material(
                bpy,
                mat,
                asphalt_dir=asphalt_dir,
                map_id=plan["map_id"],
                map_seed=map_seed,
                surface_variant=surface_variant,
                road_center_y=road_center_y,
            )
        elif "marking_white" in mname:
            _configure_marking_material(mat, base_rgba=(0.91, 0.91, 0.89, 1.0), seed_offset=seed_off)
        elif "marking_yellow" in mname:
            _configure_marking_material(mat, base_rgba=(0.92, 0.72, 0.08, 1.0), seed_offset=seed_off)
        elif "sidewalk" in mname:
            _configure_concrete_material(mat, base_rgb=(0.56, 0.55, 0.52), roughness=0.86, joint_spacing_m=2.5)
        elif "curb" in mname:
            _configure_concrete_material(mat, base_rgb=(0.45, 0.45, 0.43), roughness=0.82, joint_spacing_m=1.2)
        elif "bridge" in mname:
            _configure_concrete_material(mat, base_rgb=(0.30, 0.31, 0.34), roughness=0.84, joint_spacing_m=5.0)

    # 6. Setup real HDRI sky world lighting
    world_info = _setup_world_hdri(bpy, scene, hdri_path)

    # 7. Add roadside curbs, verges, lamp posts, bollards & manhole decals in Auto_Generated
    auto_props_info = _add_curbs_and_roadside_props(bpy, bmesh, cols["Auto_Generated"], road_bounds)

    # 8. Build Geometry Nodes Instance on Points point clouds for scene.json Auto_Generated & Manual_Delta
    scene_data = json.loads(scene_json.read_text(encoding="utf-8"))
    mat_gn_prop = _make_simple_pbr_material(bpy, "mat_gn_facility_pole", (0.34, 0.36, 0.39, 1.0), metallic=0.6, roughness=0.45)
    for layer_key, col_name in (("auto_generated", "Auto_Generated"), ("manual_delta", "Manual_Delta")):
        layer_insts = [i for i in scene_data.get("instances", []) if i.get("layer") == layer_key]
        if not layer_insts:
            continue
        mesh = bpy.data.meshes.new(f"GN_Points_{col_name}")
        verts = [tuple(float(c) for c in i["position_enu"]) for i in layer_insts]
        mesh.from_pydata(verts, [], [])
        mesh.update()
        pt_obj = bpy.data.objects.new(f"GN_Cloud_{col_name}", mesh)
        cols[col_name].objects.link(pt_obj)

        mod = pt_obj.modifiers.new(name="GS_InstanceOnPoints", type="NODES")
        ng = bpy.data.node_groups.new(f"GS_NG_{col_name}", "GeometryNodeTree")
        mod.node_group = ng
        n_in = ng.nodes.new("NodeGroupInput")
        n_out = ng.nodes.new("NodeGroupOutput")
        n_inst = ng.nodes.new("GeometryNodeInstanceOnPoints")
        n_cyl = ng.nodes.new("GeometryNodeMeshCylinder")
        n_cyl.inputs["Vertices"].default_value = 8
        n_cyl.inputs["Radius"].default_value = 0.12
        n_cyl.inputs["Depth"].default_value = 3.2
        n_set_mat = ng.nodes.new("GeometryNodeSetMaterial")
        n_set_mat.inputs["Material"].default_value = mat_gn_prop
        ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        ng.links.new(n_in.outputs["Geometry"], n_inst.inputs["Points"])
        ng.links.new(n_cyl.outputs["Mesh"], n_set_mat.inputs["Geometry"])
        ng.links.new(n_set_mat.outputs["Geometry"], n_inst.inputs["Instance"])
        ng.links.new(n_inst.outputs["Instances"], n_out.inputs["Geometry"])

    # 9. Populate Proxies collection with non-renderable per-tile collision bounds
    tiles = scene_data.get("tiles", [])
    tile_size_m = float(plan["tile_size_m"])
    for idx, tile in enumerate(tiles):
        cid = str(tile.get("chunk_id", f"tile_{idx}"))
        tx = int(tile.get("tile_x", idx))
        px_min = max(float(road_bounds["min"][0]), tx * tile_size_m)
        px_max = min(float(road_bounds["max"][0]), (tx + 1) * tile_size_m)
        if px_max <= px_min:
            continue
        p_obj = _create_box_object(
            bpy,
            bmesh,
            f"{cid}_collision_proxy",
            (0.5 * (px_min + px_max), road_center_y, -0.05),
            (px_max - px_min, max(1.0, float(road_bounds["size"][1])), 0.10),
            cols["Proxies"],
            mat=None,
        )
        p_obj.hide_render = True
        p_obj["gs_proxy_role"] = "collision_tile_bounds"

    # 10. Create Inspection_Cameras (strictly excluded from GLB export!)
    cam_objs: Dict[str, Any] = {}
    for cspec in INSPECTION_CAMERA_SPECS:
        cam_data = bpy.data.cameras.new(cspec["name"])
        cam_data.angle = math.radians(min(170.0, float(cspec["fov_deg"])))
        cam_data.clip_start = 0.1
        cam_data.clip_end = 1000.0
        cam_obj = bpy.data.objects.new(cspec["name"], cam_data)
        off = cspec["offset_enu"]
        cam_obj.location = (
            float(road_bounds["min"][0]) + 25.0 + float(off[0]),
            road_center_y - 1.75 + float(off[1]),
            float(off[2]),
        )
        _aim_object_at(cam_obj, (cam_obj.location.x + 32.0, cam_obj.location.y, 0.55))
        cols["Inspection_Cameras"].objects.link(cam_obj)
        cam_objs[cspec["name"]] = cam_obj

    # Top-down 256 m seam inspection orthographic camera
    td_data = bpy.data.cameras.new("cam_topdown_seam_256m")
    td_data.type = "ORTHO"
    td_data.ortho_scale = 22.0
    td_data.clip_start = 0.1
    td_data.clip_end = 200.0
    td_obj = bpy.data.objects.new("cam_topdown_seam_256m", td_data)
    seam_x = 256.0 if (float(road_bounds["min"][0]) <= 256.0 <= float(road_bounds["max"][0])) else 0.5 * (
        float(road_bounds["min"][0]) + float(road_bounds["max"][0])
    )
    td_obj.location = (seam_x, road_center_y, 30.0)
    td_obj.rotation_euler = (0.0, 0.0, 0.0)
    cols["Inspection_Cameras"].objects.link(td_obj)
    scene.camera = cam_objs["cam_front_1080p"]

    # 11. Pack external assets & save portable .blend
    try:
        bpy.ops.file.pack_all()
    except Exception:
        pass
    try:
        bpy.ops.file.make_paths_relative()
    except Exception:
        pass

    blend_out = (output_blend.resolve() if output_blend is not None else (output_dir / f"{plan['map_id']}_level2.blend"))
    blend_out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))

    # 12. Export cleaned GLB strictly excluding Inspection_Cameras
    bpy.ops.object.select_all(action="DESELECT")
    for cname in REQUIRED_COLLECTIONS:
        if cname in EXPORT_EXCLUDED_COLLECTIONS:
            continue
        for obj in cols[cname].objects:
            obj.select_set(True)

    glb_out = (output_glb.resolve() if output_glb is not None else (output_dir / f"{plan['map_id']}_level2.glb"))
    glb_out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(glb_out),
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_cameras=False,
        export_apply=True,
    )

    # Preserve primitive_mappings sidecar alongside exported GLB so asset_compiler can
    # consume Blender output without rejecting missing glTF custom primitive extras.
    sidecar_out = save_primitive_mappings_sidecar(whitebox_glb, glb_out)

    # 13. Clean re-import round-trip scale & axis verification
    roundtrip_info = _verify_glb_roundtrip(bpy, glb_out, road_bounds)
    if not roundtrip_info["passed"]:
        errors.append(
            f"GLB round-trip verification failed: axis_err={roundtrip_info['max_axis_bound_error_m']}m, "
            f"scale_err={roundtrip_info['max_scale_error']}, cameras_leaked={roundtrip_info['cameras_leaked']}"
        )

    # 14. Headless Cycles CPU rendering & optional ffmpeg video encoding
    render_info: Optional[Dict[str, Any]] = None
    if render_frames > 0:
        eff_render_dir = (render_dir.resolve() if render_dir is not None else (output_dir / "preview"))
        render_info = _render_cycles_inspection_and_video(
            bpy,
            scene,
            cam_front=cam_objs["cam_front_1080p"],
            cam_topdown=td_obj,
            road_bounds=road_bounds,
            render_dir=eff_render_dir,
            render_frames=render_frames,
            render_res=render_res,
            cycles_samples=cycles_samples,
            output_video=output_video.resolve() if output_video is not None else None,
            video_fps=video_fps,
        )

    all_ok = len(errors) == 0 and bmesh_verification["scale_ok"] and bmesh_verification["degenerate_normals"] == 0
    exported_files = [blend_out.name, glb_out.name]
    if sidecar_out is not None:
        exported_files.append(sidecar_out.name)
    report = {
        "status": "ok" if all_ok else "failed",
        "mode": "bpy",
        "bpy_available": True,
        "blender_version": ".".join(str(x) for x in bpy.app.version),
        "repaired_meshes": repaired_meshes,
        "bmesh_verification": bmesh_verification,
        "asphalt_material": asphalt_info,
        "world_lighting": world_info,
        "auto_generated_props": auto_props_info,
        "roundtrip_verification": roundtrip_info,
        "render": render_info,
        "output_blend": str(blend_out),
        "output_glb": str(glb_out),
        "primitive_mappings_sidecar": str(sidecar_out) if sidecar_out is not None else None,
        "exported_files": exported_files,
        **plan,
        "errors": errors,
    }
    (output_dir / "blender_job_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return all_ok, report


def main(raw_argv: Optional[List[str]] = None) -> int:
    argv = _extract_script_argv(raw_argv)
    parser = argparse.ArgumentParser(
        description="gs-sim Headless Blender 4.0+ Level 2 Map Production Script"
    )
    parser.add_argument("--scene-json", required=True, help="Path to editor/scene.json")
    parser.add_argument("--whitebox-glb", required=True, help="Path to editor/whitebox.glb")
    parser.add_argument("--output-dir", required=True, help="Output directory for .blend/.glb/report")
    parser.add_argument(
        "--asphalt-dir",
        default=None,
        help="Optional directory containing CC0 asphalt PBR textures (BaseColor, Normal, Roughness, optional AO/asset.json)",
    )
    parser.add_argument(
        "--hdri",
        default=None,
        help="Optional path to .hdr/.exr HDRI sky environment texture",
    )
    parser.add_argument(
        "--output-blend",
        default=None,
        help="Optional explicit output path for portable .blend file",
    )
    parser.add_argument(
        "--output-glb",
        default=None,
        help="Optional explicit output path for exported GLB file",
    )
    parser.add_argument(
        "--render-frames",
        type=int,
        default=0,
        help="Number of Cycles CPU driving-view PNG frames to render (0 disables rendering)",
    )
    parser.add_argument(
        "--render-dir",
        default=None,
        help="Optional directory for rendered PNG frames (default: <output-dir>/preview)",
    )
    parser.add_argument(
        "--render-res",
        default="640x360",
        help="Cycles render resolution WxH (default: 640x360)",
    )
    parser.add_argument(
        "--cycles-samples",
        type=int,
        default=12,
        help="Cycles CPU sample count per frame (default: 12)",
    )
    parser.add_argument(
        "--output-video",
        default=None,
        help="Optional output .mp4 path to encode rendered driving frames via ffmpeg",
    )
    parser.add_argument(
        "--video-fps",
        type=int,
        default=4,
        help="Framerate for ffmpeg driving-view .mp4 output (default: 4)",
    )
    parser.add_argument(
        "--map-seed",
        type=int,
        default=42,
        help="Deterministic seed for asphalt macro variation and procedural cracks",
    )
    parser.add_argument(
        "--surface-variant",
        type=int,
        default=0,
        help="Deterministic surface variant index",
    )
    parser.add_argument(
        "--bake-mode",
        default="sparse_hybrid",
        choices=("sparse_hybrid", "full_tile"),
        help="Cycles baking strategy (full_tile rejected if exceeding safety memory cap)",
    )
    parser.add_argument(
        "--bake-texel-size-m",
        type=float,
        default=0.01,
        help="Target texel density in meters/pixel (default 0.01 m = 1 cm/px)",
    )
    parser.add_argument(
        "--allow-global-weld",
        action="store_true",
        help="Negative test flag: triggers BMesh whole-city weld policy rejection",
    )
    parser.add_argument(
        "--dry-run-no-blender",
        action="store_true",
        help="Pure-Python CI verification mode without requiring Blender bpy",
    )
    args = parser.parse_args(argv)

    if args.dry_run_no_blender:
        ok, report = run_dry_run_verification(
            scene_json=args.scene_json,
            whitebox_glb=args.whitebox_glb,
            output_dir=args.output_dir,
            bake_mode=args.bake_mode,
            bake_texel_size_m=args.bake_texel_size_m,
            allow_global_weld=args.allow_global_weld,
        )
        print(json.dumps(report, indent=2))
        return 0 if ok else 1

    try:
        import bpy  # type: ignore # noqa: F401
    except ImportError:
        sys.stderr.write(
            "Error: Blender `bpy` module is not available in this Python interpreter. "
            "Run inside Blender (`blender --background --factory-startup --python-exit-code 1 "
            "--python tools/blender/generate_map.py -- ...`) or pass `--dry-run-no-blender`.\n"
        )
        return 2

    render_res = _parse_resolution(args.render_res)
    ok, report = _run_blender_production(
        scene_json=Path(args.scene_json).resolve(),
        whitebox_glb=Path(args.whitebox_glb).resolve(),
        output_dir=Path(args.output_dir).resolve(),
        bake_mode=args.bake_mode,
        bake_texel_size_m=args.bake_texel_size_m,
        allow_global_weld=args.allow_global_weld,
        asphalt_dir=Path(args.asphalt_dir).resolve() if args.asphalt_dir else None,
        hdri_path=Path(args.hdri).resolve() if args.hdri else None,
        output_blend=Path(args.output_blend).resolve() if args.output_blend else None,
        output_glb=Path(args.output_glb).resolve() if args.output_glb else None,
        render_frames=args.render_frames,
        render_dir=Path(args.render_dir).resolve() if args.render_dir else None,
        render_res=render_res,
        cycles_samples=args.cycles_samples,
        output_video=Path(args.output_video).resolve() if args.output_video else None,
        video_fps=args.video_fps,
        map_seed=args.map_seed,
        surface_variant=args.surface_variant,
    )
    print(json.dumps(report, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
