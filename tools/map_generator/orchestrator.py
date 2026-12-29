#!/usr/bin/env python3
"""Unattended Level 2 Offline Map Build Orchestrator for gs-sim.

Single CLI & Python entry point chaining:
  1. map_converter   (OpenDRIVE .xodr -> Level 1 base layer; cached by base_key)
  2. asset_manager   (seeded rights-checked asset selection & bundling into map assets/)
  3. surface_variation (4-scale road surface, cross-seam crack, environment & manual delta;
                        cached by auto_layer_key)
  4. map_validator   (independent geometry, seam, overpass, mask & repetition validation)
  5. agent_refiner   (optional pluggable AI agent proposer or frozen decision replay with L2-05 guard)
  6. asset_compiler  (--package-map full_authoring + --export-slim runtime_slim + --verify-map;
                      cached by device_output_key)
  7. Atomic release pointer switch (preserving last passing release on any failure)
  8. Batch KPI report (reports/batch_kpi.json)

Implements 3-tier incremental cache keys (docs/ai-agent-blender-map-pipeline.md):
  - base_key          = hash(source_content, origin, converter, geo_rules, tile_size_m)
  - auto_layer_key    = hash(base_key, segment_rules, seed, surface_variant, template_versions,
                             node_groups, edits, refinement_decisions)
  - device_output_key = hash(auto_layer_key, compiler, target_format)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.agent_refiner.refiner import (
    AgentProposerBackend,
    EvaluationScore,
    RefinementGuardrailError,
    TransientServiceError,
    replay_frozen_decisions,
    run_refinement_loop,
)
from tools.asset_manager.indexer import query_assets
from tools.map_generator.surface_variation import (
    ALGO_VERSION,
    apply_surface_variation_to_map,
)
from tools.map_validator.validator import validate_map_directory


# Category lookup aliases aligning Level 2 slots with gs-sim-assets/index.json categories
ASSET_CATEGORY_ALIASES: Dict[str, Tuple[str, ...]] = {
    "asphalt": ("asphalt",),
    "repair": ("repair", "concrete"),
    "street_lamp": ("street_lamp", "street_furniture"),
    "tree": ("tree", "vegetation"),
    "building": ("building", "buildings", "concrete"),
}

# Preferred asset_id / tag keywords per Level 2 slot when falling back to broader categories
ASSET_SLOT_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "street_lamp": ("lamp", "light", "pole"),
    "repair": ("repair", "patch", "concrete"),
    "tree": ("tree", "foliage", "vegetation"),
    "building": ("building", "facade", "wall", "concrete"),
}


def _clean_blender_env() -> Dict[str, str]:
    """Sanitize environment for Ubuntu system Blender (avoid pyenv _ctypes ABI conflicts)."""
    env = dict(os.environ)
    for k in list(env.keys()):
        if k.startswith("PYTHON") or k.startswith("PYENV") or k == "VIRTUAL_ENV":
            env.pop(k, None)
    if "PATH" in env:
        parts = [p for p in env["PATH"].split(os.pathsep) if ".pyenv" not in p]
        env["PATH"] = os.pathsep.join(parts)
    return env


class BuildStageError(RuntimeError):
    """Permanent (non-retryable) failure in an offline map build stage."""

    def __init__(self, category: str, stage: str, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(f"[{category}@{stage}] {message}")
        self.category = category
        self.stage = stage
        self.details = details or {}


class TransientBuildError(RuntimeError):
    """Retryable transient failure (e.g. service timeout, temporary baking crash)."""

    def __init__(self, stage: str, message: str) -> None:
        super().__init__(f"[transient@{stage}] {message}")
        self.stage = stage


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _canonical_hash(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return _sha256_bytes(raw)


def _dir_size_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for dp, _dn, fnames in os.walk(path):
        for fn in fnames:
            fp = Path(dp) / fn
            if fp.is_file():
                total += fp.stat().st_size
    return total


def _atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{uuid.uuid4().hex}"
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def find_cpp_tool(name: str, tools_bin_dir: Optional[str | Path] = None) -> Path:
    """Locate compiled C++ offline tool binary (map_converter / asset_compiler)."""
    candidates: List[Path] = []
    if tools_bin_dir:
        candidates.append(Path(tools_bin_dir) / name)
    env_dir = os.environ.get("GS_TOOLS_BIN_DIR")
    if env_dir:
        candidates.append(Path(env_dir) / name)
    candidates.extend(
        [
            REPO_ROOT / "build" / "tools" / name,
            REPO_ROOT / "build_w5_l2" / "tools" / name,
            REPO_ROOT / "build_w4_tools" / "tools" / name,
        ]
    )
    for c in candidates:
        if c.is_file():
            return c.resolve()
    raise FileNotFoundError(f"C++ tool '{name}' not found; checked {[str(c) for c in candidates]}")


# ---------------------------------------------------------------------------
# 3-Tier Incremental Cache Keys
# ---------------------------------------------------------------------------

def compute_base_cache_key(
    *,
    source_content_sha256: str,
    origin_version: str = "enu_v1",
    converter_version: str = "1.0.0",
    geo_rules: Optional[Dict[str, Any]] = None,
    tile_size_m: float = 256.0,
) -> str:
    """Tier 1 Base key: (source_content, origin, converter, geo_rules, tile_size_m)."""
    return _canonical_hash(
        {
            "tier": "base",
            "source_content_sha256": source_content_sha256,
            "origin_version": origin_version,
            "converter_version": converter_version,
            "geo_rules": geo_rules or {"max_horiz_chord_err_m": 0.005, "max_elev_err_m": 0.002},
            "tile_size_m": float(tile_size_m),
        }
    )


def compute_auto_layer_cache_key(
    *,
    base_key: str,
    segment_rules: Dict[str, Any],
    map_seed: int,
    surface_variant: int,
    crack_variant: Optional[int] = None,
    patch_variant: Optional[int] = None,
    env_variant: int = 0,
    template_versions: Optional[Dict[str, str]] = None,
    node_groups_version: str = "gn_v1",
    manual_edits_sha256: str = "",
    refinement_decisions_sha256: str = "",
) -> str:
    """Tier 2 Auto Layer key: base + (segment_rules, seed, template_versions, node_groups,
    edits, refinement_decisions)."""
    return _canonical_hash(
        {
            "tier": "auto_layer",
            "base_key": base_key,
            "segment_rules": segment_rules,
            "algo_version": ALGO_VERSION,
            "map_seed": int(map_seed),
            "surface_variant": int(surface_variant),
            "crack_variant": int(surface_variant if crack_variant is None else crack_variant),
            "patch_variant": int(surface_variant if patch_variant is None else patch_variant),
            "env_variant": int(env_variant),
            "template_versions": template_versions or {},
            "node_groups_version": node_groups_version,
            "manual_edits_sha256": manual_edits_sha256,
            "refinement_decisions_sha256": refinement_decisions_sha256,
        }
    )


def compute_device_output_cache_key(
    *,
    auto_layer_key: str,
    compiler_version: str = "1.0.0",
    target_format: str = "glb_v2_standalone_and_slim",
) -> str:
    """Tier 3 Device Output key: auto_layer_key + (compiler, target_format)."""
    return _canonical_hash(
        {
            "tier": "device_output",
            "auto_layer_key": auto_layer_key,
            "compiler_version": compiler_version,
            "target_format": target_format,
        }
    )


# ---------------------------------------------------------------------------
# Build Config & Orchestrator
# ---------------------------------------------------------------------------

@dataclass
class Level2BuildConfig:
    map_id: str
    xodr_path: str | Path
    workspace_dir: str | Path
    release_root: Optional[str | Path] = None
    cache_dir: Optional[str | Path] = None
    asset_library_dir: Optional[str | Path] = None
    tools_bin_dir: Optional[str | Path] = None
    revision: str = "r1"
    map_version: str = "1.0.0"
    tile_size_m: float = 256.0
    tile_order: Optional[List[Tuple[int, int]]] = None
    map_seed: int = 42
    surface_variant: int = 0
    crack_variant: Optional[int] = None
    patch_variant: Optional[int] = None
    env_variant: int = 0
    profile_preset: str = "benchmark_3seg"
    include_seam_benchmark_crack: bool = True
    manual_delta_path: Optional[str | Path] = None
    frozen_decisions_path: Optional[str | Path] = None
    origin_version: str = "enu_v1"
    converter_version: str = "1.0.0"
    compiler_version: str = "1.0.0"
    node_groups_version: str = "gn_v1"
    target_format: str = "glb_v2_standalone_and_slim"
    max_stage_retries: int = 2
    agent_proposer_fn: Optional[Callable[[Dict[str, Any], int], Dict[str, Any]]] = None
    agent_proposer_backend: Optional[AgentProposerBackend] = None
    agent_task_input: Optional[Dict[str, Any]] = None
    agent_evaluator_fn: Optional[Callable[[Path], EvaluationScore]] = None
    run_blender_stage: bool = False
    blender_bin: Optional[str] = None
    blender_dry_run: bool = False
    stage_hook: Optional[Callable[[str, int, Path], None]] = None
    required_checks: Tuple[str, ...] = (
        "validation_passed",
        "agent_guardrail_ok",
        "full_package_verified",
        "slim_package_verified",
    )


class Level2Orchestrator:
    """Unattended Level 2 Offline Map Build Orchestrator with caching, fault recovery,
    atomic release promotion, and batch KPI reporting."""

    def __init__(self, tools_bin_dir: Optional[str | Path] = None) -> None:
        self.map_converter = find_cpp_tool("map_converter", tools_bin_dir)
        self.asset_compiler = find_cpp_tool("asset_compiler", tools_bin_dir)

    def _run_subprocess(
        self,
        cmd: List[str],
        stage: str,
        category: str,
        env: Optional[Dict[str, str]] = None,
    ) -> str:
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if proc.returncode != 0:
            raise BuildStageError(
                category=category,
                stage=stage,
                message=f"Command failed (rc={proc.returncode}): {' '.join(cmd)}",
                details={"stdout": proc.stdout, "stderr": proc.stderr, "rc": proc.returncode},
            )
        return proc.stdout

    def _select_and_bundle_assets(
        self,
        work_dir: Path,
        asset_library_dir: Optional[Path],
        map_seed: int,
    ) -> Tuple[Dict[str, str], Dict[str, str], List[Dict[str, Any]]]:
        """Select licensed assets from local asset library using seeded query & bundle into map."""
        selected_map: Dict[str, str] = {}
        template_versions: Dict[str, str] = {}
        bundled_records: List[Dict[str, Any]] = []

        if asset_library_dir is None or not asset_library_dir.is_dir():
            return selected_map, template_versions, bundled_records

        assets_out = work_dir / "assets"
        assets_out.mkdir(parents=True, exist_ok=True)
        categories = ("asphalt", "repair", "street_lamp", "tree", "building")
        used_asset_ids: set[str] = set()

        for cat_idx, cat in enumerate(categories):
            aliases = ASSET_CATEGORY_ALIASES.get(cat, (cat,))
            keywords = ASSET_SLOT_KEYWORDS.get(cat, ())
            chosen = None
            for alias_idx, candidate_cat in enumerate(aliases):
                matched, _notes = query_assets(
                    asset_library_dir,
                    category=candidate_cat,
                    required_rights=("bundle_with_map",),
                    seed=map_seed + cat_idx * 101 + alias_idx * 17,
                    verify_sha256=True,
                )
                if not matched:
                    continue
                # Prefer unused asset matching slot keywords (e.g. street_lamp_01 inside street_furniture)
                if keywords:
                    kw_unused = [
                        a
                        for a in matched
                        if a.asset_id not in used_asset_ids
                        and (
                            any(kw in a.asset_id.lower() for kw in keywords)
                            or any(
                                kw in str(t).lower()
                                for t in a.metadata.get("identity", {}).get("tags", [])
                                for kw in keywords
                            )
                        )
                    ]
                    if kw_unused:
                        chosen = kw_unused[0]
                        break
                unused = [a for a in matched if a.asset_id not in used_asset_ids]
                if unused:
                    chosen = unused[0]
                    break
                if chosen is None:
                    chosen = matched[0]
            if chosen is None:
                continue

            used_asset_ids.add(chosen.asset_id)
            selected_map[cat] = f"{chosen.asset_id}@{chosen.revision}"
            template_versions[chosen.asset_id] = chosen.revision

            # Copy all referenced asset files into map-local assets/<category>/<asset_id>/
            src_rev_dir = asset_library_dir / chosen.rel_dir
            dst_asset_dir = assets_out / cat / chosen.asset_id
            dst_asset_dir.mkdir(parents=True, exist_ok=True)
            copied_files: List[str] = []
            for fe in chosen.metadata.get("files", []):
                rel_p = fe["path"]
                src_f = src_rev_dir / rel_p
                dst_f = dst_asset_dir / Path(rel_p).name
                shutil.copy2(src_f, dst_f)
                copied_files.append(dst_f.relative_to(work_dir).as_posix())
            # Copy asset.json metadata for self-contained provenance
            shutil.copy2(src_rev_dir / "asset.json", dst_asset_dir / "asset.json")
            bundled_records.append(
                {
                    "category": cat,
                    "source_category": chosen.metadata["identity"]["category"],
                    "asset_id": chosen.asset_id,
                    "revision": chosen.revision,
                    "license": chosen.metadata["rights"]["license_name"],
                    "local_files": copied_files,
                }
            )

        if bundled_records:
            _atomic_write_json(
                assets_out / "bundled_assets_manifest.json",
                {"schema_version": 1, "bundled_assets": bundled_records},
            )
        return selected_map, template_versions, bundled_records

    def _run_blender_stage(
        self,
        work_dir: Path,
        cfg: Level2BuildConfig,
    ) -> Dict[str, Any]:
        """Optional Blender M3 shading/export stage with sidecar primitive_mappings propagation."""
        scene_json = work_dir / "editor" / "scene.json"
        whitebox_glb = work_dir / "editor" / "whitebox.glb"
        if not scene_json.is_file() or not whitebox_glb.is_file():
            raise BuildStageError(
                category="blender_stage_error",
                stage="blender_stage",
                message=f"Missing editor/scene.json or editor/whitebox.glb in {work_dir}",
            )

        blender_out = work_dir / "editor" / "blender_stage"
        blender_out.mkdir(parents=True, exist_ok=True)
        gen_script = REPO_ROOT / "tools" / "blender" / "generate_map.py"

        if cfg.blender_dry_run:
            stdout = self._run_subprocess(
                [
                    sys.executable,
                    str(gen_script),
                    "--scene-json",
                    str(scene_json),
                    "--whitebox-glb",
                    str(whitebox_glb),
                    "--output-dir",
                    str(blender_out),
                    "--map-seed",
                    str(cfg.map_seed),
                    "--surface-variant",
                    str(cfg.surface_variant),
                    "--dry-run-no-blender",
                ],
                stage="blender_stage",
                category="blender_stage_error",
            )
            report = json.loads(stdout)
        else:
            blender_exe = cfg.blender_bin or shutil.which("blender")
            if not blender_exe or not Path(blender_exe).exists():
                raise BuildStageError(
                    category="blender_unavailable",
                    stage="blender_stage",
                    message=(
                        "Blender stage requested but blender executable was not found; "
                        "install blender, pass --blender-bin, or use --blender-dry-run"
                    ),
                )
            out_glb = blender_out / "whitebox_blender.glb"
            cmd = [
                str(blender_exe),
                "--background",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python",
                str(gen_script),
                "--",
                "--scene-json",
                str(scene_json),
                "--whitebox-glb",
                str(whitebox_glb),
                "--output-dir",
                str(blender_out),
                "--output-glb",
                str(out_glb),
                "--map-seed",
                str(cfg.map_seed),
                "--surface-variant",
                str(cfg.surface_variant),
            ]
            self._run_subprocess(
                cmd,
                stage="blender_stage",
                category="blender_stage_error",
                env=_clean_blender_env(),
            )
            rep_path = blender_out / "blender_job_report.json"
            if not rep_path.is_file():
                raise BuildStageError(
                    category="blender_stage_error",
                    stage="blender_stage",
                    message=f"Missing Blender job report: {rep_path}",
                )
            try:
                report = json.loads(rep_path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise BuildStageError(
                    category="blender_stage_error",
                    stage="blender_stage",
                    message=f"Failed to parse Blender job report {rep_path}: {exc}",
                ) from exc

        if not isinstance(report, dict) or report.get("status") != "ok":
            status_val = report.get("status") if isinstance(report, dict) else type(report).__name__
            raise BuildStageError(
                category="blender_stage_error",
                stage="blender_stage",
                message=f"Blender stage reported non-ok status: {status_val!r}",
                details={"report": report} if isinstance(report, dict) else {},
            )

        # Propagate primitive_mappings sidecar alongside whitebox.glb & any matching runtime tiles
        sidecar_str = report.get("primitive_mappings_sidecar")
        propagated_sidecars: List[str] = []
        if sidecar_str and Path(sidecar_str).is_file():
            src_sc = Path(sidecar_str)
            wb_sc = whitebox_glb.with_suffix(".primitive_mappings.json")
            if src_sc.resolve() != wb_sc.resolve():
                shutil.copy2(src_sc, wb_sc)
            propagated_sidecars.append(str(wb_sc))
            # If Blender produced a replacement whitebox GLB without overwriting mappings, copy it cleanly
            exported_glb = blender_out / "whitebox_blender.glb"
            if exported_glb.is_file():
                exported_sc = exported_glb.with_suffix(".primitive_mappings.json")
                if not exported_sc.is_file():
                    shutil.copy2(src_sc, exported_sc)
                    propagated_sidecars.append(str(exported_sc))

        report["propagated_sidecars"] = propagated_sidecars
        return report

    def build_map(self, cfg: Level2BuildConfig) -> Dict[str, Any]:
        """Run the full unattended Level 2 pipeline for a single map."""
        t0 = time.monotonic()
        job_id = f"{cfg.map_id}_{uuid.uuid4().hex[:8]}"
        ws_root = Path(cfg.workspace_dir).resolve()
        ws_root.mkdir(parents=True, exist_ok=True)
        release_root = Path(cfg.release_root).resolve() if cfg.release_root else (ws_root / "releases")
        cache_root = Path(cfg.cache_dir).resolve() if cfg.cache_dir else None
        job_dir = ws_root / "jobs" / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        work_dir = job_dir / "work"
        checkpoint_path = job_dir / "checkpoint.json"

        xodr_path = Path(cfg.xodr_path).resolve()
        if not xodr_path.is_file():
            return self._record_failure(
                cfg=cfg,
                job_id=job_id,
                job_dir=job_dir,
                release_root=release_root,
                category="source_map_error",
                stage="init",
                message=f"Source OpenDRIVE file not found: {xodr_path}",
                t0=t0,
                retries_used=0,
                auto_repairs=0,
                model_calls=0,
                cache_hits={"base": False, "auto_layer": False, "device_output": False},
                cache_keys={},
                checks={},
            )

        source_sha = _sha256_file(xodr_path)
        manual_delta_sha = ""
        if cfg.manual_delta_path and Path(cfg.manual_delta_path).is_file():
            manual_delta_sha = _sha256_file(Path(cfg.manual_delta_path))
        frozen_sha = ""
        if cfg.frozen_decisions_path and Path(cfg.frozen_decisions_path).is_file():
            frozen_sha = _sha256_file(Path(cfg.frozen_decisions_path))

        # Compute Tier 1 base key
        base_key = compute_base_cache_key(
            source_content_sha256=source_sha,
            origin_version=cfg.origin_version,
            converter_version=cfg.converter_version,
            tile_size_m=cfg.tile_size_m,
        )

        cache_hits = {"base": False, "auto_layer": False, "device_output": False}
        checks: Dict[str, bool] = {
            "validation_passed": False,
            "agent_guardrail_ok": True,
            "full_package_verified": False,
            "slim_package_verified": False,
        }
        checkpoint: Dict[str, Any] = {"job_id": job_id, "completed_stages": []}
        retries_used = 0
        auto_repairs = 0
        model_calls = 0
        cache_keys: Dict[str, str] = {"base_key": base_key}

        def _save_checkpoint(stage_name: str) -> None:
            if stage_name not in checkpoint["completed_stages"]:
                checkpoint["completed_stages"].append(stage_name)
            _atomic_write_json(checkpoint_path, checkpoint)

        def _exec_with_retry(stage_name: str, fn: Callable[[int], Any]) -> Any:
            nonlocal retries_used
            last_exc: Optional[Exception] = None
            for attempt in range(cfg.max_stage_retries + 1):
                try:
                    if cfg.stage_hook is not None:
                        cfg.stage_hook(stage_name, attempt, work_dir)
                    res = fn(attempt)
                    _save_checkpoint(stage_name)
                    return res
                except TransientBuildError as exc:
                    last_exc = exc
                    if attempt < cfg.max_stage_retries:
                        retries_used += 1
                        continue
                    raise BuildStageError(
                        category="transient_exhausted",
                        stage=stage_name,
                        message=f"Transient retries exhausted ({cfg.max_stage_retries}): {exc}",
                    ) from exc
            raise BuildStageError("transient_exhausted", stage_name, str(last_exc))

        try:
            # ------------------------------------------------------------------
            # Stage 1: Base Conversion (map_converter) with Tier-1 Cache
            # ------------------------------------------------------------------
            base_cache_dir = (cache_root / "base" / base_key) if cache_root else None

            def _stage_base(_attempt: int) -> None:
                if work_dir.exists():
                    shutil.rmtree(work_dir)
                if base_cache_dir is not None and (base_cache_dir / "editor" / "scene.json").is_file():
                    shutil.copytree(base_cache_dir, work_dir)
                    cache_hits["base"] = True
                    return
                self._run_subprocess(
                    [
                        str(self.map_converter),
                        "--input",
                        str(xodr_path),
                        "--output",
                        str(work_dir),
                        "--tile-size",
                        str(cfg.tile_size_m),
                        "--map-id",
                        cfg.map_id,
                    ],
                    stage="map_converter",
                    category="source_map_error",
                )
                if base_cache_dir is not None:
                    tmp_cache = base_cache_dir.parent / f".tmp_{base_key}_{uuid.uuid4().hex[:6]}"
                    tmp_cache.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(work_dir, tmp_cache)
                    if not base_cache_dir.exists():
                        os.replace(tmp_cache, base_cache_dir)
                    else:
                        shutil.rmtree(tmp_cache, ignore_errors=True)

            _exec_with_retry("base_convert", _stage_base)

            # ------------------------------------------------------------------
            # Stage 2: Asset Manager Seeded Selection & Bundling
            # ------------------------------------------------------------------
            asset_lib_path = Path(cfg.asset_library_dir).resolve() if cfg.asset_library_dir else None
            selected_assets: Dict[str, str] = {}
            template_versions: Dict[str, str] = {}
            bundled_assets: List[Dict[str, Any]] = []

            def _stage_assets(_attempt: int) -> None:
                nonlocal selected_assets, template_versions, bundled_assets
                selected_assets, template_versions, bundled_assets = self._select_and_bundle_assets(
                    work_dir, asset_lib_path, cfg.map_seed
                )

            _exec_with_retry("asset_select", _stage_assets)

            # Compute Tier-2 Auto Layer cache key & Tier-3 Device Output cache key
            segment_rules = {
                "profile_preset": cfg.profile_preset,
                "include_seam_benchmark_crack": cfg.include_seam_benchmark_crack,
            }
            auto_layer_key = compute_auto_layer_cache_key(
                base_key=base_key,
                segment_rules=segment_rules,
                map_seed=cfg.map_seed,
                surface_variant=cfg.surface_variant,
                crack_variant=cfg.crack_variant,
                patch_variant=cfg.patch_variant,
                env_variant=cfg.env_variant,
                template_versions=template_versions,
                node_groups_version=cfg.node_groups_version,
                manual_edits_sha256=manual_delta_sha,
                refinement_decisions_sha256=frozen_sha,
            )
            device_output_key = compute_device_output_cache_key(
                auto_layer_key=auto_layer_key,
                compiler_version=cfg.compiler_version,
                target_format=cfg.target_format,
            )
            cache_keys["auto_layer_key"] = auto_layer_key
            cache_keys["device_output_key"] = device_output_key

            # ------------------------------------------------------------------
            # Stage 3: 4-Scale Surface Variation & Environment Auto-Edit Layer
            # ------------------------------------------------------------------
            auto_cache_dir = (cache_root / "auto_layer" / auto_layer_key) if cache_root else None
            surface_layer_summary: Dict[str, Any] = {}

            def _stage_surface(_attempt: int) -> None:
                nonlocal surface_layer_summary
                if auto_cache_dir is not None and (auto_cache_dir / "editor" / "auto_layer.json").is_file():
                    shutil.rmtree(work_dir)
                    shutil.copytree(auto_cache_dir, work_dir)
                    cache_hits["auto_layer"] = True
                    surface_layer_summary = json.loads(
                        (work_dir / "editor" / "auto_layer.json").read_text(encoding="utf-8")
                    )
                    return

                # Copy optional manual_delta into work_dir/editor/modifications/ for provenance
                if cfg.manual_delta_path and Path(cfg.manual_delta_path).is_file():
                    mod_dir = work_dir / "editor" / "modifications"
                    mod_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(cfg.manual_delta_path, mod_dir / "manual_delta.json")

                layer = apply_surface_variation_to_map(
                    work_dir,
                    xodr_path=xodr_path,
                    map_seed=cfg.map_seed,
                    surface_variant=cfg.surface_variant,
                    crack_variant=cfg.crack_variant,
                    patch_variant=cfg.patch_variant,
                    env_variant=cfg.env_variant,
                    tile_order=cfg.tile_order,
                    profile_preset=cfg.profile_preset,
                    include_seam_benchmark_crack=cfg.include_seam_benchmark_crack,
                    manual_delta_path=cfg.manual_delta_path,
                    selected_assets=selected_assets,
                )
                surface_layer_summary = {
                    "crack_count": len(layer["cracks"]),
                    "patch_count": len(layer["patches"]),
                    "auto_instance_count": len(layer["auto_instances"]),
                    "manual_instance_count": len(layer["manual_instances"]),
                    "manual_conflict_count": len(layer["manual_conflicts"]),
                    "segment_stats": layer["segment_stats"],
                }
                if auto_cache_dir is not None:
                    tmp_cache = auto_cache_dir.parent / f".tmp_{auto_layer_key}_{uuid.uuid4().hex[:6]}"
                    tmp_cache.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(work_dir, tmp_cache)
                    if not auto_cache_dir.exists():
                        os.replace(tmp_cache, auto_cache_dir)
                    else:
                        shutil.rmtree(tmp_cache, ignore_errors=True)

            _exec_with_retry("surface_variation", _stage_surface)

            # ------------------------------------------------------------------
            # Stage 3b: Optional Blender M3 Stage & Sidecar Propagation
            # ------------------------------------------------------------------
            blender_stage_result: Optional[Dict[str, Any]] = None
            if cfg.run_blender_stage:
                def _stage_blender(_attempt: int) -> None:
                    nonlocal blender_stage_result
                    blender_stage_result = self._run_blender_stage(work_dir, cfg)

                _exec_with_retry("blender_stage", _stage_blender)

            # ------------------------------------------------------------------
            # Stage 4: Optional AI Agent Refinement or Frozen Decision Replay
            # ------------------------------------------------------------------
            refinement_result: Optional[Dict[str, Any]] = None

            def _stage_refinement(_attempt: int) -> None:
                nonlocal refinement_result, auto_repairs, model_calls
                if cfg.frozen_decisions_path and Path(cfg.frozen_decisions_path).is_file():
                    try:
                        refinement_result = replay_frozen_decisions(
                            work_dir,
                            cfg.frozen_decisions_path,
                            task_input=cfg.agent_task_input,
                        )
                    except RefinementGuardrailError as exc:
                        checks["agent_guardrail_ok"] = False
                        raise BuildStageError(
                            category="agent_guardrail_l2_05",
                            stage="agent_refiner",
                            message=f"Frozen decision replay rejected by L2-05 guardrail: {exc}",
                            details={"violations": exc.violations},
                        ) from exc
                    auto_repairs += int(refinement_result.get("replayed_op_count", 0))
                    return

                if cfg.agent_proposer_fn is not None or cfg.agent_proposer_backend is not None:
                    task_in = cfg.agent_task_input or {
                        "task_id": f"refine_{cfg.map_id}",
                        "input_version": auto_layer_key[:12],
                        "chunk_id": "tile_0_0",
                        "defect_id": "DEF-0001",
                        "read_only_objects": ["stop_line_1", "lane_boundary_0", "traffic_signal_1"],
                        "approved_templates": ["asphalt_std_v2", "tree_deciduous_02", "building_urban_kit_02"],
                        "approved_anchors": ["anchor_alt_1", "anchor_alt_2"],
                        "param_bounds": {"uv_offset_u": [-5.0, 5.0], "wear_ratio": [0.0, 0.35]},
                    }

                    def _default_eval(d: Path) -> EvaluationScore:
                        rep = validate_map_directory(d, xodr_path=xodr_path, write_report=False)
                        return EvaluationScore(
                            mandatory_passed=bool(rep["passed"]),
                            target_metric=float(rep["measured"].get("texture_repetition_peak", 0.5)),
                        )

                    eval_fn = cfg.agent_evaluator_fn or _default_eval
                    try:
                        refinement_result = run_refinement_loop(
                            work_dir,
                            task_in,
                            proposer_fn=cfg.agent_proposer_fn,
                            proposer_backend=cfg.agent_proposer_backend,
                            evaluator_fn=eval_fn,
                            max_rounds=2,
                            max_transient_retries=1,
                        )
                    except TransientServiceError as exc:
                        raise TransientBuildError("agent_refiner", str(exc)) from exc

                    model_calls += int(refinement_result.get("model_calls", 1))
                    status = refinement_result.get("final_status")
                    if status == "rejected_l2_05":
                        checks["agent_guardrail_ok"] = False
                        raise BuildStageError(
                            category="agent_guardrail_l2_05",
                            stage="agent_refiner",
                            message="AI agent refinement proposal rejected by L2-05 guardrail",
                            details=refinement_result,
                        )
                    if status == "service_unavailable":
                        raise TransientBuildError("agent_refiner", "AI agent service unavailable")
                    auto_repairs += len(refinement_result.get("accepted_operations", []))

            _exec_with_retry("agent_refiner", _stage_refinement)

            # ------------------------------------------------------------------
            # Stage 5: Independent Map Validation (map_validator)
            # ------------------------------------------------------------------
            validation_report: Dict[str, Any] = {}

            def _stage_validate(_attempt: int) -> None:
                nonlocal validation_report
                validation_report = validate_map_directory(
                    work_dir, xodr_path=xodr_path, write_report=True
                )
                checks["validation_passed"] = bool(validation_report.get("passed", False))
                if not checks["validation_passed"]:
                    raise BuildStageError(
                        category="validation_failed",
                        stage="map_validator",
                        message=f"Validation failed with {len(validation_report.get('defects', []))} defects",
                        details={"defects": validation_report.get("defects", [])},
                    )

            _exec_with_retry("map_validator", _stage_validate)

            # ------------------------------------------------------------------
            # Stage 6: Standalone Packaging + Slim Export + Verification (asset_compiler)
            # ------------------------------------------------------------------
            device_cache_dir = (cache_root / "device" / device_output_key) if cache_root else None
            staging_release_dir = job_dir / "staged_release"
            staged_full_dir = staging_release_dir / "full"
            staged_slim_dir = staging_release_dir / "slim"

            def _stage_package(_attempt: int) -> None:
                if staging_release_dir.exists():
                    shutil.rmtree(staging_release_dir)
                staging_release_dir.mkdir(parents=True, exist_ok=True)

                if (
                    device_cache_dir is not None
                    and (device_cache_dir / "full" / "map.json").is_file()
                    and (device_cache_dir / "slim" / "map.json").is_file()
                ):
                    shutil.copytree(device_cache_dir / "full", staged_full_dir)
                    shutil.copytree(device_cache_dir / "slim", staged_slim_dir)
                    cache_hits["device_output"] = True
                else:
                    self._run_subprocess(
                        [
                            str(self.asset_compiler),
                            "--package-map",
                            str(work_dir),
                            "--output",
                            str(staged_full_dir),
                            "--map-id",
                            cfg.map_id,
                            "--revision",
                            cfg.revision,
                            "--map-version",
                            cfg.map_version,
                        ],
                        stage="asset_compiler_package",
                        category="packaging_failed",
                    )
                    self._run_subprocess(
                        [
                            str(self.asset_compiler),
                            "--export-slim",
                            str(staged_full_dir),
                            str(staged_slim_dir),
                        ],
                        stage="asset_compiler_slim",
                        category="packaging_failed",
                    )
                    if device_cache_dir is not None:
                        tmp_dc = device_cache_dir.parent / f".tmp_{device_output_key}_{uuid.uuid4().hex[:6]}"
                        tmp_dc.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copytree(staging_release_dir, tmp_dc)
                        if not device_cache_dir.exists():
                            os.replace(tmp_dc, device_cache_dir)
                        else:
                            shutil.rmtree(tmp_dc, ignore_errors=True)

                # Always independently verify BOTH staged packages prior to release promotion!
                self._run_subprocess(
                    [str(self.asset_compiler), "--verify-map", str(staged_full_dir)],
                    stage="verify_full",
                    category="packaging_failed",
                )
                checks["full_package_verified"] = True

                self._run_subprocess(
                    [str(self.asset_compiler), "--verify-map", str(staged_slim_dir), "--require-slim"],
                    stage="verify_slim",
                    category="packaging_failed",
                )
                checks["slim_package_verified"] = True

            _exec_with_retry("asset_compiler", _stage_package)

            # ------------------------------------------------------------------
            # Stage 7: Strict Release Gate & Atomic Release Pointer Switch
            # ------------------------------------------------------------------
            missing_checks = [ck for ck in cfg.required_checks if not checks.get(ck, False)]
            if missing_checks:
                raise BuildStageError(
                    category="missing_required_check",
                    stage="release_gate",
                    message=f"Refusing promotion due to missing/failed checks: {missing_checks}",
                    details={"checks": checks, "missing_checks": missing_checks},
                )

            version_tag = f"{cfg.map_version}_{cfg.revision}_{job_id}"
            map_release_root = release_root / cfg.map_id
            published_dir = map_release_root / version_tag
            published_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(staging_release_dir), str(published_dir))

            full_pkg_dir = published_dir / "full"
            slim_pkg_dir = published_dir / "slim"

            # Re-verify final published validation report exists
            val_report_path = full_pkg_dir / "reports" / "validation.json"
            if not val_report_path.is_file():
                _atomic_write_json(val_report_path, validation_report)

            current_pointer = {
                "schema_version": 1,
                "map_id": cfg.map_id,
                "version_tag": version_tag,
                "map_version": cfg.map_version,
                "revision": cfg.revision,
                "delivery_level": "level_2_offline_candidate",
                "runtime_acceptance_status": "pending_runtime_acceptance",
                "full_package_dir": str(full_pkg_dir),
                "slim_package_dir": str(slim_pkg_dir),
                "validation_report": str(val_report_path),
                "cache_keys": cache_keys,
                "checks": checks,
                "promoted_at_epoch": round(time.time(), 3),
            }
            _atomic_write_json(map_release_root / "current.json", current_pointer)

            duration_s = round(time.monotonic() - t0, 4)
            ru = resource.getrusage(resource.RUSAGE_SELF)
            peak_mem_mb = round(ru.ru_maxrss / 1024.0, 2)
            full_size = _dir_size_bytes(full_pkg_dir)
            slim_size = _dir_size_bytes(slim_pkg_dir)

            return {
                "status": "passed",
                "map_id": cfg.map_id,
                "job_id": job_id,
                "version_tag": version_tag,
                "delivery_level": "level_2_offline_candidate",
                "runtime_acceptance_status": "pending_runtime_acceptance",
                "manual_layer_empty": cfg.manual_delta_path is None,
                "first_pass": retries_used == 0 and auto_repairs == 0,
                "retries_used": retries_used,
                "auto_repairs": auto_repairs,
                "model_calls": model_calls,
                "cache_keys": cache_keys,
                "cache_hits": cache_hits,
                "checks": checks,
                "completed_stages": checkpoint["completed_stages"],
                "full_package_dir": str(full_pkg_dir),
                "slim_package_dir": str(slim_pkg_dir),
                "release_pointer_path": str(map_release_root / "current.json"),
                "bundled_asset_count": len(bundled_assets),
                "surface_summary": surface_layer_summary,
                "validation_measured": validation_report.get("measured", {}),
                "blender_stage_result": blender_stage_result,
                "refinement_result": refinement_result,
                "full_package_size_bytes": full_size,
                "slim_package_size_bytes": slim_size,
                "duration_s": duration_s,
                "peak_memory_mb": peak_mem_mb,
            }

        except BuildStageError as exc:
            return self._record_failure(
                cfg=cfg,
                job_id=job_id,
                job_dir=job_dir,
                release_root=release_root,
                category=exc.category,
                stage=exc.stage,
                message=str(exc),
                details=exc.details,
                t0=t0,
                retries_used=retries_used,
                auto_repairs=auto_repairs,
                model_calls=model_calls,
                cache_hits=cache_hits,
                cache_keys=cache_keys,
                checks=checks,
            )

    def _record_failure(
        self,
        *,
        cfg: Level2BuildConfig,
        job_id: str,
        job_dir: Path,
        release_root: Path,
        category: str,
        stage: str,
        message: str,
        t0: float,
        retries_used: int,
        auto_repairs: int,
        model_calls: int,
        cache_hits: Dict[str, bool],
        cache_keys: Dict[str, str],
        checks: Dict[str, bool],
        details: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Isolate failed build artifacts & preserve any previously passing release untouched."""
        ws_root = Path(cfg.workspace_dir).resolve()
        failed_dir = ws_root / "failed_builds" / job_id
        failed_dir.mkdir(parents=True, exist_ok=True)
        duration_s = round(time.monotonic() - t0, 4)
        ru = resource.getrusage(resource.RUSAGE_SELF)
        peak_mem_mb = round(ru.ru_maxrss / 1024.0, 2)

        # Clean up any uncommitted staged release directory
        staged = job_dir / "staged_release"
        if staged.exists():
            shutil.rmtree(staged, ignore_errors=True)

        current_ptr = release_root / cfg.map_id / "current.json"
        preserved_release = None
        if current_ptr.is_file():
            preserved_release = json.loads(current_ptr.read_text(encoding="utf-8")).get("version_tag")

        diag = {
            "status": "failed",
            "map_id": cfg.map_id,
            "job_id": job_id,
            "failure_category": category,
            "failed_stage": stage,
            "error": message,
            "details": details or {},
            "retries_used": retries_used,
            "auto_repairs": auto_repairs,
            "model_calls": model_calls,
            "cache_keys": cache_keys,
            "cache_hits": cache_hits,
            "checks": checks,
            "preserved_previous_release": preserved_release,
            "failed_artifacts_dir": str(failed_dir),
            "duration_s": duration_s,
            "peak_memory_mb": peak_mem_mb,
        }
        _atomic_write_json(failed_dir / "failure_diagnostics.json", diag)
        return diag


def run_level2_build(cfg: Level2BuildConfig) -> Dict[str, Any]:
    """Convenience single-map Level 2 build entry point."""
    orch = Level2Orchestrator(tools_bin_dir=cfg.tools_bin_dir)
    return orch.build_map(cfg)


def run_batch_builds(
    configs: Sequence[Level2BuildConfig],
    *,
    kpi_output_path: Optional[str | Path] = None,
    tools_bin_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Run a batch of Level 2 map builds and emit reports/batch_kpi.json."""
    orch = Level2Orchestrator(tools_bin_dir=tools_bin_dir)
    results: List[Dict[str, Any]] = []
    taxonomy: Dict[str, int] = {}

    for cfg in configs:
        res = orch.build_map(cfg)
        results.append(res)
        if res["status"] != "passed":
            cat = res.get("failure_category", "unknown")
            taxonomy[cat] = taxonomy.get(cat, 0) + 1

    total = len(results)
    passed = [r for r in results if r["status"] == "passed"]
    first_pass = [r for r in passed if r.get("first_pass", False)]
    unattended_offline = [r for r in passed if r.get("manual_layer_empty", True)]

    kpi = {
        "schema_version": 1,
        "total_maps": total,
        "success_count": len(passed),
        "failed_count": total - len(passed),
        "first_pass_count": len(first_pass),
        "first_pass_rate": round(len(first_pass) / total, 4) if total else 0.0,
        "unattended_offline_pass_count": len(unattended_offline),
        "unattended_offline_pass_rate": round(len(unattended_offline) / total, 4) if total else 0.0,
        "formal_publish_rate": 0.0,
        "runtime_acceptance_status": "pending_runtime_acceptance",
        "failure_taxonomy": taxonomy,
        "auto_repair_count": sum(int(r.get("auto_repairs", 0)) for r in results),
        "retry_count": sum(int(r.get("retries_used", 0)) for r in results),
        "model_calls": sum(int(r.get("model_calls", 0)) for r in results),
        "total_duration_s": round(sum(float(r.get("duration_s", 0.0)) for r in results), 4),
        "peak_memory_mb": max((float(r.get("peak_memory_mb", 0.0)) for r in results), default=0.0),
        "total_full_package_bytes": sum(int(r.get("full_package_size_bytes", 0)) for r in passed),
        "total_slim_package_bytes": sum(int(r.get("slim_package_size_bytes", 0)) for r in passed),
        "maps": results,
    }

    if kpi_output_path is not None:
        _atomic_write_json(Path(kpi_output_path), kpi)
    elif configs:
        default_kpi = Path(configs[0].workspace_dir).resolve() / "reports" / "batch_kpi.json"
        _atomic_write_json(default_kpi, kpi)

    return kpi


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="gs-sim Unattended Level 2 Offline Build Orchestrator")
    parser.add_argument("--map-id", required=True)
    parser.add_argument("--xodr", required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--release-root", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--asset-library", default=None)
    parser.add_argument("--tools-bin-dir", default=None)
    parser.add_argument("--revision", default="r1")
    parser.add_argument("--map-version", default="1.0.0")
    parser.add_argument("--tile-size", type=float, default=256.0)
    parser.add_argument("--map-seed", type=int, default=42)
    parser.add_argument("--surface-variant", type=int, default=0)
    parser.add_argument("--env-variant", type=int, default=0)
    parser.add_argument("--profile-preset", default="benchmark_3seg", choices=("benchmark_3seg", "m3_6seg"))
    parser.add_argument("--manual-delta", default=None)
    parser.add_argument("--frozen-decisions", default=None)
    parser.add_argument("--run-blender-stage", action="store_true")
    parser.add_argument("--blender-bin", default=None)
    parser.add_argument("--blender-dry-run", action="store_true")
    parser.add_argument("--kpi-out", default=None)
    args = parser.parse_args(argv)

    cfg = Level2BuildConfig(
        map_id=args.map_id,
        xodr_path=args.xodr,
        workspace_dir=args.workspace,
        release_root=args.release_root,
        cache_dir=args.cache_dir,
        asset_library_dir=args.asset_library,
        tools_bin_dir=args.tools_bin_dir,
        revision=args.revision,
        map_version=args.map_version,
        tile_size_m=args.tile_size,
        map_seed=args.map_seed,
        surface_variant=args.surface_variant,
        env_variant=args.env_variant,
        profile_preset=args.profile_preset,
        manual_delta_path=args.manual_delta,
        frozen_decisions_path=args.frozen_decisions,
        run_blender_stage=bool(args.run_blender_stage),
        blender_bin=args.blender_bin,
        blender_dry_run=bool(args.blender_dry_run),
    )
    kpi = run_batch_builds([cfg], kpi_output_path=args.kpi_out, tools_bin_dir=args.tools_bin_dir)
    print(json.dumps(kpi, indent=2))
    return 0 if kpi["failed_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
