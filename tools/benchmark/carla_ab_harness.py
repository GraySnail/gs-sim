#!/usr/bin/env python3
"""CARLA UE5 A/B Comparison & Config A/B/C Multi-Channel Bandwidth Harness for gs-sim.

Implements docs/performance-budget.md & docs/sensor-system.md:
  - Locked-metadata A/B comparison validation (CARLA commit hash, branch, map, trajectory,
    time of day, weather, camera calibration version, output channels, effective resolutions,
    hardware spec, and explicit unaligned differences list).
  - 7 mandatory visual focus areas:
      1. backlit_car_paint
      2. objects_behind_glass
      3. puddle_reflections
      4. night_traffic_signals
      5. distant_lane_markings
      6. fisheye_edge_distortion
      7. motion_temporal_stability
  - Separate Equal-Quality Performance Table and Equal-Budget Quality Table.
  - Exact Config A / B / C camera bandwidth calculator across RGB24, RGBA32, NV12, YUV420
    + 5 ground-truth channels (Depth R32F, Semantic R8_UINT, Instance R32_UINT,
    Optical Flow RG16F, Normal RGBA16F) with 10GbE / 25GbE / 100GbE feasibility checks
    and 60-second raw volume calculation.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Exact camera configurations (docs/sensor-system.md#输出规格与负载)
CAMERA_CONFIGS: Dict[str, Dict[str, Any]] = {
    "A": {
        "name": "Config A (Driving + Parking)",
        "perspective_count": 3,
        "perspective_res": (1920, 1080),
        "fisheye_count": 4,
        "fisheye_res": (1280, 1080),
        "pixels_per_group": 3 * 1920 * 1080 + 4 * 1280 * 1080,  # 11,750,400
    },
    "B": {
        "name": "Config B (7-Camera Perspective Surround)",
        "perspective_count": 7,
        "perspective_res": (1920, 1080),
        "fisheye_count": 0,
        "fisheye_res": (1280, 1080),
        "pixels_per_group": 7 * 1920 * 1080,  # 14,515,200
    },
    "C": {
        "name": "Config C (Full 7 Perspective + 4 Fisheye)",
        "perspective_count": 7,
        "perspective_res": (1920, 1080),
        "fisheye_count": 4,
        "fisheye_res": (1280, 1080),
        "pixels_per_group": 7 * 1920 * 1080 + 4 * 1280 * 1080,  # 20,044,800
    },
}

# Tightly-packed bytes per pixel (docs/performance-budget.md#多通道输出带宽)
COLOR_FORMATS_BPP: Dict[str, float] = {
    "RGB24": 3.0,
    "RGBA32": 4.0,
    "NV12": 1.5,
    "YUV420": 1.5,
}

# 5 Ground-Truth channels (total = 21 bytes/pixel; RGBA32 + 5 GT = 25 bytes/pixel)
GT_CHANNELS_BPP: Dict[str, float] = {
    "depth_r32f": 4.0,
    "semantic_r8_uint": 1.0,
    "instance_r32_uint": 4.0,
    "optical_flow_rg16f": 4.0,
    "normal_rgba16f": 8.0,
}

# Ethernet link line speeds in decimal Gbit/s and conservative 90% usable payload ceiling
LINK_RATES_GBPS: Dict[str, Tuple[float, float]] = {
    "10GbE": (10.0, 9.0),
    "25GbE": (25.0, 22.5),
    "100GbE": (100.0, 90.0),
}

# GPU per-stage frame budget targets in ms (docs/performance-budget.md#gpu-分项帧预算)
GPU_STAGE_BUDGETS_MS: Dict[int, Dict[str, float]] = {
    20: {
        "scene_update_culling": 1.5,
        "blas_tlas": 2.0,
        "shadows": 2.5,
        "perspective_geometry": 5.0,
        "fisheye_primary_ray": 4.0,
        "pbr_direct_lighting": 5.0,
        "ddgi_indirect_lighting": 3.0,
        "rt_reflections": 5.0,
        "denoising": 3.0,
        "distortion_isp": 1.5,
        "output_conversion": 1.5,
        "stage_sum_ms": 34.0,
        "margin_ms": 1.0,
        "avg_target_ceiling_ms": 35.0,
        "p99_target_ceiling_ms": 42.0,
        "period_ms": 50.0,
    },
    30: {
        "scene_update_culling": 1.0,
        "blas_tlas": 1.5,
        "shadows": 1.5,
        "perspective_geometry": 3.5,
        "fisheye_primary_ray": 3.0,
        "pbr_direct_lighting": 3.0,
        "ddgi_indirect_lighting": 2.0,
        "rt_reflections": 3.0,
        "denoising": 2.0,
        "distortion_isp": 1.5,
        "output_conversion": 1.0,
        "stage_sum_ms": 23.0,
        "margin_ms": 0.0,
        "avg_target_ceiling_ms": 23.0,
        "p99_target_ceiling_ms": 28.0,
        "period_ms": 33.3333,
    },
}

# 7 mandatory visual focus areas (docs/performance-budget.md#与-carla-ue5-的对照方法)
VISUAL_FOCUS_AREAS: Tuple[str, ...] = (
    "backlit_car_paint",
    "objects_behind_glass",
    "puddle_reflections",
    "night_traffic_signals",
    "distant_lane_markings",
    "fisheye_edge_distortion",
    "motion_temporal_stability",
)

_HEX_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")


def evaluate_link_feasibility(gbps: float) -> Dict[str, str]:
    """Classify decimal Gbit/s payload against 10GbE, 25GbE, and 100GbE links."""
    out: Dict[str, str] = {}
    for link_name, (line_rate, headroom_ceiling) in LINK_RATES_GBPS.items():
        if gbps > line_rate:
            out[link_name] = "exceeds_line_rate"
        elif gbps > headroom_ceiling:
            out[link_name] = "marginal_no_headroom"
        else:
            out[link_name] = "feasible"
    return out


def compute_config_bandwidth(
    config_id: str,
    *,
    color_format: str = "RGB24",
    include_all_5_gt: bool = False,
    gt_channels: Optional[Sequence[str]] = None,
    hz_list: Sequence[int] = (20, 30),
    duration_s: float = 60.0,
) -> Dict[str, Any]:
    """Compute exact decimal GB/s, Gbit/s, per-group bytes, 60s raw volume, and link feasibility."""
    if config_id not in CAMERA_CONFIGS:
        raise ValueError(f"Unknown camera config '{config_id}'; expected one of {sorted(CAMERA_CONFIGS)}")
    if color_format not in COLOR_FORMATS_BPP:
        raise ValueError(f"Unknown color format '{color_format}'; expected one of {sorted(COLOR_FORMATS_BPP)}")

    cfg = CAMERA_CONFIGS[config_id]
    px_per_group = int(cfg["pixels_per_group"])
    bpp = float(COLOR_FORMATS_BPP[color_format])

    selected_gt: List[str] = []
    if include_all_5_gt:
        selected_gt = list(GT_CHANNELS_BPP.keys())
    elif gt_channels:
        for ch in gt_channels:
            if ch not in GT_CHANNELS_BPP:
                raise ValueError(f"Unknown GT channel '{ch}'")
            selected_gt.append(ch)
    gt_bpp = sum(GT_CHANNELS_BPP[ch] for ch in selected_gt)
    total_bpp = bpp + gt_bpp
    bytes_per_group = int(round(px_per_group * total_bpp))

    rates: Dict[str, Any] = {}
    for hz in hz_list:
        bytes_per_sec = bytes_per_group * float(hz)
        gb_per_sec = bytes_per_sec / 1e9  # Decimal GB/s per docs/performance-budget.md
        gbit_per_sec = (bytes_per_sec * 8.0) / 1e9  # Decimal Gbit/s
        mpx_per_sec = (px_per_group * float(hz)) / 1e6
        vol_gb = (bytes_per_sec * float(duration_s)) / 1e9
        rates[f"{hz}Hz"] = {
            "hz": int(hz),
            "mpixels_per_sec": round(mpx_per_sec, 2),
            "gb_per_sec": round(gb_per_sec, 3),
            "gbit_per_sec": round(gbit_per_sec, 2),
            "volume_gb_for_duration": round(vol_gb, 3),
            "duration_s": float(duration_s),
            "link_feasibility": evaluate_link_feasibility(gbit_per_sec),
        }

    return {
        "config_id": config_id,
        "config_name": cfg["name"],
        "perspective_count": cfg["perspective_count"],
        "fisheye_count": cfg["fisheye_count"],
        "pixels_per_group": px_per_group,
        "color_format": color_format,
        "gt_channels": selected_gt,
        "bytes_per_pixel": total_bpp,
        "bytes_per_group": bytes_per_group,
        "rates": rates,
    }


def compute_bandwidth_matrix(hz_list: Sequence[int] = (20, 30)) -> Dict[str, Any]:
    """Compute complete Config A/B/C bandwidth tables across all 4 color formats + 5 GT channels."""
    matrix: Dict[str, Any] = {}
    for cfg_id in ("A", "B", "C"):
        color_rows = {}
        for fmt in ("RGB24", "RGBA32", "NV12", "YUV420"):
            color_rows[fmt] = compute_config_bandwidth(cfg_id, color_format=fmt, hz_list=hz_list)
        gt_rows = {}
        for gt_name, gt_bpp in GT_CHANNELS_BPP.items():
            px = int(CAMERA_CONFIGS[cfg_id]["pixels_per_group"])
            gt_rates = {}
            for hz in hz_list:
                bps = px * gt_bpp * float(hz)
                gt_rates[f"{hz}Hz"] = {
                    "gb_per_sec": round(bps / 1e9, 3),
                    "gbit_per_sec": round((bps * 8.0) / 1e9, 2),
                }
            gt_rows[gt_name] = {"bytes_per_pixel": gt_bpp, "rates": gt_rates}
        full_rgba32_5gt = compute_config_bandwidth(
            cfg_id, color_format="RGBA32", include_all_5_gt=True, hz_list=hz_list
        )
        matrix[cfg_id] = {
            "pixels_per_group": CAMERA_CONFIGS[cfg_id]["pixels_per_group"],
            "color_formats": color_rows,
            "gt_channels": gt_rows,
            "rgba32_plus_5gt": full_rgba32_5gt,
        }
    return matrix


# ---------------------------------------------------------------------------
# Locked-Metadata CARLA UE5 vs gs-sim A/B Comparison
# ---------------------------------------------------------------------------

@dataclass
class LockedABMetadata:
    carla_repo: str
    carla_branch: str
    carla_commit_hash: str
    gs_sim_commit_hash: str
    map_id: str
    trajectory_id: str
    time_of_day: str
    weather_preset: str
    camera_config_id: str
    camera_calibration_version: str
    output_channels: List[str]
    effective_resolutions: Dict[str, List[int]]
    hardware_spec: str
    unaligned_differences: List[str] = field(default_factory=list)


def validate_locked_metadata(
    meta_a: LockedABMetadata,
    meta_b: Optional[LockedABMetadata] = None,
) -> Tuple[bool, List[str]]:
    """Validate that locked A/B metadata is complete, has valid commit hashes, and matches between A & B."""
    errors: List[str] = []

    def _check_single(label: str, m: LockedABMetadata) -> None:
        if not _HEX_SHA_RE.match(m.carla_commit_hash or ""):
            errors.append(f"{label}: invalid carla_commit_hash {m.carla_commit_hash!r} (must be 7-40 hex SHA)")
        if not _HEX_SHA_RE.match(m.gs_sim_commit_hash or ""):
            errors.append(f"{label}: invalid gs_sim_commit_hash {m.gs_sim_commit_hash!r}")
        for fname in (
            "carla_repo",
            "carla_branch",
            "map_id",
            "trajectory_id",
            "time_of_day",
            "weather_preset",
            "camera_calibration_version",
            "hardware_spec",
        ):
            if not str(getattr(m, fname, "")).strip():
                errors.append(f"{label}: missing required locked field '{fname}'")
        if m.camera_config_id not in CAMERA_CONFIGS:
            errors.append(f"{label}: invalid camera_config_id {m.camera_config_id!r}")
        if not m.output_channels:
            errors.append(f"{label}: output_channels must be non-empty")
        if not m.effective_resolutions:
            errors.append(f"{label}: effective_resolutions must be non-empty")

    _check_single("system_a", meta_a)
    if meta_b is not None:
        _check_single("system_b", meta_b)
        locked_compare_fields = (
            "carla_commit_hash",
            "map_id",
            "trajectory_id",
            "time_of_day",
            "weather_preset",
            "camera_config_id",
            "camera_calibration_version",
            "output_channels",
            "effective_resolutions",
            "hardware_spec",
        )
        for f in locked_compare_fields:
            va = getattr(meta_a, f)
            vb = getattr(meta_b, f)
            if va != vb:
                errors.append(f"Locked metadata mismatch on '{f}': A={va!r} vs B={vb!r}")

    return (len(errors) == 0), errors


def generate_ab_comparison_report(
    *,
    meta_gs_sim: LockedABMetadata,
    meta_carla_ue5: LockedABMetadata,
    equal_quality_perf: Dict[str, Dict[str, Any]],
    equal_budget_quality: Dict[str, Dict[str, Any]],
    target_hz: int = 30,
) -> Dict[str, Any]:
    """Generate a structured, locked-metadata A/B comparison report with both required tables
    and full Config A/B/C bandwidth & link feasibility analysis."""
    lock_ok, lock_errors = validate_locked_metadata(meta_gs_sim, meta_carla_ue5)
    if not lock_ok:
        raise ValueError("Locked A/B metadata check failed: " + "; ".join(lock_errors))

    # Verify all 7 visual focus areas are present for both engines in equal-budget quality table
    missing_focus: List[str] = []
    for engine_key in ("gs_sim", "carla_ue5"):
        scores = equal_budget_quality.get(engine_key, {}).get("focus_area_scores", {})
        for area in VISUAL_FOCUS_AREAS:
            if area not in scores:
                missing_focus.append(f"{engine_key}.{area}")
    if missing_focus:
        raise ValueError(f"Missing mandatory visual focus area scores: {missing_focus}")

    gpu_budget = GPU_STAGE_BUDGETS_MS.get(target_hz, GPU_STAGE_BUDGETS_MS[30])

    # Build Equal-Quality Performance Table
    eq_perf_rows: List[Dict[str, Any]] = []
    for engine_key, label in (("gs_sim", "gs-sim"), ("carla_ue5", "CARLA UE5")):
        m = equal_quality_perf[engine_key]
        avg_ms = float(m["avg_frame_ms"])
        p95_ms = float(m["p95_frame_ms"])
        p99_ms = float(m["p99_frame_ms"])
        achieved_hz = round(1000.0 / avg_ms, 2) if avg_ms > 0 else 0.0
        eq_perf_rows.append(
            {
                "engine": label,
                "quality_tier": m.get("quality_tier", "matched_reference"),
                "avg_frame_ms": round(avg_ms, 2),
                "p95_frame_ms": round(p95_ms, 2),
                "p99_frame_ms": round(p99_ms, 2),
                "achieved_hz": achieved_hz,
                "vram_peak_gb": round(float(m.get("vram_peak_gb", 0.0)), 2),
                "meets_avg_budget": avg_ms <= gpu_budget["avg_target_ceiling_ms"],
                "meets_p99_budget": p99_ms <= gpu_budget["p99_target_ceiling_ms"],
            }
        )

    # Build Equal-Budget Quality Table across all 7 focus areas
    eq_qual_rows: List[Dict[str, Any]] = []
    for engine_key, label in (("gs_sim", "gs-sim"), ("carla_ue5", "CARLA UE5")):
        q = equal_budget_quality[engine_key]
        area_scores = {a: round(float(q["focus_area_scores"][a]), 3) for a in VISUAL_FOCUS_AREAS}
        mean_score = round(sum(area_scores.values()) / len(VISUAL_FOCUS_AREAS), 3)
        eq_qual_rows.append(
            {
                "engine": label,
                "frame_budget_ms": round(float(q.get("frame_budget_ms", gpu_budget["period_ms"])), 2),
                "focus_area_scores": area_scores,
                "mean_visual_score": mean_score,
                "photorealism_review_status": q.get("photorealism_review_status", "pending_human_review"),
            }
        )

    return {
        "schema_version": 1,
        "report_type": "carla_ue5_ab_comparison",
        "locked_metadata": asdict(meta_gs_sim),
        "unaligned_differences": sorted(
            set(meta_gs_sim.unaligned_differences) | set(meta_carla_ue5.unaligned_differences)
        ),
        "visual_focus_areas": list(VISUAL_FOCUS_AREAS),
        "target_hz": target_hz,
        "gpu_stage_budget_ms": gpu_budget,
        "equal_quality_performance_table": eq_perf_rows,
        "equal_budget_quality_table": eq_qual_rows,
        "bandwidth_matrix": compute_bandwidth_matrix(hz_list=(20, 30)),
    }


def render_markdown_report(report: Dict[str, Any]) -> str:
    """Render a clean Markdown report from a generated A/B comparison JSON object."""
    meta = report["locked_metadata"]
    lines = [
        "# gs-sim vs CARLA UE5 A/B Comparison & Bandwidth Report",
        "",
        "## Locked Experiment Metadata",
        f"- **CARLA Repo / Branch / Commit**: `{meta['carla_repo']}` (`{meta['carla_branch']}` @ `{meta['carla_commit_hash']}`)",
        f"- **gs-sim Commit**: `{meta['gs_sim_commit_hash']}`",
        f"- **Map / Trajectory**: `{meta['map_id']}` / `{meta['trajectory_id']}`",
        f"- **Time / Weather**: `{meta['time_of_day']}` / `{meta['weather_preset']}`",
        f"- **Camera Config / Calibration**: `Config {meta['camera_config_id']}` (`{meta['camera_calibration_version']}`)",
        f"- **Hardware**: `{meta['hardware_spec']}`",
        "",
        "## Table 1: Equal-Quality Performance Comparison",
        "| Engine | Avg (ms) | P95 (ms) | P99 (ms) | Achieved Hz | VRAM (GB) | Meets Avg | Meets P99 |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in report["equal_quality_performance_table"]:
        lines.append(
            f"| {r['engine']} | {r['avg_frame_ms']} | {r['p95_frame_ms']} | {r['p99_frame_ms']} | "
            f"{r['achieved_hz']} | {r['vram_peak_gb']} | {r['meets_avg_budget']} | {r['meets_p99_budget']} |"
        )

    lines.extend(
        [
            "",
            "## Table 2: Equal-Budget Quality Comparison (7 Mandatory Visual Focus Areas)",
            "| Engine | Budget (ms) | " + " | ".join(VISUAL_FOCUS_AREAS) + " | Mean |",
            "|---|---:|" + "---:|" * (len(VISUAL_FOCUS_AREAS) + 1),
        ]
    )
    for r in report["equal_budget_quality_table"]:
        scores = " | ".join(str(r["focus_area_scores"][a]) for a in VISUAL_FOCUS_AREAS)
        lines.append(f"| {r['engine']} | {r['frame_budget_ms']} | {scores} | {r['mean_visual_score']} |")

    lines.extend(
        [
            "",
            "## Table 3: Config A/B/C Multi-Channel Bandwidth & Link Feasibility",
            "| Config | Format | B/px | 20 Hz GB/s (Gbit/s) | 30 Hz GB/s (Gbit/s) | 10GbE @ 30Hz | 25GbE @ 30Hz |",
            "|---|---|---:|---:|---:|---|---|",
        ]
    )
    bm = report["bandwidth_matrix"]
    for cid in ("A", "B", "C"):
        for fmt in ("RGB24", "RGBA32", "NV12", "YUV420"):
            row = bm[cid]["color_formats"][fmt]
            r20, r30 = row["rates"]["20Hz"], row["rates"]["30Hz"]
            lines.append(
                f"| {cid} | {fmt} | {row['bytes_per_pixel']} | "
                f"{r20['gb_per_sec']} ({r20['gbit_per_sec']}) | "
                f"{r30['gb_per_sec']} ({r30['gbit_per_sec']}) | "
                f"{r30['link_feasibility']['10GbE']} | {r30['link_feasibility']['25GbE']} |"
            )
        full = bm[cid]["rgba32_plus_5gt"]
        r20, r30 = full["rates"]["20Hz"], full["rates"]["30Hz"]
        lines.append(
            f"| {cid} | RGBA32+5GT | {full['bytes_per_pixel']} | "
            f"{r20['gb_per_sec']} ({r20['gbit_per_sec']}) | "
            f"{r30['gb_per_sec']} ({r30['gbit_per_sec']}) | "
            f"{r30['link_feasibility']['10GbE']} | {r30['link_feasibility']['25GbE']} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="gs-sim CARLA UE5 A/B Comparison & Config A/B/C Bandwidth Harness"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bw = sub.add_parser("bandwidth", help="Compute Config A/B/C bandwidth & link feasibility matrix")
    p_bw.add_argument("--config", choices=("A", "B", "C", "all"), default="all")
    p_bw.add_argument("--out", default=None)

    p_ab = sub.add_parser("ab-report", help="Generate locked-metadata A/B report from JSON spec")
    p_ab.add_argument("--spec", required=True)
    p_ab.add_argument("--out-json", default=None)
    p_ab.add_argument("--out-md", default=None)

    args = parser.parse_args(argv)
    if args.cmd == "bandwidth":
        mat = compute_bandwidth_matrix()
        out_obj = mat if args.config == "all" else {args.config: mat[args.config]}
        txt = json.dumps(out_obj, indent=2) + "\n"
        if args.out:
            Path(args.out).write_text(txt, encoding="utf-8")
        else:
            print(txt)
        return 0

    if args.cmd == "ab-report":
        spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
        meta_a = LockedABMetadata(**spec["meta_gs_sim"])
        meta_b = LockedABMetadata(**spec["meta_carla_ue5"])
        rep = generate_ab_comparison_report(
            meta_gs_sim=meta_a,
            meta_carla_ue5=meta_b,
            equal_quality_perf=spec["equal_quality_perf"],
            equal_budget_quality=spec["equal_budget_quality"],
            target_hz=int(spec.get("target_hz", 30)),
        )
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        if args.out_md:
            Path(args.out_md).write_text(render_markdown_report(rep), encoding="utf-8")
        if not args.out_json and not args.out_md:
            print(json.dumps(rep, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
