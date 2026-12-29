#!/usr/bin/env python3
"""Deterministic 4-Scale Road Surface, Cross-Seam Crack, Environment Auto-Placement,
and Optional Manual Delta Overlay Engine for gs-sim Level 2 map generation.

Implements docs/ai-agent-blender-map-pipeline.md & docs/map-toolchain-development-plan.md:
  - Deterministic RNG strictly keyed on:
      (map_id, map_seed, paving_segment_id, effect_class, candidate_slot, variant)
    Independent streams for base, cracks, patches, marking_wear, buildings, vegetation,
    lamps, and manholes — strictly decoupled from run.seed, tile ID, and job order.
  - 4 road condition profiles (New, Normal, Local Aging, Resurfaced) with exact
    calibration caps (New: 0 cracks / 0% patch; Normal: 0-3 cracks / <=3% patch;
    Local Aging: 2-8 cracks / <=12% patch; Resurfaced: 0-2 cracks / explicit zone).
  - Exact 600 m cross-tile benchmark spec:
      * 3-segment baseline: 0-180m New, 180-420m Normal, 420-600m Local Aging
      * Optional M3 6-segment profile: 0-100 New, 100-250 Normal, 250-350 Normal,
        350-450 Local Aging, 450-550 Resurfaced, 550-600 Normal
      * Fixed test main crack from s=255.4 m to s=257.1 m crossing the 256 m tile seam,
        computed in continuous road (s, t) domain FIRST and then distributed/clipped to
        tiles so path ID, width, tangents, and ENU coordinates are 100% bit-identical
        regardless of tile size (256m vs 128m) or job execution order.
  - Strict marking protection mask enforcement (0 unauthorized cracks/patches inside
    stop lines, crosswalks, or critical lane markings).
  - Optional manual edit layer overlay (editor/modifications/manual_delta.json)
    supporting fixed ENU buildings + road-anchored (road_id, s, t, h, heading)
    streetlamps, reserved-space registration before auto-placement, and conflict
    manifest logging when anchors vanish or fall out of range.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ALGO_VERSION = "1.0.0"

EFFECT_CLASSES: Tuple[str, ...] = (
    "base",
    "cracks",
    "patches",
    "marking_wear",
    "buildings",
    "vegetation",
    "lamps",
    "manholes",
)

SURFACE_EFFECT_CLASSES = frozenset({"base", "cracks", "patches", "marking_wear"})
NON_SURFACE_EFFECT_CLASSES = frozenset({"buildings", "vegetation", "lamps", "manholes"})

ROAD_PROFILES: Tuple[str, ...] = ("New", "Normal", "Local Aging", "Resurfaced")

# First-round calibration caps per single lane per 100 m (docs/ai-agent-blender-map-pipeline.md)
CALIBRATION_PROFILES: Dict[str, Dict[str, Any]] = {
    "New": {
        "min_cracks_per_100m_lane": 0,
        "max_cracks_per_100m_lane": 0,
        "max_patch_coverage_ratio": 0.0,
        "wheel_track_strength": 0.05,
        "tonal_variation": 0.04,
        "roughness_range": [0.58, 0.66],
        "aggregate_grain_scale_m": 0.012,
        "allow_alligator_crack": False,
        "focus": "grain, paver streaks, subtle tonal shift",
    },
    "Normal": {
        "min_cracks_per_100m_lane": 0,
        "max_cracks_per_100m_lane": 3,
        "max_patch_coverage_ratio": 0.03,
        "wheel_track_strength": 0.28,
        "tonal_variation": 0.10,
        "roughness_range": [0.50, 0.74],
        "aggregate_grain_scale_m": 0.015,
        "allow_alligator_crack": False,
        "focus": "intermittent wheel tracks, isolated short cracks, small local repairs",
    },
    "Local Aging": {
        "min_cracks_per_100m_lane": 2,
        "max_cracks_per_100m_lane": 8,
        "max_patch_coverage_ratio": 0.12,
        "wheel_track_strength": 0.45,
        "tonal_variation": 0.18,
        "roughness_range": [0.46, 0.84],
        "aggregate_grain_scale_m": 0.018,
        "allow_alligator_crack": True,
        "focus": "local patchy wear while preserving intact road areas",
    },
    "Resurfaced": {
        "min_cracks_per_100m_lane": 0,
        "max_cracks_per_100m_lane": 2,
        "max_patch_coverage_ratio": 0.25,  # explicit resurfaced zone cap
        "wheel_track_strength": 0.15,
        "tonal_variation": 0.12,
        "roughness_range": [0.54, 0.70],
        "aggregate_grain_scale_m": 0.013,
        "allow_alligator_crack": False,
        "focus": "new/old material seam, milled edge, tar seal",
    },
}

# 8-point Gauss-Legendre quadrature for exact clothoid spiral integration
_GL_NODES = (
    -0.96028985649753623,
    -0.79666647741362674,
    -0.52553240991632899,
    -0.18343464249564980,
    0.18343464249564980,
    0.52553240991632899,
    0.79666647741362674,
    0.96028985649753623,
)
_GL_WEIGHTS = (
    0.10122853629037626,
    0.22238103445337447,
    0.31370664587788729,
    0.36268378337836198,
    0.36268378337836198,
    0.31370664587788729,
    0.22238103445337447,
    0.10122853629037626,
)


def derive_deterministic_seed(
    map_id: str,
    map_seed: int,
    paving_segment_id: str,
    effect_class: str,
    candidate_slot: int | str,
    variant: int | str,
    algo_version: str = ALGO_VERSION,
) -> int:
    """Derive a stable 64-bit deterministic RNG seed strictly independent of run.seed,
    tile ID, thread order, and job execution order."""
    if effect_class not in EFFECT_CLASSES:
        raise ValueError(
            f"Invalid effect_class {effect_class!r}; expected one of {EFFECT_CLASSES}"
        )
    key_payload = json.dumps(
        [
            str(algo_version),
            str(map_id),
            int(map_seed),
            str(paving_segment_id),
            str(effect_class),
            str(candidate_slot),
            str(variant),
        ],
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(key_payload).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def _rng_for(
    map_id: str,
    map_seed: int,
    paving_segment_id: str,
    effect_class: str,
    candidate_slot: int | str,
    variant: int | str,
) -> random.Random:
    return random.Random(
        derive_deterministic_seed(
            map_id=map_id,
            map_seed=map_seed,
            paving_segment_id=paving_segment_id,
            effect_class=effect_class,
            candidate_slot=candidate_slot,
            variant=variant,
        )
    )


# ---------------------------------------------------------------------------
# Pure-Python analytical OpenDRIVE evaluator (exact parity with map_converter)
# ---------------------------------------------------------------------------

def _eval_cubic(
    polys: Sequence[Tuple[float, float, float, float, float]],
    s: float,
    default: float = 0.0,
) -> float:
    if not polys:
        return default
    active = polys[0]
    for p in polys:
        if p[0] <= s + 1e-9:
            active = p
        else:
            break
    s0, a, b, c, d = active
    ds = s - s0
    return a + ds * (b + ds * (c + ds * d))


def parse_xodr_roads(xodr_path: Path) -> Dict[int, Dict[str, Any]]:
    """Parse OpenDRIVE (.xodr) road planView, elevation, superelevation, lanes, and bridges."""
    tree = ET.parse(xodr_path)
    root = tree.getroot()
    roads: Dict[int, Dict[str, Any]] = {}
    for r in root.findall("road"):
        road_id = int(r.attrib["id"])
        length = float(r.attrib["length"])
        junction_id = int(r.attrib.get("junction", "-1"))
        geoms: List[Dict[str, Any]] = []
        pv = r.find("planView")
        if pv is not None:
            for g in pv.findall("geometry"):
                gd: Dict[str, Any] = {
                    "s": float(g.attrib["s"]),
                    "x": float(g.attrib["x"]),
                    "y": float(g.attrib["y"]),
                    "hdg": float(g.attrib["hdg"]),
                    "length": float(g.attrib["length"]),
                }
                if g.find("line") is not None:
                    gd["type"] = "line"
                elif g.find("arc") is not None:
                    gd["type"] = "arc"
                    gd["curvature"] = float(g.find("arc").attrib["curvature"])
                elif g.find("spiral") is not None:
                    sp = g.find("spiral")
                    gd["type"] = "spiral"
                    gd["curvStart"] = float(sp.attrib["curvStart"])
                    gd["curvEnd"] = float(sp.attrib["curvEnd"])
                elif g.find("poly3") is not None:
                    p3 = g.find("poly3")
                    gd["type"] = "poly3"
                    gd.update({k: float(p3.attrib.get(k, 0.0)) for k in ("a", "b", "c", "d")})
                elif g.find("paramPoly3") is not None:
                    pp = g.find("paramPoly3")
                    gd["type"] = "paramPoly3"
                    gd.update(
                        {
                            k: float(pp.attrib.get(k, 0.0))
                            for k in ("aU", "bU", "cU", "dU", "aV", "bV", "cV", "dV")
                        }
                    )
                    gd["pRange"] = pp.attrib.get("pRange", "normalized")
                geoms.append(gd)
        geoms.sort(key=lambda x: x["s"])

        elevs = []
        ep = r.find("elevationProfile")
        if ep is not None:
            for el in ep.findall("elevation"):
                elevs.append(
                    (
                        float(el.attrib["s"]),
                        float(el.attrib["a"]),
                        float(el.attrib["b"]),
                        float(el.attrib["c"]),
                        float(el.attrib["d"]),
                    )
                )
        elevs.sort(key=lambda x: x[0])

        superelevs = []
        lp = r.find("lateralProfile")
        if lp is not None:
            for se in lp.findall("superelevation"):
                superelevs.append(
                    (
                        float(se.attrib["s"]),
                        float(se.attrib["a"]),
                        float(se.attrib["b"]),
                        float(se.attrib["c"]),
                        float(se.attrib["d"]),
                    )
                )
        superelevs.sort(key=lambda x: x[0])

        lane_offsets = []
        lane_sections = []
        lanes_el = r.find("lanes")
        if lanes_el is not None:
            for lo in lanes_el.findall("laneOffset"):
                lane_offsets.append(
                    (
                        float(lo.attrib["s"]),
                        float(lo.attrib["a"]),
                        float(lo.attrib["b"]),
                        float(lo.attrib["c"]),
                        float(lo.attrib["d"]),
                    )
                )
            lane_offsets.sort(key=lambda x: x[0])
            for ls in lanes_el.findall("laneSection"):
                sec: Dict[str, Any] = {"s": float(ls.attrib["s"]), "left": [], "right": []}
                for side_name in ("left", "right"):
                    side_el = ls.find(side_name)
                    if side_el is None:
                        continue
                    for ln in side_el.findall("lane"):
                        widths = sorted(
                            (
                                float(w.attrib["sOffset"]),
                                float(w.attrib["a"]),
                                float(w.attrib["b"]),
                                float(w.attrib["c"]),
                                float(w.attrib["d"]),
                            )
                            for w in ln.findall("width")
                        )
                        borders = sorted(
                            (
                                float(b.attrib["sOffset"]),
                                float(b.attrib["a"]),
                                float(b.attrib["b"]),
                                float(b.attrib["c"]),
                                float(b.attrib["d"]),
                            )
                            for b in ln.findall("border")
                        )
                        sec[side_name].append(
                            {
                                "id": int(ln.attrib["id"]),
                                "type": ln.attrib.get("type", "none"),
                                "widths": widths,
                                "borders": borders,
                            }
                        )
                sec["left"].sort(key=lambda x: x["id"])
                sec["right"].sort(key=lambda x: -x["id"])
                lane_sections.append(sec)
        lane_sections.sort(key=lambda x: x["s"])

        bridges = []
        objs = r.find("objects")
        if objs is not None:
            for br in objs.findall("bridge"):
                bridges.append((float(br.attrib["s"]), float(br.attrib["length"])))

        roads[road_id] = {
            "id": road_id,
            "name": r.attrib.get("name", f"Road_{road_id}"),
            "length": length,
            "junction_id": junction_id,
            "geoms": geoms,
            "elevs": elevs,
            "superelevs": superelevs,
            "lane_offsets": lane_offsets,
            "lane_sections": lane_sections,
            "bridges": bridges,
            "mode": "xodr",
        }
    return roads


def load_roads_from_network_json(road_net: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    """Fallback road evaluator from roads/road_network.json reference lines when .xodr is absent."""
    roads: Dict[int, Dict[str, Any]] = {}
    for r in road_net.get("roads", []):
        rid = int(r["id"])
        ref = sorted(r.get("reference_line", []), key=lambda p: float(p["s"]))
        roads[rid] = {
            "id": rid,
            "name": r.get("name", f"Road_{rid}"),
            "length": float(r["length"]),
            "junction_id": int(r.get("junction_id", -1)),
            "reference_line": ref,
            "lane_sections": r.get("lane_sections", []),
            "bridges": [],
            "mode": "network_json",
        }
    return roads


def eval_ref_pose(road: Dict[str, Any], s: float) -> Tuple[float, float, float, float, float, int]:
    """Return (x, y, z, hdg, superelevation, elevation_layer) at station s."""
    s = max(0.0, min(float(road["length"]), float(s)))
    if road.get("mode") == "network_json":
        ref = road["reference_line"]
        if not ref:
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0
        if s <= ref[0]["s"]:
            p = ref[0]
            return p["x"], p["y"], p["z"], p["hdg"], p.get("superelevation", 0.0), int(p.get("elevation_layer", 0))
        for i in range(len(ref) - 1):
            p0, p1 = ref[i], ref[i + 1]
            if p0["s"] <= s <= p1["s"] + 1e-9:
                span = max(1e-9, p1["s"] - p0["s"])
                u = max(0.0, min(1.0, (s - p0["s"]) / span))
                x = p0["x"] + u * (p1["x"] - p0["x"])
                y = p0["y"] + u * (p1["y"] - p0["y"])
                z = p0["z"] + u * (p1["z"] - p0["z"])
                hdg = p0["hdg"] + u * (p1["hdg"] - p0["hdg"])
                se = p0.get("superelevation", 0.0) + u * (p1.get("superelevation", 0.0) - p0.get("superelevation", 0.0))
                layer = int(p0.get("elevation_layer", 0))
                return x, y, z, hdg, se, layer
        p = ref[-1]
        return p["x"], p["y"], p["z"], p["hdg"], p.get("superelevation", 0.0), int(p.get("elevation_layer", 0))

    geoms = road["geoms"]
    g = geoms[0]
    for cand in geoms:
        if cand["s"] <= s + 1e-9:
            g = cand
        else:
            break
    ds = max(0.0, min(g["length"], s - g["s"]))
    x0, y0, hdg0 = g["x"], g["y"], g["hdg"]
    gtype = g["type"]

    if gtype == "line":
        x = x0 + ds * math.cos(hdg0)
        y = y0 + ds * math.sin(hdg0)
        hdg = hdg0
    elif gtype == "arc":
        k = g["curvature"]
        if abs(k) < 1e-12:
            x = x0 + ds * math.cos(hdg0)
            y = y0 + ds * math.sin(hdg0)
            hdg = hdg0
        else:
            th = hdg0 + k * ds
            x = x0 + (math.sin(th) - math.sin(hdg0)) / k
            y = y0 + (math.cos(hdg0) - math.cos(th)) / k
            hdg = th
    elif gtype == "spiral":
        c0, c1 = g["curvStart"], g["curvEnd"]
        k_dot = (c1 - c0) / g["length"] if g["length"] > 1e-12 else 0.0
        subs = max(1, int(math.ceil(ds / 5.0)))
        h = ds / subs
        dx = dy = 0.0
        for seg in range(subs):
            mid = (seg + 0.5) * h
            half = 0.5 * h
            for node, wt in zip(_GL_NODES, _GL_WEIGHTS):
                u = mid + half * node
                th = hdg0 + c0 * u + 0.5 * k_dot * u * u
                w = half * wt
                dx += w * math.cos(th)
                dy += w * math.sin(th)
        x = x0 + dx
        y = y0 + dy
        hdg = hdg0 + c0 * ds + 0.5 * k_dot * ds * ds
    elif gtype == "poly3":
        u = ds
        v = g["a"] + u * (g["b"] + u * (g["c"] + u * g["d"]))
        dv = g["b"] + u * (2.0 * g["c"] + 3.0 * g["d"] * u)
        x = x0 + u * math.cos(hdg0) - v * math.sin(hdg0)
        y = y0 + u * math.sin(hdg0) + v * math.cos(hdg0)
        hdg = hdg0 + math.atan2(dv, 1.0)
    else:  # paramPoly3
        p = ds if g.get("pRange") == "arcLength" else (ds / g["length"] if g["length"] > 1e-12 else 0.0)
        u = g["aU"] + p * (g["bU"] + p * (g["cU"] + p * g["dU"]))
        v = g["aV"] + p * (g["bV"] + p * (g["cV"] + p * g["dV"]))
        du = g["bU"] + p * (2.0 * g["cU"] + 3.0 * g["dU"] * p)
        dv = g["bV"] + p * (2.0 * g["cV"] + 3.0 * g["dV"] * p)
        x = x0 + u * math.cos(hdg0) - v * math.sin(hdg0)
        y = y0 + u * math.sin(hdg0) + v * math.cos(hdg0)
        hdg = hdg0 + math.atan2(dv, du)

    z = _eval_cubic(road["elevs"], s, 0.0)
    se = _eval_cubic(road["superelevs"], s, 0.0)
    on_bridge = any(bs - 1e-6 <= s <= bs + bl + 1e-6 for bs, bl in road.get("bridges", []))
    layer = 1 if (on_bridge or z > 3.0) else 0
    return x, y, z, hdg, se, layer


def eval_road_point(
    road: Dict[str, Any],
    s: float,
    t: float,
    h: float = 0.0,
) -> Tuple[Tuple[float, float, float], float, int]:
    """Evaluate exact ENU (x, y, z), reference heading, and elevation layer at (s, t, h)."""
    x0, y0, z0, hdg, se, layer = eval_ref_pose(road, s)
    nx = -math.sin(hdg)
    ny = math.cos(hdg)
    cphi = math.cos(se)
    sphi = math.sin(se)
    pt = (
        x0 + (t * cphi - h * sphi) * nx,
        y0 + (t * cphi - h * sphi) * ny,
        z0 + t * sphi + h * cphi,
    )
    return pt, hdg, layer


def eval_driving_lanes(road: Dict[str, Any], s: float) -> List[Dict[str, Any]]:
    """Return list of driving lane intervals (lane_id, t_in, t_out, t_mid, width) at station s."""
    if road.get("mode") == "network_json":
        return [
            {"lane_id": 1, "t_in": 0.0, "t_out": 3.5, "t_mid": 1.75, "width": 3.5},
            {"lane_id": -1, "t_in": 0.0, "t_out": -3.5, "t_mid": -1.75, "width": 3.5},
        ]

    lane_off = _eval_cubic(road.get("lane_offsets", []), s, 0.0)
    sections = road.get("lane_sections", [])
    if not sections:
        return []
    sec = sections[0]
    for cand in sections:
        if cand["s"] <= s + 1e-9:
            sec = cand
        else:
            break
    ds_sec = max(0.0, s - sec["s"])

    driving: List[Dict[str, Any]] = []
    for side, sign in (("left", 1.0), ("right", -1.0)):
        t_curr = lane_off
        for ln in sec[side]:
            t_in = t_curr
            if ln["borders"]:
                t_out = _eval_cubic(ln["borders"], ds_sec, t_in)
            elif ln["widths"]:
                w = max(0.0, _eval_cubic(ln["widths"], ds_sec, 0.0))
                t_out = t_in + sign * w
            else:
                t_out = t_in
            width = abs(t_out - t_in)
            if ln["type"] == "driving" and width >= 1.5:
                driving.append(
                    {
                        "lane_id": ln["id"],
                        "t_in": t_in,
                        "t_out": t_out,
                        "t_mid": 0.5 * (t_in + t_out),
                        "width": width,
                    }
                )
            t_curr = t_out
    return driving


def eval_road_outer_t(road: Dict[str, Any], s: float) -> Tuple[float, float]:
    """Return (left_outer_t, right_outer_t) across all lanes at station s."""
    if road.get("mode") == "network_json":
        return 7.0, -7.0
    lane_off = _eval_cubic(road.get("lane_offsets", []), s, 0.0)
    sections = road.get("lane_sections", [])
    if not sections:
        return 7.0, -7.0
    sec = sections[0]
    for cand in sections:
        if cand["s"] <= s + 1e-9:
            sec = cand
        else:
            break
    ds_sec = max(0.0, s - sec["s"])
    left_t = lane_off
    for ln in sec["left"]:
        if ln["borders"]:
            left_t = _eval_cubic(ln["borders"], ds_sec, left_t)
        elif ln["widths"]:
            left_t += max(0.0, _eval_cubic(ln["widths"], ds_sec, 0.0))
    right_t = lane_off
    for ln in sec["right"]:
        if ln["borders"]:
            right_t = _eval_cubic(ln["borders"], ds_sec, right_t)
        elif ln["widths"]:
            right_t -= max(0.0, _eval_cubic(ln["widths"], ds_sec, 0.0))
    return left_t, right_t


# ---------------------------------------------------------------------------
# Geometry & protection mask helpers
# ---------------------------------------------------------------------------

def _bbox_intersects(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
    margin: float = 0.0,
) -> bool:
    return not (
        a[2] + margin <= b[0]
        or b[2] + margin <= a[0]
        or a[3] + margin <= b[1]
        or b[3] + margin <= a[1]
    )


def _point_in_bbox(px: float, py: float, b: Tuple[float, float, float, float], margin: float = 0.0) -> bool:
    return (b[0] - margin <= px <= b[2] + margin) and (b[1] - margin <= py <= b[3] + margin)


def _extract_mask_boxes(exclusion_zones: Dict[str, Any]) -> List[Tuple[str, Tuple[float, float, float, float]]]:
    boxes: List[Tuple[str, Tuple[float, float, float, float]]] = []
    for mk in exclusion_zones.get("marking_protection_masks", []):
        bb = mk.get("bbox_xy")
        if bb and len(bb) == 4:
            boxes.append(
                (
                    str(mk.get("mask_id", "mask")),
                    (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])),
                )
            )
    return boxes


def _polyline_bbox(pts: Sequence[Sequence[float]], half_w: float = 0.02) -> Tuple[float, float, float, float]:
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    return (min(xs) - half_w, min(ys) - half_w, max(xs) + half_w, max(ys) + half_w)


def _tile_coords_for_point(x: float, y: float, tile_size_m: float) -> Tuple[int, int]:
    return (int(math.floor(x / tile_size_m)), int(math.floor(y / tile_size_m)))


def _round6(v: float) -> float:
    return round(float(v), 6)


def _normalize_vec3(vx: float, vy: float, vz: float) -> Tuple[float, float, float]:
    mag = math.sqrt(vx * vx + vy * vy + vz * vz)
    if mag < 1e-12:
        return (1.0, 0.0, 0.0)
    return (vx / mag, vy / mag, vz / mag)


# ---------------------------------------------------------------------------
# Paving Segment Profile Assignment (Scale 1)
# ---------------------------------------------------------------------------

def build_paving_segments(
    road: Dict[str, Any],
    profile_preset: str = "benchmark_3seg",
) -> List[Dict[str, Any]]:
    """Assign deterministic paving segments along a road's continuous s-axis.

    Supports:
      - 'benchmark_3seg': 0-180m New, 180-420m Normal, 420-600m Local Aging
        (docs/ai-agent-blender-map-pipeline.md exact 600 m cross-tile spec)
      - 'm3_6seg': 0-100 New, 100-250 Normal, 250-350 Normal (light_wear),
        350-450 Local Aging, 450-550 Resurfaced, 550-600 Normal (transition)
        (docs/map-toolchain-development-plan.md M3 spec)
      - Generic roads (< 550m or > 650m): proportional 3-segment partition
        (0..30% New, 30..70% Normal, 70..100% Local Aging).
    """
    rid = int(road["id"])
    length = float(road["length"])
    segments: List[Dict[str, Any]] = []

    if abs(length - 600.0) <= 1.0:
        if profile_preset == "m3_6seg":
            raw_defs = [
                ("seg_0", 0.0, 100.0, "New", "new_asphalt_fine", "new_paving"),
                ("seg_1", 100.0, 250.0, "Normal", "normal_asphalt_std", "normal_wear"),
                ("seg_2", 250.0, 350.0, "Normal", "normal_asphalt_std", "light_wear_seam_256"),
                ("seg_3", 350.0, 450.0, "Local Aging", "aged_asphalt_coarse", "local_damage"),
                ("seg_4", 450.0, 550.0, "Resurfaced", "resurfaced_asphalt", "patched_seam_512"),
                ("seg_5", 550.0, 600.0, "Normal", "normal_asphalt_std", "new_old_transition"),
            ]
        else:
            raw_defs = [
                ("seg_0", 0.0, 180.0, "New", "new_asphalt_fine", "benchmark_new"),
                ("seg_1", 180.0, 420.0, "Normal", "normal_asphalt_std", "benchmark_normal_seam_256"),
                ("seg_2", 420.0, 600.0, "Local Aging", "aged_asphalt_coarse", "benchmark_aging_seam_512"),
            ]
    elif length >= 120.0:
        s1 = round(length * 0.30, 3)
        s2 = round(length * 0.70, 3)
        raw_defs = [
            ("seg_0", 0.0, s1, "New", "new_asphalt_fine", "auto_new"),
            ("seg_1", s1, s2, "Normal", "normal_asphalt_std", "auto_normal"),
            ("seg_2", s2, length, "Local Aging", "aged_asphalt_coarse", "auto_aging"),
        ]
    else:
        raw_defs = [
            ("seg_0", 0.0, length, "Normal", "normal_asphalt_std", "short_normal"),
        ]

    for local_id, s0, s1, cond, batch, label in raw_defs:
        cap = CALIBRATION_PROFILES[cond]
        segments.append(
            {
                "paving_segment_id": f"r{rid}_{local_id}",
                "road_id": rid,
                "s_start": float(s0),
                "s_end": float(s1),
                "condition_profile": cond,
                "paving_batch": batch,
                "label": label,
                "calibration": dict(cap),
            }
        )
    return segments


# ---------------------------------------------------------------------------
# Continuous-Domain Crack Generation & Exact Tile Clipping (Scale 3)
# ---------------------------------------------------------------------------

def _clip_polyline_to_tile_box(
    pts_enu: Sequence[Tuple[float, float, float]],
    widths: Sequence[float],
    tangents: Sequence[Tuple[float, float, float]],
    s_vals: Sequence[float],
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> List[Dict[str, Any]]:
    """Liang-Barsky 2D segment clipping in ENU XY preserving exact ENU coords, width, and tangent."""
    clipped_segments: List[Dict[str, Any]] = []
    eps = 1e-9

    for i in range(len(pts_enu) - 1):
        p0, p1 = pts_enu[i], pts_enu[i + 1]
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        t0, t1 = 0.0, 1.0

        def _clip_edge(p: float, q: float) -> bool:
            nonlocal t0, t1
            if abs(p) < eps:
                return q >= -eps
            r = q / p
            if p < 0.0:
                if r > t1 + eps:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0 - eps:
                    return False
                if r < t1:
                    t1 = r
            return True

        if not _clip_edge(-dx, p0[0] - xmin):
            continue
        if not _clip_edge(dx, xmax - p0[0]):
            continue
        if not _clip_edge(-dy, p0[1] - ymin):
            continue
        if not _clip_edge(dy, ymax - p0[1]):
            continue

        t0 = max(0.0, min(1.0, t0))
        t1 = max(0.0, min(1.0, t1))
        if t1 - t0 < 1e-7:
            continue

        def _interp_pt(u: float) -> List[float]:
            return [
                _round6(p0[0] + u * (p1[0] - p0[0])),
                _round6(p0[1] + u * (p1[1] - p0[1])),
                _round6(p0[2] + u * (p1[2] - p0[2])),
            ]

        def _interp_tan(u: float) -> List[float]:
            ta, tb = tangents[i], tangents[i + 1]
            tx, ty, tz = _normalize_vec3(
                ta[0] + u * (tb[0] - ta[0]),
                ta[1] + u * (tb[1] - ta[1]),
                ta[2] + u * (tb[2] - ta[2]),
            )
            return [_round6(tx), _round6(ty), _round6(tz)]

        w0 = _round6(widths[i] + t0 * (widths[i + 1] - widths[i]))
        w1 = _round6(widths[i] + t1 * (widths[i + 1] - widths[i]))
        sa = _round6(s_vals[i] + t0 * (s_vals[i + 1] - s_vals[i]))
        sb = _round6(s_vals[i] + t1 * (s_vals[i + 1] - s_vals[i]))

        clipped_segments.append(
            {
                "s_start": sa,
                "s_end": sb,
                "start_enu": _interp_pt(t0),
                "end_enu": _interp_pt(t1),
                "start_width_m": w0,
                "end_width_m": w1,
                "start_tangent": _interp_tan(t0),
                "end_tangent": _interp_tan(t1),
            }
        )
    return clipped_segments


def _build_crack_polyline(
    road: Dict[str, Any],
    crack_id: str,
    paving_segment_id: str,
    s_start: float,
    s_end: float,
    t_center: float,
    max_width_m: float,
    rng: random.Random,
    *,
    kind: str = "longitudinal",
    num_points: int = 18,
    forced_s_knots: Sequence[float] = (),
    lateral_jitter_m: float = 0.08,
    is_seam_benchmark: bool = False,
) -> Dict[str, Any]:
    """Build a continuous-domain crack polyline in (s, t) FIRST, evaluate ENU points,
    smooth tapered widths, and exact unit tangents."""
    s_set = {round(s_start + (s_end - s_start) * i / max(1, num_points - 1), 6) for i in range(num_points)}
    for fk in forced_s_knots:
        if s_start < fk < s_end:
            s_set.add(round(float(fk), 6))
    s_vals = sorted(s_set)

    # Smooth continuous lateral offset function from RNG phases (independent of sample knot count!)
    phase1 = rng.uniform(0.0, 2.0 * math.pi)
    phase2 = rng.uniform(0.0, 2.0 * math.pi)
    amp1 = lateral_jitter_m * rng.uniform(0.45, 0.90)
    amp2 = lateral_jitter_m * rng.uniform(0.15, 0.40)
    span_s = max(1e-6, s_end - s_start)

    pts_enu: List[Tuple[float, float, float]] = []
    t_vals: List[float] = []
    widths: List[float] = []
    elev_layer = 0

    for sv in s_vals:
        u = (sv - s_start) / span_s
        # Tapered width: 0.25*max at tips, 1.0*max across middle
        taper = 0.25 + 0.75 * math.sin(math.pi * max(0.0, min(1.0, u)))
        w = max(0.003, max_width_m * taper)
        # Smooth lateral wiggle in road t-domain
        dt = (
            amp1 * math.sin(math.pi * u * 1.5 + phase1)
            + amp2 * math.sin(math.pi * u * 3.5 + phase2)
        )
        tv = t_center + dt
        pt, _hdg, layer = eval_road_point(road, sv, tv, 0.0)
        elev_layer = layer
        pts_enu.append(pt)
        t_vals.append(tv)
        widths.append(w)

    # Compute exact finite-difference unit tangents along the ENU polyline
    tangents: List[Tuple[float, float, float]] = []
    n = len(pts_enu)
    for i in range(n):
        if i == 0:
            dx = pts_enu[1][0] - pts_enu[0][0]
            dy = pts_enu[1][1] - pts_enu[0][1]
            dz = pts_enu[1][2] - pts_enu[0][2]
        elif i == n - 1:
            dx = pts_enu[n - 1][0] - pts_enu[n - 2][0]
            dy = pts_enu[n - 1][1] - pts_enu[n - 2][1]
            dz = pts_enu[n - 1][2] - pts_enu[n - 2][2]
        else:
            dx = pts_enu[i + 1][0] - pts_enu[i - 1][0]
            dy = pts_enu[i + 1][1] - pts_enu[i - 1][1]
            dz = pts_enu[i + 1][2] - pts_enu[i - 1][2]
        tangents.append(_normalize_vec3(dx, dy, dz))

    bbox = _polyline_bbox(pts_enu, half_w=max_width_m * 0.5)
    return {
        "crack_id": crack_id,
        "paving_segment_id": paving_segment_id,
        "road_id": int(road["id"]),
        "elevation_layer": elev_layer,
        "kind": kind,
        "is_seam_benchmark": is_seam_benchmark,
        "s_start": _round6(s_start),
        "s_end": _round6(s_end),
        "t_center": _round6(t_center),
        "max_width_m": _round6(max_width_m),
        "s_samples": [_round6(s) for s in s_vals],
        "t_samples": [_round6(t) for t in t_vals],
        "points_enu": [[_round6(p[0]), _round6(p[1]), _round6(p[2])] for p in pts_enu],
        "widths_m": [_round6(w) for w in widths],
        "tangents_enu": [[_round6(t[0]), _round6(t[1]), _round6(t[2])] for t in tangents],
        "bbox_xy": [_round6(v) for v in bbox],
        "surface_only": True,
        "affects_collision_proxy": False,
        "affects_ranging_proxy": False,
    }


def _distribute_crack_to_tiles(
    crack: Dict[str, Any],
    tile_size_m: float,
    tile_order: Optional[Sequence[Tuple[int, int]]] = None,
) -> Dict[str, Any]:
    """Distribute a continuous-domain crack into ENU tiles without altering canonical geometry."""
    pts = [tuple(p) for p in crack["points_enu"]]
    widths = crack["widths_m"]
    tangents = [tuple(t) for t in crack["tangents_enu"]]
    s_vals = crack["s_samples"]

    bb = crack["bbox_xy"]
    tx0 = int(math.floor(bb[0] / tile_size_m))
    tx1 = int(math.floor((bb[2] - 1e-9) / tile_size_m))
    ty0 = int(math.floor(bb[1] / tile_size_m))
    ty1 = int(math.floor((bb[3] - 1e-9) / tile_size_m))
    if tx1 < tx0:
        tx1 = tx0
    if ty1 < ty0:
        ty1 = ty0

    candidate_tiles = [(tx, ty) for tx in range(tx0, tx1 + 1) for ty in range(ty0, ty1 + 1)]
    if tile_order is not None:
        order_idx = {coord: idx for idx, coord in enumerate(tile_order)}
        candidate_tiles.sort(key=lambda c: (order_idx.get(c, 10**9), c))

    per_tile: Dict[str, Any] = {}
    for tx, ty in candidate_tiles:
        xmin = tx * tile_size_m
        xmax = (tx + 1) * tile_size_m
        ymin = ty * tile_size_m
        ymax = (ty + 1) * tile_size_m
        segs = _clip_polyline_to_tile_box(pts, widths, tangents, s_vals, xmin, xmax, ymin, ymax)
        if segs:
            chunk_id = f"tile_{tx}_{ty}"
            per_tile[chunk_id] = {
                "chunk_id": chunk_id,
                "tile_x": tx,
                "tile_y": ty,
                "crack_id": crack["crack_id"],
                "segments": segs,
            }
    # Return deterministically sorted by chunk_id regardless of processing order!
    return {k: per_tile[k] for k in sorted(per_tile.keys())}


# ---------------------------------------------------------------------------
# Manual Delta Overlay & Conflict Resolution (L2-07)
# ---------------------------------------------------------------------------

def _apply_manual_delta_overlay(
    manual_delta: Optional[Dict[str, Any]],
    roads: Dict[int, Dict[str, Any]],
    exclusion_zones: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[Tuple[float, float, float]], List[Dict[str, Any]], set[str]]:
    """Resolve optional manual_delta.json into ENU instances, reserved footprints, and conflicts.

    Supports:
      - fixed_enu_objects: pinned in world ENU coordinates (do not drift on road change)
      - road_anchored_objects: resolved dynamically from (road_id, s, t, h, heading)
      - hidden_ids: auto-generated IDs to suppress
    """
    manual_instances: List[Dict[str, Any]] = []
    reserved_circles: List[Tuple[float, float, float]] = []  # (x, y, radius_m)
    conflicts: List[Dict[str, Any]] = []
    hidden_ids: set[str] = set()
    seen_ids: set[str] = set()

    if not manual_delta:
        return manual_instances, reserved_circles, conflicts, hidden_ids

    for hid in manual_delta.get("hidden_ids", []):
        hidden_ids.add(str(hid))

    drivable_boxes = [
        (
            str(dz.get("zone_id", "drivable")),
            (
                float(dz["bbox_xyz"][0]),
                float(dz["bbox_xyz"][1]),
                float(dz["bbox_xyz"][3]),
                float(dz["bbox_xyz"][4]),
            ),
        )
        for dz in exclusion_zones.get("drivable_zones", [])
        if dz.get("bbox_xyz") and len(dz["bbox_xyz"]) == 6
    ]

    # 1. Fixed ENU objects (e.g. buildings pinned to real world coordinates)
    for obj in manual_delta.get("fixed_enu_objects", []):
        oid = str(obj.get("object_id", ""))
        if not oid:
            conflicts.append({"code": "missing_object_id", "severity": "error", "object": obj})
            continue
        if oid in seen_ids:
            conflicts.append(
                {
                    "code": "duplicate_object_id",
                    "severity": "error",
                    "object_id": oid,
                    "message": f"Duplicate manual object_id '{oid}'",
                }
            )
            continue
        seen_ids.add(oid)
        pos = obj.get("position_enu", [0.0, 0.0, 0.0])
        px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
        dims = obj.get("dimensions_m", [10.0, 8.0, 12.0])
        rad = float(obj.get("footprint_radius_m", 0.5 * math.hypot(float(dims[0]), float(dims[1]))))
        inst = {
            "instance_id": oid,
            "template_id": str(obj.get("template_id", "manual_building_01")),
            "source_id": oid,
            "layer": "manual_delta",
            "anchor_mode": "fixed_enu",
            "position_enu": [_round6(px), _round6(py), _round6(pz)],
            "heading_rad": _round6(float(obj.get("heading_rad", 0.0))),
            "scale": [1.0, 1.0, 1.0],
            "dimensions_m": [float(d) for d in dims],
            "footprint_radius_m": _round6(rad),
            "visible": True,
        }
        manual_instances.append(inst)
        reserved_circles.append((px, py, rad + 1.5))

    # 2. Road-anchored objects (e.g. street lamps anchored by (road_id, s, t, h, heading))
    for obj in manual_delta.get("road_anchored_objects", []):
        oid = str(obj.get("object_id", ""))
        if not oid:
            conflicts.append({"code": "missing_object_id", "severity": "error", "object": obj})
            continue
        if oid in seen_ids:
            conflicts.append(
                {
                    "code": "duplicate_object_id",
                    "severity": "error",
                    "object_id": oid,
                    "message": f"Duplicate manual object_id '{oid}'",
                }
            )
            continue
        seen_ids.add(oid)

        rid = int(obj.get("road_id", -1))
        s = float(obj.get("s", 0.0))
        t = float(obj.get("t", 0.0))
        h = float(obj.get("h", obj.get("z_offset", 0.0)))
        hdg_off = float(obj.get("heading", obj.get("heading_offset_rad", 0.0)))

        if rid not in roads:
            conflicts.append(
                {
                    "code": "anchor_road_missing",
                    "severity": "warning",
                    "object_id": oid,
                    "road_id": rid,
                    "s": s,
                    "t": t,
                    "message": f"Road-anchored object '{oid}' references missing road_id={rid}",
                }
            )
            continue

        road = roads[rid]
        if s < -1e-6 or s > float(road["length"]) + 1e-6:
            conflicts.append(
                {
                    "code": "anchor_s_out_of_range",
                    "severity": "warning",
                    "object_id": oid,
                    "road_id": rid,
                    "s": s,
                    "road_length": road["length"],
                    "message": (
                        f"Road-anchored object '{oid}' station s={s} exceeds road {rid} "
                        f"length {road['length']}"
                    ),
                }
            )
            continue

        pt, road_hdg, elev_layer = eval_road_point(road, s, t, h)
        world_hdg = road_hdg + hdg_off
        rad = float(obj.get("footprint_radius_m", 0.6))

        # Check if recomputed anchor falls onto a drivable lane
        for zid, dbox in drivable_boxes:
            if _point_in_bbox(pt[0], pt[1], dbox, margin=-0.1):
                # Only flag if t is inside the road's own driving lanes
                lanes = eval_driving_lanes(road, s)
                in_driving_t = any(min(l["t_in"], l["t_out"]) < t < max(l["t_in"], l["t_out"]) for l in lanes)
                if in_driving_t:
                    conflicts.append(
                        {
                            "code": "anchor_in_drivable_zone",
                            "severity": "warning",
                            "object_id": oid,
                            "road_id": rid,
                            "zone_id": zid,
                            "position_enu": [_round6(pt[0]), _round6(pt[1]), _round6(pt[2])],
                            "message": f"Road-anchored object '{oid}' falls inside drivable zone '{zid}'",
                        }
                    )
                    break

        # Check overlap with previously placed fixed manual buildings
        for fx, fy, fr in reserved_circles:
            if math.hypot(pt[0] - fx, pt[1] - fy) < (rad + fr - 1.0):
                conflicts.append(
                    {
                        "code": "manual_proxy_overlap",
                        "severity": "warning",
                        "object_id": oid,
                        "position_enu": [_round6(pt[0]), _round6(pt[1]), _round6(pt[2])],
                        "message": f"Road-anchored object '{oid}' overlaps reserved manual footprint",
                    }
                )
                break

        inst = {
            "instance_id": oid,
            "template_id": str(obj.get("template_id", "manual_street_lamp_01")),
            "source_id": oid,
            "layer": "manual_delta",
            "anchor_mode": "road_anchored",
            "road_anchor": {
                "road_id": rid,
                "s": _round6(s),
                "t": _round6(t),
                "h": _round6(h),
                "heading_offset_rad": _round6(hdg_off),
            },
            "elevation_layer": elev_layer,
            "position_enu": [_round6(pt[0]), _round6(pt[1]), _round6(pt[2])],
            "heading_rad": _round6(world_hdg),
            "scale": [1.0, 1.0, 1.0],
            "footprint_radius_m": _round6(rad),
            "visible": True,
        }
        manual_instances.append(inst)
        reserved_circles.append((pt[0], pt[1], rad + 1.0))

    return manual_instances, reserved_circles, conflicts, hidden_ids


# ---------------------------------------------------------------------------
# Main 4-Scale Surface & Environment Generator
# ---------------------------------------------------------------------------

def generate_surface_and_environment_layer(
    *,
    map_id: str,
    roads: Dict[int, Dict[str, Any]],
    exclusion_zones: Dict[str, Any],
    base_instances: Optional[Sequence[Dict[str, Any]]] = None,
    map_seed: int = 42,
    surface_variant: int = 0,
    crack_variant: Optional[int] = None,
    patch_variant: Optional[int] = None,
    env_variant: int = 0,
    tile_size_m: float = 256.0,
    tile_order: Optional[Sequence[Tuple[int, int]]] = None,
    profile_preset: str = "benchmark_3seg",
    include_seam_benchmark_crack: bool = True,
    manual_delta: Optional[Dict[str, Any]] = None,
    selected_assets: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Generate the complete deterministic 4-scale road surface & environment auto-edit layer.

    All surface geometry is computed FIRST in continuous road (s, t) coordinates using
    independent per-effect deterministic RNG streams, then distributed/clipped to tiles.
    """
    eff_crack_variant = surface_variant if crack_variant is None else crack_variant
    eff_patch_variant = surface_variant if patch_variant is None else patch_variant

    mask_boxes = _extract_mask_boxes(exclusion_zones)
    under_bridge_boxes = [
        (
            str(ub.get("bridge_id", "bridge")),
            (
                float(ub["bbox_xy"][0]),
                float(ub["bbox_xy"][1]),
                float(ub["bbox_xy"][2]),
                float(ub["bbox_xy"][3]),
            ),
        )
        for ub in exclusion_zones.get("under_bridge_clearances", [])
        if ub.get("bbox_xy") and len(ub["bbox_xy"]) == 4
    ]
    sightlines = exclusion_zones.get("signal_sightlines", [])

    # Step 0: Resolve optional manual delta first so reserved footprints block auto duplicates
    manual_instances, reserved_circles, manual_conflicts, hidden_ids = _apply_manual_delta_overlay(
        manual_delta, roads, exclusion_zones
    )

    # Also reserve footprints of existing base facility anchors (lamps, signals)
    for bi in base_instances or []:
        pos = bi.get("position_enu")
        if pos and len(pos) >= 2:
            reserved_circles.append((float(pos[0]), float(pos[1]), 2.0))

    paving_segments_all: List[Dict[str, Any]] = []
    wheel_tracks_all: List[Dict[str, Any]] = []
    cracks_all: List[Dict[str, Any]] = []
    patches_all: List[Dict[str, Any]] = []
    marking_wear_all: List[Dict[str, Any]] = []
    micro_surface_all: List[Dict[str, Any]] = []
    auto_instances: List[Dict[str, Any]] = []
    tile_surface_index: Dict[str, Dict[str, Any]] = {}

    def _register_tile_crack(chunk_id: str, tile_entry: Dict[str, Any]) -> None:
        bucket = tile_surface_index.setdefault(
            chunk_id,
            {"chunk_id": chunk_id, "cracks": [], "patches": []},
        )
        bucket["cracks"].append(tile_entry)

    def _register_tile_patch(chunk_id: str, patch: Dict[str, Any]) -> None:
        bucket = tile_surface_index.setdefault(
            chunk_id,
            {"chunk_id": chunk_id, "cracks": [], "patches": []},
        )
        bucket["patches"].append({"patch_id": patch["patch_id"], "bbox_xy": patch["bbox_xy"]})

    # Process roads strictly sorted by road_id for total order-invariance
    for rid in sorted(roads.keys()):
        road = roads[rid]
        road_len = float(road["length"])
        segments = build_paving_segments(road, profile_preset=profile_preset)

        for seg in segments:
            seg_id = seg["paving_segment_id"]
            cond = seg["condition_profile"]
            cap = seg["calibration"]
            s0, s1 = seg["s_start"], seg["s_end"]
            seg_len = max(0.0, s1 - s0)

            # --- Scale 1 & 4: Base material + micro-surface (mm-cm) ---
            base_rng = _rng_for(map_id, map_seed, seg_id, "base", 0, surface_variant)
            r_lo, r_hi = cap["roughness_range"]
            seg_record = dict(seg)
            seg_record["base_appearance"] = {
                "material_asset": (selected_assets or {}).get("asphalt", seg["paving_batch"]),
                "albedo_tint_rgb": [
                    _round6(1.0 + base_rng.uniform(-cap["tonal_variation"], cap["tonal_variation"])),
                    _round6(1.0 + base_rng.uniform(-cap["tonal_variation"], cap["tonal_variation"])),
                    _round6(1.0 + base_rng.uniform(-cap["tonal_variation"], cap["tonal_variation"])),
                ],
                "roughness_mean": _round6(base_rng.uniform(r_lo, r_hi)),
                "uv_offset_m": [_round6(base_rng.uniform(0.0, 20.0)), _round6(base_rng.uniform(0.0, 20.0))],
                "micro_grain_scale_m": cap["aggregate_grain_scale_m"],
                "distance_filter_fade_m": [15.0, 80.0],
                "surface_only": True,
            }
            paving_segments_all.append(seg_record)
            micro_surface_all.append(
                {
                    "paving_segment_id": seg_id,
                    "grain_scale_m": cap["aggregate_grain_scale_m"],
                    "normal_strength": _round6(base_rng.uniform(0.65, 1.0)),
                    "micro_roughness_variance": _round6(base_rng.uniform(0.04, 0.12)),
                    "tileable_repeat_m": 2.0,
                    "extra_mesh_geometry": False,
                }
            )

            # Evaluate representative driving lanes at segment midpoint
            lanes_mid = eval_driving_lanes(road, 0.5 * (s0 + s1))
            if not lanes_mid:
                continue

            # --- Scale 2: Wheel tracks (meters to tens of meters) ---
            for ln in lanes_mid:
                lid = ln["lane_id"]
                wt_rng = _rng_for(map_id, map_seed, seg_id, "base", f"wheeltrack_l{lid}", surface_variant)
                wheel_tracks_all.append(
                    {
                        "track_id": f"{map_id}:{seg_id}:wt:l{lid}",
                        "paving_segment_id": seg_id,
                        "road_id": rid,
                        "lane_id": lid,
                        "s_start": s0,
                        "s_end": s1,
                        "left_wheel_t": _round6(ln["t_mid"] + 0.78 + wt_rng.uniform(-0.04, 0.04)),
                        "right_wheel_t": _round6(ln["t_mid"] - 0.78 + wt_rng.uniform(-0.04, 0.04)),
                        "band_width_m": _round6(0.55 + wt_rng.uniform(-0.05, 0.08)),
                        "strength": _round6(cap["wheel_track_strength"] * wt_rng.uniform(0.85, 1.15)),
                        "surface_only": True,
                    }
                )

            # --- Scale 2/3: Marking wear (bounded, never altering semantic regions) ---
            mw_rng = _rng_for(map_id, map_seed, seg_id, "marking_wear", 0, surface_variant)
            max_wear = 0.05 if cond == "New" else (0.18 if cond == "Normal" else 0.30)
            marking_wear_all.append(
                {
                    "paving_segment_id": seg_id,
                    "wear_ratio": _round6(mw_rng.uniform(0.0, max_wear)),
                    "legibility_preserved": True,
                    "solid_to_broken_forbidden": True,
                }
            )

            # --- Scale 3: Cracks (strictly obeying profile caps & marking protection masks) ---
            seg_cracks_count_by_lane: Dict[int, int] = {ln["lane_id"]: 0 for ln in lanes_mid}

            # Fixed 255.4 m -> 257.1 m cross-seam benchmark crack (docs/ai-agent-blender-map-pipeline.md)
            if (
                include_seam_benchmark_crack
                and s0 <= 255.4
                and 257.1 <= s1
                and road_len >= 260.0
                and cond != "New"
            ):
                target_lane = min(lanes_mid, key=lambda l: (abs(l["lane_id"] - 1), l["lane_id"]))
                bench_rng = _rng_for(
                    map_id, map_seed, seg_id, "cracks", "seam_benchmark_256m", eff_crack_variant
                )
                bench_id = f"{map_id}:r{rid}:{seg_id}:crack:seam_benchmark_256m"
                bench_crack = _build_crack_polyline(
                    road=road,
                    crack_id=bench_id,
                    paving_segment_id=seg_id,
                    s_start=255.4,
                    s_end=257.1,
                    t_center=target_lane["t_mid"],
                    max_width_m=0.018 + bench_rng.uniform(0.0, 0.008),
                    rng=bench_rng,
                    kind="longitudinal_seam_benchmark",
                    num_points=18,
                    forced_s_knots=(256.0,),
                    lateral_jitter_m=0.06,
                    is_seam_benchmark=True,
                )
                # Verify benchmark crack does not violate any marking protection mask
                cb = tuple(bench_crack["bbox_xy"])
                if not any(_bbox_intersects(cb, mb, margin=0.02) for _, mb in mask_boxes):
                    tile_dist = _distribute_crack_to_tiles(bench_crack, tile_size_m, tile_order)
                    bench_crack["tile_distribution"] = tile_dist
                    cracks_all.append(bench_crack)
                    seg_cracks_count_by_lane[target_lane["lane_id"]] += 1
                    for cid, t_entry in tile_dist.items():
                        _register_tile_crack(cid, t_entry)

            # Stochastic per-lane cracks within calibrated min/max per 100 m
            min_c = int(cap["min_cracks_per_100m_lane"])
            max_c = int(cap["max_cracks_per_100m_lane"])
            if max_c > 0 and seg_len >= 10.0:
                for ln in lanes_mid:
                    lid = ln["lane_id"]
                    scale_100m = seg_len / 100.0
                    min_target = int(math.floor(min_c * scale_100m))
                    max_target = int(math.floor(max_c * scale_100m))
                    if max_target <= 0:
                        continue
                    cnt_rng = _rng_for(
                        map_id, map_seed, seg_id, "cracks", f"count_l{lid}", eff_crack_variant
                    )
                    desired = cnt_rng.randint(min_target, max_target)
                    already = seg_cracks_count_by_lane[lid]
                    to_add = max(0, desired - already)

                    placed_s: List[float] = []
                    for slot in range(to_add * 3):  # bounded candidate slots
                        if len(placed_s) >= to_add:
                            break
                        c_rng = _rng_for(
                            map_id, map_seed, seg_id, "cracks", f"l{lid}_slot{slot}", eff_crack_variant
                        )
                        c_len = c_rng.uniform(1.2, 4.2)
                        if seg_len <= c_len + 4.0:
                            continue
                        cs0 = c_rng.uniform(s0 + 2.0, s1 - c_len - 2.0)
                        cs1 = cs0 + c_len
                        # Respect minimum spacing (8 m) & avoid overlapping the 255.4-257.1 benchmark crack
                        if any(abs(cs0 - ps) < 8.0 for ps in placed_s):
                            continue
                        if include_seam_benchmark_crack and not (cs1 < 253.0 or cs0 > 259.5):
                            continue
                        # Stay strictly interior to driving lane (keep >= 0.7m away from lane markings)
                        t_margin = min(0.75, 0.25 * ln["width"])
                        t_lo = min(ln["t_in"], ln["t_out"]) + t_margin
                        t_hi = max(ln["t_in"], ln["t_out"]) - t_margin
                        if t_hi <= t_lo:
                            continue
                        tc = c_rng.uniform(t_lo, t_hi)
                        ckind = "alligator" if (cap["allow_alligator_crack"] and slot % 3 == 0) else "longitudinal"
                        cid_str = f"{map_id}:r{rid}:{seg_id}:crack:l{lid}_slot{slot}"
                        crack = _build_crack_polyline(
                            road=road,
                            crack_id=cid_str,
                            paving_segment_id=seg_id,
                            s_start=cs0,
                            s_end=cs1,
                            t_center=tc,
                            max_width_m=c_rng.uniform(0.008, 0.024),
                            rng=c_rng,
                            kind=ckind,
                            num_points=10,
                            lateral_jitter_m=0.07,
                        )
                        cb = tuple(crack["bbox_xy"])
                        if any(_bbox_intersects(cb, mb, margin=0.05) for _, mb in mask_boxes):
                            continue
                        tile_dist = _distribute_crack_to_tiles(crack, tile_size_m, tile_order)
                        crack["tile_distribution"] = tile_dist
                        cracks_all.append(crack)
                        placed_s.append(cs0)
                        seg_cracks_count_by_lane[lid] += 1
                        for cid_tile, t_entry in tile_dist.items():
                            _register_tile_crack(cid_tile, t_entry)

            # --- Scale 3: Road Patches (strictly capped by coverage ratio & marking protection masks) ---
            max_patch_ratio = float(cap["max_patch_coverage_ratio"])
            if max_patch_ratio > 0.0 and seg_len >= 15.0:
                total_pave_area = sum(ln["width"] for ln in lanes_mid) * seg_len
                max_patch_area = total_pave_area * max_patch_ratio
                used_patch_area = 0.0

                p_cnt_rng = _rng_for(map_id, map_seed, seg_id, "patches", "count", eff_patch_variant)
                max_candidates = 1 if cond == "Normal" else (3 if cond == "Resurfaced" else 4)
                n_candidates = p_cnt_rng.randint(1, max_candidates)
                placed_patch_boxes: List[Tuple[float, float, float, float]] = []

                for pslot in range(n_candidates * 3):
                    if len(placed_patch_boxes) >= n_candidates:
                        break
                    p_rng = _rng_for(
                        map_id, map_seed, seg_id, "patches", f"slot{pslot}", eff_patch_variant
                    )
                    ln = lanes_mid[p_rng.randrange(len(lanes_mid))]
                    p_len = p_rng.uniform(2.0, 5.5)
                    # Keep patch width safely inside lane between road markings
                    max_pw = max(0.6, ln["width"] - 1.4)
                    p_wid = min(max_pw, p_rng.uniform(0.9, max_pw))
                    p_area = p_len * p_wid
                    if used_patch_area + p_area > max_patch_area:
                        continue
                    if seg_len <= p_len + 6.0:
                        continue
                    ps_mid = p_rng.uniform(s0 + 3.0 + 0.5 * p_len, s1 - 3.0 - 0.5 * p_len)
                    pt_mid = ln["t_mid"] + p_rng.uniform(-0.15, 0.15)
                    # Build 4 corners in road (s, t) -> ENU polygon
                    corners_st = [
                        (ps_mid - 0.5 * p_len, pt_mid - 0.5 * p_wid),
                        (ps_mid + 0.5 * p_len, pt_mid - 0.5 * p_wid),
                        (ps_mid + 0.5 * p_len, pt_mid + 0.5 * p_wid),
                        (ps_mid - 0.5 * p_len, pt_mid + 0.5 * p_wid),
                    ]
                    poly_enu = []
                    layer_p = 0
                    for cs, ct in corners_st:
                        cpt, _hdg, layer_p = eval_road_point(road, cs, ct, 0.0)
                        poly_enu.append([_round6(cpt[0]), _round6(cpt[1]), _round6(cpt[2])])
                    pbox = _polyline_bbox(poly_enu, half_w=0.0)

                    # Strict 0-violation check against ALL marking protection masks!
                    if any(_bbox_intersects(pbox, mb, margin=0.05) for _, mb in mask_boxes):
                        continue
                    if any(_bbox_intersects(pbox, pb, margin=1.0) for pb in placed_patch_boxes):
                        continue

                    pid = f"{map_id}:r{rid}:{seg_id}:patch:slot{pslot}"
                    patch_rec = {
                        "patch_id": pid,
                        "paving_segment_id": seg_id,
                        "road_id": rid,
                        "lane_id": ln["lane_id"],
                        "elevation_layer": layer_p,
                        "s_center": _round6(ps_mid),
                        "t_center": _round6(pt_mid),
                        "length_m": _round6(p_len),
                        "width_m": _round6(p_wid),
                        "area_m2": _round6(p_area),
                        "polygon_enu": poly_enu,
                        "bbox_xy": [_round6(v) for v in pbox],
                        "seal_edge_width_m": 0.04,
                        "covers_older_cracks": True,
                        "material_asset": (selected_assets or {}).get("repair", "patch_asphalt_dark"),
                        "surface_only": True,
                        "affects_collision_proxy": False,
                        "affects_ranging_proxy": False,
                    }
                    patches_all.append(patch_rec)
                    placed_patch_boxes.append(pbox)
                    used_patch_area += p_area

                    tx0 = int(math.floor(pbox[0] / tile_size_m))
                    tx1 = int(math.floor((pbox[2] - 1e-9) / tile_size_m))
                    ty0 = int(math.floor(pbox[1] / tile_size_m))
                    ty1 = int(math.floor((pbox[3] - 1e-9) / tile_size_m))
                    for tx in range(tx0, max(tx0, tx1) + 1):
                        for ty in range(ty0, max(ty0, ty1) + 1):
                            _register_tile_patch(f"tile_{tx}_{ty}", patch_rec)

        # --- Non-Surface Environment Placement (strictly decoupled from surface_variant!) ---
        # Skip connecting junction roads & elevated bridge decks for buildings/trees/lamps
        if road.get("junction_id", -1) != -1:
            continue

        # Helper to check reserved circles, under-bridge clearances, and signal sightlines
        def _env_point_allowed(px: float, py: float, radius: float, elev_layer: int) -> bool:
            if elev_layer != 0:
                return False
            for rx, ry, rr in reserved_circles:
                if math.hypot(px - rx, py - ry) < (radius + rr):
                    return False
            for _bid, ubox in under_bridge_boxes:
                if _point_in_bbox(px, py, ubox, margin=radius):
                    return False
            for sl in sightlines:
                a = sl.get("from_enu")
                b = sl.get("to_enu")
                corridor_r = float(sl.get("corridor_radius_m", 2.0))
                if a and b:
                    dx, dy = float(b[0]) - float(a[0]), float(b[1]) - float(a[1])
                    l2 = dx * dx + dy * dy
                    u = 0.0 if l2 < 1e-9 else max(0.0, min(1.0, ((px - a[0]) * dx + (py - a[1]) * dy) / l2))
                    dist = math.hypot(px - (a[0] + u * dx), py - (a[1] + u * dy))
                    if dist < (corridor_r + radius):
                        return False
            return True

        # 1. Auto Street Lamps (every 45 m along both sides, keyed on effect_class="lamps" & env_variant)
        n_lamps = int(road_len // 45.0)
        for slot in range(n_lamps):
            s_pos = 22.5 + slot * 45.0
            if s_pos >= road_len - 10.0:
                continue
            left_t, right_t = eval_road_outer_t(road, s_pos)
            for side_tag, t_pos, hdg_add in (("L", left_t + 0.6, -math.pi / 2.0), ("R", right_t - 0.6, math.pi / 2.0)):
                iid = f"{map_id}:r{rid}:auto_lamp:{side_tag}_{slot}"
                if iid in hidden_ids:
                    continue
                pt, road_hdg, layer = eval_road_point(road, s_pos, t_pos, 0.15)
                if not _env_point_allowed(pt[0], pt[1], 0.8, layer):
                    continue
                l_rng = _rng_for(map_id, map_seed, f"r{rid}_env", "lamps", f"{side_tag}_{slot}", env_variant)
                auto_instances.append(
                    {
                        "instance_id": iid,
                        "template_id": (selected_assets or {}).get("street_lamp", "street_lamp_urban_01"),
                        "source_id": f"auto_lamp_r{rid}_{side_tag}_{slot}",
                        "layer": "auto_generated",
                        "collection": "Auto_Generated",
                        "effect_class": "lamps",
                        "position_enu": [_round6(pt[0]), _round6(pt[1]), _round6(pt[2])],
                        "heading_rad": _round6(road_hdg + hdg_add),
                        "scale": [1.0, 1.0, _round6(l_rng.uniform(0.98, 1.02))],
                        "material_variant": l_rng.randint(0, 2),
                        "visible": True,
                    }
                )
                reserved_circles.append((pt[0], pt[1], 1.5))

        # 2. Auto Vegetation (trees along outer boulevard, keyed on effect_class="vegetation" & env_variant)
        n_trees = int(road_len // 30.0)
        for slot in range(n_trees):
            s_pos = 15.0 + slot * 30.0
            if s_pos >= road_len - 10.0:
                continue
            left_t, right_t = eval_road_outer_t(road, s_pos)
            for side_tag, t_pos in (("L", left_t + 2.8), ("R", right_t - 2.8)):
                iid = f"{map_id}:r{rid}:auto_tree:{side_tag}_{slot}"
                if iid in hidden_ids:
                    continue
                v_rng = _rng_for(map_id, map_seed, f"r{rid}_env", "vegetation", f"{side_tag}_{slot}", env_variant)
                s_jit = s_pos + v_rng.uniform(-2.0, 2.0)
                if not (5.0 <= s_jit <= road_len - 5.0):
                    continue
                pt, _road_hdg, layer = eval_road_point(road, s_jit, t_pos, 0.0)
                if not _env_point_allowed(pt[0], pt[1], 2.2, layer):
                    continue
                scale_u = _round6(v_rng.uniform(0.85, 1.25))
                auto_instances.append(
                    {
                        "instance_id": iid,
                        "template_id": (selected_assets or {}).get("tree", f"tree_deciduous_0{v_rng.randint(1, 3)}"),
                        "source_id": f"auto_tree_r{rid}_{side_tag}_{slot}",
                        "layer": "auto_generated",
                        "collection": "Auto_Generated",
                        "effect_class": "vegetation",
                        "position_enu": [_round6(pt[0]), _round6(pt[1]), _round6(pt[2])],
                        "heading_rad": _round6(v_rng.uniform(0.0, 2.0 * math.pi)),
                        "scale": [scale_u, scale_u, scale_u],
                        "material_variant": v_rng.randint(0, 3),
                        "visible": True,
                    }
                )
                reserved_circles.append((pt[0], pt[1], 2.5))

        # 3. Auto Roadside Buildings (setback outside sidewalk, keyed on effect_class="buildings" & env_variant)
        n_bldgs = int(road_len // 50.0)
        for slot in range(n_bldgs):
            s_pos = 25.0 + slot * 50.0
            if s_pos >= road_len - 20.0:
                continue
            left_t, right_t = eval_road_outer_t(road, s_pos)
            for side_tag, t_pos, hdg_add in (("L", left_t + 12.0, -math.pi / 2.0), ("R", right_t - 12.0, math.pi / 2.0)):
                iid = f"{map_id}:r{rid}:auto_building:{side_tag}_{slot}"
                if iid in hidden_ids:
                    continue
                b_rng = _rng_for(map_id, map_seed, f"r{rid}_env", "buildings", f"{side_tag}_{slot}", env_variant)
                pt, road_hdg, layer = eval_road_point(road, s_pos, t_pos, 0.0)
                if not _env_point_allowed(pt[0], pt[1], 7.0, layer):
                    continue
                floors = b_rng.randint(3, 8)
                auto_instances.append(
                    {
                        "instance_id": iid,
                        "template_id": (selected_assets or {}).get("building", f"building_urban_kit_0{b_rng.randint(1, 2)}"),
                        "source_id": f"auto_bldg_r{rid}_{side_tag}_{slot}",
                        "layer": "auto_generated",
                        "collection": "Auto_Generated",
                        "effect_class": "buildings",
                        "position_enu": [_round6(pt[0]), _round6(pt[1]), _round6(pt[2])],
                        "heading_rad": _round6(road_hdg + hdg_add),
                        "scale": [1.0, 1.0, _round6(floors / 4.0)],
                        "floors": floors,
                        "material_variant": b_rng.randint(0, 4),
                        "visible": True,
                    }
                )
                reserved_circles.append((pt[0], pt[1], 7.5))

    # Deterministic non-periodic metric luminance strip for validator autocorrelation check
    strip_rng = _rng_for(map_id, map_seed, "global_strip", "base", "luminance_grid", surface_variant)
    rows, cols = 16, 32
    luminance_grid: List[List[float]] = []
    for r in range(rows):
        row = []
        for c in range(cols):
            grain = strip_rng.gauss(0.0, 0.22)
            macro = 0.04 * math.sin(r * 0.13 + c * 0.07 + surface_variant * 0.5)
            row.append(_round6(max(0.0, min(1.0, 0.5 + macro + grain))))
        luminance_grid.append(row)

    # Sort all outputs deterministically by stable ID
    cracks_all.sort(key=lambda c: c["crack_id"])
    patches_all.sort(key=lambda p: p["patch_id"])
    auto_instances.sort(key=lambda i: i["instance_id"])
    manual_instances.sort(key=lambda i: i["instance_id"])

    # Compute calibration summary per segment
    segment_stats: Dict[str, Dict[str, Any]] = {}
    for seg in paving_segments_all:
        sid = seg["paving_segment_id"]
        seg_cracks = [c for c in cracks_all if c["paving_segment_id"] == sid]
        seg_patches = [p for p in patches_all if p["paving_segment_id"] == sid]
        segment_stats[sid] = {
            "condition_profile": seg["condition_profile"],
            "s_range": [seg["s_start"], seg["s_end"]],
            "crack_count": len(seg_cracks),
            "patch_count": len(seg_patches),
            "patch_area_m2": _round6(sum(p["area_m2"] for p in seg_patches)),
        }

    return {
        "schema_version": 1,
        "algo_version": ALGO_VERSION,
        "map_id": map_id,
        "map_seed": int(map_seed),
        "surface_variant": int(surface_variant),
        "crack_variant": int(eff_crack_variant),
        "patch_variant": int(eff_patch_variant),
        "env_variant": int(env_variant),
        "tile_size_m": float(tile_size_m),
        "profile_preset": profile_preset,
        "paving_segments": paving_segments_all,
        "wheel_tracks": wheel_tracks_all,
        "cracks": cracks_all,
        "patches": patches_all,
        "marking_wear": marking_wear_all,
        "micro_surface": micro_surface_all,
        "tile_surface_index": {k: tile_surface_index[k] for k in sorted(tile_surface_index.keys())},
        "auto_instances": auto_instances,
        "manual_instances": manual_instances,
        "manual_conflicts": manual_conflicts,
        "segment_stats": segment_stats,
        "luminance_grid": luminance_grid,
    }


def apply_surface_variation_to_map(
    map_dir: str | Path,
    *,
    xodr_path: Optional[str | Path] = None,
    map_seed: int = 42,
    surface_variant: int = 0,
    crack_variant: Optional[int] = None,
    patch_variant: Optional[int] = None,
    env_variant: int = 0,
    tile_order: Optional[Sequence[Tuple[int, int]]] = None,
    profile_preset: str = "benchmark_3seg",
    include_seam_benchmark_crack: bool = True,
    manual_delta_path: Optional[str | Path] = None,
    selected_assets: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Read a converted map directory, generate the 4-scale surface & environment layer,
    and write editor/auto_layer.json, editor/surface_modifications.json,
    editor/surface_grid.json, updated editor/scene.json, and (if conflicts)
    reports/manual_delta_conflicts.json."""
    root = Path(map_dir).resolve()
    scene_path = root / "editor" / "scene.json"
    scene = json.loads(scene_path.read_text(encoding="utf-8"))
    map_id = str(scene.get("map_id", root.name))
    tile_size_m = float(scene.get("tile_size_m", 256.0))

    # Resolve .xodr path
    resolved_xodr: Optional[Path] = Path(xodr_path) if xodr_path else None
    if resolved_xodr is None and scene.get("source_xodr"):
        cand = root / scene["source_xodr"]
        if cand.is_file():
            resolved_xodr = cand
    if resolved_xodr is None:
        xodrs = sorted(root.glob("*.xodr"))
        if xodrs:
            resolved_xodr = xodrs[0]

    if resolved_xodr and resolved_xodr.is_file():
        roads = parse_xodr_roads(resolved_xodr)
    else:
        rn_path = root / "roads" / "road_network.json"
        if not rn_path.is_file():
            rn_path = root / "runtime" / "roads" / "road_network.json"
        roads = load_roads_from_network_json(json.loads(rn_path.read_text(encoding="utf-8")))

    ex_path = root / "editor" / "exclusion_zones.json"
    exclusion_zones = (
        json.loads(ex_path.read_text(encoding="utf-8")) if ex_path.is_file() else {}
    )

    # Load optional manual delta layer
    manual_delta: Optional[Dict[str, Any]] = None
    md_path = Path(manual_delta_path) if manual_delta_path else (root / "editor" / "modifications" / "manual_delta.json")
    if md_path.is_file():
        manual_delta = json.loads(md_path.read_text(encoding="utf-8"))

    # Keep only base facility instances (never duplicate auto/manual instances on re-run!)
    base_instances = [
        inst
        for inst in scene.get("instances", [])
        if inst.get("layer", "base") == "base"
    ]
    for bi in base_instances:
        bi.setdefault("layer", "base")
        bi.setdefault("collection", "Base_ReadOnly")

    layer = generate_surface_and_environment_layer(
        map_id=map_id,
        roads=roads,
        exclusion_zones=exclusion_zones,
        base_instances=base_instances,
        map_seed=map_seed,
        surface_variant=surface_variant,
        crack_variant=crack_variant,
        patch_variant=patch_variant,
        env_variant=env_variant,
        tile_size_m=tile_size_m,
        tile_order=tile_order,
        profile_preset=profile_preset,
        include_seam_benchmark_crack=include_seam_benchmark_crack,
        manual_delta=manual_delta,
        selected_assets=selected_assets,
    )

    editor_dir = root / "editor"
    editor_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Write surface_modifications.json (consumed directly by map_validator!)
    surface_mods = {
        "schema_version": 1,
        "algo_version": ALGO_VERSION,
        "map_id": map_id,
        "map_seed": map_seed,
        "surface_variant": surface_variant,
        "crack_variant": layer["crack_variant"],
        "patch_variant": layer["patch_variant"],
        "paving_segments": layer["paving_segments"],
        "wheel_tracks": layer["wheel_tracks"],
        "cracks": layer["cracks"],
        "patches": layer["patches"],
        "marking_wear": layer["marking_wear"],
        "micro_surface": layer["micro_surface"],
        "tile_surface_index": layer["tile_surface_index"],
        "segment_stats": layer["segment_stats"],
    }
    (editor_dir / "surface_modifications.json").write_text(
        json.dumps(surface_mods, indent=2) + "\n", encoding="utf-8"
    )

    # Write surface_grid.json (consumed directly by map_validator autocorrelation check!)
    (editor_dir / "surface_grid.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "map_id": map_id,
                "map_seed": map_seed,
                "surface_variant": surface_variant,
                "luminance_grid": layer["luminance_grid"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Write auto_layer.json summary
    (editor_dir / "auto_layer.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "algo_version": ALGO_VERSION,
                "map_id": map_id,
                "map_seed": map_seed,
                "surface_variant": surface_variant,
                "env_variant": env_variant,
                "profile_preset": profile_preset,
                "segment_stats": layer["segment_stats"],
                "auto_instance_count": len(layer["auto_instances"]),
                "manual_instance_count": len(layer["manual_instances"]),
                "manual_conflict_count": len(layer["manual_conflicts"]),
                "manual_layer_empty": len(layer["manual_instances"]) == 0,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Write conflict manifest when manual delta was supplied or conflicts exist
    if manual_delta is not None or layer["manual_conflicts"]:
        (reports_dir / "manual_delta_conflicts.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "map_id": map_id,
                    "conflict_count": len(layer["manual_conflicts"]),
                    "conflicts": layer["manual_conflicts"],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    # Merge base + auto + manual instances cleanly into editor/scene.json
    merged_instances = list(base_instances) + list(layer["auto_instances"]) + list(layer["manual_instances"])
    scene["instances"] = merged_instances
    scene["map_seed"] = int(map_seed)
    scene["surface_variant"] = int(surface_variant)
    scene["env_variant"] = int(env_variant)
    scene["collections"] = {
        "Base_ReadOnly": [i["instance_id"] for i in base_instances],
        "Auto_Generated": [i["instance_id"] for i in layer["auto_instances"]],
        "Manual_Delta": [i["instance_id"] for i in layer["manual_instances"]],
        "Proxies": [f"{t['chunk_id']}_collision" for t in scene.get("tiles", [])],
        "Inspection_Cameras": ["cam_front_1080p", "cam_side_1080p", "cam_fisheye_1280x1080"],
    }
    scene_path.write_text(json.dumps(scene, indent=2) + "\n", encoding="utf-8")

    # Update editor/generation.yaml metadata
    gen_yaml = editor_dir / "generation.yaml"
    gen_yaml.write_text(
        "\n".join(
            [
                "schema_version: 1",
                f"map_id: {map_id}",
                f"source_xodr: {scene.get('source_xodr', '')}",
                f"tile_size_m: {tile_size_m}",
                f"map_seed: {int(map_seed)}",
                f"surface_variant: {int(surface_variant)}",
                f"env_variant: {int(env_variant)}",
                f"profile_preset: {profile_preset}",
                f"surface_algo_version: {ALGO_VERSION}",
                "converter_version: 1.0.0",
                "",
            ]
        ),
        encoding="utf-8",
    )

    return layer


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="gs-sim Deterministic 4-Scale Road Surface & Environment Variation Engine"
    )
    parser.add_argument("--map-dir", required=True)
    parser.add_argument("--xodr", default=None)
    parser.add_argument("--map-seed", type=int, default=42)
    parser.add_argument("--surface-variant", type=int, default=0)
    parser.add_argument("--crack-variant", type=int, default=None)
    parser.add_argument("--patch-variant", type=int, default=None)
    parser.add_argument("--env-variant", type=int, default=0)
    parser.add_argument("--profile-preset", default="benchmark_3seg", choices=("benchmark_3seg", "m3_6seg"))
    parser.add_argument("--manual-delta", default=None)
    args = parser.parse_args(argv)

    layer = apply_surface_variation_to_map(
        args.map_dir,
        xodr_path=args.xodr,
        map_seed=args.map_seed,
        surface_variant=args.surface_variant,
        crack_variant=args.crack_variant,
        patch_variant=args.patch_variant,
        env_variant=args.env_variant,
        profile_preset=args.profile_preset,
        manual_delta_path=args.manual_delta,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "map_id": layer["map_id"],
                "cracks": len(layer["cracks"]),
                "patches": len(layer["patches"]),
                "auto_instances": len(layer["auto_instances"]),
                "manual_instances": len(layer["manual_instances"]),
                "manual_conflicts": len(layer["manual_conflicts"]),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
