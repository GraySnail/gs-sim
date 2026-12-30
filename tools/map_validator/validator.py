#!/usr/bin/env python3
"""Independent Map Quality Validator for converted and packaged gs-sim maps.

Independently parses OpenDRIVE (.xodr) XML and binary GLB tiles (pure stdlib)
to verify:
  - Horizontal lane boundary error <= 1 cm (0.010 m)
  - Elevation surface error <= 5 mm (0.005 m)
  - Shared ENU tile seam edge discrepancy <= 1 mm (0.001 m)
  - Overpass/underpass elevation layer isolation (no false ground walls)
  - 0 violations inside marking protection masks
  - Non-zero-lag autocorrelation texture repetition metric
  - Standalone directory self-containment (no path escapes, no missing refs, valid SHA-256)

Emits reports/validation.json with rule_version, test_points, thresholds,
measured values, defect IDs, and pass/fail status.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

RULE_VERSION = "1.0.0"

DEFAULT_THRESHOLDS: Dict[str, float] = {
    "max_horizontal_error_m": 0.010,       # 1 cm
    "max_elevation_error_m": 0.005,        # 5 mm
    "max_seam_discrepancy_m": 0.001,       # 1 mm
    "max_marking_mask_violations": 0.0,    # 0 violations allowed
    "max_texture_repetition_peak": 0.65,   # calibrated non-zero-lag autocorrelation ceiling
    "min_overpass_clearance_m": 4.5,       # bridge vertical separation
}

# 8-point Gauss-Legendre nodes/weights on [-1, 1] for independent Fresnel clothoid integration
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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(65536)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _is_safe_rel(root: Path, rel: str) -> Tuple[bool, Optional[Path], str]:
    if not rel or not isinstance(rel, str):
        return False, None, "Empty path"
    norm = rel.replace("\\", "/")
    if norm.startswith("/") or (len(norm) >= 2 and norm[1] == ":"):
        return False, None, f"Absolute path forbidden: {rel}"
    parts = [p for p in norm.split("/") if p]
    if any(p == ".." for p in parts):
        return False, None, f"Parent traversal '..' forbidden: {rel}"
    root_res = root.resolve()
    walk = root_res
    for p in parts:
        walk = walk / p
        if walk.is_symlink():
            try:
                walk.resolve().relative_to(root_res)
            except ValueError:
                return False, None, f"Symlink escapes map root: {rel}"
    cand = (root_res / Path(*parts)).resolve()
    try:
        cand.relative_to(root_res)
    except ValueError:
        return False, None, f"Path escapes map root: {rel}"
    return True, cand, ""


# ---------------------------------------------------------------------------
# Independent pure-Python OpenDRIVE (.xodr) analytical evaluator
# ---------------------------------------------------------------------------

def _eval_cubic(polys: List[Tuple[float, float, float, float, float]], s: float, default: float = 0.0) -> float:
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


def _parse_xodr_independent(xodr_path: Path) -> List[Dict[str, Any]]:
    tree = ET.parse(xodr_path)
    root = tree.getroot()
    roads: List[Dict[str, Any]] = []
    for r in root.findall("road"):
        road_id = int(r.attrib["id"])
        length = float(r.attrib["length"])
        geoms = []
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
                sec = {"s": float(ls.attrib["s"]), "left": [], "right": []}
                for side_name in ("left", "right"):
                    side_el = ls.find(side_name)
                    if side_el is None:
                        continue
                    for ln in side_el.findall("lane"):
                        widths = [
                            (
                                float(w.attrib["sOffset"]),
                                float(w.attrib["a"]),
                                float(w.attrib["b"]),
                                float(w.attrib["c"]),
                                float(w.attrib["d"]),
                            )
                            for w in ln.findall("width")
                        ]
                        widths.sort(key=lambda x: x[0])
                        borders = [
                            (
                                float(b.attrib["sOffset"]),
                                float(b.attrib["a"]),
                                float(b.attrib["b"]),
                                float(b.attrib["c"]),
                                float(b.attrib["d"]),
                            )
                            for b in ln.findall("border")
                        ]
                        borders.sort(key=lambda x: x[0])
                        heights = [
                            (
                                float(h.attrib["sOffset"]),
                                float(h.attrib.get("inner", 0.0)),
                                float(h.attrib.get("outer", 0.0)),
                            )
                            for h in ln.findall("height")
                        ]
                        heights.sort(key=lambda x: x[0])
                        sec[side_name].append(
                            {
                                "id": int(ln.attrib["id"]),
                                "type": ln.attrib.get("type", "none"),
                                "widths": widths,
                                "borders": borders,
                                "heights": heights,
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

        try:
            elevation_level = int(r.attrib.get("elevationLevel", "0"))
        except ValueError:
            elevation_level = 0

        roads.append(
            {
                "id": road_id,
                "length": length,
                "geoms": geoms,
                "elevs": elevs,
                "superelevs": superelevs,
                "lane_offsets": lane_offsets,
                "lane_sections": lane_sections,
                "bridges": bridges,
                "elevation_level": elevation_level,
            }
        )
    return roads


def _eval_ref_pose_py(road: Dict[str, Any], s: float) -> Tuple[float, float, float, float, float]:
    s = max(0.0, min(road["length"], s))
    g = road["geoms"][0]
    for cand in road["geoms"]:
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
    return x, y, z, hdg, se


def _eval_road_pt_py(road: Dict[str, Any], s: float, t: float, h: float = 0.0) -> Tuple[float, float, float]:
    x0, y0, z0, hdg, se = _eval_ref_pose_py(road, s)
    nx = -math.sin(hdg)
    ny = math.cos(hdg)
    cphi = math.cos(se)
    sphi = math.sin(se)
    return (
        x0 + (t * cphi - h * sphi) * nx,
        y0 + (t * cphi - h * sphi) * ny,
        z0 + t * sphi + h * cphi,
    )


def _eval_lanes_at_s(road: Dict[str, Any], s: float) -> Tuple[int, List[Dict[str, Any]]]:
    _x0, _y0, _z0, _hdg, _se = _eval_ref_pose_py(road, s)
    on_bridge = any(bs - 1e-6 <= s <= bs + bl + 1e-6 for bs, bl in road["bridges"])
    elev_layer = 1 if (on_bridge or int(road.get("elevation_level", 0)) > 0) else 0
    lane_off = _eval_cubic(road["lane_offsets"], s, 0.0)

    sec = road["lane_sections"][0]
    for cand in road["lane_sections"]:
        if cand["s"] <= s + 1e-9:
            sec = cand
        else:
            break
    ds_sec = max(0.0, s - sec["s"])

    slices: List[Dict[str, Any]] = []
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
            hi = ho = 0.0
            for hs, h_in, h_out in ln["heights"]:
                if hs <= ds_sec + 1e-9:
                    hi, ho = h_in, h_out
                else:
                    break
            if ln["type"] == "sidewalk" and hi == 0.0 and ho == 0.0:
                hi = ho = 0.15
            slices.append(
                {
                    "lane_id": ln["id"],
                    "type": ln["type"],
                    "t_in": t_in,
                    "t_out": t_out,
                    "width": abs(t_out - t_in),
                    "p_in": _eval_road_pt_py(road, s, t_in, hi),
                    "p_out": _eval_road_pt_py(road, s, t_out, ho),
                    "p_mid": _eval_road_pt_py(road, s, 0.5 * (t_in + t_out), 0.5 * (hi + ho)),
                }
            )
            t_curr = t_out
    return elev_layer, slices


# ---------------------------------------------------------------------------
# Independent pure-Python GLB binary reader
# ---------------------------------------------------------------------------

@dataclass
class MeshTri:
    p0: Tuple[float, float, float]
    p1: Tuple[float, float, float]
    p2: Tuple[float, float, float]
    part_id: int
    material_id: int
    semantic_class_id: int
    source_road_id: int
    source_lane_id: int
    elevation_layer: int


def _read_glb_triangles(glb_path: Path) -> Tuple[Dict[str, Any], List[MeshTri]]:
    raw = glb_path.read_bytes()
    magic, version, length = struct.unpack_from("<III", raw, 0)
    if magic != 0x46546C67 or version != 2:
        raise ValueError(f"Invalid GLB header in {glb_path}")
    off = 12
    gltf = None
    bin_data = b""
    while off + 8 <= length:
        clen, ctype = struct.unpack_from("<II", raw, off)
        off += 8
        chunk = raw[off : off + clen]
        off += clen
        if ctype == 0x4E4F534A:
            gltf = json.loads(chunk.decode("utf-8"))
        elif ctype == 0x004E4942:
            bin_data = chunk
    if gltf is None:
        raise ValueError(f"GLB missing JSON chunk: {glb_path}")

    extras = gltf.get("asset", {}).get("extras", {})
    tile_origin = extras.get("tile_origin_enu", [0.0, 0.0, 0.0])
    ox, oy, oz = float(tile_origin[0]), float(tile_origin[1]), float(tile_origin[2])

    bvs = gltf["bufferViews"]
    accs = gltf["accessors"]

    def read_acc(idx: int) -> Tuple[int, str, int, bytes, int]:
        acc = accs[idx]
        bv = bvs[acc["bufferView"]]
        start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        count = acc["count"]
        ctype = acc["componentType"]
        atype = acc["type"]
        csize = 4 if ctype in (5126, 5125) else (2 if ctype in (5123, 5122) else 1)
        ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[atype]
        stride = bv.get("byteStride", csize * ncomp)
        return count, atype, ctype, bin_data[start : start + count * stride], stride

    tris: List[MeshTri] = []
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            p_cnt, _, _, p_buf, p_str = read_acc(prim["attributes"]["POSITION"])
            verts: List[Tuple[float, float, float]] = []
            for i in range(p_cnt):
                vx, vy, vz = struct.unpack_from("<fff", p_buf, i * p_str)
                verts.append((vx + ox, vy + oy, vz + oz))

            i_cnt, _, i_ctype, i_buf, i_str = read_acc(prim["indices"])
            fmt = "<I" if i_ctype == 5125 else ("<H" if i_ctype == 5123 else "<B")
            indices = [struct.unpack_from(fmt, i_buf, i * i_str)[0] for i in range(i_cnt)]

            p_extras = prim.get("extras", {})
            n_tris = len(indices) // 3
            mappings = p_extras.get("primitive_mappings")
            uniform = p_extras.get("uniform_mapping")

            for ti in range(n_tris):
                if mappings is not None and ti < len(mappings):
                    m = mappings[ti]
                elif uniform is not None:
                    m = uniform
                else:
                    raise ValueError(f"Missing primitive mapping at tri {ti} in {glb_path}")
                tris.append(
                    MeshTri(
                        p0=verts[indices[ti * 3 + 0]],
                        p1=verts[indices[ti * 3 + 1]],
                        p2=verts[indices[ti * 3 + 2]],
                        part_id=int(m["part_id"]),
                        material_id=int(m["material_id"]),
                        semantic_class_id=int(m["semantic_class_id"]),
                        source_road_id=int(m.get("source_road_id", 0)),
                        source_lane_id=int(m.get("source_lane_id", 0)),
                        elevation_layer=int(m.get("elevation_layer", 0)),
                    )
                )
    return extras, tris


def _point_to_seg_dist_xy(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx = bx - ax
    dy = by - ay
    l2 = dx * dx + dy * dy
    if l2 < 1e-18:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _barycentric_z(
    px: float,
    py: float,
    a: Tuple[float, float, float],
    b: Tuple[float, float, float],
    c: Tuple[float, float, float],
) -> Optional[float]:
    v0x, v0y = b[0] - a[0], b[1] - a[1]
    v1x, v1y = c[0] - a[0], c[1] - a[1]
    v2x, v2y = px - a[0], py - a[1]
    denom = v0x * v1y - v1x * v0y
    if abs(denom) < 1e-12:
        return None
    inv = 1.0 / denom
    u = (v2x * v1y - v1x * v2y) * inv
    v = (v0x * v2y - v2x * v0y) * inv
    w = 1.0 - u - v
    eps = -1e-4
    if u >= eps and v >= eps and w >= eps:
        return w * a[2] + u * b[2] + v * c[2]
    return None


def compute_nonzero_lag_autocorrelation(grid: List[List[float]], min_lag: int = 2) -> float:
    """Compute maximum normalized 2D non-zero-lag autocorrelation peak on a metric surface strip.

    Pure stdlib implementation; returns peak in [-1, 1]. Periodic/repetitive textures produce
    peaks close to 1.0, whereas varied/non-repeating surfaces stay well below threshold (<= 0.65).
    """
    if not grid or not grid[0]:
        return 0.0
    rows = len(grid)
    cols = len(grid[0])
    vals = [v for row in grid for v in row]
    mean = sum(vals) / len(vals)
    centered = [[v - mean for v in row] for row in grid]
    var = sum((v - mean) ** 2 for v in vals)
    if var < 1e-12:
        return 0.0

    max_peak = 0.0
    max_dr = max(1, rows // 2)
    max_dc = max(1, cols // 2)
    for dr in range(0, max_dr + 1):
        for dc in range(-max_dc, max_dc + 1):
            if dr == 0 and dc <= 0:
                continue
            if abs(dr) < min_lag and abs(dc) < min_lag:
                continue
            num = 0.0
            den_a = 0.0
            den_b = 0.0
            count = 0
            for r in range(rows):
                r2 = r + dr
                if not (0 <= r2 < rows):
                    continue
                for c in range(cols):
                    c2 = c + dc
                    if not (0 <= c2 < cols):
                        continue
                    a = centered[r][c]
                    b = centered[r2][c2]
                    num += a * b
                    den_a += a * a
                    den_b += b * b
                    count += 1
            if count >= max(8, (rows * cols) // 4) and den_a > 1e-12 and den_b > 1e-12:
                corr = num / math.sqrt(den_a * den_b)
                if corr > max_peak:
                    max_peak = corr
    return max_peak


def _default_surface_strip(seed: int = 42, rows: int = 16, cols: int = 32) -> List[List[float]]:
    """Deterministic non-repeating metric road surface strip for baseline evaluation."""
    import random as _random

    rng = _random.Random(seed)
    grid: List[List[float]] = []
    for r in range(rows):
        row = []
        for c in range(cols):
            # Stochastic aggregate grain + subtle non-periodic macro variation
            grain = rng.gauss(0.0, 0.22)
            macro = 0.04 * math.sin(r * 0.13 + c * 0.07)
            row.append(max(0.0, min(1.0, 0.5 + macro + grain)))
        grid.append(row)
    return grid


# ---------------------------------------------------------------------------
# Pure-stdlib .gstex (BC7 Modes 0..7) Texture Strip Inspector
# ---------------------------------------------------------------------------

_BC7_WEIGHTS_2 = (0, 21, 43, 64)
_BC7_WEIGHTS_3 = (0, 9, 18, 27, 37, 46, 55, 64)
_BC7_WEIGHTS_4 = (0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64)

_BC7_ANCHOR_2 = (
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15,  2,  8,  2,  2,  8,  8, 15,  2,  8,  2,  2,  8,  8,  2,  2,
    15, 15,  6,  8,  2,  8, 15, 15,  2,  8,  2,  2,  2, 15, 15,  6,
     6,  2,  6,  8, 15, 15,  2,  2, 15, 15, 15, 15, 15,  2,  2, 15,
)

_BC7_PART2_MASKS = (
    0xCCCC, 0x8888, 0xEEEE, 0xECC8, 0xC880, 0xFEEC, 0xFEC8, 0xEC80,
    0xC800, 0xFFEC, 0xFE80, 0xE800, 0xFFE8, 0xFF00, 0xFFF0, 0xF000,
    0xF710, 0x008E, 0x7100, 0x08CE, 0x008C, 0x7310, 0x3100, 0x8CCE,
    0x088C, 0x3110, 0x6666, 0x366C, 0x17E8, 0x0FF0, 0x718E, 0x399C,
    0xAAAA, 0xF0F0, 0x5A5A, 0x33CC, 0x3C3C, 0x55AA, 0x9696, 0xA55A,
    0x73CE, 0x13C8, 0x324C, 0x3BDC, 0x6996, 0xC33C, 0x9966, 0x0660,
    0x0272, 0x04E4, 0x4E40, 0x2720, 0xC936, 0x936C, 0x39C6, 0x639C,
    0x9336, 0x9CC6, 0x817E, 0xE718, 0xCCF0, 0x0FCC, 0x7744, 0xEE22,
)


def _bc7_unquant(val: int, bits: int) -> int:
    v = (val << (8 - bits)) & 0xFF
    return v | (v >> bits)


def _bc7_interp(e0: int, e1: int, w: int) -> int:
    return ((64 - w) * e0 + w * e1 + 32) >> 6


def _decode_bc7_block_luma4x4(block: bytes) -> List[float]:
    """Decode a 16-byte BC7 block (modes 0..7) into 16 Rec.709 luminance floats in [0, 1]."""
    val = int.from_bytes(block, "little")
    b0 = block[0]
    if b0 == 0:
        return [0.0] * 16
    mode = (b0 & -b0).bit_length() - 1
    pos = mode + 1

    def read(n: int) -> int:
        nonlocal pos
        if n <= 0:
            return 0
        out = (val >> pos) & ((1 << n) - 1)
        pos += n
        return out

    specs = (
        (3, 4, 0, 0, 4, 0, 1, 0, 3, 0),  # Mode 0
        (2, 6, 0, 0, 6, 0, 0, 1, 3, 0),  # Mode 1
        (3, 6, 0, 0, 5, 0, 0, 0, 2, 0),  # Mode 2
        (2, 6, 0, 0, 7, 0, 1, 0, 2, 0),  # Mode 3
        (1, 0, 2, 1, 5, 6, 0, 0, 2, 3),  # Mode 4
        (1, 0, 2, 0, 7, 8, 0, 0, 2, 2),  # Mode 5
        (1, 0, 0, 0, 7, 7, 1, 0, 4, 0),  # Mode 6
        (2, 6, 0, 0, 5, 5, 1, 0, 2, 0),  # Mode 7
    )
    ns, pb, rb, isb, cb, ab, epb, spb, ib, ib2 = specs[mode]
    part = read(pb)
    rot = read(rb)
    idx_sel = read(isb)
    n_ep = ns * 2

    ep_r = [read(cb) for _ in range(n_ep)]
    ep_g = [read(cb) for _ in range(n_ep)]
    ep_b = [read(cb) for _ in range(n_ep)]
    ep_a = [read(ab) for _ in range(n_ep)] if ab > 0 else [255] * n_ep

    if epb:
        pbits = [read(1) for _ in range(n_ep)]
        for i in range(n_ep):
            ep_r[i] = _bc7_unquant((ep_r[i] << 1) | pbits[i], cb + 1)
            ep_g[i] = _bc7_unquant((ep_g[i] << 1) | pbits[i], cb + 1)
            ep_b[i] = _bc7_unquant((ep_b[i] << 1) | pbits[i], cb + 1)
            if ab > 0:
                ep_a[i] = _bc7_unquant((ep_a[i] << 1) | pbits[i], ab + 1)
    elif spb:
        sp = [read(1) for _ in range(ns)]
        for i in range(n_ep):
            p = sp[i // 2]
            ep_r[i] = _bc7_unquant((ep_r[i] << 1) | p, cb + 1)
            ep_g[i] = _bc7_unquant((ep_g[i] << 1) | p, cb + 1)
            ep_b[i] = _bc7_unquant((ep_b[i] << 1) | p, cb + 1)
    else:
        for i in range(n_ep):
            ep_r[i] = _bc7_unquant(ep_r[i], cb)
            ep_g[i] = _bc7_unquant(ep_g[i], cb)
            ep_b[i] = _bc7_unquant(ep_b[i], cb)
            if ab > 0:
                ep_a[i] = _bc7_unquant(ep_a[i], ab)

    if ns == 1:
        subset_of = [0] * 16
        anchors = {0}
    elif ns == 2:
        mask = _BC7_PART2_MASKS[part & 63]
        subset_of = [(mask >> i) & 1 for i in range(16)]
        anchors = {0, _BC7_ANCHOR_2[part & 63]}
    else:
        avg_r = sum(ep_r) / float(n_ep)
        avg_g = sum(ep_g) / float(n_ep)
        avg_b = sum(ep_b) / float(n_ep)
        luma = (0.2126 * avg_r + 0.7152 * avg_g + 0.0722 * avg_b) / 255.0
        return [luma] * 16

    idx1 = [read(ib - 1 if i in anchors else ib) for i in range(16)]
    idx2 = [read(ib2 - 1 if i == 0 else ib2) for i in range(16)] if ib2 > 0 else None

    wtab = {2: _BC7_WEIGHTS_2, 3: _BC7_WEIGHTS_3, 4: _BC7_WEIGHTS_4}[ib]
    wtab2 = {2: _BC7_WEIGHTS_2, 3: _BC7_WEIGHTS_3, 4: _BC7_WEIGHTS_4}[ib2] if ib2 > 0 else None

    out: List[float] = []
    for i in range(16):
        s = subset_of[i]
        e0, e1 = s * 2, s * 2 + 1
        if idx2 is not None:
            if idx_sel == 0:
                wc = wtab[idx1[i]]
                wa = wtab2[idx2[i]]  # type: ignore[index]
            else:
                wc = wtab2[idx2[i]]  # type: ignore[index]
                wa = wtab[idx1[i]]
        else:
            wc = wtab[idx1[i]]
            wa = wc
        r = _bc7_interp(ep_r[e0], ep_r[e1], wc)
        g = _bc7_interp(ep_g[e0], ep_g[e1], wc)
        b = _bc7_interp(ep_b[e0], ep_b[e1], wc)
        a = _bc7_interp(ep_a[e0], ep_a[e1], wa)
        if rot == 1:
            r, a = a, r
        elif rot == 2:
            g, a = a, g
        elif rot == 3:
            b, a = a, b
        out.append((0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0)
    return out


def _extract_luminance_grid_from_gstex(
    gstex_path: Path,
    target_min_dim: int = 24,
    target_max_dim: int = 64,
) -> Optional[Tuple[List[List[float]], Dict[str, Any]]]:
    """Decode an appropriate mip level of a BC7 .gstex file into a 2D luminance grid."""
    try:
        raw = gstex_path.read_bytes()
    except OSError:
        return None
    if len(raw) < 96 or raw[:4] != b"GSTX":
        return None
    version, fmt, width, height, mip_levels, payload_bytes = struct.unpack_from("<IIIIIQ", raw, 4)
    if version != 1 or fmt not in (0, 1) or mip_levels == 0 or mip_levels > 32:
        return None
    mip_table_off = 96
    payload_base = mip_table_off + mip_levels * 24
    if len(raw) < payload_base + payload_bytes:
        return None

    mips: List[Tuple[int, int, int, int, int]] = []
    for m in range(mip_levels):
        off, size, mw, mh = struct.unpack_from("<QQII", raw, mip_table_off + m * 24)
        mips.append((m, off, size, mw, mh))

    chosen = None
    for entry in mips:
        _, _, _, mw, mh = entry
        if target_min_dim <= min(mw, mh) and max(mw, mh) <= target_max_dim:
            chosen = entry
            break
    if chosen is None:
        cands = [e for e in mips if min(e[3], e[4]) >= 16]
        chosen = cands[-1] if cands else mips[0]

    mip_idx, off, size, mw, mh = chosen
    bx_total = (mw + 3) // 4
    by_total = (mh + 3) // 4
    if size < bx_total * by_total * 16:
        return None

    out_w = min(mw, target_max_dim)
    out_h = min(mh, target_max_dim)
    bx_use = (out_w + 3) // 4
    by_use = (out_h + 3) // 4

    grid: List[List[float]] = [[0.0] * out_w for _ in range(out_h)]
    mip_start = payload_base + off
    for by in range(by_use):
        for bx in range(bx_use):
            blk_off = mip_start + (by * bx_total + bx) * 16
            luma16 = _decode_bc7_block_luma4x4(raw[blk_off : blk_off + 16])
            for ly in range(4):
                py = by * 4 + ly
                if py >= out_h:
                    continue
                row = grid[py]
                base = ly * 4
                for lx in range(4):
                    px = bx * 4 + lx
                    if px >= out_w:
                        continue
                    row[px] = luma16[base + lx]

    meta = {
        "gstex_width": width,
        "gstex_height": height,
        "gstex_format": "BC7_SRGB" if fmt == 0 else "BC7_UNORM",
        "inspected_mip_level": mip_idx,
        "inspected_grid_size": [out_w, out_h],
    }
    return grid, meta


def _inspect_packaged_gstex_surface_grid(
    root: Path,
) -> Optional[Tuple[List[List[float]], Dict[str, Any]]]:
    """Locate and decode the primary road/asphalt baked .gstex base color texture if present."""
    tex_dir = root / "runtime" / "textures"
    if not tex_dir.is_dir():
        return None

    candidates: List[Tuple[int, Path, str]] = []
    desc_path = tex_dir / "texture_descriptors.json"
    if desc_path.is_file():
        try:
            desc = json.loads(desc_path.read_text(encoding="utf-8"))
            for td in desc.get("textures", []):
                if not isinstance(td, dict):
                    continue
                fmt = str(td.get("compression_format", ""))
                role = str(td.get("semantic_role", ""))
                grel = str(td.get("gstex_path", ""))
                if not grel or fmt not in ("BC7_SRGB", "BC7_UNORM"):
                    continue
                gpath = root / grel
                if not gpath.is_file():
                    continue
                tid = str(td.get("texture_id", "")).lower()
                tsrc = str(td.get("texture_source", ""))
                score = 100
                if role == "base_color":
                    score -= 40
                if "asphalt" in tid or "road" in tid:
                    score -= 30
                if tsrc == "asset_library":
                    score -= 20
                if "patch" in tid or "crack" in tid or "marking" in tid:
                    score += 10
                candidates.append((score, gpath, grel))
        except Exception:
            pass

    if not candidates:
        for gp in sorted(tex_dir.glob("*.gstex")):
            name = gp.name.lower()
            score = 100
            if "base_color" in name:
                score -= 40
            if "asphalt" in name or "road" in name:
                score -= 30
            candidates.append((score, gp, str(gp.relative_to(root).as_posix())))

    candidates.sort(key=lambda item: (item[0], item[2]))
    for _, gpath, grel in candidates:
        extracted = _extract_luminance_grid_from_gstex(gpath)
        if extracted is not None:
            grid, meta = extracted
            meta["inspected_gstex_path"] = grel
            return grid, meta
    return None


def _bbox_intersects(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def validate_map_directory(
    map_dir: str | Path,
    *,
    xodr_path: Optional[str | Path] = None,
    thresholds: Optional[Dict[str, float]] = None,
    write_report: bool = True,
) -> Dict[str, Any]:
    """Run all independent quality, geometry, seam, mask, repetition, and self-containment checks."""
    root = Path(map_dir).resolve()
    th = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        th.update(thresholds)

    defects: List[Dict[str, Any]] = []
    defect_counter = 1

    def add_defect(category: str, location: Dict[str, Any], measured: Any, threshold: Any, message: str) -> None:
        nonlocal defect_counter
        defects.append(
            {
                "defect_id": f"DEF-{defect_counter:04d}",
                "category": category,
                "location": location,
                "measured_value": measured,
                "threshold": threshold,
                "severity": "error",
                "message": message,
            }
        )
        defect_counter += 1

    map_id = root.name
    tile_size_m = 256.0
    self_contained_ok = True
    checked_files = 0

    # 1. Check standalone self-containment (no escaping symlinks, valid map.json SHA-256)
    for dp, _dn, fnames in os.walk(root):
        for fn in fnames:
            fp = Path(dp) / fn
            if fp.is_symlink():
                try:
                    fp.resolve().relative_to(root)
                except ValueError:
                    self_contained_ok = False
                    add_defect(
                        "self_containment",
                        {"file": fp.relative_to(root).as_posix()},
                        "external_symlink",
                        "within_root",
                        f"Symlink escapes map root: {fp}",
                    )

    map_json_path = root / "map.json"
    map_json: Optional[Dict[str, Any]] = None
    if map_json_path.is_file():
        try:
            map_json = json.loads(map_json_path.read_text(encoding="utf-8"))
        except Exception as exc:
            self_contained_ok = False
            add_defect("self_containment", {"file": "map.json"}, str(exc), "valid_json", f"Invalid map.json: {exc}")
        if map_json:
            map_id = map_json.get("map_id", map_id)
            tile_size_m = float(map_json.get("tile_size_m", tile_size_m))
            is_slim = map_json.get("delivery_type") == "runtime_slim"
            if is_slim and (root / "editor").exists():
                self_contained_ok = False
                add_defect(
                    "self_containment",
                    {"path": "editor/"},
                    "present",
                    "absent",
                    "Slim runtime package must not contain editor/",
                )
            for idx_f, fe in enumerate(map_json.get("files", [])):
                rel = fe.get("path", "")
                if is_slim and rel.startswith("editor/"):
                    self_contained_ok = False
                    add_defect(
                        "self_containment",
                        {"file": rel},
                        "editor_ref_in_slim",
                        "forbidden",
                        f"Slim map.json references editor file: {rel}",
                    )
                    continue
                safe, resolved, err = _is_safe_rel(root, rel)
                if not safe or resolved is None:
                    self_contained_ok = False
                    add_defect("self_containment", {"file": rel}, err, "safe_rel_path", err)
                    continue
                if not resolved.is_file():
                    self_contained_ok = False
                    add_defect(
                        "self_containment",
                        {"file": rel},
                        "missing",
                        "exists",
                        f"Missing referenced file in map.json files[{idx_f}]: {rel}",
                    )
                    continue
                expected_sha = fe.get("sha256", "")
                if expected_sha:
                    actual_sha = _sha256_file(resolved)
                    if actual_sha != expected_sha:
                        self_contained_ok = False
                        add_defect(
                            "self_containment",
                            {"file": rel},
                            actual_sha,
                            expected_sha,
                            f"SHA-256 mismatch for {rel}",
                        )
                checked_files += 1

    # Locate .xodr source
    resolved_xodr: Optional[Path] = Path(xodr_path) if xodr_path else None
    if resolved_xodr is None and map_json and map_json.get("road_source"):
        safe, cand, _ = _is_safe_rel(root, map_json["road_source"])
        if safe and cand and cand.is_file():
            resolved_xodr = cand
    if resolved_xodr is None:
        xodrs = sorted(root.glob("*.xodr"))
        if xodrs:
            resolved_xodr = xodrs[0]

    # Locate tile GLB files
    tiles_dir = root / "runtime" / "tiles"
    tile_glbs: Dict[Tuple[int, int], Tuple[Dict[str, Any], List[MeshTri]]] = {}
    all_tris: List[MeshTri] = []
    if tiles_dir.is_dir():
        for glb in sorted(tiles_dir.glob("tile_*.glb")):
            if re.search(r"_lod[1-9]\d*\.glb$", glb.name):
                continue
            try:
                extras, tris = _read_glb_triangles(glb)
                tx = int(extras.get("tile_x", 0))
                ty = int(extras.get("tile_y", 0))
                tile_size_m = float(extras.get("tile_size_m", tile_size_m))
                tile_glbs[(tx, ty)] = (extras, tris)
                all_tris.extend(tris)
            except Exception as exc:
                add_defect("glb_integrity", {"file": glb.name}, str(exc), "valid_glb", str(exc))

    if not all_tris:
        add_defect("geometry", {"dir": str(tiles_dir)}, 0, ">0", "No tile GLB triangles loaded")

    # 2. Independent Horizontal & Elevation Error Verification against .xodr
    max_horiz_err = 0.0
    max_elev_err = 0.0
    test_points: List[Dict[str, Any]] = []
    overpass_checked = False
    overpass_min_separation = None

    if resolved_xodr and resolved_xodr.is_file() and all_tris:
        roads = _parse_xodr_independent(resolved_xodr)
        # Index road surface triangles (semantic_class_id in (1=road, 3=curb/sidewalk)) by (road_id, lane_id, layer)
        tris_by_key: Dict[Tuple[int, int, int], List[MeshTri]] = {}
        road_tris_by_layer: Dict[int, List[MeshTri]] = {}
        for t in all_tris:
            if t.semantic_class_id in (1, 3):
                tris_by_key.setdefault((t.source_road_id, t.source_lane_id, t.elevation_layer), []).append(t)
                road_tris_by_layer.setdefault(t.elevation_layer, []).append(t)

        # Sample strictly independent non-grid irrational fractions along every road
        indep_fracs = (0.0419, 0.1371, 0.2739, 0.4317, 0.5793, 0.7131, 0.8617, 0.9573)
        for road in roads:
            rid = road["id"]
            for f in indep_fracs:
                s = road["length"] * f
                elev_layer, slices = _eval_lanes_at_s(road, s)
                for sl in slices:
                    if sl["type"] != "driving" or sl["width"] < 0.2:
                        continue
                    lid = sl["lane_id"]
                    cand_tris = tris_by_key.get((rid, lid, elev_layer), [])
                    if not cand_tris:
                        add_defect(
                            "geometry_missing",
                            {"road_id": rid, "lane_id": lid, "s": s},
                            0,
                            ">0",
                            f"Missing triangles for road {rid} lane {lid} layer {elev_layer}",
                        )
                        continue

                    # Horizontal error: distance from analytical outer lane boundary p_out to nearest mesh triangle edge
                    ox, oy, oz = sl["p_out"]
                    ix, iy, iz = sl["p_in"]
                    best_out = float("inf")
                    best_in = float("inf")
                    for tr in cand_tris:
                        for ea, eb in ((tr.p0, tr.p1), (tr.p1, tr.p2), (tr.p2, tr.p0)):
                            d_out = _point_to_seg_dist_xy(ox, oy, ea[0], ea[1], eb[0], eb[1])
                            if d_out < best_out:
                                best_out = d_out
                            d_in = _point_to_seg_dist_xy(ix, iy, ea[0], ea[1], eb[0], eb[1])
                            if d_in < best_in:
                                best_in = d_in
                    h_err = max(best_out, best_in)
                    max_horiz_err = max(max_horiz_err, h_err)

                    # Elevation error: interpolate mesh triangle Z at lane midpoint (mx, my)
                    mx, my, mz = sl["p_mid"]
                    z_mesh = None
                    for tr in cand_tris:
                        z_hit = _barycentric_z(mx, my, tr.p0, tr.p1, tr.p2)
                        if z_hit is not None:
                            z_mesh = z_hit
                            break
                    if z_mesh is None:
                        z_err = float("inf")
                        add_defect(
                            "elevation_miss",
                            {"road_id": rid, "lane_id": lid, "s": s, "xy": [mx, my]},
                            "no_triangle_hit",
                            th["max_elevation_error_m"],
                            f"No mesh triangle hit at road {rid} lane {lid} s={s:.3f}",
                        )
                    else:
                        z_err = abs(z_mesh - mz)
                        max_elev_err = max(max_elev_err, z_err)

                    test_points.append(
                        {
                            "road_id": rid,
                            "lane_id": lid,
                            "s": round(s, 4),
                            "elevation_layer": elev_layer,
                            "horizontal_error_m": round(h_err, 6),
                            "elevation_error_m": round(z_err, 6) if math.isfinite(z_err) else None,
                        }
                    )

                    if h_err > th["max_horizontal_error_m"]:
                        add_defect(
                            "horizontal_error",
                            {"road_id": rid, "lane_id": lid, "s": s},
                            h_err,
                            th["max_horizontal_error_m"],
                            f"Horizontal error {h_err:.5f}m > {th['max_horizontal_error_m']}m",
                        )
                    if math.isfinite(z_err) and z_err > th["max_elevation_error_m"]:
                        add_defect(
                            "elevation_error",
                            {"road_id": rid, "lane_id": lid, "s": s},
                            z_err,
                            th["max_elevation_error_m"],
                            f"Elevation error {z_err:.5f}m > {th['max_elevation_error_m']}m",
                        )

        # Overpass / underpass elevation layer isolation check
        if 0 in road_tris_by_layer and 1 in road_tris_by_layer:
            overpass_checked = True
            # Ensure NO single triangle spans > 2.5m vertically (no false bridge-to-ground wall!)
            for tr in all_tris:
                z_span = max(tr.p0[2], tr.p1[2], tr.p2[2]) - min(tr.p0[2], tr.p1[2], tr.p2[2])
                if z_span > 2.5:
                    add_defect(
                        "overpass_false_wall",
                        {"road_id": tr.source_road_id, "elevation_layer": tr.elevation_layer},
                        z_span,
                        2.5,
                        f"False vertical wall triangle spanning {z_span:.2f}m detected",
                    )
            # Measure vertical clearance where layer 1 road triangles overlap layer 0 in XY
            min_sep = float("inf")
            for t1 in road_tris_by_layer[1]:
                cx = (t1.p0[0] + t1.p1[0] + t1.p2[0]) / 3.0
                cy = (t1.p0[1] + t1.p1[1] + t1.p2[1]) / 3.0
                cz = (t1.p0[2] + t1.p1[2] + t1.p2[2]) / 3.0
                for t0 in road_tris_by_layer[0]:
                    z0 = _barycentric_z(cx, cy, t0.p0, t0.p1, t0.p2)
                    if z0 is not None:
                        min_sep = min(min_sep, cz - z0)
            if math.isfinite(min_sep):
                overpass_min_separation = min_sep
                if min_sep < th["min_overpass_clearance_m"]:
                    add_defect(
                        "overpass_clearance",
                        {"layer_pair": [0, 1]},
                        min_sep,
                        th["min_overpass_clearance_m"],
                        f"Overpass vertical clearance {min_sep:.3f}m < {th['min_overpass_clearance_m']}m",
                    )

    # 3. Shared ENU Tile Seam Discrepancy Check (<= 1 mm)
    max_seam_disc = 0.0
    checked_seams: List[Dict[str, Any]] = []
    seam_eps = 1e-4

    for (tx, ty), (_ex_a, tris_a) in sorted(tile_glbs.items()):
        # Check East seam with (tx + 1, ty) at x = (tx + 1) * tile_size_m
        if (tx + 1, ty) in tile_glbs:
            seam_x = (tx + 1) * tile_size_m
            _, tris_b = tile_glbs[(tx + 1, ty)]
            verts_a = [
                (p, t.elevation_layer, t.semantic_class_id)
                for t in tris_a
                for p in (t.p0, t.p1, t.p2)
                if abs(p[0] - seam_x) < seam_eps
            ]
            verts_b = [
                (p, t.elevation_layer, t.semantic_class_id)
                for t in tris_b
                for p in (t.p0, t.p1, t.p2)
                if abs(p[0] - seam_x) < seam_eps
            ]
            pair_max = 0.0
            for pa, la, sa in verts_a:
                best = float("inf")
                for pb, lb, sb in verts_b:
                    if la == lb and sa == sb:
                        d = math.sqrt((pa[0] - pb[0]) ** 2 + (pa[1] - pb[1]) ** 2 + (pa[2] - pb[2]) ** 2)
                        if d < best:
                            best = d
                if math.isfinite(best):
                    pair_max = max(pair_max, best)
                else:
                    pair_max = float("inf")
            checked_seams.append(
                {
                    "seam_axis": "x",
                    "seam_coord_m": seam_x,
                    "tiles": [[tx, ty], [tx + 1, ty]],
                    "boundary_vertices_a": len(verts_a),
                    "boundary_vertices_b": len(verts_b),
                    "max_discrepancy_m": round(pair_max, 6) if math.isfinite(pair_max) else None,
                }
            )
            if not math.isfinite(pair_max) or pair_max > th["max_seam_discrepancy_m"]:
                add_defect(
                    "seam_discrepancy",
                    {"seam_axis": "x", "seam_coord_m": seam_x, "tiles": [[tx, ty], [tx + 1, ty]]},
                    pair_max if math.isfinite(pair_max) else "unmatched_vertex",
                    th["max_seam_discrepancy_m"],
                    f"East-West seam at x={seam_x}m discrepancy exceeds 1mm",
                )
            elif pair_max > max_seam_disc:
                max_seam_disc = pair_max

        # Check North seam with (tx, ty + 1) at y = (ty + 1) * tile_size_m
        if (tx, ty + 1) in tile_glbs:
            seam_y = (ty + 1) * tile_size_m
            _, tris_b = tile_glbs[(tx, ty + 1)]
            verts_a = [
                (p, t.elevation_layer, t.semantic_class_id)
                for t in tris_a
                for p in (t.p0, t.p1, t.p2)
                if abs(p[1] - seam_y) < seam_eps
            ]
            verts_b = [
                (p, t.elevation_layer, t.semantic_class_id)
                for t in tris_b
                for p in (t.p0, t.p1, t.p2)
                if abs(p[1] - seam_y) < seam_eps
            ]
            pair_max = 0.0
            for pa, la, sa in verts_a:
                best = float("inf")
                for pb, lb, sb in verts_b:
                    if la == lb and sa == sb:
                        d = math.sqrt((pa[0] - pb[0]) ** 2 + (pa[1] - pb[1]) ** 2 + (pa[2] - pb[2]) ** 2)
                        if d < best:
                            best = d
                if math.isfinite(best):
                    pair_max = max(pair_max, best)
                else:
                    pair_max = float("inf")
            checked_seams.append(
                {
                    "seam_axis": "y",
                    "seam_coord_m": seam_y,
                    "tiles": [[tx, ty], [tx, ty + 1]],
                    "boundary_vertices_a": len(verts_a),
                    "boundary_vertices_b": len(verts_b),
                    "max_discrepancy_m": round(pair_max, 6) if math.isfinite(pair_max) else None,
                }
            )
            if not math.isfinite(pair_max) or pair_max > th["max_seam_discrepancy_m"]:
                add_defect(
                    "seam_discrepancy",
                    {"seam_axis": "y", "seam_coord_m": seam_y, "tiles": [[tx, ty], [tx, ty + 1]]},
                    pair_max if math.isfinite(pair_max) else "unmatched_vertex",
                    th["max_seam_discrepancy_m"],
                    f"North-South seam at y={seam_y}m discrepancy exceeds 1mm",
                )
            elif pair_max > max_seam_disc:
                max_seam_disc = pair_max

    # 4. Marking Protection Mask Violation Check (0 allowed)
    mask_violations = 0
    ex_path = root / "editor" / "exclusion_zones.json"
    mod_path = root / "editor" / "surface_modifications.json"
    if ex_path.is_file() and mod_path.is_file():
        ex_data = json.loads(ex_path.read_text(encoding="utf-8"))
        mod_data = json.loads(mod_path.read_text(encoding="utf-8"))
        masks = ex_data.get("marking_protection_masks", [])
        patches = mod_data.get("patches", [])
        for patch in patches:
            pb = patch.get("bbox_xy")
            if not pb or len(pb) != 4:
                continue
            p_box = (float(pb[0]), float(pb[1]), float(pb[2]), float(pb[3]))
            for mask in masks:
                mb = mask.get("bbox_xy")
                if not mb or len(mb) != 4:
                    continue
                m_box = (float(mb[0]), float(mb[1]), float(mb[2]), float(mb[3]))
                if _bbox_intersects(p_box, m_box):
                    mask_violations += 1
                    add_defect(
                        "marking_mask_violation",
                        {"patch_id": patch.get("patch_id"), "mask_id": mask.get("mask_id")},
                        mask_violations,
                        0,
                        f"Surface patch '{patch.get('patch_id')}' intrudes into marking protection mask '{mask.get('mask_id')}'",
                    )

    # 5. Non-Zero-Lag Autocorrelation Texture Repetition Metric
    warnings: List[Dict[str, Any]] = []
    surface_grid_path = root / "editor" / "surface_grid.json"
    surface_grid_source = "fallback_synthetic"
    gstex_inspection_meta: Optional[Dict[str, Any]] = None
    grid: List[List[float]]
    if surface_grid_path.is_file():
        sg = json.loads(surface_grid_path.read_text(encoding="utf-8"))
        if isinstance(sg, dict) and isinstance(sg.get("luminance_grid"), list) and sg["luminance_grid"]:
            grid = sg["luminance_grid"]
            surface_grid_source = "editor_surface_grid"
        else:
            gstex_res = _inspect_packaged_gstex_surface_grid(root)
            if gstex_res is not None:
                grid, gstex_inspection_meta = gstex_res
                surface_grid_source = "baked_gstex"
            else:
                grid = _default_surface_strip()
                warnings.append(
                    {
                        "warning_id": "WARN-SURFACE-GRID-FALLBACK",
                        "category": "texture_repetition",
                        "message": (
                            "editor/surface_grid.json lacked a valid luminance_grid and no baked .gstex "
                            "surface texture was found; evaluated texture_repetition_peak using fallback_synthetic strip"
                        ),
                    }
                )
    else:
        gstex_res = _inspect_packaged_gstex_surface_grid(root)
        if gstex_res is not None:
            grid, gstex_inspection_meta = gstex_res
            surface_grid_source = "baked_gstex"
        else:
            grid = _default_surface_strip()
            warnings.append(
                {
                    "warning_id": "WARN-SURFACE-GRID-FALLBACK",
                    "category": "texture_repetition",
                    "message": (
                        "editor/surface_grid.json and baked runtime/textures/*.gstex are absent; "
                        "texture_repetition_peak evaluated using fallback_synthetic strip rather than measured surface texture"
                    ),
                }
            )
    repetition_peak = compute_nonzero_lag_autocorrelation(grid)
    if repetition_peak > th["max_texture_repetition_peak"]:
        add_defect(
            "texture_repetition",
            {"surface": "road_paving"},
            round(repetition_peak, 6),
            th["max_texture_repetition_peak"],
            f"Non-zero-lag autocorrelation peak {repetition_peak:.4f} > {th['max_texture_repetition_peak']}",
        )

    passed = len(defects) == 0
    measured_obj: Dict[str, Any] = {
        "max_horizontal_error_m": round(max_horiz_err, 6),
        "max_elevation_error_m": round(max_elev_err, 6),
        "max_seam_discrepancy_m": round(max_seam_disc, 6),
        "marking_mask_violations": mask_violations,
        "texture_repetition_peak": round(repetition_peak, 6),
        "surface_grid_source": surface_grid_source,
        "overpass_checked": overpass_checked,
        "overpass_min_separation_m": round(overpass_min_separation, 6)
        if overpass_min_separation is not None
        else None,
        "self_contained": self_contained_ok,
        "verified_file_count": checked_files,
        "tile_count": len(tile_glbs),
        "triangle_count": len(all_tris),
    }
    if gstex_inspection_meta is not None:
        measured_obj["gstex_inspection"] = gstex_inspection_meta

    report = {
        "rule_version": RULE_VERSION,
        "map_id": map_id,
        "map_dir": str(root),
        "thresholds": th,
        "test_points": test_points,
        "checked_seams": checked_seams,
        "measured": measured_obj,
        "warnings": warnings,
        "defects": defects,
        "passed": passed,
    }

    if write_report:
        rep_dir = root / "reports"
        rep_dir.mkdir(parents=True, exist_ok=True)
        (rep_dir / "validation.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="gs-sim Independent Map Quality Validator")
    parser.add_argument("--map-dir", required=True)
    parser.add_argument("--xodr", default=None)
    parser.add_argument("--no-write-report", action="store_true")
    args = parser.parse_args(argv)

    rep = validate_map_directory(
        args.map_dir, xodr_path=args.xodr, write_report=not args.no_write_report
    )
    print(json.dumps({"passed": rep["passed"], "measured": rep["measured"], "defect_count": len(rep["defects"])}, indent=2))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
