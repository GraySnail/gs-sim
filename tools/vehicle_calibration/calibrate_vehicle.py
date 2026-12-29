#!/usr/bin/env python3
"""Automated Real-Vehicle Calibration & ISO Benchmark Tool for GS-Sim.

Implements 4 standard automotive dynamics validation maneuvers using the calibrated
14-DOF vehicle model + Pacejka MF-Tyre (.tir) + YAML lookup tables:
  1. accel_brake          -- 0-100 km/h acceleration + 100-0 km/h braking & pitch squat/dive
  2. steady_state_circle  -- ISO 4138 constant-radius understeer gradient & roll gradient
  3. step_steer           -- ISO 7401 yaw-rate rise time & overshoot
  4. wet_abs_brake        -- Low-mu (0.35) wet emergency braking (ABS ON vs ABS OFF lockup)

Also supports:
  - Comparing simulated traces against real-vehicle CAN/IMU CSV (--measured-csv)
    computing RMSE, max error, and cross-correlation phase lag
  - Derivative-free Nelder-Mead / coordinate-descent parameter fitting (--fit)
    to update sedan_calibration.yaml (--output-yaml)
  - Standalone --self-test verification (pure Python stdlib + optional PyYAML/numpy)
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover
    yaml = None

GRAVITY = 9.81


# ---------------------------------------------------------------------------
# Pacejka .tir Parser & Combined-Slip Evaluator (Mirrors tir_parser.cpp)
# ---------------------------------------------------------------------------


@dataclass
class PacejkaTir:
    unloaded_radius_m: float = 0.334
    width_m: float = 0.235
    fnomin_n: float = 4500.0
    vertical_stiffness_npm: float = 225000.0
    vertical_damping_nspm: float = 520.0
    pcx1: float = 1.65
    pdx1: float = 1.12
    pdx2: float = -0.11
    pex1: float = 0.34
    pex2: float = -0.10
    pex3: float = -0.02
    pex4: float = 0.0
    pkx1: float = 21.5
    pkx2: float = -0.15
    pkx3: float = 0.20
    phx1: float = 0.0
    phx2: float = 0.0
    pvx1: float = 0.0
    pvx2: float = 0.0
    rbx1: float = 12.5
    rbx2: float = -10.5
    rcx1: float = 1.05
    rex1: float = -0.25
    rex2: float = -0.15
    rhx1: float = 0.0
    pcy1: float = 1.35
    pdy1: float = 1.05
    pdy2: float = -0.14
    pey1: float = -0.45
    pey2: float = -0.12
    pey3: float = 0.0
    pky1: float = -18.5
    pky2: float = 1.75
    phy1: float = 0.0
    phy2: float = 0.0
    pvy1: float = 0.0
    pvy2: float = 0.0
    rby1: float = 9.5
    rby2: float = 7.2
    rby3: float = 0.0
    rcy1: float = 1.02
    rey1: float = -0.20
    rey2: float = -0.10
    rhy1: float = 0.0
    rhy2: float = 0.0
    lfzo: float = 1.0
    lcx: float = 1.0
    lmux: float = 1.0
    lex: float = 1.0
    lkx: float = 1.0
    lhx: float = 1.0
    lvx: float = 1.0
    lcy: float = 1.0
    lmuy: float = 1.0
    ley: float = 1.0
    lky: float = 1.0
    lhy: float = 1.0
    lvy: float = 1.0
    lxal: float = 1.0
    lyka: float = 1.0
    lmy: float = 1.0
    qsy1: float = 0.0095
    qsy2: float = 0.0004
    qsy3: float = 0.0002

    @classmethod
    def from_file(cls, path: Path) -> "PacejkaTir":
        tir = cls()
        mapping = {
            "UNLOADED_RADIUS": "unloaded_radius_m",
            "WIDTH": "width_m",
            "FNOMIN": "fnomin_n",
            "VERTICAL_STIFFNESS": "vertical_stiffness_npm",
            "VERTICAL_DAMPING": "vertical_damping_nspm",
        }
        for fname in tir.__dataclass_fields__:
            mapping.setdefault(fname.upper(), fname)

        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.split("$", 1)[0].split("!", 1)[0].strip()
            if not line or line.startswith("[") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            key = k.strip().upper()
            val = v.strip().strip("'\"")
            attr = mapping.get(key)
            if attr is not None:
                try:
                    setattr(tir, attr, float(val.replace("D", "e").replace("d", "e")))
                except ValueError:
                    pass
        return tir


def _sign(x: float) -> float:
    return 1.0 if x > 0.0 else (-1.0 if x < 0.0 else 0.0)


def evaluate_pacejka_combined(
    tir: PacejkaTir,
    fz_n: float,
    kappa: float,
    alpha_rad: float,
    road_mu_scale: float = 1.0,
    vx_wheel_mps: float = 10.0,
) -> Tuple[float, float, float]:
    """Returns (Fx, Fy, F_rolling_resistance) in wheel frame."""
    if fz_n <= 1.0 or road_mu_scale <= 0.0:
        return 0.0, 0.0, 0.0
    fz = max(1.0, min(50000.0, fz_n))
    k = max(-1.0, min(1.0, kappa))
    a = max(-1.55, min(1.55, alpha_rad))
    mu_scale = max(0.05, min(2.0, road_mu_scale))

    fnomin_eff = max(100.0, tir.fnomin_n * tir.lfzo)
    dfz = max(-0.95, min(2.5, (fz - fnomin_eff) / fnomin_eff))

    # Pure Fx0
    cx = max(0.1, tir.pcx1 * tir.lcx)
    mux = max(0.05, (tir.pdx1 + tir.pdx2 * dfz) * tir.lmux * mu_scale)
    dx = mux * fz
    kx = k + (tir.phx1 + tir.phx2 * dfz) * tir.lhx
    svx = fz * (tir.pvx1 + tir.pvx2 * dfz) * tir.lvx * tir.lmux * mu_scale
    kxk = max(100.0, fz * (tir.pkx1 + tir.pkx2 * dfz) * math.exp(tir.pkx3 * dfz) * tir.lkx)
    bx = kxk / max(1e-3, cx * dx)
    ex = min(0.99, (tir.pex1 + tir.pex2 * dfz + tir.pex3 * dfz * dfz) * (1.0 - tir.pex4 * _sign(kx)) * tir.lex)
    bx_kx = bx * kx
    fx0 = dx * math.sin(cx * math.atan(bx_kx - ex * (bx_kx - math.atan(bx_kx)))) + svx

    # Pure Fy0 (restoring sign convention: alpha > 0 -> Fy < 0)
    cy = max(0.1, tir.pcy1 * tir.lcy)
    muy = max(0.05, (tir.pdy1 + tir.pdy2 * dfz) * tir.lmuy * mu_scale)
    dy = muy * fz
    ay = -a + (tir.phy1 + tir.phy2 * dfz) * tir.lhy
    svy = fz * (tir.pvy1 + tir.pvy2 * dfz) * tir.lvy * tir.lmuy * mu_scale
    kya = max(
        100.0,
        abs(tir.pky1) * fnomin_eff * math.sin(2.0 * math.atan(fz / (max(0.2, abs(tir.pky2)) * fnomin_eff))) * tir.lky,
    )
    by = kya / max(1e-3, cy * dy)
    ey = min(0.99, (tir.pey1 + tir.pey2 * dfz) * (1.0 - tir.pey3 * _sign(ay)) * tir.ley)
    by_ay = by * ay
    fy0 = dy * math.sin(cy * math.atan(by_ay - ey * (by_ay - math.atan(by_ay)))) + svy

    # Combined-slip weighting + friction ellipse saturation
    b_xa = max(0.1, tir.rbx1 * math.cos(math.atan(tir.rbx2 * k)) * tir.lxal)
    c_xa = max(0.1, tir.rcx1)
    e_xa = min(0.99, tir.rex1 + tir.rex2 * dfz)
    a_s = a + tir.rhx1
    gxa_num = math.cos(c_xa * math.atan(b_xa * a_s - e_xa * (b_xa * a_s - math.atan(b_xa * a_s))))
    gxa_den = max(1e-3, math.cos(c_xa * math.atan(b_xa * tir.rhx1 - e_xa * (b_xa * tir.rhx1 - math.atan(b_xa * tir.rhx1)))))
    gxa = max(0.05, min(1.0, gxa_num / gxa_den))

    b_yk = max(0.1, tir.rby1 * math.cos(math.atan(tir.rby2 * (a - tir.rby3))) * tir.lyka)
    c_yk = max(0.1, tir.rcy1)
    e_yk = min(0.99, tir.rey1 + tir.rey2 * dfz)
    k_s = k + (tir.rhy1 + tir.rhy2 * dfz)
    gyk_num = math.cos(c_yk * math.atan(b_yk * k_s - e_yk * (b_yk * k_s - math.atan(b_yk * k_s))))
    sh_y = tir.rhy1 + tir.rhy2 * dfz
    gyk_den = max(1e-3, math.cos(c_yk * math.atan(b_yk * sh_y - e_yk * (b_yk * sh_y - math.atan(b_yk * sh_y)))))
    gyk = max(0.05, min(1.0, gyk_num / gyk_den))

    fx = gxa * fx0
    fy = gyk * fy0
    util = math.hypot(fx / max(1.0, dx), fy / max(1.0, dy))
    if util > 1.0:
        fx /= util
        fy /= util

    v_norm = abs(vx_wheel_mps) / 30.0
    f_rr = fz * max(0.0, (tir.qsy1 + tir.qsy2 * v_norm + tir.qsy3 * v_norm * v_norm) * tir.lmy)
    return fx, fy, f_rr


# ---------------------------------------------------------------------------
# YAML Loading & LUT Interpolation Helpers
# ---------------------------------------------------------------------------


def _parse_yaml_scalar(val: str) -> Any:
    v = val.strip()
    if v in ("true", "True", "TRUE"):
        return True
    if v in ("false", "False", "FALSE"):
        return False
    if v in ("null", "Null", "NULL", "~"):
        return None
    if (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
        return v[1:-1]
    if v.startswith("[") and v.endswith("]"):
        inner = v[1:-1].strip()
        if not inner:
            return []
        return [_parse_yaml_scalar(item) for item in inner.split(",")]
    try:
        if "." in v or "e" in v or "E" in v:
            return float(v)
        return int(v)
    except ValueError:
        return v


def _stdlib_parse_yaml(text: str) -> Dict[str, Any]:
    """Minimal pure-Python YAML subset parser for calibration files (nested maps, lists, inline arrays)."""
    lines: List[Tuple[int, str]] = []
    for raw in text.splitlines():
        # Strip comments outside quotes
        in_s = False
        in_d = False
        cut = len(raw)
        for idx, ch in enumerate(raw):
            if ch == "'" and not in_d:
                in_s = not in_s
            elif ch == '"' and not in_s:
                in_d = not in_d
            elif ch == "#" and not in_s and not in_d:
                cut = idx
                break
        cleaned = raw[:cut].rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        lines.append((indent, cleaned.lstrip(" ")))

    root: Dict[str, Any] = {}
    stack: List[Tuple[int, Any]] = [(-1, root)]

    for idx, (indent, content) in enumerate(lines):
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]

        if content.startswith("- "):
            item_val = _parse_yaml_scalar(content[2:])
            if isinstance(parent, list):
                parent.append(item_val)
            continue

        if ":" in content:
            k, rest = content.split(":", 1)
            key = k.strip()
            rest = rest.strip()
            if rest == "":
                # Peek next line to decide whether nested value is a list or dict
                next_is_list = (
                    idx + 1 < len(lines)
                    and lines[idx + 1][0] > indent
                    and lines[idx + 1][1].startswith("- ")
                )
                container: Any = [] if next_is_list else {}
                parent[key] = container
                stack.append((indent, container))
            else:
                parent[key] = _parse_yaml_scalar(rest)
    return root


def _stdlib_dump_yaml(obj: Any, indent: int = 0) -> str:
    pad = " " * indent
    out_lines: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, dict):
                out_lines.append(f"{pad}{k}:")
                out_lines.append(_stdlib_dump_yaml(v, indent + 2))
            elif isinstance(v, list):
                if v and all(isinstance(x, list) for x in v):
                    out_lines.append(f"{pad}{k}:")
                    for row in v:
                        row_str = ", ".join(str(x) for x in row)
                        out_lines.append(f"{pad}  - [{row_str}]")
                else:
                    arr_str = ", ".join(str(x) for x in v)
                    out_lines.append(f"{pad}{k}: [{arr_str}]")
            elif isinstance(v, bool):
                out_lines.append(f"{pad}{k}: {'true' if v else 'false'}")
            else:
                out_lines.append(f"{pad}{k}: {v}")
    return "\n".join(out_lines) + "\n"


def load_yaml_file(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if yaml is not None:
        return yaml.safe_load(text)
    return _stdlib_parse_yaml(text)


def save_yaml_file(data: Dict[str, Any], path: Path) -> None:
    if yaml is not None:
        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    else:
        path.write_text(_stdlib_dump_yaml(data), encoding="utf-8")


def interp_1d(xs: Sequence[float], ys: Sequence[float], q: float) -> float:
    if not xs:
        return 0.0
    if q <= xs[0]:
        return float(ys[0])
    if q >= xs[-1]:
        return float(ys[-1])
    for i in range(1, len(xs)):
        if q <= xs[i]:
            d = xs[i] - xs[i - 1]
            t = (q - xs[i - 1]) / d if abs(d) > 1e-12 else 0.0
            return float(ys[i - 1] + t * (ys[i] - ys[i - 1]))
    return float(ys[-1])


def interp_2d(
    x_axis: Sequence[float],
    y_axis: Sequence[float],
    values: Sequence[Sequence[float]],
    qx: float,
    qy: float,
) -> float:
    def bracket(axis: Sequence[float], q: float) -> Tuple[int, int, float]:
        if q <= axis[0]:
            return 0, 0, 0.0
        if q >= axis[-1]:
            n = len(axis) - 1
            return n, n, 0.0
        for i in range(1, len(axis)):
            if q <= axis[i]:
                d = axis[i] - axis[i - 1]
                return i - 1, i, (q - axis[i - 1]) / d if abs(d) > 1e-12 else 0.0
        n = len(axis) - 1
        return n, n, 0.0

    ix0, ix1, fx = bracket(x_axis, qx)
    iy0, iy1, fy = bracket(y_axis, qy)
    v00 = values[ix0][iy0]
    v01 = values[ix0][iy1]
    v10 = values[ix1][iy0]
    v11 = values[ix1][iy1]
    v0 = v00 + fy * (v01 - v00)
    v1 = v10 + fy * (v11 - v10)
    return float(v0 + fx * (v1 - v0))


# ---------------------------------------------------------------------------
# 14-DOF Python Vehicle Simulator (Faithful Mirror of CalibratedFourWheelModel)
# ---------------------------------------------------------------------------


@dataclass
class SimTracePoint:
    t: float
    x: float
    y: float
    vx: float
    vy: float
    ax: float
    ay: float
    yaw: float
    yaw_rate: float
    pitch_deg: float
    roll_deg: float
    min_wheel_omega: float
    abs_active: bool
    esc_active: bool


class FourWheelSimulator:
    def __init__(self, cfg: Dict[str, Any], tir: PacejkaTir, road_mu: float = 0.95):
        self.cfg = cfg
        self.tir = tir
        self.road_mu = road_mu
        self.reset(0.0)

    def reset(self, initial_vx: float = 0.0) -> None:
        mi = self.cfg["mass_inertia"]
        self.m_s = float(mi["sprung_mass_kg"])
        self.m_uf = float(mi["unsprung_mass_front_kg"])
        self.m_ur = float(mi["unsprung_mass_rear_kg"])
        self.m_total = self.m_s + 2.0 * (self.m_uf + self.m_ur)
        self.a = float(mi["cg_to_front_axle_m"])
        self.b = float(mi["cg_to_rear_axle_m"])
        self.L = self.a + self.b
        self.tf = float(mi["track_front_m"])
        self.tr = float(mi["track_rear_m"])
        self.h_cg = float(mi["cg_height_m"])
        self.ixx = float(mi["ixx_kgm2"])
        self.iyy = float(mi["iyy_kgm2"])
        self.izz = float(mi["izz_kgm2"])
        self.iw = float(mi["wheel_inertia_kgm2"])
        self.R = float(self.tir.unloaded_radius_m)

        self.x = 0.0
        self.y = 0.0
        self.z_heave = 0.0
        self.roll = 0.0
        self.pitch = 0.0
        self.yaw = 0.0
        self.vx = float(initial_vx)
        self.vy = 0.0
        self.vz = 0.0
        self.p = 0.0
        self.q = 0.0
        self.r = 0.0
        self.ax = 0.0
        self.ay = 0.0

        fz_f = (0.5 * self.m_s * (self.b / self.L) + self.m_uf) * GRAVITY
        fz_r = (0.5 * self.m_s * (self.a / self.L) + self.m_ur) * GRAVITY
        self.fz_static = [fz_f, fz_f, fz_r, fz_r]
        self.z_u = [0.0, 0.0, 0.0, 0.0]
        self.vz_u = [0.0, 0.0, 0.0, 0.0]
        w0 = self.vx / self.R
        self.omega = [w0, w0, w0, w0]
        self.abs_scale = [1.0, 1.0, 1.0, 1.0]
        self.sw_filt = 0.0
        self.thr_filt = 0.0
        self.brk_filt = 0.0
        self.t = 0.0

    def step(
        self,
        dt: float,
        sw_cmd_rad: float,
        throttle_cmd: float,
        brake_cmd: float,
        abs_enabled: Optional[bool] = None,
        esc_enabled: Optional[bool] = None,
        substep_hz: float = 200.0,
    ) -> SimTracePoint:
        susp = self.cfg["suspension"]
        aero = self.cfg["aerodynamics"]
        drv = self.cfg["drivetrain"]
        luts = self.cfg["luts"]
        act = self.cfg["actuators"]
        asafe = self.cfg["active_safety"]

        use_abs = bool(asafe["abs_enabled"]) if abs_enabled is None else abs_enabled
        use_esc = bool(asafe["esc_enabled"]) if esc_enabled is None else esc_enabled

        # First-order actuator filtering
        def filt(cur: float, target: float, tau: float, rate: float) -> float:
            alpha = 1.0 - math.exp(-dt / max(tau, 1e-4))
            des = cur + alpha * (target - cur)
            delta = max(-rate * dt, min(rate * dt, des - cur))
            return cur + delta

        self.sw_filt = filt(
            self.sw_filt,
            sw_cmd_rad,
            float(act["steering"]["time_constant_s"]),
            float(act["steering"]["max_rate_per_s"]),
        )
        self.thr_filt = max(
            0.0,
            min(
                1.0,
                filt(
                    self.thr_filt,
                    throttle_cmd,
                    float(act["throttle"]["time_constant_s"]),
                    float(act["throttle"]["max_rate_per_s"]),
                ),
            ),
        )
        self.brk_filt = max(
            0.0,
            min(
                1.0,
                filt(
                    self.brk_filt,
                    brake_cmd,
                    float(act["brake"]["time_constant_s"]),
                    float(act["brake"]["max_rate_per_s"]),
                ),
            ),
        )

        n_sub = max(1, int(math.ceil(dt * substep_hz)))
        sub_dt = dt / n_sub
        step_abs = False
        step_esc = False

        wx = [self.a, self.a, -self.b, -self.b]
        wy = [0.5 * self.tf, -0.5 * self.tf, 0.5 * self.tr, -0.5 * self.tr]
        ks = [
            float(susp["front_spring_stiffness_npm"]),
            float(susp["front_spring_stiffness_npm"]),
            float(susp["rear_spring_stiffness_npm"]),
            float(susp["rear_spring_stiffness_npm"]),
        ]
        cs = [
            float(susp["front_damper_nspm"]),
            float(susp["front_damper_nspm"]),
            float(susp["rear_damper_nspm"]),
            float(susp["rear_damper_nspm"]),
        ]
        mu_arr = [self.m_uf, self.m_uf, self.m_ur, self.m_ur]
        k_arb_f = float(susp["front_arb_stiffness_npm"])
        k_arb_r = float(susp["rear_arb_stiffness_npm"])
        h_rc = 0.5 * (float(susp["roll_center_height_front_m"]) + float(susp["roll_center_height_rear_m"]))
        h_pc = float(susp["pitch_center_height_m"])

        delta_fl = interp_1d(
            luts["steering_wheel_to_left_wheel_rad"]["x"],
            luts["steering_wheel_to_left_wheel_rad"]["y"],
            self.sw_filt,
        )
        delta_fr = interp_1d(
            luts["steering_wheel_to_right_wheel_rad"]["x"],
            luts["steering_wheel_to_right_wheel_rad"]["y"],
            self.sw_filt,
        )
        deltas = [delta_fl, delta_fr, 0.0, 0.0]
        delta_avg = 0.5 * (delta_fl + delta_fr)

        fdr = float(drv["final_drive_ratio"])
        eff = float(drv["efficiency"])
        front_split = float(drv["awd_front_torque_split"])
        drv_type = str(drv["type"]).upper()
        rho_a_cd = 0.5 * float(aero["air_density_kgm3"]) * float(aero["frontal_area_m2"]) * float(aero["drag_coeff_cd"])
        rho_a_cl = 0.5 * float(aero["air_density_kgm3"]) * float(aero["frontal_area_m2"]) * float(aero["downforce_coeff_cl"])

        for _ in range(n_sub):
            s_comp = [0.0] * 4
            s_dot = [0.0] * 4
            for i in range(4):
                zc = self.z_heave + wy[i] * self.roll - wx[i] * self.pitch
                vzc = self.vz + wy[i] * self.p - wx[i] * self.q
                s_comp[i] = max(-0.11, min(0.11, self.z_u[i] - zc))
                s_dot[i] = self.vz_u[i] - vzc

            arb_f = k_arb_f * (s_comp[0] - s_comp[1])
            arb_r = k_arb_r * (s_comp[2] - s_comp[3])
            f_arb = [arb_f, -arb_f, arb_r, -arb_r]
            v_sq = self.vx * self.vx + self.vy * self.vy
            f_down = rho_a_cl * v_sq

            f_susp = [0.0] * 4
            fz = [0.0] * 4
            for i in range(4):
                f_susp[i] = ks[i] * s_comp[i] + cs[i] * s_dot[i] + f_arb[i]
                fz_raw = self.fz_static[i] + 0.25 * f_down - self.tir.vertical_stiffness_npm * self.z_u[i] - self.tir.vertical_damping_nspm * self.vz_u[i]
                fz[i] = max(0.0, min(30000.0, fz_raw))
                az_u = ((fz[i] - self.fz_static[i]) - f_susp[i]) / mu_arr[i]
                self.vz_u[i] = max(-5.0, min(5.0, self.vz_u[i] + az_u * sub_dt))
                self.z_u[i] = max(-0.08, min(0.08, self.z_u[i] + self.vz_u[i] * sub_dt))

            avg_w = 0.25 * sum(abs(w) for w in self.omega)
            rpm = min(float(drv["max_motor_rpm"]), avg_w * fdr * 60.0 / (2.0 * math.pi))
            motor_nm = interp_2d(
                luts["throttle_rpm_to_motor_torque_nm"]["x_axis"],
                luts["throttle_rpm_to_motor_torque_nm"]["y_axis"],
                luts["throttle_rpm_to_motor_torque_nm"]["values"],
                self.thr_filt,
                rpm,
            )
            tot_drv = motor_nm * fdr * eff
            if drv_type == "FWD":
                t_drv = [0.5 * tot_drv, 0.5 * tot_drv, 0.0, 0.0]
            elif drv_type == "RWD":
                t_drv = [0.0, 0.0, 0.5 * tot_drv, 0.5 * tot_drv]
            else:
                t_drv = [
                    0.5 * front_split * tot_drv,
                    0.5 * front_split * tot_drv,
                    0.5 * (1.0 - front_split) * tot_drv,
                    0.5 * (1.0 - front_split) * tot_drv,
                ]

            bf = interp_1d(
                luts["brake_pedal_to_front_torque_nm"]["x"],
                luts["brake_pedal_to_front_torque_nm"]["y"],
                self.brk_filt,
            )
            br = interp_1d(
                luts["brake_pedal_to_rear_torque_nm"]["x"],
                luts["brake_pedal_to_rear_torque_nm"]["y"],
                self.brk_filt,
            )
            t_brk = [bf, bf, br, br]

            v_spd = math.hypot(self.vx, self.vy)
            if use_esc and v_spd > float(asafe["esc_min_speed_mps"]):
                r_ref = (self.vx / (self.L * (1.0 + 0.0018 * self.vx * self.vx))) * delta_avg
                r_lim = 0.85 * self.road_mu * GRAVITY / max(1.0, abs(self.vx))
                r_ref = max(-r_lim, min(r_lim, r_ref))
                er = self.r - r_ref
                db = float(asafe["esc_yaw_rate_deadband_radps"])
                if abs(er) > db:
                    step_esc = True
                    t_esc = min(
                        float(asafe["esc_max_brake_torque_nm"]),
                        float(asafe["esc_yaw_gain_nm_per_radps"]) * (abs(er) - db),
                    )
                    if er > 0.0:
                        t_brk[1] += t_esc
                    else:
                        t_brk[0] += t_esc

            fx_sum = 0.0
            fy_sum = 0.0
            mz_sum = 0.0
            for i in range(4):
                vbx = self.vx - self.r * wy[i]
                vby = self.vy + self.r * wx[i]
                cd = math.cos(deltas[i])
                sd = math.sin(deltas[i])
                vwx = vbx * cd + vby * sd
                vwy = -vbx * sd + vby * cd

                kappa = max(-1.0, min(1.0, (self.omega[i] * self.R - vwx) / max(abs(vwx), 0.75)))
                blend = min(1.0, v_spd / 0.8)
                alpha = max(-1.45, min(1.45, blend * math.atan2(vwy, max(abs(vwx), 0.5))))

                if use_abs and self.brk_filt > 0.05 and t_brk[i] > 10.0 and v_spd > float(asafe["abs_min_speed_mps"]):
                    if kappa < float(asafe["abs_slip_threshold"]):
                        self.abs_scale[i] = max(0.12, self.abs_scale[i] - 18.0 * sub_dt)
                        step_abs = True
                    elif kappa > float(asafe["abs_slip_release"]):
                        self.abs_scale[i] = min(1.0, self.abs_scale[i] + 8.0 * sub_dt)
                        if self.abs_scale[i] < 0.95:
                            step_abs = True
                    elif self.abs_scale[i] < 0.95:
                        step_abs = True
                    t_brk[i] *= self.abs_scale[i]
                else:
                    self.abs_scale[i] = 1.0

                fx_t, fy_t, f_rr = evaluate_pacejka_combined(
                    self.tir, fz[i], kappa, alpha, self.road_mu, vwx
                )
                rr_signed = (-f_rr if vwx > 0.0 else f_rr) if abs(vwx) > 0.05 else 0.0
                fx_w = fx_t + rr_signed
                fy_w = fy_t
                fx_b = fx_w * cd - fy_w * sd
                fy_b = fx_w * sd + fy_w * cd
                fx_sum += fx_b
                fy_sum += fy_b
                mz_sum += wx[i] * fy_b - wy[i] * fx_b

                w_next = self.omega[i] + ((t_drv[i] - fx_t * self.R - 0.15 * self.omega[i]) / self.iw) * sub_dt
                max_dw = (t_brk[i] / self.iw) * sub_dt
                if abs(w_next) <= max_dw:
                    w_next = 0.0
                else:
                    w_next -= max_dw if w_next > 0.0 else -max_dw
                self.omega[i] = max(-250.0, min(250.0, w_next))

            if v_spd > 0.05:
                f_drag = rho_a_cd * v_sq
                fx_sum -= f_drag * (self.vx / v_spd)
                fy_sum -= f_drag * (self.vy / v_spd)

            self.ax = fx_sum / self.m_total
            self.ay = fy_sum / self.m_total
            self.vx += (self.ax + self.r * self.vy) * sub_dt
            self.vy += (self.ay - self.r * self.vx) * sub_dt
            self.r += (mz_sum / self.izz) * sub_dt

            if self.brk_filt > 0.05 and abs(self.vx) < 0.08 and abs(self.vy) < 0.08 and self.thr_filt < 0.01:
                self.vx = 0.0
                self.vy = 0.0
                self.r = 0.0
                self.omega = [0.0, 0.0, 0.0, 0.0]

            fz_susp = sum(f_susp)
            mx_susp = sum(wy[i] * f_susp[i] for i in range(4))
            my_susp = sum(-wx[i] * f_susp[i] for i in range(4))
            h_roll_arm = max(0.1, self.h_cg - h_rc)
            h_pitch_arm = max(0.1, self.h_cg - h_pc)
            mx = mx_susp + h_roll_arm * fy_sum + self.m_s * GRAVITY * h_roll_arm * math.sin(self.roll)
            my = my_susp - h_pitch_arm * fx_sum + self.m_s * GRAVITY * h_pitch_arm * math.sin(self.pitch)

            self.vz = max(-4.0, min(4.0, self.vz + ((fz_susp - f_down) / self.m_s) * sub_dt))
            self.z_heave = max(-0.15, min(0.15, self.z_heave + self.vz * sub_dt))
            self.p = max(-4.0, min(4.0, self.p + (mx / self.ixx) * sub_dt))
            self.roll = max(-0.35, min(0.35, self.roll + self.p * sub_dt))
            self.q = max(-4.0, min(4.0, self.q + (my / self.iyy) * sub_dt))
            self.pitch = max(-0.25, min(0.25, self.pitch + self.q * sub_dt))

            ym = self.yaw + 0.5 * self.r * sub_dt
            cy, sy = math.cos(ym), math.sin(ym)
            self.x += (self.vx * cy - self.vy * sy) * sub_dt
            self.y += (self.vx * sy + self.vy * cy) * sub_dt
            self.yaw += self.r * sub_dt

        self.t += dt
        return SimTracePoint(
            t=self.t,
            x=self.x,
            y=self.y,
            vx=self.vx,
            vy=self.vy,
            ax=self.ax,
            ay=self.ay,
            yaw=self.yaw,
            yaw_rate=self.r,
            pitch_deg=math.degrees(self.pitch),
            roll_deg=math.degrees(self.roll),
            min_wheel_omega=min(self.omega),
            abs_active=step_abs,
            esc_active=step_esc,
        )


# ---------------------------------------------------------------------------
# 4 Standard Automotive ISO Validation Maneuvers
# ---------------------------------------------------------------------------


def run_accel_brake(cfg: Dict[str, Any], tir: PacejkaTir) -> Tuple[Dict[str, float], List[SimTracePoint]]:
    """0-100 km/h full acceleration followed by 100-0 km/h emergency braking."""
    sim = FourWheelSimulator(cfg, tir, road_mu=0.95)
    dt = 0.02
    trace: List[SimTracePoint] = []
    target_v = 100.0 / 3.6  # 27.778 m/s

    t_0_100 = None
    min_pitch_squat_deg = 0.0
    for _ in range(800):  # up to 16 s
        pt = sim.step(dt, 0.0, 1.0, 0.0)
        trace.append(pt)
        min_pitch_squat_deg = min(min_pitch_squat_deg, pt.pitch_deg)
        if pt.vx >= target_v:
            t_0_100 = pt.t
            break

    x_brake_start = sim.x
    t_brake_start = sim.t
    max_pitch_dive_deg = 0.0
    max_decel_g = 0.0
    for _ in range(400):
        pt = sim.step(dt, 0.0, 0.0, 1.0)
        trace.append(pt)
        max_pitch_dive_deg = max(max_pitch_dive_deg, pt.pitch_deg)
        max_decel_g = max(max_decel_g, -pt.ax / GRAVITY)
        if pt.vx <= 0.1:
            break

    brake_dist_m = sim.x - x_brake_start
    brake_time_s = sim.t - t_brake_start
    metrics = {
        "time_0_100_kmh_s": round(t_0_100 if t_0_100 is not None else -1.0, 3),
        "brake_100_0_dist_m": round(brake_dist_m, 3),
        "brake_100_0_time_s": round(brake_time_s, 3),
        "peak_squat_pitch_deg": round(min_pitch_squat_deg, 3),
        "peak_dive_pitch_deg": round(max_pitch_dive_deg, 3),
        "peak_decel_g": round(max_decel_g, 3),
    }
    return metrics, trace


def run_steady_state_circle(cfg: Dict[str, Any], tir: PacejkaTir) -> Dict[str, float]:
    """ISO 4138 constant-radius (R=50 m) steady-state circle -> understeer & roll gradient."""
    radius_m = 50.0
    wheelbase_m = float(cfg["mass_inertia"]["cg_to_front_axle_m"]) + float(cfg["mass_inertia"]["cg_to_rear_axle_m"])
    steer_ratio = float(cfg["drivetrain"]["steering_ratio"])
    speeds = [10.0, 14.0, 18.0]  # ~0.20g, 0.40g, 0.66g on R=50m
    ay_gs: List[float] = []
    front_steer_degs: List[float] = []
    roll_degs: List[float] = []

    for v_target in speeds:
        sim = FourWheelSimulator(cfg, tir, road_mu=0.95)
        sim.reset(v_target)
        sw = (wheelbase_m / radius_m) * steer_ratio
        dt = 0.02
        for _ in range(300):  # 6 s to settle
            r_target = v_target / radius_m
            # Gentle proportional speed & yaw-rate feedback to maintain R=50m steady circle
            err_r = r_target - sim.r
            sw = max(0.0, min(6.0, sw + 0.35 * err_r * dt * steer_ratio))
            thr = max(0.0, min(0.8, 0.12 + 0.15 * (v_target - sim.vx)))
            pt = sim.step(dt, sw, thr, 0.0)
        ay_g = abs(sim.vx * sim.r) / GRAVITY
        ay_gs.append(ay_g)
        front_steer_degs.append(math.degrees(sim.sw_filt / steer_ratio))
        roll_degs.append(abs(math.degrees(sim.roll)))

    # Linear regression slope d(delta_front_deg)/d(ay_g) -> ISO 4138 understeer gradient K_us (deg/g)
    def slope(xs: List[float], ys: List[float]) -> float:
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        den = sum((x - mx) ** 2 for x in xs)
        return num / den if den > 1e-9 else 0.0

    k_us_deg_per_g = slope(ay_gs, front_steer_degs)
    roll_grad_deg_per_g = slope(ay_gs, roll_degs)
    return {
        "circle_radius_m": radius_m,
        "understeer_gradient_deg_per_g": round(k_us_deg_per_g, 3),
        "roll_gradient_deg_per_g": round(roll_grad_deg_per_g, 3),
        "max_ay_g": round(max(ay_gs), 3),
    }


def run_step_steer(cfg: Dict[str, Any], tir: PacejkaTir) -> Tuple[Dict[str, float], List[SimTracePoint]]:
    """ISO 7401 step-steer transient at 80 km/h -> yaw-rate rise time & overshoot."""
    v0 = 80.0 / 3.6  # 22.222 m/s
    sim = FourWheelSimulator(cfg, tir, road_mu=0.95)
    sim.reset(v0)
    dt = 0.01
    step_t = 0.20
    sw_step_rad = math.radians(55.0)
    trace: List[SimTracePoint] = []

    for i in range(300):  # 3.0 s
        t_cur = i * dt
        sw = sw_step_rad if t_cur >= step_t else 0.0
        thr = max(0.0, min(0.5, 0.08 + 0.12 * (v0 - sim.vx)))
        trace.append(sim.step(dt, sw, thr, 0.0))

    steady_pts = [p.yaw_rate for p in trace[-50:]]
    r_ss = sum(steady_pts) / len(steady_pts)
    r_peak = max(p.yaw_rate for p in trace)
    overshoot_pct = max(0.0, (r_peak - r_ss) / max(1e-4, abs(r_ss)) * 100.0)

    t_10 = None
    t_90 = None
    for p in trace:
        if p.t < step_t:
            continue
        if t_10 is None and p.yaw_rate >= 0.10 * r_ss:
            t_10 = p.t
        if t_90 is None and p.yaw_rate >= 0.90 * r_ss:
            t_90 = p.t
            break
    rise_time_s = (t_90 - t_10) if (t_10 is not None and t_90 is not None) else -1.0
    metrics = {
        "speed_kmh": 80.0,
        "steady_yaw_rate_radps": round(r_ss, 4),
        "peak_yaw_rate_radps": round(r_peak, 4),
        "yaw_rise_time_10_90_s": round(rise_time_s, 4),
        "yaw_overshoot_pct": round(overshoot_pct, 2),
        "peak_roll_deg": round(max(abs(p.roll_deg) for p in trace), 3),
    }
    return metrics, trace


def run_wet_abs_brake(cfg: Dict[str, Any], tir: PacejkaTir) -> Dict[str, Any]:
    """Low-mu (0.35) wet emergency braking from 80 km/h comparing ABS ON vs ABS OFF."""
    v0 = 80.0 / 3.6
    dt = 0.01

    def run_case(abs_on: bool) -> Dict[str, Any]:
        sim = FourWheelSimulator(cfg, tir, road_mu=0.35)
        sim.reset(v0)
        abs_triggered = False
        min_omega_while_moving = 1e9
        locked_steps = 0
        moving_steps = 0
        for _ in range(1000):  # up to 10 s
            pt = sim.step(dt, 0.0, 0.0, 1.0, abs_enabled=abs_on)
            if pt.abs_active:
                abs_triggered = True
            if pt.vx > 3.0:
                moving_steps += 1
                min_omega_while_moving = min(min_omega_while_moving, pt.min_wheel_omega)
                if pt.min_wheel_omega < 0.5:
                    locked_steps += 1
            if pt.vx <= 0.15:
                break
        return {
            "stop_dist_m": round(sim.x, 3),
            "stop_time_s": round(sim.t, 3),
            "abs_triggered": abs_triggered,
            "min_omega_moving_radps": round(min_omega_while_moving if moving_steps > 0 else 0.0, 3),
            "locked_fraction": round(locked_steps / max(1, moving_steps), 3),
        }

    return {
        "road_mu": 0.35,
        "abs_on": run_case(True),
        "abs_off": run_case(False),
    }


# ---------------------------------------------------------------------------
# CAN/IMU CSV Comparison Metrics (RMSE, Max Error, Phase Lag) & Fitting
# ---------------------------------------------------------------------------


def load_measured_csv(csv_path: Path) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            parsed: Dict[str, float] = {}
            for k, v in row.items():
                if k is not None and v is not None and v.strip() != "":
                    parsed[k.strip()] = float(v)
            rows.append(parsed)
    return rows


def compare_series(
    sim_t: Sequence[float],
    sim_v: Sequence[float],
    meas_t: Sequence[float],
    meas_v: Sequence[float],
) -> Dict[str, float]:
    """Computes RMSE, max abs error, and cross-correlation phase lag (seconds)."""
    if not sim_t or not meas_t:
        return {"rmse": 0.0, "max_error": 0.0, "phase_lag_s": 0.0}

    interp_sim = [interp_1d(sim_t, sim_v, t) for t in meas_t]
    errs = [a - b for a, b in zip(interp_sim, meas_v)]
    rmse = math.sqrt(sum(e * e for e in errs) / len(errs))
    max_err = max(abs(e) for e in errs)

    # Cross-correlation lag estimation over [-10, +10] samples
    dt_est = (meas_t[-1] - meas_t[0]) / max(1, len(meas_t) - 1)
    n = len(meas_v)
    mean_s = sum(interp_sim) / n
    mean_m = sum(meas_v) / n
    s0 = [v - mean_s for v in interp_sim]
    m0 = [v - mean_m for v in meas_v]

    best_lag = 0
    best_corr = -1e30
    max_shift = min(10, n // 4)
    for lag in range(-max_shift, max_shift + 1):
        corr = 0.0
        for i in range(n):
            j = i + lag
            if 0 <= j < n:
                corr += s0[j] * m0[i]
        if corr > best_corr:
            best_corr = corr
            best_lag = lag

    return {
        "rmse": round(rmse, 5),
        "max_error": round(max_err, 5),
        "phase_lag_s": round(best_lag * dt_est, 4),
    }


def fit_calibration_to_csv(
    base_cfg: Dict[str, Any],
    tir: PacejkaTir,
    measured_rows: List[Dict[str, float]],
    maneuver: str = "accel_brake",
    max_iters: int = 18,
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    """Coordinate-descent / Nelder-Mead style derivative-free fit on drag, mass, and inertia."""
    meas_t = [r["t"] for r in measured_rows]
    signal_col = "vx" if "vx" in measured_rows[0] else "yaw_rate"
    meas_v = [r[signal_col] for r in measured_rows]

    def evaluate_cfg(cand_cfg: Dict[str, Any]) -> float:
        if maneuver == "step_steer":
            _, trace = run_step_steer(cand_cfg, tir)
        else:
            _, trace = run_accel_brake(cand_cfg, tir)
        st = [p.t for p in trace]
        sv = [getattr(p, signal_col) for p in trace]
        return compare_series(st, sv, meas_t, meas_v)["rmse"]

    best_cfg = copy.deepcopy(base_cfg)
    initial_rmse = evaluate_cfg(best_cfg)
    best_rmse = initial_rmse

    # Parameter vector: (section, key, step_size, min_val, max_val)
    params = [
        ("mass_inertia", "sprung_mass_kg", 80.0, 900.0, 2800.0),
        ("aerodynamics", "drag_coeff_cd", 0.03, 0.16, 0.50),
        ("mass_inertia", "izz_kgm2", 200.0, 1200.0, 5000.0),
    ]
    steps = [p[2] for p in params]

    for _ in range(max_iters):
        improved = False
        for idx, (sec, key, _, lo, hi) in enumerate(params):
            cur_val = float(best_cfg[sec][key])
            for direction in (-1.0, 1.0):
                trial_val = max(lo, min(hi, cur_val + direction * steps[idx]))
                if abs(trial_val - cur_val) < 1e-6:
                    continue
                cand = copy.deepcopy(best_cfg)
                cand[sec][key] = round(trial_val, 5)
                cand_rmse = evaluate_cfg(cand)
                if cand_rmse + 1e-6 < best_rmse:
                    best_rmse = cand_rmse
                    best_cfg = cand
                    cur_val = trial_val
                    improved = True
        if not improved:
            steps = [s * 0.5 for s in steps]
            if max(steps) < 1e-3:
                break

    summary = {
        "signal": signal_col,
        "initial_rmse": round(initial_rmse, 5),
        "fitted_rmse": round(best_rmse, 5),
    }
    return best_cfg, summary


# ---------------------------------------------------------------------------
# Self-Test Suite & CLI Entry Point
# ---------------------------------------------------------------------------


def run_self_test(yaml_path: Path) -> int:
    cfg = load_yaml_file(yaml_path)
    tir_rel = cfg["vehicle"]["tir_file"]
    tir_path = (yaml_path.parent / tir_rel) if not os.path.isabs(tir_rel) else Path(tir_rel)
    tir = PacejkaTir.from_file(tir_path)

    ab_metrics, _ = run_accel_brake(cfg, tir)
    circle_metrics = run_steady_state_circle(cfg, tir)
    step_metrics, _ = run_step_steer(cfg, tir)
    wet_metrics = run_wet_abs_brake(cfg, tir)

    # Validate ISO physical sanity bounds
    assert 3.0 <= ab_metrics["time_0_100_kmh_s"] <= 10.0, f"Unexpected 0-100s: {ab_metrics}"
    assert 25.0 <= ab_metrics["brake_100_0_dist_m"] <= 55.0, f"Unexpected 100-0m: {ab_metrics}"
    assert ab_metrics["peak_squat_pitch_deg"] < -0.3, f"Expected accel squat (<0): {ab_metrics}"
    assert ab_metrics["peak_dive_pitch_deg"] > 0.5, f"Expected brake dive (>0): {ab_metrics}"

    assert 0.2 <= circle_metrics["understeer_gradient_deg_per_g"] <= 8.0, f"Unexpected K_us: {circle_metrics}"
    assert 0.5 <= circle_metrics["roll_gradient_deg_per_g"] <= 10.0, f"Unexpected roll grad: {circle_metrics}"

    assert 0.03 <= step_metrics["yaw_rise_time_10_90_s"] <= 0.6, f"Unexpected rise time: {step_metrics}"
    assert step_metrics["steady_yaw_rate_radps"] > 0.08, f"Unexpected steady yaw rate: {step_metrics}"

    assert wet_metrics["abs_on"]["abs_triggered"] is True, f"ABS did not trigger on wet mu=0.35: {wet_metrics}"
    assert wet_metrics["abs_on"]["min_omega_moving_radps"] > 5.0, f"ABS failed to prevent lockup: {wet_metrics}"
    assert wet_metrics["abs_off"]["locked_fraction"] > 0.3, f"Expected wheel lockup with ABS OFF: {wet_metrics}"

    # Synthetic real-vehicle CSV matching + parameter fitting test
    perturbed_cfg = copy.deepcopy(cfg)
    perturbed_cfg["mass_inertia"]["sprung_mass_kg"] = 1760.0
    perturbed_cfg["aerodynamics"]["drag_coeff_cd"] = 0.34
    _, synth_trace = run_accel_brake(perturbed_cfg, tir)

    with tempfile.TemporaryDirectory(prefix="gs_cal_selftest_") as tmpdir:
        csv_path = Path(tmpdir) / "measured_can_imu.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["t", "vx", "ax", "yaw_rate", "pitch_deg", "roll_deg"])
            for pt in synth_trace[::5]:
                writer.writerow([f"{pt.t:.4f}", f"{pt.vx:.4f}", f"{pt.ax:.4f}",
                                 f"{pt.yaw_rate:.5f}", f"{pt.pitch_deg:.4f}", f"{pt.roll_deg:.4f}"])

        measured = load_measured_csv(csv_path)
        fitted_cfg, fit_summary = fit_calibration_to_csv(cfg, tir, measured, maneuver="accel_brake", max_iters=12)
        out_yaml = Path(tmpdir) / "fitted_sedan.yaml"
        save_yaml_file(fitted_cfg, out_yaml)
        assert out_yaml.exists(), "Failed to save fitted calibration YAML"
        assert fit_summary["fitted_rmse"] < fit_summary["initial_rmse"] * 0.4, (
            f"Fitting did not converge: {fit_summary}"
        )

    report = {
        "status": "PASS",
        "accel_brake": ab_metrics,
        "steady_state_circle_iso4138": circle_metrics,
        "step_steer_iso7401": step_metrics,
        "wet_abs_brake": wet_metrics,
        "parameter_fitting_check": fit_summary,
    }
    print(json.dumps(report, indent=2))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    default_yaml = repo_root / "examples" / "calibration" / "sedan_calibration.yaml"

    parser = argparse.ArgumentParser(description="GS-Sim Automated ISO Vehicle Calibration Tool")
    parser.add_argument("--config", type=Path, default=default_yaml, help="Path to vehicle calibration YAML")
    parser.add_argument(
        "--maneuver",
        choices=["all", "accel_brake", "steady_state_circle", "step_steer", "wet_abs_brake"],
        default="all",
        help="ISO maneuver to execute",
    )
    parser.add_argument("--measured-csv", type=Path, default=None, help="Real-vehicle CAN/IMU CSV for comparison")
    parser.add_argument("--fit", action="store_true", help="Fit calibration parameters to --measured-csv")
    parser.add_argument("--output-yaml", type=Path, default=None, help="Output path for fitted calibration YAML")
    parser.add_argument("--self-test", action="store_true", help="Run full automated self-test suite")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test(args.config)

    cfg = load_yaml_file(args.config)
    tir_rel = cfg["vehicle"]["tir_file"]
    tir_path = (args.config.parent / tir_rel) if not os.path.isabs(tir_rel) else Path(tir_rel)
    tir = PacejkaTir.from_file(tir_path)

    results: Dict[str, Any] = {}
    accel_trace: List[SimTracePoint] = []
    step_trace: List[SimTracePoint] = []

    if args.maneuver in ("all", "accel_brake"):
        results["accel_brake"], accel_trace = run_accel_brake(cfg, tir)
    if args.maneuver in ("all", "steady_state_circle"):
        results["steady_state_circle_iso4138"] = run_steady_state_circle(cfg, tir)
    if args.maneuver in ("all", "step_steer"):
        results["step_steer_iso7401"], step_trace = run_step_steer(cfg, tir)
    if args.maneuver in ("all", "wet_abs_brake"):
        results["wet_abs_brake"] = run_wet_abs_brake(cfg, tir)

    if args.measured_csv is not None:
        measured = load_measured_csv(args.measured_csv)
        ref_trace = step_trace if args.maneuver == "step_steer" else accel_trace
        if not ref_trace:
            _, ref_trace = run_accel_brake(cfg, tir)
        sig = "vx" if "vx" in measured[0] else "yaw_rate"
        results["measured_comparison"] = compare_series(
            [p.t for p in ref_trace],
            [getattr(p, sig) for p in ref_trace],
            [r["t"] for r in measured],
            [r[sig] for r in measured],
        )
        if args.fit:
            fitted_cfg, fit_summary = fit_calibration_to_csv(
                cfg, tir, measured, maneuver="step_steer" if args.maneuver == "step_steer" else "accel_brake"
            )
            results["parameter_fit"] = fit_summary
            if args.output_yaml is not None:
                save_yaml_file(fitted_cfg, args.output_yaml)
                results["output_yaml"] = str(args.output_yaml)

    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
