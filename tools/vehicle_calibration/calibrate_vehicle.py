#!/usr/bin/env python3
"""Automated Real-Vehicle Calibration & ISO Benchmark Tool for GS-Sim.

Implements 5 standard automotive dynamics validation maneuvers using the calibrated
14-DOF vehicle model + Pacejka MF-Tyre (.tir) + YAML lookup tables:
  1. accel_brake          -- 0-100 km/h acceleration + 100-0 km/h braking & pitch squat/dive
  2. steady_state_circle  -- ISO 4138 constant-radius understeer gradient & roll gradient
  3. step_steer           -- ISO 7401 steering ramp to ~4 m/s^2, 50%-steer-to-90%-yaw response
  4. double_lane_change   -- ISO 3888-2 severe double lane-change corridor & cone clearance
  5. wet_abs_brake        -- Low-mu (0.35) wet emergency braking (ABS ON vs ABS OFF lockup)

Also supports:
  - Comparing simulated traces against real-vehicle CAN/IMU CSV (--measured-csv)
    computing RMSE, max error, and cross-correlation phase lag
  - Derivative-free coordinate-descent parameter fitting (--fit) replaying recorded CSV
    control inputs (sw_rad/throttle/brake) when present, to update sedan_calibration.yaml
  - Optional --engine-bin cross-validation against compiled C++ engine binary
  - Standalone --self-test verification (pure Python stdlib + optional PyYAML)
"""

from __future__ import annotations

import argparse
import collections
import copy
import csv
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Set, Tuple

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
    breff: float = 8.4
    dreff: float = 0.27
    freff: float = 0.07
    pcx1: float = 1.65
    pdx1: float = 1.12
    pdx2: float = -0.11
    pdx3: float = 0.0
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
    pdy3: float = 0.0
    pey1: float = -0.45
    pey2: float = -0.12
    pey3: float = 0.0
    pey4: float = 0.0
    pky1: float = -18.5
    pky2: float = 1.75
    pky3: float = 0.0
    phy1: float = 0.0
    phy2: float = 0.0
    phy3: float = 0.0
    pvy1: float = 0.0
    pvy2: float = 0.0
    pvy3: float = 0.0
    pvy4: float = 0.0
    rby1: float = 9.5
    rby2: float = 7.2
    rby3: float = 0.0
    rcy1: float = 1.02
    rey1: float = -0.20
    rey2: float = -0.10
    rhy1: float = 0.0
    rhy2: float = 0.0
    qbz1: float = 8.96
    qbz2: float = -1.10
    qcz1: float = 1.18
    qdz1: float = 0.10
    qdz2: float = -0.01
    qez1: float = -1.60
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
    ltr: float = 1.0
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

        units = {
            "LENGTH": "meter",
            "FORCE": "newton",
            "ANGLE": "radians",
            "MASS": "kg",
            "TIME": "second",
        }
        section = ""
        parsed_keys: Set[str] = set()

        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.split("$", 1)[0].split("!", 1)[0].strip()
            if not line:
                continue
            if line.startswith("[") and line.endswith("]"):
                section = line[1:-1].strip().upper()
                continue
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            key = k.strip().upper()
            val = v.strip().strip("'\"")
            if section == "UNITS" and key in units:
                units[key] = val.lower()
                continue
            attr = mapping.get(key)
            if attr is not None:
                try:
                    setattr(tir, attr, float(val.replace("D", "e").replace("d", "e")))
                    parsed_keys.add(key)
                except ValueError:
                    pass

        len_scales = {
            "meter": 1.0, "meters": 1.0, "metre": 1.0, "metres": 1.0, "m": 1.0,
            "mm": 1e-3, "millimeter": 1e-3, "millimeters": 1e-3, "millimetre": 1e-3,
            "cm": 1e-2, "centimeter": 1e-2, "centimeters": 1e-2, "centimetre": 1e-2,
        }
        force_scales = {
            "newton": 1.0, "newtons": 1.0, "n": 1.0,
            "kn": 1e3, "kilonewton": 1e3, "kilonewtons": 1e3,
        }
        angle_scales = {
            "radian": 1.0, "radians": 1.0, "rad": 1.0,
            "degree": math.pi / 180.0, "degrees": math.pi / 180.0, "deg": math.pi / 180.0,
        }
        mass_scales = {
            "kg": 1.0, "kilogram": 1.0, "kilograms": 1.0,
            "g": 1e-3, "gram": 1e-3, "grams": 1e-3,
        }
        time_scales = {
            "second": 1.0, "seconds": 1.0, "s": 1.0, "sec": 1.0,
            "ms": 1e-3, "millisecond": 1e-3, "milliseconds": 1e-3,
        }

        if units["LENGTH"] not in len_scales:
            raise ValueError(f"Unsupported .tir [UNITS] LENGTH='{units['LENGTH']}'")
        if units["FORCE"] not in force_scales:
            raise ValueError(f"Unsupported .tir [UNITS] FORCE='{units['FORCE']}'")
        if units["ANGLE"] not in angle_scales:
            raise ValueError(f"Unsupported .tir [UNITS] ANGLE='{units['ANGLE']}'")
        if units["MASS"] not in mass_scales:
            raise ValueError(f"Unsupported .tir [UNITS] MASS='{units['MASS']}'")
        if units["TIME"] not in time_scales:
            raise ValueError(f"Unsupported .tir [UNITS] TIME='{units['TIME']}'")

        ls = len_scales[units["LENGTH"]]
        fs = force_scales[units["FORCE"]]
        ts = time_scales[units["TIME"]]
        if "UNLOADED_RADIUS" in parsed_keys:
            tir.unloaded_radius_m *= ls
        if "WIDTH" in parsed_keys:
            tir.width_m *= ls
        if "FNOMIN" in parsed_keys:
            tir.fnomin_n *= fs
        if "VERTICAL_STIFFNESS" in parsed_keys:
            tir.vertical_stiffness_npm *= fs / ls
        if "VERTICAL_DAMPING" in parsed_keys:
            tir.vertical_damping_nspm *= fs * ts / ls
        return tir


def _sign(x: float) -> float:
    return 1.0 if x > 0.0 else (-1.0 if x < 0.0 else 0.0)


def compute_effective_rolling_radius(tir: PacejkaTir, fz_n: float) -> float:
    r0 = max(0.1, tir.unloaded_radius_m)
    if fz_n <= 1.0:
        return r0
    kz = max(10000.0, tir.vertical_stiffness_npm)
    fnomin = max(100.0, tir.fnomin_n * tir.lfzo)
    rho_z0 = fnomin / kz
    rho_z = min(0.25 * r0, fz_n / kz)
    rho_norm = rho_z / max(1e-4, rho_z0)
    re = r0 - rho_z0 * (
        tir.dreff * math.atan(tir.breff * rho_norm) + tir.freff * rho_norm
    )
    return max(0.75 * r0, min(r0, re))


def evaluate_pacejka_combined(
    tir: PacejkaTir,
    fz_n: float,
    kappa: float,
    alpha_rad: float,
    road_mu_scale: float = 1.0,
    vx_wheel_mps: float = 10.0,
    gamma_rad: float = 0.0,
) -> Tuple[float, float, float, float]:
    """Returns (Fx, Fy, Mz, F_rolling_resistance) in wheel frame."""
    if fz_n <= 1.0 or road_mu_scale <= 0.0:
        return 0.0, 0.0, 0.0, 0.0
    fz = max(1.0, min(50000.0, fz_n))
    k = max(-1.0, min(1.0, kappa))
    a = max(-1.55, min(1.55, alpha_rad))
    gamma = max(-0.35, min(0.35, gamma_rad))
    mu_scale = max(0.05, min(2.0, road_mu_scale))
    v_shift_fade = max(0.0, min(1.0, abs(vx_wheel_mps) / 0.5))

    fnomin_eff = max(100.0, tir.fnomin_n * tir.lfzo)
    dfz = max(-0.95, min(2.5, (fz - fnomin_eff) / fnomin_eff))

    # Pure Fx0 (with camber pdx3 & zero-speed shift fadeout)
    cx = max(0.1, tir.pcx1 * tir.lcx)
    mux = max(0.05, (tir.pdx1 + tir.pdx2 * dfz) * (1.0 - tir.pdx3 * gamma * gamma) * tir.lmux * mu_scale)
    dx = mux * fz
    kx = k + (tir.phx1 + tir.phx2 * dfz) * tir.lhx * v_shift_fade
    svx = fz * (tir.pvx1 + tir.pvx2 * dfz) * tir.lvx * tir.lmux * mu_scale * v_shift_fade
    kxk = max(100.0, fz * (tir.pkx1 + tir.pkx2 * dfz) * math.exp(tir.pkx3 * dfz) * tir.lkx)
    bx = kxk / max(1e-3, cx * dx)
    ex = min(0.99, (tir.pex1 + tir.pex2 * dfz + tir.pex3 * dfz * dfz) * (1.0 - tir.pex4 * _sign(kx)) * tir.lex)
    bx_kx = bx * kx
    fx0 = dx * math.sin(cx * math.atan(bx_kx - ex * (bx_kx - math.atan(bx_kx)))) + svx

    # Pure Fy0 (restoring sign convention: alpha > 0 -> Fy < 0, with camber terms)
    cy = max(0.1, tir.pcy1 * tir.lcy)
    muy = max(0.05, (tir.pdy1 + tir.pdy2 * dfz) * (1.0 - tir.pdy3 * gamma * gamma) * tir.lmuy * mu_scale)
    dy = muy * fz
    ay = -a + ((tir.phy1 + tir.phy2 * dfz) * tir.lhy + tir.phy3 * gamma) * v_shift_fade
    svy = (
        fz * ((tir.pvy1 + tir.pvy2 * dfz) * tir.lvy + (tir.pvy3 + tir.pvy4 * dfz) * gamma)
        * tir.lmuy * mu_scale * v_shift_fade
    )
    kya = max(
        100.0,
        abs(tir.pky1)
        * fnomin_eff
        * math.sin(2.0 * math.atan(fz / (max(0.2, abs(tir.pky2)) * fnomin_eff)))
        * (1.0 - tir.pky3 * abs(gamma))
        * tir.lky,
    )
    by = kya / max(1e-3, cy * dy)
    ey = min(0.99, (tir.pey1 + tir.pey2 * dfz) * (1.0 - (tir.pey3 + tir.pey4 * gamma) * _sign(ay)) * tir.ley)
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

    # Self-aligning torque Mz = -t * Fy
    bt = max(0.1, tir.qbz1 + tir.qbz2 * dfz)
    ct = max(0.1, tir.qcz1)
    dt_p = tir.unloaded_radius_m * (tir.qdz1 + tir.qdz2 * dfz) * (fz / fnomin_eff) * tir.ltr
    et = min(0.99, tir.qez1)
    bt_a = bt * a
    trail = dt_p * math.cos(ct * math.atan(bt_a - et * (bt_a - math.atan(bt_a))))
    mz = -trail * fy

    v_norm = abs(vx_wheel_mps) / 30.0
    f_rr = fz * max(0.0, (tir.qsy1 + tir.qsy2 * v_norm + tir.qsy3 * v_norm * v_norm) * tir.lmy)
    return fx, fy, mz, f_rr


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
    sw_cmd_rad: float = 0.0
    throttle_cmd: float = 0.0
    brake_cmd: float = 0.0


class _DelayedActuator:
    """Mirrors C++ ActuatorChannel (pure delay queue, deadband, clamp, rate limit, 1st-order lag)."""

    def __init__(
        self,
        pure_delay_s: float,
        time_constant_s: float,
        max_rate_per_s: float,
        deadband: float,
        min_val: float,
        max_val: float,
    ) -> None:
        self.pure_delay_s = max(0.0, pure_delay_s)
        self.tau = max(1e-4, time_constant_s)
        self.max_rate = max(1e-4, max_rate_per_s)
        self.deadband = max(0.0, deadband)
        self.min_val = min_val
        self.max_val = max_val
        self.queue: Deque[Tuple[float, float]] = collections.deque()
        self.active_target = 0.0
        self.value = 0.0

    def reset(self, val: float = 0.0) -> None:
        self.queue.clear()
        self.active_target = val
        self.value = val

    def _integrate(self, dt: float) -> None:
        if dt <= 1e-12:
            return
        alpha = 1.0 - math.exp(-dt / self.tau)
        des = self.value + alpha * (self.active_target - self.value)
        delta = max(-self.max_rate * dt, min(self.max_rate * dt, des - self.value))
        self.value = max(self.min_val, min(self.max_val, self.value + delta))

    def step(self, t_prev: float, t_now: float, raw_cmd: float) -> float:
        cmd = 0.0 if abs(raw_cmd) < self.deadband else raw_cmd
        cmd = max(self.min_val, min(self.max_val, cmd))
        ready_t = t_prev + self.pure_delay_s
        if ready_t <= t_prev + 1e-12:
            self.active_target = cmd
        else:
            self.queue.append((ready_t, cmd))

        t_cursor = t_prev
        while self.queue and self.queue[0][0] <= t_now + 1e-12:
            ev_t, ev_val = self.queue.popleft()
            if ev_t > t_cursor + 1e-12 and ev_t < t_now - 1e-12:
                self._integrate(ev_t - t_cursor)
                t_cursor = ev_t
            self.active_target = ev_val
        self._integrate(t_now - t_cursor)
        return self.value


class FourWheelSimulator:
    def __init__(self, cfg: Dict[str, Any], tir: PacejkaTir, road_mu: float = 0.95):
        self.cfg = cfg
        self.tir = tir
        self.road_mu = road_mu
        self.reset(0.0)

    def reset(self, initial_vx: float = 0.0) -> None:
        mi = self.cfg["mass_inertia"]
        act = self.cfg["actuators"]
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
        r_eff0 = compute_effective_rolling_radius(self.tir, fz_f)
        w0 = self.vx / max(0.1, r_eff0)
        self.omega = [w0, w0, w0, w0]
        self.abs_scale = [1.0, 1.0, 1.0, 1.0]
        self.prev_fx_total = 0.0
        self.prev_fy_front = 0.0
        self.prev_fy_rear = 0.0

        st_cfg = act["steering"]
        th_cfg = act["throttle"]
        bk_cfg = act["brake"]
        self.steer_act = _DelayedActuator(
            float(st_cfg.get("pure_delay_s", 0.0)),
            float(st_cfg["time_constant_s"]),
            float(st_cfg["max_rate_per_s"]),
            float(st_cfg.get("deadband", 0.0)),
            -9.5,
            9.5,
        )
        self.thr_act = _DelayedActuator(
            float(th_cfg.get("pure_delay_s", 0.0)),
            float(th_cfg["time_constant_s"]),
            float(th_cfg["max_rate_per_s"]),
            float(th_cfg.get("deadband", 0.0)),
            0.0,
            1.0,
        )
        self.brk_act = _DelayedActuator(
            float(bk_cfg.get("pure_delay_s", 0.0)),
            float(bk_cfg["time_constant_s"]),
            float(bk_cfg["max_rate_per_s"]),
            float(bk_cfg.get("deadband", 0.0)),
            0.0,
            1.0,
        )
        self.sw_filt = 0.0
        self.thr_filt = 0.0
        self.brk_filt = 0.0
        self.t = 0.0

    def ackermann_road_wheel_angle(self, sw_rad: float) -> Tuple[float, float]:
        luts = self.cfg["luts"]
        d_fl = interp_1d(
            luts["steering_wheel_to_left_wheel_rad"]["x"],
            luts["steering_wheel_to_left_wheel_rad"]["y"],
            sw_rad,
        )
        d_fr = interp_1d(
            luts["steering_wheel_to_right_wheel_rad"]["x"],
            luts["steering_wheel_to_right_wheel_rad"]["y"],
            sw_rad,
        )
        return d_fl, d_fr

    def step(
        self,
        dt: float,
        sw_cmd_rad: float,
        throttle_cmd: float,
        brake_cmd: float,
        abs_enabled: Optional[bool] = None,
        esc_enabled: Optional[bool] = None,
        substep_hz: float = 400.0,
    ) -> SimTracePoint:
        susp = self.cfg["suspension"]
        aero = self.cfg["aerodynamics"]
        drv = self.cfg["drivetrain"]
        luts = self.cfg["luts"]
        asafe = self.cfg["active_safety"]

        use_abs = bool(asafe["abs_enabled"]) if abs_enabled is None else abs_enabled
        use_esc = bool(asafe["esc_enabled"]) if esc_enabled is None else esc_enabled

        t_prev = self.t
        t_next = self.t + dt
        self.sw_filt = self.steer_act.step(t_prev, t_next, sw_cmd_rad)
        self.thr_filt = self.thr_act.step(t_prev, t_next, throttle_cmd)
        self.brk_filt = self.brk_act.step(t_prev, t_next, brake_cmd)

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
        h_rc_f = float(susp["roll_center_height_front_m"])
        h_rc_r = float(susp["roll_center_height_rear_m"])
        h_rc = 0.5 * (h_rc_f + h_rc_r)
        h_pc = float(susp["pitch_center_height_m"])

        delta_fl, delta_fr = self.ackermann_road_wheel_angle(self.sw_filt)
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

            # Instantaneous geometric roll-center & pitch-center load transfer
            # (aero downforce enters via sprung body heave -f_down, NOT duplicated here).
            dfz_roll_f = (h_rc_f * self.prev_fy_front) / max(0.5, self.tf)
            dfz_roll_r = (h_rc_r * self.prev_fy_rear) / max(0.5, self.tr)
            dfz_pitch = (h_pc * self.prev_fx_total) / max(1.0, self.L)
            dfz_geom = [
                -dfz_roll_f - 0.5 * dfz_pitch,
                +dfz_roll_f - 0.5 * dfz_pitch,
                -dfz_roll_r + 0.5 * dfz_pitch,
                +dfz_roll_r + 0.5 * dfz_pitch,
            ]

            f_susp = [0.0] * 4
            fz = [0.0] * 4
            for i in range(4):
                f_bump = 0.0
                if s_comp[i] > 0.085:
                    f_bump = 4.0 * ks[i] * (s_comp[i] - 0.085)
                elif s_comp[i] < -0.085:
                    f_bump = 4.0 * ks[i] * (s_comp[i] + 0.085)
                f_susp[i] = ks[i] * s_comp[i] + cs[i] * s_dot[i] + f_arb[i] + f_bump
                fz_raw = (
                    self.fz_static[i]
                    + dfz_geom[i]
                    - self.tir.vertical_stiffness_npm * self.z_u[i]
                    - self.tir.vertical_damping_nspm * self.vz_u[i]
                )
                fz[i] = max(0.0, min(30000.0, fz_raw))
                az_u = ((fz[i] - self.fz_static[i] - dfz_geom[i]) - f_susp[i]) / mu_arr[i]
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
            fy_front_sum = 0.0
            fy_rear_sum = 0.0
            mz_sum = 0.0
            for i in range(4):
                vbx = self.vx - self.r * wy[i]
                vby = self.vy + self.r * wx[i]
                cd = math.cos(deltas[i])
                sd = math.sin(deltas[i])
                vwx = vbx * cd + vby * sd
                vwy = -vbx * sd + vby * cd

                r_eff = compute_effective_rolling_radius(self.tir, fz[i])
                v_den = max(abs(vwx), 0.75)
                kappa = max(-1.0, min(1.0, (self.omega[i] * r_eff - vwx) / v_den))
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

                fx_t, fy_t, mz_t, f_rr = evaluate_pacejka_combined(
                    self.tir, fz[i], kappa, alpha, self.road_mu, vwx, self.roll
                )

                # Unconditionally stable semi-implicit linearized wheel-spin update
                dk = 0.005
                k_plus = min(1.0, kappa + dk)
                k_minus = max(-1.0, kappa - dk)
                if k_plus > k_minus + 1e-6:
                    fx_p, _, _, _ = evaluate_pacejka_combined(
                        self.tir, fz[i], k_plus, alpha, self.road_mu, vwx, self.roll
                    )
                    fx_m, _, _, _ = evaluate_pacejka_combined(
                        self.tir, fz[i], k_minus, alpha, self.road_mu, vwx, self.roll
                    )
                    dfx_dk = max(0.0, (fx_p - fx_m) / (k_plus - k_minus))
                else:
                    dfx_dk = 0.0
                dfx_dw = dfx_dk * (r_eff / v_den)
                fx_const = fx_t - dfx_dw * self.omega[i]
                k_damp = 0.15 + r_eff * dfx_dw
                inv_denom = 1.0 / (1.0 + (sub_dt * k_damp) / self.iw)
                w_unbraked = (self.omega[i] + (sub_dt / self.iw) * (t_drv[i] - r_eff * fx_const)) * inv_denom
                max_dw = (sub_dt * t_brk[i] / self.iw) * inv_denom
                if abs(w_unbraked) <= max_dw:
                    w_next = 0.0
                else:
                    w_next = w_unbraked - (max_dw if w_unbraked > 0.0 else -max_dw)
                w_next = max(-250.0, min(250.0, w_next))
                fx_t_eff = fx_t + dfx_dw * (w_next - self.omega[i])
                self.omega[i] = w_next

                rr_signed = (-f_rr if vwx > 0.0 else f_rr) if abs(vwx) > 0.05 else 0.0
                fx_w = fx_t_eff + rr_signed
                fy_w = fy_t
                fx_b = fx_w * cd - fy_w * sd
                fy_b = fx_w * sd + fy_w * cd
                fx_sum += fx_b
                fy_sum += fy_b
                if i < 2:
                    fy_front_sum += fy_b
                else:
                    fy_rear_sum += fy_b
                mz_sum += wx[i] * fy_b - wy[i] * fx_b + mz_t

            self.prev_fx_total = fx_sum
            self.prev_fy_front = fy_front_sum
            self.prev_fy_rear = fy_rear_sum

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
            h_roll_arm_f = max(0.1, self.h_cg - h_rc_f)
            h_roll_arm_r = max(0.1, self.h_cg - h_rc_r)
            h_roll_arm = max(0.1, self.h_cg - h_rc)
            h_pitch_arm = max(0.1, self.h_cg - h_pc)
            mx = (
                mx_susp
                + h_roll_arm_f * fy_front_sum
                + h_roll_arm_r * fy_rear_sum
                + self.m_s * GRAVITY * h_roll_arm * math.sin(self.roll)
            )
            my = my_susp - h_pitch_arm * self.prev_fx_total + self.m_s * GRAVITY * h_pitch_arm * math.sin(self.pitch)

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

        self.t = t_next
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
            sw_cmd_rad=sw_cmd_rad,
            throttle_cmd=throttle_cmd,
            brake_cmd=brake_cmd,
        )


# ---------------------------------------------------------------------------
# 5 Standard Automotive ISO Validation Maneuvers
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


def run_steady_state_circle(cfg: Dict[str, Any], tir: PacejkaTir) -> Dict[str, Any]:
    """ISO 4138 constant-radius (R=50 m) steady-state circle across >= 5 speeds using Ackermann LUT."""
    radius_m = 50.0
    wheelbase_m = float(cfg["mass_inertia"]["cg_to_front_axle_m"]) + float(cfg["mass_inertia"]["cg_to_rear_axle_m"])
    steer_ratio = float(cfg["drivetrain"]["steering_ratio"])
    speeds = [8.0, 11.0, 14.0, 17.0, 19.5]  # >= 5 speeds spanning ~0.13g .. ~0.78g on R=50 m
    ay_gs: List[float] = []
    front_steer_degs: List[float] = []
    roll_degs: List[float] = []
    all_converged = True

    for v_target in speeds:
        sim = FourWheelSimulator(cfg, tir, road_mu=0.95)
        sim.reset(v_target)
        sw = (wheelbase_m / radius_m) * steer_ratio
        dt = 0.02
        r_hist: List[float] = []
        for _ in range(350):  # 7 s to settle into steady state
            r_target = v_target / radius_m
            err_r = r_target - sim.r
            sw = max(0.0, min(6.5, sw + 0.45 * err_r * dt * steer_ratio))
            thr = max(0.0, min(0.85, 0.12 + 0.18 * (v_target - sim.vx)))
            sim.step(dt, sw, thr, 0.0, esc_enabled=False)
            r_hist.append(sim.r)

        # Steady-state convergence verification over final 0.5 s (25 samples)
        r_tail = r_hist[-25:]
        r_span = max(r_tail) - min(r_tail)
        if r_span > 0.02 or abs(sim.vx - v_target) > 0.75:
            all_converged = False

        ay_g = abs(sim.vx * sim.r) / GRAVITY
        d_fl, d_fr = sim.ackermann_road_wheel_angle(sim.sw_filt)
        avg_road_wheel_deg = math.degrees(0.5 * (d_fl + d_fr))
        ay_gs.append(ay_g)
        front_steer_degs.append(avg_road_wheel_deg)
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
        "num_speeds": len(speeds),
        "steady_state_converged": all_converged,
        "understeer_gradient_deg_per_g": round(k_us_deg_per_g, 3),
        "roll_gradient_deg_per_g": round(roll_grad_deg_per_g, 3),
        "max_ay_g": round(max(ay_gs), 3),
    }


def run_step_steer(cfg: Dict[str, Any], tir: PacejkaTir) -> Tuple[Dict[str, float], List[SimTracePoint]]:
    """ISO 7401 step-steer (ramp <= 0.15 s) targeting ~4.0 m/s^2 steady ay at 80 km/h."""
    v0 = 80.0 / 3.6  # 22.222 m/s
    target_ay = 4.0  # ISO 7401 standard steady-state lateral acceleration (m/s^2)
    dt = 0.01
    step_t = 0.20
    ramp_dur = 0.10  # Fast linear steering ramp <= 0.15 s per ISO 7401

    # Calibrate steering wheel step amplitude to reach ~4.0 m/s^2 steady-state lateral acceleration.
    def eval_steady_ay(sw_rad: float) -> float:
        probe = FourWheelSimulator(cfg, tir, road_mu=0.95)
        probe.reset(v0)
        for i in range(250):
            t_cur = i * dt
            if t_cur < step_t:
                sw = 0.0
            else:
                u = min(1.0, (t_cur - step_t) / ramp_dur)
                sw = sw_rad * u
            thr = max(0.0, min(0.5, 0.08 + 0.12 * (v0 - probe.vx)))
            probe.step(dt, sw, thr, 0.0, esc_enabled=False)
        return abs(probe.vx * probe.r)

    lo_sw, hi_sw = math.radians(15.0), math.radians(120.0)
    for _ in range(9):
        mid_sw = 0.5 * (lo_sw + hi_sw)
        if eval_steady_ay(mid_sw) < target_ay:
            lo_sw = mid_sw
        else:
            hi_sw = mid_sw
    sw_step_rad = 0.5 * (lo_sw + hi_sw)

    sim = FourWheelSimulator(cfg, tir, road_mu=0.95)
    sim.reset(v0)
    trace: List[SimTracePoint] = []
    sw_actual_trace: List[float] = []

    for i in range(300):  # 3.0 s
        t_cur = i * dt
        if t_cur < step_t:
            sw = 0.0
        else:
            u = min(1.0, (t_cur - step_t) / ramp_dur)
            sw = sw_step_rad * u
        thr = max(0.0, min(0.5, 0.08 + 0.12 * (v0 - sim.vx)))
        trace.append(sim.step(dt, sw, thr, 0.0, esc_enabled=False))
        sw_actual_trace.append(sim.sw_filt)

    steady_pts = [p.yaw_rate for p in trace[-50:]]
    r_ss = sum(steady_pts) / len(steady_pts)
    ay_ss = sum(abs(p.vx * p.yaw_rate) for p in trace[-50:]) / 50.0
    r_peak = max(p.yaw_rate for p in trace)
    overshoot_pct = max(0.0, (r_peak - r_ss) / max(1e-4, abs(r_ss)) * 100.0)

    # ISO 7401 response time: 50% of steering wheel input to 90% of steady-state yaw rate.
    t_sw_50 = None
    t_10 = None
    t_90 = None
    for p, sw_f in zip(trace, sw_actual_trace):
        if p.t < step_t:
            continue
        if t_sw_50 is None and sw_f >= 0.50 * sw_step_rad:
            t_sw_50 = p.t
        if t_10 is None and p.yaw_rate >= 0.10 * r_ss:
            t_10 = p.t
        if t_90 is None and p.yaw_rate >= 0.90 * r_ss:
            t_90 = p.t
            break

    rise_time_s = (t_90 - t_10) if (t_10 is not None and t_90 is not None) else -1.0
    resp_50_90_s = (t_90 - t_sw_50) if (t_sw_50 is not None and t_90 is not None) else -1.0
    metrics = {
        "speed_kmh": 80.0,
        "target_ay_mps2": target_ay,
        "steady_ay_mps2": round(ay_ss, 3),
        "calibrated_sw_deg": round(math.degrees(sw_step_rad), 2),
        "steady_yaw_rate_radps": round(r_ss, 4),
        "peak_yaw_rate_radps": round(r_peak, 4),
        "yaw_response_time_50_90_s": round(resp_50_90_s, 4),
        "yaw_rise_time_10_90_s": round(rise_time_s, 4),
        "yaw_overshoot_pct": round(overshoot_pct, 2),
        "peak_roll_deg": round(max(abs(p.roll_deg) for p in trace), 3),
    }
    return metrics, trace


def run_double_lane_change(
    cfg: Dict[str, Any], tir: PacejkaTir, entry_speed_kmh: float = 60.0
) -> Tuple[Dict[str, Any], List[SimTracePoint]]:
    """ISO 3888-2 severe double lane-change (VDA Elk Test) corridor & cone clearance."""
    veh_width = float(cfg["mass_inertia"]["track_front_m"]) + 0.30
    w1 = 1.1 * veh_width + 0.25  # Entry gate width
    w2 = veh_width + 1.0         # Offset lane width
    w3 = max(3.0, 1.3 * veh_width + 0.25)  # Exit gate width per ISO 3888-2:2011 §5
    lat_shift = 0.5 * w1 + 1.0 + 0.5 * w2  # Center-to-center offset to left lane (~3.3 m)

    # ISO 3888-2 section longitudinal stations (m):
    # [0, 12] Entry | [12, 25.5] Transition 1 | [25.5, 36.5] Offset | [36.5, 49] Transition 2 | [49, 61] Exit
    x_e1, x_t1, x_o1, x_t2, x_end = 12.0, 25.5, 36.5, 49.0, 61.0

    def smooth5(u: float) -> float:
        u = max(0.0, min(1.0, u))
        return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))

    def ref_path_y(x_pos: float) -> float:
        # Smooth reference path aligned to ISO 3888-2 gate 1/2/3 cone clearances.
        if x_pos <= x_e1:
            return 0.0
        if x_pos <= x_t1 - 1.5:
            return lat_shift * smooth5((x_pos - x_e1) / ((x_t1 - 1.5) - x_e1))
        if x_pos <= x_o1 - 0.5:
            return lat_shift
        if x_pos <= x_t2 - 1.5:
            return lat_shift * (1.0 - smooth5((x_pos - (x_o1 - 0.5)) / ((x_t2 - 1.5) - (x_o1 - 0.5))))
        return 0.0

    def corridor_bounds(x_pos: float) -> Optional[Tuple[float, float]]:
        if 0.0 <= x_pos <= x_e1:
            return (-0.5 * w1, 0.5 * w1)
        if x_t1 <= x_pos <= x_o1:
            return (0.5 * w1 + 1.0, 0.5 * w1 + 1.0 + w2)
        if x_t2 <= x_pos <= x_end:
            return (-0.5 * w3, 0.5 * w3)
        return None

    v0 = entry_speed_kmh / 3.6
    sim = FourWheelSimulator(cfg, tir, road_mu=0.95)
    sim.reset(v0)
    steer_ratio = float(cfg["drivetrain"]["steering_ratio"])
    wheelbase = float(cfg["mass_inertia"]["cg_to_front_axle_m"]) + float(cfg["mass_inertia"]["cg_to_rear_axle_m"])

    dt = 0.01
    trace: List[SimTracePoint] = []
    cone_hits = 0
    min_clearance_m = 1e9
    esc_steps = 0

    for _ in range(600):  # up to 6 s
        # Preview pure-pursuit driver targeting ISO 3888-2 centerline
        lookahead = max(6.5, min(11.0, 0.52 * max(sim.vx, 5.0)))
        x_la = sim.x + lookahead
        y_la = ref_path_y(x_la)
        dx = x_la - sim.x
        dy = y_la - sim.y
        alpha = (math.atan2(dy, max(0.5, dx)) - sim.yaw + math.pi) % (2.0 * math.pi) - math.pi
        ld = math.hypot(dx, dy)
        delta_road = math.atan2(2.0 * wheelbase * math.sin(alpha), max(2.0, ld))
        sw_cmd = max(-7.5, min(7.5, delta_road * steer_ratio))

        # ISO 3888-2: lift throttle upon entering gate (x >= 2 m)
        thr_cmd = 0.12 if sim.x < 2.0 else 0.0
        pt = sim.step(dt, sw_cmd, thr_cmd, 0.0)
        trace.append(pt)
        if pt.esc_active:
            esc_steps += 1

        bounds = corridor_bounds(pt.x)
        if bounds is not None:
            y_lo, y_hi = bounds
            half_w = 0.5 * veh_width
            clear_lo = (pt.y - half_w) - y_lo
            clear_hi = y_hi - (pt.y + half_w)
            clearance = min(clear_lo, clear_hi)
            min_clearance_m = min(min_clearance_m, clearance)
            if clearance < 0.0:
                cone_hits += 1

        if pt.x >= x_end + 4.0:
            break

    metrics: Dict[str, Any] = {
        "entry_speed_kmh": round(entry_speed_kmh, 2),
        "exit_speed_kmh": round(trace[-1].vx * 3.6 if trace else 0.0, 2),
        "corridor_passed": (cone_hits == 0 and (trace[-1].x >= x_end if trace else False)),
        "cone_hits": cone_hits,
        "min_cone_clearance_m": round(min_clearance_m if min_clearance_m < 1e8 else 0.0, 3),
        "peak_ay_mps2": round(max(abs(p.ay) for p in trace) if trace else 0.0, 3),
        "peak_yaw_rate_radps": round(max(abs(p.yaw_rate) for p in trace) if trace else 0.0, 4),
        "peak_roll_deg": round(max(abs(p.roll_deg) for p in trace) if trace else 0.0, 3),
        "esc_active_steps": esc_steps,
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


def has_recorded_control_columns(rows: Sequence[Dict[str, float]]) -> bool:
    if not rows:
        return False
    keys = set(rows[0].keys())
    return bool(keys & {"sw_rad", "steer_rad", "steering_wheel_rad", "throttle", "brake"})


def replay_csv_controls(
    cfg: Dict[str, Any],
    tir: PacejkaTir,
    measured_rows: Sequence[Dict[str, float]],
    road_mu: float = 0.95,
) -> List[SimTracePoint]:
    """Replays exact recorded CSV control inputs (steer/throttle/brake) through the 14-DOF model."""
    if not measured_rows:
        return []
    sim = FourWheelSimulator(cfg, tir, road_mu=road_mu)
    v0 = float(measured_rows[0].get("vx", 0.0))
    sim.reset(v0)
    t0 = float(measured_rows[0]["t"])
    sim.t = t0

    def get_sw(row: Dict[str, float]) -> float:
        for col in ("sw_rad", "steer_rad", "steering_wheel_rad"):
            if col in row:
                return float(row[col])
        return 0.0

    trace: List[SimTracePoint] = []
    # Seed initial sample at t0
    trace.append(
        SimTracePoint(
            t=t0,
            x=sim.x,
            y=sim.y,
            vx=sim.vx,
            vy=sim.vy,
            ax=0.0,
            ay=0.0,
            yaw=sim.yaw,
            yaw_rate=sim.r,
            pitch_deg=0.0,
            roll_deg=0.0,
            min_wheel_omega=min(sim.omega),
            abs_active=False,
            esc_active=False,
            sw_cmd_rad=get_sw(measured_rows[0]),
            throttle_cmd=float(measured_rows[0].get("throttle", 0.0)),
            brake_cmd=float(measured_rows[0].get("brake", 0.0)),
        )
    )
    for i in range(1, len(measured_rows)):
        prev = measured_rows[i - 1]
        cur = measured_rows[i]
        dt = float(cur["t"]) - float(prev["t"])
        if dt <= 1e-6:
            continue
        sw_cmd = get_sw(prev)
        thr_cmd = float(prev.get("throttle", 0.0))
        brk_cmd = float(prev.get("brake", 0.0))
        trace.append(sim.step(dt, sw_cmd, thr_cmd, brk_cmd))
    return trace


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
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Coordinate-descent fit replaying recorded CSV control inputs when present."""
    meas_t = [r["t"] for r in measured_rows]
    signal_col = "vx" if "vx" in measured_rows[0] else "yaw_rate"
    meas_v = [r[signal_col] for r in measured_rows]
    use_replay = has_recorded_control_columns(measured_rows)

    def evaluate_cfg(cand_cfg: Dict[str, Any]) -> float:
        if use_replay:
            trace = replay_csv_controls(cand_cfg, tir, measured_rows)
        elif maneuver == "step_steer":
            _, trace = run_step_steer(cand_cfg, tir)
        elif maneuver == "double_lane_change":
            _, trace = run_double_lane_change(cand_cfg, tir)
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

    summary: Dict[str, Any] = {
        "signal": signal_col,
        "fit_mode": "control_replay" if use_replay else "maneuver_template",
        "initial_rmse": round(initial_rmse, 5),
        "fitted_rmse": round(best_rmse, 5),
    }
    return best_cfg, summary


def validate_with_engine_binary(
    engine_bin: Path,
    yaml_path: Path,
    steps: int = 40,
    initial_speed_mps: float = 15.0,
) -> Dict[str, Any]:
    """Cross-validate calibrated 14-DOF vehicle + .tir parameters against the compiled C++ engine binary.

    Writes a temporary headless run/engine/rig/sensors config bundle referencing ``yaml_path``
    and its resolved ``.tir`` file, runs ``gs_sim_nogpu`` (or ``gs_sim_server --backend mock``)
    with ``--metrics-out``, parses real ``metrics.json`` and per-step ``ego_x`` telemetry, and
    compares the C++ 14-DOF trajectory against the Python ``FourWheelSimulator``.
    """
    if not engine_bin.exists():
        return {
            "ok": False,
            "skipped": True,
            "cross_validation_passed": False,
            "engine_bin": str(engine_bin),
            "error": "binary not found",
        }
    if not yaml_path.exists():
        return {
            "ok": False,
            "skipped": False,
            "cross_validation_passed": False,
            "engine_bin": str(engine_bin),
            "config": str(yaml_path),
            "error": "calibration YAML not found",
        }

    try:
        cfg = load_yaml_file(yaml_path)
        tir_rel = cfg["vehicle"]["tir_file"]
        tir_path = (yaml_path.parent / tir_rel) if not os.path.isabs(tir_rel) else Path(tir_rel)
        tir_path = tir_path.resolve()
        yaml_abs = yaml_path.resolve()
        tir = PacejkaTir.from_file(tir_path)

        step_hz = 20
        step_dt = 1.0 / float(step_hz)

        with tempfile.TemporaryDirectory(prefix="gs_cal_engine_xval_") as tmpdir:
            tmp = Path(tmpdir)
            engine_yaml = tmp / "engine.yaml"
            sensors_yaml = tmp / "sensors.yaml"
            rig_yaml = tmp / "rig.yaml"
            run_yaml = tmp / "run.yaml"
            metrics_path = tmp / "metrics.json"

            engine_yaml.write_text(
                "schema_version: 1\n"
                "engine:\n"
                "  scheduler:\n"
                "    time_representation: rational\n"
                "    logical_tick: auto\n"
                "  simulation:\n"
                "    collision: true\n"
                "    state_sampling:\n"
                "      default_mode: interpolate\n"
                "      on_unavailable: report_invalid\n"
                "  sensor_backend: mock\n"
                "  monitoring:\n"
                "    enabled: true\n",
                encoding="utf-8",
            )
            sensors_yaml.write_text(
                "schema_version: 1\n"
                "sensors:\n"
                "  chassis:\n"
                "    type: chassis\n"
                "    frequency_hz: 100\n"
                "    phase_s: 0\n"
                "    measurement: ideal\n"
                "    fields: all\n",
                encoding="utf-8",
            )
            rig_yaml.write_text(
                "schema_version: 1\n"
                "rig:\n"
                "  ego:\n"
                "    id: ego\n"
                "    model: calibrated/four_wheel_14dof\n"
                f"    calibration_yaml: {json.dumps(str(yaml_abs))}\n"
                f"    tir_file: {json.dumps(str(tir_path))}\n"
                f"    speed_mps: {initial_speed_mps:.4f}\n"
                "    dynamics_hz: 100\n"
                "  sensor_config: sensors.yaml\n",
                encoding="utf-8",
            )
            run_yaml.write_text(
                "schema_version: 1\n"
                "run:\n"
                "  engine_config: engine.yaml\n"
                "  rig_config: rig.yaml\n"
                "  use_case: sil\n"
                "  scene: builtin/straight_road\n"
                "  map_package: builtin/straight_road_v1\n"
                "  time:\n"
                "    mode: synchronous\n"
                f"    step_period: {{num: 1, den: {step_hz}}}\n"
                "    completion: CallbackCompleted\n"
                "    step_timeout_ms: 5000\n"
                "  seed: 42\n",
                encoding="utf-8",
            )

            cmd = [
                str(engine_bin),
                "--config",
                str(run_yaml),
                "--backend",
                "mock",
                "--steps",
                str(steps),
                "--metrics-out",
                str(metrics_path),
            ]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )

            stdout = proc.stdout or ""
            stderr = proc.stderr or ""
            model_match = re.search(r"ego_model='([^']+)'", stdout)
            ego_model = model_match.group(1) if model_match else ""

            step_pattern = re.compile(
                r"Step\s+(\d+)\s+\[[^\]]+\]\s+samples=(\d+)\s+ego_commits=(\d+)\s+\(total=(\d+)\)\s+ego_x=([-+]?\d+(?:\.\d+)?)m"
            )
            cpp_x_by_step: List[float] = []
            total_ego_commits = 0
            for m in step_pattern.finditer(stdout):
                total_ego_commits = int(m.group(4))
                cpp_x_by_step.append(float(m.group(5)))

            metrics_loaded = False
            metrics_summary: Dict[str, Any] = {}
            if metrics_path.is_file():
                try:
                    raw_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                    if isinstance(raw_metrics, dict):
                        metrics_loaded = True
                        metrics_summary = {
                            "top_level_keys": sorted(raw_metrics.keys()),
                            "num_entries": len(raw_metrics),
                        }
                except Exception as m_exc:
                    metrics_summary = {"parse_error": str(m_exc)}

        # Run matching Python 14-DOF coast-down simulation from identical initial speed.
        sim = FourWheelSimulator(cfg, tir, road_mu=0.95)
        sim.reset(initial_vx=initial_speed_mps)
        py_x_by_step: List[float] = []
        for _ in range(steps):
            pt = sim.step(dt=step_dt, sw_cmd_rad=0.0, throttle_cmd=0.0, brake_cmd=0.0)
            py_x_by_step.append(pt.x)

        cpp_final_x = cpp_x_by_step[-1] if cpp_x_by_step else 0.0
        py_final_x = py_x_by_step[-1] if py_x_by_step else 0.0
        delta_x_m = abs(cpp_final_x - py_final_x)
        rel_delta_pct = (delta_x_m / max(1e-6, abs(py_final_x))) * 100.0

        n_cmp = min(len(cpp_x_by_step), len(py_x_by_step))
        if n_cmp > 0:
            sq_errs = [(cpp_x_by_step[i] - py_x_by_step[i]) ** 2 for i in range(n_cmp)]
            step_rmse_x_m = math.sqrt(sum(sq_errs) / float(n_cmp))
        else:
            step_rmse_x_m = float("inf")

        xval_passed = (
            proc.returncode == 0
            and ego_model == "calibrated/four_wheel_14dof"
            and len(cpp_x_by_step) == steps
            and total_ego_commits >= steps
            and metrics_loaded
            and cpp_final_x > 1.0
            and rel_delta_pct <= 15.0
        )

        result: Dict[str, Any] = {
            "ok": xval_passed,
            "skipped": False,
            "cross_validation_passed": xval_passed,
            "engine_bin": str(engine_bin),
            "config": str(yaml_abs),
            "tir_file": str(tir_path),
            "returncode": proc.returncode,
            "ego_model": ego_model,
            "steps_requested": steps,
            "steps_executed": len(cpp_x_by_step),
            "total_ego_commits": total_ego_commits,
            "initial_speed_mps": initial_speed_mps,
            "cpp_final_ego_x_m": round(cpp_final_x, 4),
            "py_final_ego_x_m": round(py_final_x, 4),
            "delta_x_m": round(delta_x_m, 4),
            "rel_delta_pct": round(rel_delta_pct, 4),
            "step_rmse_x_m": round(step_rmse_x_m, 4) if math.isfinite(step_rmse_x_m) else None,
            "metrics_loaded": metrics_loaded,
            "metrics_summary": metrics_summary,
        }
        if proc.returncode != 0:
            result["stderr_tail"] = stderr.splitlines()[-10:]
        return result
    except Exception as exc:
        return {
            "ok": False,
            "skipped": False,
            "cross_validation_passed": False,
            "engine_bin": str(engine_bin),
            "config": str(yaml_path),
            "error": str(exc),
        }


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
    dlc_metrics, _ = run_double_lane_change(cfg, tir)
    wet_metrics = run_wet_abs_brake(cfg, tir)

    # Validate ISO physical sanity bounds
    assert 3.0 <= ab_metrics["time_0_100_kmh_s"] <= 10.0, f"Unexpected 0-100s: {ab_metrics}"
    assert 25.0 <= ab_metrics["brake_100_0_dist_m"] <= 55.0, f"Unexpected 100-0m: {ab_metrics}"
    assert ab_metrics["peak_squat_pitch_deg"] < -0.3, f"Expected accel squat (<0): {ab_metrics}"
    assert ab_metrics["peak_dive_pitch_deg"] > 0.5, f"Expected brake dive (>0): {ab_metrics}"

    assert circle_metrics["num_speeds"] >= 5, f"Expected >=5 ISO 4138 speeds: {circle_metrics}"
    assert circle_metrics["steady_state_converged"] is True, f"ISO 4138 did not converge: {circle_metrics}"
    assert 0.2 <= circle_metrics["understeer_gradient_deg_per_g"] <= 8.0, f"Unexpected K_us: {circle_metrics}"
    assert 0.5 <= circle_metrics["roll_gradient_deg_per_g"] <= 10.0, f"Unexpected roll grad: {circle_metrics}"

    assert 3.5 <= step_metrics["steady_ay_mps2"] <= 4.5, f"Expected ~4 m/s^2 steady ay: {step_metrics}"
    assert 0.03 <= step_metrics["yaw_response_time_50_90_s"] <= 0.6, f"Unexpected 50-90 response: {step_metrics}"
    assert 0.03 <= step_metrics["yaw_rise_time_10_90_s"] <= 0.6, f"Unexpected rise time: {step_metrics}"
    assert step_metrics["steady_yaw_rate_radps"] > 0.08, f"Unexpected steady yaw rate: {step_metrics}"

    assert dlc_metrics["corridor_passed"] is True, f"ISO 3888-2 DLC failed: {dlc_metrics}"
    assert dlc_metrics["cone_hits"] == 0, f"ISO 3888-2 hit cones: {dlc_metrics}"

    assert wet_metrics["abs_on"]["abs_triggered"] is True, f"ABS did not trigger on wet mu=0.35: {wet_metrics}"
    assert wet_metrics["abs_on"]["min_omega_moving_radps"] > 5.0, f"ABS failed to prevent lockup: {wet_metrics}"
    assert wet_metrics["abs_off"]["locked_fraction"] > 0.3, f"Expected wheel lockup with ABS OFF: {wet_metrics}"

    # Synthetic real-vehicle CSV matching + control-replay parameter fitting test
    perturbed_cfg = copy.deepcopy(cfg)
    perturbed_cfg["mass_inertia"]["sprung_mass_kg"] = 1760.0
    perturbed_cfg["aerodynamics"]["drag_coeff_cd"] = 0.34
    _, synth_trace = run_accel_brake(perturbed_cfg, tir)

    with tempfile.TemporaryDirectory(prefix="gs_cal_selftest_") as tmpdir:
        csv_path = Path(tmpdir) / "measured_can_imu.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["t", "vx", "ax", "yaw_rate", "pitch_deg", "roll_deg", "sw_rad", "throttle", "brake"]
            )
            for pt in synth_trace[::5]:
                writer.writerow(
                    [
                        f"{pt.t:.4f}",
                        f"{pt.vx:.4f}",
                        f"{pt.ax:.4f}",
                        f"{pt.yaw_rate:.5f}",
                        f"{pt.pitch_deg:.4f}",
                        f"{pt.roll_deg:.4f}",
                        f"{pt.sw_cmd_rad:.5f}",
                        f"{pt.throttle_cmd:.4f}",
                        f"{pt.brake_cmd:.4f}",
                    ]
                )

        measured = load_measured_csv(csv_path)
        fitted_cfg, fit_summary = fit_calibration_to_csv(cfg, tir, measured, maneuver="accel_brake", max_iters=12)
        out_yaml = Path(tmpdir) / "fitted_sedan.yaml"
        save_yaml_file(fitted_cfg, out_yaml)
        assert out_yaml.exists(), "Failed to save fitted calibration YAML"
        assert fit_summary["fit_mode"] == "control_replay", f"Expected control_replay mode: {fit_summary}"
        assert fit_summary["fitted_rmse"] < fit_summary["initial_rmse"] * 0.4, (
            f"Fitting did not converge: {fit_summary}"
        )

    report = {
        "status": "PASS",
        "accel_brake": ab_metrics,
        "steady_state_circle_iso4138": circle_metrics,
        "step_steer_iso7401": step_metrics,
        "double_lane_change_iso3888_2": dlc_metrics,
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
        choices=["all", "accel_brake", "steady_state_circle", "step_steer", "double_lane_change", "wet_abs_brake"],
        default="all",
        help="ISO maneuver to execute",
    )
    parser.add_argument("--measured-csv", type=Path, default=None, help="Real-vehicle CAN/IMU CSV for comparison")
    parser.add_argument("--fit", action="store_true", help="Fit calibration parameters to --measured-csv")
    parser.add_argument("--output-yaml", type=Path, default=None, help="Output path for fitted calibration YAML")
    parser.add_argument("--engine-bin", type=Path, default=None, help="Optional C++ engine binary for cross-validation")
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
    dlc_trace: List[SimTracePoint] = []

    if args.maneuver in ("all", "accel_brake"):
        results["accel_brake"], accel_trace = run_accel_brake(cfg, tir)
    if args.maneuver in ("all", "steady_state_circle"):
        results["steady_state_circle_iso4138"] = run_steady_state_circle(cfg, tir)
    if args.maneuver in ("all", "step_steer"):
        results["step_steer_iso7401"], step_trace = run_step_steer(cfg, tir)
    if args.maneuver in ("all", "double_lane_change"):
        results["double_lane_change_iso3888_2"], dlc_trace = run_double_lane_change(cfg, tir)
    if args.maneuver in ("all", "wet_abs_brake"):
        results["wet_abs_brake"] = run_wet_abs_brake(cfg, tir)

    if args.engine_bin is not None:
        results["engine_bin_validation"] = validate_with_engine_binary(args.engine_bin, args.config)

    if args.measured_csv is not None:
        measured = load_measured_csv(args.measured_csv)
        if has_recorded_control_columns(measured):
            ref_trace = replay_csv_controls(cfg, tir, measured)
        elif args.maneuver == "step_steer":
            ref_trace = step_trace
        elif args.maneuver == "double_lane_change":
            ref_trace = dlc_trace
        else:
            ref_trace = accel_trace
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
                cfg,
                tir,
                measured,
                maneuver=args.maneuver if args.maneuver in ("step_steer", "double_lane_change") else "accel_brake",
            )
            results["parameter_fit"] = fit_summary
            if args.output_yaml is not None:
                save_yaml_file(fitted_cfg, args.output_yaml)
                results["output_yaml"] = str(args.output_yaml)

    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
