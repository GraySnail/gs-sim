#!/usr/bin/env bash
# ==============================================================================
# GS-Sim One-Click Local Hardware Verification Script
# Target: Ubuntu 24.04 LTS + NVIDIA RTX 3060 (12 GB) / RTX 40xx / RTX 50xx
#
# Performs:
#   1. NVIDIA GPU (--gpu-index <N>) & Vulkan 1.3 ICD check (rejects accidental
#      llvmpipe fallback unless --allow-software is explicitly passed)
#   2. Pinned asset verification / sync (assets.lock.json)
#   3. Release build via CMake + Ninja (build_rtx_release)
#   4. Full CTest suite (hardware RT, SHaRC multi-camera, BC5/BC7 native block
#      compression, GPU LiDAR/Radar, Jolt + 14-DOF/FMU, CUDA OPAQUE_FD interop)
#   5. 1080p photorealistic renders (day, wet, sunset, night) with --dump-frames,
#      --dump-lidar, --metrics-out + automated visual quality & golden SSIM/PSNR
#      regression gate + 1080p 2 SPP real-time SVGF/SHaRC benchmark + Config C
#      (7x1080p pinhole + 4x1280x1080 fisheye) multi-camera GPU benchmark +
#      configurable RAM/VRAM leak-slope soak test (--soak-steps) + 1 km x 1 km
#      CPU multi-view culling validation (--benchmark-stress) + live IPC UDS
#      multi-sensor compressed MCAP v1.0 capture (--observer-only)
#   6. Structured report generation at /tmp/gs_sim_rtx3060_report/summary.json
#      (including soak_metrics, visual_quality, live_ipc_mcap) and Lichtblick
#      inspection instructions
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

ALLOW_SOFTWARE=0
SKIP_BUILD=0
INSTALL_DEPS=0
SUITE="all"
GPU_INDEX=0
BUILD_DIR="${REPO_ROOT}/build_rtx_release"
REPORT_DIR="/tmp/gs_sim_rtx3060_report"
RT_SPP=16
REALTIME_SPP=2
RENDER_STEPS=3
REALTIME_STEPS=5
CONFIG_C_SPP=2
CONFIG_C_STEPS=3
CONFIG_C_SCALE=""
SOAK_STEPS=60
SOAK_SPP=1
SOAK_SCALE=""
MAX_RSS_SLOPE_MB_PER_STEP="1.0"
MAX_VRAM_SLOPE_MB_PER_STEP="1.0"
GOLDEN_DIR=""
MIN_SSIM="0.90"
MIN_PSNR="28.0"
CONFIG_PATH="${REPO_ROOT}/docs/examples/run.yaml"

RTX_APT_PACKAGES=(
  cmake ninja-build g++ pkg-config
  vulkan-tools libvulkan-dev glslang-tools spirv-tools
  libglm-dev libyaml-cpp-dev nlohmann-json3-dev libgtest-dev
  libstb-dev libmeshoptimizer-dev libvulkan-memory-allocator-dev
  python3-pil python3-numpy
)

usage() {
  cat <<EOF
Usage: $0 [options]

Options:
  --install-deps                    Install required Ubuntu 24.04 build/Vulkan/C++ dependencies via apt
  --allow-software                  Allow running on Mesa Lavapipe (llvmpipe) software Vulkan
                                    (by default, exits with error if real NVIDIA GPU is missing)
  --gpu-index <N>                   Target NVIDIA GPU index for nvidia-smi -i <N> and
                                    gs_sim_server --gpu-index <N> (default: 0)
  --suite <mode>                    Benchmark suite to run: all (default), default, or config_c
                                      all      : 1080p presets + 2 SPP realtime + Config C 11-cam GPU + soak + CPU stress
                                      default  : 1080p presets + 2 SPP realtime + soak + CPU stress
                                      config_c : Config C (7x1080p + 4x1280x1080) 11-cam GPU + soak + CPU stress
  --build-dir <dir>                 CMake Release build directory (default: build_rtx_release)
  --report-dir <dir>                Output directory for report & artifacts (default: /tmp/gs_sim_rtx3060_report)
  --rt-spp <N>                      Path-tracing samples per pixel for 1080p quality renders (default: 16)
  --realtime-spp <N>                Path-tracing SPP for 1080p real-time SVGF/SHaRC benchmark (default: 2)
  --steps <N>                       Simulation steps per preset render (default: 3)
  --config-c-spp <N>                Path-tracing SPP for Config C 11-camera GPU benchmark (default: 2)
  --config-c-steps <N>              Simulation steps for Config C 11-camera GPU benchmark (default: 3)
  --config-c-scale <F>              Resolution scale for Config C GPU benchmark (default: 1.0 on RTX, 0.25 on llvmpipe)
  --soak-steps <N>                  Continuous stepping count for RAM/VRAM leak-slope soak gate
                                    (default: 60; pass 600 for deep soak, 0 to skip)
  --soak-scale <F>                  Resolution scale during soak test (default: 0.5 on RTX, 0.25 on llvmpipe)
  --max-rss-slope-mb-per-step <F>   Maximum allowed steady-state RSS growth slope in MiB/step (default: 1.0)
  --max-vram-slope-mb-per-step <F>  Maximum allowed steady-state VRAM growth slope in MiB/step (default: 1.0)
  --golden-dir <dir>                Optional directory of golden reference PNG frames for SSIM/PSNR regression gate
  --min-ssim <F>                    Minimum allowed SSIM vs --golden-dir (default: 0.90)
  --min-psnr <F>                    Minimum allowed PSNR (dB) vs --golden-dir (default: 28.0)
  --skip-build                      Skip CMake configure/build and reuse existing build directory
  -h, --help                        Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --install-deps)
      INSTALL_DEPS=1
      shift
      ;;
    --allow-software)
      ALLOW_SOFTWARE=1
      shift
      ;;
    --skip-build)
      SKIP_BUILD=1
      shift
      ;;
    --gpu-index)
      GPU_INDEX="$2"
      if ! [[ "${GPU_INDEX}" =~ ^[0-9]+$ ]]; then
        echo "[ERROR] Invalid --gpu-index '${GPU_INDEX}' (expected non-negative integer)" >&2
        exit 2
      fi
      shift 2
      ;;
    --suite)
      SUITE="$2"
      if [[ "${SUITE}" != "all" && "${SUITE}" != "default" && "${SUITE}" != "config_c" ]]; then
        echo "[ERROR] Invalid --suite value '${SUITE}' (expected: all, default, or config_c)" >&2
        exit 2
      fi
      shift 2
      ;;
    --build-dir)
      BUILD_DIR="$2"
      shift 2
      ;;
    --report-dir)
      REPORT_DIR="$2"
      shift 2
      ;;
    --rt-spp)
      RT_SPP="$2"
      shift 2
      ;;
    --realtime-spp)
      REALTIME_SPP="$2"
      shift 2
      ;;
    --steps)
      RENDER_STEPS="$2"
      shift 2
      ;;
    --config-c-spp)
      CONFIG_C_SPP="$2"
      shift 2
      ;;
    --config-c-steps)
      CONFIG_C_STEPS="$2"
      shift 2
      ;;
    --config-c-scale)
      CONFIG_C_SCALE="$2"
      shift 2
      ;;
    --soak-steps)
      SOAK_STEPS="$2"
      if ! [[ "${SOAK_STEPS}" =~ ^[0-9]+$ ]]; then
        echo "[ERROR] Invalid --soak-steps '${SOAK_STEPS}' (expected non-negative integer)" >&2
        exit 2
      fi
      shift 2
      ;;
    --soak-scale)
      SOAK_SCALE="$2"
      shift 2
      ;;
    --max-rss-slope-mb-per-step)
      MAX_RSS_SLOPE_MB_PER_STEP="$2"
      shift 2
      ;;
    --max-vram-slope-mb-per-step)
      MAX_VRAM_SLOPE_MB_PER_STEP="$2"
      shift 2
      ;;
    --golden-dir)
      GOLDEN_DIR="$2"
      shift 2
      ;;
    --min-ssim)
      MIN_SSIM="$2"
      shift 2
      ;;
    --min-psnr)
      MIN_PSNR="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown option: $1" >&2
      usage
      exit 2
      ;;
  esac
done

mkdir -p "${REPORT_DIR}/renders" "${REPORT_DIR}/logs"

log_step() {
  echo ""
  echo "================================================================================"
  echo "[GS-Sim RTX Verify] $1"
  echo "================================================================================"
}

if [[ "${INSTALL_DEPS}" -eq 1 ]]; then
  log_step "0/6 Installing Ubuntu 24.04 Build & Vulkan 1.3 Dependencies"
  sudo apt-get update
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y "${RTX_APT_PACKAGES[@]}"
else
  MISSING_TOOLS=()
  for tool in cmake ninja g++ glslangValidator vulkaninfo; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
      MISSING_TOOLS+=("${tool}")
    fi
  done
  if [[ ${#MISSING_TOOLS[@]} -gt 0 ]]; then
    echo "[ERROR] Missing required toolchain commands: ${MISSING_TOOLS[*]}" >&2
    echo "        Run with --install-deps or install manually:" >&2
    echo "        sudo apt-get update && sudo apt-get install -y ${RTX_APT_PACKAGES[*]}" >&2
    exit 1
  fi
fi

# ------------------------------------------------------------------------------
# Step 1: Verify Real NVIDIA GPU & Vulkan 1.3 Hardware ICD
# ------------------------------------------------------------------------------
log_step "1/6 Checking NVIDIA GPU Driver (gpu_index=${GPU_INDEX}) & Vulkan 1.3 ICD"

GPU_NAME="unknown"
DRIVER_VERSION="unknown"
VRAM_TOTAL_MB=0
VRAM_PEAK_MB=0
VULKAN_DEVICE_NAME="unknown"
VULKAN_IS_NVIDIA=0
VULKAN_IS_SOFTWARE=0

if command -v nvidia-smi >/dev/null 2>&1; then
  if NVIDIA_CSV="$(nvidia-smi -i "${GPU_INDEX}" --query-gpu=name,driver_version,memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1)" && [[ -n "${NVIDIA_CSV}" ]]; then
    GPU_NAME="$(echo "${NVIDIA_CSV}" | awk -F',' '{gsub(/^[ \t]+|[ \t]+$/, "", $1); print $1}')"
    DRIVER_VERSION="$(echo "${NVIDIA_CSV}" | awk -F',' '{gsub(/^[ \t]+|[ \t]+$/, "", $2); print $2}')"
    VRAM_TOTAL_MB="$(echo "${NVIDIA_CSV}" | awk -F',' '{gsub(/^[ \t]+|[ \t]+$/, "", $3); print $3}')"
    echo "  Selected GPU Index  : ${GPU_INDEX}"
    echo "  Detected NVIDIA GPU : ${GPU_NAME}"
    echo "  Driver Version      : ${DRIVER_VERSION}"
    echo "  VRAM Total          : ${VRAM_TOTAL_MB} MiB"
  else
    echo "[WARN] nvidia-smi -i ${GPU_INDEX} did not report an active NVIDIA GPU."
  fi
else
  echo "[WARN] nvidia-smi not found on PATH."
fi

if ! command -v vulkaninfo >/dev/null 2>&1; then
  echo "[ERROR] vulkaninfo not found. Install with: sudo apt-get install -y vulkan-tools" >&2
  exit 1
fi

VULKAN_SUMMARY_FILE="${REPORT_DIR}/logs/vulkaninfo_summary.txt"
vulkaninfo --summary >"${VULKAN_SUMMARY_FILE}" 2>&1 || true

# Inspect reported Vulkan physical devices
if grep -qiE "NVIDIA|RTX|GeForce|Quadro" "${VULKAN_SUMMARY_FILE}"; then
  VULKAN_IS_NVIDIA=1
  VULKAN_DEVICE_NAME="$(grep -iE "deviceName" "${VULKAN_SUMMARY_FILE}" | grep -iE "NVIDIA|RTX|GeForce|Quadro" | sed -n "$((GPU_INDEX + 1))p" | sed 's/.*=[ \t]*//')"
  if [[ -z "${VULKAN_DEVICE_NAME}" ]]; then
    VULKAN_DEVICE_NAME="$(grep -iE "deviceName" "${VULKAN_SUMMARY_FILE}" | grep -iE "NVIDIA|RTX|GeForce|Quadro" | head -n 1 | sed 's/.*=[ \t]*//')"
  fi
fi

if grep -qiE "llvmpipe|lavapipe" "${VULKAN_SUMMARY_FILE}"; then
  if [[ "${VULKAN_IS_NVIDIA}" -eq 0 ]]; then
    VULKAN_IS_SOFTWARE=1
    VULKAN_DEVICE_NAME="$(grep -iE "deviceName" "${VULKAN_SUMMARY_FILE}" | head -n 1 | sed 's/.*=[ \t]*//')"
  fi
fi

echo "  Vulkan Device       : ${VULKAN_DEVICE_NAME}"

if [[ "${VULKAN_IS_NVIDIA}" -eq 0 ]]; then
  echo ""
  echo "[WARNING] Active Vulkan driver is NOT an NVIDIA hardware GPU!"
  if [[ "${VULKAN_IS_SOFTWARE}" -eq 1 ]]; then
    echo "          Detected Mesa Lavapipe (llvmpipe) CPU software rasterizer/RT fallback."
  fi
  echo "          Check: nvidia-smi -i ${GPU_INDEX}, /usr/share/vulkan/icd.d/nvidia_icd.json, and unset VK_ICD_FILENAMES."
  if [[ "${ALLOW_SOFTWARE}" -eq 0 ]]; then
    echo "[ERROR] Aborting hardware verification to prevent silent software fallback." >&2
    echo "        Re-run with --allow-software if you intentionally want to test on llvmpipe." >&2
    exit 1
  else
    echo "[INFO] --allow-software set: continuing on software Vulkan driver."
  fi
fi

# Background process tracking & unified cleanup trap
VRAM_MONITOR_PID=""
LIVE_SERVER_PID=""
LIVE_BRIDGE_PID=""
SOAK_PROC_PID=""
LIVE_UDS_SOCK="${REPORT_DIR}/gs_sim_verify.sock"
VRAM_TRACE_FILE="${REPORT_DIR}/logs/vram_samples_mb.txt"
: >"${VRAM_TRACE_FILE}"

start_vram_monitor() {
  if [[ "${VULKAN_IS_NVIDIA}" -eq 1 ]] && command -v nvidia-smi >/dev/null 2>&1; then
    (
      while true; do
        nvidia-smi -i "${GPU_INDEX}" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n 1 >>"${VRAM_TRACE_FILE}" || true
        sleep 0.25
      done
    ) &
    VRAM_MONITOR_PID=$!
  fi
}

stop_vram_monitor() {
  if [[ -n "${VRAM_MONITOR_PID}" ]]; then
    kill "${VRAM_MONITOR_PID}" 2>/dev/null || true
    wait "${VRAM_MONITOR_PID}" 2>/dev/null || true
    VRAM_MONITOR_PID=""
  fi
}

cleanup_all_background() {
  stop_vram_monitor
  for pid in "${LIVE_BRIDGE_PID}" "${LIVE_SERVER_PID}" "${SOAK_PROC_PID}"; do
    if [[ -n "${pid}" ]]; then
      kill "${pid}" 2>/dev/null || true
      wait "${pid}" 2>/dev/null || true
    fi
  done
  rm -f "${LIVE_UDS_SOCK}" 2>/dev/null || true
}
trap cleanup_all_background EXIT

# ------------------------------------------------------------------------------
# Step 2: Verify or Sync Pinned Assets (assets.lock.json)
# ------------------------------------------------------------------------------
log_step "2/6 Verifying Pinned Asset Library (assets.lock.json)"

cd "${REPO_ROOT}"
if python3 tools/asset_manager/sync_assets.py --verify-only; then
  echo "  Asset library verified cleanly against assets.lock.json."
else
  echo "  Asset verification failed or incomplete; syncing pinned assets..."
  python3 tools/asset_manager/sync_assets.py
  python3 tools/asset_manager/sync_assets.py --verify-only
fi

# ------------------------------------------------------------------------------
# Step 3: Configure & Build in Release Mode with Ninja
# ------------------------------------------------------------------------------
log_step "3/6 Configuring & Building Release Target (${BUILD_DIR})"

if [[ "${SKIP_BUILD}" -eq 0 ]]; then
  cmake -B "${BUILD_DIR}" -S "${REPO_ROOT}" -G Ninja -DCMAKE_BUILD_TYPE=Release
  cmake --build "${BUILD_DIR}" -j"$(nproc)"
else
  echo "  --skip-build specified: reusing ${BUILD_DIR}"
fi

SERVER_BIN="${BUILD_DIR}/app/gs_sim_server"
CLIENT_BIN="${BUILD_DIR}/app/gs_sim_client"
VIZ_BRIDGE_BIN="${BUILD_DIR}/app/gs_sim_viz_bridge"

if [[ ! -x "${SERVER_BIN}" ]]; then
  echo "[ERROR] Expected server binary not found: ${SERVER_BIN}" >&2
  exit 1
fi

# Start sampling GPU VRAM across CTest + 1080p renders + Config C + soak + stress benchmark
start_vram_monitor

# ------------------------------------------------------------------------------
# Step 4: Run Full CTest Suite
# ------------------------------------------------------------------------------
log_step "4/6 Running Full CTest Suite (RT, SHaRC, BC5/BC7, GPU LiDAR/Radar, Jolt/14-DOF/FMU, CUDA OPAQUE_FD)"

CTEST_LOG="${REPORT_DIR}/logs/ctest.log"
CTEST_EXIT=0
set +e
ctest --test-dir "${BUILD_DIR}" --output-on-failure 2>&1 | tee "${CTEST_LOG}"
CTEST_EXIT=${PIPESTATUS[0]}
set -e

if [[ "${CTEST_EXIT}" -ne 0 ]]; then
  echo "[ERROR] CTest failed with exit code ${CTEST_EXIT}. See ${CTEST_LOG}" >&2
  exit "${CTEST_EXIT}"
fi

# ------------------------------------------------------------------------------
# Step 5: GPU Camera Renders, Visual Gate, Config C, Soak Leak Gate & Live MCAP
# ------------------------------------------------------------------------------
log_step "5/6 Running GPU Photorealistic Benchmarks (suite=${SUITE}, gpu_index=${GPU_INDEX}), Soak Gate & Live IPC MCAP"

SERVER_HELP="$("${SERVER_BIN}" --help 2>&1 || true)"
HAS_DUMP_LIDAR=0
if echo "${SERVER_HELP}" | grep -q -- "--dump-lidar"; then
  HAS_DUMP_LIDAR=1
fi
GPU_INDEX_ARGS=()
if echo "${SERVER_HELP}" | grep -q -- "--gpu-index"; then
  GPU_INDEX_ARGS=(--gpu-index "${GPU_INDEX}")
fi

RT2_DIR="${REPORT_DIR}/renders/realtime_2spp"
RT2_METRICS_JSON="${RT2_DIR}/metrics.json"
VISUAL_QUALITY_JSON="${REPORT_DIR}/logs/visual_quality.json"
SOAK_METRICS_JSON="${REPORT_DIR}/logs/soak_metrics.json"
SOAK_CSV="${REPORT_DIR}/logs/soak_timeseries.csv"
LIVE_MCAP_JSON="${REPORT_DIR}/logs/live_ipc_mcap.json"

if [[ "${SUITE}" == "all" || "${SUITE}" == "default" ]]; then
  PRESETS=("day" "wet" "sunset" "night")
  for PRESET in "${PRESETS[@]}"; do
    OUT_DIR="${REPORT_DIR}/renders/${PRESET}"
    LIDAR_DIR="${OUT_DIR}/lidar"
    METRICS_JSON="${OUT_DIR}/metrics.json"
    mkdir -p "${OUT_DIR}" "${LIDAR_DIR}"

    echo "  -> [GPU Camera+LiDAR] Rendering 1080p preset='${PRESET}' (spp=${RT_SPP}, steps=${RENDER_STEPS})..."
    CMD=(
      "${SERVER_BIN}"
      --config "${CONFIG_PATH}"
      --backend vulkan
      --quality photoreal
      --env-preset "${PRESET}"
      --rt-spp "${RT_SPP}"
      --render-scale 1.0
      --steps "${RENDER_STEPS}"
      --dump-frames "${OUT_DIR}"
      --metrics-out "${METRICS_JSON}"
    )
    if [[ "${HAS_DUMP_LIDAR}" -eq 1 ]]; then
      CMD+=(--dump-lidar "${LIDAR_DIR}")
    fi
    if [[ ${#GPU_INDEX_ARGS[@]} -gt 0 ]]; then
      CMD+=("${GPU_INDEX_ARGS[@]}")
    fi

    "${CMD[@]}" >"${REPORT_DIR}/logs/render_${PRESET}.log" 2>&1

    # Convert dumped PPM frames to PNG for viewing & visual regression comparison
    python3 - "${OUT_DIR}" <<'PYEOF' || true
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])
try:
    from PIL import Image
except ImportError:
    sys.exit(0)

for ppm in sorted(out_dir.glob("*.ppm")):
    png = ppm.with_suffix(".png")
    with Image.open(ppm) as im:
        im.save(png)
PYEOF
  done

  # Automated Visual Quality Sanity & Golden SSIM / PSNR Regression Gate
  echo "  -> [Visual Quality Gate] Evaluating brightness, dynamic range, non-black ratio, and golden SSIM/PSNR..."
  python3 - "${REPORT_DIR}/renders" "${VISUAL_QUALITY_JSON}" "${GOLDEN_DIR}" "${MIN_SSIM}" "${MIN_PSNR}" <<'PYEOF'
import json
import math
import sys
from pathlib import Path

renders_root = Path(sys.argv[1])
out_json = Path(sys.argv[2])
golden_dir_s = sys.argv[3]
min_ssim = float(sys.argv[4])
min_psnr = float(sys.argv[5])

try:
    import numpy as np
    from PIL import Image
except ImportError as exc:
    report = {
        "evaluated": False,
        "passed": False,
        "error": f"PIL/numpy required for visual quality gate: {exc}",
    }
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[ERROR] {report['error']}", file=sys.stderr)
    sys.exit(1)


def to_rgb_f32(path: Path) -> "np.ndarray":
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32)


def rgb_to_luma(arr: "np.ndarray") -> "np.ndarray":
    return 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]


def compute_psnr(a: "np.ndarray", b: "np.ndarray") -> float:
    mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-10:
        return 99.0
    return 10.0 * math.log10((255.0 * 255.0) / mse)


def compute_ssim(luma_a: "np.ndarray", luma_b: "np.ndarray", win: int = 8) -> float:
    h, w = luma_a.shape
    bh = h // win
    bw = w // win
    if bh == 0 or bw == 0:
        mu_x = float(np.mean(luma_a))
        mu_y = float(np.mean(luma_b))
        vx = float(np.var(luma_a))
        vy = float(np.var(luma_b))
        cov = float(np.mean((luma_a - mu_x) * (luma_b - mu_y)))
        c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
        return ((2 * mu_x * mu_y + c1) * (2 * cov + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (vx + vy + c2))
    xa = luma_a[: bh * win, : bw * win].reshape(bh, win, bw, win).transpose(0, 2, 1, 3).reshape(-1, win * win)
    xb = luma_b[: bh * win, : bw * win].reshape(bh, win, bw, win).transpose(0, 2, 1, 3).reshape(-1, win * win)
    mu_x = np.mean(xa, axis=1)
    mu_y = np.mean(xb, axis=1)
    vx = np.var(xa, axis=1)
    vy = np.var(xb, axis=1)
    cov = np.mean((xa - mu_x[:, None]) * (xb - mu_y[:, None]), axis=1)
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    ssim_map = ((2.0 * mu_x * mu_y + c1) * (2.0 * cov + c2)) / (
        (mu_x ** 2 + mu_y ** 2 + c1) * (vx + vy + c2)
    )
    return float(np.mean(ssim_map))


golden_root = Path(golden_dir_s) if golden_dir_s else None
presets_report = {}
failures = []

for preset in ("day", "wet", "sunset", "night"):
    pdir = renders_root / preset
    frames = sorted(pdir.glob("*.png")) or sorted(pdir.glob("*.ppm"))
    if not frames:
        failures.append(f"preset '{preset}' produced zero rendered frames")
        presets_report[preset] = {"passed": False, "error": "no_frames"}
        continue

    frame_stats = []
    preset_ok = True
    min_mean = 0.5 if preset == "night" else 3.0
    for fpath in frames:
        rgb = to_rgb_f32(fpath)
        luma = rgb_to_luma(rgb)
        mean_luma = float(np.mean(luma))
        std_luma = float(np.std(luma))
        p05 = float(np.percentile(luma, 5))
        p95 = float(np.percentile(luma, 95))
        dyn_range = p95 - p05
        non_black_ratio = float(np.mean(luma > 2.0))
        has_nan = bool(np.isnan(rgb).any() or np.isinf(rgb).any())

        sanity_ok = (
            (not has_nan)
            and mean_luma >= min_mean
            and mean_luma <= 253.0
            and std_luma >= 1.0
            and non_black_ratio >= 0.05
        )
        entry = {
            "frame": fpath.name,
            "width": int(rgb.shape[1]),
            "height": int(rgb.shape[0]),
            "mean_luma": round(mean_luma, 3),
            "std_luma": round(std_luma, 3),
            "dynamic_range_p95_p05": round(dyn_range, 3),
            "non_black_ratio": round(non_black_ratio, 4),
            "sanity_ok": sanity_ok,
        }
        if not sanity_ok:
            preset_ok = False
            failures.append(
                f"{preset}/{fpath.name}: sanity failed (mean={mean_luma:.2f}, std={std_luma:.2f}, non_black={non_black_ratio:.3f})"
            )

        if golden_root is not None:
            g_cand = golden_root / preset / fpath.name
            if not g_cand.is_file():
                g_cand = golden_root / fpath.name
            if g_cand.is_file():
                g_rgb = to_rgb_f32(g_cand)
                if g_rgb.shape != rgb.shape:
                    preset_ok = False
                    entry["golden_ok"] = False
                    entry["golden_error"] = f"shape_mismatch {rgb.shape} vs {g_rgb.shape}"
                    failures.append(f"{preset}/{fpath.name}: golden shape mismatch")
                else:
                    psnr_v = compute_psnr(rgb, g_rgb)
                    ssim_v = compute_ssim(luma, rgb_to_luma(g_rgb))
                    g_ok = (ssim_v >= min_ssim) and (psnr_v >= min_psnr)
                    entry["golden_path"] = str(g_cand)
                    entry["psnr_db"] = round(psnr_v, 3)
                    entry["ssim"] = round(ssim_v, 5)
                    entry["golden_ok"] = g_ok
                    if not g_ok:
                        preset_ok = False
                        failures.append(
                            f"{preset}/{fpath.name}: golden gate failed (SSIM={ssim_v:.4f} < {min_ssim}, PSNR={psnr_v:.2f} < {min_psnr})"
                        )
        frame_stats.append(entry)

    presets_report[preset] = {
        "passed": preset_ok,
        "frame_count": len(frame_stats),
        "frames": frame_stats,
    }

report = {
    "evaluated": True,
    "golden_dir": str(golden_root) if golden_root is not None else None,
    "thresholds": {"min_ssim": min_ssim, "min_psnr_db": min_psnr},
    "passed": len(failures) == 0,
    "failures": failures,
    "presets": presets_report,
}
out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
if not report["passed"]:
    print("[ERROR] Visual quality / SSIM-PSNR regression gate FAILED:", file=sys.stderr)
    for msg in failures:
        print(f"  - {msg}", file=sys.stderr)
    sys.exit(1)
print(f"  [Visual Quality Gate] PASSED across {len(presets_report)} presets ({', '.join(presets_report.keys())}).")
PYEOF

  mkdir -p "${RT2_DIR}"
  echo "  -> [GPU Camera] Benchmarking 1080p real-time mode (spp=${REALTIME_SPP}, SVGF+SHaRC, steps=${REALTIME_STEPS}, zero disk dump)..."
  RT2_CMD=(
    "${SERVER_BIN}"
    --config "${CONFIG_PATH}"
    --backend vulkan
    --quality photoreal
    --env-preset day
    --rt-spp "${REALTIME_SPP}"
    --render-scale 1.0
    --steps "${REALTIME_STEPS}"
    --metrics-out "${RT2_METRICS_JSON}"
  )
  if [[ ${#GPU_INDEX_ARGS[@]} -gt 0 ]]; then
    RT2_CMD+=("${GPU_INDEX_ARGS[@]}")
  fi
  "${RT2_CMD[@]}" >"${REPORT_DIR}/logs/render_realtime_2spp.log" 2>&1
fi

CONFIG_C_DIR="${REPORT_DIR}/config_c"
CONFIG_C_METRICS_JSON="${REPORT_DIR}/renders/config_c/metrics.json"
EFFECTIVE_CONFIG_C_SCALE="${CONFIG_C_SCALE}"
if [[ -z "${EFFECTIVE_CONFIG_C_SCALE}" ]]; then
  if [[ "${VULKAN_IS_NVIDIA}" -eq 1 ]]; then
    EFFECTIVE_CONFIG_C_SCALE="1.0"
  else
    EFFECTIVE_CONFIG_C_SCALE="0.25"
  fi
fi

if [[ "${SUITE}" == "all" || "${SUITE}" == "config_c" ]]; then
  mkdir -p "${CONFIG_C_DIR}" "${REPORT_DIR}/renders/config_c"

  cat >"${CONFIG_C_DIR}/run.yaml" <<'EOF'
# Generated Config C (7x1080p pinhole + 4x1280x1080 fisheye) multi-camera GPU benchmark
schema_version: 1
run:
  engine_config: engine.yaml
  rig_config: rig.yaml
  use_case: sil
  scene: builtin/straight_road
  map_package: builtin/straight_road_v1
  time:
    mode: synchronous
    step_period: {num: 1, den: 20}
    completion: CallbackCompleted
    step_timeout_ms: 30000
  seed: 42
EOF

  cat >"${CONFIG_C_DIR}/engine.yaml" <<'EOF'
schema_version: 1
engine:
  scheduler:
    time_representation: rational
    logical_tick: auto
  simulation:
    collision: true
    state_sampling:
      default_mode: interpolate
      on_unavailable: report_invalid
  sensor_backend: vulkan
  monitoring:
    enabled: true
EOF

  cat >"${CONFIG_C_DIR}/rig.yaml" <<'EOF'
schema_version: 1
rig:
  ego:
    id: ego
    model: builtin/constant_velocity
    speed_mps: 10
    dynamics_hz: 100
  sensor_config: sensors_config_c.yaml
EOF

  cat >"${CONFIG_C_DIR}/sensors_config_c.yaml" <<'EOF'
# Config C full camera suite: 7x 1920x1080 pinhole + 4x 1280x1080 fisheye (20,044,800 px/step)
schema_version: 1
sensors:
  chassis:
    type: chassis
    frequency_hz: 100
    phase_s: 0
    measurement: ideal
    fields: all
  cam_front_wide:
    type: camera
    calibration: builtin/front_pinhole
    frequency_hz: 20
    phase_s: 0
    measurement: realistic
    projection: pinhole
    width: 1920
    height: 1080
    pixel_format: RGB24
  cam_front_narrow:
    type: camera
    calibration: builtin/front_pinhole
    frequency_hz: 20
    phase_s: 0
    measurement: realistic
    projection: pinhole
    width: 1920
    height: 1080
    pixel_format: RGB24
  cam_front_left:
    type: camera
    calibration: builtin/left_pinhole
    frequency_hz: 20
    phase_s: 0
    measurement: realistic
    projection: pinhole
    width: 1920
    height: 1080
    pixel_format: RGB24
  cam_front_right:
    type: camera
    calibration: builtin/right_pinhole
    frequency_hz: 20
    phase_s: 0
    measurement: realistic
    projection: pinhole
    width: 1920
    height: 1080
    pixel_format: RGB24
  cam_side_left:
    type: camera
    calibration: builtin/left_pinhole
    frequency_hz: 20
    phase_s: 0
    measurement: realistic
    projection: pinhole
    width: 1920
    height: 1080
    pixel_format: RGB24
  cam_side_right:
    type: camera
    calibration: builtin/right_pinhole
    frequency_hz: 20
    phase_s: 0
    measurement: realistic
    projection: pinhole
    width: 1920
    height: 1080
    pixel_format: RGB24
  cam_rear_tele:
    type: camera
    calibration: builtin/rear_pinhole
    frequency_hz: 20
    phase_s: 0
    measurement: realistic
    projection: pinhole
    width: 1920
    height: 1080
    pixel_format: RGB24
  cam_fisheye_front:
    type: camera
    calibration: builtin/front_fisheye
    frequency_hz: 20
    phase_s: 0
    measurement: realistic
    projection: fisheye
    width: 1280
    height: 1080
    pixel_format: NV12
  cam_fisheye_rear:
    type: camera
    calibration: builtin/rear_fisheye
    frequency_hz: 20
    phase_s: 0
    measurement: realistic
    projection: fisheye
    width: 1280
    height: 1080
    pixel_format: NV12
  cam_fisheye_left:
    type: camera
    calibration: builtin/left_fisheye
    frequency_hz: 20
    phase_s: 0
    measurement: realistic
    projection: fisheye
    width: 1280
    height: 1080
    pixel_format: NV12
  cam_fisheye_right:
    type: camera
    calibration: builtin/right_fisheye
    frequency_hz: 20
    phase_s: 0
    measurement: realistic
    projection: fisheye
    width: 1280
    height: 1080
    pixel_format: NV12
EOF

  echo "  -> [GPU Multi-Cam Config C] Benchmarking 11 cameras (7x1080p pinhole + 4x1280x1080 fisheye, spp=${CONFIG_C_SPP}, scale=${EFFECTIVE_CONFIG_C_SCALE}, steps=${CONFIG_C_STEPS}, zero disk dump)..."
  CFGC_CMD=(
    "${SERVER_BIN}"
    --config "${CONFIG_C_DIR}/run.yaml"
    --backend vulkan
    --quality photoreal
    --env-preset day
    --rt-spp "${CONFIG_C_SPP}"
    --render-scale "${EFFECTIVE_CONFIG_C_SCALE}"
    --steps "${CONFIG_C_STEPS}"
    --metrics-out "${CONFIG_C_METRICS_JSON}"
  )
  if [[ ${#GPU_INDEX_ARGS[@]} -gt 0 ]]; then
    CFGC_CMD+=("${GPU_INDEX_ARGS[@]}")
  fi
  "${CFGC_CMD[@]}" >"${REPORT_DIR}/logs/render_config_c.log" 2>&1
fi

# ------------------------------------------------------------------------------
# Configurable Soak & RAM/VRAM Leak-Slope Gate
# ------------------------------------------------------------------------------
if [[ "${SOAK_STEPS}" -gt 0 ]]; then
  SOAK_CONFIG="${CONFIG_PATH}"
  if [[ -f "${CONFIG_C_DIR}/run.yaml" ]]; then
    SOAK_CONFIG="${CONFIG_C_DIR}/run.yaml"
  fi
  EFFECTIVE_SOAK_SCALE="${SOAK_SCALE}"
  if [[ -z "${EFFECTIVE_SOAK_SCALE}" ]]; then
    if [[ "${VULKAN_IS_NVIDIA}" -eq 1 ]]; then
      EFFECTIVE_SOAK_SCALE="0.5"
    else
      EFFECTIVE_SOAK_SCALE="0.25"
    fi
  fi

  echo "  -> [Soak & Leak-Slope Gate] Running ${SOAK_STEPS} continuous steps (scale=${EFFECTIVE_SOAK_SCALE}, spp=${SOAK_SPP}, config=${SOAK_CONFIG})..."
  echo "elapsed_s,rss_mb,vram_mb" >"${SOAK_CSV}"

  SOAK_CMD=(
    "${SERVER_BIN}"
    --config "${SOAK_CONFIG}"
    --backend vulkan
    --quality photoreal
    --env-preset day
    --rt-spp "${SOAK_SPP}"
    --render-scale "${EFFECTIVE_SOAK_SCALE}"
    --steps "${SOAK_STEPS}"
    --max-retained-samples 32
    --metrics-out "${REPORT_DIR}/logs/soak_run_metrics.json"
  )
  if [[ ${#GPU_INDEX_ARGS[@]} -gt 0 ]]; then
    SOAK_CMD+=("${GPU_INDEX_ARGS[@]}")
  fi

  SOAK_START_NS="$(date +%s%N)"
  "${SOAK_CMD[@]}" >"${REPORT_DIR}/logs/soak_run.log" 2>&1 &
  SOAK_PROC_PID=$!

  while kill -0 "${SOAK_PROC_PID}" 2>/dev/null; do
    NOW_NS="$(date +%s%N)"
    ELAPSED_S="$(awk -v s="${SOAK_START_NS}" -v n="${NOW_NS}" 'BEGIN { printf "%.3f", (n - s) / 1e9 }')"
    RSS_KB="$(awk '/^VmRSS:/ { print $2; exit }' "/proc/${SOAK_PROC_PID}/status" 2>/dev/null || echo 0)"
    RSS_MB="$(awk -v kb="${RSS_KB:-0}" 'BEGIN { printf "%.2f", kb / 1024.0 }')"
    VRAM_MB="0"
    if [[ "${VULKAN_IS_NVIDIA}" -eq 1 ]] && command -v nvidia-smi >/dev/null 2>&1; then
      VRAM_MB="$(nvidia-smi -i "${GPU_INDEX}" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d '[:space:]' || echo 0)"
    fi
    echo "${ELAPSED_S},${RSS_MB},${VRAM_MB:-0}" >>"${SOAK_CSV}"
    sleep 0.25
  done

  set +e
  wait "${SOAK_PROC_PID}"
  SOAK_EXIT=$?
  set -e
  SOAK_PROC_PID=""

  if [[ "${SOAK_EXIT}" -ne 0 ]]; then
    echo "[ERROR] Soak run failed with exit code ${SOAK_EXIT}. See ${REPORT_DIR}/logs/soak_run.log" >&2
    exit "${SOAK_EXIT}"
  fi

  python3 - "${SOAK_CSV}" "${SOAK_METRICS_JSON}" "${SOAK_STEPS}" "${MAX_RSS_SLOPE_MB_PER_STEP}" "${MAX_VRAM_SLOPE_MB_PER_STEP}" "${VULKAN_IS_NVIDIA}" <<'PYEOF'
import csv
import json
import sys
from pathlib import Path

csv_path = Path(sys.argv[1])
out_json = Path(sys.argv[2])
soak_steps = int(sys.argv[3])
max_rss_slope = float(sys.argv[4])
max_vram_slope = float(sys.argv[5])
is_nvidia = sys.argv[6] == "1"

times, rss_vals, vram_vals = [], [], []
with csv_path.open("r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        try:
            times.append(float(row["elapsed_s"]))
            rss_vals.append(float(row["rss_mb"]))
            vram_vals.append(float(row["vram_mb"]))
        except (KeyError, ValueError):
            continue


def ols_slope(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    denom = sum((x - mx) ** 2 for x in xs)
    if denom <= 1e-9:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom


# Drop initial 20% warmup samples when enough samples exist so initial pipeline/TLAS setup
# is not mistaken for a steady-state memory leak.
n_total = len(times)
start_idx = int(n_total * 0.2) if n_total >= 5 else 0
ss_t = times[start_idx:]
ss_rss = rss_vals[start_idx:]
ss_vram = vram_vals[start_idx:]

total_dur = max(1e-6, (times[-1] - times[0]) if n_total >= 2 else 1.0)
steps_per_sec = float(soak_steps) / total_dur

rss_slope_per_sec = ols_slope(ss_t, ss_rss)
vram_slope_per_sec = ols_slope(ss_t, ss_vram) if is_nvidia else 0.0
rss_slope_per_step = rss_slope_per_sec / max(1e-6, steps_per_sec)
vram_slope_per_step = vram_slope_per_sec / max(1e-6, steps_per_sec)

rss_net_growth = (ss_rss[-1] - ss_rss[0]) if len(ss_rss) >= 2 else 0.0
vram_net_growth = (ss_vram[-1] - ss_vram[0]) if (is_nvidia and len(ss_vram) >= 2) else 0.0

rss_ok = (rss_slope_per_step <= max_rss_slope) and (rss_net_growth <= max(64.0, max_rss_slope * soak_steps))
vram_ok = (not is_nvidia) or (
    (vram_slope_per_step <= max_vram_slope) and (vram_net_growth <= max(64.0, max_vram_slope * soak_steps))
)

metrics = {
    "enabled": True,
    "soak_steps": soak_steps,
    "samples_collected": n_total,
    "steady_state_samples": len(ss_t),
    "duration_s": round(total_dur, 3),
    "rss_start_mb": round(ss_rss[0], 2) if ss_rss else 0.0,
    "rss_end_mb": round(ss_rss[-1], 2) if ss_rss else 0.0,
    "rss_peak_mb": round(max(rss_vals), 2) if rss_vals else 0.0,
    "rss_net_growth_mb": round(rss_net_growth, 3),
    "rss_slope_mb_per_sec": round(rss_slope_per_sec, 5),
    "rss_slope_mb_per_step": round(rss_slope_per_step, 5),
    "max_rss_slope_mb_per_step": max_rss_slope,
    "rss_leak_ok": rss_ok,
    "vram_start_mb": round(ss_vram[0], 2) if ss_vram else 0.0,
    "vram_end_mb": round(ss_vram[-1], 2) if ss_vram else 0.0,
    "vram_peak_mb": round(max(vram_vals), 2) if vram_vals else 0.0,
    "vram_net_growth_mb": round(vram_net_growth, 3),
    "vram_slope_mb_per_sec": round(vram_slope_per_sec, 5),
    "vram_slope_mb_per_step": round(vram_slope_per_step, 5),
    "max_vram_slope_mb_per_step": max_vram_slope,
    "vram_leak_ok": vram_ok,
    "passed": rss_ok and vram_ok,
    "timeseries_csv": str(csv_path),
}
out_json.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
if not metrics["passed"]:
    print(f"[ERROR] Soak RAM/VRAM leak-slope gate FAILED: {json.dumps(metrics)}", file=sys.stderr)
    sys.exit(1)
print(
    f"  [Soak & Leak-Slope Gate] PASSED ({soak_steps} steps, "
    f"RSS slope={metrics['rss_slope_mb_per_step']:.4f} MiB/step, "
    f"VRAM slope={metrics['vram_slope_mb_per_step']:.4f} MiB/step)."
)
PYEOF
else
  echo '{"enabled": false, "passed": true, "note": "skipped via --soak-steps 0"}' >"${SOAK_METRICS_JSON}"
fi

STRESS_LOG="${REPORT_DIR}/logs/benchmark_stress.log"
echo "  -> [CPU Multi-View Culling & 1 km Scene Validation] Running --benchmark-stress (CPU motion + 11-camera visibility culling only; no GPU pixel shading)..."
"${SERVER_BIN}" --benchmark-stress >"${STRESS_LOG}" 2>&1
cat "${STRESS_LOG}"

# ------------------------------------------------------------------------------
# Live IPC Multi-Sensor Compressed MCAP v1.0 Capture (Observer Mode)
# ------------------------------------------------------------------------------
MCAP_SAMPLE_PATH=""
LIVE_MCAP_MODE="skipped"
LIVE_MCAP_OK=0
if [[ -x "${VIZ_BRIDGE_BIN}" ]]; then
  VIZ_HELP="$("${VIZ_BRIDGE_BIN}" --help 2>&1 || true)"
  if echo "${VIZ_HELP}" | grep -q -- "--mcap-out"; then
    MCAP_CAND="${REPORT_DIR}/gs_sim_live_ipc.mcap"
    rm -f "${MCAP_CAND}" "${LIVE_UDS_SOCK}"

    VIZ_EXTRA_ARGS=()
    if echo "${VIZ_HELP}" | grep -q -- "--image-format"; then
      VIZ_EXTRA_ARGS+=(--image-format jpeg)
    fi
    if echo "${VIZ_HELP}" | grep -q -- "--mcap-compression"; then
      VIZ_EXTRA_ARGS+=(--mcap-compression lz4)
    fi

    echo "  -> [Live IPC MCAP] Starting gs_sim_server on UDS (${LIVE_UDS_SOCK}) + gs_sim_viz_bridge --observer-only..."
    LIVE_SRV_CMD=(
      "${SERVER_BIN}"
      --config "${CONFIG_PATH}"
      --backend vulkan
      --quality photoreal
      --env-preset day
      --rt-spp 1
      --render-scale 0.5
      --serve-uds "${LIVE_UDS_SOCK}"
      --max-sessions 2
    )
    if [[ ${#GPU_INDEX_ARGS[@]} -gt 0 ]]; then
      LIVE_SRV_CMD+=("${GPU_INDEX_ARGS[@]}")
    fi
    "${LIVE_SRV_CMD[@]}" >"${REPORT_DIR}/logs/live_ipc_server.log" 2>&1 &
    LIVE_SERVER_PID=$!

    # Wait up to 15s for UDS socket to be ready
    SOCK_READY=0
    for _ in $(seq 1 60); do
      if [[ -S "${LIVE_UDS_SOCK}" ]]; then
        SOCK_READY=1
        break
      fi
      if ! kill -0 "${LIVE_SERVER_PID}" 2>/dev/null; then
        break
      fi
      sleep 0.25
    done

    if [[ "${SOCK_READY}" -eq 1 ]]; then
      if [[ -x "${CLIENT_BIN}" ]]; then
        LIVE_MCAP_MODE="live_uds_observer_with_client"
        VIZ_CMD=(
          "${VIZ_BRIDGE_BIN}"
          --uds "${LIVE_UDS_SOCK}"
          --observer-only
          --bind 127.0.0.1
          --ws-port 0
          --http-port 0
          --steps 5
          --mcap-out "${MCAP_CAND}"
        )
        if [[ ${#VIZ_EXTRA_ARGS[@]} -gt 0 ]]; then
          VIZ_CMD+=("${VIZ_EXTRA_ARGS[@]}")
        fi
        "${VIZ_CMD[@]}" >"${REPORT_DIR}/logs/viz_bridge.log" 2>&1 &
        LIVE_BRIDGE_PID=$!
        sleep 0.5

        set +e
        timeout 60 "${CLIENT_BIN}" --uds "${LIVE_UDS_SOCK}" --steps 5 >"${REPORT_DIR}/logs/live_ipc_client.log" 2>&1
        CLIENT_RC=$?
        # Give observer bridge time to flush final MCAP chunks, then stop cleanly
        for _ in $(seq 1 40); do
          if ! kill -0 "${LIVE_BRIDGE_PID}" 2>/dev/null; then
            break
          fi
          sleep 0.25
        done
        if kill -0 "${LIVE_BRIDGE_PID}" 2>/dev/null; then
          kill -INT "${LIVE_BRIDGE_PID}" 2>/dev/null || true
          wait "${LIVE_BRIDGE_PID}" 2>/dev/null || true
        else
          wait "${LIVE_BRIDGE_PID}" 2>/dev/null || true
        fi
        LIVE_BRIDGE_PID=""
        set -e
      else
        LIVE_MCAP_MODE="live_uds_active_bridge"
        VIZ_CMD=(
          "${VIZ_BRIDGE_BIN}"
          --uds "${LIVE_UDS_SOCK}"
          --bind 127.0.0.1
          --ws-port 0
          --http-port 0
          --steps 5
          --mcap-out "${MCAP_CAND}"
        )
        if [[ ${#VIZ_EXTRA_ARGS[@]} -gt 0 ]]; then
          VIZ_CMD+=("${VIZ_EXTRA_ARGS[@]}")
        fi
        timeout 60 "${VIZ_CMD[@]}" >"${REPORT_DIR}/logs/viz_bridge.log" 2>&1 || true
      fi
    fi

    if [[ -n "${LIVE_SERVER_PID}" ]]; then
      kill -TERM "${LIVE_SERVER_PID}" 2>/dev/null || true
      wait "${LIVE_SERVER_PID}" 2>/dev/null || true
      LIVE_SERVER_PID=""
    fi
    rm -f "${LIVE_UDS_SOCK}" 2>/dev/null || true

    # Validate recorded MCAP v1.0 header magic (\x89MCAP0\r\n) and non-zero size
    if [[ -f "${MCAP_CAND}" ]]; then
      if python3 - "${MCAP_CAND}" "${LIVE_MCAP_JSON}" "${LIVE_MCAP_MODE}" <<'PYEOF'
import json
import sys
from pathlib import Path

mcap = Path(sys.argv[1])
out_j = Path(sys.argv[2])
mode = sys.argv[3]
data = mcap.read_bytes()
magic_ok = len(data) >= 16 and data[:8] == b"\x89MCAP0\r\n" and data[-8:] == b"\x89MCAP0\r\n"
info = {
    "mode": mode,
    "mcap_path": str(mcap),
    "bytes": len(data),
    "valid_mcap_v1_magic": magic_ok,
    "passed": magic_ok and len(data) > 64,
}
out_j.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
sys.exit(0 if info["passed"] else 1)
PYEOF
      then
        MCAP_SAMPLE_PATH="${MCAP_CAND}"
        LIVE_MCAP_OK=1
        echo "  [Live IPC MCAP] PASSED: recorded valid compressed MCAP v1.0 (${MCAP_CAND})."
      else
        echo "[WARN] Live IPC MCAP capture produced invalid or incomplete MCAP; see ${REPORT_DIR}/logs/viz_bridge.log" >&2
      fi
    fi
  fi
fi

stop_vram_monitor

if [[ -s "${VRAM_TRACE_FILE}" ]]; then
  VRAM_PEAK_MB="$(sort -n "${VRAM_TRACE_FILE}" | tail -n 1 | tr -d '[:space:]')"
fi

# ------------------------------------------------------------------------------
# Step 6: Generate Structured Summary Report & Lichtblick Instructions
# ------------------------------------------------------------------------------
log_step "6/6 Writing Summary Report (${REPORT_DIR}/summary.json)"

SUMMARY_JSON="${REPORT_DIR}/summary.json"
python3 - \
  "${REPORT_DIR}" "${SUMMARY_JSON}" "${GPU_INDEX}" "${GPU_NAME}" "${DRIVER_VERSION}" \
  "${VRAM_TOTAL_MB}" "${VRAM_PEAK_MB}" "${VULKAN_DEVICE_NAME}" "${VULKAN_IS_NVIDIA}" \
  "${CTEST_LOG}" "${STRESS_LOG}" "${MCAP_SAMPLE_PATH}" "${RT2_METRICS_JSON}" \
  "${CONFIG_C_METRICS_JSON}" "${SUITE}" "${CONFIG_C_SPP}" "${EFFECTIVE_CONFIG_C_SCALE}" \
  "${SOAK_METRICS_JSON}" "${VISUAL_QUALITY_JSON}" "${LIVE_MCAP_JSON}" <<'PYEOF'
import datetime
import json
import re
import sys
from pathlib import Path

(
    report_dir_s,
    summary_path_s,
    gpu_index_s,
    gpu_name,
    driver_ver,
    vram_total_s,
    vram_peak_s,
    vk_dev,
    vk_is_nv_s,
    ctest_log_s,
    stress_log_s,
    mcap_sample,
    rt2_metrics_s,
    config_c_metrics_s,
    suite_mode,
    config_c_spp_s,
    config_c_scale_s,
    soak_metrics_s,
    visual_quality_s,
    live_mcap_s,
) = sys.argv[1:21]

report_dir = Path(report_dir_s)
ctest_text = Path(ctest_log_s).read_text(encoding="utf-8", errors="replace") if Path(ctest_log_s).is_file() else ""
stress_text = Path(stress_log_s).read_text(encoding="utf-8", errors="replace") if Path(stress_log_s).is_file() else ""


def load_json_opt(path_s: str):
    p = Path(path_s)
    if not path_s or not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"raw_error": "invalid_json"}


# Parse CTest summary line (e.g. "100% tests passed, 0 tests failed out of 21")
ctest_summary = {"passed": 0, "failed": 0, "total": 0, "pass_rate_pct": 0.0}
m = re.search(r"(\d+)%\s+tests passed,\s+(\d+)\s+tests failed out of\s+(\d+)", ctest_text)
if m:
    pct, failed, total = int(m.group(1)), int(m.group(2)), int(m.group(3))
    ctest_summary = {
        "passed": total - failed,
        "failed": failed,
        "total": total,
        "pass_rate_pct": float(pct),
    }

renders = {}
for preset in ("day", "wet", "sunset", "night"):
    pdir = report_dir / "renders" / preset
    metrics_file = pdir / "metrics.json"
    renders[preset] = {
        "metrics_path": str(metrics_file) if metrics_file.is_file() else None,
        "metrics": load_json_opt(str(metrics_file)),
        "png_frames": sorted(str(p) for p in pdir.glob("*.png")),
        "ppm_frames": sorted(str(p) for p in pdir.glob("*.ppm")),
        "pcd_files": sorted(str(p) for p in pdir.rglob("*.pcd")),
    }

rt2_data = load_json_opt(rt2_metrics_s)
config_c_data = load_json_opt(config_c_metrics_s)
soak_metrics_data = load_json_opt(soak_metrics_s)
visual_quality_data = load_json_opt(visual_quality_s)
live_mcap_data = load_json_opt(live_mcap_s)

mcap_files = sorted(str(p) for p in report_dir.rglob("*.mcap"))
if mcap_sample and mcap_sample not in mcap_files and Path(mcap_sample).is_file():
    mcap_files.append(mcap_sample)

summary = {
    "schema_version": 2,
    "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "suite": suite_mode,
    "gpu": {
        "gpu_index": int(gpu_index_s),
        "name": gpu_name,
        "driver_version": driver_ver,
        "vulkan_device": vk_dev,
        "nvidia_hardware_active": vk_is_nv_s == "1",
        "vram_total_mb": int(vram_total_s) if str(vram_total_s).isdigit() else 0,
        "vram_peak_mb": int(vram_peak_s) if str(vram_peak_s).isdigit() else 0,
    },
    "ctest": ctest_summary,
    "renders_1080p": renders,
    "visual_quality": visual_quality_data,
    "realtime_1080p_2spp": {
        "metrics_path": rt2_metrics_s if Path(rt2_metrics_s).is_file() else None,
        "metrics": rt2_data,
    },
    "config_c_multicam_benchmark": {
        "description": "GPU photoreal multi-camera benchmark: 7x 1920x1080 pinhole + 4x 1280x1080 fisheye (20.04M native px/step)",
        "spp": int(config_c_spp_s) if str(config_c_spp_s).isdigit() else 0,
        "render_scale": float(config_c_scale_s),
        "config_path": str(report_dir / "config_c" / "run.yaml"),
        "metrics_path": config_c_metrics_s if Path(config_c_metrics_s).is_file() else None,
        "metrics": config_c_data,
    },
    "soak_metrics": soak_metrics_data,
    "live_ipc_mcap": live_mcap_data,
    "benchmark_stress_cpu_culling": {
        "scope": "cpu_motion_plus_gpu_scene_multiview_culling_no_pixel_shading",
        "note": "CPU 1 km x 1 km scene motion & 11-camera visibility culling validation (distinct from GPU camera pixel rendering).",
        "log_path": stress_log_s,
        "tail": stress_text.strip().splitlines()[-15:],
    },
    "artifacts": {
        "mcap_files": mcap_files,
        "report_dir": str(report_dir),
    },
}

Path(summary_path_s).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print(json.dumps({
    "suite": summary["suite"],
    "gpu": summary["gpu"],
    "ctest": summary["ctest"],
    "visual_quality_passed": (visual_quality_data or {}).get("passed"),
    "soak_passed": (soak_metrics_data or {}).get("passed"),
    "live_ipc_mcap_passed": (live_mcap_data or {}).get("passed"),
    "summary_json": summary_path_s,
}, indent=2))
PYEOF

echo ""
echo "================================================================================"
echo "  GS-Sim Local RTX Hardware Verification PASSED!"
echo "================================================================================"
echo "  Suite Mode     : ${SUITE} (gpu_index=${GPU_INDEX})"
echo "  Summary Report : ${SUMMARY_JSON}"
echo "  1080p Renders  : ${REPORT_DIR}/renders/{day,wet,sunset,night}/"
echo "  Config C Bench : ${REPORT_DIR}/renders/config_c/metrics.json"
echo "  Soak Metrics   : ${SOAK_METRICS_JSON}"
echo "  Live IPC MCAP  : ${MCAP_SAMPLE_PATH:-not_recorded} (ok=${LIVE_MCAP_OK})"
echo ""
echo "  How to inspect generated .mcap / .pcd / .png artifacts in Lichtblick:"
echo "    1. Desktop / Web Lichtblick (https://lichtblick-suite.github.io/lichtblick/):"
echo "       - Drag-and-drop any generated .mcap file from ${REPORT_DIR}/"
echo "         (or record live via: ${VIZ_BRIDGE_BIN} --uds /tmp/gs_sim.sock --observer-only --bind 127.0.0.1 --image-format jpeg --mcap-compression lz4 --mcap-out ${REPORT_DIR}/live.mcap)"
echo "       - Or connect Lichtblick directly to the live WebSocket bridge served by gs_sim_viz_bridge."
echo "    2. LiDAR / Radar Point Clouds (.pcd):"
echo "       - Located under ${REPORT_DIR}/renders/{day,wet,sunset,night}/lidar/*.pcd"
echo "       - Open via Lichtblick (MCAP PointCloud2 topic) or: pcl_viewer / CloudCompare / Open3D."
echo "    3. 1080p Photoreal Camera Frames (.png / .ppm):"
echo "       - Open ${REPORT_DIR}/renders/{day,wet,sunset,night}/*.png (e.g. eog / feh / VS Code)."
echo "================================================================================"
