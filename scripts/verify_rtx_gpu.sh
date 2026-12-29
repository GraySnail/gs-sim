#!/usr/bin/env bash
# ==============================================================================
# GS-Sim One-Click Local Hardware Verification Script
# Target: Ubuntu 24.04 LTS + NVIDIA RTX 3060 (12 GB) / RTX 40xx / RTX 50xx
#
# Performs:
#   1. NVIDIA GPU & Vulkan 1.3 ICD check (rejects accidental llvmpipe fallback
#      unless --allow-software is explicitly passed)
#   2. Pinned asset verification / sync (assets.lock.json)
#   3. Release build via CMake + Ninja (build_rtx_release)
#   4. Full CTest suite (hardware RT, SHaRC multi-camera, BC5/BC7 native block
#      compression, GPU LiDAR/Radar, Jolt + 14-DOF/FMU, CUDA OPAQUE_FD interop)
#   5. 1080p photorealistic renders (day, wet, sunset) with --dump-frames,
#      --dump-lidar, and --metrics-out + 1 km x 1 km --benchmark-stress
#   6. Structured report generation at /tmp/gs_sim_rtx3060_report/summary.json
#      and Lichtblick / Web Console inspection instructions
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

ALLOW_SOFTWARE=0
SKIP_BUILD=0
INSTALL_DEPS=0
BUILD_DIR="${REPO_ROOT}/build_rtx_release"
REPORT_DIR="/tmp/gs_sim_rtx3060_report"
RT_SPP=16
REALTIME_SPP=2
RENDER_STEPS=3
REALTIME_STEPS=5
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
  --install-deps        Install required Ubuntu 24.04 build/Vulkan/C++ dependencies via apt
  --allow-software      Allow running on Mesa Lavapipe (llvmpipe) software Vulkan
                        (by default, exits with error if real NVIDIA GPU is missing)
  --build-dir <dir>     CMake Release build directory (default: build_rtx_release)
  --report-dir <dir>    Output directory for report & artifacts (default: /tmp/gs_sim_rtx3060_report)
  --rt-spp <N>          Path-tracing samples per pixel for 1080p quality renders (default: 16)
  --realtime-spp <N>    Path-tracing SPP for 1080p real-time SVGF/SHaRC benchmark (default: 2)
  --steps <N>           Simulation steps per preset render (default: 3)
  --skip-build          Skip CMake configure/build and reuse existing build directory
  -h, --help            Show this help message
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
log_step "1/6 Checking NVIDIA GPU Driver & Vulkan 1.3 ICD"

GPU_NAME="unknown"
DRIVER_VERSION="unknown"
VRAM_TOTAL_MB=0
VRAM_PEAK_MB=0
VULKAN_DEVICE_NAME="unknown"
VULKAN_IS_NVIDIA=0
VULKAN_IS_SOFTWARE=0

if command -v nvidia-smi >/dev/null 2>&1; then
  if NVIDIA_CSV="$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1)" && [[ -n "${NVIDIA_CSV}" ]]; then
    GPU_NAME="$(echo "${NVIDIA_CSV}" | awk -F',' '{gsub(/^[ \t]+|[ \t]+$/, "", $1); print $1}')"
    DRIVER_VERSION="$(echo "${NVIDIA_CSV}" | awk -F',' '{gsub(/^[ \t]+|[ \t]+$/, "", $2); print $2}')"
    VRAM_TOTAL_MB="$(echo "${NVIDIA_CSV}" | awk -F',' '{gsub(/^[ \t]+|[ \t]+$/, "", $3); print $3}')"
    echo "  Detected NVIDIA GPU : ${GPU_NAME}"
    echo "  Driver Version      : ${DRIVER_VERSION}"
    echo "  VRAM Total          : ${VRAM_TOTAL_MB} MiB"
  else
    echo "[WARN] nvidia-smi found, but no active NVIDIA GPU was reported."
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
  VULKAN_DEVICE_NAME="$(grep -iE "deviceName" "${VULKAN_SUMMARY_FILE}" | grep -iE "NVIDIA|RTX|GeForce|Quadro" | head -n 1 | sed 's/.*=[ \t]*//')"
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
  echo "          Check: nvidia-smi, /usr/share/vulkan/icd.d/nvidia_icd.json, and unset VK_ICD_FILENAMES."
  if [[ "${ALLOW_SOFTWARE}" -eq 0 ]]; then
    echo "[ERROR] Aborting hardware verification to prevent silent software fallback." >&2
    echo "        Re-run with --allow-software if you intentionally want to test on llvmpipe." >&2
    exit 1
  else
    echo "[INFO] --allow-software set: continuing on software Vulkan driver."
  fi
fi

# Helper to sample peak VRAM asynchronously while GPU workloads run
VRAM_MONITOR_PID=""
VRAM_TRACE_FILE="${REPORT_DIR}/logs/vram_samples_mb.txt"
: >"${VRAM_TRACE_FILE}"

start_vram_monitor() {
  if [[ "${VULKAN_IS_NVIDIA}" -eq 1 ]] && command -v nvidia-smi >/dev/null 2>&1; then
    (
      while true; do
        nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n 1 >>"${VRAM_TRACE_FILE}" || true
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
trap stop_vram_monitor EXIT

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
VIZ_BRIDGE_BIN="${BUILD_DIR}/app/gs_sim_viz_bridge"

if [[ ! -x "${SERVER_BIN}" ]]; then
  echo "[ERROR] Expected server binary not found: ${SERVER_BIN}" >&2
  exit 1
fi

# Start sampling GPU VRAM across CTest + 1080p renders + stress benchmark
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
# Step 5: 1080p Photoreal Renders (day, wet, sunset) + Stress Benchmark
# ------------------------------------------------------------------------------
log_step "5/6 Running 1080p Photorealistic Renders (day, wet, sunset) & Stress Benchmark"

SERVER_HELP="$("${SERVER_BIN}" --help 2>&1 || true)"
HAS_DUMP_LIDAR=0
if echo "${SERVER_HELP}" | grep -q -- "--dump-lidar"; then
  HAS_DUMP_LIDAR=1
fi

PRESETS=("day" "wet" "sunset")
for PRESET in "${PRESETS[@]}"; do
  OUT_DIR="${REPORT_DIR}/renders/${PRESET}"
  LIDAR_DIR="${OUT_DIR}/lidar"
  METRICS_JSON="${OUT_DIR}/metrics.json"
  mkdir -p "${OUT_DIR}" "${LIDAR_DIR}"

  echo "  -> Rendering 1080p preset='${PRESET}' (spp=${RT_SPP}, steps=${RENDER_STEPS})..."
  CMD=(
    "${SERVER_BIN}"
    --config "${CONFIG_PATH}"
    --backend vulkan
    --quality photoreal
    --preset "${PRESET}"
    --rt-spp "${RT_SPP}"
    --render-scale 1.0
    --steps "${RENDER_STEPS}"
    --dump-frames "${OUT_DIR}"
    --metrics-out "${METRICS_JSON}"
  )
  if [[ "${HAS_DUMP_LIDAR}" -eq 1 ]]; then
    CMD+=(--dump-lidar "${LIDAR_DIR}")
  fi

  "${CMD[@]}" >"${REPORT_DIR}/logs/render_${PRESET}.log" 2>&1

  # Convert any dumped PPM frames to PNG for direct viewing if Pillow is available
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

RT2_DIR="${REPORT_DIR}/renders/realtime_2spp"
RT2_METRICS_JSON="${RT2_DIR}/metrics.json"
mkdir -p "${RT2_DIR}"
echo "  -> Benchmarking 1080p real-time mode (spp=${REALTIME_SPP}, SVGF+SHaRC, steps=${REALTIME_STEPS}, zero disk dump)..."
"${SERVER_BIN}" \
  --config "${CONFIG_PATH}" \
  --backend vulkan \
  --quality photoreal \
  --preset day \
  --rt-spp "${REALTIME_SPP}" \
  --render-scale 1.0 \
  --steps "${REALTIME_STEPS}" \
  --metrics-out "${RT2_METRICS_JSON}" >"${REPORT_DIR}/logs/render_realtime_2spp.log" 2>&1

STRESS_LOG="${REPORT_DIR}/logs/benchmark_stress.log"
echo "  -> Running 1 km x 1 km stress benchmark (--benchmark-stress)..."
"${SERVER_BIN}" --benchmark-stress >"${STRESS_LOG}" 2>&1
cat "${STRESS_LOG}"

# Record a sample MCAP v1.0 artifact via gs_sim_viz_bridge (--mcap-out)
MCAP_SAMPLE_PATH=""
if [[ -x "${VIZ_BRIDGE_BIN}" ]]; then
  VIZ_HELP="$("${VIZ_BRIDGE_BIN}" --help 2>&1 || true)"
  if echo "${VIZ_HELP}" | grep -q -- "--mcap-out"; then
    MCAP_CAND="${REPORT_DIR}/gs_sim_sample.mcap"
    echo "  -> Recording sample MCAP v1.0 via gs_sim_viz_bridge (${MCAP_CAND})..."
    if "${VIZ_BRIDGE_BIN}" --demo-mode --steps 5 --ws-port 0 --http-port 0 --mcap-out "${MCAP_CAND}" >"${REPORT_DIR}/logs/viz_bridge.log" 2>&1; then
      if [[ -f "${MCAP_CAND}" ]]; then
        MCAP_SAMPLE_PATH="${MCAP_CAND}"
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
python3 - "${REPORT_DIR}" "${SUMMARY_JSON}" "${GPU_NAME}" "${DRIVER_VERSION}" "${VRAM_TOTAL_MB}" "${VRAM_PEAK_MB}" "${VULKAN_DEVICE_NAME}" "${VULKAN_IS_NVIDIA}" "${CTEST_LOG}" "${STRESS_LOG}" "${MCAP_SAMPLE_PATH}" "${RT2_METRICS_JSON}" <<'PYEOF'
import datetime
import json
import re
import sys
from pathlib import Path

(
    report_dir_s,
    summary_path_s,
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
) = sys.argv[1:13]

report_dir = Path(report_dir_s)
ctest_text = Path(ctest_log_s).read_text(encoding="utf-8", errors="replace") if Path(ctest_log_s).is_file() else ""
stress_text = Path(stress_log_s).read_text(encoding="utf-8", errors="replace") if Path(stress_log_s).is_file() else ""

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
for preset in ("day", "wet", "sunset"):
    pdir = report_dir / "renders" / preset
    metrics_file = pdir / "metrics.json"
    metrics_data = None
    if metrics_file.is_file():
        try:
            metrics_data = json.loads(metrics_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            metrics_data = {"raw_error": "invalid_json"}
    renders[preset] = {
        "metrics_path": str(metrics_file) if metrics_file.is_file() else None,
        "metrics": metrics_data,
        "png_frames": sorted(str(p) for p in pdir.glob("*.png")),
        "ppm_frames": sorted(str(p) for p in pdir.glob("*.ppm")),
        "pcd_files": sorted(str(p) for p in pdir.rglob("*.pcd")),
    }

rt2_data = None
rt2_file = Path(rt2_metrics_s)
if rt2_file.is_file():
    try:
        rt2_data = json.loads(rt2_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        rt2_data = {"raw_error": "invalid_json"}

mcap_files = sorted(str(p) for p in report_dir.rglob("*.mcap"))
if mcap_sample and mcap_sample not in mcap_files and Path(mcap_sample).is_file():
    mcap_files.append(mcap_sample)

summary = {
    "schema_version": 1,
    "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "gpu": {
        "name": gpu_name,
        "driver_version": driver_ver,
        "vulkan_device": vk_dev,
        "nvidia_hardware_active": vk_is_nv_s == "1",
        "vram_total_mb": int(vram_total_s) if str(vram_total_s).isdigit() else 0,
        "vram_peak_mb": int(vram_peak_s) if str(vram_peak_s).isdigit() else 0,
    },
    "ctest": ctest_summary,
    "renders_1080p": renders,
    "realtime_1080p_2spp": {
        "metrics_path": str(rt2_file) if rt2_file.is_file() else None,
        "metrics": rt2_data,
    },
    "benchmark_stress": {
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
    "gpu": summary["gpu"],
    "ctest": summary["ctest"],
    "summary_json": summary_path_s,
}, indent=2))
PYEOF

echo ""
echo "================================================================================"
echo "  GS-Sim Local RTX Hardware Verification PASSED!"
echo "================================================================================"
echo "  Summary Report : ${SUMMARY_JSON}"
echo "  1080p Renders  : ${REPORT_DIR}/renders/{day,wet,sunset}/"
echo ""
echo "  How to inspect generated .mcap / .pcd / .png artifacts in Lichtblick:"
echo "    1. Desktop / Web Lichtblick (https://lichtblick-suite.github.io/lichtblick/):"
echo "       - Drag-and-drop any generated .mcap file from ${REPORT_DIR}/"
echo "         (or record live via: ${VIZ_BRIDGE_BIN} --uds /tmp/gs_sim.sock --record-mcap ${REPORT_DIR}/live.mcap)"
echo "       - Or connect Lichtblick directly to the live WebSocket bridge served by gs_sim_viz_bridge."
echo "    2. LiDAR / Radar Point Clouds (.pcd):"
echo "       - Located under ${REPORT_DIR}/renders/{day,wet,sunset}/lidar/*.pcd"
echo "       - Open via Lichtblick (MCAP PointCloud2 topic) or: pcl_viewer / CloudCompare / Open3D."
echo "    3. 1080p Photoreal Camera Frames (.png / .ppm):"
echo "       - Open ${REPORT_DIR}/renders/{day,wet,sunset}/*.png (e.g. eog / feh / VS Code)."
echo "================================================================================"
