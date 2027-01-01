#include <csignal>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "app/ipc_server.hpp"
#include "app/sim_engine_app.hpp"

namespace {

gs::app::SimIpcServer* g_active_ipc_server = nullptr;

void HandleStopSignal(int /*sig*/) {
    if (g_active_ipc_server) {
        g_active_ipc_server->RequestStop();
    }
}

void PrintUsage(const char* prog_name) {
    std::cout << "Usage: " << prog_name << " [options]\n"
              << "\n"
              << "Options:\n"
              << "  --config <path>              Path to run.yaml (e.g. docs/examples/run.yaml)\n"
              << "  --steps <N>                  Number of simulation steps to run (default: 3)\n"
              << "  --backend <mock|vulkan>      Override sensor backend\n"
              << "  --gpu-index <N>              Select Vulkan physical device index (-1 = auto)\n"
              << "  --gpu-uuid <UUID>            Select Vulkan physical device by UUID (32 hex chars or dashed UUID)\n"
              << "  --quality <fast|photoreal>   Vulkan render quality (default: fast)\n"
              << "  --rt-spp <N>                 Path-tracing samples per pixel for photoreal (default: 8)\n"
              << "  --preset <day|wet|sunset|night>\n"
              << "  --env-preset <day|wet|sunset|night>\n"
              << "                               Environment lighting preset for photoreal (default: day)\n"
              << "  --wetness <float>            Override surface wetness [0, 1] (-1 = use preset)\n"
              << "  --asset-library <dir>        Path to CC0 asset_library directory (auto-resolved if omitted)\n"
              << "  --mode <synchronous|real_time|fast>\n"
              << "                               Override stepping mode\n"
              << "  --dump-frames <dir>          Dump rendered Vulkan camera frames as PPM files\n"
              << "  --dump-lidar <dir>           Dump completed LiDAR scans as .pcd point clouds\n"
              << "  --render-scale <float>       Camera resolution scale factor (default: 1.0)\n"
              << "  --max-retained-samples <N>   Max retained delivered samples in RAM (default: 512, 0 = unbounded)\n"
              << "  --no-mock-camera-payloads    Skip allocating synthetic camera byte buffers in mock/nogpu mode\n"
              << "  --qa-pixel-stats             Enable full-frame CPU non-black pixel QA scan on camera frames\n"
              << "  --enable-external-memory-export\n"
              << "                               Export Vulkan OPAQUE_FD packed camera buffers for zero-copy CUDA/IPC\n"
              << "  --skip-camera-host-readback  Skip PCIe staging readback when external memory export is active\n"
              << "  --enable-uds-external-fd     Send exported Vulkan OPAQUE_FD frames over UDS via SCM_RIGHTS\n"
              << "  --metrics-out <path>         Export MetricsRegistry JSON summary to file\n"
              << "  --benchmark-stress           Run built-in 1 km x 1 km stress benchmark\n"
              << "  --serve-uds <socket_path>    Run cross-process IPC server on Linux AF_UNIX socket\n"
              << "  --serve-tcp <port>           Run cross-process IPC server on TCP 127.0.0.1:<port> (0=ephemeral)\n"
              << "  --max-sessions <N>           Stop IPC server after serving N sessions (0=unlimited)\n"
              << "  --help                       Show this help message\n";
}

bool ParseSteppingMode(const std::string& s, gs::SteppingMode& out) {
    if (s == "synchronous") {
        out = gs::SteppingMode::kSynchronous;
        return true;
    }
    if (s == "real_time") {
        out = gs::SteppingMode::kRealTime;
        return true;
    }
    if (s == "fast") {
        out = gs::SteppingMode::kFast;
        return true;
    }
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    std::string config_path;
    uint32_t num_steps = 3;
    std::string backend_override;
    int gpu_index = -1;
    std::string gpu_uuid;
    std::string quality = "fast";
    uint32_t rt_spp = 8;
    std::string env_preset = "day";
    float wetness_override = -1.0f;
    std::string asset_library_dir;
    std::string mode_str;
    std::string dump_frames_dir;
    std::string dump_lidar_dir;
    float render_scale = 1.0f;
    size_t max_retained_samples = 512;
    bool store_mock_camera_payloads = true;
    bool enable_qa_pixel_stats = false;
    bool enable_external_memory_export = false;
    bool skip_camera_host_readback = false;
    bool enable_uds_external_fd = false;
    std::string metrics_out_path;
    bool run_stress = false;
    std::string serve_uds_path;
    bool serve_tcp = false;
    uint16_t serve_tcp_port = 0;
    uint32_t max_sessions = 0;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto require_val = [&](const std::string& flag) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "Error: missing value for " << flag << "\n";
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            PrintUsage(argv[0]);
            return 0;
        } else if (arg == "--config") {
            const char* v = require_val(arg);
            if (!v) return 2;
            config_path = v;
        } else if (arg == "--steps") {
            const char* v = require_val(arg);
            if (!v) return 2;
            long n = std::strtol(v, nullptr, 10);
            if (n <= 0) {
                std::cerr << "Error: --steps must be a positive integer\n";
                return 2;
            }
            num_steps = static_cast<uint32_t>(n);
        } else if (arg == "--backend") {
            const char* v = require_val(arg);
            if (!v) return 2;
            backend_override = v;
        } else if (arg == "--gpu-index") {
            const char* v = require_val(arg);
            if (!v) return 2;
            char* end = nullptr;
            long idx = std::strtol(v, &end, 10);
            if (!end || *end != '\0' || idx < -1) {
                std::cerr << "Error: --gpu-index must be an integer >= -1\n";
                return 2;
            }
            gpu_index = static_cast<int>(idx);
        } else if (arg == "--gpu-uuid") {
            const char* v = require_val(arg);
            if (!v) return 2;
            gpu_uuid = v;
        } else if (arg == "--quality") {
            const char* v = require_val(arg);
            if (!v) return 2;
            quality = v;
            if (quality != "fast" && quality != "photoreal") {
                std::cerr << "Error: --quality must be 'fast' or 'photoreal'\n";
                return 2;
            }
        } else if (arg == "--rt-spp") {
            const char* v = require_val(arg);
            if (!v) return 2;
            char* end = nullptr;
            long n = std::strtol(v, &end, 10);
            if (!end || *end != '\0' || n <= 0) {
                std::cerr << "Error: --rt-spp must be a positive integer\n";
                return 2;
            }
            rt_spp = static_cast<uint32_t>(n);
        } else if (arg == "--preset" || arg == "--env-preset") {
            const char* v = require_val(arg);
            if (!v) return 2;
            env_preset = v;
            if (env_preset != "day" && env_preset != "wet" &&
                env_preset != "sunset" && env_preset != "night") {
                std::cerr << "Error: " << arg << " must be 'day', 'wet', 'sunset', or 'night'\n";
                return 2;
            }
        } else if (arg == "--wetness") {
            const char* v = require_val(arg);
            if (!v) return 2;
            char* end = nullptr;
            float w = std::strtof(v, &end);
            if (!end || *end != '\0' || w > 1.0f) {
                std::cerr << "Error: --wetness must be in [0, 1] or negative to use preset\n";
                return 2;
            }
            wetness_override = w;
        } else if (arg == "--asset-library") {
            const char* v = require_val(arg);
            if (!v) return 2;
            asset_library_dir = v;
        } else if (arg == "--mode") {
            const char* v = require_val(arg);
            if (!v) return 2;
            mode_str = v;
        } else if (arg == "--dump-frames") {
            const char* v = require_val(arg);
            if (!v) return 2;
            dump_frames_dir = v;
        } else if (arg == "--dump-lidar") {
            const char* v = require_val(arg);
            if (!v) return 2;
            dump_lidar_dir = v;
        } else if (arg == "--render-scale") {
            const char* v = require_val(arg);
            if (!v) return 2;
            render_scale = std::strtof(v, nullptr);
            if (render_scale <= 0.0f) {
                std::cerr << "Error: --render-scale must be > 0\n";
                return 2;
            }
        } else if (arg == "--max-retained-samples") {
            const char* v = require_val(arg);
            if (!v) return 2;
            char* end = nullptr;
            long n = std::strtol(v, &end, 10);
            if (!end || *end != '\0' || n < 0) {
                std::cerr << "Error: --max-retained-samples must be >= 0\n";
                return 2;
            }
            max_retained_samples = static_cast<size_t>(n);
        } else if (arg == "--no-mock-camera-payloads") {
            store_mock_camera_payloads = false;
        } else if (arg == "--qa-pixel-stats") {
            enable_qa_pixel_stats = true;
        } else if (arg == "--enable-external-memory-export") {
            enable_external_memory_export = true;
        } else if (arg == "--skip-camera-host-readback") {
            skip_camera_host_readback = true;
        } else if (arg == "--enable-uds-external-fd") {
            enable_uds_external_fd = true;
            enable_external_memory_export = true;
        } else if (arg == "--metrics-out") {
            const char* v = require_val(arg);
            if (!v) return 2;
            metrics_out_path = v;
        } else if (arg == "--benchmark-stress") {
            run_stress = true;
        } else if (arg == "--serve-uds") {
            const char* v = require_val(arg);
            if (!v) return 2;
            serve_uds_path = v;
        } else if (arg == "--serve-tcp") {
            const char* v = require_val(arg);
            if (!v) return 2;
            char* end = nullptr;
            long p = std::strtol(v, &end, 10);
            if (!end || *end != '\0' || p < 0 || p > 65535) {
                std::cerr << "Error: --serve-tcp expects a port in [0, 65535]\n";
                return 2;
            }
            serve_tcp = true;
            serve_tcp_port = static_cast<uint16_t>(p);
        } else if (arg == "--max-sessions") {
            const char* v = require_val(arg);
            if (!v) return 2;
            char* end = nullptr;
            long n = std::strtol(v, &end, 10);
            if (!end || *end != '\0' || n < 0) {
                std::cerr << "Error: --max-sessions must be >= 0\n";
                return 2;
            }
            max_sessions = static_cast<uint32_t>(n);
        } else {
            std::cerr << "Error: unknown argument: " << arg << "\n";
            PrintUsage(argv[0]);
            return 2;
        }
    }

    if (!serve_uds_path.empty() && serve_tcp) {
        std::cerr << "Error: --serve-uds and --serve-tcp are mutually exclusive\n";
        return 2;
    }

    if (!serve_uds_path.empty() || serve_tcp) {
        gs::app::IpcServerConfig scfg{};
        if (!serve_uds_path.empty()) {
            scfg.transport = gs::app::IpcTransportKind::kUnixDomainSocket;
            scfg.uds_path = serve_uds_path;
        } else {
            scfg.transport = gs::app::IpcTransportKind::kTcpLoopback;
            scfg.tcp_port = serve_tcp_port;
        }
        scfg.max_sessions = max_sessions;
        scfg.enable_external_memory_fd_for_uds = enable_uds_external_fd;
        scfg.initial_config_path = config_path;
        scfg.app_options.backend_override = backend_override;
        scfg.app_options.gpu_index = gpu_index;
        scfg.app_options.gpu_uuid = gpu_uuid;
        scfg.app_options.quality = quality;
        scfg.app_options.rt_spp = rt_spp;
        scfg.app_options.env_preset = env_preset;
        scfg.app_options.wetness_override = wetness_override;
        scfg.app_options.asset_library_dir = asset_library_dir;
        scfg.app_options.render_scale = render_scale;
        scfg.app_options.dump_frames_dir = dump_frames_dir;
        scfg.app_options.dump_lidar_dir = dump_lidar_dir;
        scfg.app_options.max_retained_samples = max_retained_samples;
        scfg.app_options.store_mock_camera_payloads = store_mock_camera_payloads;
        scfg.app_options.enable_qa_pixel_stats = enable_qa_pixel_stats;
        scfg.app_options.enable_external_memory_export = enable_external_memory_export;
        scfg.app_options.skip_camera_host_readback = skip_camera_host_readback;
        if (!mode_str.empty()) {
            gs::SteppingMode mode{};
            if (!ParseSteppingMode(mode_str, mode)) {
                std::cerr << "Error: invalid --mode '" << mode_str
                          << "' (expected synchronous, real_time, or fast)\n";
                return 2;
            }
            scfg.app_options.mode_override = mode;
        }

        gs::app::SimIpcServer server(scfg);
        gs::SimErrorCode lrc = server.StartListening();
        if (lrc != gs::SimErrorCode::kOk) {
            std::cerr << "[gs_sim_server] Failed to bind listener: "
                      << gs::SimErrorCodeToString(lrc) << "\n";
            return 1;
        }

        g_active_ipc_server = &server;
        std::signal(SIGINT, HandleStopSignal);
        std::signal(SIGTERM, HandleStopSignal);

        if (scfg.transport == gs::app::IpcTransportKind::kUnixDomainSocket) {
            std::cout << "[gs_sim_server] Listening UDS " << server.BoundUdsPath()
                      << " (max_sessions=" << max_sessions << ")" << std::endl;
        } else {
            std::cout << "[gs_sim_server] Listening TCP 127.0.0.1:" << server.BoundTcpPort()
                      << " (max_sessions=" << max_sessions << ")" << std::endl;
        }

        gs::SimErrorCode rrc = server.Run();
        g_active_ipc_server = nullptr;
        server.Close();

        std::cout << "[gs_sim_server] Shutdown complete | sessions=" << server.HandledSessions()
                  << " | delivery_acks=" << server.TotalDeliveryAcks() << std::endl;
        return (rrc == gs::SimErrorCode::kOk) ? 0 : 1;
    }

    if (run_stress) {
        gs::StressBenchmarkConfig scfg{};
        scfg.steps = num_steps;
        auto res = gs::SimEngineApp::RunStressBenchmark(scfg);
        if (!res.ok) {
            std::cerr << "Stress benchmark failed: " << res.error << "\n";
            return 1;
        }
        std::cout << "[gs_sim stress benchmark] 1 km x 1 km scene\n"
                  << "  Actors: " << res.total_actors
                  << " (dynamic=" << res.dynamic_vehicles
                  << ", parked=" << res.parked_vehicles
                  << ", pedestrians=" << res.pedestrians << ")\n"
                  << "  Static env: buildings=" << res.buildings
                  << ", trees=" << res.trees
                  << ", roadside_props=" << res.roadside_props
                  << " | Total instances=" << res.total_scene_instances << "\n"
                  << "  Cameras: " << res.camera_count
                  << " | Cull backend: " << (res.used_vulkan_culler ? "MultiViewCuller(GpuScene)" : "CPU-NoGPU")
                  << " | Scope: " << res.benchmark_scope << "\n"
                  << "  Steps: " << res.steps_executed
                  << " | Visible union: " << res.total_visible_instances_union
                  << " | Draw calls: " << res.total_draw_calls
                  << " | Triangles: " << res.total_triangles << "\n"
                  << std::fixed << std::setprecision(3)
                  << "  Avg step: " << res.avg_step_ms << " ms | Avg cull: " << res.avg_cull_ms << " ms\n";
        if (!metrics_out_path.empty()) {
            std::ofstream ofs(metrics_out_path);
            if (!ofs.is_open()) {
                std::cerr << "Error: failed to write metrics to " << metrics_out_path << "\n";
                return 1;
            }
            ofs << res.metrics_json << "\n";
            std::cout << "  Metrics exported to: " << metrics_out_path << "\n";
        }
        return 0;
    }

    if (config_path.empty()) {
        std::cerr << "Error: --config <path> or --benchmark-stress is required.\n";
        PrintUsage(argv[0]);
        return 2;
    }

    gs::SimEngineAppOptions opts{};
    opts.backend_override = backend_override;
    opts.gpu_index = gpu_index;
    opts.gpu_uuid = gpu_uuid;
    opts.quality = quality;
    opts.rt_spp = rt_spp;
    opts.env_preset = env_preset;
    opts.wetness_override = wetness_override;
    opts.asset_library_dir = asset_library_dir;
    opts.render_scale = render_scale;
    opts.dump_frames_dir = dump_frames_dir;
    opts.dump_lidar_dir = dump_lidar_dir;
    opts.max_retained_samples = max_retained_samples;
    opts.store_mock_camera_payloads = store_mock_camera_payloads;
    opts.enable_qa_pixel_stats = enable_qa_pixel_stats;
    opts.enable_external_memory_export = enable_external_memory_export;
    opts.skip_camera_host_readback = skip_camera_host_readback;
    if (!mode_str.empty()) {
        gs::SteppingMode mode{};
        if (!ParseSteppingMode(mode_str, mode)) {
            std::cerr << "Error: invalid --mode '" << mode_str
                      << "' (expected synchronous, real_time, or fast)\n";
            return 2;
        }
        opts.mode_override = mode;
    }

    gs::SimEngineApp app(opts);
    gs::ConfigLoadResult loaded = app.LoadConfig(config_path);
    if (!loaded.ok) {
        std::cerr << "Configuration / initialization failed:\n";
        for (const auto& d : loaded.diagnostics) {
            std::cerr << "  [" << gs::SimErrorCodeToString(d.code) << "] "
                      << d.file << " (" << d.field_path << "): " << d.message << "\n";
        }
        return 1;
    }

    gs::SimErrorCode start_rc = app.Start();
    if (start_rc != gs::SimErrorCode::kOk) {
        std::cerr << "Failed to start simulation: " << gs::SimErrorCodeToString(start_rc)
                  << " (" << app.LastError() << ")\n";
        return 1;
    }

    std::cout << "[gs_sim] Started scene='" << app.Config().run.scene
              << "' backend='" << app.ActiveBackend()
              << "' quality='" << app.ActiveQuality()
              << "' physics='" << (app.PhysicsBackend() ? gs::BackendKindToString(app.PhysicsBackend()->Kind()) : "native")
              << "' ego_model='" << (app.EgoDynamics() ? app.EgoDynamics()->ModelName() : "none")
              << "' vulkan_active=" << (app.IsVulkanActive() ? "true" : "false")
              << " photoreal_active=" << (app.IsPhotorealActive() ? "true" : "false");
    if (app.IsPhotorealActive()) {
        std::cout << " preset='" << env_preset << "' rt_spp=" << rt_spp;
    }
    std::cout << " render_scale=" << render_scale << "\n";

    uint64_t total_samples = 0;
    uint32_t completed_steps = 0;
    const bool is_sync_mode = (app.Config().run.time.mode == gs::SteppingMode::kSynchronous);
    for (uint32_t i = 0; i < num_steps; ++i) {
        gs::AppStepSummary s = is_sync_mode ? app.Step() : app.RunAutoInterval();
        if (s.code != gs::SimErrorCode::kOk) {
            std::cerr << "Step " << s.step_index << " failed: "
                      << gs::SimErrorCodeToString(s.code) << "\n";
            return 1;
        }
        ++completed_steps;
        total_samples += s.delivered_samples;
        std::cout << "  Step " << s.step_index
                  << " [" << s.t_start.ToString() << " -> " << s.t_end.ToString() << "]"
                  << " samples=" << s.delivered_samples
                  << " ego_commits=" << s.ego_commits_in_step
                  << " (total=" << s.total_ego_commits << ")"
                  << " ego_x=" << std::fixed << std::setprecision(4)
                  << s.ego_state_at_step_end.pose.translation.x << "m"
                  << " lidar_complete=" << (s.lidar_scan_completed ? "yes" : "no")
                  << "\n";
    }

    std::cout << "[gs_sim] Completed " << completed_steps << " steps | total_samples="
              << total_samples << " | total_ego_commits=" << app.TotalEgoCommits()
              << " | dumped_frames=" << app.DumpedFramePaths().size() << "\n";

    if (!metrics_out_path.empty()) {
        std::string err;
        if (!app.SaveMetricsJson(metrics_out_path, &err)) {
            std::cerr << "Error saving metrics: " << err << "\n";
            return 1;
        }
        std::cout << "[gs_sim] Metrics exported to " << metrics_out_path << "\n";
    }

    app.Stop();
    return 0;
}
