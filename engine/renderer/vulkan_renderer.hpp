#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "engine/core/diagnostics/metrics.hpp"
#include "engine/core/interfaces/sim_interfaces.hpp"
#include "engine/core/types/common_types.hpp"
#include "engine/renderer/graph/render_graph.hpp"
#include "engine/renderer/lighting/lighting_system.hpp"
#include "engine/renderer/raytracing/rt_backend.hpp"
#include "engine/renderer/temporal_history.hpp"
#include "engine/renderer/visibility/multi_view_culler.hpp"
#include "engine/rhi/vulkan/vulkan_context.hpp"
#include "engine/scene/gpu_scene.hpp"
#include "sensors/camera/isp/pixel_format.hpp"

namespace gs {

// 11-stage GPU timing breakdown matching docs/performance-budget.md.
enum class GpuTimingStage : uint8_t {
    k01_SceneUpdateAndCull = 0,
    k02_BlasTlas = 1,
    k03_Shadows = 2,
    k04_PerspectiveGeometry = 3,
    k05_FisheyePrimaryRay = 4,
    k06_PbrDirectLighting = 5,
    k07_DdgiIndirect = 6,
    k08_RtReflections = 7,
    k09_Denoise = 8,
    k10_DistortionAndIsp = 9,
    k11_OutputAndConvert = 10,
    kCount = 11,
};

const char* GpuTimingStageToString(GpuTimingStage stage);

struct WarmupManifest {
    bool warmup_perspective_pbr = true;
    bool warmup_fisheye_compute = true;
    std::string shader_spv_dir;  // Defaults to GS_SHADER_SPV_DIR if empty.
    uint32_t default_width = 320;
    uint32_t default_height = 180;
};

struct WarmupResult {
    bool ok = false;
    SimErrorCode error_code = SimErrorCode::kOk;
    std::string message;
    double warmup_time_ms = 0.0;
};

struct RenderedViewOutput {
    uint32_t view_index = 0;
    std::string camera_id;
    CameraProjectionKind projection_kind = CameraProjectionKind::kPerspective;
    uint32_t width = 0;
    uint32_t height = 0;

    // Populated only for subscribed channels.
    std::vector<Vec4f> hdr_color;
    std::vector<uint8_t> encoded_color;
    PixelLayoutDescriptor color_layout{};
    std::vector<float> depth_m;
    std::vector<Vec4f> normal_roughness;  // xy = octahedral world normal, z = roughness, w = clearcoat
    std::vector<uint32_t> instance_ids;   // Exact discrete R32_UINT (no filtering)
    std::vector<uint32_t> material_ids;   // Exact discrete R32_UINT (no filtering)
    std::vector<Vec2f> motion_vectors;    // RG16F screen-space pixel displacement (curr_px - prev_px)
};

struct FrameGroupRenderResult {
    bool ok = false;
    SimErrorCode error_code = SimErrorCode::kOk;
    std::string message;
    uint64_t frame_group_id = 0;

    CompiledRenderGraph compiled_graph{};
    MultiViewCullOutput cull_output{};
    std::vector<RenderedViewOutput> views;

    std::array<double, static_cast<size_t>(GpuTimingStage::kCount)> stage_gpu_ms{};
    double total_gpu_ms = 0.0;
    VramStats vram_stats{};
};

// Multi-View Headless Vulkan 1.3 Renderer (Perspective MRT + Fisheye Compute Raycast).
class VulkanRenderer {
public:
    VulkanRenderer() = default;
    ~VulkanRenderer();

    VulkanRenderer(const VulkanRenderer&) = delete;
    VulkanRenderer& operator=(const VulkanRenderer&) = delete;

    VulkanInitResult Initialize(const VulkanContextConfig& config = {});
    void Shutdown();

    // Mandatory pipeline warmup before rendering / entering HIL.
    WarmupResult Warmup(const WarmupManifest& manifest = {});
    bool IsWarmedUp() const { return warmed_up_; }

    // Registers meshes & materials into the owned GpuScene (also registers into SceneRaycastBackend).
    bool RegisterMesh(const MeshAsset& asset, std::string* error_out = nullptr);
    void RegisterMaterial(MaterialHandle handle,
                          const OpticalMaterialParams& params,
                          MaterialCategory category = MaterialCategory::kBuilding);
    void SyncMaterialsFromDatabase(const MaterialDatabase& db,
                                   const std::vector<MaterialHandle>& handles,
                                   const DynamicSurfaceState& surface_state,
                                   uint32_t table_version = 1);

    // Renders a frame group of perspective and/or fisheye views for the given world snapshot.
    FrameGroupRenderResult RenderFrameGroup(const IWorldSnapshotView& snapshot,
                                            const std::vector<ViewDescriptor>& views,
                                            const SubscribedChannels& subscribed_channels,
                                            MetricsRegistry* metrics = nullptr,
                                            const MultiViewCullConfig& cull_config = {});

    // Accessors for subsystems.
    VulkanContext& Context() { return vk_; }
    const VulkanContext& Context() const { return vk_; }
    GpuScene& Scene() { return scene_; }
    const GpuScene& Scene() const { return scene_; }
    MultiViewCuller& Culler() { return culler_; }
    TemporalHistoryManager& TemporalHistory() { return temporal_history_; }
    SceneRaycastBackend& RaycastBackend() { return raycast_backend_; }
    LightingSystem& Lighting() { return lighting_; }

    // Saves an RGB24 buffer as a binary PPM (P6) image for visual inspection / verification.
    static bool SaveRgb24AsPpm(const std::string& path,
                               uint32_t width,
                               uint32_t height,
                               const std::vector<uint8_t>& rgb24,
                               std::string* error_out = nullptr);

    // IEEE-754 binary16 -> float32 decoder & octahedral normal decoder helpers.
    static float HalfToFloat(uint16_t h);
    static Vec3f DecodeOctahedralNormal(const Vec2f& oct);

private:
    struct PerspectiveTargets {
        uint32_t width = 0;
        uint32_t height = 0;
        VulkanImage hdr_color{};        // VK_FORMAT_R16G16B16A16_SFLOAT
        VulkanImage linear_depth{};     // VK_FORMAT_R32_SFLOAT
        VulkanImage normal_rough{};     // VK_FORMAT_R16G16B16A16_SFLOAT
        VulkanImage instance_mat{};     // VK_FORMAT_R32G32_UINT
        VulkanImage motion{};           // VK_FORMAT_R16G16_SFLOAT
        VulkanImage depth_stencil{};    // VK_FORMAT_D32_SFLOAT
        VkFramebuffer framebuffer = VK_NULL_HANDLE;
    };

    struct FisheyeTargets {
        uint32_t width = 0;
        uint32_t height = 0;
        VulkanImage hdr_color{};        // VK_FORMAT_R32G32B32A32_SFLOAT
        VulkanImage ray_depth{};        // VK_FORMAT_R32_SFLOAT
        VulkanImage instance_id{};      // VK_FORMAT_R32_UINT
        VulkanImage material_id{};      // VK_FORMAT_R32_UINT
    };

    bool CreatePerspectivePipeline(const std::string& spv_dir, std::string* error_out);
    bool CreateFisheyePipeline(const std::string& spv_dir, std::string* error_out);
    bool EnsurePerspectiveTargets(uint32_t width, uint32_t height, std::string* error_out);
    void DestroyPerspectiveTargets();
    bool EnsureFisheyeTargets(uint32_t width, uint32_t height, std::string* error_out);
    void DestroyFisheyeTargets();

    bool RenderPerspectiveView(const ViewDescriptor& view,
                               const DynamicSurfaceState& env_state,
                               const MultiViewCullOutput& cull,
                               const SubscribedChannels& channels,
                               RenderedViewOutput& out_view,
                               double& out_geom_gpu_ms,
                               std::string* error_out);

    bool RenderFisheyeView(const ViewDescriptor& view,
                           const DynamicSurfaceState& env_state,
                           const SubscribedChannels& channels,
                           RenderedViewOutput& out_view,
                           double& out_fisheye_gpu_ms,
                           std::string* error_out);

    void RecordMetrics(MetricsRegistry& metrics, const FrameGroupRenderResult& result) const;

    VulkanContext vk_;
    GpuScene scene_;
    MultiViewCuller culler_;
    TemporalHistoryManager temporal_history_;
    SceneRaycastBackend raycast_backend_;
    LightingSystem lighting_;

    bool warmed_up_ = false;
    uint64_t frame_counter_ = 0;
    uint64_t timeline_value_ = 0;
    VkSemaphore timeline_sem_ = VK_NULL_HANDLE;

    // Perspective MRT pipeline resources.
    VkRenderPass persp_render_pass_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout persp_desc_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout persp_pipeline_layout_ = VK_NULL_HANDLE;
    VkPipeline persp_pipeline_ = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    VkDescriptorSet persp_desc_set_ = VK_NULL_HANDLE;
    VulkanBuffer persp_ubo_buf_{};
    VulkanBuffer indirect_draw_buf_{};
    PerspectiveTargets persp_targets_{};

    // Fisheye compute pipeline resources.
    VkDescriptorSetLayout fish_desc_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout fish_pipeline_layout_ = VK_NULL_HANDLE;
    VkPipeline fish_pipeline_ = VK_NULL_HANDLE;
    VkDescriptorSet fish_desc_set_ = VK_NULL_HANDLE;
    VulkanBuffer fish_ubo_buf_{};
    VulkanBuffer fish_ray_lut_buf_{};
    FisheyeTargets fish_targets_{};
};

}  // namespace gs
