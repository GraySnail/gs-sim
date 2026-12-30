#pragma once

#include <vulkan/vulkan.h>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#ifdef __clang__
#pragma GCC diagnostic ignored "-Wnullability-completeness"
#endif
#endif
#include <vk_mem_alloc.h>
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include <array>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "engine/core/types/common_types.hpp"

namespace gs {

enum class VramCategory : uint8_t {
    kTextures = 0,
    kMeshes = 1,
    kRtAs = 2,
    kRenderTargets = 3,
    kShadows = 4,
    kLightingDenoise = 5,
    kOutputBuffers = 6,
    kOther = 7,
    kCount = 8,
};

const char* VramCategoryToString(VramCategory category);

enum class VramBudgetProfile : uint8_t {
    kRtx5070_10GB = 0,  // 10 GB operational target (12 GB card, 2 GB headroom)
    kRtx5080_14GB = 1,  // 14 GB operational target (16 GB card, 2 GB headroom)
};

struct VramCategoryStats {
    VramCategory category = VramCategory::kOther;
    uint64_t current_bytes = 0;
    uint64_t peak_bytes = 0;
    uint64_t budget_bytes = 0;
    uint64_t allocation_count = 0;
};

struct VramStats {
    VramBudgetProfile profile = VramBudgetProfile::kRtx5070_10GB;
    std::array<VramCategoryStats, static_cast<size_t>(VramCategory::kCount)> categories{};
    uint64_t total_current_bytes = 0;
    uint64_t total_peak_bytes = 0;
    uint64_t total_budget_bytes = 0;

    bool ExceedsTotalBudget() const { return total_current_bytes > total_budget_bytes; }
};

class VramBudgetTracker {
public:
    explicit VramBudgetTracker(VramBudgetProfile profile = VramBudgetProfile::kRtx5070_10GB);

    void SetProfile(VramBudgetProfile profile);
    void RecordAllocation(VramCategory category, uint64_t bytes);
    void RecordFree(VramCategory category, uint64_t bytes);
    VramStats Snapshot() const;
    void Reset();

private:
    void InitBudgetsLocked(VramBudgetProfile profile);

    mutable std::mutex mu_;
    VramBudgetProfile profile_ = VramBudgetProfile::kRtx5070_10GB;
    std::array<VramCategoryStats, static_cast<size_t>(VramCategory::kCount)> categories_{};
    uint64_t total_current_bytes_ = 0;
    uint64_t total_peak_bytes_ = 0;
    uint64_t total_budget_bytes_ = 0;
};

struct VulkanCapabilities {
    uint32_t api_version = 0;
    uint32_t driver_version = 0;
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    VkPhysicalDeviceType device_type = VK_PHYSICAL_DEVICE_TYPE_OTHER;
    bool is_discrete_gpu = false;
    bool is_software_cpu = false;

    std::string device_name;
    std::string driver_name;
    std::string driver_info;
    std::array<uint8_t, VK_UUID_SIZE> pipeline_cache_uuid{};
    std::array<uint8_t, VK_UUID_SIZE> device_uuid{};

    bool timeline_semaphore = false;
    bool multiview = false;
    bool buffer_device_address = false;
    bool descriptor_indexing = false;
    bool deferred_host_operations = false;
    bool acceleration_structure = false;
    bool ray_query = false;
    bool ray_tracing_pipeline = false;
    bool external_memory_fd = false;
    bool external_semaphore_fd = false;
    bool timestamp_queries = false;
    float timestamp_period_ns = 0.0f;

    uint32_t max_color_attachments = 0;
    uint32_t max_compute_workgroup_invocations = 0;
    uint32_t max_multiview_view_count = 0;
    uint32_t max_per_stage_sampled_images = 0;
    uint32_t min_as_scratch_offset_alignment = 256;
    uint64_t min_uniform_buffer_offset_alignment = 256;
    uint64_t min_storage_buffer_offset_alignment = 256;
    std::vector<std::string> supported_device_extensions;

    bool HasHardwareRayTracing() const {
        return acceleration_structure && (ray_query || ray_tracing_pipeline);
    }

    std::string ApiVersionString() const;
    std::string DeviceUuidString() const;
};

// Dynamically loaded Vulkan 1.3 RT & External FD extension function pointers.
struct VulkanExtFunctions {
    PFN_vkCreateAccelerationStructureKHR vkCreateAccelerationStructureKHR = nullptr;
    PFN_vkDestroyAccelerationStructureKHR vkDestroyAccelerationStructureKHR = nullptr;
    PFN_vkGetAccelerationStructureBuildSizesKHR vkGetAccelerationStructureBuildSizesKHR = nullptr;
    PFN_vkCmdBuildAccelerationStructuresKHR vkCmdBuildAccelerationStructuresKHR = nullptr;
    PFN_vkGetAccelerationStructureDeviceAddressKHR vkGetAccelerationStructureDeviceAddressKHR = nullptr;
    PFN_vkCmdWriteAccelerationStructuresPropertiesKHR vkCmdWriteAccelerationStructuresPropertiesKHR = nullptr;
    PFN_vkCmdCopyAccelerationStructureKHR vkCmdCopyAccelerationStructureKHR = nullptr;
    PFN_vkGetBufferDeviceAddress vkGetBufferDeviceAddress = nullptr;
    PFN_vkGetMemoryFdKHR vkGetMemoryFdKHR = nullptr;
    PFN_vkGetSemaphoreFdKHR vkGetSemaphoreFdKHR = nullptr;
};

struct VulkanContextConfig {
    std::string app_name = "gs-sim";
    bool enable_validation = false;
    bool prefer_discrete_gpu = true;

    // Optional explicit GPU selection:
    // - gpu_uuid: 32-hex-char device UUID (hyphens optional); takes precedence when non-empty.
    // - gpu_index: physical device index from vkEnumeratePhysicalDevices (-1 = auto score).
    int gpu_index = -1;
    std::string gpu_uuid;

    // Strict hardware capability gates: if required and absent, Initialize() MUST fail
    // with SimErrorCode::kHardwareCapabilityMissing (never silently downgrade).
    bool require_timeline_semaphore = false;
    bool require_multiview = false;
    bool require_hardware_rt = false;
    bool require_external_memory_fd = false;
    bool require_external_semaphore_fd = false;

    std::string pipeline_cache_path;
    VramBudgetProfile vram_profile = VramBudgetProfile::kRtx5070_10GB;
    uint32_t max_timestamp_queries = 256;
};

struct VulkanInitResult {
    bool ok = false;
    SimErrorCode error_code = SimErrorCode::kOk;
    std::vector<std::string> missing_capabilities;
    std::string message;
};

struct VmaStats {
    bool allocator_active = false;
    uint32_t block_count = 0;
    uint32_t allocation_count = 0;
    uint64_t block_bytes = 0;
    uint64_t allocation_bytes = 0;
    uint64_t total_budget_bytes = 0;
    uint64_t total_usage_bytes = 0;
};

struct VulkanBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    VramCategory category = VramCategory::kOther;
    void* mapped = nullptr;

    bool IsValid() const {
        return buffer != VK_NULL_HANDLE &&
               (allocation != VK_NULL_HANDLE || memory != VK_NULL_HANDLE);
    }
};

struct VulkanImage {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mip_levels = 1;
    VkDeviceSize allocated_bytes = 0;
    VramCategory category = VramCategory::kRenderTargets;

    bool IsValid() const {
        return image != VK_NULL_HANDLE &&
               (allocation != VK_NULL_HANDLE || memory != VK_NULL_HANDLE);
    }
};

// Serialized header prepended to VkPipelineCache blobs on disk for strict compatibility validation.
struct PipelineCacheFileHeader {
    uint32_t magic = 0x43505347u;  // 'GSPC'
    uint32_t format_version = 1;
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    uint32_t driver_version = 0;
    uint8_t pipeline_cache_uuid[VK_UUID_SIZE]{};
    uint64_t payload_bytes = 0;
};

// Linux Headless Vulkan 1.3 RHI Context (zero X11/Wayland/GLFW/swapchain dependency).
class VulkanContext {
public:
    VulkanContext() = default;
    ~VulkanContext();

    VulkanContext(const VulkanContext&) = delete;
    VulkanContext& operator=(const VulkanContext&) = delete;

    VulkanInitResult Initialize(const VulkanContextConfig& config = {});
    void Shutdown();

    bool IsInitialized() const { return initialized_; }
    const VulkanCapabilities& Capabilities() const { return capabilities_; }
    const VulkanExtFunctions& ExtFunctions() const { return ext_funcs_; }
    bool IsRayQueryEnabled() const { return ray_query_enabled_; }
    bool IsAccelerationStructureEnabled() const { return acceleration_structure_enabled_; }
    bool IsExternalMemoryFdEnabled() const { return external_memory_fd_enabled_; }
    bool IsExternalSemaphoreFdEnabled() const { return external_semaphore_fd_enabled_; }
    bool IsMultiviewEnabled() const { return multiview_enabled_; }

    VkInstance Instance() const { return instance_; }
    VkPhysicalDevice PhysicalDevice() const { return physical_device_; }
    VkDevice Device() const { return device_; }
    VmaAllocator Allocator() const { return vma_allocator_; }
    VmaStats QueryVmaStats() const;
    VkQueue GraphicsQueue() const { return graphics_queue_; }
    uint32_t GraphicsQueueFamily() const { return graphics_queue_family_; }
    VkQueue ComputeQueue() const { return compute_queue_; }
    uint32_t ComputeQueueFamily() const { return compute_queue_family_; }
    VkQueue AsyncComputeQueue() const { return async_compute_queue_; }
    uint32_t AsyncComputeQueueFamily() const { return async_compute_queue_family_; }
    bool HasDedicatedAsyncComputeQueue() const {
        return async_compute_queue_family_ != UINT32_MAX &&
               async_compute_queue_family_ != graphics_queue_family_;
    }
    VkQueue TransferQueue() const { return transfer_queue_; }
    uint32_t TransferQueueFamily() const { return transfer_queue_family_; }
    bool HasDedicatedTransferQueue() const {
        return transfer_queue_family_ != UINT32_MAX &&
               transfer_queue_family_ != graphics_queue_family_ &&
               transfer_queue_family_ != compute_queue_family_;
    }
    VkCommandPool CommandPool() const { return command_pool_; }
    VkPipelineCache PipelineCache() const { return pipeline_cache_; }
    VkQueryPool TimestampQueryPool() const { return timestamp_query_pool_; }
    uint32_t TimestampQueryCapacity() const { return timestamp_query_capacity_; }

    bool PipelineCacheLoadedFromDisk() const { return pipeline_cache_loaded_; }
    bool PipelineCacheWasInvalidated() const { return pipeline_cache_invalidated_; }

    bool SavePipelineCache(const std::string& path, std::string* error_out = nullptr) const;
    static bool ValidatePipelineCacheHeader(const PipelineCacheFileHeader& hdr,
                                            const VulkanCapabilities& caps,
                                            uint64_t actual_payload_bytes);

    // Timeline semaphore helpers (requires Vulkan 1.2+ timelineSemaphore feature).
    VkSemaphore CreateTimelineSemaphore(uint64_t initial_value = 0) const;
    bool WaitTimelineSemaphore(VkSemaphore sem, uint64_t value, uint64_t timeout_ns = UINT64_MAX) const;
    bool SignalTimelineSemaphore(VkSemaphore sem, uint64_t value) const;
    uint64_t GetTimelineSemaphoreValue(VkSemaphore sem) const;

    // Buffer device address helper (requires VK_KHR_buffer_device_address / Vulkan 1.2 core).
    VkDeviceAddress GetBufferDeviceAddress(VkBuffer buffer) const;

    // Memory, buffer, and image helpers with VMA + per-category VRAM budget tracking.
    std::optional<uint32_t> FindMemoryType(uint32_t type_filter,
                                           VkMemoryPropertyFlags properties) const;
    bool CreateBuffer(VkDeviceSize size,
                      VkBufferUsageFlags usage,
                      VkMemoryPropertyFlags mem_props,
                      VramCategory category,
                      VulkanBuffer& out_buf,
                      std::string* error_out = nullptr);
    void DestroyBuffer(VulkanBuffer& buf);
    void InvalidateBuffer(const VulkanBuffer& buf) const;

    bool CreateImage2D(uint32_t width,
                       uint32_t height,
                       VkFormat format,
                       VkImageUsageFlags usage,
                       VkMemoryPropertyFlags mem_props,
                       VkImageAspectFlags view_aspect,
                       VramCategory category,
                       VulkanImage& out_img,
                       std::string* error_out = nullptr);
    bool CreateImage2DMipped(uint32_t width,
                             uint32_t height,
                             uint32_t mip_levels,
                             VkFormat format,
                             VkImageUsageFlags usage,
                             VkMemoryPropertyFlags mem_props,
                             VkImageAspectFlags view_aspect,
                             VramCategory category,
                             VulkanImage& out_img,
                             std::string* error_out = nullptr);
    bool CreateImage2DArray(uint32_t width,
                            uint32_t height,
                            uint32_t array_layers,
                            VkFormat format,
                            VkImageUsageFlags usage,
                            VkMemoryPropertyFlags mem_props,
                            VkImageAspectFlags view_aspect,
                            VramCategory category,
                            VulkanImage& out_img,
                            std::string* error_out = nullptr);
    void DestroyImage(VulkanImage& img);

    VkCommandBuffer BeginSingleTimeCommands() const;
    bool EndSingleTimeCommands(VkCommandBuffer cmd,
                               VkSemaphore signal_timeline_sem = VK_NULL_HANDLE,
                               uint64_t signal_value = 0) const;

    // Reusable command buffer & fence helpers for zero-allocation batched GPU submissions.
    VkCommandBuffer AllocateCommandBuffer() const;
    void FreeCommandBuffer(VkCommandBuffer& cmd) const;
    bool BeginCommandBuffer(VkCommandBuffer cmd, bool one_time = true) const;
    VkFence CreateFence(bool signaled = false) const;
    void DestroyFence(VkFence& fence) const;
    bool SubmitCommandBuffer(VkCommandBuffer cmd,
                             VkFence fence,
                             VkSemaphore signal_timeline_sem = VK_NULL_HANDLE,
                             uint64_t signal_value = 0) const;
    bool WaitForFence(VkFence fence, uint64_t timeout_ns = UINT64_MAX) const;
    bool SubmitAndWaitFence(VkCommandBuffer cmd,
                            VkFence fence,
                            VkSemaphore signal_timeline_sem = VK_NULL_HANDLE,
                            uint64_t signal_value = 0) const;

    VkShaderModule LoadShaderModule(const std::string& spv_path,
                                    std::string* error_out = nullptr) const;
    VkShaderModule CreateShaderModule(const std::vector<uint32_t>& spirv,
                                      std::string* error_out = nullptr) const;

    // Reads GPU timestamp query results converted to nanoseconds via timestampPeriod.
    bool ReadTimestampsNs(uint32_t first_query,
                          uint32_t count,
                          std::vector<double>& out_ns) const;

    const VramBudgetTracker& VramTracker() const { return vram_tracker_; }
    VramBudgetTracker& VramTracker() { return vram_tracker_; }

private:
    static VulkanCapabilities ProbePhysicalDevice(VkPhysicalDevice phys);
    static int ScorePhysicalDevice(const VulkanCapabilities& caps, bool prefer_discrete);
    void LoadOrCreatePipelineCache(const std::string& path);
    void LoadExtensionFunctions();

    bool initialized_ = false;
    VulkanContextConfig config_{};
    VulkanCapabilities capabilities_{};
    VulkanExtFunctions ext_funcs_{};
    VramBudgetTracker vram_tracker_{};

    bool acceleration_structure_enabled_ = false;
    bool ray_query_enabled_ = false;
    bool external_memory_fd_enabled_ = false;
    bool external_semaphore_fd_enabled_ = false;
    bool multiview_enabled_ = false;

    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VmaAllocator vma_allocator_ = VK_NULL_HANDLE;
    VkQueue graphics_queue_ = VK_NULL_HANDLE;
    VkQueue compute_queue_ = VK_NULL_HANDLE;
    VkQueue async_compute_queue_ = VK_NULL_HANDLE;
    VkQueue transfer_queue_ = VK_NULL_HANDLE;
    uint32_t graphics_queue_family_ = UINT32_MAX;
    uint32_t compute_queue_family_ = UINT32_MAX;
    uint32_t async_compute_queue_family_ = UINT32_MAX;
    uint32_t transfer_queue_family_ = UINT32_MAX;

    VkCommandPool command_pool_ = VK_NULL_HANDLE;
    VkPipelineCache pipeline_cache_ = VK_NULL_HANDLE;
    bool pipeline_cache_loaded_ = false;
    bool pipeline_cache_invalidated_ = false;

    VkQueryPool timestamp_query_pool_ = VK_NULL_HANDLE;
    uint32_t timestamp_query_capacity_ = 0;
};

}  // namespace gs
