#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wtype-limits"
#ifdef __clang__
#pragma GCC diagnostic ignored "-Wnullability-completeness"
#endif
#endif
#define VMA_IMPLEMENTATION
#include "engine/rhi/vulkan/vulkan_context.hpp"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <unordered_set>

namespace gs {

namespace {

constexpr uint64_t kMiB = 1024ULL * 1024ULL;
constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;

bool HasExtension(const std::vector<VkExtensionProperties>& exts, const char* name) {
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, name) == 0) {
            return true;
        }
    }
    return false;
}

}  // namespace

const char* VramCategoryToString(VramCategory category) {
    switch (category) {
        case VramCategory::kTextures: return "textures";
        case VramCategory::kMeshes: return "meshes";
        case VramCategory::kRtAs: return "rt_as";
        case VramCategory::kRenderTargets: return "render_targets";
        case VramCategory::kShadows: return "shadows";
        case VramCategory::kLightingDenoise: return "lighting_denoise";
        case VramCategory::kOutputBuffers: return "output_buffers";
        case VramCategory::kOther: return "other";
        case VramCategory::kCount: return "count";
    }
    return "unknown";
}

VramBudgetTracker::VramBudgetTracker(VramBudgetProfile profile) {
    InitBudgetsLocked(profile);
}

void VramBudgetTracker::SetProfile(VramBudgetProfile profile) {
    std::lock_guard<std::mutex> lock(mu_);
    InitBudgetsLocked(profile);
}

void VramBudgetTracker::InitBudgetsLocked(VramBudgetProfile profile) {
    profile_ = profile;
    for (size_t i = 0; i < static_cast<size_t>(VramCategory::kCount); ++i) {
        categories_[i].category = static_cast<VramCategory>(i);
    }

    if (profile == VramBudgetProfile::kRtx5070_10GB) {
        // Consistent binary MiB/GiB operational target: sum == 10240 MiB == 10 GiB exactly.
        // Trimmed kTextures (4.0 -> 3.5 GiB via 4:1 BC5/BC7) to expand kLightingDenoise (~1.2 GiB)
        // for compact 11-camera SVGF history + World-Space SHaRC + 3-tier DDGI.
        categories_[static_cast<size_t>(VramCategory::kTextures)].budget_bytes = 3584ULL * kMiB;
        categories_[static_cast<size_t>(VramCategory::kMeshes)].budget_bytes = 1024ULL * kMiB;
        categories_[static_cast<size_t>(VramCategory::kRtAs)].budget_bytes = 1536ULL * kMiB;
        categories_[static_cast<size_t>(VramCategory::kRenderTargets)].budget_bytes = 1228ULL * kMiB;
        categories_[static_cast<size_t>(VramCategory::kShadows)].budget_bytes = 614ULL * kMiB;
        categories_[static_cast<size_t>(VramCategory::kLightingDenoise)].budget_bytes = 1228ULL * kMiB;
        categories_[static_cast<size_t>(VramCategory::kOutputBuffers)].budget_bytes = 512ULL * kMiB;
        categories_[static_cast<size_t>(VramCategory::kOther)].budget_bytes = 514ULL * kMiB;
        total_budget_bytes_ = 10ULL * kGiB;
    } else {
        // Consistent binary MiB/GiB operational target: sum == 14336 MiB == 14 GiB exactly.
        categories_[static_cast<size_t>(VramCategory::kTextures)].budget_bytes = 5120ULL * kMiB;
        categories_[static_cast<size_t>(VramCategory::kMeshes)].budget_bytes = 1536ULL * kMiB;
        categories_[static_cast<size_t>(VramCategory::kRtAs)].budget_bytes = 2048ULL * kMiB;
        categories_[static_cast<size_t>(VramCategory::kRenderTargets)].budget_bytes = 1638ULL * kMiB;
        categories_[static_cast<size_t>(VramCategory::kShadows)].budget_bytes = 819ULL * kMiB;
        categories_[static_cast<size_t>(VramCategory::kLightingDenoise)].budget_bytes = 1536ULL * kMiB;
        categories_[static_cast<size_t>(VramCategory::kOutputBuffers)].budget_bytes = 819ULL * kMiB;
        categories_[static_cast<size_t>(VramCategory::kOther)].budget_bytes = 820ULL * kMiB;
        total_budget_bytes_ = 14ULL * kGiB;
    }
}

void VramBudgetTracker::RecordAllocation(VramCategory category, uint64_t bytes) {
    std::lock_guard<std::mutex> lock(mu_);
    size_t idx = static_cast<size_t>(category);
    if (idx >= categories_.size()) idx = static_cast<size_t>(VramCategory::kOther);
    const uint64_t prev_cat = categories_[idx].current_bytes;
    const uint64_t prev_tot = total_current_bytes_;

    categories_[idx].current_bytes += bytes;
    categories_[idx].peak_bytes = std::max(categories_[idx].peak_bytes, categories_[idx].current_bytes);
    categories_[idx].allocation_count++;
    total_current_bytes_ += bytes;
    total_peak_bytes_ = std::max(total_peak_bytes_, total_current_bytes_);

    // Soft (85%) and hard (100%) watermark logging on threshold crossing (avoids per-alloc spam).
    const uint64_t cat_budget = categories_[idx].budget_bytes;
    if (cat_budget > 0) {
        const uint64_t cat_soft = (cat_budget * 85ULL) / 100ULL;
        if (prev_cat <= cat_budget && categories_[idx].current_bytes > cat_budget) {
            std::fprintf(stderr, "[gs-sim][VRAM HARD WATERMARK] category=%s exceeded budget: %.1f / %.1f MiB\n",
                         VramCategoryToString(categories_[idx].category),
                         static_cast<double>(categories_[idx].current_bytes) / static_cast<double>(kMiB),
                         static_cast<double>(cat_budget) / static_cast<double>(kMiB));
        } else if (prev_cat <= cat_soft && categories_[idx].current_bytes > cat_soft) {
            std::fprintf(stderr, "[gs-sim][VRAM SOFT WATERMARK] category=%s reached >85%% budget: %.1f / %.1f MiB\n",
                         VramCategoryToString(categories_[idx].category),
                         static_cast<double>(categories_[idx].current_bytes) / static_cast<double>(kMiB),
                         static_cast<double>(cat_budget) / static_cast<double>(kMiB));
        }
    }
    if (total_budget_bytes_ > 0) {
        const uint64_t tot_soft = (total_budget_bytes_ * 85ULL) / 100ULL;
        if (prev_tot <= total_budget_bytes_ && total_current_bytes_ > total_budget_bytes_) {
            std::fprintf(stderr, "[gs-sim][VRAM HARD WATERMARK] total exceeded budget: %.1f / %.1f MiB\n",
                         static_cast<double>(total_current_bytes_) / static_cast<double>(kMiB),
                         static_cast<double>(total_budget_bytes_) / static_cast<double>(kMiB));
        } else if (prev_tot <= tot_soft && total_current_bytes_ > tot_soft) {
            std::fprintf(stderr, "[gs-sim][VRAM SOFT WATERMARK] total reached >85%% budget: %.1f / %.1f MiB\n",
                         static_cast<double>(total_current_bytes_) / static_cast<double>(kMiB),
                         static_cast<double>(total_budget_bytes_) / static_cast<double>(kMiB));
        }
    }
}

void VramBudgetTracker::RecordFree(VramCategory category, uint64_t bytes) {
    std::lock_guard<std::mutex> lock(mu_);
    size_t idx = static_cast<size_t>(category);
    if (idx >= categories_.size()) idx = static_cast<size_t>(VramCategory::kOther);
    categories_[idx].current_bytes =
        (bytes >= categories_[idx].current_bytes) ? 0 : (categories_[idx].current_bytes - bytes);
    total_current_bytes_ =
        (bytes >= total_current_bytes_) ? 0 : (total_current_bytes_ - bytes);
}

VramStats VramBudgetTracker::Snapshot() const {
    std::lock_guard<std::mutex> lock(mu_);
    VramStats s;
    s.profile = profile_;
    s.categories = categories_;
    s.total_current_bytes = total_current_bytes_;
    s.total_peak_bytes = total_peak_bytes_;
    s.total_budget_bytes = total_budget_bytes_;
    return s;
}

void VramBudgetTracker::Reset() {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto& c : categories_) {
        c.current_bytes = 0;
        c.peak_bytes = 0;
        c.allocation_count = 0;
    }
    total_current_bytes_ = 0;
    total_peak_bytes_ = 0;
}

std::string VulkanCapabilities::ApiVersionString() const {
    std::ostringstream oss;
    oss << VK_API_VERSION_MAJOR(api_version) << "."
        << VK_API_VERSION_MINOR(api_version) << "."
        << VK_API_VERSION_PATCH(api_version);
    return oss.str();
}

std::string VulkanCapabilities::DeviceUuidString() const {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(VK_UUID_SIZE * 2u);
    for (uint8_t b : device_uuid) {
        out.push_back(kHex[(b >> 4u) & 0xFu]);
        out.push_back(kHex[b & 0xFu]);
    }
    return out;
}

VulkanContext::~VulkanContext() {
    Shutdown();
}

VulkanCapabilities VulkanContext::ProbePhysicalDevice(VkPhysicalDevice phys) {
    VulkanCapabilities caps{};

    VkPhysicalDeviceIDProperties id_props{};
    id_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;

    VkPhysicalDeviceDriverProperties driver_props{};
    driver_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    driver_props.pNext = &id_props;

    VkPhysicalDeviceMultiviewProperties mv_props{};
    mv_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_PROPERTIES;
    mv_props.pNext = &driver_props;

    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &mv_props;
    vkGetPhysicalDeviceProperties2(phys, &props2);

    const auto& p = props2.properties;
    caps.api_version = p.apiVersion;
    caps.driver_version = p.driverVersion;
    caps.vendor_id = p.vendorID;
    caps.device_id = p.deviceID;
    caps.device_type = p.deviceType;
    caps.is_discrete_gpu = (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU);
    caps.is_software_cpu = (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU);
    caps.device_name = p.deviceName;
    caps.driver_name = driver_props.driverName;
    caps.driver_info = driver_props.driverInfo;
    std::memcpy(caps.pipeline_cache_uuid.data(), p.pipelineCacheUUID, VK_UUID_SIZE);
    std::memcpy(caps.device_uuid.data(), id_props.deviceUUID, VK_UUID_SIZE);

    caps.timestamp_period_ns = p.limits.timestampPeriod;
    caps.max_color_attachments = p.limits.maxColorAttachments;
    caps.max_compute_workgroup_invocations = p.limits.maxComputeWorkGroupInvocations;
    caps.max_multiview_view_count = mv_props.maxMultiviewViewCount;
    caps.max_per_stage_sampled_images = p.limits.maxPerStageDescriptorSampledImages;
    if (p.limits.minUniformBufferOffsetAlignment > 0) {
        caps.min_uniform_buffer_offset_alignment =
            static_cast<uint64_t>(p.limits.minUniformBufferOffsetAlignment);
    }
    if (p.limits.minStorageBufferOffsetAlignment > 0) {
        caps.min_storage_buffer_offset_alignment =
            static_cast<uint64_t>(p.limits.minStorageBufferOffsetAlignment);
    }

    // Query queue families for timestamp query support.
    uint32_t qcount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qcount, nullptr);
    std::vector<VkQueueFamilyProperties> qprops(qcount);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qcount, qprops.data());
    for (const auto& q : qprops) {
        if ((q.queueFlags & VK_QUEUE_GRAPHICS_BIT) && q.timestampValidBits > 0 &&
            caps.timestamp_period_ns > 0.0f) {
            caps.timestamp_queries = true;
            break;
        }
    }

    // Query Vulkan 1.2 / Multiview features.
    VkPhysicalDeviceVulkan12Features vk12_features{};
    vk12_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;

    VkPhysicalDeviceMultiviewFeatures mv_features{};
    mv_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES;
    mv_features.pNext = &vk12_features;

    VkPhysicalDeviceFeatures2 features2{};
    features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    features2.pNext = &mv_features;
    vkGetPhysicalDeviceFeatures2(phys, &features2);

    caps.timeline_semaphore = (vk12_features.timelineSemaphore == VK_TRUE);
    caps.buffer_device_address = (vk12_features.bufferDeviceAddress == VK_TRUE);
    caps.descriptor_indexing =
        (vk12_features.shaderSampledImageArrayNonUniformIndexing == VK_TRUE &&
         vk12_features.descriptorBindingPartiallyBound == VK_TRUE);
    caps.multiview = (mv_features.multiview == VK_TRUE);

    // Enumerate device extensions.
    uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_count, nullptr);
    std::vector<VkExtensionProperties> exts(ext_count);
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_count, exts.data());

    caps.supported_device_extensions.reserve(ext_count);
    for (const auto& e : exts) {
        caps.supported_device_extensions.emplace_back(e.extensionName);
    }

    caps.deferred_host_operations = HasExtension(exts, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
    bool has_as_ext = HasExtension(exts, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
    bool has_rq_ext = HasExtension(exts, VK_KHR_RAY_QUERY_EXTENSION_NAME);
    caps.ray_tracing_pipeline = HasExtension(exts, VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
    caps.external_memory_fd = HasExtension(exts, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
    caps.external_semaphore_fd = HasExtension(exts, VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME);

    if (has_as_ext) {
        VkPhysicalDeviceAccelerationStructureFeaturesKHR as_feat{};
        as_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
        VkPhysicalDeviceRayQueryFeaturesKHR rq_feat{};
        rq_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;

        VkPhysicalDeviceFeatures2 rt_f2{};
        rt_f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        rt_f2.pNext = &as_feat;
        if (has_rq_ext) {
            as_feat.pNext = &rq_feat;
        }
        vkGetPhysicalDeviceFeatures2(phys, &rt_f2);

        caps.acceleration_structure = (as_feat.accelerationStructure == VK_TRUE);
        caps.ray_query = has_rq_ext && (rq_feat.rayQuery == VK_TRUE);

        VkPhysicalDeviceAccelerationStructurePropertiesKHR as_props{};
        as_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR;
        VkPhysicalDeviceProperties2 rt_p2{};
        rt_p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        rt_p2.pNext = &as_props;
        vkGetPhysicalDeviceProperties2(phys, &rt_p2);
        if (as_props.minAccelerationStructureScratchOffsetAlignment > 0) {
            caps.min_as_scratch_offset_alignment =
                as_props.minAccelerationStructureScratchOffsetAlignment;
        }
    }

    return caps;
}

int VulkanContext::ScorePhysicalDevice(const VulkanCapabilities& caps, bool prefer_discrete) {
    int score = 0;
    if (prefer_discrete) {
        switch (caps.device_type) {
            case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: score += 10000; break;
            case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: score += 5000; break;
            case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: score += 2000; break;
            case VK_PHYSICAL_DEVICE_TYPE_CPU: score += 1000; break;
            default: score += 100; break;
        }
    } else {
        score += 1000;
    }
    if (caps.timeline_semaphore) score += 200;
    if (caps.multiview) score += 100;
    if (caps.HasHardwareRayTracing()) score += 500;
    if (caps.api_version >= VK_API_VERSION_1_3) score += 300;
    return score;
}

bool VulkanContext::ValidatePipelineCacheHeader(const PipelineCacheFileHeader& hdr,
                                                const VulkanCapabilities& caps,
                                                uint64_t actual_payload_bytes) {
    if (hdr.magic != 0x43505347u) return false;
    if (hdr.format_version != 1u) return false;
    if (hdr.vendor_id != caps.vendor_id) return false;
    if (hdr.device_id != caps.device_id) return false;
    if (hdr.driver_version != caps.driver_version) return false;
    if (std::memcmp(hdr.pipeline_cache_uuid, caps.pipeline_cache_uuid.data(), VK_UUID_SIZE) != 0) {
        return false;
    }
    if (hdr.payload_bytes != actual_payload_bytes) return false;
    return true;
}

void VulkanContext::LoadOrCreatePipelineCache(const std::string& path) {
    pipeline_cache_loaded_ = false;
    pipeline_cache_invalidated_ = false;

    std::vector<uint8_t> initial_data;
    if (!path.empty()) {
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (ifs.is_open()) {
            std::streamsize total_size = ifs.tellg();
            ifs.seekg(0, std::ios::beg);
            if (total_size >= static_cast<std::streamsize>(sizeof(PipelineCacheFileHeader))) {
                PipelineCacheFileHeader hdr{};
                ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
                uint64_t payload_size =
                    static_cast<uint64_t>(total_size) - sizeof(PipelineCacheFileHeader);
                if (ifs.good() && ValidatePipelineCacheHeader(hdr, capabilities_, payload_size)) {
                    initial_data.resize(static_cast<size_t>(payload_size));
                    if (payload_size > 0) {
                        ifs.read(reinterpret_cast<char*>(initial_data.data()),
                                 static_cast<std::streamsize>(payload_size));
                    }
                    if (ifs.good() || payload_size == 0) {
                        pipeline_cache_loaded_ = true;
                    } else {
                        initial_data.clear();
                        pipeline_cache_invalidated_ = true;
                    }
                } else {
                    // Corrupt or mismatched device/driver/UUID cache: discard and rebuild.
                    pipeline_cache_invalidated_ = true;
                }
            } else {
                pipeline_cache_invalidated_ = true;
            }
        }
    }

    VkPipelineCacheCreateInfo cache_ci{};
    cache_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    cache_ci.initialDataSize = initial_data.size();
    cache_ci.pInitialData = initial_data.empty() ? nullptr : initial_data.data();

    if (vkCreatePipelineCache(device_, &cache_ci, nullptr, &pipeline_cache_) != VK_SUCCESS) {
        // Fallback: create empty cache if driver rejected initial blob.
        pipeline_cache_loaded_ = false;
        pipeline_cache_invalidated_ = true;
        cache_ci.initialDataSize = 0;
        cache_ci.pInitialData = nullptr;
        vkCreatePipelineCache(device_, &cache_ci, nullptr, &pipeline_cache_);
    }
}

bool VulkanContext::SavePipelineCache(const std::string& path, std::string* error_out) const {
    if (!initialized_ || pipeline_cache_ == VK_NULL_HANDLE) {
        if (error_out) *error_out = "VulkanContext or pipeline cache is not initialized";
        return false;
    }
    size_t data_size = 0;
    if (vkGetPipelineCacheData(device_, pipeline_cache_, &data_size, nullptr) != VK_SUCCESS) {
        if (error_out) *error_out = "vkGetPipelineCacheData size query failed";
        return false;
    }
    std::vector<uint8_t> data(data_size);
    if (data_size > 0) {
        if (vkGetPipelineCacheData(device_, pipeline_cache_, &data_size, data.data()) != VK_SUCCESS) {
            if (error_out) *error_out = "vkGetPipelineCacheData read failed";
            return false;
        }
        data.resize(data_size);
    }

    PipelineCacheFileHeader hdr{};
    hdr.vendor_id = capabilities_.vendor_id;
    hdr.device_id = capabilities_.device_id;
    hdr.driver_version = capabilities_.driver_version;
    std::memcpy(hdr.pipeline_cache_uuid, capabilities_.pipeline_cache_uuid.data(), VK_UUID_SIZE);
    hdr.payload_bytes = static_cast<uint64_t>(data.size());

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        if (error_out) *error_out = "Failed to open pipeline cache file for writing: " + path;
        return false;
    }
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    if (!data.empty()) {
        ofs.write(reinterpret_cast<const char*>(data.data()),
                  static_cast<std::streamsize>(data.size()));
    }
    if (!ofs.good()) {
        if (error_out) *error_out = "Failed writing pipeline cache file: " + path;
        return false;
    }
    return true;
}

VulkanInitResult VulkanContext::Initialize(const VulkanContextConfig& config) {
    Shutdown();
    config_ = config;
    vram_tracker_.SetProfile(config.vram_profile);
    vram_tracker_.Reset();

    // 1. Create headless VkInstance (ZERO surface/window extensions required).
    uint32_t loader_version = VK_API_VERSION_1_0;
    if (vkEnumerateInstanceVersion != nullptr) {
        vkEnumerateInstanceVersion(&loader_version);
    }
    uint32_t target_api = (loader_version >= VK_API_VERSION_1_3) ? VK_API_VERSION_1_3
                                                                 : loader_version;

    VkApplicationInfo app_info{};
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = config.app_name.c_str();
    app_info.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    app_info.pEngineName = "gs-sim";
    app_info.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    app_info.apiVersion = target_api;

    std::vector<const char*> layers;
    if (config.enable_validation) {
        uint32_t layer_count = 0;
        vkEnumerateInstanceLayerProperties(&layer_count, nullptr);
        std::vector<VkLayerProperties> avail(layer_count);
        vkEnumerateInstanceLayerProperties(&layer_count, avail.data());
        for (const auto& l : avail) {
            if (std::strcmp(l.layerName, "VK_LAYER_KHRONOS_validation") == 0) {
                layers.push_back("VK_LAYER_KHRONOS_validation");
                break;
            }
        }
    }

    VkInstanceCreateInfo inst_ci{};
    inst_ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    inst_ci.pApplicationInfo = &app_info;
    inst_ci.enabledLayerCount = static_cast<uint32_t>(layers.size());
    inst_ci.ppEnabledLayerNames = layers.empty() ? nullptr : layers.data();
    inst_ci.enabledExtensionCount = 0;
    inst_ci.ppEnabledExtensionNames = nullptr;

    VkResult res = vkCreateInstance(&inst_ci, nullptr, &instance_);
    if (res != VK_SUCCESS) {
        return {false, SimErrorCode::kHardwareCapabilityMissing, {"vkCreateInstance"},
                "Failed to create headless Vulkan instance (VkResult=" + std::to_string(res) + ")"};
    }

    // 2. Enumerate & select physical device (explicit gpu_uuid / gpu_index, else auto-score).
    uint32_t dev_count = 0;
    res = vkEnumeratePhysicalDevices(instance_, &dev_count, nullptr);
    if (res != VK_SUCCESS || dev_count == 0) {
        Shutdown();
        return {false, SimErrorCode::kHardwareCapabilityMissing, {"physical_device"},
                "No Vulkan physical device found"};
    }

    std::vector<VkPhysicalDevice> phys_devs(dev_count);
    vkEnumeratePhysicalDevices(instance_, &dev_count, phys_devs.data());

    auto normalize_uuid = [](const std::string& raw) -> std::string {
        std::string out;
        out.reserve(raw.size());
        for (unsigned char c : raw) {
            if (c == '-' || c == ' ' || c == '{' || c == '}') continue;
            if (c >= 'A' && c <= 'F') {
                out.push_back(static_cast<char>(c - 'A' + 'a'));
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
        return out;
    };

    VkPhysicalDevice best_phys = VK_NULL_HANDLE;
    VulkanCapabilities best_caps{};

    if (!config.gpu_uuid.empty()) {
        const std::string want_uuid = normalize_uuid(config.gpu_uuid);
        for (VkPhysicalDevice pd : phys_devs) {
            VulkanCapabilities c = ProbePhysicalDevice(pd);
            if (c.DeviceUuidString() == want_uuid) {
                best_phys = pd;
                best_caps = std::move(c);
                break;
            }
        }
        if (best_phys == VK_NULL_HANDLE) {
            Shutdown();
            return {false, SimErrorCode::kHardwareCapabilityMissing, {"gpu_uuid"},
                    "No Vulkan physical device matched requested gpu_uuid='" + config.gpu_uuid + "'"};
        }
    } else if (config.gpu_index >= 0) {
        if (static_cast<uint32_t>(config.gpu_index) >= dev_count) {
            Shutdown();
            return {false, SimErrorCode::kHardwareCapabilityMissing, {"gpu_index"},
                    "Requested gpu_index=" + std::to_string(config.gpu_index) +
                    " out of range (available=" + std::to_string(dev_count) + ")"};
        }
        best_phys = phys_devs[static_cast<size_t>(config.gpu_index)];
        best_caps = ProbePhysicalDevice(best_phys);
    } else {
        int best_score = -1;
        for (VkPhysicalDevice pd : phys_devs) {
            VulkanCapabilities c = ProbePhysicalDevice(pd);
            int score = ScorePhysicalDevice(c, config.prefer_discrete_gpu);
            if (score > best_score) {
                best_score = score;
                best_phys = pd;
                best_caps = std::move(c);
            }
        }
    }

    physical_device_ = best_phys;
    capabilities_ = std::move(best_caps);

    // 3. Enforce strict capability gates (NEVER silently downgrade accepted HIL configs!).
    std::vector<std::string> missing;
    if (config.require_timeline_semaphore && !capabilities_.timeline_semaphore) {
        missing.push_back("timelineSemaphore");
    }
    if (config.require_multiview && !capabilities_.multiview) {
        missing.push_back("multiview");
    }
    if (config.require_hardware_rt) {
        if (!capabilities_.acceleration_structure) {
            missing.push_back(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
        }
        if (!capabilities_.ray_query && !capabilities_.ray_tracing_pipeline) {
            missing.push_back(std::string(VK_KHR_RAY_QUERY_EXTENSION_NAME) + " or " +
                              VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
        }
    }
    if (config.require_external_memory_fd && !capabilities_.external_memory_fd) {
        missing.push_back(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
    }
    if (config.require_external_semaphore_fd && !capabilities_.external_semaphore_fd) {
        missing.push_back(VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME);
    }

    if (!missing.empty()) {
        std::ostringstream oss;
        oss << "Vulkan device '" << capabilities_.device_name
            << "' lacks required capabilities: ";
        for (size_t i = 0; i < missing.size(); ++i) {
            if (i > 0) oss << ", ";
            oss << missing[i];
        }
        // Keep capabilities_ accessible for inspection after failed gate check, while cleaning instance.
        VulkanCapabilities saved_caps = capabilities_;
        Shutdown();
        capabilities_ = std::move(saved_caps);
        return {false, SimErrorCode::kHardwareCapabilityMissing, std::move(missing), oss.str()};
    }

    // 4. Find graphics, compute, and optional dedicated async-compute & DMA transfer queue families.
    uint32_t qcount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical_device_, &qcount, nullptr);
    std::vector<VkQueueFamilyProperties> qprops(qcount);
    vkGetPhysicalDeviceQueueFamilyProperties(physical_device_, &qcount, qprops.data());

    graphics_queue_family_ = UINT32_MAX;
    compute_queue_family_ = UINT32_MAX;
    async_compute_queue_family_ = UINT32_MAX;
    transfer_queue_family_ = UINT32_MAX;

    for (uint32_t i = 0; i < qcount; ++i) {
        if ((qprops[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) &&
            (qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
            graphics_queue_family_ = i;
            compute_queue_family_ = i;
            break;
        }
    }
    if (graphics_queue_family_ == UINT32_MAX) {
        for (uint32_t i = 0; i < qcount; ++i) {
            if (qprops[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) {
                graphics_queue_family_ = i;
                break;
            }
        }
        for (uint32_t i = 0; i < qcount; ++i) {
            if (qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                compute_queue_family_ = i;
                break;
            }
        }
    }
    if (graphics_queue_family_ == UINT32_MAX || compute_queue_family_ == UINT32_MAX) {
        Shutdown();
        return {false, SimErrorCode::kHardwareCapabilityMissing, {"graphics_and_compute_queue"},
                "Selected Vulkan device lacks required graphics/compute queue families"};
    }

    // Detect optional dedicated async compute queue family (compute-only, distinct from graphics).
    for (uint32_t i = 0; i < qcount; ++i) {
        if (i != graphics_queue_family_ &&
            (qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) &&
            !(qprops[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
            async_compute_queue_family_ = i;
            break;
        }
    }
    if (async_compute_queue_family_ == UINT32_MAX) {
        async_compute_queue_family_ = compute_queue_family_;
    }

    // Detect optional dedicated DMA transfer queue family (transfer-only, no graphics/compute).
    for (uint32_t i = 0; i < qcount; ++i) {
        if (i != graphics_queue_family_ && i != compute_queue_family_ &&
            (qprops[i].queueFlags & VK_QUEUE_TRANSFER_BIT) &&
            !(qprops[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) &&
            !(qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
            transfer_queue_family_ = i;
            break;
        }
    }
    if (transfer_queue_family_ == UINT32_MAX) {
        transfer_queue_family_ = graphics_queue_family_;
    }

    std::unordered_set<uint32_t> unique_families = {
        graphics_queue_family_, compute_queue_family_,
        async_compute_queue_family_, transfer_queue_family_
    };
    std::vector<VkDeviceQueueCreateInfo> queue_cis;
    float queue_priority = 1.0f;
    for (uint32_t fam : unique_families) {
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = fam;
        qci.queueCount = 1;
        qci.pQueuePriorities = &queue_priority;
        queue_cis.push_back(qci);
    }

    // Enable supported device extensions (RT, External Memory/Semaphore FD, Multiview).
    std::vector<const char*> enabled_extensions;

    const bool can_enable_as = capabilities_.acceleration_structure &&
                               capabilities_.deferred_host_operations &&
                               capabilities_.buffer_device_address;
    const bool can_enable_rq = can_enable_as && capabilities_.ray_query;
    const bool can_enable_ext_mem_fd = capabilities_.external_memory_fd;
    const bool can_enable_ext_sem_fd = capabilities_.external_semaphore_fd;
    const bool can_enable_multiview = capabilities_.multiview;

    if (can_enable_as) {
        enabled_extensions.push_back(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
        enabled_extensions.push_back(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
    }
    if (can_enable_rq) {
        enabled_extensions.push_back(VK_KHR_RAY_QUERY_EXTENSION_NAME);
    }
    if (can_enable_ext_mem_fd) {
        enabled_extensions.push_back(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
    }
    if (can_enable_ext_sem_fd) {
        enabled_extensions.push_back(VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME);
    }

    // Query Vulkan 1.2 feature support on the selected physical device.
    VkPhysicalDeviceVulkan12Features vk12_feats{};
    vk12_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDeviceFeatures2 phys_feats2{};
    phys_feats2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    phys_feats2.pNext = &vk12_feats;
    vkGetPhysicalDeviceFeatures2(physical_device_, &phys_feats2);

    // Build pNext feature chain cleanly.
    VkPhysicalDeviceVulkan12Features enabled_vk12{};
    enabled_vk12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    enabled_vk12.timelineSemaphore = capabilities_.timeline_semaphore ? VK_TRUE : VK_FALSE;
    enabled_vk12.bufferDeviceAddress = capabilities_.buffer_device_address ? VK_TRUE : VK_FALSE;
    if (capabilities_.descriptor_indexing) {
        if (vk12_feats.descriptorIndexing == VK_TRUE) {
            enabled_vk12.descriptorIndexing = VK_TRUE;
        }
        enabled_vk12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
        enabled_vk12.descriptorBindingPartiallyBound = VK_TRUE;
        enabled_vk12.runtimeDescriptorArray = vk12_feats.runtimeDescriptorArray;
    }

    VkPhysicalDeviceMultiviewFeatures enabled_mv{};
    enabled_mv.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES;
    enabled_mv.multiview = can_enable_multiview ? VK_TRUE : VK_FALSE;

    VkPhysicalDeviceAccelerationStructureFeaturesKHR enabled_as{};
    enabled_as.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
    enabled_as.accelerationStructure = can_enable_as ? VK_TRUE : VK_FALSE;

    VkPhysicalDeviceRayQueryFeaturesKHR enabled_rq{};
    enabled_rq.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
    enabled_rq.rayQuery = can_enable_rq ? VK_TRUE : VK_FALSE;

    void* pnext_head = nullptr;
    auto push_pnext = [&](auto& feat_struct) {
        feat_struct.pNext = pnext_head;
        pnext_head = &feat_struct;
    };
    if (capabilities_.timeline_semaphore || capabilities_.buffer_device_address ||
        capabilities_.descriptor_indexing) {
        push_pnext(enabled_vk12);
    }
    if (can_enable_multiview) {
        push_pnext(enabled_mv);
    }
    if (can_enable_as) {
        push_pnext(enabled_as);
    }
    if (can_enable_rq) {
        push_pnext(enabled_rq);
    }

    VkPhysicalDeviceFeatures enabled_features{};

    VkDeviceCreateInfo dev_ci{};
    dev_ci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dev_ci.pNext = pnext_head;
    dev_ci.queueCreateInfoCount = static_cast<uint32_t>(queue_cis.size());
    dev_ci.pQueueCreateInfos = queue_cis.data();
    dev_ci.enabledExtensionCount = static_cast<uint32_t>(enabled_extensions.size());
    dev_ci.ppEnabledExtensionNames = enabled_extensions.empty() ? nullptr : enabled_extensions.data();
    dev_ci.pEnabledFeatures = &enabled_features;

    res = vkCreateDevice(physical_device_, &dev_ci, nullptr, &device_);
    if (res != VK_SUCCESS) {
        Shutdown();
        return {false, SimErrorCode::kHardwareCapabilityMissing, {"vkCreateDevice"},
                "Failed to create logical Vulkan device (VkResult=" + std::to_string(res) + ")"};
    }

    acceleration_structure_enabled_ = can_enable_as;
    ray_query_enabled_ = can_enable_rq;
    external_memory_fd_enabled_ = can_enable_ext_mem_fd;
    external_semaphore_fd_enabled_ = can_enable_ext_sem_fd;
    multiview_enabled_ = can_enable_multiview;

    LoadExtensionFunctions();

    // 4b. Initialize Vulkan Memory Allocator (VMA 3.0.1).
    VmaAllocatorCreateInfo vma_ci{};
    vma_ci.physicalDevice = physical_device_;
    vma_ci.device = device_;
    vma_ci.instance = instance_;
    uint32_t vma_api = std::min(target_api, capabilities_.api_version);
    if (vma_api > VK_API_VERSION_1_3) {
        vma_api = VK_API_VERSION_1_3;
    }
    vma_ci.vulkanApiVersion = vma_api;
    if (capabilities_.buffer_device_address) {
        vma_ci.flags |= VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
    }
    res = vmaCreateAllocator(&vma_ci, &vma_allocator_);
    if (res != VK_SUCCESS) {
        Shutdown();
        return {false, SimErrorCode::kInvalidState, {},
                "Failed to initialize VMA allocator (VkResult=" + std::to_string(res) + ")"};
    }

    vkGetDeviceQueue(device_, graphics_queue_family_, 0, &graphics_queue_);
    vkGetDeviceQueue(device_, compute_queue_family_, 0, &compute_queue_);
    vkGetDeviceQueue(device_, async_compute_queue_family_, 0, &async_compute_queue_);
    vkGetDeviceQueue(device_, transfer_queue_family_, 0, &transfer_queue_);

    // 5. Command pool.
    VkCommandPoolCreateInfo pool_ci{};
    pool_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_ci.queueFamilyIndex = graphics_queue_family_;
    res = vkCreateCommandPool(device_, &pool_ci, nullptr, &command_pool_);
    if (res != VK_SUCCESS) {
        Shutdown();
        return {false, SimErrorCode::kInvalidState, {},
                "Failed to create Vulkan command pool"};
    }

    // 6. Pipeline cache (validated load or fresh creation).
    LoadOrCreatePipelineCache(config.pipeline_cache_path);

    // 7. GPU Timestamp Query Pool.
    if (capabilities_.timestamp_queries && config.max_timestamp_queries > 0) {
        VkQueryPoolCreateInfo qp_ci{};
        qp_ci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qp_ci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qp_ci.queryCount = config.max_timestamp_queries;
        if (vkCreateQueryPool(device_, &qp_ci, nullptr, &timestamp_query_pool_) == VK_SUCCESS) {
            timestamp_query_capacity_ = config.max_timestamp_queries;
        }
    }

    initialized_ = true;
    return {true, SimErrorCode::kOk, {},
            "Initialized headless Vulkan " + capabilities_.ApiVersionString() +
            " on " + capabilities_.device_name + " (VMA active)"};
}

VmaStats VulkanContext::QueryVmaStats() const {
    VmaStats out{};
    if (vma_allocator_ == VK_NULL_HANDLE) {
        return out;
    }
    out.allocator_active = true;

    VmaTotalStatistics total{};
    vmaCalculateStatistics(vma_allocator_, &total);
    out.block_count = total.total.statistics.blockCount;
    out.allocation_count = total.total.statistics.allocationCount;
    out.block_bytes = total.total.statistics.blockBytes;
    out.allocation_bytes = total.total.statistics.allocationBytes;

    VkPhysicalDeviceMemoryProperties mem_props{};
    vkGetPhysicalDeviceMemoryProperties(physical_device_, &mem_props);
    std::array<VmaBudget, VK_MAX_MEMORY_HEAPS> budgets{};
    vmaGetHeapBudgets(vma_allocator_, budgets.data());
    for (uint32_t i = 0; i < mem_props.memoryHeapCount; ++i) {
        out.total_budget_bytes += budgets[i].budget;
        out.total_usage_bytes += budgets[i].usage;
    }
    return out;
}

void VulkanContext::LoadExtensionFunctions() {
    ext_funcs_ = {};
    if (device_ == VK_NULL_HANDLE) return;

    auto load = [&](const char* name) {
        return vkGetDeviceProcAddr(device_, name);
    };

    if (capabilities_.buffer_device_address) {
        ext_funcs_.vkGetBufferDeviceAddress =
            reinterpret_cast<PFN_vkGetBufferDeviceAddress>(load("vkGetBufferDeviceAddress"));
        if (!ext_funcs_.vkGetBufferDeviceAddress) {
            ext_funcs_.vkGetBufferDeviceAddress =
                reinterpret_cast<PFN_vkGetBufferDeviceAddress>(load("vkGetBufferDeviceAddressKHR"));
        }
    }
    if (acceleration_structure_enabled_) {
        ext_funcs_.vkCreateAccelerationStructureKHR =
            reinterpret_cast<PFN_vkCreateAccelerationStructureKHR>(
                load("vkCreateAccelerationStructureKHR"));
        ext_funcs_.vkDestroyAccelerationStructureKHR =
            reinterpret_cast<PFN_vkDestroyAccelerationStructureKHR>(
                load("vkDestroyAccelerationStructureKHR"));
        ext_funcs_.vkGetAccelerationStructureBuildSizesKHR =
            reinterpret_cast<PFN_vkGetAccelerationStructureBuildSizesKHR>(
                load("vkGetAccelerationStructureBuildSizesKHR"));
        ext_funcs_.vkCmdBuildAccelerationStructuresKHR =
            reinterpret_cast<PFN_vkCmdBuildAccelerationStructuresKHR>(
                load("vkCmdBuildAccelerationStructuresKHR"));
        ext_funcs_.vkGetAccelerationStructureDeviceAddressKHR =
            reinterpret_cast<PFN_vkGetAccelerationStructureDeviceAddressKHR>(
                load("vkGetAccelerationStructureDeviceAddressKHR"));
        ext_funcs_.vkCmdWriteAccelerationStructuresPropertiesKHR =
            reinterpret_cast<PFN_vkCmdWriteAccelerationStructuresPropertiesKHR>(
                load("vkCmdWriteAccelerationStructuresPropertiesKHR"));
        ext_funcs_.vkCmdCopyAccelerationStructureKHR =
            reinterpret_cast<PFN_vkCmdCopyAccelerationStructureKHR>(
                load("vkCmdCopyAccelerationStructureKHR"));
    }
    if (external_memory_fd_enabled_) {
        ext_funcs_.vkGetMemoryFdKHR =
            reinterpret_cast<PFN_vkGetMemoryFdKHR>(load("vkGetMemoryFdKHR"));
    }
    if (external_semaphore_fd_enabled_) {
        ext_funcs_.vkGetSemaphoreFdKHR =
            reinterpret_cast<PFN_vkGetSemaphoreFdKHR>(load("vkGetSemaphoreFdKHR"));
    }
}

void VulkanContext::Shutdown() {
    if (device_ != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device_);
        if (timestamp_query_pool_ != VK_NULL_HANDLE) {
            vkDestroyQueryPool(device_, timestamp_query_pool_, nullptr);
            timestamp_query_pool_ = VK_NULL_HANDLE;
            timestamp_query_capacity_ = 0;
        }
        if (pipeline_cache_ != VK_NULL_HANDLE) {
            vkDestroyPipelineCache(device_, pipeline_cache_, nullptr);
            pipeline_cache_ = VK_NULL_HANDLE;
        }
        if (command_pool_ != VK_NULL_HANDLE) {
            vkDestroyCommandPool(device_, command_pool_, nullptr);
            command_pool_ = VK_NULL_HANDLE;
        }
        if (vma_allocator_ != VK_NULL_HANDLE) {
            vmaDestroyAllocator(vma_allocator_);
            vma_allocator_ = VK_NULL_HANDLE;
        }
        vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
    }
    if (instance_ != VK_NULL_HANDLE) {
        vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
    ext_funcs_ = {};
    acceleration_structure_enabled_ = false;
    ray_query_enabled_ = false;
    external_memory_fd_enabled_ = false;
    external_semaphore_fd_enabled_ = false;
    multiview_enabled_ = false;
    physical_device_ = VK_NULL_HANDLE;
    graphics_queue_ = VK_NULL_HANDLE;
    compute_queue_ = VK_NULL_HANDLE;
    async_compute_queue_ = VK_NULL_HANDLE;
    transfer_queue_ = VK_NULL_HANDLE;
    graphics_queue_family_ = UINT32_MAX;
    compute_queue_family_ = UINT32_MAX;
    async_compute_queue_family_ = UINT32_MAX;
    transfer_queue_family_ = UINT32_MAX;
    initialized_ = false;
}

VkSemaphore VulkanContext::CreateTimelineSemaphore(uint64_t initial_value) const {
    if (!initialized_ || !capabilities_.timeline_semaphore) {
        return VK_NULL_HANDLE;
    }
    VkSemaphoreTypeCreateInfo type_ci{};
    type_ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    type_ci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    type_ci.initialValue = initial_value;

    VkSemaphoreCreateInfo sem_ci{};
    sem_ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    sem_ci.pNext = &type_ci;

    VkSemaphore sem = VK_NULL_HANDLE;
    if (vkCreateSemaphore(device_, &sem_ci, nullptr, &sem) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return sem;
}

bool VulkanContext::WaitTimelineSemaphore(VkSemaphore sem,
                                          uint64_t value,
                                          uint64_t timeout_ns) const {
    if (!initialized_ || sem == VK_NULL_HANDLE) return false;
    VkSemaphoreWaitInfo wait_info{};
    wait_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    wait_info.semaphoreCount = 1;
    wait_info.pSemaphores = &sem;
    wait_info.pValues = &value;
    return vkWaitSemaphores(device_, &wait_info, timeout_ns) == VK_SUCCESS;
}

bool VulkanContext::SignalTimelineSemaphore(VkSemaphore sem, uint64_t value) const {
    if (!initialized_ || sem == VK_NULL_HANDLE) return false;
    VkSemaphoreSignalInfo sig_info{};
    sig_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
    sig_info.semaphore = sem;
    sig_info.value = value;
    return vkSignalSemaphore(device_, &sig_info) == VK_SUCCESS;
}

uint64_t VulkanContext::GetTimelineSemaphoreValue(VkSemaphore sem) const {
    if (!initialized_ || sem == VK_NULL_HANDLE) return 0;
    uint64_t val = 0;
    vkGetSemaphoreCounterValue(device_, sem, &val);
    return val;
}

VkDeviceAddress VulkanContext::GetBufferDeviceAddress(VkBuffer buffer) const {
    if (!initialized_ || buffer == VK_NULL_HANDLE || !ext_funcs_.vkGetBufferDeviceAddress) {
        return 0;
    }
    VkBufferDeviceAddressInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    info.buffer = buffer;
    return ext_funcs_.vkGetBufferDeviceAddress(device_, &info);
}

std::optional<uint32_t> VulkanContext::FindMemoryType(uint32_t type_filter,
                                                      VkMemoryPropertyFlags properties) const {
    if (physical_device_ == VK_NULL_HANDLE) return std::nullopt;
    VkPhysicalDeviceMemoryProperties mem_props{};
    vkGetPhysicalDeviceMemoryProperties(physical_device_, &mem_props);
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
        if ((type_filter & (1u << i)) &&
            (mem_props.memoryTypes[i].propertyFlags & properties) == properties) {
            return i;
        }
    }
    return std::nullopt;
}

bool VulkanContext::CreateBuffer(VkDeviceSize size,
                                 VkBufferUsageFlags usage,
                                 VkMemoryPropertyFlags mem_props,
                                 VramCategory category,
                                 VulkanBuffer& out_buf,
                                 std::string* error_out) {
    if (!initialized_ || size == 0) {
        if (error_out) *error_out = "Invalid CreateBuffer call";
        return false;
    }
    DestroyBuffer(out_buf);

    VkBufferCreateInfo buf_ci{};
    buf_ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buf_ci.size = size;
    buf_ci.usage = usage;
    buf_ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    const bool is_host_visible = (mem_props & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
    const bool is_device_local = (mem_props & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
    const bool is_readback =
        is_host_visible &&
        ((mem_props & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0 ||
         ((usage & VK_BUFFER_USAGE_TRANSFER_DST_BIT) != 0 && !is_device_local));
    const bool is_host_upload = is_host_visible && !is_readback && !is_device_local;

    if (vma_allocator_ != VK_NULL_HANDLE) {
        VmaAllocationCreateInfo alloc_ci{};
        if (is_readback) {
            // Prefer cached system RAM (HOST_VISIBLE | HOST_COHERENT | HOST_CACHED) so CPU reads
            // avoid uncached Write-Combining (WC) PCIe stalls (~20 MB/s -> ~25 GB/s on RTX GPUs).
            alloc_ci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
            alloc_ci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
                             VMA_ALLOCATION_CREATE_MAPPED_BIT;
            alloc_ci.requiredFlags = (mem_props & ~VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
            alloc_ci.preferredFlags = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        } else if (is_host_upload) {
            // Host-visible upload/staging/UBO buffers MUST use system RAM (AUTO_PREFER_HOST +
            // SEQUENTIAL_WRITE) rather than UNKNOWN + HOST_VISIBLE, which can exhaust the 256 MiB
            // PCIe BAR DEVICE_LOCAL|HOST_VISIBLE heap on discrete NVIDIA RTX GPUs.
            alloc_ci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
            alloc_ci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                             VMA_ALLOCATION_CREATE_MAPPED_BIT;
            alloc_ci.requiredFlags = mem_props;
        } else if (is_device_local && !is_host_visible) {
            alloc_ci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
            alloc_ci.requiredFlags = mem_props;
        } else {
            alloc_ci.usage = VMA_MEMORY_USAGE_UNKNOWN;
            alloc_ci.requiredFlags = mem_props;
            if (is_host_visible) {
                alloc_ci.flags |= VMA_ALLOCATION_CREATE_MAPPED_BIT;
            }
        }

        VmaAllocationInfo alloc_info{};
        VkResult res = vmaCreateBuffer(vma_allocator_, &buf_ci, &alloc_ci,
                                       &out_buf.buffer, &out_buf.allocation, &alloc_info);
        if (res != VK_SUCCESS && (is_readback || is_host_upload || (is_device_local && !is_host_visible))) {
            // Fallback for unusual drivers without a matching AUTO_PREFER_* memory type.
            alloc_ci = {};
            alloc_ci.usage = VMA_MEMORY_USAGE_UNKNOWN;
            alloc_ci.requiredFlags = is_readback ? (mem_props & ~VK_MEMORY_PROPERTY_HOST_CACHED_BIT) : mem_props;
            if (is_readback) {
                alloc_ci.preferredFlags = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
            }
            if (is_host_visible) {
                alloc_ci.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT;
            }
            res = vmaCreateBuffer(vma_allocator_, &buf_ci, &alloc_ci,
                                  &out_buf.buffer, &out_buf.allocation, &alloc_info);
        }
        if (res != VK_SUCCESS) {
            out_buf = {};
            if (error_out) {
                *error_out = "vmaCreateBuffer failed (VkResult=" + std::to_string(res) + ")";
            }
            return false;
        }
        out_buf.memory = alloc_info.deviceMemory;
        out_buf.size = alloc_info.size;
        out_buf.category = category;
        out_buf.mapped = is_host_visible ? alloc_info.pMappedData : nullptr;
        vram_tracker_.RecordAllocation(category, out_buf.size);
        return true;
    }

    if (vkCreateBuffer(device_, &buf_ci, nullptr, &out_buf.buffer) != VK_SUCCESS) {
        if (error_out) *error_out = "vkCreateBuffer failed";
        return false;
    }

    VkMemoryRequirements mem_req{};
    vkGetBufferMemoryRequirements(device_, out_buf.buffer, &mem_req);

    std::optional<uint32_t> mem_type;
    if (is_readback) {
        mem_type = FindMemoryType(mem_req.memoryTypeBits,
                                  mem_props | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    }
    if (!mem_type.has_value()) {
        mem_type = FindMemoryType(mem_req.memoryTypeBits,
                                  mem_props & ~VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    }
    if (!mem_type.has_value()) {
        vkDestroyBuffer(device_, out_buf.buffer, nullptr);
        out_buf.buffer = VK_NULL_HANDLE;
        if (error_out) *error_out = "No matching Vulkan memory type for buffer";
        return false;
    }

    VkMemoryAllocateFlagsInfo alloc_flags{};
    alloc_flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    alloc_flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkMemoryAllocateInfo alloc_ci{};
    alloc_ci.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc_ci.allocationSize = mem_req.size;
    alloc_ci.memoryTypeIndex = *mem_type;
    if ((usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0) {
        alloc_ci.pNext = &alloc_flags;
    }

    if (vkAllocateMemory(device_, &alloc_ci, nullptr, &out_buf.memory) != VK_SUCCESS) {
        vkDestroyBuffer(device_, out_buf.buffer, nullptr);
        out_buf.buffer = VK_NULL_HANDLE;
        if (error_out) *error_out = "vkAllocateMemory failed for buffer";
        return false;
    }

    if (vkBindBufferMemory(device_, out_buf.buffer, out_buf.memory, 0) != VK_SUCCESS) {
        vkFreeMemory(device_, out_buf.memory, nullptr);
        vkDestroyBuffer(device_, out_buf.buffer, nullptr);
        out_buf = {};
        if (error_out) *error_out = "vkBindBufferMemory failed";
        return false;
    }

    out_buf.size = mem_req.size;
    out_buf.category = category;
    if (is_host_visible) {
        vkMapMemory(device_, out_buf.memory, 0, size, 0, &out_buf.mapped);
    }

    vram_tracker_.RecordAllocation(category, mem_req.size);
    return true;
}

void VulkanContext::InvalidateBuffer(const VulkanBuffer& buf) const {
    if (!initialized_ || !buf.IsValid() || !buf.mapped) {
        return;
    }
    if (vma_allocator_ != VK_NULL_HANDLE && buf.allocation != VK_NULL_HANDLE) {
        vmaInvalidateAllocation(vma_allocator_, buf.allocation, 0, VK_WHOLE_SIZE);
    } else if (buf.memory != VK_NULL_HANDLE) {
        VkMappedMemoryRange range{};
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = buf.memory;
        range.offset = 0;
        range.size = VK_WHOLE_SIZE;
        vkInvalidateMappedMemoryRanges(device_, 1, &range);
    }
}

void VulkanContext::DestroyBuffer(VulkanBuffer& buf) {
    if (device_ == VK_NULL_HANDLE) {
        buf = {};
        return;
    }
    if (buf.allocation != VK_NULL_HANDLE && vma_allocator_ != VK_NULL_HANDLE) {
        vmaDestroyBuffer(vma_allocator_, buf.buffer, buf.allocation);
        vram_tracker_.RecordFree(buf.category, buf.size);
        buf = {};
        return;
    }
    if (buf.mapped != nullptr && buf.memory != VK_NULL_HANDLE) {
        vkUnmapMemory(device_, buf.memory);
        buf.mapped = nullptr;
    }
    if (buf.buffer != VK_NULL_HANDLE) {
        vkDestroyBuffer(device_, buf.buffer, nullptr);
        buf.buffer = VK_NULL_HANDLE;
    }
    if (buf.memory != VK_NULL_HANDLE) {
        vkFreeMemory(device_, buf.memory, nullptr);
        buf.memory = VK_NULL_HANDLE;
        vram_tracker_.RecordFree(buf.category, buf.size);
    }
    buf.size = 0;
}

bool VulkanContext::CreateImage2D(uint32_t width,
                                  uint32_t height,
                                  VkFormat format,
                                  VkImageUsageFlags usage,
                                  VkMemoryPropertyFlags mem_props,
                                  VkImageAspectFlags view_aspect,
                                  VramCategory category,
                                  VulkanImage& out_img,
                                  std::string* error_out) {
    return CreateImage2DMipped(width, height, 1u, format, usage, mem_props,
                               view_aspect, category, out_img, error_out);
}

bool VulkanContext::CreateImage2DMipped(uint32_t width,
                                        uint32_t height,
                                        uint32_t mip_levels,
                                        VkFormat format,
                                        VkImageUsageFlags usage,
                                        VkMemoryPropertyFlags mem_props,
                                        VkImageAspectFlags view_aspect,
                                        VramCategory category,
                                        VulkanImage& out_img,
                                        std::string* error_out) {
    if (!initialized_ || width == 0 || height == 0 || mip_levels == 0) {
        if (error_out) *error_out = "Invalid CreateImage2DMipped arguments";
        return false;
    }
    DestroyImage(out_img);

    VkImageCreateInfo img_ci{};
    img_ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    img_ci.imageType = VK_IMAGE_TYPE_2D;
    img_ci.format = format;
    img_ci.extent = {width, height, 1};
    img_ci.mipLevels = mip_levels;
    img_ci.arrayLayers = 1;
    img_ci.samples = VK_SAMPLE_COUNT_1_BIT;
    img_ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    img_ci.usage = usage;
    img_ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    img_ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkDeviceSize allocated_bytes = 0;
    if (vma_allocator_ != VK_NULL_HANDLE) {
        VmaAllocationCreateInfo alloc_ci{};
        alloc_ci.usage = VMA_MEMORY_USAGE_UNKNOWN;
        alloc_ci.requiredFlags = mem_props;
        VmaAllocationInfo alloc_info{};
        VkResult res = vmaCreateImage(vma_allocator_, &img_ci, &alloc_ci,
                                      &out_img.image, &out_img.allocation, &alloc_info);
        if (res != VK_SUCCESS) {
            out_img = {};
            if (error_out) {
                *error_out = "vmaCreateImage failed (VkResult=" + std::to_string(res) + ")";
            }
            return false;
        }
        out_img.memory = alloc_info.deviceMemory;
        allocated_bytes = alloc_info.size;
    } else {
        if (vkCreateImage(device_, &img_ci, nullptr, &out_img.image) != VK_SUCCESS) {
            if (error_out) *error_out = "vkCreateImage failed";
            return false;
        }

        VkMemoryRequirements mem_req{};
        vkGetImageMemoryRequirements(device_, out_img.image, &mem_req);

        auto mem_type = FindMemoryType(mem_req.memoryTypeBits, mem_props);
        if (!mem_type.has_value()) {
            vkDestroyImage(device_, out_img.image, nullptr);
            out_img = {};
            if (error_out) *error_out = "No matching Vulkan memory type for image";
            return false;
        }

        VkMemoryAllocateInfo alloc_ci{};
        alloc_ci.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        alloc_ci.allocationSize = mem_req.size;
        alloc_ci.memoryTypeIndex = *mem_type;

        if (vkAllocateMemory(device_, &alloc_ci, nullptr, &out_img.memory) != VK_SUCCESS) {
            vkDestroyImage(device_, out_img.image, nullptr);
            out_img = {};
            if (error_out) *error_out = "vkAllocateMemory failed for image";
            return false;
        }

        if (vkBindImageMemory(device_, out_img.image, out_img.memory, 0) != VK_SUCCESS) {
            vkFreeMemory(device_, out_img.memory, nullptr);
            vkDestroyImage(device_, out_img.image, nullptr);
            out_img = {};
            if (error_out) *error_out = "vkBindImageMemory failed";
            return false;
        }
        allocated_bytes = mem_req.size;
    }

    VkImageViewCreateInfo view_ci{};
    view_ci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view_ci.image = out_img.image;
    view_ci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view_ci.format = format;
    view_ci.subresourceRange.aspectMask = view_aspect;
    view_ci.subresourceRange.baseMipLevel = 0;
    view_ci.subresourceRange.levelCount = mip_levels;
    view_ci.subresourceRange.baseArrayLayer = 0;
    view_ci.subresourceRange.layerCount = 1;

    if (vkCreateImageView(device_, &view_ci, nullptr, &out_img.view) != VK_SUCCESS) {
        if (out_img.allocation != VK_NULL_HANDLE && vma_allocator_ != VK_NULL_HANDLE) {
            vmaDestroyImage(vma_allocator_, out_img.image, out_img.allocation);
        } else {
            vkFreeMemory(device_, out_img.memory, nullptr);
            vkDestroyImage(device_, out_img.image, nullptr);
        }
        out_img = {};
        if (error_out) *error_out = "vkCreateImageView failed";
        return false;
    }

    out_img.format = format;
    out_img.width = width;
    out_img.height = height;
    out_img.mip_levels = mip_levels;
    out_img.allocated_bytes = allocated_bytes;
    out_img.category = category;
    vram_tracker_.RecordAllocation(category, allocated_bytes);
    return true;
}

bool VulkanContext::CreateImage2DArray(uint32_t width,
                                       uint32_t height,
                                       uint32_t array_layers,
                                       VkFormat format,
                                       VkImageUsageFlags usage,
                                       VkMemoryPropertyFlags mem_props,
                                       VkImageAspectFlags view_aspect,
                                       VramCategory category,
                                       VulkanImage& out_img,
                                       std::string* error_out) {
    if (!initialized_ || width == 0 || height == 0 || array_layers == 0) {
        if (error_out) *error_out = "Invalid CreateImage2DArray arguments";
        return false;
    }
    DestroyImage(out_img);

    VkImageCreateInfo img_ci{};
    img_ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    img_ci.imageType = VK_IMAGE_TYPE_2D;
    img_ci.format = format;
    img_ci.extent = {width, height, 1};
    img_ci.mipLevels = 1;
    img_ci.arrayLayers = array_layers;
    img_ci.samples = VK_SAMPLE_COUNT_1_BIT;
    img_ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    img_ci.usage = usage;
    img_ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    img_ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkDeviceSize allocated_bytes = 0;
    if (vma_allocator_ != VK_NULL_HANDLE) {
        VmaAllocationCreateInfo alloc_ci{};
        alloc_ci.usage = VMA_MEMORY_USAGE_UNKNOWN;
        alloc_ci.requiredFlags = mem_props;
        VmaAllocationInfo alloc_info{};
        VkResult res = vmaCreateImage(vma_allocator_, &img_ci, &alloc_ci,
                                      &out_img.image, &out_img.allocation, &alloc_info);
        if (res != VK_SUCCESS) {
            out_img = {};
            if (error_out) {
                *error_out = "vmaCreateImage (2D array) failed (VkResult=" + std::to_string(res) + ")";
            }
            return false;
        }
        out_img.memory = alloc_info.deviceMemory;
        allocated_bytes = alloc_info.size;
    } else {
        if (vkCreateImage(device_, &img_ci, nullptr, &out_img.image) != VK_SUCCESS) {
            if (error_out) *error_out = "vkCreateImage (2D array) failed";
            return false;
        }

        VkMemoryRequirements mem_req{};
        vkGetImageMemoryRequirements(device_, out_img.image, &mem_req);

        auto mem_type = FindMemoryType(mem_req.memoryTypeBits, mem_props);
        if (!mem_type.has_value()) {
            vkDestroyImage(device_, out_img.image, nullptr);
            out_img = {};
            if (error_out) *error_out = "No matching Vulkan memory type for 2D array image";
            return false;
        }

        VkMemoryAllocateInfo alloc_ci{};
        alloc_ci.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        alloc_ci.allocationSize = mem_req.size;
        alloc_ci.memoryTypeIndex = *mem_type;

        if (vkAllocateMemory(device_, &alloc_ci, nullptr, &out_img.memory) != VK_SUCCESS) {
            vkDestroyImage(device_, out_img.image, nullptr);
            out_img = {};
            if (error_out) *error_out = "vkAllocateMemory failed for 2D array image";
            return false;
        }

        if (vkBindImageMemory(device_, out_img.image, out_img.memory, 0) != VK_SUCCESS) {
            vkFreeMemory(device_, out_img.memory, nullptr);
            vkDestroyImage(device_, out_img.image, nullptr);
            out_img = {};
            if (error_out) *error_out = "vkBindImageMemory failed for 2D array image";
            return false;
        }
        allocated_bytes = mem_req.size;
    }

    VkImageViewCreateInfo view_ci{};
    view_ci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view_ci.image = out_img.image;
    view_ci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    view_ci.format = format;
    view_ci.subresourceRange.aspectMask = view_aspect;
    view_ci.subresourceRange.baseMipLevel = 0;
    view_ci.subresourceRange.levelCount = 1;
    view_ci.subresourceRange.baseArrayLayer = 0;
    view_ci.subresourceRange.layerCount = array_layers;

    if (vkCreateImageView(device_, &view_ci, nullptr, &out_img.view) != VK_SUCCESS) {
        if (out_img.allocation != VK_NULL_HANDLE && vma_allocator_ != VK_NULL_HANDLE) {
            vmaDestroyImage(vma_allocator_, out_img.image, out_img.allocation);
        } else {
            vkFreeMemory(device_, out_img.memory, nullptr);
            vkDestroyImage(device_, out_img.image, nullptr);
        }
        out_img = {};
        if (error_out) *error_out = "vkCreateImageView (2D array) failed";
        return false;
    }

    out_img.format = format;
    out_img.width = width;
    out_img.height = height;
    out_img.mip_levels = 1;
    out_img.allocated_bytes = allocated_bytes;
    out_img.category = category;
    vram_tracker_.RecordAllocation(category, allocated_bytes);
    return true;
}

void VulkanContext::DestroyImage(VulkanImage& img) {
    if (device_ == VK_NULL_HANDLE) {
        img = {};
        return;
    }
    if (img.view != VK_NULL_HANDLE) {
        vkDestroyImageView(device_, img.view, nullptr);
        img.view = VK_NULL_HANDLE;
    }
    if (img.allocation != VK_NULL_HANDLE && vma_allocator_ != VK_NULL_HANDLE) {
        vmaDestroyImage(vma_allocator_, img.image, img.allocation);
        vram_tracker_.RecordFree(img.category, img.allocated_bytes);
        img = {};
        return;
    }
    if (img.image != VK_NULL_HANDLE) {
        vkDestroyImage(device_, img.image, nullptr);
        img.image = VK_NULL_HANDLE;
    }
    if (img.memory != VK_NULL_HANDLE) {
        vkFreeMemory(device_, img.memory, nullptr);
        img.memory = VK_NULL_HANDLE;
        vram_tracker_.RecordFree(img.category, img.allocated_bytes);
    }
    img.allocated_bytes = 0;
    img.width = 0;
    img.height = 0;
    img.mip_levels = 1;
}

VkCommandBuffer VulkanContext::BeginSingleTimeCommands() const {
    if (!initialized_) return VK_NULL_HANDLE;

    VkCommandBufferAllocateInfo alloc_ci{};
    alloc_ci.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    alloc_ci.commandPool = command_pool_;
    alloc_ci.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc_ci.commandBufferCount = 1;

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(device_, &alloc_ci, &cmd) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }

    VkCommandBufferBeginInfo begin_ci{};
    begin_ci.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_ci.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd, &begin_ci) != VK_SUCCESS) {
        vkFreeCommandBuffers(device_, command_pool_, 1, &cmd);
        return VK_NULL_HANDLE;
    }
    return cmd;
}

bool VulkanContext::EndSingleTimeCommands(VkCommandBuffer cmd,
                                          VkSemaphore signal_timeline_sem,
                                          uint64_t signal_value) const {
    if (!initialized_ || cmd == VK_NULL_HANDLE) return false;

    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) {
        vkFreeCommandBuffers(device_, command_pool_, 1, &cmd);
        return false;
    }

    VkTimelineSemaphoreSubmitInfo tl_submit{};
    tl_submit.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
    tl_submit.signalSemaphoreValueCount = 1;
    tl_submit.pSignalSemaphoreValues = &signal_value;

    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    if (signal_timeline_sem != VK_NULL_HANDLE) {
        submit.pNext = &tl_submit;
        submit.signalSemaphoreCount = 1;
        submit.pSignalSemaphores = &signal_timeline_sem;
    }

    VkFenceCreateInfo fence_ci{};
    fence_ci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    if (vkCreateFence(device_, &fence_ci, nullptr, &fence) != VK_SUCCESS) {
        vkFreeCommandBuffers(device_, command_pool_, 1, &cmd);
        return false;
    }

    VkResult res = vkQueueSubmit(graphics_queue_, 1, &submit, fence);
    if (res == VK_SUCCESS) {
        res = vkWaitForFences(device_, 1, &fence, VK_TRUE, UINT64_MAX);
    }

    vkDestroyFence(device_, fence, nullptr);
    vkFreeCommandBuffers(device_, command_pool_, 1, &cmd);
    return res == VK_SUCCESS;
}

VkCommandBuffer VulkanContext::AllocateCommandBuffer() const {
    if (!initialized_) return VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo alloc_ci{};
    alloc_ci.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    alloc_ci.commandPool = command_pool_;
    alloc_ci.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc_ci.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(device_, &alloc_ci, &cmd) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return cmd;
}

void VulkanContext::FreeCommandBuffer(VkCommandBuffer& cmd) const {
    if (initialized_ && cmd != VK_NULL_HANDLE) {
        vkFreeCommandBuffers(device_, command_pool_, 1, &cmd);
    }
    cmd = VK_NULL_HANDLE;
}

bool VulkanContext::BeginCommandBuffer(VkCommandBuffer cmd, bool one_time) const {
    if (!initialized_ || cmd == VK_NULL_HANDLE) return false;
    if (vkResetCommandBuffer(cmd, 0) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo begin_ci{};
    begin_ci.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_ci.flags = one_time
        ? static_cast<VkCommandBufferUsageFlags>(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT)
        : VkCommandBufferUsageFlags{0};
    return vkBeginCommandBuffer(cmd, &begin_ci) == VK_SUCCESS;
}

VkFence VulkanContext::CreateFence(bool signaled) const {
    if (!initialized_) return VK_NULL_HANDLE;
    VkFenceCreateInfo fence_ci{};
    fence_ci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fence_ci.flags = signaled
        ? static_cast<VkFenceCreateFlags>(VK_FENCE_CREATE_SIGNALED_BIT)
        : VkFenceCreateFlags{0};
    VkFence fence = VK_NULL_HANDLE;
    if (vkCreateFence(device_, &fence_ci, nullptr, &fence) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return fence;
}

void VulkanContext::DestroyFence(VkFence& fence) const {
    if (initialized_ && fence != VK_NULL_HANDLE) {
        vkDestroyFence(device_, fence, nullptr);
    }
    fence = VK_NULL_HANDLE;
}

bool VulkanContext::SubmitCommandBuffer(VkCommandBuffer cmd,
                                        VkFence fence,
                                        VkSemaphore signal_timeline_sem,
                                        uint64_t signal_value) const {
    if (!initialized_ || cmd == VK_NULL_HANDLE || fence == VK_NULL_HANDLE) return false;
    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) return false;
    if (vkResetFences(device_, 1, &fence) != VK_SUCCESS) return false;

    VkTimelineSemaphoreSubmitInfo tl_submit{};
    tl_submit.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
    tl_submit.signalSemaphoreValueCount = 1;
    tl_submit.pSignalSemaphoreValues = &signal_value;

    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    if (signal_timeline_sem != VK_NULL_HANDLE) {
        submit.pNext = &tl_submit;
        submit.signalSemaphoreCount = 1;
        submit.pSignalSemaphores = &signal_timeline_sem;
    }

    return vkQueueSubmit(graphics_queue_, 1, &submit, fence) == VK_SUCCESS;
}

bool VulkanContext::WaitForFence(VkFence fence, uint64_t timeout_ns) const {
    if (!initialized_ || fence == VK_NULL_HANDLE) return false;
    return vkWaitForFences(device_, 1, &fence, VK_TRUE, timeout_ns) == VK_SUCCESS;
}

bool VulkanContext::SubmitAndWaitFence(VkCommandBuffer cmd,
                                       VkFence fence,
                                       VkSemaphore signal_timeline_sem,
                                       uint64_t signal_value) const {
    if (!SubmitCommandBuffer(cmd, fence, signal_timeline_sem, signal_value)) {
        return false;
    }
    return WaitForFence(fence, UINT64_MAX);
}

VkShaderModule VulkanContext::LoadShaderModule(const std::string& spv_path,
                                               std::string* error_out) const {
    std::ifstream ifs(spv_path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        if (error_out) *error_out = "Failed to open SPIR-V shader: " + spv_path;
        return VK_NULL_HANDLE;
    }
    std::streamsize sz = ifs.tellg();
    if (sz <= 0 || (sz % 4) != 0) {
        if (error_out) *error_out = "Invalid SPIR-V byte size in: " + spv_path;
        return VK_NULL_HANDLE;
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint32_t> code(static_cast<size_t>(sz) / 4);
    if (!ifs.read(reinterpret_cast<char*>(code.data()), sz)) {
        if (error_out) *error_out = "Failed reading SPIR-V file: " + spv_path;
        return VK_NULL_HANDLE;
    }
    return CreateShaderModule(code, error_out);
}

VkShaderModule VulkanContext::CreateShaderModule(const std::vector<uint32_t>& spirv,
                                                 std::string* error_out) const {
    if (!initialized_ || spirv.empty()) {
        if (error_out) *error_out = "Cannot create shader module (uninitialized or empty SPIR-V)";
        return VK_NULL_HANDLE;
    }
    VkShaderModuleCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = spirv.size() * sizeof(uint32_t);
    ci.pCode = spirv.data();
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device_, &ci, nullptr, &mod) != VK_SUCCESS) {
        if (error_out) *error_out = "vkCreateShaderModule failed";
        return VK_NULL_HANDLE;
    }
    return mod;
}

bool VulkanContext::ReadTimestampsNs(uint32_t first_query,
                                     uint32_t count,
                                     std::vector<double>& out_ns) const {
    out_ns.clear();
    if (!initialized_ || timestamp_query_pool_ == VK_NULL_HANDLE ||
        first_query + count > timestamp_query_capacity_ || count == 0) {
        return false;
    }
    std::vector<uint64_t> raw(count, 0);
    VkResult res = vkGetQueryPoolResults(
        device_, timestamp_query_pool_, first_query, count,
        raw.size() * sizeof(uint64_t), raw.data(), sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    if (res != VK_SUCCESS) {
        return false;
    }
    out_ns.resize(count);
    double period = static_cast<double>(capabilities_.timestamp_period_ns);
    for (uint32_t i = 0; i < count; ++i) {
        out_ns[i] = static_cast<double>(raw[i]) * period;
    }
    return true;
}

}  // namespace gs
