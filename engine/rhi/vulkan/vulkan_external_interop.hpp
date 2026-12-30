#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <string>

#include "engine/core/types/common_types.hpp"
#include "engine/rhi/vulkan/vulkan_context.hpp"

namespace gs {

// Metadata returned by POSIX fstat()/fcntl() verification of an exported Vulkan FD.
struct PosixFdInfo {
    bool is_valid = false;
    int fd = -1;
    uint64_t st_size = 0;
    uint32_t st_mode = 0;
    uint64_t st_ino = 0;
    int errno_code = 0;
};

struct ExportedExternalBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    VramCategory category = VramCategory::kOutputBuffers;
    void* mapped = nullptr;
    int memory_fd = -1;
    bool dedicated_allocation = false;

    bool IsValid() const {
        return buffer != VK_NULL_HANDLE && memory != VK_NULL_HANDLE && memory_fd >= 0;
    }
};

struct ExportedExternalImage {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
    VkDeviceSize allocated_bytes = 0;
    VramCategory category = VramCategory::kOutputBuffers;
    int memory_fd = -1;
    bool dedicated_allocation = false;

    bool IsValid() const {
        return image != VK_NULL_HANDLE && memory != VK_NULL_HANDLE && memory_fd >= 0;
    }
};

struct ExportedExternalSemaphore {
    VkSemaphore semaphore = VK_NULL_HANDLE;
    int semaphore_fd = -1;
    bool is_timeline = false;
    uint64_t initial_value = 0;

    bool IsValid() const {
        return semaphore != VK_NULL_HANDLE && semaphore_fd >= 0;
    }
};

// Linux Vulkan External Memory FD & External Semaphore FD interop helpers
// for zero-copy Vulkan -> CUDA / hardware video encoder / external process sharing.
class VulkanExternalInterop {
public:
    // Verifies a POSIX file descriptor via fstat() and fcntl(F_GETFD).
    static PosixFdInfo VerifyPosixFd(int fd);

    // Safely closes a POSIX file descriptor and resets fd to -1.
    static bool ClosePosixFd(int& fd);

    // Creates a VkBuffer with VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT and exports its POSIX FD.
    // Chains VkMemoryDedicatedAllocateInfo for NVIDIA Vulkan <-> CUDA OPAQUE_FD compatibility.
    static bool CreateExportableBuffer(VulkanContext& vk,
                                       VkDeviceSize size,
                                       VkBufferUsageFlags usage,
                                       VkMemoryPropertyFlags mem_props,
                                       VramCategory category,
                                       ExportedExternalBuffer& out_buf,
                                       SimErrorCode* error_code_out = nullptr,
                                       std::string* error_out = nullptr);

    static void DestroyExportableBuffer(VulkanContext& vk, ExportedExternalBuffer& buf);

    // Creates a 2D VkImage with VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT and exports its POSIX FD.
    // Chains VkMemoryDedicatedAllocateInfo for optimal-tiled Vulkan <-> CUDA image import.
    static bool CreateExportableImage2D(VulkanContext& vk,
                                        uint32_t width,
                                        uint32_t height,
                                        VkFormat format,
                                        VkImageUsageFlags usage,
                                        VkMemoryPropertyFlags mem_props,
                                        VkImageAspectFlags view_aspect,
                                        VramCategory category,
                                        ExportedExternalImage& out_img,
                                        SimErrorCode* error_code_out = nullptr,
                                        std::string* error_out = nullptr);

    static void DestroyExportableImage(VulkanContext& vk, ExportedExternalImage& img);

    // Creates an exportable VkSemaphore (binary by default, or VK_SEMAPHORE_TYPE_TIMELINE when
    // timeline == true) with VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT and exports its FD.
    // Fails cleanly with SimErrorCode::kHardwareCapabilityMissing if required extensions are absent.
    static bool CreateExportableSemaphore(VulkanContext& vk,
                                          ExportedExternalSemaphore& out_sem,
                                          SimErrorCode* error_code_out = nullptr,
                                          std::string* error_out = nullptr,
                                          bool timeline = false,
                                          uint64_t initial_value = 0);

    static void DestroyExportableSemaphore(VulkanContext& vk, ExportedExternalSemaphore& sem);
};

}  // namespace gs
