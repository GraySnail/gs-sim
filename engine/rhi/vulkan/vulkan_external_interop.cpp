#include "engine/rhi/vulkan/vulkan_external_interop.hpp"

#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace gs {

PosixFdInfo VulkanExternalInterop::VerifyPosixFd(int fd) {
    PosixFdInfo info{};
    info.fd = fd;
    if (fd < 0) {
        info.errno_code = EBADF;
        return info;
    }

    int flags = ::fcntl(fd, F_GETFD);
    if (flags < 0) {
        info.errno_code = errno;
        return info;
    }

    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        info.errno_code = errno;
        return info;
    }

    info.is_valid = true;
    info.st_size = static_cast<uint64_t>(st.st_size);
    info.st_mode = static_cast<uint32_t>(st.st_mode);
    info.st_ino = static_cast<uint64_t>(st.st_ino);
    return info;
}

bool VulkanExternalInterop::ClosePosixFd(int& fd) {
    if (fd < 0) {
        return true;
    }
    int rc = ::close(fd);
    fd = -1;
    return rc == 0;
}

bool VulkanExternalInterop::CreateExportableBuffer(VulkanContext& vk,
                                                   VkDeviceSize size,
                                                   VkBufferUsageFlags usage,
                                                   VkMemoryPropertyFlags mem_props,
                                                   VramCategory category,
                                                   ExportedExternalBuffer& out_buf,
                                                   SimErrorCode* error_code_out,
                                                   std::string* error_out) {
    auto fail = [&](SimErrorCode code, const std::string& msg) {
        if (error_code_out) *error_code_out = code;
        if (error_out) *error_out = msg;
        return false;
    };

    if (!vk.IsInitialized() || size == 0) {
        return fail(SimErrorCode::kInvalidArgument, "Invalid VulkanContext or zero buffer size");
    }
    if (!vk.IsExternalMemoryFdEnabled() || !vk.ExtFunctions().vkGetMemoryFdKHR) {
        return fail(SimErrorCode::kHardwareCapabilityMissing,
                    "VK_KHR_external_memory_fd is not enabled on this Vulkan device");
    }

    DestroyExportableBuffer(vk, out_buf);

    VkDevice dev = vk.Device();

    VkExternalMemoryBufferCreateInfo ext_buf_ci{};
    ext_buf_ci.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    ext_buf_ci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

    VkBufferCreateInfo buf_ci{};
    buf_ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buf_ci.pNext = &ext_buf_ci;
    buf_ci.size = size;
    buf_ci.usage = usage;
    buf_ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (vkCreateBuffer(dev, &buf_ci, nullptr, &out_buf.buffer) != VK_SUCCESS) {
        return fail(SimErrorCode::kInvalidState, "vkCreateBuffer (external opaque FD) failed");
    }

    VkMemoryRequirements mem_req{};
    vkGetBufferMemoryRequirements(dev, out_buf.buffer, &mem_req);

    auto mem_type = vk.FindMemoryType(mem_req.memoryTypeBits, mem_props);
    if (!mem_type.has_value()) {
        vkDestroyBuffer(dev, out_buf.buffer, nullptr);
        out_buf = {};
        return fail(SimErrorCode::kInvalidState, "No matching Vulkan memory type for external buffer");
    }

    VkExportMemoryAllocateInfo export_alloc{};
    export_alloc.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO;
    export_alloc.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

    VkMemoryDedicatedAllocateInfo dedicated_alloc{};
    dedicated_alloc.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
    dedicated_alloc.image = VK_NULL_HANDLE;
    dedicated_alloc.buffer = out_buf.buffer;
    export_alloc.pNext = &dedicated_alloc;

    VkMemoryAllocateFlagsInfo alloc_flags{};
    alloc_flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    alloc_flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    if ((usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0) {
        dedicated_alloc.pNext = &alloc_flags;
    }

    VkMemoryAllocateInfo alloc_ci{};
    alloc_ci.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc_ci.pNext = &export_alloc;
    alloc_ci.allocationSize = mem_req.size;
    alloc_ci.memoryTypeIndex = *mem_type;

    if (vkAllocateMemory(dev, &alloc_ci, nullptr, &out_buf.memory) != VK_SUCCESS) {
        vkDestroyBuffer(dev, out_buf.buffer, nullptr);
        out_buf = {};
        return fail(SimErrorCode::kInvalidState, "vkAllocateMemory (external opaque FD) failed");
    }

    if (vkBindBufferMemory(dev, out_buf.buffer, out_buf.memory, 0) != VK_SUCCESS) {
        vkFreeMemory(dev, out_buf.memory, nullptr);
        vkDestroyBuffer(dev, out_buf.buffer, nullptr);
        out_buf = {};
        return fail(SimErrorCode::kInvalidState, "vkBindBufferMemory (external opaque FD) failed");
    }

    VkMemoryGetFdInfoKHR get_fd_info{};
    get_fd_info.sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR;
    get_fd_info.memory = out_buf.memory;
    get_fd_info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

    int exported_fd = -1;
    VkResult fd_res = vk.ExtFunctions().vkGetMemoryFdKHR(dev, &get_fd_info, &exported_fd);
    if (fd_res != VK_SUCCESS || exported_fd < 0) {
        vkFreeMemory(dev, out_buf.memory, nullptr);
        vkDestroyBuffer(dev, out_buf.buffer, nullptr);
        out_buf = {};
        return fail(SimErrorCode::kInvalidState,
                    "vkGetMemoryFdKHR failed (VkResult=" + std::to_string(fd_res) + ")");
    }

    out_buf.memory_fd = exported_fd;
    out_buf.size = mem_req.size;
    out_buf.category = category;
    out_buf.dedicated_allocation = true;
    if (mem_props & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        vkMapMemory(dev, out_buf.memory, 0, size, 0, &out_buf.mapped);
    }

    vk.VramTracker().RecordAllocation(category, mem_req.size);
    if (error_code_out) *error_code_out = SimErrorCode::kOk;
    return true;
}

void VulkanExternalInterop::DestroyExportableBuffer(VulkanContext& vk, ExportedExternalBuffer& buf) {
    ClosePosixFd(buf.memory_fd);
    VkDevice dev = vk.Device();
    if (dev == VK_NULL_HANDLE) {
        buf = {};
        return;
    }
    if (buf.mapped != nullptr && buf.memory != VK_NULL_HANDLE) {
        vkUnmapMemory(dev, buf.memory);
        buf.mapped = nullptr;
    }
    if (buf.buffer != VK_NULL_HANDLE) {
        vkDestroyBuffer(dev, buf.buffer, nullptr);
        buf.buffer = VK_NULL_HANDLE;
    }
    if (buf.memory != VK_NULL_HANDLE) {
        vkFreeMemory(dev, buf.memory, nullptr);
        buf.memory = VK_NULL_HANDLE;
        vk.VramTracker().RecordFree(buf.category, buf.size);
    }
    buf.size = 0;
    buf.dedicated_allocation = false;
}

bool VulkanExternalInterop::CreateExportableImage2D(VulkanContext& vk,
                                                    uint32_t width,
                                                    uint32_t height,
                                                    VkFormat format,
                                                    VkImageUsageFlags usage,
                                                    VkMemoryPropertyFlags mem_props,
                                                    VkImageAspectFlags view_aspect,
                                                    VramCategory category,
                                                    ExportedExternalImage& out_img,
                                                    SimErrorCode* error_code_out,
                                                    std::string* error_out) {
    auto fail = [&](SimErrorCode code, const std::string& msg) {
        if (error_code_out) *error_code_out = code;
        if (error_out) *error_out = msg;
        return false;
    };

    if (!vk.IsInitialized() || width == 0 || height == 0) {
        return fail(SimErrorCode::kInvalidArgument, "Invalid VulkanContext or zero image dimensions");
    }
    if (!vk.IsExternalMemoryFdEnabled() || !vk.ExtFunctions().vkGetMemoryFdKHR) {
        return fail(SimErrorCode::kHardwareCapabilityMissing,
                    "VK_KHR_external_memory_fd is not enabled on this Vulkan device");
    }

    DestroyExportableImage(vk, out_img);

    VkDevice dev = vk.Device();

    VkExternalMemoryImageCreateInfo ext_img_ci{};
    ext_img_ci.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO;
    ext_img_ci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

    VkImageCreateInfo img_ci{};
    img_ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    img_ci.pNext = &ext_img_ci;
    img_ci.imageType = VK_IMAGE_TYPE_2D;
    img_ci.format = format;
    img_ci.extent = {width, height, 1};
    img_ci.mipLevels = 1;
    img_ci.arrayLayers = 1;
    img_ci.samples = VK_SAMPLE_COUNT_1_BIT;
    img_ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    img_ci.usage = usage;
    img_ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    img_ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    if (vkCreateImage(dev, &img_ci, nullptr, &out_img.image) != VK_SUCCESS) {
        return fail(SimErrorCode::kInvalidState, "vkCreateImage (external opaque FD) failed");
    }

    VkMemoryRequirements mem_req{};
    vkGetImageMemoryRequirements(dev, out_img.image, &mem_req);

    auto mem_type = vk.FindMemoryType(mem_req.memoryTypeBits, mem_props);
    if (!mem_type.has_value()) {
        vkDestroyImage(dev, out_img.image, nullptr);
        out_img = {};
        return fail(SimErrorCode::kInvalidState, "No matching Vulkan memory type for external image");
    }

    VkExportMemoryAllocateInfo export_alloc{};
    export_alloc.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO;
    export_alloc.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

    VkMemoryDedicatedAllocateInfo dedicated_alloc{};
    dedicated_alloc.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
    dedicated_alloc.image = out_img.image;
    dedicated_alloc.buffer = VK_NULL_HANDLE;
    export_alloc.pNext = &dedicated_alloc;

    VkMemoryAllocateInfo alloc_ci{};
    alloc_ci.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc_ci.pNext = &export_alloc;
    alloc_ci.allocationSize = mem_req.size;
    alloc_ci.memoryTypeIndex = *mem_type;

    if (vkAllocateMemory(dev, &alloc_ci, nullptr, &out_img.memory) != VK_SUCCESS) {
        vkDestroyImage(dev, out_img.image, nullptr);
        out_img = {};
        return fail(SimErrorCode::kInvalidState, "vkAllocateMemory (external image) failed");
    }

    if (vkBindImageMemory(dev, out_img.image, out_img.memory, 0) != VK_SUCCESS) {
        vkFreeMemory(dev, out_img.memory, nullptr);
        vkDestroyImage(dev, out_img.image, nullptr);
        out_img = {};
        return fail(SimErrorCode::kInvalidState, "vkBindImageMemory (external image) failed");
    }

    VkImageViewCreateInfo view_ci{};
    view_ci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view_ci.image = out_img.image;
    view_ci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view_ci.format = format;
    view_ci.subresourceRange.aspectMask = view_aspect;
    view_ci.subresourceRange.baseMipLevel = 0;
    view_ci.subresourceRange.levelCount = 1;
    view_ci.subresourceRange.baseArrayLayer = 0;
    view_ci.subresourceRange.layerCount = 1;

    if (vkCreateImageView(dev, &view_ci, nullptr, &out_img.view) != VK_SUCCESS) {
        vkFreeMemory(dev, out_img.memory, nullptr);
        vkDestroyImage(dev, out_img.image, nullptr);
        out_img = {};
        return fail(SimErrorCode::kInvalidState, "vkCreateImageView (external image) failed");
    }

    VkMemoryGetFdInfoKHR get_fd_info{};
    get_fd_info.sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR;
    get_fd_info.memory = out_img.memory;
    get_fd_info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

    int exported_fd = -1;
    VkResult fd_res = vk.ExtFunctions().vkGetMemoryFdKHR(dev, &get_fd_info, &exported_fd);
    if (fd_res != VK_SUCCESS || exported_fd < 0) {
        vkDestroyImageView(dev, out_img.view, nullptr);
        vkFreeMemory(dev, out_img.memory, nullptr);
        vkDestroyImage(dev, out_img.image, nullptr);
        out_img = {};
        return fail(SimErrorCode::kInvalidState,
                    "vkGetMemoryFdKHR (image) failed (VkResult=" + std::to_string(fd_res) + ")");
    }

    out_img.memory_fd = exported_fd;
    out_img.format = format;
    out_img.width = width;
    out_img.height = height;
    out_img.allocated_bytes = mem_req.size;
    out_img.category = category;
    out_img.dedicated_allocation = true;
    vk.VramTracker().RecordAllocation(category, mem_req.size);
    if (error_code_out) *error_code_out = SimErrorCode::kOk;
    return true;
}

void VulkanExternalInterop::DestroyExportableImage(VulkanContext& vk, ExportedExternalImage& img) {
    ClosePosixFd(img.memory_fd);
    VkDevice dev = vk.Device();
    if (dev == VK_NULL_HANDLE) {
        img = {};
        return;
    }
    if (img.view != VK_NULL_HANDLE) {
        vkDestroyImageView(dev, img.view, nullptr);
        img.view = VK_NULL_HANDLE;
    }
    if (img.image != VK_NULL_HANDLE) {
        vkDestroyImage(dev, img.image, nullptr);
        img.image = VK_NULL_HANDLE;
    }
    if (img.memory != VK_NULL_HANDLE) {
        vkFreeMemory(dev, img.memory, nullptr);
        img.memory = VK_NULL_HANDLE;
        vk.VramTracker().RecordFree(img.category, img.allocated_bytes);
    }
    img.allocated_bytes = 0;
    img.width = 0;
    img.height = 0;
    img.dedicated_allocation = false;
}

bool VulkanExternalInterop::CreateExportableSemaphore(VulkanContext& vk,
                                                      ExportedExternalSemaphore& out_sem,
                                                      SimErrorCode* error_code_out,
                                                      std::string* error_out,
                                                      bool timeline,
                                                      uint64_t initial_value) {
    auto fail = [&](SimErrorCode code, const std::string& msg) {
        if (error_code_out) *error_code_out = code;
        if (error_out) *error_out = msg;
        return false;
    };

    if (!vk.IsInitialized()) {
        return fail(SimErrorCode::kInvalidState, "VulkanContext is not initialized");
    }
    if (!vk.IsExternalSemaphoreFdEnabled() || !vk.ExtFunctions().vkGetSemaphoreFdKHR) {
        return fail(SimErrorCode::kHardwareCapabilityMissing,
                    "VK_KHR_external_semaphore_fd is not enabled on this Vulkan device");
    }
    if (timeline && !vk.Capabilities().timeline_semaphore) {
        return fail(SimErrorCode::kHardwareCapabilityMissing,
                    "Vulkan timelineSemaphore feature is not enabled on this device");
    }

    DestroyExportableSemaphore(vk, out_sem);

    VkDevice dev = vk.Device();

    VkSemaphoreTypeCreateInfo type_ci{};
    type_ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    type_ci.semaphoreType =
        timeline ? VK_SEMAPHORE_TYPE_TIMELINE : VK_SEMAPHORE_TYPE_BINARY;
    type_ci.initialValue = timeline ? initial_value : 0u;

    VkExportSemaphoreCreateInfo export_sem_ci{};
    export_sem_ci.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
    export_sem_ci.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    if (timeline) {
        export_sem_ci.pNext = &type_ci;
    }

    VkSemaphoreCreateInfo sem_ci{};
    sem_ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    sem_ci.pNext = &export_sem_ci;

    if (vkCreateSemaphore(dev, &sem_ci, nullptr, &out_sem.semaphore) != VK_SUCCESS) {
        return fail(SimErrorCode::kInvalidState, "vkCreateSemaphore (external opaque FD) failed");
    }

    VkSemaphoreGetFdInfoKHR get_fd_info{};
    get_fd_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
    get_fd_info.semaphore = out_sem.semaphore;
    get_fd_info.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;

    int exported_fd = -1;
    VkResult fd_res = vk.ExtFunctions().vkGetSemaphoreFdKHR(dev, &get_fd_info, &exported_fd);
    if (fd_res != VK_SUCCESS || exported_fd < 0) {
        vkDestroySemaphore(dev, out_sem.semaphore, nullptr);
        out_sem = {};
        return fail(timeline ? SimErrorCode::kHardwareCapabilityMissing : SimErrorCode::kInvalidState,
                    "vkGetSemaphoreFdKHR failed (VkResult=" + std::to_string(fd_res) + ")");
    }

    out_sem.semaphore_fd = exported_fd;
    out_sem.is_timeline = timeline;
    out_sem.initial_value = timeline ? initial_value : 0u;
    if (error_code_out) *error_code_out = SimErrorCode::kOk;
    return true;
}

void VulkanExternalInterop::DestroyExportableSemaphore(VulkanContext& vk,
                                                       ExportedExternalSemaphore& sem) {
    ClosePosixFd(sem.semaphore_fd);
    VkDevice dev = vk.Device();
    if (dev != VK_NULL_HANDLE && sem.semaphore != VK_NULL_HANDLE) {
        vkDestroySemaphore(dev, sem.semaphore, nullptr);
    }
    sem.semaphore = VK_NULL_HANDLE;
    sem.is_timeline = false;
    sem.initial_value = 0;
}

}  // namespace gs
