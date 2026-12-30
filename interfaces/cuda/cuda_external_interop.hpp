#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "engine/core/types/common_types.hpp"
#include "interfaces/shared_memory/buffer_lease_pool.hpp"

namespace gs::cuda {

// Linux VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT compatible handle contract.
struct ExternalMemoryFdHandle {
    int fd = -1;
    size_t size_bytes = 0;
    size_t offset_bytes = 0;
    BufferLease lease{};
    std::string holder_id;
    bool dedicated_allocation = false;
    bool is_optimal_image = false;
    uint32_t mip_levels = 1;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t stride_bytes = 0;
    PixelFormat pixel_format = PixelFormat::kRGBA32;

    bool IsValid() const {
        return fd >= 0 && size_bytes > 0 && lease.IsValid();
    }
};

// Linux VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT / eventfd compatible handle contract.
struct ExternalSemaphoreFdHandle {
    int fd = -1;
    bool is_timeline = false;
    uint64_t initial_value = 0;

    bool IsValid() const { return fd >= 0; }
};

enum class CudaInteropBackend : uint8_t {
    kUninitialized = 0,
    kCudaDriverApi = 1,
    kHostMmapFallback = 2,
};

struct CudaInteropConfig {
    bool require_physical_cuda = false;
    bool allow_host_mmap_fallback = true;
    int cuda_device_ordinal = 0;
    // Optional caller-provided CUcontext (opaque void* to keep zero CUDA header dependency).
    // When null, CudaExternalInteropAdapter retains the device primary context via
    // cuDevicePrimaryCtxRetain (compatible with PyTorch / TensorRT / CUDA Runtime).
    void* external_cuda_context = nullptr;
    BufferLeasePoolManager* lease_pool = nullptr;
    bool mark_hw_done_on_release = false;
    bool release_pool_lease_on_release = false;
};

struct ImportedMemoryInfo {
    uint64_t import_id = 0;
    BufferLease lease{};
    std::string holder_id;
    size_t size_bytes = 0;
    size_t offset_bytes = 0;
    CudaInteropBackend backend = CudaInteropBackend::kUninitialized;
    uint64_t cuda_device_ptr = 0;
    void* cuda_mipmapped_array = nullptr;
    void* cuda_array_level0 = nullptr;
    bool is_optimal_image = false;
    const void* host_mapped_ptr = nullptr;
    bool fd_valid = false;
};

struct CudaInteropDiagnostics {
    CudaInteropBackend active_backend = CudaInteropBackend::kUninitialized;
    bool libcuda_loaded = false;
    bool uses_primary_context = false;
    bool uses_external_context = false;
    bool supports_mipmapped_array_import = false;
    int cuda_device_count = 0;
    size_t active_memory_imports = 0;
    size_t active_semaphore_imports = 0;
    uint64_t total_imports = 0;
    uint64_t total_releases = 0;
    std::string last_message;
};

// Vulkan <-> CUDA External Memory / Semaphore Interop Adapter.
// Dynamically probes libcuda.so.1 via dlopen/dlsym so gs-sim carries ZERO link-time CUDA
// dependency while seamlessly activating real CUDA Driver API external memory import on
// NVIDIA Linux hosts, and providing mmap host-staging zero-copy verification fallback on
// CPU-only / non-CUDA hosts.
class CudaExternalInteropAdapter {
public:
    CudaExternalInteropAdapter() = default;
    ~CudaExternalInteropAdapter();

    CudaExternalInteropAdapter(const CudaExternalInteropAdapter&) = delete;
    CudaExternalInteropAdapter& operator=(const CudaExternalInteropAdapter&) = delete;

    // Initialize adapter. Returns kHardwareCapabilityMissing if require_physical_cuda is true
    // and no physical NVIDIA CUDA driver/device is available on the host.
    SimErrorCode Initialize(const CudaInteropConfig& config = {});
    void Shutdown();

    bool IsInitialized() const;
    CudaInteropBackend ActiveBackend() const;
    CudaInteropDiagnostics GetDiagnostics() const;

    // Import an OPAQUE_FD external memory handle bound to a valid BufferLease.
    // Duplicates the FD internally (FD_CLOEXEC) so caller and adapter lifecycles remain decoupled.
    SimErrorCode ImportExternalMemory(const ExternalMemoryFdHandle& handle,
                                      uint64_t* import_id_out);

    // Inspect an imported external memory binding.
    SimErrorCode GetImportedMemoryInfo(uint64_t import_id, ImportedMemoryInfo* info_out) const;

    // Direct zero-copy mapped host pointer (available in kHostMmapFallback mode).
    SimErrorCode GetZeroCopyHostPointer(uint64_t import_id,
                                        const void** ptr_out,
                                        size_t* size_out) const;

    // Read bytes from the imported external memory (zero-copy mmap read or cuMemcpyDtoH).
    SimErrorCode ReadbackMemory(uint64_t import_id,
                                void* dst,
                                size_t bytes,
                                size_t offset = 0) const;

    // Write bytes into the imported external memory (for staging verification / cuMemcpyHtoD).
    SimErrorCode WriteMemory(uint64_t import_id,
                             const void* src,
                             size_t bytes,
                             size_t offset = 0);

    // Release imported memory; verifies expected_lease matches the bound BufferLease.
    SimErrorCode ReleaseExternalMemory(uint64_t import_id, const BufferLease& expected_lease);

    // External semaphore FD import / signal / wait / release.
    // cuda_stream is an opaque CUstream (void*, defaulting to nullptr / legacy default stream).
    SimErrorCode ImportExternalSemaphore(const ExternalSemaphoreFdHandle& handle,
                                         uint64_t* sem_id_out);
    SimErrorCode SignalExternalSemaphore(uint64_t sem_id,
                                         uint64_t value = 1,
                                         void* cuda_stream = nullptr);
    SimErrorCode WaitExternalSemaphore(uint64_t sem_id,
                                       uint64_t expected_value = 1,
                                       void* cuda_stream = nullptr);
    SimErrorCode ReleaseExternalSemaphore(uint64_t sem_id);

    // Linux utility helpers for staging tests (memfd_create + ftruncate, eventfd).
    static int CreateMemfdBacking(size_t size_bytes, const std::string& name = "gs_ext_mem");
    static int CreateEventfdSemaphore(uint64_t initial_value = 0);

private:
    struct MemoryRecord {
        uint64_t import_id = 0;
        BufferLease lease{};
        std::string holder_id;
        size_t size_bytes = 0;
        size_t offset_bytes = 0;
        CudaInteropBackend backend = CudaInteropBackend::kUninitialized;
        int owned_fd = -1;
        void* mmap_base = nullptr;
        size_t mmap_length = 0;
        void* host_ptr = nullptr;
        void* cuda_ext_mem = nullptr;
        uint64_t cuda_dev_ptr = 0;
        void* cuda_mipmapped_array = nullptr;
        void* cuda_array_level0 = nullptr;
        bool is_optimal_image = false;
    };

    struct SemaphoreRecord {
        uint64_t sem_id = 0;
        CudaInteropBackend backend = CudaInteropBackend::kUninitialized;
        int owned_fd = -1;
        bool is_timeline = false;
        uint64_t value = 0;
        void* cuda_ext_sem = nullptr;
    };

    struct CudaDriverSymbols;

    bool TryLoadCudaDriverLocked(int device_ordinal, std::string* diag_out);
    bool EnsureCudaContextCurrentLocked() const;
    void ReleaseMemoryRecordLocked(MemoryRecord& rec);
    void ReleaseSemaphoreRecordLocked(SemaphoreRecord& rec);
    void UnloadCudaDriverLocked();

    mutable std::mutex mu_;
    CudaInteropConfig config_{};
    CudaInteropBackend backend_ = CudaInteropBackend::kUninitialized;
    void* libcuda_handle_ = nullptr;
    CudaDriverSymbols* cuda_syms_ = nullptr;
    void* cuda_context_ = nullptr;
    int cuda_device_ = 0;
    bool owns_primary_ctx_ = false;
    int cuda_device_count_ = 0;

    uint64_t next_import_id_ = 1;
    uint64_t next_sem_id_ = 1;
    uint64_t total_imports_ = 0;
    uint64_t total_releases_ = 0;
    std::string last_message_;

    std::map<uint64_t, MemoryRecord> memories_;
    std::map<uint64_t, uint64_t> lease_id_to_import_id_;
    std::map<uint64_t, SemaphoreRecord> semaphores_;
};

}  // namespace gs::cuda
