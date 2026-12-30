#include "interfaces/cuda/cuda_external_interop.hpp"

#include <cerrno>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <limits>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace gs::cuda {

namespace {

// Minimal CUDA Driver API ABI definitions (zero link-time CUDA dependency; resolved via dlsym).
using CUresult = int;
using CUdevice = int;
using CUcontext = void*;
using CUstream = void*;
using CUexternalMemory = void*;
using CUexternalSemaphore = void*;
using CUmipmappedArray = void*;
using CUarray = void*;
using CUdeviceptr = unsigned long long;

constexpr CUresult kCudaSuccess = 0;
constexpr unsigned int kCuExternalMemoryHandleTypeOpaqueFd = 1;
constexpr unsigned int kCuExternalSemaphoreHandleTypeOpaqueFd = 1;
constexpr unsigned int kCuExternalSemaphoreHandleTypeTimelineSemaphoreFd = 9;
constexpr unsigned int kCuExternalMemoryDedicated = 0x1;
constexpr unsigned int kCuAdFormatUnsignedInt8 = 0x01;
constexpr unsigned int kCudaArray3dSurfaceLdst = 0x02;

struct CuExternalMemoryHandleDesc {
    unsigned int type;
    union {
        int fd;
        struct {
            void* handle;
            const void* name;
        } win32;
        const void* nvSciBufObject;
    } handle;
    unsigned long long size;
    unsigned int flags;
    unsigned int reserved[16];
};

struct CuExternalMemoryBufferDesc {
    unsigned long long offset;
    unsigned long long size;
    unsigned int flags;
    unsigned int reserved[16];
};

struct CuArray3dDescriptor {
    size_t width;
    size_t height;
    size_t depth;
    unsigned int format;
    unsigned int numChannels;
    unsigned int flags;
};

struct CuExternalMemoryMipmappedArrayDesc {
    unsigned long long offset;
    CuArray3dDescriptor arrayDesc;
    unsigned int numLevels;
    unsigned int reserved[16];
};

struct CuExternalSemaphoreHandleDesc {
    unsigned int type;
    union {
        int fd;
        struct {
            void* handle;
            const void* name;
        } win32;
        const void* nvSciSyncObj;
    } handle;
    unsigned int flags;
    unsigned int reserved[16];
};

struct CuExternalSemaphoreSignalParams {
    struct {
        struct {
            unsigned long long value;
        } fence;
        union {
            void* fence;
            unsigned long long reserved;
        } nvSciSync;
        struct {
            unsigned long long key;
        } keyedMutex;
        unsigned int reserved[12];
    } params;
    unsigned int flags;
    unsigned int reserved[16];
};

struct CuExternalSemaphoreWaitParams {
    struct {
        struct {
            unsigned long long value;
        } fence;
        union {
            void* fence;
            unsigned long long reserved;
        } nvSciSync;
        struct {
            unsigned long long key;
            unsigned int timeoutMs;
        } keyedMutex;
        unsigned int reserved[10];
    } params;
    unsigned int flags;
    unsigned int reserved[16];
};

bool IsFdOpen(int fd) {
    return fd >= 0 && ::fcntl(fd, F_GETFD) != -1;
}

unsigned int NumChannelsForPixelFormat(PixelFormat fmt) {
    switch (fmt) {
        case PixelFormat::kRGBA32: return 4u;
        case PixelFormat::kRGB24: return 4u;  // CUDA arrays only support 1, 2, or 4 channels
        case PixelFormat::kNV12:
        case PixelFormat::kYUV420: return 1u;
    }
    return 4u;
}

}  // namespace

struct CudaExternalInteropAdapter::CudaDriverSymbols {
    CUresult (*cuInit)(unsigned int) = nullptr;
    CUresult (*cuDeviceGetCount)(int*) = nullptr;
    CUresult (*cuDeviceGet)(CUdevice*, int) = nullptr;
    CUresult (*cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice) = nullptr;
    CUresult (*cuDevicePrimaryCtxRelease)(CUdevice) = nullptr;
    CUresult (*cuCtxSetCurrent)(CUcontext) = nullptr;
    CUresult (*cuImportExternalMemory)(CUexternalMemory*, const CuExternalMemoryHandleDesc*) = nullptr;
    CUresult (*cuExternalMemoryGetMappedBuffer)(CUdeviceptr*, CUexternalMemory,
                                                const CuExternalMemoryBufferDesc*) = nullptr;
    CUresult (*cuExternalMemoryGetMappedMipmappedArray)(
        CUmipmappedArray*, CUexternalMemory, const CuExternalMemoryMipmappedArrayDesc*) = nullptr;
    CUresult (*cuMipmappedArrayGetLevel)(CUarray*, CUmipmappedArray, unsigned int) = nullptr;
    CUresult (*cuMipmappedArrayDestroy)(CUmipmappedArray) = nullptr;
    CUresult (*cuDestroyExternalMemory)(CUexternalMemory) = nullptr;
    CUresult (*cuMemFree_v2)(CUdeviceptr) = nullptr;
    CUresult (*cuMemcpyDtoH_v2)(void*, CUdeviceptr, size_t) = nullptr;
    CUresult (*cuMemcpyHtoD_v2)(CUdeviceptr, const void*, size_t) = nullptr;
    CUresult (*cuImportExternalSemaphore)(CUexternalSemaphore*,
                                          const CuExternalSemaphoreHandleDesc*) = nullptr;
    CUresult (*cuSignalExternalSemaphoresAsync)(const CUexternalSemaphore*,
                                                const CuExternalSemaphoreSignalParams*,
                                                unsigned int, CUstream) = nullptr;
    CUresult (*cuWaitExternalSemaphoresAsync)(const CUexternalSemaphore*,
                                              const CuExternalSemaphoreWaitParams*,
                                              unsigned int, CUstream) = nullptr;
    CUresult (*cuDestroyExternalSemaphore)(CUexternalSemaphore) = nullptr;
};

CudaExternalInteropAdapter::~CudaExternalInteropAdapter() {
    Shutdown();
}

bool CudaExternalInteropAdapter::EnsureCudaContextCurrentLocked() const {
    if (!cuda_syms_ || !cuda_syms_->cuCtxSetCurrent || !cuda_context_) return false;
    return cuda_syms_->cuCtxSetCurrent(cuda_context_) == kCudaSuccess;
}

bool CudaExternalInteropAdapter::TryLoadCudaDriverLocked(int device_ordinal,
                                                         std::string* diag_out) {
    void* handle = ::dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!handle) {
        if (diag_out) *diag_out = "libcuda.so.1 not found on host (no NVIDIA CUDA driver installed)";
        return false;
    }

    auto* syms = new CudaDriverSymbols();
    auto load_sym = [&](auto& fn, const char* name) -> bool {
        fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(::dlsym(handle, name));
        return fn != nullptr;
    };

    bool ok =
        load_sym(syms->cuInit, "cuInit") &&
        load_sym(syms->cuDeviceGetCount, "cuDeviceGetCount") &&
        load_sym(syms->cuDeviceGet, "cuDeviceGet") &&
        load_sym(syms->cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain") &&
        (load_sym(syms->cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2") ||
         load_sym(syms->cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease")) &&
        load_sym(syms->cuCtxSetCurrent, "cuCtxSetCurrent") &&
        load_sym(syms->cuImportExternalMemory, "cuImportExternalMemory") &&
        load_sym(syms->cuExternalMemoryGetMappedBuffer, "cuExternalMemoryGetMappedBuffer") &&
        load_sym(syms->cuDestroyExternalMemory, "cuDestroyExternalMemory") &&
        load_sym(syms->cuMemFree_v2, "cuMemFree_v2") &&
        load_sym(syms->cuMemcpyDtoH_v2, "cuMemcpyDtoH_v2") &&
        load_sym(syms->cuMemcpyHtoD_v2, "cuMemcpyHtoD_v2") &&
        load_sym(syms->cuImportExternalSemaphore, "cuImportExternalSemaphore") &&
        load_sym(syms->cuSignalExternalSemaphoresAsync, "cuSignalExternalSemaphoresAsync") &&
        load_sym(syms->cuWaitExternalSemaphoresAsync, "cuWaitExternalSemaphoresAsync") &&
        load_sym(syms->cuDestroyExternalSemaphore, "cuDestroyExternalSemaphore");

    // Optional 2D optimal-tiled image mapping symbols (available on CUDA >= 10.0).
    (void)load_sym(syms->cuExternalMemoryGetMappedMipmappedArray,
                   "cuExternalMemoryGetMappedMipmappedArray");
    (void)load_sym(syms->cuMipmappedArrayGetLevel, "cuMipmappedArrayGetLevel");
    (void)load_sym(syms->cuMipmappedArrayDestroy, "cuMipmappedArrayDestroy");

    if (!ok) {
        delete syms;
        ::dlclose(handle);
        if (diag_out) *diag_out = "libcuda.so.1 missing required external memory/semaphore driver symbols";
        return false;
    }

    if (syms->cuInit(0) != kCudaSuccess) {
        delete syms;
        ::dlclose(handle);
        if (diag_out) *diag_out = "cuInit(0) failed (no active NVIDIA GPU driver)";
        return false;
    }

    int dev_count = 0;
    if (syms->cuDeviceGetCount(&dev_count) != kCudaSuccess || dev_count <= 0) {
        delete syms;
        ::dlclose(handle);
        if (diag_out) *diag_out = "No CUDA-capable physical GPU detected";
        return false;
    }

    if (device_ordinal < 0 || device_ordinal >= dev_count) {
        delete syms;
        ::dlclose(handle);
        if (diag_out) *diag_out = "Requested CUDA device ordinal out of range";
        return false;
    }

    CUdevice dev = 0;
    if (syms->cuDeviceGet(&dev, device_ordinal) != kCudaSuccess) {
        delete syms;
        ::dlclose(handle);
        if (diag_out) *diag_out = "Failed to query CUDA device handle";
        return false;
    }

    CUcontext ctx = config_.external_cuda_context;
    bool owns_primary = false;
    if (ctx == nullptr) {
        if (syms->cuDevicePrimaryCtxRetain(&ctx, dev) != kCudaSuccess || ctx == nullptr) {
            delete syms;
            ::dlclose(handle);
            if (diag_out) *diag_out = "Failed to retain CUDA device primary context";
            return false;
        }
        owns_primary = true;
    }
    if (syms->cuCtxSetCurrent(ctx) != kCudaSuccess) {
        if (owns_primary) {
            (void)syms->cuDevicePrimaryCtxRelease(dev);
        }
        delete syms;
        ::dlclose(handle);
        if (diag_out) *diag_out = "Failed to bind CUDA context current";
        return false;
    }

    libcuda_handle_ = handle;
    cuda_syms_ = syms;
    cuda_context_ = ctx;
    cuda_device_ = dev;
    owns_primary_ctx_ = owns_primary;
    cuda_device_count_ = dev_count;
    if (diag_out) {
        *diag_out = owns_primary
                        ? "CUDA Driver API initialized via dlopen(libcuda.so.1) with primary context"
                        : "CUDA Driver API initialized via dlopen(libcuda.so.1) with caller CUcontext";
    }
    return true;
}

void CudaExternalInteropAdapter::UnloadCudaDriverLocked() {
    if (cuda_syms_ && owns_primary_ctx_ && cuda_syms_->cuDevicePrimaryCtxRelease) {
        (void)cuda_syms_->cuDevicePrimaryCtxRelease(cuda_device_);
    }
    cuda_context_ = nullptr;
    owns_primary_ctx_ = false;
    cuda_device_ = 0;
    delete cuda_syms_;
    cuda_syms_ = nullptr;
    if (libcuda_handle_) {
        ::dlclose(libcuda_handle_);
        libcuda_handle_ = nullptr;
    }
    cuda_device_count_ = 0;
}

SimErrorCode CudaExternalInteropAdapter::Initialize(const CudaInteropConfig& config) {
    std::lock_guard<std::mutex> lk(mu_);
    if (backend_ != CudaInteropBackend::kUninitialized) {
        return SimErrorCode::kInvalidState;
    }
    config_ = config;

    std::string diag;
    if (TryLoadCudaDriverLocked(config.cuda_device_ordinal, &diag)) {
        backend_ = CudaInteropBackend::kCudaDriverApi;
        last_message_ = diag;
        return SimErrorCode::kOk;
    }

    if (config.require_physical_cuda) {
        last_message_ = "Physical CUDA GPU required but unavailable: " + diag;
        return SimErrorCode::kHardwareCapabilityMissing;
    }

    if (!config.allow_host_mmap_fallback) {
        last_message_ = "CUDA driver unavailable and host mmap fallback disabled: " + diag;
        return SimErrorCode::kHardwareCapabilityMissing;
    }

    backend_ = CudaInteropBackend::kHostMmapFallback;
    last_message_ = "Activated POSIX OPAQUE_FD mmap host-staging fallback (" + diag + ")";
    return SimErrorCode::kOk;
}

void CudaExternalInteropAdapter::ReleaseMemoryRecordLocked(MemoryRecord& rec) {
    if (rec.mmap_base && rec.mmap_base != MAP_FAILED) {
        ::munmap(rec.mmap_base, rec.mmap_length);
        rec.mmap_base = nullptr;
        rec.host_ptr = nullptr;
        rec.mmap_length = 0;
    }
    if (cuda_syms_ && (rec.cuda_dev_ptr != 0 || rec.cuda_mipmapped_array != nullptr ||
                       rec.cuda_ext_mem != nullptr)) {
        (void)EnsureCudaContextCurrentLocked();
        if (rec.cuda_mipmapped_array != nullptr) {
            if (cuda_syms_->cuMipmappedArrayDestroy) {
                cuda_syms_->cuMipmappedArrayDestroy(rec.cuda_mipmapped_array);
            }
            rec.cuda_mipmapped_array = nullptr;
            rec.cuda_array_level0 = nullptr;
        }
        if (rec.cuda_dev_ptr != 0) {
            cuda_syms_->cuMemFree_v2(rec.cuda_dev_ptr);
            rec.cuda_dev_ptr = 0;
        }
        if (rec.cuda_ext_mem != nullptr) {
            cuda_syms_->cuDestroyExternalMemory(rec.cuda_ext_mem);
            rec.cuda_ext_mem = nullptr;
        }
    }
    if (rec.owned_fd >= 0) {
        ::close(rec.owned_fd);
        rec.owned_fd = -1;
    }
}

void CudaExternalInteropAdapter::ReleaseSemaphoreRecordLocked(SemaphoreRecord& rec) {
    if (cuda_syms_ && rec.cuda_ext_sem != nullptr) {
        (void)EnsureCudaContextCurrentLocked();
        cuda_syms_->cuDestroyExternalSemaphore(rec.cuda_ext_sem);
        rec.cuda_ext_sem = nullptr;
    }
    if (rec.owned_fd >= 0) {
        ::close(rec.owned_fd);
        rec.owned_fd = -1;
    }
}

void CudaExternalInteropAdapter::Shutdown() {
    std::lock_guard<std::mutex> lk(mu_);
    if (cuda_syms_ && cuda_context_) {
        (void)EnsureCudaContextCurrentLocked();
    }
    for (auto& kv : memories_) {
        ReleaseMemoryRecordLocked(kv.second);
    }
    memories_.clear();
    lease_id_to_import_id_.clear();

    for (auto& kv : semaphores_) {
        ReleaseSemaphoreRecordLocked(kv.second);
    }
    semaphores_.clear();

    UnloadCudaDriverLocked();
    backend_ = CudaInteropBackend::kUninitialized;
}

bool CudaExternalInteropAdapter::IsInitialized() const {
    std::lock_guard<std::mutex> lk(mu_);
    return backend_ != CudaInteropBackend::kUninitialized;
}

CudaInteropBackend CudaExternalInteropAdapter::ActiveBackend() const {
    std::lock_guard<std::mutex> lk(mu_);
    return backend_;
}

CudaInteropDiagnostics CudaExternalInteropAdapter::GetDiagnostics() const {
    std::lock_guard<std::mutex> lk(mu_);
    CudaInteropDiagnostics d;
    d.active_backend = backend_;
    d.libcuda_loaded = (libcuda_handle_ != nullptr);
    d.uses_primary_context = owns_primary_ctx_;
    d.uses_external_context = (cuda_context_ != nullptr && !owns_primary_ctx_);
    d.supports_mipmapped_array_import =
        (cuda_syms_ != nullptr && cuda_syms_->cuExternalMemoryGetMappedMipmappedArray != nullptr &&
         cuda_syms_->cuMipmappedArrayDestroy != nullptr);
    d.cuda_device_count = cuda_device_count_;
    d.active_memory_imports = memories_.size();
    d.active_semaphore_imports = semaphores_.size();
    d.total_imports = total_imports_;
    d.total_releases = total_releases_;
    d.last_message = last_message_;
    return d;
}

SimErrorCode CudaExternalInteropAdapter::ImportExternalMemory(
    const ExternalMemoryFdHandle& handle, uint64_t* import_id_out) {
    if (!import_id_out || !handle.IsValid()) {
        return SimErrorCode::kInvalidArgument;
    }
    if (handle.offset_bytes > std::numeric_limits<size_t>::max() - handle.size_bytes) {
        return SimErrorCode::kInvalidArgument;
    }
    if (!IsFdOpen(handle.fd)) {
        return SimErrorCode::kInvalidArgument;
    }

    std::lock_guard<std::mutex> lk(mu_);
    if (backend_ == CudaInteropBackend::kUninitialized) {
        return SimErrorCode::kInvalidState;
    }
    if (lease_id_to_import_id_.count(handle.lease.lease_id) > 0) {
        return SimErrorCode::kRoleConflict;
    }

    // Validate backing size when FD refers to a regular file / memfd / shm object (overflow-safe).
    struct stat st{};
    if (::fstat(handle.fd, &st) != 0) {
        return SimErrorCode::kInvalidArgument;
    }
    if (S_ISREG(st.st_mode)) {
        if (st.st_size < 0 ||
            handle.offset_bytes > static_cast<size_t>(st.st_size) ||
            handle.size_bytes > static_cast<size_t>(st.st_size) - handle.offset_bytes) {
            return SimErrorCode::kInvalidArgument;
        }
    }

    int dup_fd = ::fcntl(handle.fd, F_DUPFD_CLOEXEC, 0);
    if (dup_fd < 0) {
        return SimErrorCode::kInvalidState;
    }

    MemoryRecord rec;
    rec.import_id = next_import_id_++;
    rec.lease = handle.lease;
    rec.holder_id = handle.holder_id;
    rec.size_bytes = handle.size_bytes;
    rec.offset_bytes = handle.offset_bytes;
    rec.is_optimal_image = handle.is_optimal_image;
    rec.owned_fd = dup_fd;

    bool imported_via_cuda = false;
    if (backend_ == CudaInteropBackend::kCudaDriverApi) {
        if (!EnsureCudaContextCurrentLocked()) {
            ::close(dup_fd);
            return SimErrorCode::kInvalidState;
        }
        CuExternalMemoryHandleDesc hdesc{};
        hdesc.type = kCuExternalMemoryHandleTypeOpaqueFd;
        hdesc.handle.fd = dup_fd;
        hdesc.size = handle.offset_bytes + handle.size_bytes;
        hdesc.flags = (handle.dedicated_allocation || handle.is_optimal_image)
                          ? kCuExternalMemoryDedicated
                          : 0u;

        CUexternalMemory ext_mem = nullptr;
        if (cuda_syms_->cuImportExternalMemory(&ext_mem, &hdesc) == kCudaSuccess) {
            // Per CUDA spec, successful cuImportExternalMemory assumes ownership of the FD.
            rec.owned_fd = -1;
            rec.cuda_ext_mem = ext_mem;

            if (handle.is_optimal_image && handle.width > 0 && handle.height > 0) {
                if (!cuda_syms_->cuExternalMemoryGetMappedMipmappedArray ||
                    !cuda_syms_->cuMipmappedArrayDestroy) {
                    ReleaseMemoryRecordLocked(rec);
                    return SimErrorCode::kHardwareCapabilityMissing;
                }
                CuExternalMemoryMipmappedArrayDesc mdesc{};
                mdesc.offset = handle.offset_bytes;
                mdesc.arrayDesc.width = handle.width;
                mdesc.arrayDesc.height = handle.height;
                mdesc.arrayDesc.depth = 0;
                mdesc.arrayDesc.format = kCuAdFormatUnsignedInt8;
                mdesc.arrayDesc.numChannels = NumChannelsForPixelFormat(handle.pixel_format);
                mdesc.arrayDesc.flags = kCudaArray3dSurfaceLdst;
                mdesc.numLevels = handle.mip_levels > 0 ? handle.mip_levels : 1u;

                CUmipmappedArray mip_arr = nullptr;
                if (cuda_syms_->cuExternalMemoryGetMappedMipmappedArray(&mip_arr, ext_mem,
                                                                        &mdesc) != kCudaSuccess) {
                    ReleaseMemoryRecordLocked(rec);
                    return SimErrorCode::kInvalidState;
                }
                rec.cuda_mipmapped_array = mip_arr;
                if (cuda_syms_->cuMipmappedArrayGetLevel) {
                    CUarray lvl0 = nullptr;
                    if (cuda_syms_->cuMipmappedArrayGetLevel(&lvl0, mip_arr, 0u) == kCudaSuccess) {
                        rec.cuda_array_level0 = lvl0;
                    }
                }
            } else {
                CuExternalMemoryBufferDesc bdesc{};
                bdesc.offset = handle.offset_bytes;
                bdesc.size = handle.size_bytes;
                bdesc.flags = 0;

                CUdeviceptr dev_ptr = 0;
                if (cuda_syms_->cuExternalMemoryGetMappedBuffer(&dev_ptr, ext_mem, &bdesc) !=
                    kCudaSuccess) {
                    ReleaseMemoryRecordLocked(rec);
                    return SimErrorCode::kInvalidState;
                }
                rec.cuda_dev_ptr = dev_ptr;
            }
            rec.backend = CudaInteropBackend::kCudaDriverApi;
            imported_via_cuda = true;
        } else {
            // Non-GPU FDs (e.g., POSIX memfd / SHM) are rejected by cuImportExternalMemory;
            // fall back per-handle to host mmap staging only when explicitly permitted.
            if (config_.require_physical_cuda || !config_.allow_host_mmap_fallback) {
                if (IsFdOpen(dup_fd)) {
                    ::close(dup_fd);
                }
                return SimErrorCode::kInvalidState;
            }
            if (IsFdOpen(dup_fd)) {
                ::close(dup_fd);
            }
            dup_fd = ::fcntl(handle.fd, F_DUPFD_CLOEXEC, 0);
            if (dup_fd < 0) {
                return SimErrorCode::kInvalidState;
            }
            rec.owned_fd = dup_fd;
        }
    }

    if (!imported_via_cuda) {
        // Host mmap zero-copy staging fallback (page-aligned offset).
        long page_sz = ::sysconf(_SC_PAGESIZE);
        size_t page = page_sz > 0 ? static_cast<size_t>(page_sz) : 4096u;
        size_t aligned_off = (handle.offset_bytes / page) * page;
        size_t delta = handle.offset_bytes - aligned_off;
        if (delta > std::numeric_limits<size_t>::max() - handle.size_bytes) {
            ::close(dup_fd);
            return SimErrorCode::kInvalidArgument;
        }
        size_t map_len = delta + handle.size_bytes;

        void* mapped = ::mmap(nullptr, map_len, PROT_READ | PROT_WRITE, MAP_SHARED,
                              dup_fd, static_cast<off_t>(aligned_off));
        if (mapped == MAP_FAILED) {
            mapped = ::mmap(nullptr, map_len, PROT_READ, MAP_SHARED,
                            dup_fd, static_cast<off_t>(aligned_off));
        }
        if (mapped == MAP_FAILED) {
            ::close(dup_fd);
            return SimErrorCode::kInvalidState;
        }
        rec.mmap_base = mapped;
        rec.mmap_length = map_len;
        rec.host_ptr = static_cast<uint8_t*>(mapped) + delta;
        rec.backend = CudaInteropBackend::kHostMmapFallback;
    }

    uint64_t id = rec.import_id;
    lease_id_to_import_id_[rec.lease.lease_id] = id;
    memories_.emplace(id, std::move(rec));
    total_imports_++;
    *import_id_out = id;
    return SimErrorCode::kOk;
}

SimErrorCode CudaExternalInteropAdapter::GetImportedMemoryInfo(
    uint64_t import_id, ImportedMemoryInfo* info_out) const {
    if (!info_out) return SimErrorCode::kInvalidArgument;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = memories_.find(import_id);
    if (it == memories_.end()) return SimErrorCode::kNotFound;

    const auto& r = it->second;
    info_out->import_id = r.import_id;
    info_out->lease = r.lease;
    info_out->holder_id = r.holder_id;
    info_out->size_bytes = r.size_bytes;
    info_out->offset_bytes = r.offset_bytes;
    info_out->backend = r.backend;
    info_out->cuda_device_ptr = r.cuda_dev_ptr;
    info_out->cuda_mipmapped_array = r.cuda_mipmapped_array;
    info_out->cuda_array_level0 = r.cuda_array_level0;
    info_out->is_optimal_image = r.is_optimal_image;
    info_out->host_mapped_ptr = r.host_ptr;
    info_out->fd_valid = (r.backend == CudaInteropBackend::kCudaDriverApi)
                             ? (r.cuda_ext_mem != nullptr)
                             : IsFdOpen(r.owned_fd);
    return SimErrorCode::kOk;
}

SimErrorCode CudaExternalInteropAdapter::GetZeroCopyHostPointer(
    uint64_t import_id, const void** ptr_out, size_t* size_out) const {
    if (!ptr_out || !size_out) return SimErrorCode::kInvalidArgument;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = memories_.find(import_id);
    if (it == memories_.end()) return SimErrorCode::kNotFound;
    if (!it->second.host_ptr) return SimErrorCode::kHardwareCapabilityMissing;
    *ptr_out = it->second.host_ptr;
    *size_out = it->second.size_bytes;
    return SimErrorCode::kOk;
}

SimErrorCode CudaExternalInteropAdapter::ReadbackMemory(
    uint64_t import_id, void* dst, size_t bytes, size_t offset) const {
    if (!dst || bytes == 0) return SimErrorCode::kInvalidArgument;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = memories_.find(import_id);
    if (it == memories_.end()) return SimErrorCode::kNotFound;

    const auto& r = it->second;
    if (offset > r.size_bytes || bytes > r.size_bytes - offset) {
        return SimErrorCode::kInvalidArgument;
    }

    if (r.backend == CudaInteropBackend::kCudaDriverApi) {
        if (!cuda_syms_ || r.cuda_dev_ptr == 0 || !EnsureCudaContextCurrentLocked()) {
            return SimErrorCode::kInvalidState;
        }
        if (cuda_syms_->cuMemcpyDtoH_v2(dst, r.cuda_dev_ptr + offset, bytes) != kCudaSuccess) {
            return SimErrorCode::kInvalidState;
        }
        return SimErrorCode::kOk;
    }

    if (!r.host_ptr) return SimErrorCode::kInvalidState;
    std::memcpy(dst, static_cast<const uint8_t*>(r.host_ptr) + offset, bytes);
    return SimErrorCode::kOk;
}

SimErrorCode CudaExternalInteropAdapter::WriteMemory(
    uint64_t import_id, const void* src, size_t bytes, size_t offset) {
    if (!src || bytes == 0) return SimErrorCode::kInvalidArgument;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = memories_.find(import_id);
    if (it == memories_.end()) return SimErrorCode::kNotFound;

    auto& r = it->second;
    if (offset > r.size_bytes || bytes > r.size_bytes - offset) {
        return SimErrorCode::kInvalidArgument;
    }

    if (r.backend == CudaInteropBackend::kCudaDriverApi) {
        if (!cuda_syms_ || r.cuda_dev_ptr == 0 || !EnsureCudaContextCurrentLocked()) {
            return SimErrorCode::kInvalidState;
        }
        if (cuda_syms_->cuMemcpyHtoD_v2(r.cuda_dev_ptr + offset, src, bytes) != kCudaSuccess) {
            return SimErrorCode::kInvalidState;
        }
        return SimErrorCode::kOk;
    }

    if (!r.host_ptr) return SimErrorCode::kInvalidState;
    std::memcpy(static_cast<uint8_t*>(r.host_ptr) + offset, src, bytes);
    return SimErrorCode::kOk;
}

SimErrorCode CudaExternalInteropAdapter::ReleaseExternalMemory(
    uint64_t import_id, const BufferLease& expected_lease) {
    BufferLease lease_to_release{};
    std::string holder_to_release;
    BufferLeasePoolManager* pool = nullptr;
    bool mark_hw_done = false;
    bool release_pool_lease = false;

    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = memories_.find(import_id);
        if (it == memories_.end()) return SimErrorCode::kNotFound;

        if (!(it->second.lease == expected_lease)) {
            return SimErrorCode::kUnauthorized;
        }

        lease_to_release = it->second.lease;
        holder_to_release = it->second.holder_id;
        pool = config_.lease_pool;
        mark_hw_done = config_.mark_hw_done_on_release;
        release_pool_lease = config_.release_pool_lease_on_release;

        lease_id_to_import_id_.erase(it->second.lease.lease_id);
        ReleaseMemoryRecordLocked(it->second);
        memories_.erase(it);
        total_releases_++;
    }

    if (pool) {
        if (mark_hw_done) {
            (void)pool->MarkHardwareDone(lease_to_release.run_batch,
                                         lease_to_release.pool_id,
                                         lease_to_release.slot_index,
                                         lease_to_release.generation);
        }
        if (release_pool_lease) {
            (void)pool->ReleaseLease(lease_to_release, holder_to_release);
        }
    }
    return SimErrorCode::kOk;
}

SimErrorCode CudaExternalInteropAdapter::ImportExternalSemaphore(
    const ExternalSemaphoreFdHandle& handle, uint64_t* sem_id_out) {
    if (!sem_id_out || !handle.IsValid() || !IsFdOpen(handle.fd)) {
        return SimErrorCode::kInvalidArgument;
    }

    std::lock_guard<std::mutex> lk(mu_);
    if (backend_ == CudaInteropBackend::kUninitialized) {
        return SimErrorCode::kInvalidState;
    }

    int dup_fd = ::fcntl(handle.fd, F_DUPFD_CLOEXEC, 0);
    if (dup_fd < 0) return SimErrorCode::kInvalidState;

    SemaphoreRecord rec;
    rec.sem_id = next_sem_id_++;
    rec.owned_fd = dup_fd;
    rec.is_timeline = handle.is_timeline;
    rec.value = handle.initial_value;

    bool imported_via_cuda = false;
    if (backend_ == CudaInteropBackend::kCudaDriverApi) {
        if (!EnsureCudaContextCurrentLocked()) {
            ::close(dup_fd);
            return SimErrorCode::kInvalidState;
        }
        CuExternalSemaphoreHandleDesc desc{};
        desc.type = handle.is_timeline ? kCuExternalSemaphoreHandleTypeTimelineSemaphoreFd
                                       : kCuExternalSemaphoreHandleTypeOpaqueFd;
        desc.handle.fd = dup_fd;
        desc.flags = 0;

        CUexternalSemaphore sem = nullptr;
        if (cuda_syms_->cuImportExternalSemaphore(&sem, &desc) == kCudaSuccess) {
            rec.owned_fd = -1;
            rec.cuda_ext_sem = sem;
            rec.backend = CudaInteropBackend::kCudaDriverApi;
            imported_via_cuda = true;
        } else {
            if (config_.require_physical_cuda || !config_.allow_host_mmap_fallback) {
                if (IsFdOpen(dup_fd)) {
                    ::close(dup_fd);
                }
                return SimErrorCode::kInvalidState;
            }
            if (IsFdOpen(dup_fd)) {
                ::close(dup_fd);
            }
            dup_fd = ::fcntl(handle.fd, F_DUPFD_CLOEXEC, 0);
            if (dup_fd < 0) {
                return SimErrorCode::kInvalidState;
            }
            rec.owned_fd = dup_fd;
        }
    }
    if (!imported_via_cuda) {
        rec.backend = CudaInteropBackend::kHostMmapFallback;
    }

    uint64_t id = rec.sem_id;
    semaphores_.emplace(id, std::move(rec));
    *sem_id_out = id;
    return SimErrorCode::kOk;
}

SimErrorCode CudaExternalInteropAdapter::SignalExternalSemaphore(uint64_t sem_id,
                                                                 uint64_t value,
                                                                 void* cuda_stream) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = semaphores_.find(sem_id);
    if (it == semaphores_.end()) return SimErrorCode::kNotFound;

    auto& r = it->second;
    if (r.backend == CudaInteropBackend::kCudaDriverApi) {
        if (!EnsureCudaContextCurrentLocked()) {
            return SimErrorCode::kInvalidState;
        }
        CuExternalSemaphoreSignalParams params{};
        if (r.is_timeline) params.params.fence.value = value;
        CUexternalSemaphore sem = r.cuda_ext_sem;
        if (cuda_syms_->cuSignalExternalSemaphoresAsync(&sem, &params, 1, cuda_stream) !=
            kCudaSuccess) {
            return SimErrorCode::kInvalidState;
        }
        r.value = value;
        return SimErrorCode::kOk;
    }

    (void)cuda_stream;
    // Host fallback: signal eventfd (increment counter) and track timeline value.
    uint64_t inc = (value > 0) ? value : 1u;
    ssize_t wr = ::write(r.owned_fd, &inc, sizeof(inc));
    if (wr != static_cast<ssize_t>(sizeof(inc)) && errno != EAGAIN) {
        return SimErrorCode::kInvalidState;
    }
    if (r.is_timeline) {
        if (value > r.value) r.value = value;
    } else {
        r.value += inc;
    }
    return SimErrorCode::kOk;
}

SimErrorCode CudaExternalInteropAdapter::WaitExternalSemaphore(uint64_t sem_id,
                                                               uint64_t expected_value,
                                                               void* cuda_stream) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = semaphores_.find(sem_id);
    if (it == semaphores_.end()) return SimErrorCode::kNotFound;

    auto& r = it->second;
    if (r.backend == CudaInteropBackend::kCudaDriverApi) {
        if (!EnsureCudaContextCurrentLocked()) {
            return SimErrorCode::kInvalidState;
        }
        CuExternalSemaphoreWaitParams params{};
        if (r.is_timeline) params.params.fence.value = expected_value;
        CUexternalSemaphore sem = r.cuda_ext_sem;
        if (cuda_syms_->cuWaitExternalSemaphoresAsync(&sem, &params, 1, cuda_stream) !=
            kCudaSuccess) {
            return SimErrorCode::kInvalidState;
        }
        return SimErrorCode::kOk;
    }

    (void)cuda_stream;
    if (r.is_timeline) {
        if (r.value >= expected_value) return SimErrorCode::kOk;
        // Drain any eventfd update pushed externally.
        uint64_t v = 0;
        ssize_t rd = ::read(r.owned_fd, &v, sizeof(v));
        if (rd == static_cast<ssize_t>(sizeof(v))) {
            r.value += v;
        }
        return (r.value >= expected_value) ? SimErrorCode::kOk : SimErrorCode::kInputNotReady;
    }

    uint64_t v = 0;
    ssize_t rd = ::read(r.owned_fd, &v, sizeof(v));
    if (rd == static_cast<ssize_t>(sizeof(v)) && v > 0) {
        r.value = 0;
        return SimErrorCode::kOk;
    }
    return SimErrorCode::kInputNotReady;
}

SimErrorCode CudaExternalInteropAdapter::ReleaseExternalSemaphore(uint64_t sem_id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = semaphores_.find(sem_id);
    if (it == semaphores_.end()) return SimErrorCode::kNotFound;
    ReleaseSemaphoreRecordLocked(it->second);
    semaphores_.erase(it);
    return SimErrorCode::kOk;
}

int CudaExternalInteropAdapter::CreateMemfdBacking(size_t size_bytes, const std::string& name) {
    if (size_bytes == 0) return -1;
    int fd = ::memfd_create(name.c_str(), MFD_CLOEXEC);
    if (fd < 0) return -1;
    if (::ftruncate(fd, static_cast<off_t>(size_bytes)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

int CudaExternalInteropAdapter::CreateEventfdSemaphore(uint64_t initial_value) {
    return ::eventfd(static_cast<unsigned int>(initial_value), EFD_CLOEXEC | EFD_NONBLOCK);
}

}  // namespace gs::cuda
