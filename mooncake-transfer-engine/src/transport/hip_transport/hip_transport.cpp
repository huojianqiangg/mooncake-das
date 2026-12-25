// Copyright(C) 2025 Advanced Micro Devices, Inc. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Modified by Hygon Information Technology Co., Ltd., 2026.

#include "transport/hip_transport/hip_transport.h"

#include <glog/logging.h>

#include <algorithm>
#include <cstdlib>
#include <cstddef>
#include <cstdint>
#include <cerrno>
#include <cstring>
#include <unistd.h>
#include <sys/syscall.h>

#include "batch_lookup.h"
#include "common.h"
#include "common/serialization.h"
#include "config.h"
#include "hip_device_guard.h"
#include "transfer_metadata.h"
#include "transport/transport.h"
#ifdef USE_HYGON
#if USE_FAKE_HIP_RPC
// hipFabricHandle_t is already provided by hip_runtime.h on DTK; only stub the
// Hygon RPC entry points that may be unavailable without hylink.
struct hipFabricHandle_t {
    unsigned char reserved[64];
};

static hipError_t hipHsaExtRpcMemoryCreate(void* addr, size_t length,
                                           hipFabricHandle_t* handle) {
    (void)addr;
    (void)length;
    (void)handle;
    LOG(ERROR) << "HipTransport: hipHsaExtRpcMemoryCreate is unavailable in "
                  "the current HIP driver";
    return hipErrorNotSupported;
}

static hipError_t hipHsaExtRpcMemoryAttachDevice(const hipFabricHandle_t* handle,
                                                 size_t num_devices,
                                                 int* devices,
                                                 void** shm_addr) {
    (void)handle;
    (void)num_devices;
    (void)devices;
    (void)shm_addr;
    LOG(ERROR) << "HipTransport: hipHsaExtRpcMemoryAttachDevice is "
                  "unavailable in the current HIP driver";
    return hipErrorNotSupported;
}

static hipError_t hipHsaExtRpcMemoryDetach(void* shm_addr) {
    (void)shm_addr;
    LOG(ERROR) << "HipTransport: hipHsaExtRpcMemoryDetach is unavailable in "
                  "the current HIP driver";
    return hipErrorNotSupported;
}
#else
#include "hip/hip_hsa_ext.h"
#endif
#include <fstream>
#include <mutex>
#endif

namespace mooncake {

// Pool configuration constants
// These can be overridden via environment variables:
// - MC_HIP_NUM_STREAMS: number of HIP streams per device
// - MC_HIP_NUM_EVENTS: number of HIP events per device
constexpr int kDefaultNumStreams = 64;
constexpr int kDefaultNumEvents = 64;
#ifdef USE_HYGON
constexpr int kAlignment = 2ULL * 1024 * 1024;  // 2MB
#endif

#ifndef USE_HYGON
// HIP-specific type aliases
constexpr auto HIPX_MEM_HANDLE_TYPE_FABRIC =
    hipMemHandleTypePosixFileDescriptor;

struct hipxFabricHandle {
    int fd;
    int pid;
};

// RAII wrapper for file descriptor management
struct FdGuard {
    int fd = -1;
    explicit FdGuard(int fd_val) : fd(fd_val) {}
    ~FdGuard() {
        if (fd != -1) {
            close(fd);
        }
    }
    // Disable copy/move
    FdGuard(const FdGuard&) = delete;
    FdGuard& operator=(const FdGuard&) = delete;
    FdGuard(FdGuard&&) = delete;
    FdGuard& operator=(FdGuard&&) = delete;
};
#endif

static bool checkHip(hipError_t result, const char* message) {
    if (result != hipSuccess) {
        LOG(ERROR) << message << " (Error code: " << result << " - "
                   << hipGetErrorString(result) << ")";
        return false;
    }
    return true;
}

#ifndef USE_HYGON
// Wrapper around hipMemImportFromShareableHandle to handle ROCm version
// differences. In ROCm 7.1+, the signature was changed:
// the second argument is (void*)(uintptr_t)fd instead of a pointer to the fd
static hipError_t importFromShareableHandle(
    hipMemGenericAllocationHandle_t* handle, hipxFabricHandle* export_handle) {
    static const int runtime_version = []() {
        int version = 0;
        if (!checkHip(hipRuntimeGetVersion(&version),
                      "HipTransport: hipRuntimeGetVersion failed")) {
            return -1;
        }
        return version;
    }();

    if (runtime_version < 0) {
        return hipErrorInvalidValue;
    }

    if (runtime_version >= 70100000) {
        return hipMemImportFromShareableHandle(
            handle, (void*)(uintptr_t)export_handle->fd,
            HIPX_MEM_HANDLE_TYPE_FABRIC);
    } else {
        return hipMemImportFromShareableHandle(handle, export_handle,
                                               HIPX_MEM_HANDLE_TYPE_FABRIC);
    }
}

static int open_fd(const hipxFabricHandle& export_handle) {
    int fd = export_handle.fd;
    int pid = export_handle.pid;

    int pid_fd = (int)syscall(__NR_pidfd_open, pid, 0);
    if (pid_fd == -1) {
        LOG(ERROR) << "HIPTransport: pidfd_open error: " << strerror(errno)
                   << " ( " << pid << " " << fd << ")";
        return -1;
    }

    int open_fd = (int)syscall(__NR_pidfd_getfd, pid_fd, fd, 0);
    if (open_fd == -1) {
        LOG(ERROR) << "HIPTransport: pidfd_getfd error: " << strerror(errno)
                   << " ( " << pid << " " << fd << ")";
        close(pid_fd);
        return -1;
    }

    close(pid_fd);
    return open_fd;
}
#endif

static int openIPCHandle(const std::vector<unsigned char>& buffer,
                         void** shm_addr) {
    hipIpcMemHandle_t handle;
    memcpy(&handle, buffer.data(), sizeof(handle));
    if (!checkHip(hipIpcOpenMemHandle(shm_addr, handle,
                                      hipIpcMemLazyEnablePeerAccess),
                  "HipTransport: hipIpcOpenMemHandle failed")) {
        return -1;
    }
    return 0;
}

#ifdef USE_HYGON
static int openShareableHandle(const std::vector<unsigned char>& buffer,
                               size_t length, void** shm_addr) {
    /**
     * 1. Collect ALL local GPU devices.
     * 2. Perform a single batch attachment of the remote fabric handle.
     * This registers the remote physical memory into the current process's page tables
     * and authorizes access for all selected hardware agents.
     *
     * Benefit: Returns a single Virtual Address (shm_addr) consistent across all local GPUs.
     */
    (void)length;
    hipFabricHandle_t handle;
    memcpy(&handle, buffer.data(), sizeof(handle));

    int num_devices = 0;
    if (!checkHip(hipGetDeviceCount(&num_devices),
                  "HipTransport: hipGetDeviceCount failed")) {
        return -1;
    }

    std::vector<int> devices(num_devices);
    for (int i = 0; i < num_devices; ++i) {
        devices[i] = i;
    }

    if (!checkHip(hipHsaExtRpcMemoryAttachDevice(&handle, devices.size(), devices.data(), shm_addr),
                  "HipTransport: hipHsaExtRpcMemoryAttachDevice failed")) {
        return -1;
    }

    if (globalConfig().trace) {
        LOG(INFO) << "HipTransport: " << num_devices  << " device(s)" << " attached shared memory at address " << *shm_addr;
    }
    return 0;
}
#else
static int openShareableHandle(const std::vector<unsigned char>& buffer,
                               size_t length, void** shm_addr) {
    hipxFabricHandle export_handle;
    memcpy(&export_handle, buffer.data(), sizeof(export_handle));

    // Use RAII guard for automatic fd cleanup
    FdGuard fd_guard(-1);

    if (HIPX_MEM_HANDLE_TYPE_FABRIC == hipMemHandleTypePosixFileDescriptor) {
        int opened_fd = open_fd(export_handle);
        if (opened_fd == -1) {
            LOG(ERROR) << "HIPTransport: failed to open fd";
            return -1;
        }
        fd_guard.fd = opened_fd;
        export_handle.fd = opened_fd;
    }

    hipMemGenericAllocationHandle_t handle;
    if (!checkHip(importFromShareableHandle(&handle, &export_handle),
                  "HipTransport: importFromShareableHandle failed")) {
        return -1;
    }

    if (!checkHip(hipMemAddressReserve((hipDeviceptr_t*)shm_addr, length, 0,
                                       nullptr, 0),
                  "HipTransport: hipMemAddressReserve failed")) {
        return -1;
    }

    if (!checkHip(hipMemMap((hipDeviceptr_t)*shm_addr, length, 0, handle, 0),
                  "HipTransport: hipMemMap failed")) {
        (void)hipMemAddressFree((hipDeviceptr_t)*shm_addr, length);
        return -1;
    }

    int device_count = 0;
    (void)hipGetDeviceCount(&device_count);
    std::vector<hipMemAccessDesc> accessDesc(device_count);
    for (int device_id = 0; device_id < device_count; ++device_id) {
        accessDesc[device_id].location.type = hipMemLocationTypeDevice;
        accessDesc[device_id].location.id = device_id;
        accessDesc[device_id].flags = hipMemAccessFlagsProtReadWrite;
    }

    if (!checkHip(hipMemSetAccess((hipDeviceptr_t)*shm_addr, length,
                                  accessDesc.data(), device_count),
                  "HipTransport: hipMemSetAccess failed")) {
        (void)hipMemUnmap((hipDeviceptr_t)*shm_addr, length);
        (void)hipMemAddressFree((hipDeviceptr_t)*shm_addr, length);
        return -1;
    }

    return 0;
}
#endif

static int getDeviceFromPointer(void* ptr, hipPointerAttribute_t* details = nullptr) {
    if (!ptr) {
        LOG(ERROR) << "HipTransport: null pointer passed to "
                      "getDeviceFromPointer";
        return -1;
    }

    hipPointerAttribute_t attributes;
    hipError_t err = hipPointerGetAttributes(&attributes, ptr);
    if (!checkHip(err, "HipTransport: hipPointerGetAttributes failed")) {
        return -1;
    }

    if (attributes.type == hipMemoryTypeDevice) {
        if (details) *details = attributes;
        // GPU memory - return device ID
        return attributes.device;
    } else if (attributes.type == hipMemoryTypeHost ||
               attributes.type == hipMemoryTypeUnregistered) {
        // Host memory - return -1 to indicate CPU memory
        // This is not an error, just indicates we should use current device
        // context
        if (globalConfig().trace) {
            LOG(INFO) << "HipTransport: pointer " << ptr
                      << " is host memory (type: " << attributes.type
                      << "), will use current device context";
        }
        return -1;
    } else {
        LOG(WARNING) << "HipTransport: unknown memory type " << attributes.type
                     << " for pointer " << ptr;
        return -1;
    }
}

auto HipTransport::publishSlice(const TransferRequest& request,
                                TransferTask& task, uint64_t dest_addr) -> Slice* {
    auto* slice = getSliceCache().allocate();
    slice->source_addr = static_cast<char*>(request.source);
    slice->local.dest_addr = reinterpret_cast<void*>(dest_addr);
    slice->length = request.length;
    slice->opcode = request.opcode;
    slice->task = &task;
    slice->target_id = request.target_id;
    slice->status = Slice::PENDING;
    task.total_bytes = request.length;
    task.slice_list.push_back(slice);
    __sync_fetch_and_add(&task.slice_count, 1);
    return slice;
}

#if defined(USE_HYGON) && !USE_FAKE_HIP_RPC
static hip_batch::Range allocationRange(void* ptr) {
    hipDeviceptr_t base{};
    size_t bytes = 0;
    if (!checkHip(hipMemGetAddressRange(&base, &bytes, (hipDeviceptr_t)ptr),
                  "HIP source range"))
        return {};
    return {uint64_t(base), bytes};
}
#endif

static int setDeviceContext(void* source_ptr, int& device_id) {
    // Get device ID from source pointer
    device_id = getDeviceFromPointer(source_ptr);

    // For host memory, determine current device or use device 0
    if (device_id < 0) {
        int current_device = 0;
        hipError_t err = hipGetDevice(&current_device);
        if (err == hipSuccess) {
            device_id = current_device;
        } else {
            device_id = 0;
        }
    }

    // Set device context
    if (!checkHip(hipSetDevice(device_id),
                  "HipTransport: failed to set device context")) {
        return -1;
    }

    return 0;
}

static void setupP2PAccess(int num_devices) {
    // The loop switches devices; the guard restores the caller's on return.
    HipDeviceGuard device_guard;

    auto clearStickyPeerAccessError = [](int src_device, int dst_device) {
        // hipDeviceEnablePeerAccess may leave hipErrorPeerAccessAlreadyEnabled
        // in the runtime's last-error slot. Clear it so subsequent PyTorch HIP
        // calls (for example torch.empty during the next connector init) do not
        // observe a stale error.
        hipError_t last_error = hipGetLastError();
        if (last_error != hipSuccess &&
            last_error != hipErrorPeerAccessAlreadyEnabled) {
            LOG(WARNING) << "HipTransport: unexpected sticky HIP error after "
                            "enabling P2P access from device "
                         << src_device << " to device " << dst_device << " ("
                         << hipGetErrorString(last_error) << ")";
        }
    };

    for (int i = 0; i < num_devices; ++i) {
        if (!checkHip(hipSetDevice(i), "HipTransport: failed to set device")) {
            continue;
        }

        for (int j = 0; j < num_devices; ++j) {
            if (i == j) {
                continue;
            }

            int can_access_peer = 0;
            if (!checkHip(hipDeviceCanAccessPeer(&can_access_peer, i, j),
                          "HipTransport: failed to query peer access")) {
                continue;
            }

            if (can_access_peer) {
                hipError_t result = hipDeviceEnablePeerAccess(j, 0);
                if (result == hipErrorPeerAccessAlreadyEnabled) {
                    clearStickyPeerAccessError(i, j);
                } else if (result != hipSuccess) {
                    clearStickyPeerAccessError(i, j);
                    LOG(WARNING) << "HipTransport: failed to enable P2P access "
                                    "from device "
                                 << i << " to device " << j << " ("
                                 << hipGetErrorString(result) << ")";
                }
            } else if (i < j) {
                LOG(WARNING)
                    << "HipTransport: P2P access not available between device "
                    << i << " and device " << j;
            }
        }
    }
}

static int getNumStreams() {
    const char* env = getenv("MC_HIP_NUM_STREAMS");
    if (env) {
        try {
            int value = std::stoi(env);
            if (value > 0) {
                return value;
            }
            LOG(WARNING) << "MC_HIP_NUM_STREAMS value " << value
                         << " must be positive, using default "
                         << kDefaultNumStreams;
        } catch (...) {
            LOG(WARNING) << "Invalid MC_HIP_NUM_STREAMS value, using default "
                         << kDefaultNumStreams;
        }
    }
    return kDefaultNumStreams;
}

static int getNumEvents() {
    const char* env = getenv("MC_HIP_NUM_EVENTS");
    if (env) {
        try {
            int value = std::stoi(env);
            if (value > 0) {
                return value;
            }
            LOG(WARNING) << "MC_HIP_NUM_EVENTS value " << value
                         << " must be positive, using default "
                         << kDefaultNumEvents;
        } catch (...) {
            LOG(WARNING) << "Invalid MC_HIP_NUM_EVENTS value, using default "
                         << kDefaultNumEvents;
        }
    }
    return kDefaultNumEvents;
}

static bool supportFabricMem() {
    // By default, use IPC mode. Fabric memory is enabled only when
    // MC_USE_HIP_IPC=0 or MC_USE_NVLINK_IPC=0 is explicitly set.
    const char* hip_ipc = getenv("MC_USE_HIP_IPC");
    const char* nvlink_ipc = getenv("MC_USE_NVLINK_IPC");

    bool fabric_enabled = (hip_ipc && strcmp(hip_ipc, "0") == 0) ||
                          (nvlink_ipc && strcmp(nvlink_ipc, "0") == 0);

    if (!fabric_enabled) {
        return false;
    }

#if USE_FAKE_HIP_RPC
    static std::once_flag warn_once;
    std::call_once(warn_once, []() {
        LOG(WARNING) << "HipTransport: HIP fabric RPC is not available in "
                        "this build, falling back to IPC mode";
    });
    return false;
#endif

    int num_devices = 0;
    if (!checkHip(hipGetDeviceCount(&num_devices),
                  "HipTransport: hipGetDeviceCount failed")) {
        return false;
    }

    if (num_devices == 0) {
        LOG(ERROR) << "HipTransport: no device found";
        return false;
    }

    // Check if all devices support virtual memory management,
    // which is required for fabric memory operations
    for (int device_id = 0; device_id < num_devices; ++device_id) {
        hipDevice_t device;
        if (!checkHip(hipDeviceGet(&device, device_id),
                      "HipTransport: hipDeviceGet failed")) {
            return false;
        }

        int vmm_supported = 0;
        hipError_t result = hipDeviceGetAttribute(
            &vmm_supported, hipDeviceAttributeVirtualMemoryManagementSupported,
            device);
        if (result != hipSuccess || !vmm_supported) {
            LOG(WARNING) << "HipTransport: Device " << device_id
                         << " does not support virtual memory management, "
                         << "falling back to IPC mode";
            return false;
        }
    }

    return true;
}

#if defined(USE_HYGON) && !USE_FAKE_HIP_RPC
static std::string getCopyKernelPath() {
    static std::string cached_path;
    static std::once_flag flag;

    std::call_once(flag, []() {
        const char* env_path = getenv("MC_COPY_KERNEL_PATH");
        if (env_path && strlen(env_path) > 0) {
            cached_path = std::string(env_path) + "/mc_copy_kernel.co";
            std::ifstream f(cached_path);
            if (f.good()) {
                LOG(INFO) << "Found mc_copy_kernel.co via environment: " << cached_path;
                return;
            }
        }

        std::string default_path = "/usr/local/lib/python3.10/dist-packages/mooncake/mc_copy_kernel.co";
        std::ifstream f(default_path);
        if (f.good()) {
            cached_path = default_path;
            LOG(INFO) << "HipTransport: Found mc_copy_kernel.co in default path: " << cached_path;
            return;
        }

        LOG(ERROR) << "HipTransport: mc_copy_kernel.co not found. "
                   << "Please set MC_COPY_KERNEL_PATH environment variable "
                   << "or ensure the file exists at /usr/local/lib/python3.10/dist-packages/mooncake/";
    });

    return cached_path;
}

void HipTransport::loadCopyModule() {
    const auto path = getCopyKernelPath();
    hipModule_t module = nullptr;
    if (path.empty() ||
        !checkHip(hipGetDevice(&copy_device_), "HIP copy device") ||
        !checkHip(hipModuleLoad(&module, path.c_str()), "HIP copy module"))
        return;
    copy_module_ = module;
    if (!checkHip(hipModuleGetFunction(&batch_kernel_, module,
                                      "MCBatchCopyKernel"),
                  "Missing MCBatchCopyKernel"))
        batch_kernel_ = nullptr;
}
#endif

HipTransport::HipTransport()
    : use_fabric_mem_(supportFabricMem()),
      stream_pool_(getNumStreams()),
      event_pool_(getNumEvents()) {
    // Enable P2P access for IPC mode
    if (!use_fabric_mem_) {
        int num_devices = 0;
        if (!checkHip(hipGetDeviceCount(&num_devices),
                      "HipTransport: hipGetDeviceCount failed")) {
            return;
        }

        setupP2PAccess(num_devices);
#ifdef USE_HYGON
        LOG(INFO) << "HipTransport: Using IPC for transfers";
#endif
    } else {
#if defined(USE_HYGON) && !USE_FAKE_HIP_RPC
        LOG(INFO) << "HipTransport: Using hylink fabric memory for transfers";
        loadCopyModule();
#endif
    }
}

HipTransport::~HipTransport() {
    if (use_fabric_mem_) {
        for (auto& entry : remap_entries_) {
#ifdef USE_HYGON
            checkHip(hipHsaExtRpcMemoryDetach(entry.second.shm_addr),
                          "HipTransport: hipHsaExtRpcMemoryDetach failed");
#else
            freePinnedLocalMemory(entry.second.shm_addr);
#endif
        }
    } else {
        for (auto& entry : remap_entries_) {
            (void)hipIpcCloseMemHandle(entry.second.shm_addr);
        }
    }
    remap_entries_.clear();
#if defined(USE_HYGON) && !USE_FAKE_HIP_RPC
    if (copy_module_) {
        HipDeviceGuard guard;
        if (checkHip(hipSetDevice(copy_device_), "Module unload device"))
            checkHip(hipModuleUnload(copy_module_), "HIP module unload");
    }
#endif
}

int HipTransport::install(std::string& local_server_name,
                          std::shared_ptr<TransferMetadata> metadata,
                          std::shared_ptr<Topology> topology) {
    metadata_ = metadata;
    local_server_name_ = local_server_name;

    // Compose with any local segment another transport (e.g. RDMA) already
    // installed instead of overwriting it, so a single-node segment can
    // advertise both protocols (e.g. "rdma,hip"). Work on a copy (the map may
    // hand back a descriptor other threads are reading) and publish the new
    // one atomically via addLocalSegment.
    auto old_desc = metadata_->getSegmentDescByID(LOCAL_SEGMENT_ID);
    auto desc = std::make_shared<SegmentDesc>();
    if (!desc) return ERR_MEMORY;
    if (old_desc) *desc = *old_desc;

    desc->name = local_server_name_;
#ifdef ENABLE_MULTI_PROTOCOL
    if (desc->protocol.empty()) {
        desc->protocol = "hip";
    } else if (desc->protocol.find("hip") == std::string::npos) {
        desc->protocol += ",hip";
    }
#else
    desc->protocol = "hip";
#endif

    metadata_->addLocalSegment(LOCAL_SEGMENT_ID, local_server_name_,
                               std::move(desc));
    return 0;
}

Status HipTransport::startAsyncTransfer(const TransferRequest& request,
                                        TransferTask& task,
                                        PendingTransfer& pending) {
    hipError_t err;
    int device_id;

    HipDeviceGuard device_guard;

    if (setDeviceContext(request.source, device_id) != 0) {
        return Status::InvalidArgument("Failed to set device context");
    }

    uint64_t dest_addr = request.target_offset;
    if (request.target_id != LOCAL_SEGMENT_ID &&
        relocateSharedMemoryAddress(dest_addr, request.length, request.target_id))
        return Status::Memory("device memory not registered");

    auto* slice = publishSlice(request, task, dest_addr);

    // Get event and stream from pools
    hipEvent_t event = event_pool_.getEvent(device_id);
    hipStream_t stream = stream_pool_.getNextStream(device_id);

    if (event == nullptr || stream == nullptr) {
        slice->markFailed();
        if (event != nullptr) {
            event_pool_.putEvent(event, device_id);
        }
        return Status::Memory("Failed to get event or stream from pool");
    }

    // IPC and non-Hygon transports use the runtime copy API.
    void* src = request.source;
    void* dst = reinterpret_cast<void*>(dest_addr);
    if (request.opcode == TransferRequest::READ) std::swap(src, dst);
    err = hipMemcpyAsync(dst, src, request.length, hipMemcpyDefault, stream);
    if (!checkHip(err, "HipTransport: hipMemcpyAsync failed")) {
        slice->markFailed();
        event_pool_.putEvent(event, device_id);
        return Status::Memory("HipTransport: Async memory copy failed");
    }

    // Record event on the stream
    err = hipEventRecord(event, stream);
    if (!checkHip(err, "HipTransport: hipEventRecord failed")) {
        if (!checkHip(hipStreamSynchronize(stream), "Failed to drain unrecorded copy"))
            drain_failed_.store(true);
        (void)hipEventDestroy(event);
        slice->markFailed();
        return Status::Memory("HipTransport: Failed to record event");
    }

    // Store pending transfer info
    pending.stream = stream;
    pending.event = event;
    pending.device_id = device_id;
    pending.slice = slice;

    return Status::OK();
}

bool HipTransport::synchronizePendingTransfers(
    std::vector<PendingTransfer>& pending_transfers) {
    bool ok = true;
    HipDeviceGuard guard;
    for (auto& pt : pending_transfers) {
        if (checkHip(hipEventSynchronize(pt.event), "HIP transfer wait")) {
            event_pool_.putEvent(pt.event, pt.device_id);
            pt.slice->markSuccess();
        } else {
            ok = false;
            checkHip(hipSetDevice(pt.device_id), "HIP drain device");
            if (!checkHip(hipStreamSynchronize(pt.stream), "HIP transfer drain"))
                drain_failed_.store(true);
            (void)hipEventDestroy(pt.event);
            pt.slice->markFailed();
        }
    }
    return ok;
}

#if defined(USE_HYGON) && !USE_FAKE_HIP_RPC
namespace {
struct BatchItem {
    uint64_t src, dst, bytes;
};
static_assert(sizeof(BatchItem) == 24);

int resolveBatchDevice(uint64_t addr, hip_batch::Range& allocation) {
    auto* ptr = reinterpret_cast<void*>(addr);
    hipPointerAttribute_t attr{};
    const int id = getDeviceFromPointer(ptr, &attr);
    if (id < 0 || attr.isManaged || attr.hostPointer || attr.devicePointer != ptr)
        return -1;
    allocation = allocationRange(ptr);
    return id;
}

// Both public entry points wait for completion before returning. Each calling
// thread owns its staging buffers until the event has completed.
struct BatchScratch {
    BatchItem* host = nullptr;
    BatchItem* gpu = nullptr;
    BatchItem* mapped = nullptr;
    size_t capacity = 0;
    int device = -1;
    bool poisoned = false;
    BatchScratch() = default;
    BatchScratch(const BatchScratch&) = delete;
    BatchScratch& operator=(const BatchScratch&) = delete;
    ~BatchScratch() {
        if (poisoned || device < 0) return;
        HipDeviceGuard guard;
        if (hipSetDevice(device) != hipSuccess) return;
        if (gpu) (void)hipFree(gpu);
        if (host) (void)hipHostFree(host);
    }
    bool reserve(int id, size_t n) {
        if (n <= capacity) return true;
        const size_t bytes = n * sizeof(BatchItem);
        void *h = nullptr, *g = nullptr;
        if (!checkHip(hipHostMalloc(&h, bytes, hipHostMallocMapped),
                      "Batch host buffer")) return false;
        if (!checkHip(hipMalloc(&g, bytes), "Batch device buffer")) {
            (void)hipHostFree(h);
            return false;
        }
        if (gpu) (void)hipFree(gpu);
        if (host) (void)hipHostFree(host);
        void* alias = nullptr;
        mapped = hipHostGetDevicePointer(&alias, h, 0) == hipSuccess
                     ? static_cast<BatchItem*>(alias) : nullptr;
        host = static_cast<BatchItem*>(h);
        gpu = static_cast<BatchItem*>(g);
        device = id;
        capacity = n;
        return true;
    }
};

// A single kernel may process rows in any order. Check the final mapped
// addresses (including READ reversal) and allow only read/read aliasing.
bool independentCopies(std::vector<std::pair<uint64_t, uint64_t>>& writes,
                       const BatchItem* ops) {
    if (!std::is_sorted(writes.begin(), writes.end()))
        std::sort(writes.begin(), writes.end());
    for (size_t i = 1; i < writes.size(); ++i)
        if (writes[i].first < writes[i - 1].second) return false;
    for (size_t i = 0; i < writes.size(); ++i) {
        const auto& op = ops[i];
        const auto end = op.src + op.bytes;
        if (end <= writes.front().first || op.src >= writes.back().second)
            continue;
        // Disjoint writes sorted by start are also sorted by end.
        auto it = std::upper_bound(writes.begin(), writes.end(), op.src,
                                   [](uint64_t addr, const auto& interval) {
                                       return addr < interval.second;
                                   });
        if (it != writes.end() && it->first < end) return false;
    }
    return true;
}

}  // namespace

template <class RequestAt, class TaskAt>
Status HipTransport::submitBatch(size_t n, RequestAt requestAt, TaskAt taskAt,
                                 size_t& submitted) {
    submitted = 0;
    if (!n) return Status::OK();
    HipDeviceGuard guard;
    if (!batch_kernel_ || !checkHip(hipSetDevice(copy_device_), "HIP copy device"))
        return Status::Memory("HIP batch kernel unavailable");

    static thread_local std::unordered_map<int, BatchScratch> buffers;
    auto& scratch = buffers[copy_device_];
    if (scratch.poisoned || n > SIZE_MAX / sizeof(BatchItem) ||
        !scratch.reserve(copy_device_, n))
        return Status::Memory("HIP batch buffers unavailable");

    hip_batch::Lookup lookup, local;
    std::unordered_map<SegmentID, std::shared_ptr<const SegmentDesc>> peers;
    auto relocate = [&](uint64_t& addr, uint64_t len, SegmentID id,
                        hip_batch::Range* registration) -> int {
        auto& peer = peers[id];
        if (!peer) peer = metadata_->getSegmentDescByID(id);
        if (!peer) return ERR_INVALID_ARGUMENT;
        return relocateWithRange(addr, len, id, registration, *peer);
    };

    // Build the final table directly in pinned memory. No work is published
    // until every range, dependency and peer registration has been checked.
    std::vector<std::pair<uint64_t, uint64_t>> writes;
    writes.reserve(n);
    uint64_t longest = 0;
    for (size_t i = 0; i < n; ++i) {
        const auto& r = requestAt(i);
        const auto src = reinterpret_cast<uint64_t>(r.source);
        uint64_t dst = r.target_offset;
        if (!src || !r.length || src > UINT64_MAX - r.length ||
            dst > UINT64_MAX - r.length ||
            (r.opcode != TransferRequest::WRITE && r.opcode != TransferRequest::READ))
            return Status::Memory("Invalid HIP copy descriptor");
        if (lookup.device(src, r.length, resolveBatchDevice) != copy_device_)
            return Status::Memory("Invalid HIP allocation or wrong worker device");
        if (r.target_id == LOCAL_SEGMENT_ID) {
            if (local.device(dst, r.length, resolveBatchDevice) != copy_device_)
                return Status::Memory("Invalid local HIP target");
        } else if (lookup.relocate(dst, r.length, r.target_id, relocate)) {
            return Status::Memory("Batch remote mapping failed");
        }
        auto& op = scratch.host[i];
        op = {src, dst, r.length};
        if (r.opcode == TransferRequest::READ) std::swap(op.src, op.dst);
        writes.emplace_back(op.dst, op.dst + op.bytes);
        longest = std::max(longest, op.bytes);
    }
    if (!independentCopies(writes, scratch.host))
        return Status::Memory("Overlapping HIP batch access");
    for (const auto& p : peers)
        if (!registrationCurrent(p.first, *p.second))
            return Status::Memory("Stale or unavailable HIP registration");

    auto stream = stream_pool_.getNextStream(copy_device_);
    if (!stream) return Status::Memory("No HIP batch stream");
    auto event = event_pool_.getEvent(copy_device_);
    if (!event) return Status::Memory("No HIP batch event");

    std::vector<Slice*> slices;
    slices.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const auto& r = requestAt(i);
        const auto& op = scratch.host[i];
        auto addr = r.opcode == TransferRequest::READ ? op.src : op.dst;
        slices.push_back(publishSlice(r, taskAt(i), addr));
    }
    submitted = n;

    // One or two rows can be read directly from the pinned table. Both
    // paths keep the staging buffers alive until the last chunk completes.
    const bool direct = n <= 2 && scratch.mapped;
    auto* table = direct ? scratch.mapped : scratch.gpu;
    bool ok = direct ||
              checkHip(hipMemcpyAsync(scratch.gpu, scratch.host,
                                      n * sizeof(BatchItem),
                                      hipMemcpyHostToDevice, stream),
                       "Batch upload");
    const unsigned blocks = std::min<uint64_t>(4096, (longest - 1) / 16384 + 1);
    for (size_t first = 0; ok && first < n;) {
        const unsigned rows = std::min<size_t>(65535, n - first);
        auto addr = reinterpret_cast<uint64_t>(table + first);
        void* args[] = {&addr};
        ok = checkHip(hipModuleLaunchKernel(batch_kernel_, blocks, rows, 1,
                                           256, 1, 1, 0, stream, args, nullptr),
                      "Batch launch");
        first += rows;
    }
    ok = ok && checkHip(hipEventRecord(event, stream), "Batch record") &&
         checkHip(hipEventSynchronize(event), "Batch wait");
    if (ok) {
        event_pool_.putEvent(event, copy_device_);
    } else {
        scratch.poisoned = !checkHip(hipStreamSynchronize(stream), "Batch drain");
        if (scratch.poisoned) drain_failed_.store(true);
        (void)hipEventDestroy(event);
    }
    for (auto* slice : slices) {
        if (ok) slice->markSuccess();
        else slice->markFailed();
    }
    return ok ? Status::OK() : Status::Memory("Fabric batch copy failed");
}
#endif

Status HipTransport::submitTransfer(
    BatchID batch_id, const std::vector<TransferRequest>& entries) {
    std::shared_lock<std::shared_mutex> lifetime(register_mutex_);
    if (drain_failed_.load())
        return Status::Memory("Unconfirmed HIP completion; restart worker");
    auto& batch_desc = *((BatchDesc*)(batch_id));
    auto& tasks = batch_desc.task_list;
    const size_t first = tasks.size();
    if (first > batch_desc.batch_size ||
        entries.size() > batch_desc.batch_size - first) {
        return Status::InvalidArgument(
            "HipTransport: Exceed the limitation of capacity, batch id: " +
            std::to_string(batch_id));
    }

    tasks.resize(first + entries.size());
    for (size_t i = first; i < tasks.size(); ++i) tasks[i].batch_id = batch_id;
    size_t submitted = 0;
    auto status = submitRequests(
        entries.size(),
        [&](size_t i) -> const auto& { return entries[i]; },
        [&](size_t i) -> auto& { return tasks[first + i]; }, submitted);
    // Tasks without a published slice would poll as completed.
    if (submitted < entries.size()) tasks.resize(first + submitted);
    return status;
}

template <class RequestAt, class TaskAt>
Status HipTransport::submitRequests(size_t n, RequestAt requestAt, TaskAt taskAt,
                                    size_t& submitted) {
#if defined(USE_HYGON) && !USE_FAKE_HIP_RPC
    if (use_fabric_mem_)
        return submitBatch(n, requestAt, taskAt, submitted);
#endif
    std::vector<PendingTransfer> pending_transfers;
    pending_transfers.reserve(n);
    for (; submitted < n; ++submitted) {
        auto& task = taskAt(submitted);
        PendingTransfer pending;
        auto status = startAsyncTransfer(requestAt(submitted), task, pending);
        if (!status.ok()) {
            // A later error must not release the registration lock mid-copy.
            synchronizePendingTransfers(pending_transfers);
            if (task.slice_count) ++submitted;
            return status;
        }
        pending_transfers.push_back(pending);
    }

    // Synchronize all pending transfers and mark slices as complete
    return synchronizePendingTransfers(pending_transfers)
               ? Status::OK() : Status::Memory("HIP transfer failed");
}

Status HipTransport::getTransferStatus(BatchID batch_id, size_t task_id,
                                       TransferStatus& status) {
    auto& batch_desc = *((BatchDesc*)(batch_id));
    const size_t task_count = batch_desc.task_list.size();

    if (task_id >= task_count) {
        return Status::InvalidArgument(
            "HipTransport::getTransferStatus invalid argument, batch id: " +
            std::to_string(batch_id));
    }

    // Get task and status info
    auto& task = batch_desc.task_list[task_id];
    status.transferred_bytes = task.transferred_bytes;
    uint64_t success_slice_count = task.success_slice_count;
    uint64_t failed_slice_count = task.failed_slice_count;

    // Determine completion status
    if (success_slice_count + failed_slice_count == task.slice_count) {
        if (failed_slice_count) {
            status.s = TransferStatusEnum::FAILED;
        } else {
            status.s = TransferStatusEnum::COMPLETED;
        }
        task.is_finished = true;
    } else {
        status.s = TransferStatusEnum::WAITING;
    }

    return Status::OK();
}

Status HipTransport::submitTransferTask(
    const std::vector<TransferTask*>& task_list) {
    std::shared_lock<std::shared_mutex> lifetime(register_mutex_);
    if (drain_failed_.load())
        return Status::Memory("Unconfirmed HIP completion; restart worker");
    for (auto* task : task_list)
        if (!task || !task->request || task->request_count != 1)
            return Status::InvalidArgument("Expected one HIP request per task");
    size_t submitted = 0;
    return submitRequests(
        task_list.size(),
        [&](size_t i) -> const auto& { return *task_list[i]->request; },
        [&](size_t i) -> auto& { return *task_list[i]; }, submitted);
}

int HipTransport::registerLocalMemory(void* addr, size_t length,
                                      const std::string& location,
                                      bool remote_accessible,
                                      bool update_metadata) {
    std::unique_lock<std::shared_mutex> lock(register_mutex_);
    if (drain_failed_.load()) return ERR_MEMORY;

    if (globalConfig().trace) {
        LOG(INFO) << "register memory: addr " << addr << ", length " << length;
    }

    // IPC-based memory registration
    if (!use_fabric_mem_) {
        // Only device memory can be exported via HIP IPC. Callers that register
        // a batch across all transports (e.g. SGLang's PD metadata/aux buffers,
        // which live in host memory) also hand those host buffers to this
        // transport. Skip non-device memory gracefully and let RDMA/TCP
        // register it; returning an error would roll back the entire
        // multi-protocol batch and tear down every session.
        hipPointerAttribute_t attr;
        hipError_t attr_err = hipPointerGetAttributes(&attr, addr);
        if (attr_err != hipSuccess || attr.type != hipMemoryTypeDevice) {
            // Clear any sticky error the failed query latched so it does not
            // poison subsequent HIP calls made by the caller.
            (void)hipGetLastError();
            if (globalConfig().trace) {
                LOG(INFO) << "HipTransport: skipping non-device memory " << addr
                          << ", leaving it to other transports";
            }
            return 0;
        }

        // Get IPC handle
        hipIpcMemHandle_t handle;
        if (!checkHip(hipIpcGetMemHandle(&handle, addr),
                      "HipTransport: hipIpcGetMemHandle failed")) {
            return -1;
        }

        // Register buffer with metadata
        (void)remote_accessible;
        BufferDesc desc;
        desc.addr = (uint64_t)addr;
        desc.length = length;
        desc.name = location;
        desc.shm_name = serializeBinaryData(&handle, sizeof(hipIpcMemHandle_t));
#ifdef ENABLE_MULTI_PROTOCOL
        desc.protocol = "hip";
#endif
        return metadata_->addLocalMemoryBuffer(desc, true);
    }

    // Fabric memory registration
    else {
#ifdef USE_HYGON
        // Validate memory type
        hipPointerAttribute_t attr;
        if (!checkHip(hipPointerGetAttributes(&attr, addr),
                      "HipTransport: hipPointerGetAttributes failed")) {
            return -1;
        }

        if (attr.type != hipMemoryTypeDevice) {
            LOG(ERROR) << "Unsupported memory type, " << addr << " "
                       << attr.type;
            return -1;
        }

        void* real_addr;
        size_t real_size;
        if (!checkHip(hipMemGetAddressRange((hipDeviceptr_t*)&real_addr, &real_size, (hipDeviceptr_t)addr),
                      "HipTransport: hipMemGetAddressRange failed")) {
            real_addr = addr;
            real_size = length;
        }
        if (globalConfig().trace) {
            LOG(INFO) << "HipTransport: Register memory at real address " << real_addr
                      << " with real size " << real_size;
        }
        auto local_desc = metadata_->getSegmentDescByID(LOCAL_SEGMENT_ID);
        if (!local_desc) return ERR_INVALID_ARGUMENT;
        for (auto &entry : local_desc->buffers) {
#ifdef ENABLE_MULTI_PROTOCOL
            if (entry.protocol != "hip") continue;
#endif
            if (entry.addr == (uint64_t)real_addr && !entry.shm_name.empty()) {
                if (entry.length != real_size ||
                    !hip_batch::Range{entry.addr, entry.length}.contains(
                        uint64_t(addr), length)) return ERR_INVALID_ARGUMENT;
                if (globalConfig().trace) {
                    LOG(INFO) << "HipTransport: Memory region " << real_addr << " already registered, skipping.";
                }
                return 0;
            }
        }
        hipFabricHandle_t handle;
        // RPC imports require rounded pages. Never advertise that padding
        // as writable data in the peer descriptor.
        if (!real_size || real_size > SIZE_MAX - (kAlignment - 1) ||
            !hip_batch::Range{uint64_t(real_addr), real_size}.contains(
                uint64_t(addr), length)) return ERR_INVALID_ARGUMENT;
        const size_t export_size = (real_size + kAlignment - 1) &
                                   ~size_t(kAlignment - 1);
        if (!checkHip(hipHsaExtRpcMemoryCreate(real_addr, export_size, &handle),
                      "HipTransport: hipHsaExtRpcMemoryCreate failed")) {
            return -1;
        }

        (void)remote_accessible;
        BufferDesc desc;
        desc.addr = (uint64_t)real_addr;
        desc.length = real_size;
        desc.name = location;
#ifdef ENABLE_MULTI_PROTOCOL
        desc.protocol = "hip";
#endif
        desc.shm_name = serializeBinaryData((const void*)&handle, sizeof(hipFabricHandle_t));
        return metadata_->addLocalMemoryBuffer(desc, true);
#else
        // Retain allocation handle
        hipMemGenericAllocationHandle_t handle;
        hipError_t result = hipMemRetainAllocationHandle(&handle, addr);
        if (result != hipSuccess) {
            LOG(WARNING) << "Memory region " << addr
                         << " is not allocated by hipMemCreate, "
                         << "but it can be used as local buffer";
            return 0;
        }

        // Find whole physical page for memory registration
        void* real_addr;
        size_t real_size;
        result = hipMemGetAddressRange((hipDeviceptr_t*)&real_addr, &real_size,
                                       (hipDeviceptr_t)addr);
        if (result != hipSuccess) {
            LOG(WARNING) << "HipTransport: hipMemGetAddressRange failed: "
                         << result;
            const uint64_t granularity = 2ULL * 1024 * 1024;
            real_addr = addr;
            real_size = (length + granularity - 1) & ~(granularity - 1);
        }

        // Export shareable handle
        hipxFabricHandle export_handle_raw = {};
        if (!checkHip(
                hipMemExportToShareableHandle(&export_handle_raw, handle,
                                              HIPX_MEM_HANDLE_TYPE_FABRIC, 0),
                "HipTransport: hipMemExportToShareableHandle failed")) {
            return -1;
        }
        export_handle_raw.pid = getpid();

        (void)remote_accessible;
        BufferDesc desc;
        desc.addr = (uint64_t)real_addr;
        desc.length = real_size;
        desc.name = location;
        desc.shm_name = serializeBinaryData((const void*)&export_handle_raw,
                                            sizeof(hipxFabricHandle));
        return metadata_->addLocalMemoryBuffer(desc, true);
#endif
    }
}

int HipTransport::unregisterLocalMemory(void* addr, bool update_metadata) {
    std::unique_lock<std::shared_mutex> lock(register_mutex_);
    if (drain_failed_.load()) return ERR_MEMORY;
    return metadata_->removeLocalMemoryBuffer(addr, update_metadata);
}

int HipTransport::relocateSharedMemoryAddress(uint64_t& dest_addr,
                                              uint64_t length,
                                              uint64_t target_id) {
    const auto desc = metadata_->getSegmentDescByID(target_id);
    if (!desc) return ERR_INVALID_ARGUMENT;
    return relocateWithRange(dest_addr, length, target_id, nullptr, *desc);
}

bool HipTransport::registrationCurrent(uint64_t id, const SegmentDesc& expected) {
    // getSegmentDescByID can return a cached descriptor. Fetch by name
    // without overwriting that cache, then confirm the ID is still bound.
    // This is not a remote lease: owners must drain before freeing memory.
    auto matches = [&](const SegmentDesc& d) {
        if (d.name != expected.name || d.protocol != expected.protocol ||
            d.buffers.size() != expected.buffers.size()) return false;
        for (size_t i = 0; i < d.buffers.size(); ++i) {
            const auto& a = d.buffers[i];
            const auto& b = expected.buffers[i];
#ifdef ENABLE_MULTI_PROTOCOL
            if (a.protocol != b.protocol) return false;
            if (a.protocol != "hip") continue;
#endif
            if (a.addr != b.addr || a.length != b.length ||
                a.shm_name != b.shm_name) return false;
        }
        return true;
    };
    if (expected.name.empty()) return false;
    const auto current = metadata_->getSegmentDesc(expected.name);
    if (!current || !matches(*current)) return false;
    const auto bound = metadata_->getSegmentDescByID(id);
    return bound && matches(*bound);
}

int HipTransport::relocateWithRange(uint64_t& dest_addr, uint64_t length,
                                    uint64_t target_id,
                                    hip_batch::Range* registration,
                                    const SegmentDesc& desc) {
    if (!length || dest_addr > UINT64_MAX - length)
        return ERR_INVALID_ARGUMENT;

    // Preserve first-match semantics for overlapping registrations. A page
    // covered even partially by an earlier entry is not eligible for reuse.
    const uint64_t page_start = dest_addr & ~(hip_batch::Lookup::page - 1);
    for (const auto& entry : desc.buffers) {
#ifdef ENABLE_MULTI_PROTOCOL
        if (entry.protocol != "hip") continue;
#endif
        if (entry.shm_name.empty()) continue;
        const hip_batch::Range region{entry.addr, entry.length};
        if (!region.contains(dest_addr, length)) {
            if (registration && entry.addr < page_start + hip_batch::Lookup::page &&
                (entry.addr >= page_start || entry.length > page_start - entry.addr))
                registration = nullptr;
            continue;
        }
        const auto key = std::make_pair(target_id, entry.addr);
        auto translate = [&](const OpenedShmEntry& opened) -> int {
            const auto base = reinterpret_cast<uint64_t>(opened.shm_addr);
            if (!base || opened.length != entry.length ||
                opened.shm_name != entry.shm_name ||
                base > UINT64_MAX - opened.length) {
                // Never detach an import that another submission may use.
                LOG(ERROR) << "HIP mapping changed or invalid; drain and reopen transport";
                return ERR_INVALID_ARGUMENT;
            }
            if (registration) *registration = region;
            dest_addr = base + (dest_addr - entry.addr);
            return 0;
        };
        {
            RWSpinlock::ReadGuard guard(remap_lock_);
            auto it = remap_entries_.find(key);
            if (it != remap_entries_.end()) return translate(it->second);
        }
        RWSpinlock::WriteGuard lock_guard(remap_lock_);
        auto it = remap_entries_.find(key);
        if (it == remap_entries_.end()) {
            std::vector<unsigned char> output_buffer;
            // Reject invalid wire data before decoding or attempting import.
#ifdef USE_HYGON
            constexpr size_t fabric_size = sizeof(hipFabricHandle_t);
#else
            constexpr size_t fabric_size = sizeof(hipxFabricHandle);
#endif
            const size_t expected =
                use_fabric_mem_ ? fabric_size : sizeof(hipIpcMemHandle_t);
            if (entry.shm_name.size() != 2 * expected) return ERR_INVALID_ARGUMENT;
            try {
                deserializeBinaryData(entry.shm_name, output_buffer);
            } catch (const std::invalid_argument&) {
                return ERR_INVALID_ARGUMENT;
            }

            if (output_buffer.size() != expected) return ERR_INVALID_ARGUMENT;
            void* shm_addr = nullptr;
            int rc = use_fabric_mem_
                         ? openShareableHandle(output_buffer, entry.length, &shm_addr)
                         : openIPCHandle(output_buffer, &shm_addr);
            if (rc != 0) return -1;
            if (!shm_addr) return ERR_INVALID_ARGUMENT;
            it = remap_entries_.emplace(
                key, OpenedShmEntry{shm_addr, entry.length, entry.shm_name}).first;
        }
        return translate(it->second);
    }
    LOG(ERROR) << "Requested address " << (void*)dest_addr << " to "
               << (void*)(dest_addr + length) << " not found!";
    return ERR_INVALID_ARGUMENT;
}

int HipTransport::registerLocalMemoryBatch(
    const std::vector<Transport::BufferEntry>& buffer_list,
    const std::string& location) {
    for (auto& buffer : buffer_list) {
        int rc = registerLocalMemory(buffer.addr, buffer.length, location, true,
                                     false);
        if (rc) return rc;
    }
    return metadata_->updateLocalSegmentDesc();
}

int HipTransport::unregisterLocalMemoryBatch(
    const std::vector<void*>& addr_list) {
    int first_error = 0;
    for (auto& addr : addr_list) {
        int rc = unregisterLocalMemory(addr, false);
        if (rc && !first_error) first_error = rc;
    }
    int metadata_ret = metadata_->updateLocalSegmentDesc();
    return first_error ? first_error : metadata_ret;
}

void* HipTransport::allocatePinnedLocalMemory(size_t size) {
#ifdef USE_HYGON
    void* ptr = nullptr;
    if (supportFabricMem()) {
        size = (size + kAlignment - 1) & ~(kAlignment - 1);
    }
    if (!checkHip(hipMalloc(&ptr, size),
                  "HipTransport: hipMalloc failed")) {
        return nullptr;
    }
    return ptr;
#else
    if (!supportFabricMem()) {
        void* ptr = nullptr;
        if (!checkHip(hipMalloc(&ptr, size),
                      "HipTransport: hipMalloc failed")) {
            return nullptr;
        }
        return ptr;
    }

    size_t granularity = 0;
    hipDevice_t currentDev;
    hipMemAllocationProp prop = {};
    hipMemGenericAllocationHandle_t handle;
    void* ptr = nullptr;
    int hipDev;
    int flag = 0;

    if (!checkHip(hipGetDevice(&hipDev), "HipTransport: hipGetDevice failed")) {
        return nullptr;
    }

    if (!checkHip(hipDeviceGet(&currentDev, hipDev),
                  "HipTransport: hipDeviceGet failed")) {
        return nullptr;
    }

    prop.type = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    prop.requestedHandleType = HIPX_MEM_HANDLE_TYPE_FABRIC;
    prop.location.id = currentDev;

    hipError_t result = hipDeviceGetAttribute(
        &flag, hipDeviceAttributeVirtualMemoryManagementSupported, currentDev);
    if (!checkHip(result, "HipTransport: hipDeviceGetAttribute failed")) {
        return nullptr;
    }

    if (flag) prop.allocFlags.gpuDirectRDMACapable = 1;

    result = hipMemGetAllocationGranularity(&granularity, &prop,
                                            hipMemAllocationGranularityMinimum);
    if (!checkHip(result,
                  "HipTransport: hipMemGetAllocationGranularity failed")) {
        return nullptr;
    }

    size = (size + granularity - 1) & ~(granularity - 1);
    if (size == 0) size = granularity;

    result = hipMemCreate(&handle, size, &prop, 0);
    if (!checkHip(result, "HipTransport: hipMemCreate failed")) {
        return nullptr;
    }

    result = hipMemAddressReserve((hipDeviceptr_t*)&ptr, size, granularity,
                                  nullptr, 0);
    if (!checkHip(result, "HipTransport: hipMemAddressReserve failed")) {
        (void)hipMemRelease(handle);
        return nullptr;
    }

    result = hipMemMap((hipDeviceptr_t)ptr, size, 0, handle, 0);
    if (!checkHip(result, "HipTransport: hipMemMap failed")) {
        (void)hipMemAddressFree((hipDeviceptr_t)ptr, size);
        (void)hipMemRelease(handle);
        return nullptr;
    }

    int device_count = 0;
    (void)hipGetDeviceCount(&device_count);
    std::vector<hipMemAccessDesc> accessDesc(device_count);
    for (int idx = 0; idx < device_count; ++idx) {
        accessDesc[idx].location.type = hipMemLocationTypeDevice;
        accessDesc[idx].location.id = idx;
        accessDesc[idx].flags = hipMemAccessFlagsProtReadWrite;
    }

    result = hipMemSetAccess((hipDeviceptr_t)ptr, size, accessDesc.data(),
                             device_count);
    if (!checkHip(result, "HipTransport: hipMemSetAccess failed")) {
        (void)hipMemUnmap((hipDeviceptr_t)ptr, size);
        (void)hipMemAddressFree((hipDeviceptr_t)ptr, size);
        (void)hipMemRelease(handle);
        return nullptr;
    }

    return ptr;
#endif
}

void HipTransport::freePinnedLocalMemory(void* ptr) {
#ifdef USE_HYGON
    (void)hipFree(ptr);
    return;
#else
    if (!supportFabricMem()) {
        (void)hipFree(ptr);
        return;
    }

    hipMemGenericAllocationHandle_t handle;
    size_t size = 0;

    if (!checkHip(hipMemRetainAllocationHandle(&handle, ptr),
                  "HipTransport: hipMemRetainAllocationHandle failed")) {
        return;
    }

    hipDeviceptr_t base = nullptr;
    hipError_t result =
        hipMemGetAddressRange(&base, &size, (hipDeviceptr_t)ptr);
    if (checkHip(result, "HipTransport: hipMemGetAddressRange")) {
        (void)hipMemUnmap((hipDeviceptr_t)ptr, size);
        (void)hipMemAddressFree((hipDeviceptr_t)ptr, size);
    }

    (void)hipMemRelease(handle);
#endif
}
}  // namespace mooncake
