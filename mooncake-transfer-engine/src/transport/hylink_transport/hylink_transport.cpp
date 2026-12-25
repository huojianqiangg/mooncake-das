// Copyright 2026 KVCache.AI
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

#include "transport/hylink_transport/hylink_transport.h"

#include "transport/hylink_transport/hylink_batch_copy.h"

#include <glog/logging.h>

#include <array>
#include <cstring>
#include <exception>
#include <vector>

#include "common.h"
#include "common/serialization.h"
#include "config.h"
#include "hip_device_guard.h"

namespace mooncake {

bool isDtkDeviceMemory(void* addr) {
    hipPointerAttribute_t attr{};
    if (hipPointerGetAttributes(&attr, addr) != hipSuccess ||
        attr.type != hipMemoryTypeDevice) {
        (void)hipGetLastError();
        return false;
    }
    return true;
}

bool localSegmentHasHylink(const std::shared_ptr<TransferMetadata>& metadata) {
    if (!metadata) return false;
    auto desc = metadata->getSegmentDescByID(LOCAL_SEGMENT_ID);
    return desc && desc->protocol.find("hylink") != std::string::npos;
}

namespace {

constexpr uint32_t kHylinkMagic = 0x4B4C5948u;  // 'HYLK'
constexpr uint16_t kHylinkVersion = 1;
constexpr uint16_t kFlagFabric = 2u;
#pragma pack(push, 1)
struct HylinkBlobHeader {
    uint32_t magic;
    uint16_t version;
    uint16_t flags;
    uint32_t ipc_bytes;
    uint32_t fabric_bytes;
};
#pragma pack(pop)

bool checkHip(hipError_t result, const char* message) {
    if (result != hipSuccess) {
        LOG(ERROR) << message << " (Error code: " << result << " - "
                   << hipGetErrorString(result) << ")";
        return false;
    }
    return true;
}

bool deviceSupportsFabric(int device) {
    static std::mutex mu;
    static std::unordered_map<int, bool> cache;
    {
        std::lock_guard<std::mutex> lock(mu);
        auto it = cache.find(device);
        if (it != cache.end()) return it->second;
    }

    bool supported = false;
    int vmm = 0;
    hipError_t err = hipDeviceGetAttribute(
        &vmm, hipDeviceAttributeVirtualMemoryManagementSupported, device);
    if (err == hipSuccess && vmm) {
        hipMemAllocationProp prop{};
        prop.type = hipMemAllocationTypePinned;
        prop.location.type = hipMemLocationTypeDevice;
        prop.location.id = device;
        prop.requestedHandleType = kDtkFabricHandleType;
        size_t granularity = 0;
        err = hipMemGetAllocationGranularity(
            &granularity, &prop, hipMemAllocationGranularityMinimum);
        size_t probe_size = 4096;
        if (err == hipSuccess && granularity > 0) {
            probe_size = granularity;
        } else {
            (void)hipGetLastError();
        }
        hipMemGenericAllocationHandle_t handle = nullptr;
        err = hipMemCreate(&handle, probe_size, &prop, 0);
        if (err == hipSuccess) {
            (void)hipMemRelease(handle);
            supported = true;
        } else {
            (void)hipGetLastError();
        }
    } else if (err != hipSuccess) {
        (void)hipGetLastError();
    }

    if (!supported) {
        static std::once_flag logged;
        std::call_once(logged, [err]() {
            LOG(INFO) << "HylinkTransport: DTK fabric is not available ("
                      << hipGetErrorString(err) << ")";
        });
    }
    std::lock_guard<std::mutex> lock(mu);
    cache[device] = supported;
    return supported;
}

int deviceFromLocation(const std::string& location) {
    auto pos = location.rfind(':');
    if (pos == std::string::npos || pos + 1 >= location.size()) return -1;
    try {
        return std::stoi(location.substr(pos + 1));
    } catch (const std::exception&) {
        return -1;
    }
}

std::string encodeFabric(const DtkFabricHandle& fabric) {
    HylinkBlobHeader header{};
    header.magic = kHylinkMagic;
    header.version = kHylinkVersion;
    header.flags = kFlagFabric;
    header.ipc_bytes = 0;
    header.fabric_bytes = static_cast<uint32_t>(kDtkFabricHandleBytes);
    std::vector<unsigned char> blob(sizeof(header) + header.fabric_bytes);
    std::memcpy(blob.data(), &header, sizeof(header));
    std::memcpy(blob.data() + sizeof(header), fabric.data(), fabric.size());
    return serializeBinaryData(blob.data(), blob.size());
}

bool decodeFabric(const std::string& encoded, DtkFabricHandle& fabric) {
    std::vector<unsigned char> blob;
    try {
        deserializeBinaryData(encoded, blob);
    } catch (const std::exception&) {
        return false;
    }
    if (blob.size() < sizeof(HylinkBlobHeader)) return false;
    HylinkBlobHeader header{};
    std::memcpy(&header, blob.data(), sizeof(header));
    if (header.magic != kHylinkMagic || header.version != kHylinkVersion) {
        return false;
    }
    if ((header.flags & kFlagFabric) == 0) return false;
    if (header.fabric_bytes != kDtkFabricHandleBytes) {
        return false;
    }
    const size_t need = sizeof(header) + header.ipc_bytes + header.fabric_bytes;
    if (blob.size() < need) return false;
    std::memcpy(fabric.data(), blob.data() + sizeof(header) + header.ipc_bytes,
                fabric.size());
    return true;
}

bool enablePeerAccess() {
    int device_count = 0;
    int saved = 0;
    if (!checkHip(hipGetDevice(&saved),
                  "HylinkTransport: hipGetDevice failed") ||
        !checkHip(hipGetDeviceCount(&device_count),
                  "HylinkTransport: hipGetDeviceCount failed")) {
        return false;
    }
    if (device_count < 2) return true;
    for (int i = 0; i < device_count; ++i) {
        if (!checkHip(hipSetDevice(i),
                      "HylinkTransport: hipSetDevice failed")) {
            (void)hipSetDevice(saved);
            return false;
        }
        for (int j = 0; j < device_count; ++j) {
            if (i == j) continue;
            int can_access = 0;
            if (!checkHip(hipDeviceCanAccessPeer(&can_access, i, j),
                          "HylinkTransport: hipDeviceCanAccessPeer failed")) {
                (void)hipSetDevice(saved);
                return false;
            }
            if (!can_access) continue;
            hipError_t err = hipDeviceEnablePeerAccess(j, 0);
            if (err == hipErrorPeerAccessAlreadyEnabled) {
                (void)hipGetLastError();
            } else if (err != hipSuccess) {
                LOG(ERROR) << "hipDeviceEnablePeerAccess failed: "
                           << hipGetErrorString(err);
                (void)hipSetDevice(saved);
                return false;
            }
        }
    }
    if (!checkHip(hipSetDevice(saved),
                  "HylinkTransport: failed to restore HIP device")) {
        return false;
    }
    return true;
}

}  // namespace

std::mutex HylinkTransport::fabric_alloc_mutex_;
std::unordered_set<void*> HylinkTransport::fabric_allocs_;

HylinkTransport::HylinkTransport() : pool_(std::make_unique<hylink::Pool>()) {}

HylinkTransport::~HylinkTransport() {
    if (!pool_->drain()) return;
    RWSpinlock::WriteGuard guard(remap_lock_);
    for (auto& entry : remap_) closeMapping(entry.second);
    remap_.clear();
}

void* HylinkTransport::allocateFabricMemory(size_t size) {
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess) return nullptr;
    if (!deviceSupportsFabric(device)) return nullptr;

    hipMemAllocationProp prop{};
    prop.type = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id = device;
    prop.requestedHandleType = kDtkFabricHandleType;

    size_t granularity = 0;
    hipError_t err = hipMemGetAllocationGranularity(
        &granularity, &prop, hipMemAllocationGranularityMinimum);
    if (err != hipSuccess || granularity == 0) {
        (void)hipGetLastError();
        return nullptr;
    }
    size = (size + granularity - 1) & ~(granularity - 1);

    hipMemGenericAllocationHandle_t handle = nullptr;
    err = hipMemCreate(&handle, size, &prop, 0);
    if (err != hipSuccess) {
        (void)hipGetLastError();
        LOG(WARNING) << "HylinkTransport: DTK fabric allocation failed ("
                     << hipGetErrorString(err) << ")";
        return nullptr;
    }

    void* ptr = nullptr;
    err = hipMemAddressReserve((hipDeviceptr_t*)&ptr, size, 0, nullptr, 0);
    if (err == hipSuccess) {
        err = hipMemMap((hipDeviceptr_t)ptr, size, 0, handle, 0);
    }
    if (err == hipSuccess) {
        int device_count = 0;
        (void)hipGetDeviceCount(&device_count);
        std::vector<hipMemAccessDesc> access(device_count);
        for (int i = 0; i < device_count; ++i) {
            access[i].location.type = hipMemLocationTypeDevice;
            access[i].location.id = i;
            access[i].flags = hipMemAccessFlagsProtReadWrite;
        }
        err = hipMemSetAccess((hipDeviceptr_t)ptr, size, access.data(),
                              access.size());
    }
    if (err != hipSuccess) {
        if (ptr) {
            (void)hipMemUnmap((hipDeviceptr_t)ptr, size);
            (void)hipMemAddressFree((hipDeviceptr_t)ptr, size);
        }
        (void)hipMemRelease(handle);
        (void)hipGetLastError();
        LOG(WARNING) << "HylinkTransport: DTK fabric allocation failed ("
                     << hipGetErrorString(err) << ")";
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(fabric_alloc_mutex_);
    fabric_allocs_.insert(ptr);
    return ptr;
}

void HylinkTransport::freeFabricMemory(void* addr) {
    if (!addr) return;
    {
        std::lock_guard<std::mutex> lock(fabric_alloc_mutex_);
        if (fabric_allocs_.erase(addr) == 0) return;
    }
    hipMemGenericAllocationHandle_t handle = nullptr;
    if (hipMemRetainAllocationHandle(&handle, addr) == hipSuccess && handle) {
        hipDeviceptr_t base = 0;
        size_t size = 0;
        if (hipMemGetAddressRange(&base, &size, (hipDeviceptr_t)addr) ==
            hipSuccess) {
            (void)hipMemUnmap((hipDeviceptr_t)addr, size);
            (void)hipMemAddressFree((hipDeviceptr_t)addr, size);
        }
        (void)hipMemRelease(handle);
    } else {
        (void)hipGetLastError();
    }
}

int HylinkTransport::install(std::string& local_server_name,
                             std::shared_ptr<TransferMetadata> metadata,
                             std::shared_ptr<Topology> topology) {
    (void)topology;
    metadata_ = metadata;
    local_server_name_ = local_server_name;

    int device_count = 0;
    if (!checkHip(hipGetDeviceCount(&device_count),
                  "HylinkTransport: hipGetDeviceCount failed") ||
        device_count <= 0) {
        LOG(ERROR) << "HylinkTransport: no DTK device found";
        return ERR_INVALID_ARGUMENT;
    }
    for (int device = 0; device < device_count; ++device) {
        if (!deviceSupportsFabric(device)) {
            LOG(ERROR) << "HylinkTransport: DTK fabric VMM is not supported on "
                          "device "
                       << device;
            return ERR_INVALID_ARGUMENT;
        }
    }
    if (!enablePeerAccess()) return ERR_INVALID_ARGUMENT;

    auto old_desc = metadata_->getSegmentDescByID(LOCAL_SEGMENT_ID);
    auto desc = std::make_shared<SegmentDesc>();
    if (!desc) return ERR_MEMORY;
    if (old_desc) *desc = *old_desc;
    desc->name = local_server_name_;
#ifdef ENABLE_MULTI_PROTOCOL
    if (desc->protocol.empty()) {
        desc->protocol = "hylink";
    } else if (desc->protocol.find("hylink") == std::string::npos) {
        desc->protocol += ",hylink";
    }
#else
    desc->protocol = "hylink";
#endif
    metadata_->addLocalSegment(LOCAL_SEGMENT_ID, local_server_name_,
                               std::move(desc));
    LOG(INFO) << "HylinkTransport installed (DTK fabric handle)";
    return 0;
}

void HylinkTransport::closeMapping(OpenedMapping& mapping) {
    if (mapping.shm_addr && mapping.length) {
        (void)hipMemUnmap((hipDeviceptr_t)mapping.shm_addr, mapping.length);
        (void)hipMemAddressFree((hipDeviceptr_t)mapping.shm_addr,
                                mapping.length);
    }
    if (mapping.fabric_handle) (void)hipMemRelease(mapping.fabric_handle);
    mapping.shm_addr = nullptr;
    mapping.fabric_handle = nullptr;
    mapping.length = 0;
    mapping.shareable.reset();
}

template <class RequestAt, class TaskAt>
Status HylinkTransport::submitBatch(size_t n, RequestAt request, TaskAt task) {
    std::shared_lock<std::shared_mutex> lifetime(register_mutex_);
    hylink::Submission submission(n);
    struct Target {
        uint64_t addr;
        hylink::Batch* batch;
    };
    std::vector<Target> targets(n);
    for (size_t i = 0; i < n; ++i) {
        const auto& r = request(i);
        if (!submission.add(*pool_, r, targets[i].addr, [&](uint64_t& dst) {
                if (r.target_id == LOCAL_SEGMENT_ID)
                    return submission.local.resolve(dst, r.length);
                return submission.peer.translate(r.target_id, dst, r.length) ||
                       relocateSharedMemoryAddress(dst, r.length, r.target_id,
                                                   submission.peer) == 0;
            }))
            return Status::Memory("Invalid HyLink copy or unavailable device");
        targets[i].batch = submission.batches.back().get();
    }
    if (!submission.independent())
        return Status::InvalidArgument("Overlapping HyLink copies");

    for (size_t i = 0; i < n; ++i) {
        const auto& r = request(i);
        auto& t = task(i);
        t.total_bytes = r.length;
        auto* slice = getSliceCache().allocate();
        slice->source_addr = static_cast<char*>(r.source);
        slice->local.dest_addr = reinterpret_cast<char*>(targets[i].addr);
        slice->length = r.length;
        slice->opcode = r.opcode;
        slice->task = &t;
        slice->target_id = r.target_id;
        slice->status = Slice::PENDING;
        t.slice_list.push_back(slice);
        __sync_fetch_and_add(&t.slice_count, 1);
    }
    for (auto& batch : submission.batches) batch->submit();
    bool ok = true;
    for (auto& batch : submission.batches)
        if (!checkHip(batch->completion(true), "HyLink batch copy")) ok = false;
    for (size_t i = 0; i < n; ++i) {
        auto* slice = task(i).slice_list.back();
        if (targets[i].batch->result.load() == hipSuccess)
            slice->markSuccess();
        else
            slice->markFailed();
    }
    return ok ? Status::OK() : Status::Memory("HyLink batch copy failed");
}

Status HylinkTransport::submitTransfer(
    BatchID batch_id, const std::vector<TransferRequest>& entries) {
    auto& desc = *reinterpret_cast<BatchDesc*>(batch_id);
    const size_t start = desc.task_list.size();
    if (entries.size() > desc.batch_size - start)
        return Status::InvalidArgument("HyLink batch capacity exceeded");
    desc.task_list.resize(start + entries.size());
    auto status = submitBatch(
        entries.size(), [&](size_t i) -> const auto& { return entries[i]; },
        [&](size_t i) -> auto& { return desc.task_list[start + i]; });
    if (!status.ok() && !entries.empty() && !desc.task_list[start].slice_count)
        desc.task_list.resize(start);
    return status;
}

Status HylinkTransport::getTransferStatus(BatchID batch_id, size_t task_id,
                                          TransferStatus& status) {
    auto& batch_desc = *((BatchDesc*)(batch_id));
    if (task_id >= batch_desc.task_list.size()) {
        return Status::InvalidArgument(
            "HylinkTransport::getTransferStatus invalid argument, batch id: " +
            std::to_string(batch_id));
    }
    auto& task = batch_desc.task_list[task_id];
    uint64_t success_slice_count =
        __atomic_load_n(&task.success_slice_count, __ATOMIC_ACQUIRE);
    uint64_t failed_slice_count =
        __atomic_load_n(&task.failed_slice_count, __ATOMIC_ACQUIRE);
    status.transferred_bytes =
        __atomic_load_n(&task.transferred_bytes, __ATOMIC_RELAXED);
    if (success_slice_count + failed_slice_count == task.slice_count) {
        status.s = failed_slice_count ? TransferStatusEnum::FAILED
                                      : TransferStatusEnum::COMPLETED;
        task.is_finished = true;
    } else {
        status.s = TransferStatusEnum::WAITING;
    }
    return Status::OK();
}

Status HylinkTransport::submitTransferTask(
    const std::vector<TransferTask*>& task_list) {
    // MultiTransport retains pre-created tasks even when preflight fails.
    auto reject = [&] {
        for (auto* task : task_list) {
            if (!task || task->slice_count) continue;
            auto* slice = getSliceCache().allocate();
            slice->task = task;
            slice->length = 0;
            task->slice_list.push_back(slice);
            task->slice_count = 1;
            slice->markFailed();
        }
    };
    for (auto* task : task_list) {
        if (!task || !task->request || task->request_count != 1) {
            reject();
            return Status::InvalidArgument("Invalid HyLink task");
        }
    }
    auto status = submitBatch(
        task_list.size(),
        [&](size_t i) -> const auto& { return *task_list[i]->request; },
        [&](size_t i) -> auto& { return *task_list[i]; });
    if (!status.ok()) reject();
    return status;
}

int HylinkTransport::registerLocalMemory(void* addr, size_t length,
                                         const std::string& location,
                                         bool remote_accessible,
                                         bool update_metadata) {
    (void)remote_accessible;
    std::unique_lock<std::shared_mutex> lock(register_mutex_);

    hipPointerAttribute_t attr;
    hipError_t attr_err = hipPointerGetAttributes(&attr, addr);
    if (attr_err != hipSuccess || attr.type != hipMemoryTypeDevice) {
        // This transport exports device fabric allocations only.
        // In multi-protocol builds, skip addresses not identified as device
        // memory and leave them to other transports. Otherwise, reject them
        // rather than report success without a HyLink buffer.
        (void)hipGetLastError();
#ifdef ENABLE_MULTI_PROTOCOL
        if (globalConfig().trace) {
            LOG(INFO) << "HylinkTransport: skipping non-device memory " << addr;
        }
        return 0;
#else
        LOG(ERROR) << "HylinkTransport: memory at " << addr
                   << " is not device memory";
        return -1;
#endif
    }

    int saved = 0;
    (void)hipGetDevice(&saved);
    int device_id = deviceFromLocation(location);
    if (device_id < 0) device_id = attr.device;
    if (hipSetDevice(device_id) != hipSuccess) {
        (void)hipGetLastError();
        return -1;
    }

    hipDeviceptr_t base = nullptr;
    size_t alloc_size = 0;
    hipError_t range_err = hipMemGetAddressRange(
        &base, &alloc_size, reinterpret_cast<hipDeviceptr_t>(addr));
    if (range_err != hipSuccess) {
        (void)hipGetLastError();
        base = reinterpret_cast<hipDeviceptr_t>(addr);
        alloc_size = length;
    }

    BufferDesc desc;
    desc.addr = reinterpret_cast<uint64_t>(base);
    desc.length = alloc_size;
    desc.name = location;
#ifdef ENABLE_MULTI_PROTOCOL
    desc.protocol = "hylink";
#endif

    auto cached = registered_exports_.find(desc.addr);
    if (cached == registered_exports_.end()) {
        hipMemGenericAllocationHandle_t handle = nullptr;
        hipError_t retain_err = hipMemRetainAllocationHandle(&handle, base);
        if (retain_err != hipSuccess || !handle) {
            // HyLink owns device memory when installed alongside RDMA.
            // Reject allocations that cannot be exported: RDMA skips device
            // memory, so reporting success here would leave no usable path.
            (void)hipGetLastError();
            LOG(ERROR) << "HylinkTransport: device memory at " << addr
                       << " cannot be exported as a DTK fabric allocation";
            (void)hipSetDevice(saved);
            return -1;
        }
        DtkFabricHandle fabric{};
        hipError_t export_err = hipMemExportToShareableHandle(
            fabric.data(), handle, kDtkFabricHandleType, 0);
        (void)hipMemRelease(handle);
        if (export_err != hipSuccess) {
            (void)hipGetLastError();
            LOG(ERROR) << "HylinkTransport: DTK fabric export failed: "
                       << hipGetErrorString(export_err);
            (void)hipSetDevice(saved);
            return -1;
        }
        cached =
            registered_exports_.emplace(desc.addr, encodeFabric(fabric)).first;
    }
    desc.shm_name = cached->second;
    (void)hipSetDevice(saved);
    return metadata_->addLocalMemoryBuffer(desc, update_metadata);
}

int HylinkTransport::unregisterLocalMemory(void* addr, bool update_metadata) {
    hipDeviceptr_t base = nullptr;
    size_t alloc_size = 0;
    uint64_t key = reinterpret_cast<uint64_t>(addr);
    if (hipMemGetAddressRange(&base, &alloc_size,
                              reinterpret_cast<hipDeviceptr_t>(addr)) ==
        hipSuccess) {
        key = reinterpret_cast<uint64_t>(base);
    } else {
        (void)hipGetLastError();
    }
    std::unique_lock<std::shared_mutex> lock(register_mutex_);
    auto registered = registered_exports_.find(key);
    // Registration skips host memory. Do not remove another transport's
    // metadata when unregistering an address that HyLink never exported.
    if (registered == registered_exports_.end()) return 0;

    int ret = metadata_->removeLocalMemoryBuffer(
        reinterpret_cast<void*>(key),
        [](const BufferDesc& desc) {
#ifdef ENABLE_MULTI_PROTOCOL
            return desc.protocol == "hylink";
#else
            (void)desc;
            return true;
#endif
        },
        false);
    if (ret != 0 && ret != ERR_ADDRESS_NOT_REGISTERED) return ret;
    // When publication is requested, retain the export record on failure
    // so this transport can retry after removing its local metadata.
    if (update_metadata) {
        ret = metadata_->updateLocalSegmentDesc();
        if (ret != 0) return ret;
    }
    registered_exports_.erase(registered);
    return 0;
}

int HylinkTransport::relocateSharedMemoryAddress(uint64_t& dest_addr,
                                                 uint64_t length,
                                                 uint64_t target_id,
                                                 hylink::Mapping& peer) {
    auto desc = metadata_->getSegmentDescByID(target_id);
    if (!desc) {
        LOG(ERROR) << "HylinkTransport: missing segment " << target_id;
        return ERR_INVALID_ARGUMENT;
    }

    for (auto& entry : desc->buffers) {
        if (entry.shm_name.empty() || entry.addr > dest_addr ||
            !hylink::Range{entry.addr, entry.length}.contains(dest_addr,
                                                              length)) {
            continue;
        }
#ifdef ENABLE_MULTI_PROTOCOL
        if (!entry.protocol.empty() && entry.protocol != "hylink") continue;
#endif

        const auto key = std::make_pair(target_id, entry.addr);
        RWSpinlock::WriteGuard guard(remap_lock_);
        auto existing = remap_.find(key);
        if (existing == remap_.end()) {
            OpenedMapping opened;
            opened.length = entry.length;
            opened.encoded = entry.shm_name;
            // DTK fabric workaround: avoid reusing a stack handle address
            // across imports; keep each blob alive with its mapping.
            opened.shareable = std::make_unique<DtkFabricHandle>();
            if (!decodeFabric(entry.shm_name, *opened.shareable)) {
                LOG(ERROR) << "HylinkTransport: malformed fabric handle";
                return -1;
            }
            hipError_t err = hipMemImportFromShareableHandle(
                &opened.fabric_handle, opened.shareable->data(),
                kDtkFabricHandleType);
            if (err != hipSuccess) {
                LOG(ERROR) << "HylinkTransport: import failed: "
                           << hipGetErrorString(err);
                return -1;
            }
            err = hipMemAddressReserve((hipDeviceptr_t*)&opened.shm_addr,
                                       opened.length, 0, nullptr, 0);
            if (err != hipSuccess) {
                closeMapping(opened);
                LOG(ERROR) << "HylinkTransport: hipMemAddressReserve failed: "
                           << hipGetErrorString(err);
                return -1;
            }
            err = hipMemMap((hipDeviceptr_t)opened.shm_addr, opened.length, 0,
                            opened.fabric_handle, 0);
            if (err != hipSuccess) {
                closeMapping(opened);
                LOG(ERROR) << "HylinkTransport: hipMemMap failed: "
                           << hipGetErrorString(err);
                return -1;
            }
            int device_count = 0;
            err = hipGetDeviceCount(&device_count);
            if (err != hipSuccess || device_count <= 0) {
                (void)hipGetLastError();
                closeMapping(opened);
                LOG(ERROR) << "HylinkTransport: cannot enumerate devices for "
                              "fabric mapping, count="
                           << device_count
                           << ", error=" << hipGetErrorString(err);
                return -1;
            }
            std::vector<hipMemAccessDesc> access(device_count);
            for (int i = 0; i < device_count; ++i) {
                access[i].location.type = hipMemLocationTypeDevice;
                access[i].location.id = i;
                access[i].flags = hipMemAccessFlagsProtReadWrite;
            }
            err = hipMemSetAccess((hipDeviceptr_t)opened.shm_addr,
                                  opened.length, access.data(), access.size());
            if (err != hipSuccess) {
                (void)hipGetLastError();
                closeMapping(opened);
                LOG(ERROR) << "HylinkTransport: hipMemSetAccess failed: "
                           << hipGetErrorString(err);
                return -1;
            }
            existing = remap_.emplace(key, std::move(opened)).first;
        }
        auto& m = existing->second;
        if (m.length != entry.length || m.encoded != entry.shm_name)
            return ERR_INVALID_ARGUMENT;
        peer = {{entry.addr, entry.length}, target_id, uint64_t(m.shm_addr)};
        dest_addr = peer.mapped + (dest_addr - entry.addr);
        return 0;
    }
    LOG(ERROR) << "Requested address " << (void*)dest_addr << " to "
               << (void*)(dest_addr + length) << " not found!";
    return ERR_INVALID_ARGUMENT;
}

int HylinkTransport::registerLocalMemoryBatch(
    const std::vector<Transport::BufferEntry>& buffer_list,
    const std::string& location) {
    for (auto& buffer : buffer_list) {
        int rc = registerLocalMemory(buffer.addr, buffer.length, location, true,
                                     false);
        if (rc) return rc;
    }
    return metadata_->updateLocalSegmentDesc();
}

int HylinkTransport::unregisterLocalMemoryBatch(
    const std::vector<void*>& addr_list) {
    int first_error = 0;
    for (auto& addr : addr_list) {
        int rc = unregisterLocalMemory(addr, false);
        if (rc && !first_error) first_error = rc;
    }
    int metadata_ret = metadata_->updateLocalSegmentDesc();
    return first_error ? first_error : metadata_ret;
}

}  // namespace mooncake
