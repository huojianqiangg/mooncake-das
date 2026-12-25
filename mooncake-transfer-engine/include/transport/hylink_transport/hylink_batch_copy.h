// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <hip/hip_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "hip_device_guard.h"

namespace mooncake::hylink {

struct Copy {
    uint64_t src, dst, bytes;
};

hipError_t launch(const Copy* table, size_t count, hipStream_t stream);

struct Range {
    uint64_t base = 0, size = 0;
    bool contains(uint64_t ptr, size_t n) const {
        return base <= UINT64_MAX - size && ptr >= base && n <= size &&
               ptr - base <= size - n;
    }
};

struct Allocation : Range {
    int device = -1;
    bool resolve(uint64_t ptr, size_t n) {
        if (contains(ptr, n)) return true;
        auto p = reinterpret_cast<hipDeviceptr_t>(ptr);
        hipPointerAttribute_t attr{};
        hipDeviceptr_t start{};
        if (hipPointerGetAttributes(&attr, p) != hipSuccess ||
            attr.type != hipMemoryTypeDevice || attr.isManaged ||
            hipMemGetAddressRange(&start, &size, p) != hipSuccess)
            return false;
        base = reinterpret_cast<uint64_t>(start);
        device = attr.device;
        return contains(ptr, n);
    }
};

// Cache only the last resolved registration within a single submission.
struct Mapping {
    Range range;
    uint64_t target = 0, mapped = 0;
    bool translate(uint64_t id, uint64_t& addr, size_t n) const {
        if (id != target || !range.contains(addr, n)) return false;
        addr = mapped + (addr - range.base);
        return true;
    }
};

// One stream, descriptor table and completion event per in-flight device batch.
struct Batch {
    const int device;
    hipStream_t stream = nullptr;
    hipEvent_t event = nullptr;
    Copy* host = nullptr;
    Copy* gpu = nullptr;
    size_t capacity = 0, count = 0;
    std::atomic<hipError_t> result{hipSuccess};
    // Quarantine this slot and remember the fault until the stream is idle.
    std::atomic<hipError_t> drain_error{hipSuccess};

    explicit Batch(int id) : device(id) {}
    ~Batch() {
        HipDeviceGuard guard(device);
        if (!guard.set_ok()) return;
        if (stream && hipStreamSynchronize(stream) != hipSuccess) return;
        if (event) (void)hipEventDestroy(event);
        if (stream) (void)hipStreamDestroy(stream);
        if (host) (void)hipHostFree(host);
        if (gpu) (void)hipFree(gpu);
    }

    bool reserve(size_t n) {
        count = 0;
        result.store(hipSuccess);
        if (n <= capacity) return true;
        if (!stream && hipStreamCreate(&stream) != hipSuccess) return false;
        if (!event && hipEventCreateWithFlags(&event, hipEventDisableTiming) !=
                          hipSuccess)
            return false;
        if (host) (void)hipHostFree(host);
        if (gpu) (void)hipFree(gpu);
        host = gpu = nullptr;
        capacity = 0;
        if (n > SIZE_MAX / sizeof(Copy) ||
            hipHostMalloc(&host, n * sizeof(Copy)) != hipSuccess ||
            hipMalloc(&gpu, n * sizeof(Copy)) != hipSuccess)
            return false;
        capacity = n;
        return true;
    }

    bool drain(bool wait, hipError_t error = hipErrorUnknown) {
        while (true) {
            HipDeviceGuard guard(device);
            if (!stream ||
                (guard.set_ok() && hipStreamSynchronize(stream) == hipSuccess))
                return true;
            drain_error.store(error);
            if (!wait) return false;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }

    void submit() {
        HipDeviceGuard guard(device);
        if (!guard.set_ok()) {
            result.store(hipErrorInvalidDevice);
            return;
        }
        auto err = hipMemcpyAsync(gpu, host, count * sizeof(Copy),
                                  hipMemcpyHostToDevice, stream);
        if (err == hipSuccess) err = launch(gpu, count, stream);
        if (err == hipSuccess) err = hipEventRecord(event, stream);
        result.store(hipErrorNotReady);
        if (err != hipSuccess) (void)finish(err, false);
        return;
    }

    hipError_t finish(hipError_t err, bool wait) {
        if (err == hipErrorNotReady) err = hipErrorUnknown;
        if (err != hipSuccess && !drain(wait, err)) return hipErrorNotReady;
        result.store(err);
        return err;
    }

    hipError_t completion(bool wait) {
        auto err = result.load();
        if (err != hipErrorNotReady) return err;
        // A failed record may leave a stale event. Only the stream can
        // confirm that it is safe to retry or release the user buffers.
        err = drain_error.load();
        if (err == hipSuccess) {
            err = wait ? hipEventSynchronize(event) : hipEventQuery(event);
            if (err == hipErrorNotReady && !wait) return err;
        }
        return finish(err, wait);
    }
};

class Pool {
    std::mutex mutex_;
    std::vector<std::shared_ptr<Batch>> slots_;

   public:
    bool drain(bool wait = false) {
        std::lock_guard<std::mutex> lock(mutex_);
        bool ok = true;
        for (auto& slot : slots_)
            if (slot->result.load() == hipErrorNotReady && !slot->drain(wait))
                ok = false;
        return ok;
    }

    std::shared_ptr<Batch> acquire(int device) {
        std::lock_guard<std::mutex> lock(mutex_);
        std::shared_ptr<Batch> available;
        for (auto& slot : slots_) {
            if (slot->device == device && slot.use_count() == 1 &&
                slot->completion(false) != hipErrorNotReady)
                available = slot;
            if (slot->drain_error.load() != hipSuccess) return {};
        }
        if (available) return available;
        return slots_.emplace_back(std::make_shared<Batch>(device));
    }
};

struct Submission {
    explicit Submission(size_t n) : size(n) { writes.reserve(n); }
    const size_t size;
    HipDeviceGuard restore;
    Allocation source, local;
    Mapping peer;
    std::vector<std::shared_ptr<Batch>> batches;
    std::vector<std::pair<uint64_t, uint64_t>> writes;

    template <class Request, class Relocate>
    bool add(Pool& pool, const Request& r, uint64_t& dst, Relocate relocate) {
        auto src = reinterpret_cast<uint64_t>(r.source);
        dst = r.target_offset;
        if (!src || !dst || !r.length || dst > UINT64_MAX - r.length ||
            (r.opcode != Request::READ && r.opcode != Request::WRITE) ||
            !source.resolve(src, r.length))
            return false;
        if (batches.empty() || batches.back()->device != source.device) {
            if (hipSetDevice(source.device) != hipSuccess) return false;
            auto it = std::find_if(
                batches.begin(), batches.end(),
                [&](auto& b) { return b->device == source.device; });
            if (it == batches.end()) {
                auto batch = pool.acquire(source.device);
                if (!batch || !batch->reserve(size)) return false;
                batches.push_back(std::move(batch));
            } else {
                std::iter_swap(it, batches.end() - 1);
            }
        }
        if (!relocate(dst) || !dst || dst > UINT64_MAX - r.length) return false;
        auto& batch = *batches.back();
        Copy op{src, dst, r.length};
        if (r.opcode == Request::READ) std::swap(op.src, op.dst);
        batch.host[batch.count++] = op;
        writes.emplace_back(op.dst, op.dst + op.bytes);
        return true;
    }

    // Parallel rows must neither race each other nor overwrite an input.
    bool independent() {
        if (writes.empty()) return true;
        if (!std::is_sorted(writes.begin(), writes.end()))
            std::sort(writes.begin(), writes.end());
        for (size_t i = 1; i < writes.size(); ++i)
            if (writes[i].first < writes[i - 1].second) return false;
        for (auto& b : batches) {
            for (size_t i = 0; i < b->count; ++i) {
                auto& op = b->host[i];
                auto end = op.src + op.bytes;
                if (end <= writes.front().first ||
                    op.src >= writes.back().second)
                    continue;
                auto it = std::upper_bound(writes.begin(), writes.end(), op.src,
                                           [](uint64_t addr, const auto& w) {
                                               return addr < w.second;
                                           });
                if (it != writes.end() && it->first < end) return false;
            }
        }
        return true;
    }
};

}  // namespace mooncake::hylink
