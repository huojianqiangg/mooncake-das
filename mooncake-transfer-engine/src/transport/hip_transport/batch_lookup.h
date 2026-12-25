// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

namespace mooncake {
namespace hip_batch {

struct Range {
    uint64_t base = 0, bytes = 0;
    bool contains(uint64_t ptr, uint64_t n) const {
        return n && base <= UINT64_MAX - bytes && ptr >= base &&
               n <= bytes && ptr - base <= bytes - n;
    }
};

// Stack-local to one submitBatch on one HipTransport. The caller must keep
// the allocations and registrations alive until the synchronous write ends.
class Lookup {
    Range src_, dst_;
    int device_ = -1;
    uint64_t target_ = 0, mapped_ = 0;

   public:
    static constexpr int invalid_span = -2;
    static constexpr uint64_t page = 2ULL << 20;

    template <typename Resolve>
    int device(uint64_t ptr, uint64_t n, Resolve resolve) {
        if (src_.contains(ptr, n)) return device_;
        src_ = {};
        Range allocation;
        const int id = resolve(ptr, allocation);
        if (id < 0) return id;
        if (!allocation.contains(ptr, n)) return invalid_span;
        src_ = allocation;
        device_ = id;
        return id;
    }

    // Resolve only the actual request on misses. Never issue a speculative
    // full-page write or treat the first byte as proof of page coverage.
    template <typename Resolve>
    int relocate(uint64_t& addr, uint64_t n, uint64_t target, Resolve resolve) {
        const uint64_t start = addr & ~(page - 1);
        const uint64_t off = addr - start;
        if (!Range{start, page}.contains(addr, n))
            return resolve(addr, n, target, nullptr);
        if (target == target_ && dst_.contains(addr, n)) {
            addr = mapped_ + off;
            return 0;
        }
        Range registration;
        const int rc = resolve(addr, n, target, &registration);
        if (!rc && registration.contains(start, page) && addr >= off &&
            addr - off <= UINT64_MAX - page) {
            dst_ = {start, page};
            mapped_ = addr - off;
            target_ = target;
        }
        return rc;
    }
};
}  // namespace hip_batch
}  // namespace mooncake
