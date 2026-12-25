// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_runtime.h>
#include <stdint.h>

struct MCBatchItem {
    uint64_t src, dst, bytes;
};
static_assert(sizeof(MCBatchItem) == 24, "descriptor ABI");

extern "C" __global__ __launch_bounds__(256) void MCBatchCopyKernel(uint64_t table) {
    const MCBatchItem op = reinterpret_cast<const MCBatchItem*>(table)[blockIdx.y];
    uint64_t dst = op.dst, src = op.src, bytes = op.bytes;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    uint64_t offset = 0;
    if (((dst ^ src) & 15) == 0) {
        // Equal misalignment only needs a short byte prefix before uint4.
        const uint64_t pad = (-dst) & 15;
        const uint64_t head = pad < bytes ? pad : bytes;
        if (tid < head)
            reinterpret_cast<uint8_t*>(dst)[tid] =
                reinterpret_cast<const uint8_t*>(src)[tid];
        dst += head;
        src += head;
        bytes -= head;
        const auto* in = reinterpret_cast<const uint4*>(src);
        auto* out = reinterpret_cast<uint4*>(dst);
        const uint64_t count = bytes / sizeof(uint4);
        for (uint64_t i = tid; i < count; i += stride) out[i] = in[i];
        offset = count * sizeof(uint4);
    }
    for (uint64_t i = tid; i < bytes - offset; i += stride)
        reinterpret_cast<uint8_t*>(dst)[offset + i] =
            reinterpret_cast<const uint8_t*>(src)[offset + i];
    return;
}
