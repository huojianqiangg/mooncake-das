// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "transport/hylink_transport/hylink_batch_copy.h"

namespace mooncake::hylink {

constexpr unsigned kBlocks = 24;
constexpr unsigned kThreads = 512;

__device__ inline void copySegment(Copy op) {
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

__global__ __launch_bounds__(kThreads) void batchCopy(const Copy* table,
                                                      size_t count) {
    for (size_t i = blockIdx.y; i < count; i += gridDim.y)
        copySegment(table[i]);
    return;
}

hipError_t launch(const Copy* table, size_t count, hipStream_t stream) {
    if (!count) return hipSuccess;
    // Share a row across blocks for small batches, cap the grid to leave
    // room for concurrent compute on the source device.
    const unsigned rows = std::min<size_t>(count, kBlocks);
    batchCopy<<<dim3(kBlocks / rows, rows), kThreads, 0, stream>>>(table,
                                                                   count);
    return hipGetLastError();
}

}  // namespace mooncake::hylink
