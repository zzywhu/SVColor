// Per-ray octree traversal on the same CUDA stream as corner integration.
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

template <bool Write>
__global__ void trace_corner_intervals_kernel(
    int rays, const double* origins, const double* directions, const int32_t* children,
    const double* near_ranges, int max_level, const double* root_min, double extent,
    double far_range, int64_t* counts, const int64_t* offsets, int32_t* leaves,
    float* entries, float* exits) {
    const int ray = blockIdx.x * blockDim.x + threadIdx.x;
    if (ray >= rays) return;
    double origin[3], direction[3], inverse[3];
    double start = near_ranges == nullptr ? 0.0 : near_ranges[ray];
    double stop = far_range;
    #pragma unroll
    for (int axis = 0; axis < 3; ++axis) {
        origin[axis] = origins[3 * ray + axis];
        direction[axis] = directions[3 * ray + axis];
        const double lo = root_min[axis], hi = lo + extent;
        inverse[axis] = 0.0;
        if (fabs(direction[axis]) < 1e-12) {
            if (origin[axis] < lo || origin[axis] >= hi) stop = start;
        } else {
            inverse[axis] = 1.0 / direction[axis];
            const double a = (lo - origin[axis]) * inverse[axis];
            const double b = (hi - origin[axis]) * inverse[axis];
            start = fmax(start, fmin(a, b));
            stop = fmin(stop, fmax(a, b));
        }
    }
    const int side = 1 << max_level;
    const double cell_width = extent / side;
    const double scale = side / extent;
    int64_t count = 0;
    while (stop - start > 1e-8) {
        const double probe = start + fmin(1e-7, (stop - start) * 0.25);
        int ijk[3];
        #pragma unroll
        for (int axis = 0; axis < 3; ++axis) {
            const double g = (origin[axis] + probe * direction[axis] - root_min[axis]) * scale;
            ijk[axis] = min(side - 1, max(0, static_cast<int>(g)));
        }
        int child = 0;
        int shift = max_level - 1;
        for (; shift >= 0; --shift) {
            const int octant = (((ijk[0] >> shift) & 1) << 2) |
                               (((ijk[1] >> shift) & 1) << 1) | ((ijk[2] >> shift) & 1);
            child = children[8 * child + octant];
            if (child < 0) break;
        }
        const int step = 1 << shift;
        double end = stop;
        #pragma unroll
        for (int axis = 0; axis < 3; ++axis) {
            if (inverse[axis] == 0.0) continue;
            int edge = (ijk[axis] >> shift) * step;
            if (direction[axis] > 0.0) edge += step;
            const double t = (root_min[axis] + edge * cell_width - origin[axis]) * inverse[axis];
            end = fmin(end, t);
        }
        if (end <= start + 1e-9) {
            start = fmin(stop, start + 1e-7);
            continue;
        }
        if (child < -1) {
            if (Write) {
                const int64_t index = offsets[ray] + count;
                leaves[index] = -child - 2;
                entries[index] = start;
                exits[index] = end;
            }
            ++count;
        }
        start = end;
    }
    if (!Write) counts[ray] = count;
}

extern "C" int trace_corner_intervals(
    int rays, const double* origin, const double* direction, const int32_t* children,
    const double* near_ranges, int max_level, const double* root_min, double extent,
    double far_range, int64_t* counts, const int64_t* offsets, int32_t* leaves,
    float* entries, float* exits, cudaStream_t stream) {
    const int blocks = (rays + 127) / 128;
    if (counts != nullptr) {
        trace_corner_intervals_kernel<false><<<blocks, 128, 0, stream>>>(
            rays, origin, direction, children, near_ranges, max_level, root_min, extent,
            far_range, counts, nullptr, nullptr, nullptr, nullptr);
    } else {
        trace_corner_intervals_kernel<true><<<blocks, 128, 0, stream>>>(
            rays, origin, direction, children, near_ranges, max_level, root_min, extent,
            far_range, nullptr, offsets, leaves, entries, exits);
    }
    return cudaGetLastError();
}
