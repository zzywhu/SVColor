// SVRaster's tile bins and Morton ordering with corner-integrator ray intervals.
#pragma once

#include "tile_binning.cuh"
#include <cub/device/device_radix_sort.cuh>
#include <math_constants.h>

namespace CornerTile {

__device__ void extend_bounds(float3 p, float2& lower, float2& upper) {
    const float2 xy = make_float2(p.x / p.z, p.y / p.z);
    lower = min(lower, xy);
    upper = max(upper, xy);
}

__global__ void project(
    int voxels, int width, int height, float fx, float fy, float cx, float cy,
    const float* w2c, const float* c2w, const float3* centers, const float* lengths,
    float min_range, float max_range, dim3 grid, uint2* bboxes,
    uint32_t* quadrants, uint32_t* counts) {
    const int voxel = blockIdx.x * blockDim.x + threadIdx.x;
    if (voxel >= voxels) return;
    counts[voxel] = 0;
    const float3 center = centers[voxel];
    const float3 camera = last_col_3x4(c2w);
    const float half = 0.5f * lengths[voxel];
    const float3 delta = center - camera;
    const float3 abs_delta = make_float3(fabsf(delta.x), fabsf(delta.y), fabsf(delta.z));
    const float3 closest = make_float3(fmaxf(0.f, abs_delta.x - half),
                                       fmaxf(0.f, abs_delta.y - half),
                                       fmaxf(0.f, abs_delta.z - half));
    const float3 farthest = abs_delta + half;
    if (dot(closest, closest) > max_range * max_range ||
        dot(farthest, farthest) < min_range * min_range) return;

    // Clip the box edges at a positive camera-space depth before projecting.
    const float near_z = .001f;
    float3 corners[8];
    uint32_t mask = 0;
    float2 lower = make_float2(CUDART_INF_F, CUDART_INF_F);
    float2 upper = make_float2(-CUDART_INF_F, -CUDART_INF_F);
    int visible = 0;
    for (int corner = 0; corner < 8; ++corner) {
        const float3 world = center + make_float3(
            corner & 4 ? half : -half, corner & 2 ? half : -half, corner & 1 ? half : -half);
        mask |= 1u << compute_corner_quadrant_id(world, camera);
        corners[corner] = transform_3x4(w2c, world);
        if (corners[corner].z >= near_z) {
            extend_bounds(corners[corner], lower, upper);
            ++visible;
        }
    }
    if (!visible) return;
    if (visible != 8) {
        for (int corner = 0; corner < 8; ++corner) {
            for (int bit = 1; bit <= 4; bit *= 2) {
                if (corner & bit) continue;
                const float3 a = corners[corner], b = corners[corner | bit];
                if ((a.z >= near_z) == (b.z >= near_z)) continue;
                const float u = (near_z - a.z) / (b.z - a.z);
                extend_bounds(make_float3(a.x + u * (b.x - a.x), a.y + u * (b.y - a.y), near_z),
                              lower, upper);
            }
        }
    }
    const int xmin = max(0, (int)floorf(fx * lower.x + cx));
    const int ymin = max(0, (int)floorf(fy * lower.y + cy));
    const int xmax = min(width - 1, (int)ceilf(fx * upper.x + cx));
    const int ymax = min(height - 1, (int)ceilf(fy * upper.y + cy));
    if (xmin > xmax || ymin > ymax) return;
    const uint2 bbox = make_uint2((uint32_t(xmin) << 16) | ymin, (uint32_t(xmax) << 16) | ymax);
    bboxes[voxel] = bbox;
    quadrants[voxel] = mask;
    uint2 tile_min, tile_max;
    getBboxTileRect(bbox, tile_min, tile_max, grid);
    counts[voxel] = (tile_max.x - tile_min.x + 1) * (tile_max.y - tile_min.y + 1) * __popc(mask);
}

template <bool Write>
__global__ void trace(
    int rays, int first_pixel, int width, int tiles_x, const uint2* ranges,
    const uint32_t* voxels, const uint2* bboxes, const float3* lower, const float* size,
    const double* origins, const double* directions, const double* near_ranges,
    double far_range, int64_t* counts, const int64_t* offsets, int32_t* leaves,
    float* entries, float* exits) {
    const int ray = blockIdx.x * blockDim.x + threadIdx.x;
    if (ray >= rays) return;
    const int pixel = first_pixel + ray;
    const uint2 xy = make_uint2(pixel % width, pixel / width);
    const int tile = (xy.y / BLOCK_Y) * tiles_x + xy.x / BLOCK_X;
    const double* o = origins + 3 * ray;
    const double* d = directions + 3 * ray;
    const uint32_t quadrant = ((d[0] < 0.) << 2) | ((d[1] < 0.) << 1) | (d[2] < 0.);
    const double near = near_ranges == nullptr ? 0.0 : near_ranges[ray];
    double inverse[3];
    #pragma unroll
    for (int axis = 0; axis < 3; ++axis)
        inverse[axis] = fabs(d[axis]) < 1e-12 ? 0. : 1. / d[axis];
    int64_t count = 0;
    const uint2 range = ranges[tile];
    for (uint32_t idx = range.x; idx < range.y; ++idx) {
        const uint32_t value = voxels[idx];
        if (decode_order_val_4_quadrant_id(value) != quadrant) continue;
        const int leaf = decode_order_val_4_vox_id(value);
        if (!pix_in_bbox(xy, bboxes[leaf])) continue;
        const float3 minimum = lower[leaf];
        const double bounds[3] = {minimum.x, minimum.y, minimum.z};
        const double length = size[leaf];
        double start = near, stop = far_range;
        #pragma unroll
        for (int axis = 0; axis < 3; ++axis) {
            const double lo = bounds[axis], hi = lo + length;
            if (inverse[axis] == 0.) {
                if (o[axis] < lo || o[axis] >= hi) stop = start;
            } else {
                const double a = (lo - o[axis]) * inverse[axis];
                const double b = (hi - o[axis]) * inverse[axis];
                start = fmax(start, fmin(a, b));
                stop = fmin(stop, fmax(a, b));
            }
        }
        if (stop - start <= 1e-8) continue;
        if (Write) {
            const int64_t dst = offsets[ray] + count;
            leaves[dst] = leaf;
            entries[dst] = start;
            exits[dst] = stop;
        }
        ++count;
    }
    if (!Write) counts[ray] = count;
}

}  // namespace CornerTile

extern "C" int corner_tile_count(int width, int height) {
    const int64_t tiles = int64_t((width + BLOCK_X - 1) / BLOCK_X) * ((height + BLOCK_Y - 1) / BLOCK_Y);
    return (width > 65535 || height > 65535 || tiles >= (int64_t(1) << NUM_BIT_TILE_ID)) ? 0 : tiles;
}

extern "C" int project_corner_tiles(
    int voxels, int width, int height, float fx, float fy, float cx, float cy,
    const float* w2c, const float* c2w, const float3* centers, const float* lengths,
    float min_range, float max_range, uint2* bboxes, uint32_t* quadrants, uint32_t* counts,
    cudaStream_t stream) {
    const dim3 grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y);
    CornerTile::project<<<(voxels + 255) / 256, 256, 0, stream>>>(
        voxels, width, height, fx, fy, cx, cy, w2c, c2w, centers, lengths,
        min_range, max_range, grid, bboxes, quadrants, counts);
    return cudaGetLastError();
}

extern "C" size_t corner_tile_sort_bytes(int duplicates, int tiles) {
    size_t bytes = 0;
    cub::DeviceRadixSort::SortPairs(nullptr, bytes, (uint64_t*)nullptr, (uint64_t*)nullptr,
        (uint32_t*)nullptr, (uint32_t*)nullptr, duplicates, 0,
        NUM_BIT_ORDER_RANK + SVRasterTile::getHigherMsb(tiles));
    return bytes;
}

extern "C" int bin_corner_tiles(
    int voxels, int width, int height, int duplicates, const int64_t* paths,
    const uint2* bboxes, const uint32_t* quadrants, const uint32_t* counts,
    const uint32_t* scan, uint64_t* keys_in, uint64_t* keys_out, uint32_t* ids_in,
    uint32_t* ids_out, uint2* ranges, void* workspace, size_t bytes, cudaStream_t stream) {
    if (!duplicates) return cudaSuccess;
    const dim3 grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y);
    SVRasterTile::duplicateWithKeys<<<(voxels + 255) / 256, 256, 0, stream>>>(
        voxels, paths, bboxes, quadrants, counts, scan, keys_in, ids_in, grid);
    auto error = cudaGetLastError();
    if (error != cudaSuccess) return error;
    error = cub::DeviceRadixSort::SortPairs(workspace, bytes, keys_in, keys_out,
        ids_in, ids_out, duplicates, 0, NUM_BIT_ORDER_RANK + SVRasterTile::getHigherMsb(grid.x * grid.y), stream);
    if (error != cudaSuccess) return error;
    SVRasterTile::identifyTileRanges<<<(duplicates + 255) / 256, 256, 0, stream>>>(
        duplicates, keys_out, ranges);
    return cudaGetLastError();
}

extern "C" int trace_corner_tiles(
    int rays, int first, int width, const uint2* ranges, const uint32_t* voxels,
    const uint2* bboxes, const float3* lower, const float* size, const double* origin,
    const double* direction, const double* near, double far_range,
    int64_t* counts, const int64_t* offsets, int32_t* leaves, float* entries, float* exits,
    cudaStream_t stream) {
    const int grid = (rays + 127) / 128;
    const int tiles_x = (width + BLOCK_X - 1) / BLOCK_X;
    if (counts != nullptr) {
        CornerTile::trace<false><<<grid, 128, 0, stream>>>(
            rays, first, width, tiles_x, ranges, voxels, bboxes, lower, size, origin,
            direction, near, far_range, counts, nullptr, nullptr, nullptr, nullptr);
    } else {
        CornerTile::trace<true><<<grid, 128, 0, stream>>>(
            rays, first, width, tiles_x, ranges, voxels, bboxes, lower, size, origin,
            direction, near, far_range, nullptr, offsets, leaves, entries, exits);
    }
    return cudaGetLastError();
}
