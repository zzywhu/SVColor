/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

/*************************************************************************
Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.

NVIDIA CORPORATION and its licensors retain all intellectual property
and proprietary rights in and to this software, related documentation
and any modifications thereto.  Any use, reproduction, disclosure or
distribution of this software and related documentation without an express
license agreement from NVIDIA CORPORATION is strictly prohibited.
*************************************************************************/

#pragma once

// Binning helpers from SVRaster forward.cu for the opt-in corner renderer.

#include "auxiliary.h"
#include <cooperative_groups.h>

namespace SVRasterTile {

// Helper function to find the next-highest bit of the MSB on the CPU.
inline uint32_t getHigherMsb(uint32_t n)
{
    uint32_t msb = sizeof(n) * 4;
    uint32_t step = msb;
    while (step > 1)
    {
        step /= 2;
        if (n >> msb)
            msb += step;
        else
            msb -= step;
    }
    if (n >> msb)
        msb++;
    return msb;
}

// Duplicate each voxel by #tiles x #cam_quadrant it touches.
__global__ void duplicateWithKeys(
    int P,
    const int64_t* octree_paths,
    const uint2* bboxes,
    const uint32_t* cam_quadrant_bitsets,
    const uint32_t* n_duplicates,
    const uint32_t* n_duplicates_scan,
    uint64_t* vox_list_keys_unsorted,
    uint32_t* vox_list_unsorted,
    dim3 grid)
{
    auto idx = cooperative_groups::this_grid().thread_rank();
    if (idx >= P || n_duplicates[idx] == 0)
        return;

    // Find this voxel's array offset in buffer for writing the key/value.
    uint32_t off = (idx == 0) ? 0 : n_duplicates_scan[idx - 1];
    uint2 tile_min, tile_max;
    getBboxTileRect(bboxes[idx], tile_min, tile_max, grid);

    // For each tile that the bounding rect overlaps, emit a key/value pair.
    // The key bit structure is [  tile ID  |  order_rank  ],
    // so the voxels are first sorted by tile and then by order_ranks.
    // The value bit structure is [  quadrant ID  |  voxel ID  ].
    const uint64_t octree_path = octree_paths[idx];
    uint32_t quadrant_bitsets = cam_quadrant_bitsets[idx];
    for (int quadrant_id = 0; quadrant_id < 8; quadrant_id++)
    {
        if ((quadrant_bitsets & (1 << quadrant_id)) == 0)
            continue;

        // Compute order_rank for the voxel in this quadrant.
        uint64_t order_rank = compute_order_rank(octree_path, quadrant_id);

        // Duplicate result to touched tiles.
        for (int y = tile_min.y; y <= tile_max.y; y++)
        {
            for (int x = tile_min.x; x <= tile_max.x; x++)
            {
                uint64_t tile_id = y * grid.x + x;
                vox_list_keys_unsorted[off] = encode_order_key(tile_id, order_rank);
                vox_list_unsorted[off] = encode_order_val(idx, quadrant_id);
                off++;
            }
        }
    }

    if (off != n_duplicates_scan[idx])
    {
        // TODO: remove sanity check.
        printf("Number of duplication mismatch !???");
        __trap();
    }
}

// The sorted vox_list_keys is now as:
//   [--sorted voxels for tile 1--  --sorted voxels for tile 2--  ...]
// We want to identify the start/end index of each tile from this list.
__global__ void identifyTileRanges(int L, uint64_t* vox_list_keys, uint2* ranges)
{
    auto idx = cooperative_groups::this_grid().thread_rank();
    if (idx >= L)
        return;

    // Read tile ID from key. Update start/end of tile range if at limit.
    uint64_t key = vox_list_keys[idx];
    uint32_t currtile = key >> NUM_BIT_ORDER_RANK;
    if (idx == 0)
        ranges[currtile].x = 0;
    else
    {
        uint32_t prevtile = vox_list_keys[idx - 1] >> NUM_BIT_ORDER_RANK;
        if (currtile != prevtile)
        {
            ranges[prevtile].y = idx;
            ranges[currtile].x = idx;
        }
    }
    if (idx == L - 1)
        ranges[currtile].y = L;
}

}  // namespace SVRasterTile
