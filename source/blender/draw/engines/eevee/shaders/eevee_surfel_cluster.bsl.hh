/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "eevee_surfel_list.bsl.hh"

namespace eevee::surfel {

struct Resources {
  /* List start per irradiance sample (WebGPU has no image atomics, see #cluster_list_index). */
  [[storage(0, read_write)]] int (&cluster_list_buf)[];
};

/**
 * Takes scene surfel representation and build list of surfels inside 3D cells.
 *
 * The lists head are allocated to fit the probe samples granularity.
 *
 * Dispatch 1 thread per surfel.
 */
[[compute, local_size(SURFEL_GROUP_SIZE)]]
void build_cluster([[resource_table]] Resources &srt,
                   [[resource_table]] SurfelData &surfels,
                   [[global_invocation_id]] const uint3 global_id)
{
  int surfel_index = int(global_id.x);
  if (surfel_index >= int(surfels.capture_info_buf.surfel_len)) {
    return;
  }

  int3 cluster = eevee::surfel::cluster_index_get(
      surfels.capture_info_buf.irradiance_grid_size,
      surfels.capture_info_buf.irradiance_grid_world_to_local,
      surfels.surfel_buf[surfel_index].position);
  /* For debugging. */
  surfels.surfel_buf[surfel_index].cluster_id = cluster.x + cluster.y * 1000 + cluster.z * 1000000;
  /* NOTE: We only need to init the `cluster_list_buf` to -1 for the whole list to be valid since
   * every surfel will load its `next` value from the list head. */
  int list_index = cluster_list_index(surfels.capture_info_buf.irradiance_grid_size, cluster);
  surfels.surfel_buf[surfel_index].next = atomicExchange(srt.cluster_list_buf[list_index],
                                                         surfel_index);
}

}  // namespace eevee::surfel

PipelineCompute eevee_surfel_cluster_build(eevee::surfel::build_cluster);
