/* SPDX-FileCopyrightText: 2022-2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Shader that down-sample depth buffer, creating a Hierarchical-Z buffer.
 * Saves max value of each 2x2 texel in the mipmap above the one we are
 * rendering to. Adapted from
 * http://rastergrid.com/blog/2010/10/hierarchical-z-map-based-occlusion-culling/
 *
 * Major simplification has been made since we pad the buffer to always be
 * bigger than input to avoid mipmapping misalignment.
 *
 * Start by copying the base level by quad loading the depth.
 * Then each thread compute it's local depth for level 1.
 * After that we use shared variables to do inter thread communication and
 * downsample to max level.
 */

#pragma once

#include "gpu_shader_compat.hh"

namespace eevee {

/* CurrentLayerHiZ. */
struct HiZ {
  [[sampler(HIZ_TEX_SLOT)]] sampler2D hiz_tx;

  /* Replaces [[early_fragment_tests]] on WebGPU, for a pass that draws with DEPTH_EQUAL after a pre-pass (the HiZ is updated in
   * between). The HiZ holds 1 - depth buffer. The margin is for WebKit, which does not guarantee the same depth in two shaders. */
  void webgpu_hidden_surface_set(float4 frag_co)
  {
#ifdef GPU_WEBGPU
    webgpu_surface_hidden_set((1.0f - frag_co.z) > texelFetch(hiz_tx, int2(frag_co.xy), 0).r + 5e-7f);
#endif
  }

  /* Same for the world, drawn after the surfaces. */
  void webgpu_hidden_world_set(float4 frag_co)
  {
#ifdef GPU_WEBGPU
    /* 1 pixel = the dummy texture, nothing was drawn. */
    webgpu_surface_hidden_set(textureSize(hiz_tx, 0).x > 1 &&
                              texelFetch(hiz_tx, int2(frag_co.xy), 0).r < 1.0f);
#endif
  }
};

struct PreviousLayerHiZ {
  [[sampler(HIZ_PREVIOUS_LAYER_TEX_SLOT)]] sampler2D hiz_prev_tx;
};

struct PreviousLayerRadiance {
  [[sampler(RADIANCE_PREVIOUS_LAYER_TEX_SLOT)]] sampler2D previous_layer_radiance_tx;
};

}  // namespace eevee
