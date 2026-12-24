/* SPDX-FileCopyrightText: 2019-2022 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "gpu_shader_material_interface.bsl.hh"

[[node]]
void node_wireframe(float size, const ShadingData &sd, float &fac)
{
  float3 barys = sd.barycentric_coords.xyy;
  barys.z = 1.0f - barys.x - barys.y;

  size *= 0.5f;
  float3 s = step(-size, -barys * sd.barycentric_dists);

  fac = max(s.x, max(s.y, s.z));
}

[[node]]
void node_wireframe_screenspace(float size,
                                [[resource_table]] KernelGlobals &kg,
                                const ShadingData &sd,
                                float &fac)
{
  float3 barys = sd.barycentric_coords.xyy;
  barys.z = 1.0f - barys.x - barys.y;

#if defined(GPU_FRAGMENT_SHADER) || defined(GLSL_CPP_STUBS)
  size *= (1.0f / 3.0f);
  float3 dx = gpu_dfdx(barys) * derivative_scale_get(kg);
  float3 dy = gpu_dfdy(barys) * derivative_scale_get(kg);
  float3 deltas = sqrt(dx * dx + dy * dy);

  float3 s = step(-deltas * size, -barys);

  fac = max(s.x, max(s.y, s.z));
#else
  fac = 1.0f;
#endif
}

/* WebGPU has no barycentric coordinates: `corner` is a color of the triangle corners, zero for curves etc. */
[[node]]
void node_wireframe_attribute(float size, float4 corner, const ShadingData &sd, float &fac)
{
  if (dot(corner.xyz, float3(1.0f)) == 0.0f) {
    node_wireframe(size, sd, fac);
    return;
  }
  float3 barys = corner.xyz;
  float3 dists = float3(0.0f);
#if defined(GPU_FRAGMENT_SHADER) || defined(GLSL_CPP_STUBS)
  /* Like init_globals_mesh(). */
  float wp_delta = length(gpu_dfdx(sd.P)) + length(gpu_dfdy(sd.P));
  float bc_delta = length(gpu_dfdx(barys)) + length(gpu_dfdy(barys));
  dists = ((bc_delta > 0.0f) ? wp_delta / bc_delta : 0.0f) * (1.0f - barys);
#endif

  size *= 0.5f;
  float3 s = step(-size, -barys * dists);

  fac = max(s.x, max(s.y, s.z));
}

[[node]]
void node_wireframe_screenspace_attribute(float size,
                                          float4 corner,
                                          [[resource_table]] KernelGlobals &kg,
                                          const ShadingData &sd,
                                          float &fac)
{
  if (dot(corner.xyz, float3(1.0f)) == 0.0f) {
    node_wireframe_screenspace(size, kg, sd, fac);
    return;
  }
#if defined(GPU_FRAGMENT_SHADER) || defined(GLSL_CPP_STUBS)
  float3 barys = corner.xyz;
  size *= (1.0f / 3.0f);
  float3 dx = gpu_dfdx(barys) * derivative_scale_get(kg);
  float3 dy = gpu_dfdy(barys) * derivative_scale_get(kg);
  float3 deltas = sqrt(dx * dx + dy * dy);

  float3 s = step(-deltas * size, -barys);

  fac = max(s.x, max(s.y, s.z));
#else
  fac = 1.0f;
#endif
}
