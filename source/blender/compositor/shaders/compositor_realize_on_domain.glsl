/* SPDX-FileCopyrightText: 2022-2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_realize_on_domain_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_realize_on_domain_bicubic_float)

#include "gpu_shader_bicubic_sampler.bsl.hh"
#include "gpu_shader_compositor_texture_utilities.glsl"
#include "gpu_shader_math_matrix_transform.bsl.hh"

/* WebGPU has no border color, its sampler clamps to the edge: RealizeOnDomainOperation puts the axes that clip into the unused
 * last row of the transformation (1 = nearest, 2 = bilinear), fade to zero like the border would. */
#ifdef GPU_WEBGPU
float border_weight(float2 coordinates, float2 size, float2 blur)
{
  const float2 clip = float2(transformation[0].w, transformation[1].w);
  const float2 texel = coordinates * size;
  const float2 linear = clamp(texel / blur + 0.5f, 0.0f, 1.0f) * clamp((size - texel) / blur + 0.5f, 0.0f, 1.0f);
  const float2 nearest = float2(greaterThanEqual(texel, float2(0.0f))) * float2(lessThan(texel, size));
  const float2 weight = mix(float2(1.0f), mix(nearest, linear, greaterThan(clip, float2(1.5f))), greaterThan(clip, float2(0.5f)));
  return weight.x * weight.y;
}
float4 apply_border(float4 color, float weight)
{
  return color * weight;
}
int4 apply_border(int4 value, float weight)
{
  return weight > 0.5f ? value : int4(0);
}
#  define BORDER(value, coordinates) \
    apply_border(value, border_weight(coordinates, float2(textureSize(input_tx, 0).xy), float2(1.0f)))
#else
#  define BORDER(value, coordinates) value
#endif

#if defined(ENTRY_POINT_realize_on_domain) || defined(GLSL_CPP_STUBS)
void realize_on_domain()
{
  const int2 texel = int2(gl_GlobalInvocationID.xy);
  const float2 coordinates = transform_point(to_float3x3(transformation), float2(texel));
  imageStore(domain_img, texel, BORDER(texture(input_tx, coordinates), coordinates));
}
#endif

#if defined(ENTRY_POINT_realize_on_domain_float4x4) || defined(GLSL_CPP_STUBS)
void realize_on_domain_float4x4()
{
  const int2 texel = int2(gl_GlobalInvocationID.xy);
  const float2 coordinates = transform_point(to_float3x3(transformation), float2(texel));
  /* Each column of the matrix is stored in one layer of the texture. */
  for (int i = 0; i < 4; i++) {
    imageStore(domain_img,
               int3(texel, i),
               BORDER(texture(input_tx, float3(coordinates, float(i))), coordinates));
  }
}
#endif

#if defined(ENTRY_POINT_realize_on_domain_bicubic) || defined(GLSL_CPP_STUBS)
void realize_on_domain_bicubic()
{
  const int2 texel = int2(gl_GlobalInvocationID.xy);
  const float2 coordinates = transform_point(to_float3x3(transformation), float2(texel));
  imageStore(domain_img, texel, BORDER(texture_bicubic(input_tx, coordinates), coordinates));
}
#endif

#if defined(ENTRY_POINT_realize_on_domain_anisotropic) || defined(GLSL_CPP_STUBS)
void realize_on_domain_anisotropic()
{
  const int2 texel = int2(gl_GlobalInvocationID.xy);
  const float2 coordinates = transform_point(to_float3x3(transformation), float2(texel));
  imageStore(domain_img,
             texel,
#ifdef GPU_WEBGPU
             apply_border(
                 textureGrad(input_tx, coordinates, transformation[0].xy, transformation[1].xy),
                 border_weight(coordinates,
                               float2(textureSize(input_tx, 0)),
                               max(float2(1.0f),
                                   (abs(transformation[0].xy) + abs(transformation[1].xy)) *
                                       float2(textureSize(input_tx, 0)))))
#else
             textureGrad(input_tx, coordinates, transformation[0].xy, transformation[1].xy)
#endif
  );
}
#endif
