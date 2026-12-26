/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup gpu
 *
 * Render pipelines of EEVEE materials in the interactive viewport compile in the background (createRenderPipelineAsync).
 * The browser compiles a synchronous pipeline before anything else of the page reaches the GPU: a real scene (150 pipelines,
 * 2-10 s each) froze the whole window for minutes on the first Material Preview.
 *
 * A draw whose pipeline is not there yet is skipped and noted; EEVEE draws the default surface until the material is ready
 * (the same path as a shader that is still in the compile queue) and starts its accumulation again after a skipped draw.
 * Everything else (final render, previews, light probes, Workbench, overlays) stays synchronous.
 */

#pragma once

#include <cstdint>

namespace blender::gpu {

class Shader;

/** On around the viewport's main view only. */
void wgpu_async_pipelines_set(bool enable);
bool wgpu_async_pipelines_enabled();

/** True: the material's shader can not draw everything yet (not translated or pipelines are compiling).
 * Translates it when \a translate is set. */
bool wgpu_shader_is_waiting(Shader *shader, bool translate);
/** Rises whenever the last pending pipeline of a shader arrives, 0 = never waited. */
uint64_t wgpu_shader_ready_stamp(Shader *shader);
uint64_t wgpu_shader_ready_stamp_global();

/** Number of pipelines that compile now. */
int wgpu_async_pipelines_pending();
/** Materials that still wait in EEVEE's own queue, reported with every viewport sample (only for #blender_web_pipelines_pending). */
void wgpu_queued_materials_set(int count);
/** Draws skipped since the last call. */
bool wgpu_async_skipped_take(bool &r_shadow);

}  // namespace blender::gpu
