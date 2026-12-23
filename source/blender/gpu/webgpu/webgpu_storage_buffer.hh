/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup gpu
 *
 * WebGPU storage buffer (SSBO equivalent). Keeps a CPU shadow copy so the
 * object is usable even before a WGPUDevice exists (e.g. headless `node -b`,
 * where emscripten_webgpu_get_device() returns null); real GPU buffers are
 * created/updated lazily once a device is available. This lets the draw
 * manager / EEVEE drive the backend and surfaces the next required object,
 * while remaining correct in the browser where the device is present.
 */

#pragma once

#include "gpu_storage_buffer_private.hh"

#include <webgpu/webgpu.h>

namespace blender::gpu {

class WebGPUContext;

class WebGPUStorageBuf : public StorageBuf {
 private:
  /** Lazily-created GPU buffer; null until a device is available. */
  WGPUBuffer buffer_ = nullptr;
  /** Reused MapRead staging buffer for read() (D6: a new one per read leaked ~10 JS wrappers/s). */
  WGPUBuffer read_staging_ = nullptr;
  size_t read_staging_size_ = 0;
  GPUUsageType usage_ = GPUUsageType(-1);
  int slot_ = -1;
  /** Allocation size, rounded up to 4 bytes as WebGPU requires. */
  size_t alloc_size_ = 0;
  /* CPU shadow updated while no GPU context was active; upload on next bind. */
  bool dirty_ = false;
  bool cpu_written_ = false; /* G3: update() ran at least once (else the shadow is only zeros/clears) */

  /** Last clear(), stands in for the shadow when read() cannot map. */
  uint32_t clear_value_ = 0;

  /** Allocate the CPU shadow (data_). Buffers that only the GPU writes have none. */
  void ensure_shadow();
  /** The data is on the GPU. Only small buffers keep their copy, for read() when the map fails. */
  void free_shadow(bool any_size = false);
  /** Create the GPU buffer if a device is up. */
  void ensure_buffer();
  /* Swap in a fresh WGPUBuffer for whole-buffer rewrites mid-pass (see impl). */
  bool cow_if_pass_open(WebGPUContext *ctx);

 public:
  WebGPUStorageBuf(size_t size, GPUUsageType usage, const char *name);
  ~WebGPUStorageBuf() override;

  void update(const void *data) override;
  void bind(int slot) override;
  void unbind() override;
  void clear(uint32_t clear_value) override;
  void copy_sub(VertBuf *src, uint dst_offset, uint src_offset, uint copy_size) override;
  void read(void *data) override;
  void async_flush_to_host() override;
  void sync_as_indirect_buffer() override;

  WGPUBuffer buffer()
  {
    ensure_buffer();
    return buffer_;
  }
};

}  // namespace blender::gpu
