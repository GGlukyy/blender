/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup gpu
 */

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

#include "MEM_guardedalloc.h"

#include "webgpu_context.hh"
#include "webgpu_storage_buffer.hh"
#include "webgpu_vertex_buffer.hh"

namespace blender::gpu {

static WebGPUContext *webgpu_context_get()
{
  return static_cast<WebGPUContext *>(Context::get());
}

WebGPUStorageBuf::WebGPUStorageBuf(size_t size, GPUUsageType usage, const char *name)
    : StorageBuf(size, name)
{
  usage_ = usage;
  /* WebGPU buffer sizes must be a multiple of 4 bytes. */
  alloc_size_ = (size + 3) & ~size_t(3);
}

WebGPUStorageBuf::~WebGPUStorageBuf()
{
  if (WebGPUContext *ctx = static_cast<WebGPUContext *>(Context::get())) {
    wgpu_scrub_buffer_all_contexts(buffer_);
  }
  if (buffer_) {
    wgpu_buffer_free(buffer_);
    buffer_ = nullptr;
  }
  if (read_staging_) {
    wgpu_buffer_free(read_staging_);
    read_staging_ = nullptr;
  }
  free_shadow(true);
}

void WebGPUStorageBuf::free_shadow(const bool any_size)
{
  if (data_ == nullptr || (!any_size && alloc_size_ <= (1 << 12))) {
    return;
  }
  g_shadow_ssbo -= (long long)alloc_size_;
  if (!cpu_written_) {
    g_shadow_ssbo_gpuonly -= (long long)alloc_size_;
  }
  MEM_SAFE_DELETE_VOID(data_);
  cpu_written_ = false;
}

void WebGPUStorageBuf::ensure_shadow()
{
  if (data_ == nullptr) {
    data_ = MEM_new_zeroed(alloc_size_, "WebGPUStorageBuf");
    g_shadow_ssbo += (long long)alloc_size_;
    g_shadow_ssbo_gpuonly += (long long)alloc_size_;
  }
}

void WebGPUStorageBuf::ensure_buffer()
{
  if (buffer_ != nullptr) {
    return;
  }
  WebGPUContext *ctx = webgpu_context_get();
  if (ctx == nullptr || ctx->device() == nullptr) {
    /* No device yet (e.g. headless node). Created lazily later. */
    return;
  }
  WGPUBufferDescriptor desc = {};
  desc.size = alloc_size_;
  desc.usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst |
               WGPUBufferUsage_Indirect | WGPUBufferUsage_Vertex;
  desc.mappedAtCreation = false;
  buffer_ = wgpuDeviceCreateBuffer(ctx->device(), &desc);
  /* Upload whatever the CPU shadow currently holds (fresh buffer — a queued
   * write cannot affect recorded work, no flush needed). No shadow: a new buffer is all zeros. */
  if (buffer_ && data_) {
    wgpu_counted_write(ctx->queue(), buffer_, 0, data_, alloc_size_);
  }
}

/* Copy-on-write for whole-buffer rewrites while a pass records: the recorded
 * draws keep their refs to the old buffer; a fresh one avoids both the
 * retroactive-write hazard and a full submit per update. Only valid because the
 * caller rewrites the ENTIRE buffer from the CPU shadow (any GPU-written
 * content is overwritten either way). */
bool WebGPUStorageBuf::cow_if_pass_open(WebGPUContext *ctx)
{
  if (!ctx->pass_open() || buffer_ == nullptr) {
    return false;
  }
  WGPUBufferDescriptor desc = {};
  desc.size = alloc_size_;
  desc.usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst |
               WGPUBufferUsage_Indirect | WGPUBufferUsage_Vertex;
  WGPUBuffer fresh = wgpu_buffer_acquire(ctx->device(), &desc);
  if (fresh == nullptr) {
    return false;
  }
  ctx->rebind_buffer(buffer_, fresh);
  wgpu_buffer_free(buffer_);
  buffer_ = fresh;
  return true;
}

void WebGPUStorageBuf::update(const void *data)
{
  if (size_in_bytes_ > (size_t(1) << 31)) {
    return;
  }
  ensure_buffer();
  WebGPUContext *ctx = webgpu_context_get();
  if (data && data_ == nullptr && alloc_size_ > (1 << 12) && buffer_ && ctx && ctx->queue()) {
    /* Straight to the GPU, no copy (GPU subdivision of a real scene kept 1 GB of them). */
    cow_if_pass_open(ctx);
    const size_t whole = size_in_bytes_ & ~size_t(3);
    wgpu_counted_write(ctx->queue(), buffer_, 0, data, whole);
    if (whole != size_in_bytes_) {
      uint32_t last = 0;
      memcpy(&last, static_cast<const uchar *>(data) + whole, size_in_bytes_ - whole);
      wgpu_counted_write(ctx->queue(), buffer_, whole, &last, sizeof(last));
    }
    dirty_ = false;
    return;
  }
  ensure_shadow();
  if (data) {
    /* NOTE: no unchanged-data early-out here — storage buffers can be
     * GPU-written (compute) after our upload, so the CPU shadow matching the
     * new data does NOT mean the GPU copy does. */
    memcpy(data_, data, size_in_bytes_);
    if (!cpu_written_) {
      cpu_written_ = true;
      g_shadow_ssbo_gpuonly -= (long long)alloc_size_;
    }
  }
  if (buffer_ && ctx && ctx->queue()) {
    cow_if_pass_open(ctx);
    wgpu_counted_write(ctx->queue(), buffer_, 0, data_, alloc_size_);
    dirty_ = false;
    free_shadow();
  }
  else {
    /* No context/device right now: upload at the next bind (else the GPU copy
     * silently stays stale — this froze the per-sample RNG data). */
    dirty_ = true;
  }
}

void WebGPUStorageBuf::bind(int slot)
{
  slot_ = slot;
  ensure_buffer();
  WebGPUContext *ctx = webgpu_context_get();
  if (dirty_ && buffer_ && data_ && ctx && ctx->queue()) {
    cow_if_pass_open(ctx);
    wgpu_counted_write(ctx->queue(), buffer_, 0, data_, alloc_size_);
    dirty_ = false;
    free_shadow();
  }
  /* Record into the context binding table; the bind group is assembled at
   * draw/dispatch time from these + the pipeline's auto layout. */
  if (ctx) {
    ctx->bind_ssbo(slot, buffer_);
  }
}

void WebGPUStorageBuf::unbind()
{
  WebGPUContext *ctx = webgpu_context_get();
  if (ctx && slot_ >= 0) {
    ctx->unbind_ssbo(slot_);
  }
  slot_ = -1;
}

void WebGPUStorageBuf::clear(uint32_t clear_value)
{
  ensure_buffer();
  clear_value_ = clear_value;
  WebGPUContext *ctx = webgpu_context_get();
  const bool use_gpu = buffer_ && ctx && ctx->queue();
  if (!use_gpu) {
    ensure_shadow();
    dirty_ = true;
  }
  if (data_) {
    /* Fill the CPU shadow with the repeated 32-bit clear value. */
    std::fill_n(static_cast<uint32_t *>(data_), alloc_size_ / sizeof(uint32_t), clear_value);
  }
  if (!use_gpu) {
    return;
  }
  dirty_ = false;
  if (clear_value == 0) {
    /* Recorded in order with the draws and dispatches, no copy of the buffer needed. */
    wgpuCommandEncoderClearBuffer(ctx->ensure_encoder(), buffer_, 0, alloc_size_);
    return;
  }
  cow_if_pass_open(ctx);
  const std::vector<uint32_t> chunk(std::min(alloc_size_, size_t(1) << 20) / sizeof(uint32_t), clear_value);
  for (size_t ofs = 0; ofs < alloc_size_; ofs += chunk.size() * sizeof(uint32_t)) {
    wgpu_counted_write(ctx->queue(), buffer_, ofs, chunk.data(), std::min(alloc_size_ - ofs, chunk.size() * sizeof(uint32_t)));
  }
}

void WebGPUStorageBuf::copy_sub(VertBuf *src, uint dst_offset, uint src_offset, uint copy_size)
{
  WebGPUContext *ctx = webgpu_context_get();
  WGPUBuffer src_buffer = src ? static_cast<WebGPUVertexBuffer *>(src)->wgpu_buffer() : nullptr;
  if (ctx == nullptr || ctx->device() == nullptr || src_buffer == nullptr || copy_size == 0) {
    return;
  }
  ensure_buffer();
  if (dirty_ && data_ && buffer_) {
    cow_if_pass_open(ctx);
    wgpu_counted_write(ctx->queue(), buffer_, 0, data_, alloc_size_);
    dirty_ = false;
  }
  ctx->copy_buffer(src_buffer, src_offset, buffer_, dst_offset, copy_size);
}

bool wgpu_canvas_read_buffer(WGPUDevice dev, WGPUBuffer buf, size_t size, void *dst); /* webgpu_context.cc */

void WebGPUStorageBuf::read(void *data)
{
  if (data == nullptr) {
    return;
  }
  WebGPUContext *ctx = webgpu_context_get();
  if (ctx != nullptr && ctx->device() != nullptr && buffer_ != nullptr) {
    /* Real GPU readback: flush recorded work, copy into a MapRead staging
     * buffer, block on the map (JSPI / WaitAny — same path as select-id
     * picks). Falls back to the host mirror on map failure. */
    ctx->flush_if_pass_open("ssbo_read");
    if (wgpu_canvas_read_buffer(ctx->device(), buffer_, size_in_bytes_, data)) {
      if (data_ && data_ != data) {
        memcpy(data_, data, size_in_bytes_); /* Keep the host mirror coherent. */
      }
      return;
    }
    /* Mapping needs JSPI: after the first failure do not copy and submit for nothing at every redraw (shadow statistics). */
    static bool s_map_works = true;
    const size_t asz = (size_in_bytes_ + 3) & ~size_t(3);
    if (read_staging_ != nullptr && read_staging_size_ != asz) {
      wgpu_buffer_free(read_staging_);
      read_staging_ = nullptr;
    }
    if (read_staging_ == nullptr && s_map_works) {
      WGPUBufferDescriptor bd = {};
      bd.label = {"ssbo_read_staging", WGPU_STRLEN};
      bd.size = asz;
      bd.usage = WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst;
      read_staging_ = wgpuDeviceCreateBuffer(ctx->device(), &bd);
      read_staging_size_ = asz;
    }
    WGPUBuffer st = read_staging_;
    if (st != nullptr) {
      WGPUCommandEncoder enc = ctx->ensure_encoder();
      if (enc != nullptr) {
        wgpuCommandEncoderCopyBufferToBuffer(enc, buffer_, 0, st, 0, asz);
        ctx->flush_encoder();
        std::vector<uint8_t> tmp(asz);
        if (ctx->map_read_sync(st, asz, tmp.data())) {
          memcpy(data, tmp.data(), size_in_bytes_);
          if (data_) {
            /* Keep the host mirror coherent. */
            memcpy(data_, tmp.data(), size_in_bytes_);
          }
          return; /* Staging buffer is unmapped again by map_read_sync -> reusable. */
        }
      }
      /* Failed map: state unknown, never reuse. */
      s_map_works = false;
      wgpu_buffer_free(st);
      read_staging_ = nullptr;
    }
  }
  /* Fallback: last host-written contents. */
  if (data_) {
    memcpy(data, data_, size_in_bytes_);
  }
  else {
    const std::vector<uint32_t> words(alloc_size_ / sizeof(uint32_t), clear_value_);
    memcpy(data, words.data(), size_in_bytes_);
  }
}

void WebGPUStorageBuf::async_flush_to_host()
{
  /* No-op until async readback is wired (see read()). */
}

void WebGPUStorageBuf::sync_as_indirect_buffer()
{
  ensure_buffer();
  /* The buffer is already created with WGPUBufferUsage_Indirect. */
}

}  // namespace blender::gpu
