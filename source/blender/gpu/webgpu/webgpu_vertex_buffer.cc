/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup gpu
 */

#include <cstring>

#include "webgpu_context.hh"
#include "webgpu_vertex_buffer.hh"

namespace blender::gpu {

void WebGPUVertexBuffer::shadow_account()
{
  const size_t n = data_ ? this->size_alloc_get() : 0;
  g_shadow_vbo += (long long)n - (long long)shadow_counted_;
  shadow_counted_ = n;
}

WebGPUVertexBuffer::WebGPUVertexBuffer()
{
  /* A buffer that is only filled by the GPU never gets another one (cache of the point expansion, addresses are reused). */
  gen_ = webgpu_buffer_gen_next();
}

WebGPUVertexBuffer::~WebGPUVertexBuffer()
{
  if (WebGPUContext *ctx = static_cast<WebGPUContext *>(Context::get())) {
    wgpu_scrub_buffer_all_contexts(buffer_);
  }
  if (buffer_) {
    wgpu_buffer_free(buffer_);
  }
  MEM_SAFE_DELETE(data_);
  shadow_account();
}

void WebGPUVertexBuffer::acquire_data()
{
  if (usage_ == GPU_USAGE_DEVICE_ONLY) {
    return;
  }
  MEM_SAFE_DELETE(data_);
  data_ = MEM_new_array_uninitialized<uchar>(this->size_alloc_get(), __func__);
  shadow_account();
}

void WebGPUVertexBuffer::resize_data()
{
  if (usage_ == GPU_USAGE_DEVICE_ONLY) {
    return;
  }
  data_ = static_cast<uchar *>(
      MEM_realloc_uninitialized(data_, sizeof(uchar) * this->size_alloc_get()));
  shadow_account();
}

void WebGPUVertexBuffer::release_data()
{
  if (buffer_) {
    /* Drop stale SSBO/texbuf bindings: the buffer is destroyed after the next submit (M2). */
    if (WebGPUContext *ctx = static_cast<WebGPUContext *>(Context::get())) {
      wgpu_scrub_buffer_all_contexts(buffer_);
    }
    wgpu_buffer_free(buffer_);
    buffer_ = nullptr;
    buffer_size_ = 0;
  }
  MEM_SAFE_DELETE(data_);
  shadow_account();
}

/* Size to bind for a texel buffer of floats: the element size travels in it (see promote_texel_buffers). */
size_t WebGPUVertexBuffer::texel_bind_size() const
{
  const size_t element = format.stride;
  return ((this->size_used_get() + 15) & ~size_t(15)) + (element < 16 ? (element + 3) & ~size_t(3) : 0);
}

void WebGPUVertexBuffer::ensure_buffer()
{
  const size_t needed = this->size_used_get();
  const size_t padded = (format.attr_len == 1 && format.stride < 16) ? this->texel_bind_size() : needed;
  if (buffer_ && buffer_size_ >= padded) {
    return;
  }
  WebGPUContext *ctx = WebGPUContext::get();
  if (ctx == nullptr || ctx->device() == nullptr || needed == 0) {
    return;
  }
  WGPUBuffer old_buffer = buffer_;
  buffer_ = nullptr;
  /* WGPU requires buffer size be a multiple of 4. */
  buffer_size_ = (padded + 3) & ~size_t(3);
  WGPUBufferDescriptor desc = {};
  desc.size = buffer_size_;
  desc.usage = WGPUBufferUsage_Vertex | WGPUBufferUsage_CopyDst | WGPUBufferUsage_Storage |
               WGPUBufferUsage_CopySrc;
  buffer_ = data_ ? wgpu_buffer_acquire(ctx->device(), &desc) : wgpuDeviceCreateBuffer(ctx->device(), &desc);
  if (old_buffer) {
    /* Growth while bound as SSBO/texbuf: point the bind tables at the new buffer, then destroy the
     * old one after the next submit (M2). */
    ctx->rebind_buffer(old_buffer, buffer_);
    wgpu_buffer_free(old_buffer);
  }
}

/* Copy-on-write: updating a live buffer while a pass is recording would either
 * retroactively change what earlier draws read (queue writes execute before the
 * pass's submit) or force a full submit per update (pathological — BLF text
 * updates a VBO per run). A fresh buffer isolates the recorded draws: the pass
 * encoder holds refs to the old one. Requires the CPU shadow (full contents). */
bool WebGPUVertexBuffer::cow_if_pass_open(WebGPUContext *ctx, const bool full)
{
  if (!ctx->pass_open() || buffer_ == nullptr || (data_ == nullptr && !full)) {
    return false;
  }
  WGPUBufferDescriptor desc = {};
  desc.size = buffer_size_;
  desc.usage = WGPUBufferUsage_Vertex | WGPUBufferUsage_CopyDst | WGPUBufferUsage_Storage |
               WGPUBufferUsage_CopySrc;
  WGPUBuffer fresh = wgpu_buffer_acquire(ctx->device(), &desc);
  if (fresh == nullptr) {
    return false;
  }
  ctx->rebind_buffer(buffer_, fresh); /* VBOs can be bound as SSBOs. */
  wgpu_buffer_free(buffer_);
  buffer_ = fresh;
  return true;
}

void WebGPUVertexBuffer::upload_data()
{
  gen_ = webgpu_buffer_gen_next();
  ensure_buffer();
  WebGPUContext *ctx = WebGPUContext::get();
  if (buffer_ && ctx && ctx->queue() && data_) {
    const size_t used = this->size_used_get();
    cow_if_pass_open(ctx);
    wgpu_counted_write(ctx->queue(), buffer_, 0, data_, (used + 3) & ~size_t(3));
  }
  /* G3: like GL/VK/Metal, the data is on the GPU now. DIRTY was never cleared, so wgpu_buffer() re-uploaded
   * every VBO on every draw (1M-tri mesh: ~140 MB per frame in Object Mode, ~250 MB in Edit Mode, each a
   * COW buffer inside a pass). No context yet: stay DIRTY so the first draw uploads. */
  if (buffer_ && ctx && ctx->queue()) {
    flag &= ~GPU_VERTBUF_DATA_DIRTY;
    flag |= GPU_VERTBUF_DATA_UPLOADED;
    if (usage_ == GPU_USAGE_STATIC && data_) {
      /* Like GL. WGPU_VBO_KEEP=1 = the old way, for A/B. */
      static const bool keep = getenv("WGPU_VBO_KEEP") != nullptr;
      if (!keep) {
        MEM_SAFE_DELETE(data_);
        shadow_account();
      }
    }
  }
}

void WebGPUVertexBuffer::update_sub(uint start, uint len, const void *data)
{
  gen_ = webgpu_buffer_gen_next();
  if (data_) {
    memcpy(data_ + start, data, len);
  }
  ensure_buffer();
  WebGPUContext *ctx = WebGPUContext::get();
  if (buffer_ && ctx && ctx->queue()) {
    if (cow_if_pass_open(ctx, start == 0 && len >= this->size_used_get())) {
      /* Fresh buffer: upload the FULL shadow (it includes this sub-range). */
      wgpu_counted_write(
          ctx->queue(), buffer_, 0, data_ ? data_ : data, (this->size_used_get() + 3) & ~size_t(3));
    }
    else {
      /* No shadow to rebuild from: preserve GL ordering the expensive way. */
      ctx->flush_if_pass_open("vbo_sub");
      wgpu_counted_write(ctx->queue(), buffer_, start, data, (len + 3) & ~size_t(3));
    }
  }
}

void WebGPUVertexBuffer::copy_sub(VertBuf &source_buf,
                                  uint source_first_vertex,
                                  uint dest_first_vertex,
                                  uint vertex_len)
{
  /* N1b (5.3): new pure virtual. Through the CPU shadow when there is one: the copy keeps a shadow then. */
  const uint stride = format.stride;
  const uchar *src = static_cast<WebGPUVertexBuffer &>(source_buf).cpu_data();
  if (!src) {
    gen_ = webgpu_buffer_gen_next();
    WebGPUContext *ctx = WebGPUContext::get();
    WGPUBuffer src_buffer = static_cast<WebGPUVertexBuffer &>(source_buf).wgpu_buffer(), dst_buffer = this->wgpu_buffer();
    if (ctx && src_buffer && dst_buffer) {
      ctx->copy_buffer(src_buffer, size_t(source_first_vertex) * stride, dst_buffer, size_t(dest_first_vertex) * stride, size_t(vertex_len) * stride);
    }
    return;
  }
  this->update_sub(dest_first_vertex * stride, vertex_len * stride, src + size_t(source_first_vertex) * stride);
}

void WebGPUVertexBuffer::bind_as_ssbo(uint binding)
{
  WebGPUContext *ctx = WebGPUContext::get();
  if (ctx) {
    ctx->bind_ssbo(int(binding), wgpu_buffer());
  }
}

void WebGPUVertexBuffer::bind_as_texture(uint binding)
{
  /* Texel buffer: the shader reads this buffer through a read-only storage binding
   * (see promote_texel_buffers in webgpu_shader.cc). */
  WebGPUContext *ctx = WebGPUContext::get();
  static const bool dbg = getenv("WGPU_LOG_TEXBUF") != nullptr;
  if (dbg && data_) {
    const float *f = reinterpret_cast<const float *>(data_);
    fprintf(stderr,
            "WGPU_TEXBUF bind slot=%u used=%zu bytes first=[%g %g %g %g | %g %g %g %g | %g %g %g %g]\n",
            binding,
            this->size_used_get(),
            f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8], f[9], f[10], f[11]);
    if (this->size_used_get() > 792 * 16 + 48) {
      const float *g = f + 792 * 4;
      fprintf(stderr, "WGPU_TEXBUF texel792=[%g %g %g %g | %d %d %d %d | %g %g %g %g]\n", g[0], g[1], g[2], g[3],
              reinterpret_cast<const int *>(g)[4], reinterpret_cast<const int *>(g)[5],
              reinterpret_cast<const int *>(g)[6], reinterpret_cast<const int *>(g)[7], g[8], g[9], g[10], g[11]);
    }
    fflush(stderr);
  }
  if (ctx) {
    const int element = int(GPU_vertbuf_get_format(this)->attrs[0].type.size());
    const bool is_vector = format.attr_len == 1 && ELEM(element, 4, 8, 12, 16) && uint(element) == format.stride;
    ctx->bind_texel_buffer(int(binding), wgpu_buffer(), element, is_vector ? this->texel_bind_size() : 0);
  }
}

void WebGPUVertexBuffer::read(void *data) const
{
  /* GPU->host readback needs an async map (no JSPI). Return the CPU shadow. */
  if (data_ && data) {
    memcpy(data, data_, this->size_used_get());
  }
}

}  // namespace blender::gpu
