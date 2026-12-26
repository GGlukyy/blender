/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup gpu
 */

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifdef __EMSCRIPTEN__
#  include <emscripten.h>
#endif

#include "GPU_texture.hh"

#include "webgpu_context.hh"
#include "webgpu_framebuffer.hh"
#include "webgpu_texture.hh"

namespace blender::gpu {

WebGPUFrameBuffer::~WebGPUFrameBuffer()
{
  WebGPUContext *ctx = WebGPUContext::get();
  if (ctx != nullptr && ctx->active_fb == this) {
    ctx->render_pass_end();
    ctx->active_fb = nullptr;
  }
}

void WebGPUFrameBuffer::bind(bool enabled_srgb)
{
  static int s_bind_log = 0;
  if (s_bind_log < 12) {
    fprintf(stderr,
            "WGPU_FB::bind #%d '%s' colors=%d depth=%d\n",
            s_bind_log++,
            name_,
            color_attachment_count(),
            int(depth_tex() != nullptr));
    fflush(stderr);
  }
  Context *ctx = Context::get();
  if (ctx) {
    /* A change of framebuffer ends the current render pass; the next draw
     * re-opens one over this framebuffer's attachments. Binding the active one again does not. */
    if (ctx->active_fb != this || dirty_attachments_ || enabled_srgb_ != enabled_srgb ||
        is_attachmentless())
    {
      WebGPUContext::get()->render_pass_end();
    }
    ctx->active_fb = this;
  }
  /* A bind attaches everything again (sub-pass inputs of the last use), like Vulkan. */
  for (bool &detached : subpass_detached_) {
    if (detached) {
      detached = false;
      if (ctx) {
        WebGPUContext::get()->render_pass_end();
      }
    }
  }
  enabled_srgb_ = enabled_srgb;
  /* Derive size from the first present attachment. */
  for (int i = 0; i < GPU_FB_MAX_ATTACHMENT; i++) {
    if (attachments_[i].tex) {
      gpu::Texture *t = attachments_[i].tex;
      /* Size of the attached MIP level (GL: GPU_texture_get_mipmap_size). Workbench DoF renders into
       * mips 1/2 of a half-res target: a viewport sized for mip 0 is out of bounds there and
       * WebGPU drops the whole pass (H45). */
      int msize[3] = {t->width_get(), std::max(t->height_get(), 1), 1};
      if (attachments_[i].mip > 0) {
        GPU_texture_get_mipmap_size(t, attachments_[i].mip, msize);
      }
      size_set(msize[0], std::max(msize[1], 1));
      break;
    }
  }
  /* Mirror the GL backend: when the attachment set changes, default the viewport
   * and scissor to the full framebuffer. Callers that need a sub-rect set it
   * explicitly afterwards (viewport_set only marks dirty_state_, not
   * dirty_attachments_, so their value survives later binds). Without this the
   * framebuffer's viewport_ stays {0,0,0,0}: GPU_viewport_size_get_f then reads
   * back a zero size, and the polyline wide-line shader divides its screen-space
   * edge expansion by that zero viewport -> NaN, so every overlay/gizmo wide line
   * (e.g. the transform gizmo arrow stems) collapses and never renders. */
  if (dirty_attachments_) {
    viewport_reset();
    scissor_reset();
    dirty_attachments_ = false;
  }
  /* Like GL/Vulkan (`enabled_srgb && srgb_`): the shader-side sRGB->linear counter-conversion
   * (ColorSpace::rec709_srgb_to_output_space) is only wanted when the hardware re-encodes, i.e. an
   * sRGB attachment is bound. For float/UNORM targets (Cycles viewport draw into the half-float
   * viewport buffer) it darkened everything: Cycles Rendered looked black. */
  bool has_srgb_attachment = false;
  for (int i = 0; i < GPU_FB_MAX_COLOR_ATTACHMENT; i++) {
    gpu::Texture *t = color_tex(i);
    if (t && t->format_get() == TextureFormat::SRGBA_8_8_8_8) {
      has_srgb_attachment = true;
      break;
    }
  }
  Shader::set_framebuffer_srgb_target(enabled_srgb && has_srgb_attachment);
}

bool WebGPUFrameBuffer::check(char /*err_out*/[256])
{
  return true;
}

void WebGPUFrameBuffer::execute_pending_clears()
{
  /* Execute the clear NOW (GL glClear semantics) by opening a pass — pass begin
   * consumes the pending flags as Clear load ops. The pass stays open, so draws that follow
   * continue in it (tile GPUs do not store and load the cleared target again, P15). Not opening it
   * before "the next draw's pass" is wrong for clear-only framebuffers: engines
   * (workbench resources_.clear_fb) clear via a dedicated fb that aliases the
   * render targets but never receives draws, so a deferred clear never runs. */
  bool any_pending = depth_clear_pending_ || stencil_clear_pending_;
  for (int i = 0; i < GPU_FB_MAX_COLOR_ATTACHMENT && !any_pending; i++) {
    any_pending |= color_clear_pending_[i];
  }
  if (!any_pending) {
    return;
  }
  WebGPUContext *ctx = WebGPUContext::get();
  if (ctx == nullptr || ctx->device() == nullptr) {
    return;
  }
  ctx->render_pass_end();
  ctx->render_pass_ensure(*this);
}

void WebGPUFrameBuffer::clear(GPUFrameBufferBits buffers,
                              const double4 clear_color,
                              float clear_depth,
                              uint clear_stencil)
{
  if (buffers & GPU_COLOR_BIT) {
    for (int i = 0; i < GPU_FB_MAX_COLOR_ATTACHMENT; i++) {
      color_clear_pending_[i] = color_tex(i) != nullptr;
      clear_color_[i] = clear_color;
    }
  }
  if ((buffers & GPU_DEPTH_BIT) && depth_tex()) {
    depth_clear_pending_ = true;
    clear_depth_ = clear_depth;
  }
  if ((buffers & GPU_STENCIL_BIT) && depth_tex()) {
    /* H46: Workbench shadows clear ONLY the stencil of the copied depth-stencil (GPU_framebuffer_clear_stencil). */
    stencil_clear_pending_ = true;
    clear_stencil_ = clear_stencil;
  }
  execute_pending_clears();
}

void WebGPUFrameBuffer::clear_multi(Span<double4> clear_cols)
{
  for (int i = 0; i < GPU_FB_MAX_COLOR_ATTACHMENT && i < clear_cols.size(); i++) {
    color_clear_pending_[i] = color_tex(i) != nullptr;
    clear_color_[i] = clear_cols[i];
  }
  execute_pending_clears();
}

void WebGPUFrameBuffer::clear_attachment(GPUAttachmentType type, const double4 clear_value)
{
  if (type >= GPU_FB_COLOR_ATTACHMENT0) {
    const int slot = type - GPU_FB_COLOR_ATTACHMENT0;
    if (slot < GPU_FB_MAX_COLOR_ATTACHMENT && color_tex(slot)) {
      color_clear_pending_[slot] = true;
      clear_color_[slot] = clear_value;
    }
  }
  else if (depth_tex()) {
    depth_clear_pending_ = true;
    clear_depth_ = float(clear_value.x);
    if (!stencil_clear_pending_) {
      /* The load operation of a depth + stencil attachment is for both. */
      stencil_clear_pending_ = true;
      clear_stencil_ = 0;
    }
  }
}

void WebGPUFrameBuffer::attachment_set_loadstore_op(GPUAttachmentType type, GPULoadStore ls)
{
  /* Map GPU_LOADACTION_CLEAR onto the pending-clear mechanism consumed by
   * begin_render_pass. Ignoring this leaves the depth buffer at Dawn's zero
   * init, which fails every LessEqual depth test and draws NOTHING. */
  if (ls.load_action != GPU_LOADACTION_CLEAR) {
    return;
  }
  clear_attachment(type,
                   double4(ls.clear_value[0], ls.clear_value[1], ls.clear_value[2],
                           ls.clear_value[3]));
}

void WebGPUFrameBuffer::explicit_loadstore_end()
{
  /* Now, like GL: a clear that waits for the next pass is lost when an open pass of this frame-buffer goes on, and hits the
   * wrong content when nothing is drawn before the attachments are used again. */
  execute_pending_clears();
}

void WebGPUFrameBuffer::subpass_transition_impl(
    const GPUAttachmentState /*depth_attachment_state*/,
    Span<GPUAttachmentState> color_attachment_states)
{
  /* Emulate sub-pass inputs like the GL no-extension path: READ attachments are
   * DETACHED from the framebuffer (WebGPU forbids sampling a texture that is
   * also an attachment of the active pass) and bound as sampled textures at
   * unit == attachment index — matching the hidden `gpu_subpass_img_<i>`
   * samplers emitted by the shader (see fragment_interface_declare). WRITE
   * re-attaches a previously detached attachment. */
  WebGPUContext *ctx = WebGPUContext::get();
  bool changed = false;
  for (int i : color_attachment_states.index_range()) {
    GPUAttachmentType type = GPU_FB_COLOR_ATTACHMENT0 + i;
    if (color_attachment_states[i] == GPU_ATTACHMENT_READ) {
      if (!subpass_detached_[i]) {
        subpass_detached_[i] = true;
        changed = true;
      }
      if (attachments_[type].tex != nullptr) {
        GPU_texture_bind_ex(attachments_[type].tex, GPUSamplerState::default_sampler(), i);
      }
    }
    else if (color_attachment_states[i] == GPU_ATTACHMENT_WRITE) {
      if (subpass_detached_[i]) {
        subpass_detached_[i] = false;
        changed = true;
      }
    }
  }
  if (changed && ctx != nullptr && ctx->active_fb == this) {
    /* The effective attachment set changed: the current pass must not continue. */
    ctx->render_pass_end();
  }
}

int WebGPUFrameBuffer::color_attachment_count() const
{
  if (is_attachmentless()) {
    return 1; /* The dummy attachment (see begin_render_pass). */
  }
  int count = 0;
  for (int i = 0; i < GPU_FB_MAX_COLOR_ATTACHMENT; i++) {
    if (attachments_[GPU_FB_COLOR_ATTACHMENT0 + i].tex) {
      count = i + 1;
    }
  }
  return count;
}

WGPUTextureFormat WebGPUFrameBuffer::color_format(int slot) const
{
  /* A slot currently used as an (emulated) sub-pass input is not part of the
   * effective attachment set — for the pipeline key AND the render pass. */
  if (slot >= 0 && slot < GPU_FB_MAX_COLOR_ATTACHMENT && subpass_detached_[slot]) {
    return WGPUTextureFormat_Undefined;
  }
  if (slot == 0 && is_attachmentless()) {
    return WGPUTextureFormat_R8Unorm; /* The dummy attachment. */
  }
  gpu::Texture *t = color_tex(slot);
  if (!t) {
    return WGPUTextureFormat_Undefined;
  }
  const WGPUTextureFormat f = webgpu_texture_format(static_cast<WebGPUTexture *>(t)->format_get());
  /* bind_no_srgb(): sRGB attachments are rendered as raw UNORM (see WebGPUTexture::wgpu_attachment_view). */
  return (!enabled_srgb_ && f == WGPUTextureFormat_RGBA8UnormSrgb) ? WGPUTextureFormat_RGBA8Unorm : f;
}

WGPUTextureFormat WebGPUFrameBuffer::depth_format() const
{
  gpu::Texture *t = depth_tex();
  return t ? webgpu_texture_format(static_cast<WebGPUTexture *>(t)->format_get()) :
             WGPUTextureFormat_Undefined;
}

WGPURenderPassEncoder WebGPUFrameBuffer::begin_render_pass(WGPUCommandEncoder enc)
{
  if (enc == nullptr) {
    return nullptr;
  }
  /* Keep SPARSE slots (view == null) so attachment indices line up with the
   * pipeline's color target indices — compacting shifted e.g. the prepass's
   * only attachment from slot 2 to slot 0 and made every pipeline incompatible
   * with its pass. WebGPU explicitly allows null entries in colorAttachments. */
  WGPURenderPassColorAttachment color_att[GPU_FB_MAX_COLOR_ATTACHMENT] = {};
  const int color_count = color_attachment_count();
  int present_count = 0;
  for (int i = 0; i < color_count; i++) {
    const GPUAttachment &att = attachments_[GPU_FB_COLOR_ATTACHMENT0 + i];
    WGPURenderPassColorAttachment &ca = color_att[i];
    ca.depthSlice = WGPU_DEPTH_SLICE_UNDEFINED;
    if (!att.tex || subpass_detached_[i]) {
      continue; /* Null (or sub-pass-input-detached) attachment slot. */
    }
    /* WebGPU render attachments must be exactly one array layer, so use a
     * single-layer view of the attached layer/mip. Layered rendering
     * (layer == -1 on an array texture, selected via gl_Layer) has no WebGPU
     * equivalent; those passes bind layer 0. */
    WGPUTextureView view = static_cast<WebGPUTexture *>(att.tex)->wgpu_attachment_view(
        att.layer, att.mip, !enabled_srgb_);
    if (!view) {
      continue;
    }
    ca.view = view;
    ca.loadOp = color_clear_pending_[i] ? WGPULoadOp_Clear : WGPULoadOp_Load;
    ca.storeOp = WGPUStoreOp_Store;
    ca.clearValue = {clear_color_[i].x, clear_color_[i].y, clear_color_[i].z, clear_color_[i].w};
    color_clear_pending_[i] = false;
    present_count++;
  }

  WGPURenderPassDepthStencilAttachment depth_att = {};
  bool has_depth = false;
  {
    const GPUAttachment &datt = depth_attachment();
    if (datt.tex) {
      WebGPUTexture *dt = static_cast<WebGPUTexture *>(datt.tex);
      if (WGPUTextureView dview = dt->wgpu_attachment_view(datt.layer, datt.mip)) {
        depth_att.view = dview;
        depth_att.depthLoadOp = depth_clear_pending_ ? WGPULoadOp_Clear : WGPULoadOp_Load;
        depth_att.depthStoreOp = WGPUStoreOp_Store;
        depth_att.depthClearValue = clear_depth_;
        switch (dt->wgpu_format()) {
          case WGPUTextureFormat_Depth24PlusStencil8:
          case WGPUTextureFormat_Depth32FloatStencil8:
            /* Stencil aspect present: WebGPU requires its ops to be set too. */
            depth_att.stencilLoadOp = stencil_clear_pending_ ? WGPULoadOp_Clear : WGPULoadOp_Load;
            depth_att.stencilStoreOp = WGPUStoreOp_Store;
            depth_att.stencilClearValue = clear_stencil_;
            break;
          default:
            break;
        }
        has_depth = true;
        depth_clear_pending_ = false;
        stencil_clear_pending_ = false;
        wgpu_depth_snapshot_note_written(dt);
      }
    }
  }

  if (present_count == 0 && !has_depth) {
    /* Attachment-less pass (EEVEE shadow atlas raster, tag passes): WebGPU
     * requires at least one attachment, so attach a dummy R8Unorm target of the
     * framebuffer's default size (fragments write via imageStore only). */
    WebGPUContext *wctx = WebGPUContext::get();
    if (!is_attachmentless() || wctx == nullptr || wctx->device() == nullptr) {
      return nullptr;
    }
    /* One shared, never-freed dummy per size: framebuffers have no destructor, so a
     * per-framebuffer 8192² texture leaked 64 MB for every deleted framebuffer (iPad).
     * Safe to share: loadOp Clear + storeOp Discard and passes never overlap. */
    static WGPUDevice s_dev = nullptr;
    static WGPUTexture s_tex = nullptr;
    static WGPUTextureView s_view = nullptr;
    static int s_w = 0, s_h = 0;
    if (s_view == nullptr || s_dev != wctx->device() || s_w < width_ || s_h < height_) {
      /* Grow only (max of requested sizes). Release only — a pending command buffer may
       * still reference the old one. */
      int nw = (s_dev == wctx->device()) ? std::max(s_w, int(width_)) : int(width_);
      int nh = (s_dev == wctx->device()) ? std::max(s_h, int(height_)) : int(height_);
      if (s_view) {
        wgpuTextureViewRelease(s_view);
        s_view = nullptr;
      }
      if (s_tex) {
        wgpuTextureRelease(s_tex);
        s_tex = nullptr;
      }
      WGPUTextureDescriptor td = {};
      td.label = {"fb_dummy_attachment", WGPU_STRLEN};
      td.usage = WGPUTextureUsage_RenderAttachment;
#ifdef __EMSCRIPTEN__
      /* Clear + Discard only: a transient (memoryless on Apple GPUs) attachment never needs
       * memory — 64 MB at the 8192² shadow raster size. The bit (GPUTextureUsage
       * .TRANSIENT_ATTACHMENT, 0x20) is not in our webgpu.h; bindings pass usage through raw.
       * ENV WGPU_NO_TRANSIENT=1 = old allocation. */
      static const int s_transient = getenv("WGPU_NO_TRANSIENT") ?
                                         0 :
                                         EM_ASM_INT({
                                           return (typeof GPUTextureUsage !== 'undefined' &&
                                                   GPUTextureUsage.TRANSIENT_ATTACHMENT) | 0;
                                         });
      if (s_transient) {
        td.usage = WGPUTextureUsage(td.usage | WGPUTextureUsage(s_transient));
      }
      fprintf(stderr, "WGPU_FB_DUMMY %dx%d transient=%d\n", nw, nh, s_transient);
#endif
      td.dimension = WGPUTextureDimension_2D;
      td.size = {uint32_t(nw), uint32_t(nh), 1};
      td.format = WGPUTextureFormat_R8Unorm;
      td.mipLevelCount = 1;
      td.sampleCount = 1;
      s_tex = wgpuDeviceCreateTexture(wctx->device(), &td);
      s_view = s_tex ? wgpuTextureCreateView(s_tex, nullptr) : nullptr;
      s_dev = wctx->device();
      s_w = nw;
      s_h = nh;
    }
    dummy_att_view_ = s_view;
    if (dummy_att_view_ == nullptr) {
      return nullptr;
    }
    color_att[0].view = dummy_att_view_;
    color_att[0].loadOp = WGPULoadOp_Clear;
    color_att[0].storeOp = WGPUStoreOp_Discard;
    color_att[0].clearValue = {0, 0, 0, 0};
    color_att[0].depthSlice = WGPU_DEPTH_SLICE_UNDEFINED;
    present_count = 1;
  }

  {
    static int s_rp_log = 0;
    /* ENV.WGPU_LOG_RP=1 lifts the startup-only cap (pass-structure debugging). */
    if ((s_rp_log < 300 || WGPU_ENV("WGPU_LOG_RP")) &&
        (name_get()[0] != '&' || WGPU_ENV("WGPU_LOG_RP"))) {
      s_rp_log++;
      fprintf(stderr,
              "WGPU_RP '%s' colors=%d depth=%d dload=%d dclear=%.2f cload0=%d "
              "cclear0=%.2f,%.2f,%.2f,%.2f sz=%dx%d vp=%d,%d,%d,%d\n",
              name_get(),
              color_count,
              int(has_depth),
              has_depth ? int(depth_att.depthLoadOp) : -1,
              has_depth ? depth_att.depthClearValue : -1.0f,
              color_count ? int(color_att[0].loadOp) : -1,
              color_count ? color_att[0].clearValue.r : -1.0,
              color_count ? color_att[0].clearValue.g : -1.0,
              color_count ? color_att[0].clearValue.b : -1.0,
              color_count ? color_att[0].clearValue.a : -1.0,
              width_,
              height_,
              viewport_[0],
              viewport_[1],
              viewport_[2],
              viewport_[3]);
      fflush(stderr);
    }
  }

  WGPURenderPassDescriptor desc = {};
  /* Occlusion query set while a select pool is active (gizmo picking). */
  if (WebGPUContext *qctx = WebGPUContext::get()) {
    desc.occlusionQuerySet = qctx->occlusion_query_set();
  }
  desc.colorAttachmentCount = color_count;
  desc.colorAttachments = color_att;
  desc.depthStencilAttachment = has_depth ? &depth_att : nullptr;
  return wgpuCommandEncoderBeginRenderPass(enc, &desc);
}

void WebGPUFrameBuffer::read(GPUFrameBufferBits planes,
                             eGPUDataFormat format,
                             const int area[4],
                             int channel_len,
                             int slot,
                             void *r_data)
{
  WebGPUContext *ctx = WebGPUContext::get();
  if (ctx == nullptr || r_data == nullptr) {
    return;
  }
  const size_t px = size_t(area[2]) * size_t(area[3]) * size_t(std::max(channel_len, 1));

  if (planes & GPU_DEPTH_BIT) {
    /* View3D depth picks (3D cursor, auto-depth) read via a temporary "&depth_read_fb"
     * framebuffer on the viewport depth texture: through a canvas, or (browser without canvas
     * reads) from the async CPU snapshot. The snapshot is only there once the view stood still
     * for a moment, and it is the depth of the last redraw (bones, wires, "In Front"), not of
     * the pick's own depth pass. */
    if (format == GPU_DATA_FLOAT && depth_tex() != nullptr &&
        std::strcmp(name_get(), "&depth_read_fb") == 0)
    {
      const WebGPUTexture *dt = static_cast<const WebGPUTexture *>(depth_tex());
      const bool sync = ctx->read_depth_area_sync(dt, area, static_cast<float *>(r_data));
      const bool hit = sync || wgpu_depth_snapshot_read(dt, area, static_cast<float *>(r_data));
      if (WGPU_ENV("WGPU_LOG_DEPTH")) {
        fprintf(stderr, "WGPU_DEPTHREAD fb='%s' area=%d,%d %dx%d sync=%d hit=%d\n", name_get(),
                area[0], area[1], area[2], area[3], int(sync), int(hit));
        fflush(stderr);
      }
      if (hit) {
        return;
      }
    }
    /* Depth readback is not synchronously available (no JSPI). Return the FAR
     * plane everywhere — a deterministic "nothing here". Anything else (or
     * worse, leaving r_data UNINITIALIZED, as this function used to for
     * missing textures) makes the legacy depth-pick (gizmo highlight/click)
     * hallucinate hits and wedge the event loop in a bogus gizmo modal. */
    if (format == GPU_DATA_FLOAT) {
      float *out = static_cast<float *>(r_data);
      std::fill_n(out, px, 1.0f);
    }
    else {
      std::memset(r_data, 0xFF, px * (format == GPU_DATA_UINT ? 4 : 1));
    }
    return;
  }

  gpu::Texture *t = color_tex(slot);
  WebGPUTexture *wt = static_cast<WebGPUTexture *>(t);
  if (t == nullptr || wt->wgpu_texture() == nullptr) {
    /* Never leave the caller's buffer uninitialized. */
    std::memset(r_data, 0, px * webgpu_data_format_bytes(format));
    return;
  }
  /* Flush any pending clear by opening+closing a render pass on this framebuffer
   * (clears are recorded as loadOps and only take effect when a pass begins);
   * read_color_sync then submits and copies the final texture content. */
  ctx->render_pass_ensure(*this);
  ctx->render_pass_end();
  const GPUAttachment &att = attachments_[GPU_FB_COLOR_ATTACHMENT0 + slot];
  ctx->read_color_sync(wt->wgpu_texture(),
                       color_format(slot),
                       area[0], area[1], area[2], area[3],
                       format, channel_len, r_data,
                       wt->view_layer() + std::max(att.layer, 0),
                       wt->view_mip() + std::max(att.mip, 0));
}

void WebGPUFrameBuffer::blit_to(GPUFrameBufferBits planes,
                                int src_slot,
                                FrameBuffer *dst,
                                int dst_slot,
                                int dst_offset_x,
                                int dst_offset_y)
{
  /* GL glBlitFramebuffer without scaling → texture-to-texture copy. This is the
   * region composite path: GPU_offscreen_draw_to_screen blits each UI region's
   * offscreen (outliner, properties, ...) into the window backbuffer. Both
   * textures use our bottom-up row convention (GL emulation), so the GL offsets
   * are storage offsets directly. */
  WebGPUContext *ctx = WebGPUContext::get();
  WebGPUFrameBuffer *dst_fb = static_cast<WebGPUFrameBuffer *>(dst);
  if (ctx == nullptr || ctx->device() == nullptr || dst_fb == nullptr) {
    return;
  }
  auto copy_one = [&](gpu::Texture *src_t,
                      gpu::Texture *dst_t,
                      WGPUTextureAspect aspect,
                      bool is_depth) {
    if (src_t == nullptr || dst_t == nullptr) {
      return;
    }
    WebGPUTexture *s = static_cast<WebGPUTexture *>(src_t);
    WebGPUTexture *d = static_cast<WebGPUTexture *>(dst_t);
    if (s->wgpu_texture() == nullptr || d->wgpu_texture() == nullptr ||
        s->wgpu_format() != d->wgpu_format())
    {
      static int s_logged = 0;
      if (s_logged < 8) {
        s_logged++;
        fprintf(stderr,
                "WGPU_FB blit_to skipped: fmt src=%d dst=%d\n",
                s ? int(s->wgpu_format()) : -1,
                d ? int(d->wgpu_format()) : -1);
        fflush(stderr);
      }
      return;
    }
    const int w = std::min(s->width_get(), d->width_get() - dst_offset_x);
    const int h = std::min(s->height_get(), d->height_get() - dst_offset_y);
    if (w <= 0 || h <= 0 || dst_offset_x < 0 || dst_offset_y < 0) {
      return;
    }
    /* WebGPU: a depth/stencil copy must cover the WHOLE subresource of both textures. A partial
     * one is a validation error that Safari uses to drop the entire command buffer. */
    if (is_depth && (w != s->width_get() || w != d->width_get() || h != s->height_get() ||
                     h != d->height_get() || dst_offset_x != 0 || dst_offset_y != 0))
    {
      static int s_logged_d = 0;
      if (s_logged_d < 8) {
        s_logged_d++;
        fprintf(stderr,
                "WGPU_FB blit_to depth copy skipped (partial): src %dx%d dst %dx%d copy %dx%d off %d,%d\n",
                s->width_get(), s->height_get(), d->width_get(), d->height_get(), w, h,
                dst_offset_x, dst_offset_y);
        fflush(stderr);
      }
      return;
    }
    /* Consume pending clears on BOTH sides first (they are loadOps applied at
     * pass begin; a copy would otherwise read/write pre-clear content). */
    execute_pending_clears();
    dst_fb->execute_pending_clears();
    ctx->render_pass_end();
    WGPUCommandEncoder enc = ctx->ensure_encoder();
    if (enc == nullptr) {
      return;
    }
    WGPUTexelCopyTextureInfo src_i = {};
    src_i.texture = s->wgpu_texture();
    src_i.aspect = aspect;
    WGPUTexelCopyTextureInfo dst_i = {};
    dst_i.texture = d->wgpu_texture();
    dst_i.aspect = aspect;
    dst_i.origin = {uint32_t(dst_offset_x), uint32_t(dst_offset_y), 0};
    WGPUExtent3D ext = {uint32_t(w), uint32_t(h), 1};
    wgpuCommandEncoderCopyTextureToTexture(enc, &src_i, &dst_i, &ext);
  };
  if (planes & GPU_COLOR_BIT) {
    copy_one(color_tex(src_slot), dst_fb->color_tex(dst_slot), WGPUTextureAspect_All, false);
  }
  if (planes & GPU_DEPTH_BIT) {
    copy_one(depth_tex(), dst_fb->depth_tex(), WGPUTextureAspect_All, true);
  }
}

}  // namespace blender::gpu
