/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup gpu
 */

#include <atomic>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <malloc.h>
#include <map>
#include <unordered_map>
#include <unordered_set>

#include "BLI_math_half.hh"
#include <string>
#include <vector>

#ifdef __EMSCRIPTEN__
#  include <emscripten/emscripten.h>
#endif

#include <emscripten/emscripten.h>
#include <emscripten/eventloop.h>

#include "GPU_framebuffer.hh"
#include "GPU_texture.hh"

#include "webgpu_async_pipeline.hh"
#include "webgpu_context.hh"
#include "webgpu_shader.hh"
#include "webgpu_shader_interface.hh"
#include "webgpu_immediate.hh"
#include "webgpu_state.hh"
#include "webgpu_texture.hh"

#ifdef __EMSCRIPTEN__
#  include <emscripten/emscripten.h>
/* Declared in webgpu/webgpu.h on Emscripten; returns the device created in JS
 * (Module.preinitializedWebGPUDevice). */
#endif

/* --- Debug pixel capture --------------------------------------------------
 * Copy a rendered color texture into a persistent (never-released) buffer during
 * the render, so JS can map+read it AFTER Blender quits (the wasm runtime stays
 * alive; synchronous readback is impossible mid-render with no JSPI). The C
 * exports below are driven by the harness after "Blender quit". */
#ifdef __EMSCRIPTEN__
#  include <emscripten/em_js.h>
/* ?perf=1 overlay (demo/src/main.js): the render pthread cannot touch the page DOM, so it posts a
 * sample to a BroadcastChannel every ~30 frames. */
EM_JS(void, wgpu_perf_post, (int frame, double dt_avg_ms, double dt_max_ms, int submits, int passes, int bindgroups, int tex, int tex_mb, double api_ms, int imm_bufs, int imm_kb, double heap_used_mb), {
  if (!globalThis.__perf_bc) {
    globalThis.__perf_bc = new BroadcastChannel("blender-perf");
  }
  globalThis.__perf_bc.postMessage({frame, dt_avg_ms, dt_max_ms, submits, passes, bindgroups, tex, tex_mb, api_ms, imm_bufs, imm_kb,
                                    heap_mb: wasmMemory.buffer.byteLength / 1048576, heap_used_mb});
});
/* "Compiling shaders…" overlay (demo/src/main.js): the render pthread blocks for seconds while the
 * browser compiles big pipelines; the main thread stays free and shows a message. */
EM_JS(void, wgpu_compile_post_js, (int kind), {
  if (!globalThis.__compile_bc) {
    globalThis.__compile_bc = new BroadcastChannel("blender-compile");
  }
  globalThis.__compile_bc.postMessage(kind);
});
void wgpu_note_compile()
{
  static double last = 0.0;
  const double now = emscripten_get_now();
  if (now - last > 150.0) {
    last = now;
    wgpu_compile_post_js(1);
  }
}
void wgpu_note_long_compile()
{
  wgpu_compile_post_js(2);
}
#else
void wgpu_note_compile() {}
void wgpu_note_long_compile() {}
#endif

namespace blender::gpu {
std::atomic<uint32_t> g_wgpu_hb[8];
/* DEBUG BISECT: when true, capture the last world draw's color attachment
 * (render_pass_end path) instead of the film output (read_color_sync path), to
 * tell whether the world pass writes red or the film compute loses it.
 * Referenced via `extern` from webgpu_batch.cc. */
long long g_stat_tex_bytes = 0;
int g_stat_tex_count = 0;
bool g_capture_debug_world = false;
/* When true, the debug gbuffer-normal capture in webgpu_batch.cc owns the
 * capture buffer: the film read_color_sync capture is skipped so it can't
 * overwrite the bisect target. Also enabled by ENV.WGPU_CAP_GBUF=1. */
bool g_capture_debug_gbuf = false;
bool wgpu_env_cap_gbuf()
{
  static const bool on = getenv("WGPU_CAP_GBUF") != nullptr;
  return on || g_capture_debug_gbuf;
}
}  // namespace blender::gpu

#include <malloc.h>
#include <mutex>
static std::mutex g_buf_free_mutex;
/* Each entry carries the free-sequence number at free time: it may only be destroyed once no
 * recording context started its encoder BEFORE the free (see WebGPUContext::recording_seq). */
std::atomic<uint64_t> g_free_seq{0};
/* Telemetry (wgpu_pending_free_n) must NOT take g_buf_free_mutex: the pool eviction below calls wgpuBufferDestroy()
 * while holding it, and the JS telemetry wrapper around destroy() calls wgpu_pending_free_n() synchronously
 * -> same thread locks twice -> "pthread mutex deadlock detected" (D3, reproduced 30. 10. by scripts/auto_win.sh light). */
static std::atomic<int> g_pending_free_cnt{0};
static std::vector<std::pair<WGPUBuffer, uint64_t>> g_buf_free_list;
static std::vector<std::pair<WGPUTexture, uint64_t>> g_tex_free_list;
#ifdef __EMSCRIPTEN__
/* T2 telemetry: number of destroyed-but-not-yet-released buffers + textures (read from JS). */
extern "C" EMSCRIPTEN_KEEPALIVE uint32_t *wgpu_hb_ptr()
{
  return reinterpret_cast<uint32_t *>(blender::gpu::g_wgpu_hb);
}
extern "C" EMSCRIPTEN_KEEPALIVE int wgpu_pending_free_n()
{
  return g_pending_free_cnt.load(std::memory_order_relaxed);
}
#endif
void wgpu_texture_free(WGPUTexture t)
{
  if (t == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> lock(g_buf_free_mutex);
  g_tex_free_list.push_back({t, ++g_free_seq});
  g_pending_free_cnt.fetch_add(1, std::memory_order_relaxed);
}
void wgpu_buffer_free(WGPUBuffer b)
{
  if (b == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> lock(g_buf_free_mutex);
  g_buf_free_list.push_back({b, ++g_free_seq}); /* Keeps the caller's reference until the flush. */
  g_pending_free_cnt.fetch_add(1, std::memory_order_relaxed);
}
/* K3/H1-C: pool of whole-buffer-overwritten per-frame buffers keyed by (size, usage). Fast drags
 * created ~1200 buffers/s; WebKit keeps the memory of destroyed buffers while a bind group
 * references them. A buffer enters the pool only after every recording context submitted (same
 * rule as destroy), so a queue write into a reused buffer is ordered after all earlier use.
 * WGPU_NO_POOL=1 disables (debug). */
struct PooledBuf {
  WGPUBuffer b;
  uint32_t epoch;
};
static std::unordered_map<uint64_t, std::vector<PooledBuf>> g_buf_pool;
static uint64_t g_pool_bytes = 0;
static uint32_t g_pool_count = 0;
static uint32_t g_pool_epoch = 0;
static bool wgpu_pool_enabled()
{
  static const bool on = getenv("WGPU_NO_POOL") == nullptr;
  return on;
}
static bool wgpu_poolable(uint64_t u)
{
  const uint64_t V = WGPUBufferUsage_Vertex, I = WGPUBufferUsage_Index, U = WGPUBufferUsage_Uniform,
                 S = WGPUBufferUsage_Storage, D = WGPUBufferUsage_CopyDst, C = WGPUBufferUsage_CopySrc,
                 N = WGPUBufferUsage_Indirect;
  return u == (U | S | D) || u == (S | C | D | N | V) || u == (V | D | S | C) || u == (I | D | S | C) ||
         u == (V | S | D) || u == (V | D);
}
static inline uint64_t wgpu_pool_key(uint64_t size, uint64_t usage)
{
  return (size << 12) | (usage & 0xfff);
}
WGPUBuffer wgpu_buffer_acquire(WGPUDevice dev, const WGPUBufferDescriptor *d)
{
  if (wgpu_pool_enabled() && !d->mappedAtCreation && wgpu_poolable(d->usage)) {
    std::lock_guard<std::mutex> lock(g_buf_free_mutex);
    auto it = g_buf_pool.find(wgpu_pool_key(d->size, d->usage));
    if (it != g_buf_pool.end() && !it->second.empty()) {
      WGPUBuffer b = it->second.back().b;
      it->second.pop_back();
      g_pool_bytes -= d->size;
      g_pool_count--;
      return b;
    }
  }
  return wgpuDeviceCreateBuffer(dev, d);
}
uint64_t wgpu_min_recording_seq();
namespace blender::gpu {
void wgpu_process_events();
}
void wgpu_flush_buffer_frees()
{
  /* Finish map events of failed sync readbacks (see map_read_sync). */
  blender::gpu::wgpu_process_events();
  /* Only entries freed before every recording context's encoder started are safe to destroy. */
  const uint64_t limit = wgpu_min_recording_seq();
  std::vector<WGPUBuffer> list;
  std::vector<WGPUTexture> tlist;
  {
    std::lock_guard<std::mutex> lock(g_buf_free_mutex);
    std::vector<std::pair<WGPUBuffer, uint64_t>> keep_b;
    for (auto &e : g_buf_free_list) {
      if (e.second <= limit) {
        list.push_back(e.first);
      }
      else {
        keep_b.push_back(e);
      }
    }
    g_buf_free_list.swap(keep_b);
    std::vector<std::pair<WGPUTexture, uint64_t>> keep_t;
    for (auto &e : g_tex_free_list) {
      if (e.second <= limit) {
        tlist.push_back(e.first);
      }
      else {
        keep_t.push_back(e);
      }
    }
    g_tex_free_list.swap(keep_t);
    g_pending_free_cnt.store(int(g_buf_free_list.size() + g_tex_free_list.size()), std::memory_order_relaxed);
  }
  /* WGPU_NO_DESTROY=buf|tex|all (debug): skip destroy() and only release, like before M2. */
  static const char *nd = getenv("WGPU_NO_DESTROY");
  const bool no_buf = nd && (strstr(nd, "buf") || strstr(nd, "all"));
  const bool no_tex = nd && (strstr(nd, "tex") || strstr(nd, "all"));
  for (WGPUTexture t : tlist) {
    if (!no_tex) {
      wgpuTextureDestroy(t);
    }
    wgpuTextureRelease(t);
  }
  /* WGPU_NO_DESTROY_USAGE=<bitmask> (debug): keep (release only) buffers whose usage has any of the bits. */
  static const char *nu = getenv("WGPU_NO_DESTROY_USAGE");
  static const uint64_t nu_mask = nu ? strtoull(nu, nullptr, 0) : 0;
  for (WGPUBuffer b : list) {
    const uint64_t usage = wgpuBufferGetUsage(b);
    /* WGPU_KEEP=vbo|ssbo (debug bisect): keep mesh VBOs / indirect storage buffers undestroyed. */
    static const char *keep = getenv("WGPU_KEEP");
    const bool is_ssbo = (usage & WGPUBufferUsage_Indirect) != 0;
    const bool is_vbo = (usage & WGPUBufferUsage_Vertex) && (usage & WGPUBufferUsage_CopySrc) && !is_ssbo;
    const bool keep_vbo = keep && ((is_vbo && strstr(keep, "vbo")) || (is_ssbo && strstr(keep, "ssbo")));
    if (wgpu_pool_enabled() && wgpu_poolable(usage)) {
      const uint64_t sz = wgpuBufferGetSize(b);
      std::lock_guard<std::mutex> lock(g_buf_free_mutex);
      auto &bucket = g_buf_pool[wgpu_pool_key(sz, usage)];
      if (sz <= (4u << 20) && g_pool_bytes + sz <= (48u << 20) && bucket.size() < 256 && g_pool_count < 400) {
        g_pool_count++;
        bucket.push_back({b, g_pool_epoch});
        g_pool_bytes += sz;
        continue; /* Pool keeps the caller's reference. */
      }
    }
    if (!no_buf && !keep_vbo && (nu_mask == 0 || (usage & nu_mask) == 0)) {
      wgpuBufferDestroy(b);
    }
    wgpuBufferRelease(b);
  }
  /* Evict pooled buffers unused for ~1000 flushes (a few seconds). */
  g_pool_epoch++;
  if ((g_pool_epoch & 63) == 0) {
    std::lock_guard<std::mutex> lock(g_buf_free_mutex);
    for (auto &kv : g_buf_pool) {
      auto &v = kv.second;
      size_t keep_n = 0;
      for (PooledBuf &pb : v) {
        if (g_pool_epoch - pb.epoch > 1000) {
          g_pool_bytes -= wgpuBufferGetSize(pb.b);
          g_pool_count--;
          wgpuBufferDestroy(pb.b);
          wgpuBufferRelease(pb.b);
        }
        else {
          v[keep_n++] = pb;
        }
      }
      v.resize(keep_n);
    }
  }
}

namespace {
WGPUBuffer g_capture_buf = nullptr;
size_t g_capture_cap = 0;
uint32_t g_capture_w = 0, g_capture_h = 0, g_capture_bpr = 0, g_capture_bpp = 0;
uint8_t *g_capture_pixels = nullptr;
volatile int g_capture_ready = 0; /* 0 = pending, 1 = ok, -1 = fail */
}  // namespace

namespace blender::gpu {

/* All live contexts, for cross-context scrubbing of freed texture wrappers. */
std::vector<WebGPUContext *> g_all_contexts;

/* B3: groups dropped when their texture died, and MB of destroyed textures they pinned. */
static long long g_stat_bg_purged = 0, g_stat_pin_bytes = 0;
long long wgpu_stat_bg_purged()
{
  return g_stat_bg_purged;
}
long long wgpu_stat_pin_mb()
{
  return g_stat_pin_bytes / (1024 * 1024);
}

void WebGPUContext::scrub_texture_all_contexts(WebGPUTexture *tex)
{
  wgpu_depth_snapshot_forget(tex);
  /* WGPU_BG_PURGE=0 (?bgpurge=0) only counts, for A/B on the iPad. */
  static const char *purge_env = getenv("WGPU_BG_PURGE");
  static const bool purge = !(purge_env && purge_env[0] == '0');
  const std::vector<WGPUTextureView> views = tex->views_collect();
  int hits = 0;
  for (WebGPUContext *ctx : g_all_contexts) {
    ctx->scrub_texture(tex);
    if (!views.empty()) {
      hits += ctx->bind_groups_drop_views(views.data(), int(views.size()), purge);
    }
  }
  g_stat_bg_purged += hits;
  if (hits > 0) {
    g_stat_pin_bytes += tex->alloc_bytes();
  }
}

void WebGPUContext::clear_bind_group_cache_all_contexts()
{
  for (WebGPUContext *ctx : g_all_contexts) {
    ctx->clear_bind_group_cache();
  }
}

/* --- webgpu_async_pipeline.hh --- */

struct PendingPipeline {
  uint64_t shader_uid;
  bool failed;
};
/* Only the Blender thread touches these (the callbacks run there too, between two frames). */
static std::map<std::pair<WebGPUContext *, uint64_t>, PendingPipeline> g_async_pending;
static std::unordered_map<uint64_t, uint64_t> g_async_ready_stamp;
static uint64_t g_async_stamp = 0;
static bool g_async_enabled = false, g_async_skipped = false, g_async_skipped_shadow = false;
static std::atomic<int> g_async_count = 0;

void wgpu_async_pipelines_set(const bool enable)
{
  static const bool off = getenv("WGPU_SYNC_PIPES") != nullptr;
  g_async_enabled = enable && !off;
}
bool wgpu_async_pipelines_enabled()
{
  return g_async_enabled;
}
static std::atomic<int> g_queued_materials = 0;
static std::atomic<double> g_queued_materials_time = 0.0;
void wgpu_queued_materials_set(const int count)
{
  g_queued_materials = count;
#ifdef __EMSCRIPTEN__
  g_queued_materials_time = emscripten_get_now();
#endif
}
#ifdef __EMSCRIPTEN__
/* For the page and the tests (any thread). A viewport that no longer draws EEVEE reports nothing, its last count expires. */
extern "C" EMSCRIPTEN_KEEPALIVE int blender_web_pipelines_pending()
{
  const bool recent = emscripten_get_now() - g_queued_materials_time.load() < 3000.0;
  return g_async_count.load(std::memory_order_relaxed) + (recent ? g_queued_materials.load() : 0);
}
#endif
int wgpu_async_pipelines_pending()
{
  return g_async_count.load(std::memory_order_relaxed);
}
bool wgpu_async_skipped_take(bool &r_shadow)
{
  const bool skipped = g_async_skipped;
  r_shadow = g_async_skipped_shadow;
  g_async_skipped = g_async_skipped_shadow = false;
  return skipped;
}
static bool async_shader_pending(const uint64_t uid)
{
  for (const auto &p : g_async_pending) {
    if (p.second.shader_uid == uid && !p.second.failed) {
      return true;
    }
  }
  return false;
}
bool wgpu_shader_is_waiting(Shader *shader, const bool translate)
{
  WebGPUShader *sh = static_cast<WebGPUShader *>(shader);
  if (sh == nullptr) {
    return false;
  }
  if (!sh->is_translated()) {
    if (!translate) {
      return true;
    }
    sh->ensure_translated();
    g_async_ready_stamp[sh->uid] = ++g_async_stamp; /* It may have been waiting for this. */
  }
  return async_shader_pending(sh->uid);
}
uint64_t wgpu_shader_ready_stamp(Shader *shader)
{
  auto it = shader ? g_async_ready_stamp.find(static_cast<WebGPUShader *>(shader)->uid) : g_async_ready_stamp.end();
  return it == g_async_ready_stamp.end() ? 0 : it->second;
}
uint64_t wgpu_shader_ready_stamp_global()
{
  return g_async_stamp;
}
static void async_pending_erase(const std::pair<WebGPUContext *, uint64_t> &id)
{
  auto it = g_async_pending.find(id);
  if (it != g_async_pending.end()) {
    if (!it->second.failed) {
      g_async_count.fetch_sub(1, std::memory_order_relaxed);
    }
    g_async_pending.erase(it);
  }
}

/* Whose draws may be missing for some frames: materials (EEVEE shows the default surface) and the slow passes that only feed
 * the accumulation, which starts again after a skipped draw. Not volumes: their textures live on. */
static bool async_allowed(const std::string &name, const bool compute)
{
  if (compute) {
    return name == "eevee_film_comp";
  }
  return (name.compare(0, 2, "MA") == 0 && name.find("_volume_") == std::string::npos && name.find("_occupancy_") == std::string::npos) ||
         name.compare(0, 21, "eevee_deferred_light_") == 0;
}

struct AsyncRequest {
  std::pair<WebGPUContext *, uint64_t> id;
  uint64_t uid;
};

/* Returns the request to start, or null with \a r_skip = the caller skips the draw (it compiles already). */
static AsyncRequest *async_request_begin(WebGPUContext *ctx, const uint64_t key, WebGPUShader *shader, const bool compute, bool &r_skip)
{
  r_skip = false;
  if (!g_async_enabled) {
    return nullptr;
  }
  const std::string name = shader->name_get().c_str();
  if (!async_allowed(name, compute)) {
    return nullptr;
  }
  const std::pair<WebGPUContext *, uint64_t> id(ctx, key);
  auto it = g_async_pending.find(id);
  if (it != g_async_pending.end() && it->second.failed) {
    return nullptr; /* The synchronous way reports the error. */
  }
  r_skip = true;
  g_async_skipped = true;
  g_async_skipped_shadow |= name.find("_shadow_") != std::string::npos;
  if (it != g_async_pending.end()) {
    return nullptr;
  }
  g_async_pending[id] = {shader->uid, false};
  g_async_count.fetch_add(1, std::memory_order_relaxed);
  return new AsyncRequest{id, shader->uid};
}

/* Runs on the Blender thread between two frames. True: the pipeline goes into the cache of the context. */
static bool async_request_end(AsyncRequest *rq, const bool success, const int status, const WGPUStringView message)
{
  auto it = g_async_pending.find(rq->id);
  /* No entry: the shader or the context is gone. */
  if (it == g_async_pending.end() || it->second.shader_uid != rq->uid) {
    return false;
  }
  if (success) {
    async_pending_erase(rq->id);
  }
  else {
    fprintf(stderr, "WGPU_ASYNC pipeline failed (%d): %.*s\n", status, int(std::min<size_t>(message.length, 200)), message.data ? message.data : "");
    fflush(stderr);
    it->second.failed = true;
    g_async_count.fetch_sub(1, std::memory_order_relaxed);
  }
  if (!async_shader_pending(rq->uid)) {
    g_async_ready_stamp[rq->uid] = ++g_async_stamp;
  }
  return success;
}

/* The shader and the context of a failed request still exist. */
static bool async_request_alive(const AsyncRequest *rq)
{
  auto it = g_async_pending.find(rq->id);
  return it != g_async_pending.end() && it->second.shader_uid == rq->uid;
}

bool WebGPUContext::render_pipeline_request(const uint64_t key, WebGPUShader *shader, const WGPURenderPipelineDescriptor &desc)
{
  bool skip;
  if (AsyncRequest *rq = async_request_begin(this, key, shader, false, skip)) {
    WGPUCreateRenderPipelineAsyncCallbackInfo cb = {};
    cb.mode = WGPUCallbackMode_AllowSpontaneous;
    cb.userdata1 = rq;
    cb.callback = [](WGPUCreatePipelineAsyncStatus status, WGPURenderPipeline p, WGPUStringView message, void *ud1, void *) {
      AsyncRequest *rq = static_cast<AsyncRequest *>(ud1);
      if (async_request_end(rq, status == WGPUCreatePipelineAsyncStatus_Success && p, int(status), message) &&
          rq->id.first->render_pipeline_get(rq->id.second) == nullptr)
      {
        rq->id.first->render_pipeline_put(rq->id.second, rq->uid, p);
      }
      else if (ELEM(status, WGPUCreatePipelineAsyncStatus_ValidationError, WGPUCreatePipelineAsyncStatus_InternalError) && async_request_alive(rq)) {
        rq->id.first->render_pipelines_[rq->id.second] = {nullptr, rq->uid, true};
      }
      else if (p) {
        wgpuRenderPipelineRelease(p);
      }
      delete rq;
    };
    wgpuDeviceCreateRenderPipelineAsync(device_, &desc, cb);
  }
  return skip;
}

bool WebGPUContext::compute_pipeline_request(const uint64_t key, WebGPUShader *shader, const WGPUComputePipelineDescriptor &desc)
{
  bool skip;
  if (AsyncRequest *rq = async_request_begin(this, key, shader, true, skip)) {
    WGPUCreateComputePipelineAsyncCallbackInfo cb = {};
    cb.mode = WGPUCallbackMode_AllowSpontaneous;
    cb.userdata1 = rq;
    cb.callback = [](WGPUCreatePipelineAsyncStatus status, WGPUComputePipeline p, WGPUStringView message, void *ud1, void *) {
      AsyncRequest *rq = static_cast<AsyncRequest *>(ud1);
      if (async_request_end(rq, status == WGPUCreatePipelineAsyncStatus_Success && p, int(status), message) &&
          rq->id.first->compute_pipeline_get(rq->id.second) == nullptr)
      {
        rq->id.first->compute_pipeline_put(rq->id.second, rq->uid, p);
      }
      else if (ELEM(status, WGPUCreatePipelineAsyncStatus_ValidationError, WGPUCreatePipelineAsyncStatus_InternalError) && async_request_alive(rq)) {
        rq->id.first->compute_pipelines_[rq->id.second] = {nullptr, rq->uid, true};
      }
      else if (p) {
        wgpuComputePipelineRelease(p);
      }
      delete rq;
    };
    wgpuDeviceCreateComputePipelineAsync(device_, &desc, cb);
  }
  return skip;
}

/* A shader (or with 0 every shader of the context) will not draw any more. */
static void async_pending_drop(WebGPUContext *ctx, const uint64_t shader_uid)
{
  for (auto it = g_async_pending.begin(); it != g_async_pending.end();) {
    if ((ctx == nullptr || it->first.first == ctx) && (shader_uid == 0 || it->second.shader_uid == shader_uid)) {
      const std::pair<WebGPUContext *, uint64_t> id = it->first;
      ++it;
      async_pending_erase(id);
    }
    else {
      ++it;
    }
  }
}

void WebGPUContext::drop_bad_pipelines()
{
#ifdef __EMSCRIPTEN__
  static int s_seen = 0;
  const int count = EM_ASM_INT({ return globalThis.__badPipes | 0; });
  if (count == s_seen) {
    return;
  }
  s_seen = count;
  bool dropped = false;
  auto drop = [&](auto &pipelines, auto release) {
    for (auto &item : pipelines) {
      if (item.second.pipeline && EM_ASM_INT({ return WebGPU.getJsObject($0).__bad ? 1 : 0; }, item.second.pipeline)) {
        fprintf(stderr, "WGPU_PIPE_BAD pipeline rejected, its draws are skipped from now on\n");
        fflush(stderr);
        release(item.second.pipeline);
        item.second.pipeline = nullptr;
        item.second.failed = true;
        dropped = true;
        g_async_skipped = true; /* The frames so far were incomplete: EEVEE starts again. */
      }
    }
  };
  for (WebGPUContext *ctx : g_all_contexts) {
    drop(ctx->render_pipelines_, wgpuRenderPipelineRelease);
    drop(ctx->compute_pipelines_, wgpuComputePipelineRelease);
  }
  if (dropped) {
    /* Groups made from the layout of a rejected pipeline are invalid too, their key does not know the pipeline. */
    clear_bind_group_cache_all_contexts();
  }
#endif
}

void WebGPUContext::free_shader_pipelines_all_contexts(const uint64_t shader_uid)
{
  async_pending_drop(nullptr, shader_uid);
  g_async_ready_stamp.erase(shader_uid);
  for (WebGPUContext *ctx : g_all_contexts) {
    for (auto it = ctx->render_pipelines_.begin(); it != ctx->render_pipelines_.end();) {
      if (it->second.shader_uid == shader_uid) {
        if (it->second.pipeline) {
          wgpuRenderPipelineRelease(it->second.pipeline);
        }
        it = ctx->render_pipelines_.erase(it);
      }
      else {
        ++it;
      }
    }
    for (auto it = ctx->compute_pipelines_.begin(); it != ctx->compute_pipelines_.end();) {
      if (it->second.shader_uid == shader_uid) {
        if (it->second.pipeline) {
          wgpuComputePipelineRelease(it->second.pipeline);
        }
        it = ctx->compute_pipelines_.erase(it);
      }
      else {
        ++it;
      }
    }
  }
}

}  // namespace blender::gpu

void wgpu_scrub_buffer_all_contexts(WGPUBuffer buf)
{
  for (blender::gpu::WebGPUContext *ctx : blender::gpu::g_all_contexts) {
    ctx->scrub_buffer(buf);
  }
}
uint64_t wgpu_min_recording_seq()
{
  uint64_t m = UINT64_MAX;
  for (blender::gpu::WebGPUContext *ctx : blender::gpu::g_all_contexts) {
    m = std::min(m, ctx->recording_seq());
  }
  return m;
}

namespace blender::gpu {

static uint32_t align256(uint32_t v)
{
  return (v + 255u) & ~255u;
}

/* The (singleton, in the browser) WGPUInstance, needed for wgpuInstanceWaitAny.
 * Must be created with the TimedWaitAny feature so a blocking wait with a
 * non-zero timeout is allowed (emdawnwebgpu implements it via JSPI). Cached. */
static WGPUInstance webgpu_instance()
{
  static WGPUInstance s_instance = nullptr;
  /* H66: without JSPI/Asyncify the TimedWaitAny feature is refused and wgpuCreateInstance returns null;
   * retrying on every call (~20×/s via wgpu_process_events) spammed the console ("timedWaitAnyEnable
   * requested…", ~12k lines per 7 min soak). Try once; behaviour otherwise identical (null instance). */
  static bool s_tried = false;
  if (s_instance == nullptr && !s_tried) {
    s_tried = true;
    WGPUInstanceFeatureName feats[] = {WGPUInstanceFeatureName_TimedWaitAny};
    WGPUInstanceLimits ilimits = {};
    ilimits.timedWaitAnyMaxCount = 8;
    WGPUInstanceDescriptor idesc = {};
    idesc.requiredFeatureCount = 1;
    idesc.requiredFeatures = feats;
    idesc.requiredLimits = &ilimits;
    s_instance = wgpuCreateInstance(&idesc);
  }
  return s_instance;
}

void wgpu_process_events()
{
  if (WGPUInstance inst = webgpu_instance()) {
    wgpuInstanceProcessEvents(inst);
  }
}

WebGPUContext::WebGPUContext(GHOST_IWindow * /*ghost_window*/,
                             GHOST_IContext * /*ghost_context*/)
{
#ifdef __EMSCRIPTEN__
  /* Acquire the JS-provided device ONCE and share it across all WebGPU contexts
   * (Blender creates more than one; emscripten_webgpu_get_device only hands the
   * device over on the first/right thread, and Module.preinitializedWebGPUDevice
   * isn't visible on every thread under PROXY_TO_PTHREAD). The WGPUDevice handle
   * lives in shared wasm memory, so reusing it across contexts/threads works.
   * Probe guards against the device-less headless case (plain node, no device). */
  static WGPUDevice s_shared_device = nullptr;
  if (s_shared_device == nullptr) {
    const int has_device = EM_ASM_INT({
      return (typeof Module !== "undefined" && Module["preinitializedWebGPUDevice"]) ? 1 : 0;
    });
    if (has_device) {
      s_shared_device = emscripten_webgpu_get_device();
    }
  }
  device_ = s_shared_device;
#endif
  if (device_) {
    queue_ = wgpuDeviceGetQueue(device_);
    fprintf(stderr, "WEBGPU_CONTEXT device=%p queue=%p (real device acquired)\n",
            (void *)device_, (void *)queue_);
  }
  else {
    fprintf(stderr, "WEBGPU_CONTEXT no device (degraded headless mode)\n");
  }
  fflush(stderr);
  /* TODO: a default framebuffer wrapping the canvas swapchain. For headless
   * render-to-texture (Cycles-style output, Workbench bring-up) this stays a
   * dummy until surface presentation is wired. */
  state_manager = new WebGPUStateManager();
  {
    WebGPUFrameBuffer *bb = new WebGPUFrameBuffer("WebGPUBackbuffer");
    bb->set_is_backbuffer(true);
    back_left = active_fb = bb;
  }
  imm = new WebGPUImmediate();
  g_all_contexts.push_back(this);
}

WebGPUContext::~WebGPUContext()
{
  async_pending_drop(this, 0);
  g_all_contexts.erase(std::remove(g_all_contexts.begin(), g_all_contexts.end(), this),
                       g_all_contexts.end());
  render_pass_end();
  if (encoder_) {
    wgpuCommandEncoderRelease(encoder_);
  }
  if (default_sampler_) {
    wgpuSamplerRelease(default_sampler_);
  }
  if (capture_src_) {
    wgpuTextureRelease(capture_src_);
  }
  for (auto &kv : render_pipelines_) {
    if (kv.second.pipeline) {
      wgpuRenderPipelineRelease(kv.second.pipeline);
    }
  }
  for (auto &kv : compute_pipelines_) {
    if (kv.second.pipeline) {
      wgpuComputePipelineRelease(kv.second.pipeline);
    }
  }
  free_resources();
  delete state_manager;
  state_manager = nullptr;
  if (queue_) {
    wgpuQueueRelease(queue_);
  }
  /* device_ is the shared, JS-owned device (see ctor) — do NOT release it here;
   * other contexts share it and JS still holds the reference. */
  if (false && device_) {
    wgpuDeviceRelease(device_);
  }
}

void WebGPUContext::set_capture_target(WebGPUTexture *t)
{
  if (t == nullptr) {
    return;
  }
  WGPUTexture h = t->wgpu_texture();
  if (h == nullptr) {
    return;
  }
  /* Last-wins: a later draw to the final combined framebuffer should replace an
   * earlier capture (e.g. the world/background draw over the initial clear), so
   * the read-back reflects the fully rendered frame, not the first content draw.
   * AddRef now (texture is alive at draw time) so the handle survives the pooled
   * gpu::Texture being released/reused before we record the copy; release any
   * previously-held handle. */
  wgpuTextureAddRef(h);
  if (capture_src_) {
    wgpuTextureRelease(capture_src_);
  }
  capture_src_ = h;
  capture_w_ = uint32_t(std::max(t->width_get(), 1));
  capture_h_ = uint32_t(std::max(t->height_get(), 1));
  capture_fmt_ = webgpu_texture_format(t->format_get());
  capture_pending_ = true;
}

void WebGPUContext::debug_capture_buffer(WGPUBuffer buf, size_t size)
{
  if (buf == nullptr || device_ == nullptr || size == 0) {
    return;
  }
  const size_t need = (size + 255) & ~size_t(255);
  if (g_capture_buf == nullptr || g_capture_cap < need) {
    if (g_capture_buf) {
      wgpuBufferRelease(g_capture_buf);
    }
    WGPUBufferDescriptor bd = {};
    bd.size = need;
    bd.usage = WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead;
    g_capture_buf = wgpuDeviceCreateBuffer(device_, &bd);
    g_capture_cap = need;
  }
  render_pass_end();
  WGPUCommandEncoder enc = ensure_encoder();
  if (enc == nullptr || g_capture_buf == nullptr) {
    return;
  }
  wgpuCommandEncoderCopyBufferToBuffer(enc, buf, 0, g_capture_buf, 0, (size + 3) & ~size_t(3));
  /* h == 1 signals "raw buffer" to the JS mapper (dumped as uint32 words). */
  g_capture_w = uint32_t(size);
  g_capture_h = 1;
  g_capture_bpr = uint32_t(size);
  g_capture_bpp = 1;
  g_capture_ready = 0;
  flush_encoder();
}

void WebGPUContext::debug_capture_stencil(WGPUTexture tex, uint32_t w, uint32_t h)
{
  if (tex == nullptr || device_ == nullptr) {
    return;
  }
  const uint32_t bpr = (w + 255u) & ~255u; /* Stencil8: 1 byte/px, 256B row align. */
  const size_t need = size_t(bpr) * h;
  if (g_capture_buf == nullptr || g_capture_cap < need) {
    if (g_capture_buf) {
      wgpuBufferRelease(g_capture_buf);
    }
    WGPUBufferDescriptor bd = {};
    bd.size = (need + 255) & ~size_t(255);
    bd.usage = WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead;
    g_capture_buf = wgpuDeviceCreateBuffer(device_, &bd);
    g_capture_cap = bd.size;
  }
  render_pass_end();
  WGPUCommandEncoder enc = ensure_encoder();
  if (enc == nullptr || g_capture_buf == nullptr) {
    return;
  }
  WGPUTexelCopyTextureInfo src = {};
  src.texture = tex;
  src.aspect = WGPUTextureAspect_StencilOnly;
  WGPUTexelCopyBufferInfo dst = {};
  dst.buffer = g_capture_buf;
  dst.layout.bytesPerRow = bpr;
  dst.layout.rowsPerImage = h;
  WGPUExtent3D ext = {w, h, 1};
  wgpuCommandEncoderCopyTextureToBuffer(enc, &src, &dst, &ext);
  g_capture_w = w;
  g_capture_h = h;
  g_capture_bpr = bpr;
  g_capture_bpp = 1;
  g_capture_ready = 0;
  flush_encoder();
}

WGPUCommandEncoder WebGPUContext::ensure_encoder()
{
  /* The caller records a copy or its own pass, a clear may have left a pass open. */
  render_pass_end();
  if (encoder_ == nullptr && device_ != nullptr) {
    WGPUCommandEncoderDescriptor desc = {};
    encoder_ = wgpuDeviceCreateCommandEncoder(device_, &desc);
    encoder_seq_ = g_free_seq.load();
  }
  return encoder_;
}

void WebGPUContext::render_pass_ensure(WebGPUFrameBuffer &fb)
{
  WebGPUApiTimer api_timer;
  if (render_pass_ != nullptr && render_pass_fb_ == &fb) {
    return;
  }
  if (render_pass_ != nullptr) {
    extern int g_stat_fbswitch;
    g_stat_fbswitch++;
  }
  render_pass_end();
  if (ensure_encoder() == nullptr) {
    return;
  }
  render_pass_ = fb.begin_render_pass(encoder_);
  render_pass_fb_ = render_pass_ ? &fb : nullptr;
  extern int g_stat_passes;
  g_stat_passes++;
  static const bool log_passes = getenv("WGPU_PASSLOG") != nullptr;
  if (log_passes) {
    fprintf(stderr, "PASSLOG %s\n", fb.name_get());
  }
}

void WebGPUContext::render_pass_end()
{
  WebGPUApiTimer api_timer;
  if (render_pass_) {
    /* An occlusion query spanning this pass must close before the pass ends
     * (it re-opens in the next pass while the pool's query is still pending). */
    if (occ_query_open_in_pass_) {
      wgpuRenderPassEncoderEndOcclusionQuery(render_pass_);
      occ_query_open_in_pass_ = false;
    }
    wgpuRenderPassEncoderEnd(render_pass_);
    wgpuRenderPassEncoderRelease(render_pass_);
    render_pass_ = nullptr;
    render_pass_fb_ = nullptr;
    pass_buffer_usage_.clear();

    /* Debug capture: copy the captured framebuffer's color into the persistent
     * readback buffer NOW, right after its render pass ends — the texture is
     * still alive (pooled targets get freed/reused soon after, so a deferred copy
     * at the final submit would read garbage). Recorded into the same encoder, so
     * it executes after the just-ended pass's draws. capture_pending_ is set by
     * set_capture_target for each new target; copying here (and clearing it) means
     * the LAST draw to the captured framebuffer wins, so we read the fully
     * rendered combined frame rather than the initial clear. */
    if (encoder_ && capture_src_ && capture_pending_ && device_) {
      const uint32_t w = capture_w_, h = capture_h_;
      const bool is_depth = capture_fmt_ == WGPUTextureFormat_Depth32FloatStencil8 ||
                            capture_fmt_ == WGPUTextureFormat_Depth32Float;
      const uint32_t bpp = is_depth ? 4 : webgpu_format_bytes_per_pixel(capture_fmt_);
      const uint32_t bpr = align256(w * bpp);
      const size_t need = size_t(bpr) * h;
      if (g_capture_buf == nullptr || g_capture_cap < need) {
        if (g_capture_buf) {
          wgpuBufferRelease(g_capture_buf);
        }
        WGPUBufferDescriptor bd = {};
        bd.size = need;
        bd.usage = WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead;
        g_capture_buf = wgpuDeviceCreateBuffer(device_, &bd);
        g_capture_cap = need;
      }
      if (g_capture_buf) {
        WGPUTexelCopyTextureInfo src = {};
        src.texture = capture_src_;
        src.aspect = is_depth ? WGPUTextureAspect_DepthOnly : WGPUTextureAspect_All;
        WGPUTexelCopyBufferInfo dst = {};
        dst.buffer = g_capture_buf;
        dst.layout.bytesPerRow = bpr;
        dst.layout.rowsPerImage = h;
        WGPUExtent3D ext = {w, h, 1};
        wgpuCommandEncoderCopyTextureToBuffer(encoder_, &src, &dst, &ext);
        g_capture_w = w;
        g_capture_h = h;
        g_capture_bpr = bpr;
        g_capture_bpp = bpp;
        capture_pending_ = false;
      }
    }

    /* Passes accumulate in ONE encoder; the encoder is submitted at present,
     * at explicit submit()/flush points, and by the upload GL-order guards
     * (flush_if_pass_open). Historical note: we used to submit per pass so one
     * invalid command couldn't poison every other pass's draws, but at ~90
     * passes/frame the per-submit JS/browser round-trip made the GUI
     * pathologically slow, and runtime validation errors are gone now. This is
     * only correct because hot-path buffer updates write FRESH buffers
     * (uniform arena / copy-on-write) — a queue write can then never
     * retroactively change what an already-recorded pass reads; the remaining
     * in-place writes (texture uploads, shadow-less sub-updates) keep the
     * flush guard. */
  }
}

/* Per-present perf counters (all contexts; printed by present_backbuffer). */
double g_stat_api_ms = 0.0;
int g_stat_api_depth = 0;
bool g_perf_enabled = getenv("WGPU_PERF") != nullptr;
bool g_api_timer_enabled = getenv("WGPU_TRACK") != nullptr;
/** Print WGPU_STATS for every slow frame (tests); otherwise at most once a second. */
static const bool g_stats_all_enabled = getenv("WGPU_STATS") != nullptr;
extern int g_stat_imm_buffers;
extern long long g_stat_imm_bytes;
int g_stat_submits = 0;
int g_stat_passes = 0;
int g_stat_bindgroups = 0;
int g_stat_flushes = 0;  /* passes ended by an upload GL-order guard */
int g_stat_fbswitch = 0; /* passes ended by binding a different framebuffer */
int g_stat_bg_hits = 0;  /* bind-group cache hits */

/* Tally guard flushes by call-site tag (string identity — pass literals). */
static std::map<std::string, int> g_flush_whys;
void webgpu_stat_flush_why(const char *why)
{
  g_flush_whys[why]++;
}
void webgpu_stat_flush_dump()
{
  std::string s;
  for (auto &kv : g_flush_whys) {
    s += kv.first + "=" + std::to_string(kv.second) + " ";
  }
  fprintf(stderr, "WGPU_FLUSH_WHY %s\n", s.c_str());
  fflush(stderr);
  g_flush_whys.clear();
}

void WebGPUContext::flush_encoder()
{
  WebGPUApiTimer api_timer;
  render_pass_end();
  uniform_writes.flush(queue_);
  immediate_writes.flush(queue_);
  if (encoder_ == nullptr) {
    return;
  }
  g_stat_submits++;
  WGPUCommandBufferDescriptor cb_desc = {};
  WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(encoder_, &cb_desc);
  if (queue_ && cmd) {
    wgpu_hb_phase(WGPU_PH_SUBMIT);
    wgpuQueueSubmit(queue_, 1, &cmd);
    wgpu_hb_back();
  }
  if (cmd) {
    wgpuCommandBufferRelease(cmd);
  }
  wgpuCommandEncoderRelease(encoder_);
  encoder_ = nullptr;
  /* H8: contexts that never present (DRW/preview) otherwise keep every full arena chunk forever
   * (~1 MB/s in Sculpt). Everything recorded so far is submitted, so the arena can restart. */
  if (!uni_arena_retired_.empty() && uni_arena_hold_ == 0) {
    uniform_arena_reset();
  }
  /* After encoder_ is cleared (this context no longer records) — and only destroy while no OTHER
   * context (DRW viewport / preview) still has recorded-but-unsubmitted work that may use them. */
  wgpu_flush_buffer_frees();
}

void WebGPUContext::submit()
{
  render_pass_end();
  flush_encoder();
}

WGPUSampler WebGPUContext::default_sampler()
{
  if (default_sampler_ == nullptr && device_ != nullptr) {
    WGPUSamplerDescriptor d = {};
    d.addressModeU = WGPUAddressMode_Repeat;
    d.addressModeV = WGPUAddressMode_Repeat;
    d.addressModeW = WGPUAddressMode_Repeat;
    d.magFilter = WGPUFilterMode_Linear;
    d.minFilter = WGPUFilterMode_Linear;
    d.mipmapFilter = WGPUMipmapFilterMode_Linear;
    d.maxAnisotropy = 1;
    d.lodMaxClamp = 32.0f;
    default_sampler_ = wgpuDeviceCreateSampler(device_, &d);
  }
  return default_sampler_;
}

WGPUSampler WebGPUContext::sampler_for_state(GPUSamplerState state)
{
  if (device_ == nullptr) {
    return nullptr;
  }
  /* Custom/internal states (icon, custom) keep the legacy default. */
  if (state.type != GPU_SAMPLER_STATE_TYPE_PARAMETERS) {
    return default_sampler();
  }
  const uint32_t key = uint32_t(state.filtering) | (uint32_t(state.extend_x) << 16) |
                       (uint32_t(state.extend_yz) << 24);
  if (WGPUSampler *cached = state_samplers_.lookup_ptr(key)) {
    return *cached;
  }
  auto to_address = [](GPUSamplerExtendMode m) {
    switch (m) {
      case GPU_SAMPLER_EXTEND_MODE_REPEAT:
        return WGPUAddressMode_Repeat;
      case GPU_SAMPLER_EXTEND_MODE_MIRRORED_REPEAT:
        return WGPUAddressMode_MirrorRepeat;
      default:
        /* EXTEND and CLAMP_TO_BORDER both clamp; border color is not supported
         * in WebGPU (transparent-black border approximated by edge clamp). */
        return WGPUAddressMode_ClampToEdge;
    }
  };
  const bool linear = (state.filtering & GPU_SAMPLER_FILTERING_LINEAR) != 0;
  const bool mip = (state.filtering & GPU_SAMPLER_FILTERING_MIPMAP) != 0;
  const bool aniso = (state.filtering & GPU_SAMPLER_FILTERING_ANISOTROPIC_16) != 0;
  WGPUSamplerDescriptor d = {};
  d.addressModeU = to_address(state.extend_x);
  d.addressModeV = to_address(state.extend_yz);
  d.addressModeW = to_address(state.extend_yz);
  d.magFilter = linear ? WGPUFilterMode_Linear : WGPUFilterMode_Nearest;
  d.minFilter = linear ? WGPUFilterMode_Linear : WGPUFilterMode_Nearest;
  d.mipmapFilter = mip ? WGPUMipmapFilterMode_Linear : WGPUMipmapFilterMode_Nearest;
  /* GL semantics: without the MIPMAP flag sampling stays on the base level. */
  d.lodMaxClamp = mip ? 32.0f : 0.0f;
  /* Anisotropy requires all-linear filters in WebGPU. */
  d.maxAnisotropy = (aniso && linear && mip) ? 4 : 1;
  WGPUSampler smp = wgpuDeviceCreateSampler(device_, &d);
  state_samplers_.add(key, smp);
  return smp;
}

WGPUTextureView WebGPUContext::dummy_storage_view(WGPUTextureFormat format,
                                                  WGPUTextureViewDimension dim,
                                                  uint32_t variant)
{
  /* `variant` (the binding index) keeps two dummies of the same format in ONE bind group from being
   * the same texture (writable storage aliasing is a validation error). */
  const uint64_t key = (uint64_t(variant) << 56) | (uint64_t(format) << 8) | uint64_t(dim);
  auto it = dummy_storage_views_.find(key);
  if (it != dummy_storage_views_.end()) {
    return it->second;
  }
  if (device_ == nullptr) {
    return nullptr;
  }
  WGPUTextureDescriptor td = {};
  td.dimension = (dim == WGPUTextureViewDimension_3D) ? WGPUTextureDimension_3D :
                                                        WGPUTextureDimension_2D;
  td.size = {1, 1, 1};
  td.format = format;
  td.mipLevelCount = 1;
  td.sampleCount = 1;
  td.usage = WGPUTextureUsage_StorageBinding;
  WGPUTexture tex = wgpuDeviceCreateTexture(device_, &td);
  WGPUTextureView view = nullptr;
  if (tex) {
    WGPUTextureViewDescriptor vd = {};
    vd.format = format;
    vd.dimension = dim;
    vd.baseMipLevel = 0;
    vd.mipLevelCount = 1;
    vd.baseArrayLayer = 0;
    vd.arrayLayerCount = 1;
    view = wgpuTextureCreateView(tex, &vd);
  }
  dummy_storage_views_[key] = view;
  return view;
}

/* Sample type of a color texture format as the bind group layout sees it (UnfilterableFloat counts as Float). */
static WGPUTextureSampleType wgpu_color_sample_type(const WGPUTextureFormat format)
{
  switch (format) {
    case WGPUTextureFormat_R8Uint:
    case WGPUTextureFormat_R16Uint:
    case WGPUTextureFormat_R32Uint:
    case WGPUTextureFormat_RG8Uint:
    case WGPUTextureFormat_RG16Uint:
    case WGPUTextureFormat_RG32Uint:
    case WGPUTextureFormat_RGBA8Uint:
    case WGPUTextureFormat_RGBA16Uint:
    case WGPUTextureFormat_RGBA32Uint:
    case WGPUTextureFormat_RGB10A2Uint:
      return WGPUTextureSampleType_Uint;
    case WGPUTextureFormat_R8Sint:
    case WGPUTextureFormat_R16Sint:
    case WGPUTextureFormat_R32Sint:
    case WGPUTextureFormat_RG8Sint:
    case WGPUTextureFormat_RG16Sint:
    case WGPUTextureFormat_RG32Sint:
    case WGPUTextureFormat_RGBA8Sint:
    case WGPUTextureFormat_RGBA16Sint:
    case WGPUTextureFormat_RGBA32Sint:
      return WGPUTextureSampleType_Sint;
    default:
      return WGPUTextureSampleType_Float;
  }
}

/* The texture in the slot cannot feed the binding at all (float texture left over by another pass in a uint slot...). GL reads
 * undefined values, WebGPU drops the whole frame. */
static bool wgpu_sample_type_mismatch(const WebGPUTexture &tex, const WgslResourceBinding &b)
{
  if (tex.is_depth_format()) {
    return false; /* Depth or stencil aspect, see wgpu_sample_view(). */
  }
  const WGPUTextureSampleType want = ELEM(b.tex_sample, WGPUTextureSampleType_Uint, WGPUTextureSampleType_Sint) ?
                                         b.tex_sample :
                                         WGPUTextureSampleType_Float;
  return b.tex_sample != WGPUTextureSampleType_Depth && wgpu_color_sample_type(tex.wgpu_format()) != want;
}

WGPUTextureView WebGPUContext::dummy_sample_view(const WGPUTextureSampleType type, const WGPUTextureViewDimension dim)
{
  const uint32_t key = (uint32_t(type) << 8) | uint32_t(dim);
  auto it = dummy_sample_views_.find(key);
  if (it != dummy_sample_views_.end()) {
    return it->second;
  }
  if (device_ == nullptr) {
    return nullptr;
  }
  const bool cube = ELEM(dim, WGPUTextureViewDimension_Cube, WGPUTextureViewDimension_CubeArray);
  WGPUTextureDescriptor td = {};
  td.dimension = (dim == WGPUTextureViewDimension_3D) ? WGPUTextureDimension_3D : WGPUTextureDimension_2D;
  td.size = {1, 1, cube ? 6u : 1u};
  td.format = (type == WGPUTextureSampleType_Uint)  ? WGPUTextureFormat_R32Uint :
              (type == WGPUTextureSampleType_Sint)  ? WGPUTextureFormat_R32Sint :
              (type == WGPUTextureSampleType_Depth) ? WGPUTextureFormat_Depth32Float :
                                                      WGPUTextureFormat_RGBA8Unorm;
  td.mipLevelCount = 1;
  td.sampleCount = 1;
  td.usage = WGPUTextureUsage_TextureBinding;
  td.label = {"dummy_sample", WGPU_STRLEN};
  WGPUTexture tex = wgpuDeviceCreateTexture(device_, &td);
  WGPUTextureView view = nullptr;
  if (tex) {
    WGPUTextureViewDescriptor vd = {};
    vd.format = td.format;
    vd.dimension = dim;
    vd.mipLevelCount = 1;
    vd.arrayLayerCount = cube ? 6 : 1;
    view = wgpuTextureCreateView(tex, &vd);
  }
  dummy_sample_views_[key] = view;
  return view;
}

WGPUBuffer WebGPUContext::dummy_uniform_buffer()
{
  if (dummy_ubo_ == nullptr && device_ != nullptr) {
    WGPUBufferDescriptor bd = {};
    bd.usage = WGPUBufferUsage_Uniform;
    bd.size = 65536; /* maxUniformBufferBindingSize: large enough for any block. WebGPU zeroes it. */
    bd.label = {"dummy_ubo", WGPU_STRLEN};
    dummy_ubo_ = wgpuDeviceCreateBuffer(device_, &bd);
  }
  return dummy_ubo_;
}

/* Completed occlusion rounds, keyed by the cursor position the round was
 * issued for (wgpu_select_query_hint). The gizmo handler re-queries the PRESS
 * position when a drag starts — serving that position's completed round (not
 * merely the newest one) is what makes gizmo dragging activate. Small ring. */
struct OccRound {
  int x = INT32_MIN, y = INT32_MIN;
  std::vector<uint32_t> results;
};
static OccRound g_occ_rounds[8];
void wgpu_canvas_read_scope(int delta);
bool wgpu_canvas_read_buffer(WGPUDevice dev, WGPUBuffer buf, size_t size, void *dst);
static int g_occ_round_next = 0;
static int g_occ_hint_x = INT32_MIN, g_occ_hint_y = INT32_MIN;
static bool g_occ_sync = false;

/* Clicks and drags wait for their own answer (through a canvas); mouse moves only highlight, they use the rounds above. */
void wgpu_select_query_sync(const bool sync)
{
  g_occ_sync = sync;
}

void wgpu_select_query_hint(int x, int y)
{
  g_occ_hint_x = x;
  g_occ_hint_y = y;
}

void WebGPUContext::occlusion_pool_begin(uint32_t capacity)
{
  if (device_ == nullptr) {
    return;
  }
  if (occ_qset_ == nullptr || occ_qset_capacity_ < capacity) {
    if (occ_qset_) {
      wgpuQuerySetRelease(occ_qset_);
    }
    occ_qset_capacity_ = std::max(capacity, 256u);
    WGPUQuerySetDescriptor qd = {};
    qd.type = WGPUQueryType_Occlusion;
    qd.count = occ_qset_capacity_;
    occ_qset_ = wgpuDeviceCreateQuerySet(device_, &qd);
  }
  /* The query set must be attached at pass BEGIN — close any open pass. */
  render_pass_end();
  occ_attach_ = (occ_qset_ != nullptr);
  occ_query_pending_ = -1;
  occ_query_open_in_pass_ = false;
}

void WebGPUContext::occlusion_query_end()
{
  if (occ_query_open_in_pass_ && render_pass_ != nullptr) {
    wgpuRenderPassEncoderEndOcclusionQuery(render_pass_);
  }
  occ_query_open_in_pass_ = false;
  occ_query_pending_ = -1;
}

void WebGPUContext::occlusion_pool_read(uint32_t count, uint32_t *r_values)
{
  /* Serve a completed round synchronously. Preference order:
   * 1. A round issued at (about) THIS cursor position that HAS hits.
   * 2. The closest round within a small radius that has hits — the CLICK_DRAG
   *    re-check can land several px from the press point (drag threshold), and
   *    a thin gizmo legitimately misses there even though the user pressed ON
   *    it a moment ago.
   * 3. The exact-position round (a genuine miss), else the newest round. */
  const OccRound *serve = nullptr;
  const OccRound *near_hit = nullptr;
  int near_hit_d2 = INT32_MAX;
  for (int k = 0; k < 8; k++) {
    /* Scan newest → oldest. */
    const OccRound &r = g_occ_rounds[(g_occ_round_next - 1 - k + 16) % 8];
    if (r.results.empty()) {
      continue;
    }
    if (serve == nullptr) {
      serve = &r; /* Newest completed = last-resort fallback. */
    }
    const int dx = r.x - g_occ_hint_x, dy = r.y - g_occ_hint_y;
    const int d2 = dx * dx + dy * dy;
    bool has_hit = false;
    for (const uint32_t v : r.results) {
      if (v != 0u && v != 0xFFFFFFFFu) {
        has_hit = true;
        break;
      }
    }
    if (d2 <= 2 * 2 && has_hit) {
      serve = &r;
      near_hit = nullptr; /* Exact hit round wins outright. */
      break;
    }
    if (d2 <= 16 * 16 && has_hit && d2 < near_hit_d2) {
      near_hit = &r;
      near_hit_d2 = d2;
    }
    if (d2 <= 2 * 2 && serve == &r) {
      /* Exact miss round already the newest; keep scanning for a near hit. */
    }
  }
  if (near_hit != nullptr) {
    serve = near_hit;
  }
  for (uint32_t i = 0; i < count; i++) {
    r_values[i] = (serve && i < serve->results.size()) ? serve->results[i] : 0u;
  }
  occ_attach_ = false;
  if (device_ == nullptr || occ_qset_ == nullptr || count == 0) {
    return;
  }
  count = std::min(count, occ_qset_capacity_);
  /* Resolve this round into a mappable buffer and collect it asynchronously
   * (results are 64-bit sample counts). */
  const bool sync = g_occ_sync && wgpu_sync_readback_available();
  render_pass_end();
  WGPUCommandEncoder enc = ensure_encoder();
  if (enc == nullptr) {
    return;
  }
  const uint64_t size = uint64_t(count) * sizeof(uint64_t);
  WGPUBufferDescriptor rd = {};
  rd.label = {"occ_resolve", WGPU_STRLEN};
  rd.size = size;
  rd.usage = WGPUBufferUsage_QueryResolve | WGPUBufferUsage_CopySrc;
  WGPUBuffer resolve_buf = wgpuDeviceCreateBuffer(device_, &rd);
  WGPUBufferDescriptor md = {};
  md.label = {"occ_map", WGPU_STRLEN};
  md.size = size;
  md.usage = WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead;
  WGPUBuffer map_buf = sync ? nullptr : wgpuDeviceCreateBuffer(device_, &md);
  if (resolve_buf == nullptr || (map_buf == nullptr && !sync)) {
    if (resolve_buf) {
      wgpu_buffer_free(resolve_buf);
    }
    if (map_buf) {
      wgpu_buffer_free(map_buf);
    }
    return;
  }
  wgpuCommandEncoderResolveQuerySet(enc, occ_qset_, 0, count, resolve_buf, 0);
  if (sync) {
    flush_encoder();
    std::vector<uint64_t> vals(count);
    wgpu_canvas_read_scope(1);
    if (wgpu_canvas_read_buffer(device_, resolve_buf, size, vals.data())) {
      OccRound &round = g_occ_rounds[g_occ_round_next++ % 8];
      round.x = g_occ_hint_x;
      round.y = g_occ_hint_y;
      round.results.assign(count, 0u);
      for (uint32_t i = 0; i < count; i++) {
        r_values[i] = round.results[i] = uint32_t(std::min<uint64_t>(vals[i], 0xFFFFFFFFu));
      }
    }
    wgpu_canvas_read_scope(-1);
    wgpu_buffer_free(resolve_buf);
    return;
  }
  wgpuCommandEncoderCopyBufferToBuffer(enc, resolve_buf, 0, map_buf, 0, size);
  flush_encoder();
  wgpu_buffer_free(resolve_buf);

  struct OccMapCtx {
    WGPUBuffer buf;
    uint32_t count;
    int x, y;
  };
  OccMapCtx *mc = new OccMapCtx{map_buf, count, g_occ_hint_x, g_occ_hint_y};
  WGPUBufferMapCallbackInfo cb = {};
  cb.mode = WGPUCallbackMode_AllowSpontaneous;
  cb.userdata1 = mc;
  cb.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void *ud1, void *) {
    OccMapCtx *mc = static_cast<OccMapCtx *>(ud1);
    if (status == WGPUMapAsyncStatus_Success) {
      const uint64_t *vals = static_cast<const uint64_t *>(
          wgpuBufferGetConstMappedRange(mc->buf, 0, uint64_t(mc->count) * sizeof(uint64_t)));
      if (vals) {
        OccRound &round = g_occ_rounds[g_occ_round_next % 8];
        g_occ_round_next++;
        round.x = mc->x;
        round.y = mc->y;
        round.results.assign(mc->count, 0u);
        for (uint32_t i = 0; i < mc->count; i++) {
          round.results[i] = uint32_t(std::min<uint64_t>(vals[i], 0xFFFFFFFFu));
        }
      }
      wgpuBufferUnmap(mc->buf);
    }
    wgpu_buffer_free(mc->buf);
    delete mc;
  };
  wgpuBufferMapAsync(map_buf, WGPUMapMode_Read, 0, size, cb);
}

/* Completed film readback for the GUI F12 path: the render job reads the film
 * texture synchronously (gets zeros — no JSPI), we self-map a capture copy
 * asynchronously here and Blender's main loop injects the pixels into the
 * RenderResult once they arrive (wm_main_step → wgpu_film_result_take). */
struct FilmResult {
  std::vector<float> pixels; /* RGBA float, GL bottom-up rows. */
  int w = 0, h = 0;
  bool fresh = false;
  bool pending = false; /* A film map is in flight (the render's file write must wait for it). */
  bool failed = false;
};
static FilmResult g_film_result;
/* H60: grease pencil renders after the engine (DRW_render_gpencil) onto the CPU Combined pass, which
 * is still zeros on the web → its read-back = GP strokes over transparent black. Captured into a second
 * slot (armed by the GP engine right before its read) and composited over the film on the CPU. */
static FilmResult g_gp_result;
static bool g_gp_capture_armed = false;

/* Only the first 4-channel film read after RE_RenderFrame() starts is captured: EEVEE reads the
 * Combined pass first, then any extra passes (Z, Normal, ...). Capturing the later ones replaced
 * the Combined image with e.g. the Normal pass. */
static bool g_film_capture_armed = true;

void wgpu_film_capture_arm()
{
  g_film_capture_armed = true;
  g_gp_capture_armed = false;
  g_gp_result.fresh = false;
  g_gp_result.pixels.clear();
}

void wgpu_film_gp_capture_arm(bool on)
{
  g_gp_capture_armed = on;
}

bool wgpu_film_capture_pending()
{
  return g_film_result.pending || g_gp_result.pending;
}

bool wgpu_film_gp_result_take(std::vector<float> &r_pixels, int &r_w, int &r_h)
{
  if (!g_gp_result.fresh) {
    return false;
  }
  r_pixels = std::move(g_gp_result.pixels);
  r_w = g_gp_result.w;
  r_h = g_gp_result.h;
  g_gp_result.fresh = false;
  g_gp_result.pixels.clear();
  return true;
}

bool wgpu_film_capture_failed_take()
{
  const bool f = g_film_result.failed;
  g_film_result.failed = false;
  return f;
}

bool wgpu_film_result_take(std::vector<float> &r_pixels, int &r_w, int &r_h)
{
  if (!g_film_result.fresh) {
    return false;
  }
  r_pixels = std::move(g_film_result.pixels);
  r_w = g_film_result.w;
  r_h = g_film_result.h;
  g_film_result.fresh = false;
  g_film_result.pixels.clear();
  return true;
}

void WebGPUContext::film_capture_async(WGPUTexture tex, WGPUTextureFormat fmt, int w, int h)
{
  if (device_ == nullptr || tex == nullptr ||
      !(fmt == WGPUTextureFormat_RGBA16Float || fmt == WGPUTextureFormat_RGBA32Float))
  {
    return;
  }
  FilmResult *slot = nullptr;
  if (g_film_capture_armed) {
    g_film_capture_armed = false;
    slot = &g_film_result;
  }
  else if (g_gp_capture_armed) {
    g_gp_capture_armed = false;
    slot = &g_gp_result;
  }
  else {
    return;
  }
  const uint32_t bpp = (fmt == WGPUTextureFormat_RGBA16Float) ? 8 : 16;
  const uint32_t bpr = align256(uint32_t(w) * bpp);
  const uint64_t size = uint64_t(bpr) * uint64_t(h);
  WGPUBufferDescriptor md = {};
  md.label = {"film_map", WGPU_STRLEN};
  md.size = size;
  md.usage = WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead;
  WGPUBuffer map_buf = wgpuDeviceCreateBuffer(device_, &md);
  if (map_buf == nullptr) {
    return;
  }
  render_pass_end();
  WGPUCommandEncoder enc = ensure_encoder();
  if (enc == nullptr) {
    wgpu_buffer_free(map_buf);
    return;
  }
  WGPUTexelCopyTextureInfo src = {};
  src.texture = tex;
  src.aspect = WGPUTextureAspect_All;
  WGPUTexelCopyBufferInfo dst = {};
  dst.buffer = map_buf;
  dst.layout.bytesPerRow = bpr;
  dst.layout.rowsPerImage = uint32_t(h);
  WGPUExtent3D ext = {uint32_t(w), uint32_t(h), 1};
  wgpuCommandEncoderCopyTextureToBuffer(enc, &src, &dst, &ext);
  flush_encoder();

  struct FilmMapCtx {
    WGPUBuffer buf;
    uint32_t w, h, bpr, bpp;
    FilmResult *slot;
  };
  FilmMapCtx *mc = new FilmMapCtx{map_buf, uint32_t(w), uint32_t(h), bpr, bpp, slot};
  WGPUBufferMapCallbackInfo cb = {};
  cb.mode = WGPUCallbackMode_AllowSpontaneous;
  cb.userdata1 = mc;
  cb.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void *ud1, void *) {
    FilmMapCtx *mc = static_cast<FilmMapCtx *>(ud1);
    FilmResult &res = *mc->slot;
    bool got_pixels = false;
    if (status == WGPUMapAsyncStatus_Success) {
      const uint8_t *raw = static_cast<const uint8_t *>(
          wgpuBufferGetConstMappedRange(mc->buf, 0, uint64_t(mc->bpr) * uint64_t(mc->h)));
      if (raw) {
        res.pixels.resize(size_t(mc->w) * mc->h * 4);
        for (uint32_t y = 0; y < mc->h; y++) {
          const uint8_t *row = raw + size_t(y) * mc->bpr;
          float *out = res.pixels.data() + size_t(y) * mc->w * 4;
          if (mc->bpp == 8) {
            math::half_to_float_array(
                reinterpret_cast<const uint16_t *>(row), out, size_t(mc->w) * 4);
          }
          else {
            std::memcpy(out, row, size_t(mc->w) * 4 * sizeof(float));
          }
        }
        res.w = int(mc->w);
        res.h = int(mc->h);
        res.fresh = true;
        got_pixels = true;
        fprintf(stderr, "WGPU_FILM result ready %ux%u%s\n", mc->w, mc->h, mc->slot == &g_gp_result ? " (grease pencil)" : "");
        fflush(stderr);
      }
      wgpuBufferUnmap(mc->buf);
    }
    res.failed = !got_pixels;
    res.pending = false;
    wgpu_buffer_free(mc->buf);
    delete mc;
  };
  slot->pending = true;
  wgpuBufferMapAsync(map_buf, WGPUMapMode_Read, 0, size, cb);
}

/* -------------------------------------------------------------------- */
/** \name Viewport depth snapshot
 *
 * The 3D cursor (and auto-depth navigation) render a depth pass and immediately read it back
 * with GPU_framebuffer_read_depth(). A synchronous read is impossible without JSPI, so instead
 * we keep an asynchronously refreshed CPU copy of the viewport depth texture ("dtxl_depth"),
 * taken once the viewport has been idle for a moment (never while orbiting), and serve
 * read() from it. The pick's own depth pass only marks the texture "written"; the snapshot is
 * only invalidated at the next present, so the click still sees the pre-click (idle) copy.
 * \{ */

namespace {
struct DepthSnap {
  std::vector<float> depth;
  int w = 0, h = 0;
  bool valid = false;   /* `depth` holds a copy. */
  bool stale = false;   /* Texture changed since the copy was taken. */
  bool written = false; /* Rendered to since the last present. */
  bool pending = false; /* Copy in flight. */
  bool redirty = false; /* Changed again while the copy was in flight. */
  uint32_t serial = 0;
};
std::unordered_map<const WebGPUTexture *, DepthSnap> g_depth_snaps;
uint32_t g_depth_serial = 0;
bool g_depth_timer_armed = false;
double g_depth_dirty_ms = 0.0;
constexpr double DEPTH_IDLE_MS = 120.0;
bool g_depth_sync_ok = false; /* The last #read_depth_area_sync worked: no need for snapshots. */
/* Readback buffers are kept for reuse (same size) instead of created+destroyed per snapshot:
 * WebKit does not return destroyed buffer memory promptly (iPad crash, H5). */
std::vector<std::pair<uint64_t, WGPUBuffer>> g_depth_free_bufs;
}  // namespace

uint64_t webgpu_buffer_gen_next()
{
  static uint64_t g = 0;
  return ++g;
}

void wgpu_depth_snapshot_note_written(const WebGPUTexture *tex)
{
  auto it = g_depth_snaps.find(tex);
  if (it == g_depth_snaps.end()) {
    if (tex->width_get() < 256 || tex->debug_name() != "dtxl_depth") {
      return;
    }
    it = g_depth_snaps.emplace(tex, DepthSnap()).first;
  }
  it->second.written = true;
}

void wgpu_depth_snapshot_forget(const WebGPUTexture *tex)
{
  g_depth_snaps.erase(tex);
}

bool wgpu_depth_snapshot_read(const WebGPUTexture *tex, const int area[4], float *r_data)
{
  const auto it = g_depth_snaps.find(tex);
  if (it == g_depth_snaps.end()) {
    return false;
  }
  const DepthSnap &s = it->second;
  if (!s.valid || s.stale || s.w != tex->width_get() || s.h != tex->height_get()) {
    return false;
  }
  for (int y = 0; y < area[3]; y++) {
    for (int x = 0; x < area[2]; x++) {
      const int sx = area[0] + x, sy = area[1] + y;
      r_data[size_t(y) * area[2] + x] = (sx >= 0 && sy >= 0 && sx < s.w && sy < s.h) ?
                                            s.depth[size_t(sy) * s.w + sx] :
                                            1.0f;
    }
  }
  return true;
}

static void depth_timer_cb(void *ud)
{
  WebGPUContext *ctx = static_cast<WebGPUContext *>(ud);
  g_depth_timer_armed = false;
  for (WebGPUContext *c : g_all_contexts) {
    if (c == ctx) {
      ctx->depth_snapshot_capture();
      return;
    }
  }
}

void WebGPUContext::depth_snapshot_tick()
{
  bool any = false;
  for (auto &kv : g_depth_snaps) {
    DepthSnap &s = kv.second;
    if (s.written) {
      s.written = false;
      s.stale = true;
      s.redirty = true;
      any = true;
    }
  }
  if (!any || g_depth_sync_ok) {
    return;
  }
  g_depth_dirty_ms = emscripten_get_now();
  if (!g_depth_timer_armed) {
    g_depth_timer_armed = true;
    emscripten_set_timeout(depth_timer_cb, DEPTH_IDLE_MS, this);
  }
}

void WebGPUContext::depth_snapshot_capture()
{
  const double idle = emscripten_get_now() - g_depth_dirty_ms;
  if (idle < DEPTH_IDLE_MS - 5.0) {
    /* Viewport redrawn meanwhile: wait for it to settle (re-arm with the remaining time). */
    g_depth_timer_armed = true;
    emscripten_set_timeout(depth_timer_cb, DEPTH_IDLE_MS - idle + 5.0, this);
    return;
  }
  if (device_ == nullptr) {
    return;
  }
  for (auto &kv : g_depth_snaps) {
    DepthSnap &s = kv.second;
    const WebGPUTexture *tex = kv.first;
    if (!s.stale || s.pending || tex->wgpu_texture() == nullptr) {
      continue;
    }
    const WGPUTextureFormat fmt = tex->wgpu_format();
    if (fmt != WGPUTextureFormat_Depth32Float && fmt != WGPUTextureFormat_Depth32FloatStencil8) {
      continue;
    }
    const uint32_t w = uint32_t(tex->width_get()), h = uint32_t(tex->height_get());
    const uint32_t bpr = align256(w * 4u);
    const uint64_t size = uint64_t(bpr) * h;
    WGPUBufferDescriptor md = {};
    md.label = {"depth_snapshot", WGPU_STRLEN};
    md.size = size;
    md.usage = WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead;
    WGPUBuffer map_buf = nullptr;
    /* H8-1: any cached buffer that is big enough serves (Material Preview resizes the viewport
     * region constantly; exact-size matching created one 1.5 MB buffer per new size). */
    size_t best = g_depth_free_bufs.size();
    for (size_t i = 0; i < g_depth_free_bufs.size(); i++) {
      if (g_depth_free_bufs[i].first >= size &&
          (best == g_depth_free_bufs.size() || g_depth_free_bufs[i].first < g_depth_free_bufs[best].first))
      {
        best = i;
      }
    }
    if (best != g_depth_free_bufs.size()) {
      map_buf = g_depth_free_bufs[best].second;
      g_depth_free_bufs.erase(g_depth_free_bufs.begin() + best);
    }
    if (map_buf == nullptr) {
      map_buf = wgpuDeviceCreateBuffer(device_, &md);
    }
    if (map_buf == nullptr) {
      continue;
    }
    render_pass_end();
    WGPUCommandEncoder enc = ensure_encoder();
    if (enc == nullptr) {
      wgpu_buffer_free(map_buf);
      continue;
    }
    WGPUTexelCopyTextureInfo src = {};
    src.texture = tex->wgpu_texture();
    src.aspect = WGPUTextureAspect_DepthOnly;
    WGPUTexelCopyBufferInfo dst = {};
    dst.buffer = map_buf;
    dst.layout.bytesPerRow = bpr;
    dst.layout.rowsPerImage = h;
    WGPUExtent3D ext = {w, h, 1};
    wgpuCommandEncoderCopyTextureToBuffer(enc, &src, &dst, &ext);
    flush_encoder();

    s.pending = true;
    s.redirty = false;
    s.serial = ++g_depth_serial;
    struct MapCtx {
      WGPUBuffer buf;
      const WebGPUTexture *tex;
      uint32_t serial, w, h, bpr;
      uint64_t size;
    };
    MapCtx *mc = new MapCtx{map_buf, tex, s.serial, w, h, bpr, size};
    WGPUBufferMapCallbackInfo cb = {};
    cb.mode = WGPUCallbackMode_AllowSpontaneous;
    cb.userdata1 = mc;
    cb.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void *ud1, void *) {
      MapCtx *mc = static_cast<MapCtx *>(ud1);
      auto it = g_depth_snaps.find(mc->tex);
      /* The texture may have been destroyed (and its address reused) meanwhile: serial check. */
      if (it != g_depth_snaps.end() && it->second.serial == mc->serial) {
        DepthSnap &s = it->second;
        s.pending = false;
        if (status == WGPUMapAsyncStatus_Success) {
          const uint8_t *raw = static_cast<const uint8_t *>(
              wgpuBufferGetConstMappedRange(mc->buf, 0, uint64_t(mc->bpr) * mc->h));
          if (raw) {
            s.depth.resize(size_t(mc->w) * mc->h);
            for (uint32_t y = 0; y < mc->h; y++) {
              std::memcpy(s.depth.data() + size_t(y) * mc->w,
                          raw + size_t(y) * mc->bpr,
                          size_t(mc->w) * sizeof(float));
            }
            s.w = int(mc->w);
            s.h = int(mc->h);
            s.valid = true;
            s.stale = s.redirty;
            if (WGPU_ENV("WGPU_LOG_DEPTH")) {
              float mn = 1.0f;
              for (const float v : s.depth) {
                mn = std::min(mn, v);
              }
              fprintf(stderr, "WGPU_DEPTHSNAP ready %ux%u min=%.5f stale=%d\n", mc->w, mc->h, mn,
                      int(s.stale));
              fflush(stderr);
            }
          }
        }
      }
      bool keep = false;
      if (status == WGPUMapAsyncStatus_Success) {
        wgpuBufferUnmap(mc->buf);
        /* Keep the 2 largest buffers (capacity, not the mapped size). */
        const uint64_t cap = wgpuBufferGetSize(mc->buf);
        if (g_depth_free_bufs.size() >= 2) {
          size_t smallest = 0;
          for (size_t i = 1; i < g_depth_free_bufs.size(); i++) {
            if (g_depth_free_bufs[i].first < g_depth_free_bufs[smallest].first) {
              smallest = i;
            }
          }
          if (g_depth_free_bufs[smallest].first < cap) {
            wgpu_buffer_free(g_depth_free_bufs[smallest].second);
            g_depth_free_bufs.erase(g_depth_free_bufs.begin() + smallest);
          }
        }
        if (g_depth_free_bufs.size() < 2) {
          g_depth_free_bufs.emplace_back(cap, mc->buf);
          keep = true;
        }
      }
      if (!keep) {
        wgpu_buffer_free(mc->buf);
      }
      delete mc;
    };
    wgpuBufferMapAsync(map_buf, WGPUMapMode_Read, 0, size, cb);
  }
}

/** \} */

bool WebGPUContext::uniform_arena_alloc(uint64_t size, WGPUBuffer &r_buf, uint64_t &r_off)
{
  if (device_ == nullptr || size == 0) {
    return false;
  }
  /* minUniformBufferOffsetAlignment is 256. */
  const uint64_t aligned = (size + 255u) & ~uint64_t(255u);
  if (uni_arena_buf_ == nullptr || uni_arena_off_ + aligned > uni_arena_cap_) {
    if (uni_arena_buf_) {
      uniform_writes.flush(queue_);
      uni_arena_retired_.push_back(uni_arena_buf_); /* Destroyed at uniform_arena_reset(). */
    }
    uni_arena_cap_ = std::max<uint64_t>(aligned, 256 * 1024);
    WGPUBufferDescriptor bd = {};
    bd.label = {"uniform_arena", WGPU_STRLEN};
    bd.size = uni_arena_cap_;
    bd.usage = WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst;
    uni_arena_buf_ = wgpuDeviceCreateBuffer(device_, &bd);
    uni_arena_off_ = 0;
    if (uni_arena_buf_ == nullptr) {
      return false;
    }
  }
  r_buf = uni_arena_buf_;
  r_off = uni_arena_off_;
  uni_arena_off_ += aligned;
  return true;
}

WGPUBuffer WebGPUContext::null_attr_buffer()
{
  if (null_attr_buffer_ == nullptr && device_ != nullptr) {
    WGPUBufferDescriptor bd = {};
    bd.label = {"null_attr", WGPU_STRLEN};
    bd.size = 64; /* >= largest vertex format (vec4<f32> = 16 B) at offset 0. */
    bd.usage = WGPUBufferUsage_Vertex | WGPUBufferUsage_CopyDst;
    bd.mappedAtCreation = true;
    null_attr_buffer_ = wgpuDeviceCreateBuffer(device_, &bd);
    if (null_attr_buffer_) {
      /* GL's default for an unfed generic vertex attribute is (0, 0, 0, 1),
       * and shaders DEPEND on w == 1 to detect a missing attribute (e.g.
       * attr_load_orco: all-zero padding made every procedural texture read
       * a constant generated coordinate -> flat). Replicate GL. */
      float *w = static_cast<float *>(wgpuBufferGetMappedRange(null_attr_buffer_, 0, 64));
      if (w != nullptr) {
        for (int i = 0; i < 16; i++) {
          w[i] = (i % 4 == 3) ? 1.0f : 0.0f;
        }
      }
      wgpuBufferUnmap(null_attr_buffer_);
    }
  }
  return null_attr_buffer_;
}

void WebGPUContext::copy_buffer(
    WGPUBuffer src, const uint64_t src_offset, WGPUBuffer dst, const uint64_t dst_offset, uint64_t size)
{
  /* Offsets and size are multiples of 4 (vertex strides are), the buffers are padded to 4. */
  size = std::min({(size + 3) & ~uint64_t(3),
                   (wgpuBufferGetSize(src) - std::min(src_offset, wgpuBufferGetSize(src))) & ~uint64_t(3),
                   (wgpuBufferGetSize(dst) - std::min(dst_offset, wgpuBufferGetSize(dst))) & ~uint64_t(3)});
  if (size == 0 || src == dst || (src_offset & 3) || (dst_offset & 3)) {
    return;
  }
  render_pass_end();
  if (WGPUCommandEncoder enc = ensure_encoder()) {
    wgpuCommandEncoderCopyBufferToBuffer(enc, src, src_offset, dst, dst_offset, size);
  }
}

WGPUBuffer WebGPUContext::snapshot_buffer(WGPUBuffer src, uint64_t size)
{
  /* Copy for the READ-ONLY side of a writable buffer alias (WebGPU forbids the
   * same buffer under read and write bindings in one pass; GL/EEVEE use it for
   * in-place updates where reads must see the pre-pass contents anyway). */
  if (src == nullptr || device_ == nullptr || size == 0) {
    return nullptr;
  }
  const uint64_t key = size ^ (this->snapshot_ordinal(src, size) << 60);
  WGPUBuffer scratch = nullptr;
  auto it = snapshot_buffers_.find(key);
  if (it != snapshot_buffers_.end()) {
    scratch = it->second;
  }
  else {
    WGPUBufferDescriptor bd = {};
    bd.size = size;
    bd.usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst;
    scratch = wgpuDeviceCreateBuffer(device_, &bd);
    snapshot_buffers_[key] = scratch;
  }
  if (scratch == nullptr) {
    return nullptr;
  }
  render_pass_end();
  WGPUCommandEncoder enc = ensure_encoder();
  if (enc == nullptr) {
    return nullptr;
  }
  wgpuCommandEncoderCopyBufferToBuffer(enc, src, 0, scratch, 0, size);
  flush_encoder();
  return scratch;
}

uint64_t WebGPUContext::snapshot_ordinal(const void *source, const uint64_t key)
{
  uint64_t n = 0;
  for (const auto &s : group_snapshots_) {
    if (s.second != key) {
      continue;
    }
    if (s.first == source) {
      return n;
    }
    n++;
  }
  group_snapshots_.emplace_back(source, key);
  return n;
}

WGPUTextureView WebGPUContext::snapshot_for_sampling(WebGPUTexture *t)
{
  /* WebGPU forbids sampling a texture that another binding of the SAME pass
   * writes as a storage image — even for disjoint texels (EEVEE's probe remap
   * does exactly that on the atlas). Emulate GL by sampling a SNAPSHOT: copy the
   * base texture into a cached scratch texture (recorded before the pass) and
   * bind the equivalent view of the scratch. */
  WGPUTexture base = t->wgpu_texture();
  if (base == nullptr || device_ == nullptr) {
    return nullptr;
  }
  const uint32_t w = wgpuTextureGetWidth(base);
  const uint32_t h = wgpuTextureGetHeight(base);
  const uint32_t layers = wgpuTextureGetDepthOrArrayLayers(base);
  const uint32_t mips = wgpuTextureGetMipLevelCount(base);
  const WGPUTextureFormat fmt = wgpuTextureGetFormat(base);

  uint64_t key = 1469598103934665603ull;
  auto mix = [&key](const uint64_t v) { key = (key ^ v) * 0x9E3779B97F4A7C15ull; key ^= key >> 32; };
  for (const uint64_t v : {uint64_t(fmt), uint64_t(w), uint64_t(h), uint64_t(layers), uint64_t(mips), uint64_t(wgpuTextureGetDimension(base))}) {
    mix(v);
  }
  mix(this->snapshot_ordinal(base, key));
  WGPUTexture scratch = nullptr;
  SnapshotTex &snap = snapshot_textures_[key];
  if (snap.last_frame != snap_frame_) {
    snap.prev_frame = snap.last_frame;
    snap.last_frame = snap_frame_;
  }
  if (snap.tex != nullptr) {
    scratch = snap.tex;
  }
  else {
    WGPUTextureDescriptor td = {};
    td.dimension = wgpuTextureGetDimension(base);
    td.size = {w, h, layers};
    td.format = fmt;
    td.mipLevelCount = mips;
    td.sampleCount = 1;
    td.usage = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst;
    scratch = wgpuDeviceCreateTexture(device_, &td);
    snap.tex = scratch;
    static int s_new_logged = 0;
    if (s_new_logged < 40) {
      s_new_logged++;
      fprintf(stderr, "WGPU_SNAP_NEW %ux%ux%u mips=%u frame=%llu\n", w, h, layers, mips,
              (unsigned long long)snap_frame_);
      fflush(stderr);
    }
  }
  if (scratch == nullptr) {
    return nullptr;
  }

  /* Record the copy outside any pass (bind groups are built pre-pass). */
  render_pass_end();
  WGPUCommandEncoder enc = ensure_encoder();
  if (enc == nullptr) {
    return nullptr;
  }
  for (uint32_t m = 0; m < mips; m++) {
    WGPUTexelCopyTextureInfo src = {};
    src.texture = base;
    src.mipLevel = m;
    src.aspect = WGPUTextureAspect_All;
    WGPUTexelCopyTextureInfo dst = src;
    dst.texture = scratch;
    WGPUExtent3D ext = {std::max(w >> m, 1u),
                        std::max(h >> m, 1u),
                        wgpuTextureGetDimension(base) == WGPUTextureDimension_3D ? std::max(layers >> m, 1u) : layers};
    wgpuCommandEncoderCopyTextureToTexture(enc, &src, &dst, &ext);
  }
  flush_encoder();

  /* View of the scratch mirroring the original texture object's view window. */
  const uint64_t window = t->view_window_key();
  WGPUTextureView view = nullptr;
  for (const auto &v : snap.views) {
    if (v.first == window) {
      view = v.second;
    }
  }
  if (view == nullptr) {
    view = t->make_view_of(scratch);
    if (view == nullptr) {
      return nullptr;
    }
    snap.views.emplace_back(window, view);
  }
  wgpuTextureViewAddRef(view); /* For the caller, the snapshot keeps its own. */
  return view;
}

WGPUBuffer WebGPUContext::rw_image_buffer(WebGPUTexture *t, const std::vector<WgslResourceBinding> &bindings, const uint32_t image_binding)
{
  WGPUTexture tex = t->wgpu_texture();
  if (tex == nullptr || device_ == nullptr) {
    return nullptr;
  }
  WGPUTextureFormat declared = WGPUTextureFormat_Undefined;
  for (const WgslResourceBinding &b : bindings) {
    if (b.kind == WgslResourceBinding::STORAGE_TEXTURE && b.binding == image_binding) {
      declared = b.storage_format;
    }
  }
  /* An image of another format is replaced by an empty one of 1 x 1 pixel (#build_bind_group). */
  const bool copy = t->wgpu_format() == declared;
  const int mip = t->view_mip();
  const bool is_3d = wgpuTextureGetDimension(tex) == WGPUTextureDimension_3D;
  const WGPUExtent3D ext = {std::max(wgpuTextureGetWidth(tex) >> mip, 1u),
                            std::max(wgpuTextureGetHeight(tex) >> mip, 1u),
                            is_3d ? std::max(wgpuTextureGetDepthOrArrayLayers(tex) >> mip, 1u) : uint32_t(std::max(t->layer_count(), 1))};
  const uint32_t bytes_per_row = align256(ext.width * webgpu_format_bytes_per_pixel(declared));
  const uint64_t size = copy ? uint64_t(bytes_per_row) * ext.height * ext.depthOrArrayLayers : 256;
  const uint64_t key = size << 4 | this->snapshot_ordinal(copy ? tex : nullptr, size);
  RwImageBuffer &rw = rw_image_buffers_[key];
  if (rw.buffer == nullptr) {
    WGPUBufferDescriptor bd = {};
    bd.label = {"rw_image", WGPU_STRLEN};
    bd.size = size;
    bd.usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst;
    rw.buffer = wgpuDeviceCreateBuffer(device_, &bd);
  }
  rw.last_frame = snap_frame_;
  if (!copy || rw.buffer == nullptr) {
    return rw.buffer;
  }
  render_pass_end();
  WGPUCommandEncoder enc = ensure_encoder();
  if (enc == nullptr) {
    return nullptr;
  }
  WGPUTexelCopyTextureInfo src = {};
  src.texture = tex;
  src.mipLevel = uint32_t(mip);
  src.origin = {0, 0, is_3d ? 0u : uint32_t(t->view_layer())};
  src.aspect = WGPUTextureAspect_All;
  WGPUTexelCopyBufferInfo dst = {};
  dst.buffer = rw.buffer;
  dst.layout.bytesPerRow = bytes_per_row;
  dst.layout.rowsPerImage = ext.height;
  wgpuCommandEncoderCopyTextureToBuffer(enc, &src, &dst, &ext);
  return rw.buffer;
}

void WebGPUContext::snapshot_gc()
{
  /* Called at every end_frame of this context. Keep a snapshot only while it is used in consecutive frames
   * (per-frame workload); one-off users (EEVEE probe remap / irradiance update) get it freed right after.
   * Everything recorded so far is submitted first, so no pending command uses the texture.
   * ?env=WGPU_SNAP_KEEP=1 = old behaviour (keep forever), for A/B. */
  static const bool keep = getenv("WGPU_SNAP_KEEP") != nullptr;
  const uint64_t frame = snap_frame_++;
  for (auto it = rw_image_buffers_.begin(); it != rw_image_buffers_.end();) {
    if (it->second.last_frame + 10 < frame) {
      clear_bind_group_cache(); /* The groups keep it alive. */
      if (it->second.buffer) {
        wgpu_buffer_free(it->second.buffer);
      }
      it = rw_image_buffers_.erase(it);
    }
    else {
      ++it;
    }
  }
  if (keep || snapshot_textures_.empty() || device_ == nullptr) {
    return;
  }
  bool submitted = false;
  for (auto it = snapshot_textures_.begin(); it != snapshot_textures_.end();) {
    SnapshotTex &e = it->second;
    const bool hot = e.last_frame == frame && e.prev_frame + 1 == frame;
    if (e.tex == nullptr && frame - e.last_frame > 1000) {
      it = snapshot_textures_.erase(it);
      continue;
    }
    if (hot || e.tex == nullptr) {
      ++it;
      continue;
    }
    if (!submitted) {
      render_pass_end();
      flush_encoder();
      submitted = true;
    }
    static int s_logged = 0;
    if (s_logged < 20) {
      s_logged++;
      fprintf(stderr,
              "WGPU_SNAP_FREE %ux%ux%u mips=%u views=%zu\n",
              wgpuTextureGetWidth(e.tex),
              wgpuTextureGetHeight(e.tex),
              wgpuTextureGetDepthOrArrayLayers(e.tex),
              wgpuTextureGetMipLevelCount(e.tex),
              e.views.size());
      fflush(stderr);
    }
    /* B3: WebKit keeps a destroyed texture's memory while a cached bind group references its view. */
    if (!e.views.empty()) {
      std::vector<WGPUTextureView> views;
      for (const auto &v : e.views) {
        views.push_back(v.second);
      }
      bind_groups_drop_views(views.data(), int(views.size()), true);
      for (WGPUTextureView v : views) {
        wgpuTextureViewRelease(v);
      }
    }
    wgpuTextureDestroy(e.tex);
    wgpuTextureRelease(e.tex);
    /* Keep the entry (frame history): a per-frame user is then recognised as hot on its next use. */
    e.tex = nullptr;
    e.views.clear();
    ++it;
  }
}

WGPUSampler WebGPUContext::nearest_sampler()
{
  if (nearest_sampler_ == nullptr && device_ != nullptr) {
    WGPUSamplerDescriptor d = {};
    d.addressModeU = WGPUAddressMode_ClampToEdge;
    d.addressModeV = WGPUAddressMode_ClampToEdge;
    d.addressModeW = WGPUAddressMode_ClampToEdge;
    d.magFilter = WGPUFilterMode_Nearest;
    d.minFilter = WGPUFilterMode_Nearest;
    d.mipmapFilter = WGPUMipmapFilterMode_Nearest;
    d.maxAnisotropy = 1;
    d.lodMaxClamp = 32.0f;
    nearest_sampler_ = wgpuDeviceCreateSampler(device_, &d);
  }
  return nearest_sampler_;
}

void WebGPUContext::backbuffer_ensure(int w, int h)
{
  if (device_ == nullptr || w <= 0 || h <= 0) {
    return;
  }
  if (backbuffer_color_ != nullptr && backbuffer_w_ == w && backbuffer_h_ == h) {
    return;
  }
  render_pass_end();
  if (backbuffer_color_) {
    GPU_texture_free(backbuffer_color_);
    backbuffer_color_ = nullptr;
  }
  if (backbuffer_depth_) {
    GPU_texture_free(backbuffer_depth_);
    backbuffer_depth_ = nullptr;
  }
  const eGPUTextureUsage usage = GPU_TEXTURE_USAGE_ATTACHMENT | GPU_TEXTURE_USAGE_SHADER_READ;
  backbuffer_color_ = GPU_texture_create_2d(
      "window_backbuffer_color", w, h, 1, TextureFormat::UNORM_8_8_8_8, usage, nullptr);
  backbuffer_depth_ = GPU_texture_create_2d(
      "window_backbuffer_depth", w, h, 1, TextureFormat::SFLOAT_32_DEPTH_UINT_8, usage, nullptr);
  backbuffer_w_ = w;
  backbuffer_h_ = h;

  GPUAttachment color_att = {backbuffer_color_, -1, 0};
  GPUAttachment depth_att = {backbuffer_depth_, -1, 0};
  back_left->attachment_set(GPU_FB_COLOR_ATTACHMENT0, color_att);
  back_left->attachment_set(GPU_FB_DEPTH_STENCIL_ATTACHMENT, depth_att);
  back_left->size_set(w, h);
  fprintf(stderr, "WGPU_PRESENT backbuffer %dx%d\n", w, h);
  fflush(stderr);
}

#ifdef __EMSCRIPTEN__
/* First real frame: the demo splash/console stays up until Blender presents a
 * frame that actually drew something. The initial present(s) are the startup
 * clear — zero draw work (no bind groups); the first UI/viewport frame creates
 * bind groups. We emit WGPU_FIRST_CONTENT on that frame and the page
 * (demo/src/main.js) swaps the splash for the live canvas then. */
static bool g_wgpu_content_signaled = false;
#endif

void WebGPUContext::present_backbuffer(int w, int h)
{
  wgpu_hb_phase(WGPU_PH_PRESENT);
  g_wgpu_hb[1].fetch_add(1, std::memory_order_relaxed);
  /* G7: dlmalloc's mallinfo() walks every heap chunk; once a second is enough for the heartbeat
   * and the perf sample below (they share it). */
  static double s_mallinfo_ms = -1e9;
  static double s_heap_used_mb = 0.0;
  if (emscripten_get_now() - s_mallinfo_ms > 1000.0) {
    s_mallinfo_ms = emscripten_get_now();
    const struct mallinfo mi = mallinfo();
    g_wgpu_hb[4].store(uint32_t(mi.uordblks), std::memory_order_relaxed);
    s_heap_used_mb = double(mi.uordblks + mi.hblkhd) / 1048576.0;
  }
  if (device_ == nullptr) {
    return;
  }
  backbuffer_ensure(w, h);
  if (backbuffer_color_ == nullptr) {
    return;
  }
  if (surface_ == nullptr) {
    WGPUEmscriptenSurfaceSourceCanvasHTMLSelector canvas_src =
        WGPU_EMSCRIPTEN_SURFACE_SOURCE_CANVAS_HTML_SELECTOR_INIT;
    canvas_src.selector = {"#canvas", WGPU_STRLEN};
    WGPUSurfaceDescriptor sd = {};
    sd.nextInChain = &canvas_src.chain;
    surface_ = wgpuInstanceCreateSurface(webgpu_instance(), &sd);
    if (surface_ == nullptr) {
      static int s_once = 0;
      if (s_once++ == 0) {
        fprintf(stderr, "WGPU_PRESENT surface creation FAILED\n");
        fflush(stderr);
      }
      return;
    }
  }
  if (surface_w_ != w || surface_h_ != h) {
    WGPUSurfaceConfiguration cfg = WGPU_SURFACE_CONFIGURATION_INIT;
    cfg.device = device_;
    /* Matches the backbuffer texture so a plain texture copy presents it. */
    cfg.format = WGPUTextureFormat_RGBA8Unorm;
    cfg.usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopyDst;
    cfg.width = uint32_t(w);
    cfg.height = uint32_t(h);
    cfg.alphaMode = WGPUCompositeAlphaMode_Opaque;
    cfg.presentMode = WGPUPresentMode_Fifo;
    wgpuSurfaceConfigure(surface_, &cfg);
    surface_w_ = w;
    surface_h_ = h;
  }

  WGPUSurfaceTexture st = WGPU_SURFACE_TEXTURE_INIT;
  wgpuSurfaceGetCurrentTexture(surface_, &st);
  if (st.texture == nullptr) {
    return;
  }
  /* The backbuffer uses GL's bottom-up row convention (the vertex wrapper
   * negates y); the canvas wants top-down. Blit with a v-flip. */
  static WGPUShaderModule flip_module = nullptr;
  if (flip_module == nullptr) {
    static const char *WGSL =
        "@vertex fn vs(@builtin(vertex_index) i : u32) -> @builtin(position) vec4f {\n"
        "  var p = array<vec2f, 3>(vec2f(-1.0, -3.0), vec2f(-1.0, 1.0), vec2f(3.0, 1.0));\n"
        "  return vec4f(p[i], 0.0, 1.0);\n"
        "}\n"
        "@group(0) @binding(0) var src : texture_2d<f32>;\n"
        "@group(0) @binding(1) var smp : sampler;\n"
        "@fragment fn fs(@builtin(position) pos : vec4f) -> @location(0) vec4f {\n"
        "  let d = vec2f(textureDimensions(src));\n"
        "  let uv = vec2f(pos.x / d.x, 1.0 - pos.y / d.y);\n"
        "  return vec4f(textureSample(src, smp, uv).rgb, 1.0);\n"
        "}\n";
    WGPUShaderSourceWGSL src_wgsl = {};
    src_wgsl.chain.sType = WGPUSType_ShaderSourceWGSL;
    src_wgsl.code = {WGSL, WGPU_STRLEN};
    WGPUShaderModuleDescriptor md = {};
    md.nextInChain = &src_wgsl.chain;
    md.label = {"present_flip_blit", WGPU_STRLEN};
    flip_module = wgpuDeviceCreateShaderModule(device_, &md);
  }
  static WGPURenderPipeline flip_pipe = nullptr;
  if (flip_pipe == nullptr && flip_module != nullptr) {
    WGPUColorTargetState target = {};
    target.format = WGPUTextureFormat_RGBA8Unorm;
    target.writeMask = WGPUColorWriteMask_All;
    WGPUFragmentState frag = {};
    frag.module = flip_module;
    frag.entryPoint = {"fs", WGPU_STRLEN};
    frag.targetCount = 1;
    frag.targets = &target;
    WGPURenderPipelineDescriptor rpd = {};
    rpd.label = {"present_flip_blit", WGPU_STRLEN};
    rpd.vertex.module = flip_module;
    rpd.vertex.entryPoint = {"vs", WGPU_STRLEN};
    rpd.primitive.topology = WGPUPrimitiveTopology_TriangleList;
    rpd.multisample.count = 1;
    rpd.multisample.mask = 0xFFFFFFFFu;
    rpd.fragment = &frag;
    flip_pipe = wgpuDeviceCreateRenderPipeline(device_, &rpd);
  }
  render_pass_end();
  WGPUCommandEncoder enc = ensure_encoder();
  if (enc && flip_pipe) {
    WGPUTextureView dst_view = wgpuTextureCreateView(st.texture, nullptr);
    WGPUBindGroupLayout bgl = wgpuRenderPipelineGetBindGroupLayout(flip_pipe, 0);
    WGPUBindGroupEntry entries[2] = {};
    entries[0].binding = 0;
    entries[0].textureView = static_cast<WebGPUTexture *>(backbuffer_color_)->wgpu_sample_view();
    entries[1].binding = 1;
    entries[1].sampler = nearest_sampler();
    WGPUBindGroupDescriptor bgd = {};
    bgd.layout = bgl;
    bgd.entryCount = 2;
    bgd.entries = entries;
    WGPUBindGroup bg = wgpuDeviceCreateBindGroup(device_, &bgd);
    WGPURenderPassColorAttachment ca = {};
    ca.view = dst_view;
    ca.loadOp = WGPULoadOp_Clear;
    ca.storeOp = WGPUStoreOp_Store;
    ca.depthSlice = WGPU_DEPTH_SLICE_UNDEFINED;
    WGPURenderPassDescriptor rp = {};
    rp.label = {"present_flip_blit", WGPU_STRLEN};
    rp.colorAttachmentCount = 1;
    rp.colorAttachments = &ca;
    WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(enc, &rp);
    if (pass) {
      wgpuRenderPassEncoderSetPipeline(pass, flip_pipe);
      wgpuRenderPassEncoderSetBindGroup(pass, 0, bg, 0, nullptr);
      wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
      wgpuRenderPassEncoderEnd(pass);
      wgpuRenderPassEncoderRelease(pass);
    }
    flush_encoder();
    if (bg) {
      wgpuBindGroupRelease(bg);
    }
    wgpuBindGroupLayoutRelease(bgl);
    wgpuTextureViewRelease(dst_view);
  }
  /* No wgpuSurfacePresent on emdawnwebgpu: the browser presents the canvas
   * automatically when this task yields (requestAnimationFrame-driven loop). */
  wgpuTextureRelease(st.texture);
  depth_snapshot_tick();

  /* Perf stats: per-frame submit/pass/bindgroup counts (high submit counts are
   * the #1 slowness cause — each is an emscripten→Dawn→browser round trip). */
  {
    extern int g_stat_submits, g_stat_passes, g_stat_bindgroups, g_stat_flushes, g_stat_fbswitch,
        g_stat_bg_hits;
    static int s_frame = 0;
    static double s_last_ms = 0.0;
    const double now_ms = emscripten_get_now();
    const double frame_ms = s_last_ms > 0.0 ? now_ms - s_last_ms : 0.0;
    s_last_ms = now_ms;
    s_frame++;
#ifdef __EMSCRIPTEN__
    {
      static double s_acc_ms = 0.0, s_max_ms = 0.0, s_acc_api = 0.0;
      static int s_acc_n = 0;
      s_acc_ms += frame_ms;
      s_acc_api += g_stat_api_ms;
      if (!g_perf_enabled) {
        s_acc_n = 0;
        s_acc_ms = s_acc_api = s_max_ms = 0.0;
      }
      s_max_ms = std::max(s_max_ms, frame_ms);
      s_acc_n++;
      static double s_last_post_ms = 0.0;
      /* Every 30 frames, or at least once a second (idle frames are rare; telemetry needs fresh numbers). */
      if ((s_acc_n >= 30 || (s_acc_n >= 1 && now_ms - s_last_post_ms >= 1000.0)) && g_perf_enabled) {
        s_last_post_ms = now_ms;
        extern int g_stat_tex_count, g_stat_imm_buffers;
        extern long long g_stat_tex_bytes, g_stat_imm_bytes;
        wgpu_perf_post(s_frame, s_acc_ms / s_acc_n, s_max_ms, g_stat_submits, g_stat_passes,
                       g_stat_bindgroups, g_stat_tex_count, int(g_stat_tex_bytes / (1024 * 1024)),
                       s_acc_api / s_acc_n, g_stat_imm_buffers, int(g_stat_imm_bytes / 1024),
                       s_heap_used_mb);
        s_acc_ms = s_max_ms = s_acc_api = 0.0;
        s_acc_n = 0;
      }
    }
#endif
    /* A line here is a message to the main thread. On the iPad nearly every frame is "slow", so
     * without WGPU_STATS slow frames print at most once a second (P14). */
    static double s_stats_ms = -1e9;
    const bool stats_print = g_stats_all_enabled ?
                                 ((s_frame % 20) == 0 || frame_ms > 25.0) :
                                 (now_ms - s_stats_ms >= 1000.0 &&
                                  ((s_frame % 60) == 0 || frame_ms > 25.0));
    if (s_frame <= 8 || stats_print) {
      s_stats_ms = now_ms;
      fprintf(stderr,
              "WGPU_STATS frame=%d dt=%.1fms submits=%d passes=%d bindgroups=%d bg_hits=%d "
              "guard_flushes=%d fb_switches=%d tex=%d/%lldMB writes=%lld/%lldKB big=%lld bg_purged=%lld pin_mb=%lld\n",
              s_frame,
              frame_ms,
              g_stat_submits,
              g_stat_passes,
              g_stat_bindgroups,
              g_stat_bg_hits,
              g_stat_flushes,
              g_stat_fbswitch,
              [] { extern int g_stat_tex_count; return g_stat_tex_count; }(),
              [] { extern long long g_stat_tex_bytes; return g_stat_tex_bytes / (1024 * 1024); }(),
              g_stat_writes,
              g_stat_write_bytes / 1024,
              g_stat_write_big,
              wgpu_stat_bg_purged(),
              wgpu_stat_pin_mb());
      extern void webgpu_stat_flush_dump();
      webgpu_stat_flush_dump();
    }
    {
      static double s_shadow_ms = 0.0;
      if (now_ms - s_shadow_ms > 2000.0) {
        s_shadow_ms = now_ms;
        fprintf(stderr, "WGPU_SHADOW vbo=%.1fMB ibo=%.1fMB ssbo=%.1fMB ssbo_gpuonly=%.1fMB pool=%.1fMB pipelines=%zu\n",
                g_shadow_vbo / 1048576.0, g_shadow_ibo / 1048576.0, g_shadow_ssbo / 1048576.0,
                g_shadow_ssbo_gpuonly / 1048576.0, g_pool_bytes / 1048576.0,
                render_pipelines_.size() + compute_pipelines_.size());
      }
    }
#ifdef __EMSCRIPTEN__
    /* First frame with actual draw work (bind groups created) = first non-black
     * frame; the startup clear has none. Signal the demo splash to reveal. */
    if (!g_wgpu_content_signaled && g_stat_bindgroups > 0) {
      g_wgpu_content_signaled = true;
      fprintf(stderr, "WGPU_FIRST_CONTENT\n");
      fflush(stderr);
    }
#endif
    g_stat_submits = g_stat_passes = g_stat_bindgroups = g_stat_flushes = g_stat_fbswitch =
        g_stat_bg_hits = 0;
    g_stat_api_ms = 0.0;
    g_stat_imm_buffers = 0;
    g_stat_imm_bytes = 0;
  }
  uniform_arena_reset();
}

/* GHOST_WindowWeb hooks (intern/ghost) — resolved at the final static link. */
extern "C" void blender_webgpu_present(int width, int height)
{
  WebGPUContext *ctx = WebGPUContext::get();
  if (ctx) {
    ctx->present_backbuffer(width, height);
    blender::gpu::wgpu_hb_phase(blender::gpu::WGPU_PH_IDLE);
  }
}
extern "C" void blender_webgpu_backbuffer_size(int width, int height)
{
  WebGPUContext *ctx = WebGPUContext::get();
  if (ctx) {
    ctx->backbuffer_ensure(width, height);
  }
}

void WebGPUContext::generate_mipmaps(WebGPUTexture *t)
{
  if (device_ == nullptr || t == nullptr || t->wgpu_texture() == nullptr) {
    return;
  }
  const WGPUTextureFormat fmt = t->wgpu_format();
  if (t->is_depth_format()) {
    return;
  }
  switch (fmt) {
    /* textureSample needs a float-sampleable, renderable format. */
    case WGPUTextureFormat_RGBA8Unorm:
    case WGPUTextureFormat_RGBA8UnormSrgb:
    case WGPUTextureFormat_R8Unorm:
    case WGPUTextureFormat_RG8Unorm:
    case WGPUTextureFormat_RGBA16Float:
    case WGPUTextureFormat_RG16Float:
    case WGPUTextureFormat_R16Float:
    case WGPUTextureFormat_RGBA32Float:
    case WGPUTextureFormat_RG32Float:
    case WGPUTextureFormat_R32Float:
    case WGPUTextureFormat_RGB10A2Unorm:
    case WGPUTextureFormat_RG11B10Ufloat:
      break;
    default: {
      static int s_mip_log = 0;
      if (s_mip_log < 10) {
        s_mip_log++;
        fprintf(stderr, "WGPU_MIPGEN skipped: format %d not blit-able\n", int(fmt));
        fflush(stderr);
      }
      return;
    }
  }
  const int mips = t->mip_count();
  if (mips <= 1) {
    return;
  }
  /* A mip view without RenderAttachment usage makes the render pass — and with
   * it the entire frame's command buffer — invalid at submit. Skip instead. */
  if (!(wgpuTextureGetUsage(t->wgpu_texture()) & WGPUTextureUsage_RenderAttachment)) {
    static int s_mip_att_log = 0;
    if (s_mip_att_log < 5) {
      s_mip_att_log++;
      fprintf(stderr, "WGPU_MIPGEN skipped: texture lacks RenderAttachment usage\n");
      fflush(stderr);
    }
    return;
  }

  static WGPUShaderModule blit_module = nullptr;
  if (blit_module == nullptr) {
    static const char *WGSL =
        "@vertex fn vs(@builtin(vertex_index) i : u32) -> @builtin(position) vec4f {\n"
        "  var p = array<vec2f, 3>(vec2f(-1.0, -3.0), vec2f(-1.0, 1.0), vec2f(3.0, 1.0));\n"
        "  return vec4f(p[i], 0.0, 1.0);\n"
        "}\n"
        "@group(0) @binding(0) var src : texture_2d<f32>;\n"
        "@group(0) @binding(1) var smp : sampler;\n"
        "@fragment fn fs(@builtin(position) pos : vec4f) -> @location(0) vec4f {\n"
        "  let sd = vec2f(textureDimensions(src));\n"
        "  let dd = max(floor(sd * 0.5), vec2f(1.0));\n"
        "  return textureSample(src, smp, pos.xy / dd);\n"
        "}\n";
    WGPUShaderSourceWGSL src = {};
    src.chain.sType = WGPUSType_ShaderSourceWGSL;
    src.code = {WGSL, WGPU_STRLEN};
    WGPUShaderModuleDescriptor md = {};
    md.nextInChain = &src.chain;
    md.label = {"mipgen_blit", WGPU_STRLEN};
    blit_module = wgpuDeviceCreateShaderModule(device_, &md);
  }
  static std::map<WGPUTextureFormat, WGPURenderPipeline> pipelines;
  WGPURenderPipeline pipe = pipelines.count(fmt) ? pipelines[fmt] : nullptr;
  if (pipe == nullptr) {
    WGPUColorTargetState target = {};
    target.format = fmt;
    target.writeMask = WGPUColorWriteMask_All;
    WGPUFragmentState frag = {};
    frag.module = blit_module;
    frag.entryPoint = {"fs", WGPU_STRLEN};
    frag.targetCount = 1;
    frag.targets = &target;
    WGPURenderPipelineDescriptor rpd = {};
    rpd.label = {"mipgen_blit", WGPU_STRLEN};
    rpd.vertex.module = blit_module;
    rpd.vertex.entryPoint = {"vs", WGPU_STRLEN};
    rpd.primitive.topology = WGPUPrimitiveTopology_TriangleList;
    rpd.multisample.count = 1;
    rpd.multisample.mask = 0xFFFFFFFFu;
    rpd.fragment = &frag;
    pipe = wgpuDeviceCreateRenderPipeline(device_, &rpd);
    pipelines[fmt] = pipe;
  }
  if (pipe == nullptr) {
    return;
  }

  /* Blit passes cannot nest inside whatever pass is open. */
  render_pass_end();
  WGPUBindGroupLayout bgl = wgpuRenderPipelineGetBindGroupLayout(pipe, 0);
  const int layers = std::max(t->layer_count(), 1);
  for (int layer = 0; layer < layers; layer++) {
    for (int mip = 1; mip < mips; mip++) {
      WGPUCommandEncoder enc = ensure_encoder();
      if (enc == nullptr) {
        break;
      }
      /* Single-mip single-layer source view. */
      WGPUTextureViewDescriptor sv = {};
      sv.format = fmt;
      sv.dimension = WGPUTextureViewDimension_2D;
      sv.baseMipLevel = uint32_t(mip - 1);
      sv.mipLevelCount = 1;
      sv.baseArrayLayer = uint32_t(layer);
      sv.arrayLayerCount = 1;
      sv.aspect = WGPUTextureAspect_All;
      WGPUTextureView src_view = wgpuTextureCreateView(t->wgpu_texture(), &sv);
      WGPUTextureView dst_view = t->wgpu_attachment_view(layer, mip);
      if (src_view == nullptr || dst_view == nullptr) {
        if (src_view) {
          wgpuTextureViewRelease(src_view);
        }
        break;
      }
      WGPUBindGroupEntry entries[2] = {};
      entries[0].binding = 0;
      entries[0].textureView = src_view;
      entries[1].binding = 1;
      entries[1].sampler = default_sampler();
      WGPUBindGroupDescriptor bgd = {};
      bgd.layout = bgl;
      bgd.entryCount = 2;
      bgd.entries = entries;
      WGPUBindGroup bg = wgpuDeviceCreateBindGroup(device_, &bgd);

      WGPURenderPassColorAttachment ca = {};
      ca.view = dst_view;
      ca.loadOp = WGPULoadOp_Clear;
      ca.storeOp = WGPUStoreOp_Store;
      ca.depthSlice = WGPU_DEPTH_SLICE_UNDEFINED;
      WGPURenderPassDescriptor rp = {};
      rp.label = {"mipgen_blit", WGPU_STRLEN};
      rp.colorAttachmentCount = 1;
      rp.colorAttachments = &ca;
      WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(enc, &rp);
      if (pass) {
        wgpuRenderPassEncoderSetPipeline(pass, pipe);
        wgpuRenderPassEncoderSetBindGroup(pass, 0, bg, 0, nullptr);
        wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
        wgpuRenderPassEncoderEnd(pass);
        wgpuRenderPassEncoderRelease(pass);
      }
      flush_encoder();
      if (bg) {
        wgpuBindGroupRelease(bg);
      }
      wgpuTextureViewRelease(src_view);
    }
  }
  wgpuBindGroupLayoutRelease(bgl);
}

/* Resolve the texture currently bound for the TEXTURE resource at `binding`
 * within `bindings` (used to pair samplers with their texture). */
WebGPUTexture *WebGPUContext::bound_texture_for_binding(
    ShaderInterface *iface, const std::vector<WgslResourceBinding> &bindings, uint32_t binding)
{
  if (iface == nullptr) {
    return nullptr;
  }
  for (const WgslResourceBinding &b : bindings) {
    if (b.binding != binding || b.kind != WgslResourceBinding::TEXTURE) {
      continue;
    }
    const ShaderInput *in = iface->uniform_get(StringRefNull(b.res_name.c_str()));
    int slot = in ? in->binding : -1;
    return (slot >= 0 && slot < WEBGPU_MAX_TEX) ? bound_tex_[slot] : nullptr;
  }
  return nullptr;
}

static bool wgpu_pc_dyn_enabled()
{
  static const bool on = getenv("WGPU_PC_DYN_OFF") == nullptr;
  return on;
}

WGPUBindGroupLayout WebGPUContext::make_bind_group_layout(
    const std::vector<WgslResourceBinding> &bindings, bool is_compute, ShaderInterface *iface)
{
  if (device_ == nullptr) {
    return nullptr;
  }
  const WGPUShaderStage base_vis = is_compute ?
                                       WGPUShaderStage_Compute :
                                       WGPUShaderStage(WGPUShaderStage_Vertex |
                                                       WGPUShaderStage_Fragment);
  std::vector<WGPUBindGroupLayoutEntry> entries;
  for (const WgslResourceBinding &b : bindings) {
    WGPUBindGroupLayoutEntry e = {};
    e.binding = b.binding;
    /* Visibility follows the stages whose WGSL actually declares the binding (fewer storage
     * buffers per stage on devices with a low maxStorageBuffersPerShaderStage). Only buffers are
     * narrowed: textures/samplers keep both stages (Tint pairs them across modules). */
    WGPUShaderStage vis = base_vis;
    if (!is_compute && b.stage_mask != 0 &&
        (b.kind == WgslResourceBinding::SSBO || b.kind == WgslResourceBinding::UBO))
    {
      vis = WGPUShaderStage((b.stage_mask & 1 ? WGPUShaderStage_Vertex : 0) |
                            (b.stage_mask & 2 ? WGPUShaderStage_Fragment : 0));
    }
    /* Writable storage is illegal in the vertex stage. */
    e.visibility = (b.writable && !is_compute) ? WGPUShaderStage_Fragment : vis;
    switch (b.kind) {
      case WgslResourceBinding::UBO:
        e.buffer.type = WGPUBufferBindingType_Uniform;
        break;
      case WgslResourceBinding::PUSH_CONST:
        /* H1-B: dynamic offset (per-draw slice offset passed to SetBindGroup, NOT part of the cache
         * key). The old NOTE (every draw read the FIRST offset) was caused by baking/keying; every
         * SetBindGroup site must pass BindDynOffsets. WGPU_PC_DYN_OFF=1 restores baked offsets. */
        e.buffer.type = WGPUBufferBindingType_Uniform;
        e.buffer.hasDynamicOffset = wgpu_pc_dyn_enabled();
        break;
      case WgslResourceBinding::SSBO:
        e.buffer.type = b.buffer_type;
        break;
      case WgslResourceBinding::TEXTURE: {
        e.texture.sampleType = b.tex_sample;
        e.texture.viewDimension = b.view_dim;
        e.texture.multisampled = false;
        /* Depth textures sample as unfilterable-float: their WGSL type is
         * texture_2d<f32> (Tint), but a Float (filterable) layout entry rejects
         * the depth-only view at bind-group creation. Resolve the currently
         * bound texture (pipelines are created at first draw, textures already
         * bound) and downgrade the sample type for depth formats. */
        if (iface != nullptr && e.texture.sampleType == WGPUTextureSampleType_Float) {
          const ShaderInput *in = iface->uniform_get(StringRefNull(b.res_name.c_str()));
          int slot = in ? in->binding : -1;
          WebGPUTexture *t = (slot >= 0 && slot < WEBGPU_MAX_TEX) ? bound_tex_[slot] : nullptr;
          if (t) {
            switch (t->wgpu_format()) {
              case WGPUTextureFormat_Depth16Unorm:
              case WGPUTextureFormat_Depth24Plus:
              case WGPUTextureFormat_Depth24PlusStencil8:
              case WGPUTextureFormat_Depth32Float:
              case WGPUTextureFormat_Depth32FloatStencil8:
                e.texture.sampleType = WGPUTextureSampleType_UnfilterableFloat;
                break;
              default:
                break;
            }
          }
        }
        break;
      }
      case WgslResourceBinding::SAMPLER:
        e.sampler.type = b.sampler_type;
        /* Samplers paired with depth textures (bound as unfilterable-float)
         * must be non-filtering; the bind group binds nearest_sampler() then. */
        if (iface != nullptr && b.binding >= 128 &&
            e.sampler.type == WGPUSamplerBindingType_Filtering)
        {
          WebGPUTexture *paired = bound_texture_for_binding(iface, bindings, b.binding - 128);
          if (paired && paired->is_depth_format()) {
            e.sampler.type = WGPUSamplerBindingType_NonFiltering;
          }
        }
        break;
      case WgslResourceBinding::STORAGE_TEXTURE:
        e.storageTexture.access = b.storage_access;
        e.storageTexture.format = b.storage_format;
        e.storageTexture.viewDimension = b.view_dim;
        break;
    }
    entries.push_back(e);
  }
  WGPUBindGroupLayoutDescriptor desc = {};
  desc.entryCount = entries.size();
  desc.entries = entries.empty() ? nullptr : entries.data();
  return wgpuDeviceCreateBindGroupLayout(device_, &desc);
}

WGPUPipelineLayout WebGPUContext::make_pipeline_layout(WGPUBindGroupLayout bgl)
{
  if (device_ == nullptr) {
    return nullptr;
  }
  WGPUPipelineLayoutDescriptor desc = {};
  desc.bindGroupLayoutCount = bgl ? 1 : 0;
  desc.bindGroupLayouts = bgl ? &bgl : nullptr;
  return wgpuDeviceCreatePipelineLayout(device_, &desc);
}

WebGPUTexture *WebGPUContext::bound_storage_image(WebGPUShader *shader, const char *name)
{
  if (shader == nullptr || shader->interface == nullptr || name == nullptr) {
    return nullptr;
  }
  const ShaderInput *in = shader->interface->uniform_get(StringRefNull(name));
  int slot = in ? in->binding : -1;
  return (slot >= 0 && slot < WEBGPU_MAX_IMAGE) ? bound_image_[slot] : nullptr;
}

WGPUSampler WebGPUContext::sampler_for_binding(const WgslResourceBinding &b)
{
  if (b.slot < 0) {
    return default_sampler();
  }
  const WebGPUTexture *paired = bound_tex_[b.slot];
  if (paired && paired->is_depth_format()) {
    return nearest_sampler();
  }
  /* Honor the GPUSamplerState captured at bind time for the paired
   * texture slot (Closest interpolation, no-mip clamping, extend
   * modes). One hardcoded linear+mip sampler made byte image textures
   * sample low mips during magnification (tex_srgb_file purple mush /
   * mr_elephant muddy-dark albedo). */
  return sampler_for_state(bound_tex_state_get(b.slot));
}

WebGPUSamplerVariant *WebGPUContext::sampler_variant(WebGPUShader *shader)
{
  shader->ensure_translated();
  if (!shader->needs_sampler_variant()) {
    return nullptr;
  }
  return shader->sampler_variant([&](const WgslResourceBinding &b) {
    return uint64_t(uintptr_t(sampler_for_binding(b))) << 8 | uint64_t(b.sampler_type);
  });
}

uint32_t WebGPUContext::bound_depth_textures(const std::vector<WgslResourceBinding> &bindings) const
{
  uint32_t mask = 0, bit = 1;
  for (const WgslResourceBinding &b : bindings) {
    if (b.kind == WgslResourceBinding::TEXTURE) {
      if (b.slot >= 0 && bound_tex_[b.slot] && bound_tex_[b.slot]->is_depth_format()) {
        mask |= bit;
      }
      bit <<= 1;
    }
  }
  return mask;
}

WGPUBindGroup WebGPUContext::build_bind_group(WebGPUShader *shader,
                                              const std::vector<WgslResourceBinding> &bindings,
                                              WGPURenderPipeline render_pipe,
                                              WGPUComputePipeline compute_pipe,
                                              BindDynOffsets *r_dyn)
{
  if (r_dyn) {
    r_dyn->n = 0;
  }
  if (device_ == nullptr || shader == nullptr || shader->interface == nullptr) {
    return nullptr;
  }
  std::vector<WGPUBindGroupEntry> &entries = bg_entries_; /* Member: no allocation per draw. */
  entries.clear();
  group_snapshots_.clear();
  /* snapshot_for_sampling() returns a reference: the bind group (and the cache, via AddRef below) keep their own, so drop
   * ours on every exit path. */
  struct OwnedViews {
    std::vector<WGPUTextureView> v;
    ~OwnedViews()
    {
      for (WGPUTextureView x : v) {
        wgpuTextureViewRelease(x);
      }
    }
  } owned_views;
  bool incomplete = false;
  extern int g_stat_bindgroups;
  g_stat_bindgroups++;

  /* Snapshot / dummy substitutes. */
  std::vector<bool> &view_replaced = bg_view_replaced_;
  view_replaced.assign(bindings.size(), false);
  const auto dummy_warn = [](WebGPUShader *shader, const WgslResourceBinding &b) {
    static int s_warn = 0;
    if (s_warn++ < 20) {
      fprintf(stderr, "WGPU_BG dummy '%s' @%u kind=%d res='%s'\n", shader->name_get().c_str(), b.binding, int(b.kind), b.res_name.c_str());
    }
  };

  for (const WgslResourceBinding &b : bindings) {
    WGPUBindGroupEntry e = {};
    e.binding = b.binding;
    switch (b.kind) {
      case WgslResourceBinding::PUSH_CONST: {
        WGPUBuffer buf = nullptr;
        uint64_t off = 0, size = 0;
        if (shader->push_const_slice(buf, off, size)) {
          e.buffer = buf;
          if (wgpu_pc_dyn_enabled()) {
            /* Dynamic offset: the cached group is offset-independent (H1-B). */
            e.offset = 0;
            if (r_dyn && r_dyn->n < 4) {
              r_dyn->v[r_dyn->n++] = uint32_t(off);
            }
          }
          else {
            e.offset = off;
          }
          e.size = size;
        }
        break;
      }
      case WgslResourceBinding::UBO: {
        e.buffer = (b.slot >= 0) ? bound_ubo_[b.slot] : nullptr;
        e.size = WGPU_WHOLE_SIZE;
        if (e.buffer == nullptr) {
          /* Nothing bound: GL reads zeros (planar probes of a World with a Shader to RGB node). */
          e.buffer = dummy_uniform_buffer();
          dummy_warn(shader, b);
        }
        break;
      }
      case WgslResourceBinding::SSBO: {
        if (b.texel_buffer) {
          const int tslot = b.slot;
          const bool ok = tslot >= 0 && bound_texbuf_[tslot] != nullptr &&
                          (b.texel_bytes == 0 ? bound_texbuf_size_[tslot] != 0 : bound_texbuf_bytes_[tslot] == b.texel_bytes);
          if (!ok && tslot >= 0 && bound_texbuf_[tslot] != nullptr) {
            static int s_warn = 0;
            if (s_warn++ < 8) {
              fprintf(stderr,
                      "WGPU_TEXBUF element size mismatch '%s': buffer %d B, shader expects %d B\n",
                      b.res_name.c_str(),
                      int(bound_texbuf_bytes_[tslot]),
                      int(b.texel_bytes));
            }
          }
          e.buffer = ok ? bound_texbuf_[tslot] : nullptr;
          e.size = (ok && b.texel_bytes == 0) ? bound_texbuf_size_[tslot] : WGPU_WHOLE_SIZE;
          break;
        }
        if (b.rw_image) {
          e.buffer = (b.slot >= 0 && bound_image_[b.slot]) ? rw_image_buffer(bound_image_[b.slot], bindings, b.binding - 400) : nullptr;
          e.size = e.buffer ? wgpuBufferGetSize(e.buffer) : 0;
          break;
        }
        e.buffer = (b.slot >= 0) ? bound_ssbo_[b.slot] : nullptr;
        e.size = WGPU_WHOLE_SIZE;
        break;
      }
      case WgslResourceBinding::TEXTURE: {
        WebGPUTexture *t = (b.slot >= 0) ? bound_tex_[b.slot] : nullptr;
        /* Depth-stencil textures must be bound through a single-aspect view. */
        e.textureView = (t && !wgpu_sample_type_mismatch(*t, b)) ? t->wgpu_sample_view() : nullptr;
        if (e.textureView == nullptr) {
          e.textureView = dummy_sample_view(b.tex_sample, b.view_dim);
          view_replaced[entries.size()] = true;
          dummy_warn(shader, b);
        }
        break;
      }
      case WgslResourceBinding::STORAGE_TEXTURE: {
        WebGPUTexture *t = (b.slot >= 0) ? bound_image_[b.slot] : nullptr;
        /* Storage bindings require a single-mip view. */
        e.textureView = t ? t->wgpu_storage_view() : nullptr;
        /* Blender sometimes binds a dummy of a DIFFERENT format than the shader
         * declares (GL reinterprets; WebGPU rejects and the whole draw would be
         * dropped). Substitute a throwaway dummy of the declared format. */
        if (t != nullptr && t->wgpu_format() != b.storage_format) {
          e.textureView = dummy_storage_view(b.storage_format, b.view_dim, b.binding);
        }
        break;
      }
      case WgslResourceBinding::SAMPLER: {
        /* The sampler at binding N+128 pairs with the texture at binding N
         * (deterministic Tint sampler mapping, see glsl_to_wgsl). Depth textures
         * bind as unfilterable-float, which WebGPU forbids pairing with a
         * filtering sampler — use the nearest sampler for those. */
        e.sampler = sampler_for_binding(b);
        break;
      }
    }
    /* A binding the layout requires but we cannot resolve makes the whole bind
     * group invalid; skip building it (that draw is then skipped). */
    const bool resolved = e.buffer || e.textureView || e.sampler;
    if (!resolved) {
      incomplete = true;
      static int s_unresolved_logged = 0;
      if (s_unresolved_logged < 40) {
        s_unresolved_logged++;
        fprintf(stderr,
                "WGPU_BG unresolved '%s' @%u kind=%d res='%s'\n",
                shader->name_get().c_str(),
                b.binding,
                int(b.kind),
                b.res_name.c_str());
        fflush(stderr);
      }
    }
    entries.push_back(e);
  }

  if (incomplete) {
    return nullptr;
  }

  int storage_tex_len = 0;
  for (const WgslResourceBinding &b : bindings) {
    storage_tex_len += (b.kind == WgslResourceBinding::STORAGE_TEXTURE);
  }
  /* Sampled-texture vs storage-texture aliasing on the SAME texture within one
   * bind group is invalid in WebGPU (per-subresource usage scopes) — sample a
   * snapshot copy instead (GL semantics: reads see pre-pass contents). */
  for (size_t i = 0; storage_tex_len > 0 && i < bindings.size(); i++) {
    if (bindings[i].kind != WgslResourceBinding::TEXTURE || entries[i].textureView == nullptr) {
      continue;
    }
    WebGPUTexture *tex_i = (bindings[i].slot >= 0) ? bound_tex_[bindings[i].slot] : nullptr;
    if (tex_i == nullptr) {
      continue;
    }
    for (size_t j = 0; j < bindings.size(); j++) {
      if (bindings[j].kind != WgslResourceBinding::STORAGE_TEXTURE ||
          entries[j].textureView == nullptr)
      {
        continue;
      }
      WebGPUTexture *tex_j = (bindings[j].slot >= 0) ? bound_image_[bindings[j].slot] : nullptr;
      if (tex_j == nullptr || tex_j->wgpu_texture() != tex_i->wgpu_texture()) {
        continue;
      }
      WGPUTextureView snap = snapshot_for_sampling(tex_i);
      if (snap) {
        static int s_snap_logged = 0;
        if (s_snap_logged < 8) {
          s_snap_logged++;
          fprintf(stderr, "WGPU_BG snapshot '%s' sampled '%s' aliases storage '%s'\n",
                  shader->name_get().c_str(), bindings[i].res_name.c_str(),
                  bindings[j].res_name.c_str());
          fflush(stderr);
        }
        entries[i].textureView = snap;
        view_replaced[i] = true;
        owned_views.v.push_back(snap);
      }
      break;
    }
  }

  /* Storage-texture vs storage-texture aliasing: the same texture bound to two image slots of one
   * pass where one of them is writable is a validation error in WebGPU (and poisons the whole
   * command buffer). EEVEE 5.3 binds one dummy texture to several unused image slots. Give the
   * later binding a throwaway dummy of its declared format. */
  for (size_t i = 0; storage_tex_len > 1 && i < bindings.size(); i++) {
    if (bindings[i].kind != WgslResourceBinding::STORAGE_TEXTURE || entries[i].textureView == nullptr) {
      continue;
    }
    WebGPUTexture *tex_i = (bindings[i].slot >= 0) ? bound_image_[bindings[i].slot] : nullptr;
    if (tex_i == nullptr) {
      continue;
    }
    for (size_t j = i + 1; j < bindings.size(); j++) {
      if (bindings[j].kind != WgslResourceBinding::STORAGE_TEXTURE || entries[j].textureView == nullptr ||
          (!bindings[i].writable && bindings[i].storage_access == WGPUStorageTextureAccess_ReadOnly &&
           bindings[j].storage_access == WGPUStorageTextureAccess_ReadOnly))
      {
        continue;
      }
      WebGPUTexture *tex_j = (bindings[j].slot >= 0) ? bound_image_[bindings[j].slot] : nullptr;
      /* Different mip levels (or layers) of one texture are distinct subresources: not aliasing. */
      if (tex_j == nullptr || tex_j->wgpu_texture() != tex_i->wgpu_texture() ||
          tex_j->view_mip() != tex_i->view_mip() ||
          (tex_i->is_view() && tex_j->is_view() && tex_i->view_layer() != tex_j->view_layer()))
      {
        continue;
      }
      static int s_alias_logged = 0;
      if (s_alias_logged < 8) {
        s_alias_logged++;
        fprintf(stderr, "WGPU_BG storage alias '%s': '%s' and '%s' share a texture, 2nd -> dummy (mips not distinguished, TODO lookdev)\n",
                shader->name_get().c_str(), bindings[i].res_name.c_str(), bindings[j].res_name.c_str());
        fflush(stderr);
      }
      entries[j].textureView = dummy_storage_view(bindings[j].storage_format, bindings[j].view_dim, bindings[j].binding);
      view_replaced[j] = true;
    }
  }

  {
    /* N1b diagnostic: list every storage-texture binding of groups with >= 2 of them. */
    static int s_diag = 0;
    if (storage_tex_len >= 2 && s_diag < 400) {
      s_diag++;
      for (size_t i = 0; i < bindings.size(); i++) {
        if (bindings[i].kind != WgslResourceBinding::STORAGE_TEXTURE) {
          continue;
        }
        const int sl = bindings[i].slot;
        WebGPUTexture *t = (sl >= 0) ? bound_image_[sl] : nullptr;
        fprintf(stderr, "WGPU_STDIAG '%s' @%u '%s' view=%p tex=%p wtex=%p mip=%d layer=%d isview=%d acc=%d\n",
                shader->name_get().c_str(), bindings[i].binding, bindings[i].res_name.c_str(),
                (void *)entries[i].textureView, (void *)t, t ? (void *)t->wgpu_texture() : nullptr,
                t ? t->view_mip() : -1, t ? t->view_layer() : -1, t ? int(t->is_view()) : -1,
                int(bindings[i].storage_access));
      }
      fflush(stderr);
    }
  }

  /* Writable buffer aliasing (same WGPUBuffer at two bindings, either writable)
   * is a WebGPU validation error at dispatch — and one invalid command POISONS
   * the whole command buffer at submit, silently dropping every valid draw
   * recorded alongside it. Skip the offending dispatch/draw instead. */
  for (size_t i = 0; i < entries.size(); i++) {
    for (size_t j = i + 1; j < entries.size(); j++) {
      if (entries[i].buffer == nullptr || entries[i].buffer != entries[j].buffer) {
        continue;
      }
      const bool i_writable = bindings[i].kind == WgslResourceBinding::SSBO &&
                              bindings[i].buffer_type == WGPUBufferBindingType_Storage;
      const bool j_writable = bindings[j].kind == WgslResourceBinding::SSBO &&
                              bindings[j].buffer_type == WGPUBufferBindingType_Storage;
      if (i_writable != j_writable) {
        /* One side read-only: bind a snapshot copy there (GL in-place-update
         * semantics: reads see pre-pass contents). */
        const size_t ro = i_writable ? j : i;
        WGPUBuffer snap = snapshot_buffer(entries[ro].buffer,
                                          wgpuBufferGetSize(entries[ro].buffer));
        if (snap) {
          static int s_alias_logged = 0;
          if (s_alias_logged < 8) {
            s_alias_logged++;
            fprintf(stderr, "WGPU_BG ALIAS-SNAP '%s' readonly '%s' copies aliased buffer\n",
                    shader->name_get().c_str(), bindings[ro].res_name.c_str());
            fflush(stderr);
          }
          entries[ro].buffer = snap;
          continue;
        }
      }
      if (i_writable || j_writable) {
        static int s_alias_logged = 0;
        if (s_alias_logged < 20) {
          s_alias_logged++;
          fprintf(stderr,
                  "WGPU_BG ALIAS-SKIP '%s' @%u('%s') and @%u('%s') -> same buffer %p\n",
                  shader->name_get().c_str(),
                  bindings[i].binding,
                  bindings[i].res_name.c_str(),
                  bindings[j].binding,
                  bindings[j].res_name.c_str(),
                  (void *)entries[i].buffer);
          fflush(stderr);
        }
        return nullptr;
      }
    }
  }

  /* Record this draw's SSBO buffers + writability for the per-pass usage
   * conflict check (after alias/snapshot resolution — snapshots replace the
   * bound buffer). See pass_buffer_usage_. */
  pending_draw_buffers_.clear();
  /* H57: sampled + storage textures (not attachments; not snapshot/dummy substitutes). */
  for (size_t i = 0; i < entries.size(); i++) {
    if (entries[i].textureView == nullptr || view_replaced[i]) {
      continue;
    }
    WebGPUTexture *t = nullptr;
    bool writable = false;
    if (bindings[i].kind == WgslResourceBinding::STORAGE_TEXTURE) {
      t = (bindings[i].slot >= 0) ? bound_image_[bindings[i].slot] : nullptr;
      writable = bindings[i].storage_access != WGPUStorageTextureAccess_ReadOnly;
    }
    else if (bindings[i].kind == WgslResourceBinding::TEXTURE) {
      t = (bindings[i].slot >= 0) ? bound_tex_[bindings[i].slot] : nullptr;
    }
    if (t != nullptr && t->wgpu_texture() != nullptr) {
      pending_draw_buffers_.emplace_back(static_cast<const void *>(t->wgpu_texture()), writable);
    }
  }
  static const bool log_ssbo_use = getenv("WGPU_LOG_SSBOUSE") != nullptr;
  for (size_t i = 0; i < entries.size(); i++) {
    if (entries[i].buffer != nullptr && bindings[i].kind == WgslResourceBinding::SSBO) {
      const bool writable = bindings[i].buffer_type == WGPUBufferBindingType_Storage;
      pending_draw_buffers_.emplace_back(entries[i].buffer, writable);
      if (log_ssbo_use && strstr(shader->name_get().c_str(), "MAV") != nullptr) {
        fprintf(stderr,
                "WGPU_SSBOUSE '%s' buf=%p w=%d res='%s'\n",
                shader->name_get().c_str(),
                (void *)entries[i].buffer,
                int(writable),
                bindings[i].res_name.c_str());
        fflush(stderr);
      }
    }
  }

  /* Cache: CreateBindGroup crosses the JS boundary and the UI rebinds the same
   * few resource sets thousands of times. Key = shader + resolved entries. The
   * cached group's refs keep every contained handle alive, so a matching key
   * can never alias a freed-and-reallocated handle. Keyed on the SHADER (not
   * the layout): GetBindGroupLayout returns a fresh wrapper each call, but WebGPU
   * only requires the bind group's layout to be GROUP-EQUIVALENT to the
   * pipeline's, and all layouts for one shader come from the same bindings. */
  uint64_t key = 1469598103934665603ull;
  auto h64 = [&key](const uint64_t v) {
    key = (key ^ v) * 0x9E3779B97F4A7C15ull;
    key ^= key >> 32;
  };
  h64(shader->uid);
  for (const WGPUBindGroupEntry &e : entries) {
    h64(e.binding);
    h64(uint64_t(uintptr_t(e.buffer)));
    h64(e.offset);
    h64(e.size);
    h64(uint64_t(uintptr_t(e.textureView)));
    h64(uint64_t(uintptr_t(e.sampler)));
  }
  static const bool cache_off = getenv("WGPU_BG_CACHE_OFF") != nullptr;
  auto it = cache_off ? bind_group_cache_.end() : bind_group_cache_.find(key);
  if (it != bind_group_cache_.end()) {
    extern int g_stat_bg_hits;
    g_stat_bg_hits++;
    it->second.used = ++bg_clock_;
    wgpuBindGroupAddRef(it->second.bg); /* Caller owns one ref (it releases). */
    return it->second.bg;
  }

  {
    /* TEMP H1-B diagnosis (ENV.WGPU_BG_WHY=1): why did the cache miss? */
    static const bool why = getenv("WGPU_BG_WHY") != nullptr;
    if (why) {
      static std::unordered_set<uint64_t> seen_full, seen_nooff, seen_nohandle;
      static int c_evicted = 0, c_pc = 0, c_handle = 0, c_new = 0;
      static double last_print = 0.0;
      uint64_t k_off = 1469598103934665603ull, k_h = 1469598103934665603ull;
      auto mix = [](uint64_t &k, const void *p, size_t n) {
        const uint8_t *b = static_cast<const uint8_t *>(p);
        for (size_t i = 0; i < n; i++) {
          k = (k ^ b[i]) * 1099511628211ull;
        }
      };
      const void *shp = shader;
      mix(k_off, &shp, sizeof(shp));
      mix(k_h, &shp, sizeof(shp));
      for (size_t i = 0; i < entries.size(); i++) {
        const WGPUBindGroupEntry &e = entries[i];
        const bool pc = i < bindings.size() && bindings[i].kind == WgslResourceBinding::PUSH_CONST;
        mix(k_off, &e.binding, sizeof(e.binding));
        mix(k_off, &e.buffer, sizeof(e.buffer));
        if (!pc) {
          mix(k_off, &e.offset, sizeof(e.offset));
        }
        mix(k_off, &e.textureView, sizeof(e.textureView));
        mix(k_off, &e.sampler, sizeof(e.sampler));
        mix(k_h, &e.binding, sizeof(e.binding));
        mix(k_h, &e.textureView, sizeof(e.textureView));
        mix(k_h, &e.sampler, sizeof(e.sampler));
      }
      if (seen_full.count(key)) {
        c_evicted++;
      }
      else if (seen_nooff.count(k_off)) {
        c_pc++;
      }
      else if (seen_nohandle.count(k_h)) {
        c_handle++;
        /* Which binding's buffer handle changed vs the last group with the same non-buffer key? */
        static std::unordered_map<uint64_t, std::vector<WGPUBuffer>> last_bufs;
        static std::map<std::string, int> why_hist;
        std::vector<WGPUBuffer> cur;
        for (const WGPUBindGroupEntry &e : entries) {
          cur.push_back(e.buffer);
        }
        auto lb = last_bufs.find(k_h);
        if (lb != last_bufs.end() && lb->second.size() == cur.size()) {
          for (size_t i = 0; i < cur.size(); i++) {
            const bool pc = i < bindings.size() && bindings[i].kind == WgslResourceBinding::PUSH_CONST;
            if (cur[i] != lb->second[i] && i < bindings.size()) {
              why_hist[std::string(pc ? "PC:" : "") + bindings[i].res_name + "@" + shader->name_get()]++;
            }
          }
        }
        last_bufs[k_h] = cur;
        static int n_print = 0;
        if (++n_print % 3000 == 0) {
          for (auto &kv : why_hist) {
            if (kv.second > 50) {
              fprintf(stderr, "WGPU_BGWHY2 %d %s\n", kv.second, kv.first.c_str());
            }
          }
          why_hist.clear();
        }
      }
      else {
        c_new++;
      }
      seen_full.insert(key);
      seen_nooff.insert(k_off);
      seen_nohandle.insert(k_h);
      const double now = emscripten_get_now();
      if (now - last_print > 2000.0) {
        last_print = now;
        fprintf(stderr, "WGPU_BGWHY evicted=%d pc_offset=%d handle=%d new=%d\n", c_evicted, c_pc, c_handle, c_new);
        c_evicted = c_pc = c_handle = c_new = 0;
      }
    }
  }
  WGPUBindGroupLayout bgl = render_pipe ? wgpuRenderPipelineGetBindGroupLayout(render_pipe, 0) :
                                          wgpuComputePipelineGetBindGroupLayout(compute_pipe, 0);
  WGPUBindGroupDescriptor desc = {};
  desc.layout = bgl;
  desc.entryCount = entries.size();
  desc.entries = entries.empty() ? nullptr : entries.data();
  WGPUBindGroup bg = wgpuDeviceCreateBindGroup(device_, &desc);
  wgpuBindGroupLayoutRelease(bgl);
  if (bg && !cache_off) {
    if (bind_group_cache_.size() >= 2048) {
      /* Evict the older half (LRU): clearing everything made hot groups rebuild in one burst and
       * released ~2048 groups for GC at once (WebKit keeps destroyed memory until then). */
      std::vector<uint64_t> stamps;
      stamps.reserve(bind_group_cache_.size());
      for (auto &kv : bind_group_cache_) {
        stamps.push_back(kv.second.used);
      }
      std::nth_element(stamps.begin(), stamps.begin() + stamps.size() / 2, stamps.end());
      const uint64_t cut = stamps[stamps.size() / 2];
      for (auto itc = bind_group_cache_.begin(); itc != bind_group_cache_.end();) {
        if (itc->second.used < cut) {
          cached_bind_group_release(itc->second);
          itc = bind_group_cache_.erase(itc);
        }
        else {
          ++itc;
        }
      }
    }
    /* Pin every resource handle (see the header comment: a recycled handle ID
     * would make a DIFFERENT future resource hash onto this cached group). */
    for (const WGPUBindGroupEntry &e : entries) {
      if (e.buffer) {
        wgpuBufferAddRef(e.buffer);
      }
      if (e.textureView) {
        wgpuTextureViewAddRef(e.textureView);
      }
      if (e.sampler) {
        wgpuSamplerAddRef(e.sampler);
      }
    }
    wgpuBindGroupAddRef(bg);
    bind_group_cache_[key] = {bg, entries, ++bg_clock_};
  }
  return bg;
}

/* Decode one texel of `fmt` into out[4] (rgb default 0, a default 1). Covers the
 * formats Blender actually reads back (8-bit unorm, 16/32-bit float). */
static void webgpu_decode_texel(const uint8_t *p, WGPUTextureFormat fmt, float out[4])
{
  auto half = [](uint16_t h) -> float {
    const uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 0x1fu, f = h & 0x3ffu;
    float v;
    if (e == 0) { v = std::ldexp(float(f), -24); }
    else if (e == 31) { v = f ? NAN : INFINITY; }
    else { v = std::ldexp(float(f | 0x400u), int(e) - 25); }
    return s ? -v : v;
  };
  out[0] = 0.0f; out[1] = 0.0f; out[2] = 0.0f; out[3] = 1.0f;
  const float *f32 = reinterpret_cast<const float *>(p);
  const uint16_t *u16 = reinterpret_cast<const uint16_t *>(p);
  switch (fmt) {
    case WGPUTextureFormat_RGBA8Unorm:
    case WGPUTextureFormat_RGBA8UnormSrgb:
      for (int i = 0; i < 4; i++) { out[i] = p[i] / 255.0f; } break;
    case WGPUTextureFormat_R8Unorm: out[0] = p[0] / 255.0f; break;
    case WGPUTextureFormat_RG8Unorm: out[0] = p[0] / 255.0f; out[1] = p[1] / 255.0f; break;
    case WGPUTextureFormat_R16Float: out[0] = half(u16[0]); break;
    case WGPUTextureFormat_RG16Float: out[0] = half(u16[0]); out[1] = half(u16[1]); break;
    case WGPUTextureFormat_RGBA16Float:
      for (int i = 0; i < 4; i++) { out[i] = half(u16[i]); } break;
    case WGPUTextureFormat_R32Float: out[0] = f32[0]; break;
    case WGPUTextureFormat_RG32Float: out[0] = f32[0]; out[1] = f32[1]; break;
    case WGPUTextureFormat_RGBA32Float:
      for (int i = 0; i < 4; i++) { out[i] = f32[i]; } break;
    default:
      /* Best-effort: treat as RGBA8. */
      for (int i = 0; i < 4; i++) { out[i] = p[i] / 255.0f; } break;
  }
}

/* Block until `buf` is mapped for reading, then copy `size` bytes out. Needs
 * -sJSPI: wgpuInstanceWaitAny suspends the (pure-wasm) stack until the map
 * callback fires. Returns false on map failure or when suspension is not
 * possible (the wait would then abort — guarded by the caller's context). */
bool WebGPUContext::map_read_sync(WGPUBuffer buf, size_t size, void *dst)
{
  if (buf == nullptr || dst == nullptr) {
    return false;
  }
  /* No JSPI/Asyncify (iPad Safari, this build): the blocking wait fails with WaitStatus Error on every call, so after the
   * first such failure (and no success so far) stop issuing mapAsync at all — each one leaked its buffer (D6). */
  static bool s_ever_ok = false, s_dead = false;
  if (s_dead) {
    return false;
  }
  /* D6: with WaitAnyOnly a FAILED wait (ws=3, no JSPI on Safari/Chrome here) left the map event unprocessed forever -> the buffer
   * reference held by the event was never dropped (~10 leaked JS wrappers/s). AllowProcessEvents + heap state lets
   * wgpuInstanceProcessEvents() (once per frame, wgpu_flush_buffer_frees) finish the event later. */
  struct MapState {
    WGPUMapAsyncStatus status = WGPUMapAsyncStatus_Error;
    bool done = false;
    bool abandoned = false;
  };
  MapState *st = new MapState();
  WGPUBufferMapCallbackInfo cb = {};
  cb.mode = WGPUCallbackMode_AllowProcessEvents;
  cb.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void *ud1, void *) {
    MapState *m = static_cast<MapState *>(ud1);
    m->status = status;
    m->done = true;
    if (m->abandoned) {
      delete m;
    }
  };
  cb.userdata1 = st;
  WGPUFuture fut = wgpuBufferMapAsync(buf, WGPUMapMode_Read, 0, size, cb);
  WGPUFutureWaitInfo wi = {fut, false};
  wgpu_hb_phase(WGPU_PH_MAP_READ);
  const WGPUWaitStatus ws = wgpuInstanceWaitAny(webgpu_instance(), 1, &wi, UINT64_MAX);
  wgpu_hb_back();
  if (ws != WGPUWaitStatus_Success || st->status != WGPUMapAsyncStatus_Success) {
    static int s_logged = 0;
    if (s_logged < 8) {
      s_logged++;
      fprintf(stderr, "WGPU_MAP sync map failed ws=%d st=%d\n", int(ws), int(st->status));
      fflush(stderr);
    }
    if (st->done) {
      delete st;
    }
    else {
      st->abandoned = true; /* the callback (from ProcessEvents) deletes it */
    }
    if (ws == WGPUWaitStatus_Error && !s_ever_ok) {
      s_dead = true;
      fprintf(stderr, "WGPU_MAP sync readback unsupported (no JSPI) -> disabled, callers use host fallback\n");
      fflush(stderr);
    }
    return false;
  }
  delete st;
  if (!s_ever_ok) {
    s_ever_ok = true;
    fprintf(stderr, "WGPU_MAP sync readback works (first success)\n");
    fflush(stderr);
  }
  const void *p = wgpuBufferGetConstMappedRange(buf, 0, size);
  if (p == nullptr) {
    wgpuBufferUnmap(buf);
    return false;
  }
  std::memcpy(dst, p, size);
  wgpuBufferUnmap(buf);
  return true;
}

/* Synchronous small readback (select-id samples, depth picks): copy the region
 * into a scratch buffer, block on the map (JSPI), convert into r_data. */
bool WebGPUContext::read_small_sync(WGPUTexture tex,
                                    WGPUTextureFormat fmt,
                                    int x,
                                    int y,
                                    int w,
                                    int h,
                                    eGPUDataFormat dst_format,
                                    int channels,
                                    void *r_data,
                                    int layer,
                                    int mip)
{
  if (r_data == nullptr || device_ == nullptr) {
    return false;
  }
  /* Supported conversions (texel -> caller format). */
  bool is_depth = false;
  uint32_t bpp = 0;
  switch (fmt) {
    case WGPUTextureFormat_R32Uint:
    case WGPUTextureFormat_R32Sint:
      if (channels != 1 || !(dst_format == GPU_DATA_UINT || dst_format == GPU_DATA_INT)) {
        return false;
      }
      bpp = 4;
      break;
    case WGPUTextureFormat_R32Float:
      if (channels != 1 || dst_format != GPU_DATA_FLOAT) {
        return false;
      }
      bpp = 4;
      break;
    case WGPUTextureFormat_Depth32Float:
    case WGPUTextureFormat_Depth32FloatStencil8:
      /* DepthOnly aspect copies out tightly-packed float32. */
      if (channels != 1 || dst_format != GPU_DATA_FLOAT) {
        return false;
      }
      is_depth = true;
      bpp = 4;
      break;
    case WGPUTextureFormat_R8Unorm:
      if (channels != 1 || dst_format != GPU_DATA_UBYTE) {
        return false;
      }
      bpp = 1;
      break;
    default:
      return false;
  }

  /* All recorded work must land before the copy (and the copy needs top-level
   * encoder access). */
  submit();
  const uint32_t bpr = align256(uint32_t(w) * bpp);
  const size_t need = size_t(bpr) * size_t(h);
  WGPUBufferDescriptor bd = {};
  bd.label = {"read_small_sync", WGPU_STRLEN};
  bd.size = need;
  bd.usage = WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead;
  WGPUBuffer scratch = wgpuDeviceCreateBuffer(device_, &bd);
  if (scratch == nullptr) {
    return false;
  }
  WGPUCommandEncoder enc = ensure_encoder();
  if (enc == nullptr) {
    wgpu_buffer_free(scratch);
    return false;
  }
  WGPUTexelCopyTextureInfo src = {};
  src.texture = tex;
  src.aspect = is_depth ? WGPUTextureAspect_DepthOnly : WGPUTextureAspect_All;
  src.mipLevel = uint32_t(std::max(mip, 0));
  src.origin = {uint32_t(x), uint32_t(y), uint32_t(std::max(layer, 0))};
  WGPUTexelCopyBufferInfo dst = {};
  dst.buffer = scratch;
  dst.layout.bytesPerRow = bpr;
  dst.layout.rowsPerImage = uint32_t(h);
  WGPUExtent3D ext = {uint32_t(w), uint32_t(h), 1};
  wgpuCommandEncoderCopyTextureToBuffer(enc, &src, &dst, &ext);
  flush_encoder();

  std::vector<uint8_t> raw(need);
  const bool ok = map_read_sync(scratch, need, raw.data());
  wgpu_buffer_free(scratch);
  if (!ok) {
    return false;
  }
  /* De-stride rows into the tightly packed caller buffer. Both sides use the
   * GL bottom-up row convention (the y passed in is already a storage row). */
  uint8_t *out = static_cast<uint8_t *>(r_data);
  for (int row = 0; row < h; row++) {
    std::memcpy(out + size_t(row) * w * bpp, raw.data() + size_t(row) * bpr, size_t(w) * bpp);
  }
  return true;
}

/* Readback scope for callers that need pixels NOW (web: no sync buffer map without JSPI), e.g.
 * View ▸ Viewport Render Image and .blend thumbnails (ED_view3d_draw_offscreen_imbuf). Inside the
 * scope read_color_sync reads through a canvas instead: copy the region into a temp texture, a
 * fragment shader writes the raw float32 bits of every texel as RGB bytes (alpha 1, 6 canvas rows
 * per texel row) into an rgba8unorm WebGPU OffscreenCanvas, and a 2D canvas reads them back with
 * getImageData in the same task (same trick as the eyedropper/screenshot read in wm_draw.cc,
 * but lossless for float targets). Outside the scope the F12 async film capture is unchanged. */
static int g_canvas_read_scope = 0;

void wgpu_canvas_read_scope(int delta)
{
  g_canvas_read_scope = std::max(0, g_canvas_read_scope + delta);
}

/* Shared encoder: texture view (w x h, float or uint) → raw texel bytes (B = 16 float RGBA32 or 4 uint
 * R32 per texel; uint = for a later storage-buffer read, see out/h71_canvas_bake_try.patch) through rgba8unorm canvases. Each canvas pixel carries 3 bytes (alpha 255), K canvas
 * rows per texel row (K = 6 float, 2 uint). */
EM_JS(void, wgpu_canvas_read_init_js, (), {
  if (Module.__wgpuCanvasEncode) {
    return;
  }
  Module.__wgpuCanvasEncode = function(dev, view, w, h, uint) {
    var R = Module.__wgpuCanvasRead;
    if (!R || R.dev !== dev) {
      R = Module.__wgpuCanvasRead = {dev : dev};
      for (var u = 0; u < 2; u++) {
        var K = u ? 2 : 6, B = u ? 4 : 16;
        var code = 'struct P { row0 : u32, a : u32, b : u32, c : u32 };' +
                   '@group(0) @binding(0) var t : texture_2d<' + (u ? 'u32' : 'f32') + '>;' +
                   '@group(0) @binding(1) var<uniform> p : P;' +
                   '@vertex fn vs(@builtin(vertex_index) i : u32) -> @builtin(position) vec4f {' +
                   '  let q = vec2f(f32((i << 1u) & 2u), f32(i & 2u)); return vec4f(q * 2.0 - 1.0, 0.0, 1.0); }' +
                   '@fragment fn fs(@builtin(position) pos : vec4f) -> @location(0) vec4f {' +
                   '  let cx = u32(pos.x); let cy = u32(pos.y); let k = cy % ' + K + 'u;' +
                   '  let v = bitcast<vec4u>(textureLoad(t, vec2u(cx, p.row0 + cy / ' + K + 'u), 0));' +
                   '  var b = array<u32, ' + (3 * K) + '>();' +
                   '  for (var c = 0u; c < ' + (B / 4) + 'u; c++) { for (var j = 0u; j < 4u; j++) { b[c * 4u + j] = (v[c] >> (8u * j)) & 255u; } }' +
                   '  return vec4f(f32(b[3u * k]), f32(b[3u * k + 1u]), f32(b[3u * k + 2u]), 255.0) / 255.0; }';
        var mod = dev.createShaderModule({code : code});
        var bgl = dev.createBindGroupLayout({entries : [
          {binding : 0, visibility : GPUShaderStage.FRAGMENT, texture : {sampleType : u ? 'uint' : 'unfilterable-float'}},
          {binding : 1, visibility : GPUShaderStage.FRAGMENT, buffer : {type : 'uniform'}}
        ]});
        R[u] = {bgl : bgl, pipe : dev.createRenderPipeline({
          layout : dev.createPipelineLayout({bindGroupLayouts : [bgl]}),
          vertex : {module : mod, entryPoint : 'vs'},
          fragment : {module : mod, entryPoint : 'fs', targets : [{format : 'rgba8unorm'}]},
          primitive : {topology : 'triangle-list'}
        })};
      }
    }
    if (R.ok === undefined) {
      /* Self-test once: a browser may colour-manage/premultiply the canvas copy (bytes would
       * change silently). 16 rgba32float texels holding every byte value 0..255 must come back
       * exactly, else canvas reads stay off (callers fall back to the old path). */
      R.ok = false;
      var pat = new Uint8Array(256);
      for (var q = 0; q < 256; q++) {
        pat[q] = (q * 167 + 13) & 255;
      }
      var tt = dev.createTexture({size : [16, 1], format : 'rgba32float', label : 'canvas_read_selftest',
                                  usage : GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST});
      dev.queue.writeTexture({texture : tt}, pat, {bytesPerRow : 256}, [16, 1, 1]);
      var got = Module.__wgpuCanvasEncodeRaw(dev, R, tt.createView(), 16, 1, false);
      tt.destroy();
      var same = got.length == 256;
      for (var q = 0; same && q < 256; q++) {
        same = got[q] == pat[q];
      }
      R.ok = same;
      console.log('WGPU_CANVAS_READ selftest ' + (same ? 'ok' : 'FAILED -> canvas readback off'));
    }
    if (!R.ok) {
      throw 'canvas readback disabled (selftest failed)';
    }
    return Module.__wgpuCanvasEncodeRaw(dev, R, view, w, h, uint);
  };
  Module.__wgpuCanvasEncodeRaw = function(dev, R, view, w, h, uint) {
    var P = R[uint ? 1 : 0], K = uint ? 2 : 6, B = uint ? 4 : 16;
    var maxDim = Math.min(dev.limits.maxTextureDimension2D, 1024); /* canvas strips <= 1024 rows (iPad RAM) */
    var rowsPer = Math.max(1, Math.min(h, Math.floor(maxDim / K)));
    var bytes = new Uint8Array(B * w * h);
    var ubuf = dev.createBuffer({size : 16, usage : GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST});
    try {
      for (var r0 = 0; r0 < h; r0 += rowsPer) {
        var n = Math.min(rowsPer, h - r0), ch = n * K;
        dev.queue.writeBuffer(ubuf, 0, new Uint32Array([r0, 0, 0, 0]));
        var cv = new OffscreenCanvas(w, ch);
        var cx = cv.getContext('webgpu');
        cx.configure({device : dev, format : 'rgba8unorm', alphaMode : 'opaque',
                      usage : GPUTextureUsage.RENDER_ATTACHMENT});
        var e2 = dev.createCommandEncoder();
        var pass = e2.beginRenderPass({colorAttachments : [{view : cx.getCurrentTexture().createView(),
                                                           loadOp : 'clear', storeOp : 'store',
                                                           clearValue : [0, 0, 0, 1]}]});
        pass.setPipeline(P.pipe);
        pass.setBindGroup(0, dev.createBindGroup({layout : P.bgl, entries : [
          {binding : 0, resource : view}, {binding : 1, resource : {buffer : ubuf}}
        ]}));
        pass.draw(3);
        pass.end();
        dev.queue.submit([e2.finish()]);
        var s2 = new OffscreenCanvas(w, ch);
        var g = s2.getContext('2d', {willReadFrequently : true});
        g.drawImage(cv, 0, 0);
        var d = g.getImageData(0, 0, w, ch).data;
        if (d[3] != 255 || d[d.length - 1] != 255) {
          throw 'canvas read gave no pixels (alpha ' + d[3] + ')';
        }
        for (var cy = 0; cy < ch; cy++) {
          var k = cy % K, base = ((r0 + ((cy / K) | 0)) * w) * B + 3 * k, src4 = cy * w * 4;
          var cnt = Math.min(3, B - 3 * k);
          for (var i = 0; i < w; i++) {
            var o = base + i * B, s4 = src4 + i * 4;
            for (var c = 0; c < cnt; c++) {
              bytes[o + c] = d[s4 + c];
            }
          }
        }
      }
    }
    finally {
      ubuf.destroy();
    }
    return bytes;
  };
});

/* RGBA float32 of the region into `outp` (w*h*4, rows bottom-up like the GL read). */
EM_JS(int, wgpu_canvas_read_js, (int devp, int texp, int x, int y, int w, int h, int layer, int mip, float *outp), {
  try {
    var dev = WebGPU.getJsObject(devp), src = WebGPU.getJsObject(texp);
    var fmt = String(src.format).replace('-srgb', '');
    if (!/^(r8unorm|rg8unorm|rgba8unorm|bgra8unorm|rgb10a2unorm|rg11b10ufloat|(r|rg|rgba)(16|32)float)$/.test(fmt)) {
      return 0;
    }
    var tmp = dev.createTexture({size : [w, h], format : fmt, label : 'canvas_read_tmp',
                                 usage : GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST});
    try {
      var enc = dev.createCommandEncoder();
      enc.copyTextureToTexture({texture : src, mipLevel : mip, origin : [x, y, layer]}, {texture : tmp}, [w, h, 1]);
      dev.queue.submit([enc.finish()]);
      var bytes = Module.__wgpuCanvasEncode(dev, tmp.createView(), w, h, false);
    }
    finally {
      tmp.destroy();
    }
    (HEAPF32.buffer === wasmMemory.buffer ? HEAPF32 : new Float32Array(wasmMemory.buffer)).set(new Float32Array(bytes.buffer), outp >> 2);
    return 1;
  }
  catch (e) {
    console.error('WGPU_CANVAS_READ failed ' + e);
    return 0;
  }
});

/* First `size` bytes of a GPU buffer (needs COPY_SRC, the buffer is padded to 4 bytes). */
EM_JS(int, wgpu_canvas_read_buffer_js, (int devp, int bufp, double size, void *outp), {
  try {
    var dev = WebGPU.getJsObject(devp), buf = WebGPU.getJsObject(bufp);
    /* Parts of at most 1024 rows of 1024 words. */
    for (var done = 0; done < size;) {
      var n = Math.min((size - done + 3) >> 2, 1024 * 1024), W = Math.min(n, 1024), full = Math.floor(n / W), rem = n % W, H = full + (rem ? 1 : 0);
      var tmp = dev.createTexture({size : [W, H], format : 'r32uint', label : 'canvas_read_buf',
                                   usage : GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST});
      try {
        var enc = dev.createCommandEncoder();
        if (full > 1) {
          enc.copyBufferToTexture({buffer : buf, offset : done, bytesPerRow : W * 4, rowsPerImage : full}, {texture : tmp}, [W, full, 1]);
        }
        else {
          enc.copyBufferToTexture({buffer : buf, offset : done}, {texture : tmp}, [W, 1, 1]);
        }
        if (rem) {
          enc.copyBufferToTexture({buffer : buf, offset : done + full * W * 4}, {texture : tmp, origin : [0, full, 0]}, [rem, 1, 1]);
        }
        dev.queue.submit([enc.finish()]);
        var bytes = Module.__wgpuCanvasEncode(dev, tmp.createView(), W, H, true);
      }
      finally {
        tmp.destroy();
      }
      (HEAPU8.buffer === wasmMemory.buffer ? HEAPU8 : new Uint8Array(wasmMemory.buffer)).set(bytes.subarray(0, Math.min(n * 4, size - done)), outp + done);
      done += n * 4;
    }
    return 1;
  }
  catch (e) {
    console.error('WGPU_CANVAS_READ buffer failed ' + e);
    return 0;
  }
});

static bool wgpu_read_canvas_sync(
    WGPUDevice dev, WGPUTexture tex, int x, int y, int w, int h, int layer, int mip, float *r_rgba)
{
  wgpu_canvas_read_init_js();
  return wgpu_canvas_read_js(int(intptr_t(dev)), int(intptr_t(tex)), x, y, w, h, layer, mip, r_rgba) != 0;
}

bool wgpu_sync_readback_available()
{
  static const bool off = getenv("WGPU_CANVAS_READ_OFF") != nullptr;
  WebGPUContext *ctx = WebGPUContext::get();
  if (off || ctx == nullptr || ctx->device() == nullptr) {
    return false;
  }
  static int s_ok = -1;
  if (s_ok < 0) {
    wgpu_canvas_read_init_js();
    WGPUTextureDescriptor td = {};
    td.size = {1, 1, 1};
    td.mipLevelCount = td.sampleCount = 1;
    td.dimension = WGPUTextureDimension_2D;
    td.format = WGPUTextureFormat_RGBA8Unorm;
    td.usage = WGPUTextureUsage_CopySrc;
    WGPUTexture tex = wgpuDeviceCreateTexture(ctx->device(), &td);
    float px[4];
    s_ok = tex != nullptr && wgpu_read_canvas_sync(ctx->device(), tex, 0, 0, 1, 1, 0, 0, px);
    if (tex) {
      wgpuTextureDestroy(tex);
      wgpuTextureRelease(tex);
    }
  }
  return s_ok == 1;
}

/* #StorageBuf::read inside of a #wgpu_canvas_read_scope (light probe bake). Elsewhere the callers get what the CPU wrote. */
bool wgpu_canvas_read_buffer(WGPUDevice dev, WGPUBuffer buf, const size_t size, void *dst)
{
  if (g_canvas_read_scope <= 0 || dev == nullptr || buf == nullptr || dst == nullptr) {
    return false;
  }
  wgpu_canvas_read_init_js();
  return wgpu_canvas_read_buffer_js(int(intptr_t(dev)), int(intptr_t(buf)), double(size), dst) != 0;
}

/* Depth as float, rows bottom-up like the GL read. */
bool WebGPUContext::read_depth_sync(WGPUTexture tex, const int w, const int h, const int layer, const int mip, float *r_data)
{
  if (device_ == nullptr || tex == nullptr || w <= 0 || h <= 0 || !wgpu_sync_readback_available()) {
    return false;
  }
  const uint32_t bpr = align256(uint32_t(w) * 4u);
  const uint64_t size = uint64_t(bpr) * uint32_t(h);
  WGPUBufferDescriptor bd = {};
  bd.label = {"depth_read", WGPU_STRLEN};
  bd.size = size;
  bd.usage = WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc;
  WGPUBuffer buf = wgpuDeviceCreateBuffer(device_, &bd);
  if (buf == nullptr) {
    return false;
  }
  render_pass_end();
  WGPUCommandEncoder enc = ensure_encoder();
  bool ok = false;
  if (enc != nullptr) {
    WGPUTexelCopyTextureInfo src = {};
    src.texture = tex;
    src.aspect = WGPUTextureAspect_DepthOnly;
    src.mipLevel = uint32_t(std::max(mip, 0));
    src.origin = {0, 0, uint32_t(std::max(layer, 0))};
    WGPUTexelCopyBufferInfo dst = {};
    dst.buffer = buf;
    dst.layout.bytesPerRow = bpr;
    dst.layout.rowsPerImage = uint32_t(h);
    WGPUExtent3D ext = {uint32_t(w), uint32_t(h), 1};
    wgpuCommandEncoderCopyTextureToBuffer(enc, &src, &dst, &ext);
    flush_encoder();
    std::vector<uint8_t> raw(size);
    if (wgpu_canvas_read_buffer_js(int(intptr_t(device_)), int(intptr_t(buf)), double(size), raw.data()) != 0) {
      for (int y = 0; y < h; y++) {
        std::memcpy(r_data + size_t(y) * w, raw.data() + size_t(y) * bpr, size_t(w) * sizeof(float));
      }
      ok = true;
    }
  }
  wgpu_buffer_free(buf);
  return ok;
}

/* A small area of the viewport depth, rows bottom-up, 1 outside of the texture. WebGPU copies a depth texture only as a
 * whole: that copy stays on the GPU (one buffer, kept: WebKit is slow to return the memory), only the area goes through the canvas. */
bool WebGPUContext::read_depth_area_sync(const WebGPUTexture *tex, const int area[4], float *r_data)
{
  static struct {
    WGPUBuffer buf = nullptr;
    WGPUDevice dev = nullptr;
    uint64_t size = 0;
  } full;
  g_depth_sync_ok = false;
  const int w = tex->width_get(), h = tex->height_get();
  const int x0 = std::clamp(area[0], 0, w), x1 = std::clamp(area[0] + area[2], x0, w);
  const int y0 = std::clamp(area[1], 0, h), y1 = std::clamp(area[1] + area[3], y0, h);
  if (device_ == nullptr || tex->wgpu_texture() == nullptr || x0 == x1 || y0 == y1 ||
      !ELEM(tex->wgpu_format(), WGPUTextureFormat_Depth32Float, WGPUTextureFormat_Depth32FloatStencil8) ||
      !wgpu_sync_readback_available())
  {
    return false;
  }
  const uint32_t bpr = align256(uint32_t(w) * 4u);
  const uint64_t size = uint64_t(bpr) * uint32_t(h), row = uint64_t(x1 - x0) * 4u;
  WGPUBufferDescriptor bd = {};
  if (full.buf == nullptr || full.dev != device_ || full.size < size) {
    wgpu_buffer_free(full.buf);
    bd.label = {"depth_read", WGPU_STRLEN};
    bd.size = size;
    bd.usage = WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc;
    full.buf = wgpuDeviceCreateBuffer(device_, &bd);
    full.dev = device_;
    full.size = size;
  }
  bd.label = {"depth_read_area", WGPU_STRLEN};
  bd.size = row * uint64_t(y1 - y0);
  bd.usage = WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc;
  WGPUBuffer part = wgpuDeviceCreateBuffer(device_, &bd);
  render_pass_end();
  WGPUCommandEncoder enc = ensure_encoder();
  if (full.buf != nullptr && part != nullptr && enc != nullptr) {
    WGPUTexelCopyTextureInfo src = {};
    src.texture = tex->wgpu_texture();
    src.aspect = WGPUTextureAspect_DepthOnly;
    WGPUTexelCopyBufferInfo dst = {};
    dst.buffer = full.buf;
    dst.layout.bytesPerRow = bpr;
    dst.layout.rowsPerImage = uint32_t(h);
    WGPUExtent3D ext = {uint32_t(w), uint32_t(h), 1};
    wgpuCommandEncoderCopyTextureToBuffer(enc, &src, &dst, &ext);
    for (int y = y0; y < y1; y++) {
      wgpuCommandEncoderCopyBufferToBuffer(enc, full.buf, uint64_t(y) * bpr + uint64_t(x0) * 4u, part, row * uint64_t(y - y0), row);
    }
    flush_encoder();
    std::vector<float> depth(size_t(x1 - x0) * size_t(y1 - y0));
    if (wgpu_canvas_read_buffer_js(int(intptr_t(device_)), int(intptr_t(part)), double(bd.size), depth.data()) != 0) {
      std::fill_n(r_data, size_t(area[2]) * size_t(area[3]), 1.0f);
      for (int y = y0; y < y1; y++) {
        std::memcpy(r_data + size_t(y - area[1]) * area[2] + (x0 - area[0]), depth.data() + size_t(y - y0) * (x1 - x0), row);
      }
      g_depth_sync_ok = true;
    }
  }
  wgpu_buffer_free(part);
  return g_depth_sync_ok;
}

bool WebGPUContext::read_color_sync(WGPUTexture tex,
                                    WGPUTextureFormat fmt,
                                    int x,
                                    int y,
                                    int w,
                                    int h,
                                    eGPUDataFormat dst_format,
                                    int channels,
                                    void *r_data,
                                    int layer,
                                    int mip)
{
  if (device_ == nullptr || tex == nullptr || w <= 0 || h <= 0) {
    return false;
  }
  /* Every colour read (F12 film + passes) goes through the canvas, so the render pipeline sees
   * real pixels synchronously (compositor passes, Freestyle; no deferred film/compositor/write).
   * If the canvas read fails (e.g. a browser without WebGPU-canvas drawImage) it falls through to
   * the asynchronous film capture below. Kill switch: WGPU_CANVAS_READ_OFF. */
  static const bool canvas_read_all = getenv("WGPU_CANVAS_READ_OFF") == nullptr;
  if ((g_canvas_read_scope > 0 || canvas_read_all) && channels >= 1 && channels <= 4 &&
      ELEM(dst_format, GPU_DATA_FLOAT, GPU_DATA_HALF_FLOAT, GPU_DATA_UBYTE))
  {
    submit();
    std::vector<float> rgba(size_t(w) * size_t(h) * 4);
    if (wgpu_read_canvas_sync(device_, tex, x, y, w, h, std::max(layer, 0), std::max(mip, 0), rgba.data())) {
      const size_t n = size_t(w) * size_t(h);
      if (dst_format == GPU_DATA_FLOAT) {
        float *out = static_cast<float *>(r_data);
        for (size_t i = 0; i < n; i++) {
          for (int c = 0; c < channels; c++) {
            out[i * channels + c] = rgba[i * 4 + c];
          }
        }
      }
      else if (dst_format == GPU_DATA_HALF_FLOAT) {
        uint16_t *out = static_cast<uint16_t *>(r_data);
        for (size_t i = 0; i < n; i++) {
          for (int c = 0; c < channels; c++) {
            out[i * channels + c] = math::float_to_half(rgba[i * 4 + c]);
          }
        }
      }
      else {
        uint8_t *out = static_cast<uint8_t *>(r_data);
        for (size_t i = 0; i < n; i++) {
          for (int c = 0; c < channels; c++) {
            out[i * channels + c] = uint8_t(std::clamp(rgba[i * 4 + c], 0.0f, 1.0f) * 255.0f + 0.5f);
          }
        }
      }
      static int s_logged = 0;
      if (s_logged < 4) {
        s_logged++;
        fprintf(stderr, "WGPU_CANVAS_READ %dx%d fmt=%d ch=%d ok\n", w, h, int(fmt), channels);
        fflush(stderr);
      }
      return true;
    }
  }
  /* CPython's Emscripten C-call trampoline (a JS frame) sits on the stack during
   * the Python-driven render, so JSPI cannot suspend here for a synchronous map.
   * Instead capture asynchronously: copy the texture into a PERSISTENT buffer now
   * (this executes on the GPU as the queue drains), and let JS map that buffer
   * after the render returns and the browser event loop is free
   * (wgpu_capture_map, below). The synchronous caller (Blender's RenderResult)
   * therefore gets zeros and is ignored — the pixels are read back from JS.
   *
   * Only capture 4-channel colour targets (the EEVEE "combined" film output is
   * RGBA16F); skip depth/other reads so they don't clobber the colour capture.
   * Last colour read wins, which is the composited film result.
   *
   * SMALL non-film reads (channels < 4: the select-id buffer sample behind
   * click-select, depth picks) DO read back synchronously via JSPI
   * (read_small_sync): the interactive callers sit on a pure-wasm main-loop
   * stack where wgpuInstanceWaitAny can suspend. */
  /* Gated OFF by default: the blocking wait needs JSPI, which is incompatible
   * with this build's -fexceptions (see link_blender_web.sh). Enable with
   * ENV.WGPU_SYNC_READ=1 for experiments only. */
  static const bool sync_read_on = getenv("WGPU_SYNC_READ") != nullptr;
  if (sync_read_on && channels < 4 && !g_capture_debug_world && !wgpu_env_cap_gbuf()) {
    if (read_small_sync(tex, fmt, x, y, w, h, dst_format, channels, r_data, layer, mip)) {
      return true;
    }
  }
  /* A raw SSBO debug capture must not be clobbered by the film readback. */
  static const bool ssbo_cap_on = getenv("WGPU_CAP_SSBO_SHADER") != nullptr ||
                                  WGPU_ENV("WGPU_CAP_STENCIL") != nullptr;
  if (channels < 4 || g_capture_debug_world || wgpu_env_cap_gbuf() || ssbo_cap_on) {
    if (r_data) { std::memset(r_data, 0, size_t(w) * size_t(h) * size_t(std::max(channels, 1)) *
                              webgpu_data_format_bytes(dst_format)); }
    return false;
  }
  switch (fmt) {
    case WGPUTextureFormat_Depth16Unorm:
    case WGPUTextureFormat_Depth32Float:
    case WGPUTextureFormat_Depth32FloatStencil8:
      return false;
    default:
      break;
  }

  /* Flush pending GPU work so the texture holds final content, then record the
   * copy into the persistent readback buffer. */
  submit();

  /* GUI F12 path: also self-map a copy so the RenderResult can be filled once
   * the pixels arrive (the synchronous return below is still zeros). */
  fprintf(stderr, "WGPU_FILM read4 %dx%d fmt=%d tex=%p\n", w, h, int(fmt), (void *)tex);
  fflush(stderr);
  film_capture_async(tex, fmt, w, h);

  const uint32_t bpp = webgpu_format_bytes_per_pixel(fmt);
  const uint32_t bpr = align256(uint32_t(w) * bpp);
  const size_t need = size_t(bpr) * size_t(h);
  if (g_capture_buf == nullptr || g_capture_cap < need) {
    if (g_capture_buf) {
      wgpuBufferRelease(g_capture_buf);
    }
    WGPUBufferDescriptor bd = {};
    bd.size = need;
    bd.usage = WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead;
    g_capture_buf = wgpuDeviceCreateBuffer(device_, &bd);
    g_capture_cap = need;
  }
  if (g_capture_buf == nullptr) {
    return false;
  }

  WGPUCommandEncoderDescriptor ed = {};
  WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(device_, &ed);
  WGPUTexelCopyTextureInfo src = {};
  src.texture = tex;
  src.aspect = WGPUTextureAspect_All;
  src.mipLevel = uint32_t(std::max(mip, 0));
  /* Layer views read a single array layer: origin.z selects it. */
  src.origin = {uint32_t(x), uint32_t(y), uint32_t(std::max(layer, 0))};
  WGPUTexelCopyBufferInfo dst = {};
  dst.buffer = g_capture_buf;
  dst.layout.bytesPerRow = bpr;
  dst.layout.rowsPerImage = uint32_t(h);
  WGPUExtent3D ext = {uint32_t(w), uint32_t(h), 1};
  wgpuCommandEncoderCopyTextureToBuffer(enc, &src, &dst, &ext);
  WGPUCommandBufferDescriptor cbd = {};
  WGPUCommandBuffer cb = wgpuCommandEncoderFinish(enc, &cbd);
  wgpuQueueSubmit(queue_, 1, &cb);
  wgpu_flush_buffer_frees();
  wgpuCommandBufferRelease(cb);
  wgpuCommandEncoderRelease(enc);

  g_capture_w = uint32_t(w);
  g_capture_h = uint32_t(h);
  g_capture_bpr = bpr;
  g_capture_bpp = bpp;
  g_capture_ready = 0;
  fprintf(stderr, "WGPU_CAPTURE deferred %dx%d fmt=%d bpp=%u\n", w, h, int(fmt), bpp);
  fflush(stderr);

  if (r_data) {
    std::memset(r_data, 0,
                size_t(w) * size_t(h) * size_t(std::clamp(channels, 1, 4)) *
                    webgpu_data_format_bytes(dst_format));
  }
  return false;
}

void WebGPUContext::flush()
{
  submit();
}

void WebGPUContext::finish()
{
  /* No synchronous GPU wait is possible without JSPI; submit and rely on the
   * browser event loop to drain the queue once wasm yields. */
  submit();
}

}  // namespace blender::gpu

/* --- JS-facing capture exports (called by the harness after "Blender quit") ---
 * The render submitted a copyTextureToBuffer into g_capture_buf; here we map it
 * (async, on the now-free browser event loop) and stage the pixels for readback. */
#ifdef __EMSCRIPTEN__
static void webgpu_capture_map_cb(WGPUMapAsyncStatus status,
                                  WGPUStringView /*msg*/,
                                  void * /*u1*/,
                                  void * /*u2*/)
{
  if (status != WGPUMapAsyncStatus_Success || g_capture_buf == nullptr) {
    g_capture_ready = -1;
    return;
  }
  const size_t size = size_t(g_capture_bpr) * g_capture_h;
  const void *p = wgpuBufferGetConstMappedRange(g_capture_buf, 0, size);
  if (p == nullptr) {
    g_capture_ready = -1;
    return;
  }
  free(g_capture_pixels);
  g_capture_pixels = static_cast<uint8_t *>(malloc(size));
  memcpy(g_capture_pixels, p, size);
  wgpuBufferUnmap(g_capture_buf);
  g_capture_ready = 1;
}

extern "C" {
EMSCRIPTEN_KEEPALIVE int wgpu_capture_w() { return int(g_capture_w); }
EMSCRIPTEN_KEEPALIVE int wgpu_capture_h() { return int(g_capture_h); }
EMSCRIPTEN_KEEPALIVE int wgpu_capture_bpr() { return int(g_capture_bpr); }
EMSCRIPTEN_KEEPALIVE int wgpu_capture_bpp() { return int(g_capture_bpp); }
EMSCRIPTEN_KEEPALIVE int wgpu_capture_ready() { return g_capture_ready; }
EMSCRIPTEN_KEEPALIVE uint8_t *wgpu_capture_ptr() { return g_capture_pixels; }
EMSCRIPTEN_KEEPALIVE void wgpu_capture_map()
{
  if (g_capture_buf == nullptr) {
    g_capture_ready = -1;
    return;
  }
  g_capture_ready = 0;
  WGPUBufferMapCallbackInfo ci = {};
  ci.mode = WGPUCallbackMode_AllowSpontaneous;
  ci.callback = webgpu_capture_map_cb;
  wgpuBufferMapAsync(
      g_capture_buf, WGPUMapMode_Read, 0, size_t(g_capture_bpr) * g_capture_h, ci);
}
}
#endif
