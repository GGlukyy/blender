/* SPDX-FileCopyrightText: 2019 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup draw_engine
 *
 * Utilities to read id buffer created in select_engine.
 */

#include <cfloat>

#include "BLI_math_matrix.hh"
#include "MEM_guardedalloc.h"

#include "BLI_array.hh"
#include "ED_view3d.hh"
#include "BLI_array_utils_c.hh"
#include "BLI_bitmap.hh"
#include "BLI_bitmap_draw_2d.hh"
#include "BLI_math_matrix_c.hh"
#include "BLI_rect.hh"

#include "DNA_layer_types.h"
#include "DNA_scene_types.h"
#include "DNA_screen_types.h"
#include "DNA_view3d_types.h"

#include "GPU_framebuffer.hh"
#include "GPU_select.hh"

#include "DEG_depsgraph.hh"
#include "DEG_depsgraph_query.hh"

#include "DRW_engine.hh"
#include "DRW_render.hh"
#include "DRW_select_buffer.hh"

#include "../engines/select/select_engine.hh"

#ifdef __EMSCRIPTEN__
#  include "BLI_math_vector.hh"
#  include "BLI_task.hh"
#  include "BLI_virtual_array.hh"

#  include "BKE_attribute.hh"
#  include "BKE_customdata.hh"
#  include "BKE_editmesh.hh"
#  include "BKE_editmesh_cache.hh"
#  include "BKE_mesh.hh"
#  include "BKE_mesh_types.hh"
#  include "BKE_mesh_wrapper.hh"
#  include "BKE_object.hh"
#  include "UI_resources.hh"
#  include "bmesh.hh"
#  include "draw_view.hh"
#endif

namespace blender {

bool SELECTID_Context::is_dirty(Depsgraph *depsgraph, RegionView3D *rv3d)
{
  uint64_t last_update = this->depsgraph_last_update;
  this->depsgraph_last_update = DEG_get_update_count(depsgraph);

  /* Check if the viewport has changed.
   * This can happen when triggering the selection operator *while* playing back animation and
   * looking through an animated camera. */
  if (!math::is_equal(this->persmat, float4x4(rv3d->persmat), FLT_EPSILON)) {
    return true;
  }
  /* Check if any of the drawn objects have been transformed.
   * This can happen when triggering the selection operator *while* playing back animation on an
   * edited mesh. */
  for (Object *obj_eval : this->objects) {
    if (obj_eval->runtime->last_update_transform > last_update) {
      return true;
    }
  }
  return false;
}

/* -------------------------------------------------------------------- */
/** \name Buffer of select ID's
 * \{ */

#ifdef __EMSCRIPTEN__
/* The WebGPU backend cannot read the select-id texture back synchronously (no JSPI), GPU_framebuffer_read_color returns
 * zeros. This draws the same picture as select_engine.cc on the CPU, only inside of \a rect: faces with their ids (or only
 * their depth), then edges and vertices with the same depth offsets. Same meshes as the GPU draws (the cage in Edit Mode,
 * the evaluated mesh in the paint modes, with original indices). */
class SelectIdRaster {
 public:
  uint *buf;
  rcti rect;       /* The whole buffer. */
  rcti rect_clamp; /* The part inside of the region. */
  float2 half_size;
  Vector<float4> clip_planes; /* World space. */
  bool cull_back = false;

 private:
  Array<float> z_;
  int stride_;

 public:
  SelectIdRaster(uint *buf, const rcti &rect, const ARegion *region) : buf(buf), rect(rect)
  {
    stride_ = BLI_rcti_size_x(&rect);
    z_ = Array<float>(int64_t(stride_) * BLI_rcti_size_y(&rect), FLT_MAX);
    half_size = float2(region->winx * 0.5f, region->winy * 0.5f);
    rcti bounds;
    BLI_rcti_init(&bounds, 0, region->winx, 0, region->winy);
    if (!BLI_rcti_isect(&bounds, &rect, &rect_clamp)) {
      BLI_rcti_init(&rect_clamp, 0, 0, 0, 0);
    }
  }

  struct Vert {
    float4 hs;
    float3 ws;
  };

  void triangle(const Vert &a, const Vert &b, const Vert &c, const uint id)
  {
    if (!needs_clip(a) && !needs_clip(b) && !needs_clip(c)) {
      triangle_px(to_px(a.hs), to_px(b.hs), to_px(c.hs), id);
      return;
    }
    Vector<Vert, 12> poly = {a, b, c};
    for (const int plane : IndexRange(clip_planes.size() + 1)) {
      Vector<Vert, 12> next;
      for (const int i : poly.index_range()) {
        const Vert &p = poly[i], &q = poly[(i + 1) % poly.size()];
        const float dp = distance(p, plane), dq = distance(q, plane);
        if (dp >= 0.0f) {
          next.append(p);
        }
        if ((dp >= 0.0f) != (dq >= 0.0f)) {
          next.append(mix(p, q, dp / (dp - dq)));
        }
      }
      poly = std::move(next);
      if (poly.size() < 3) {
        return;
      }
    }
    for (const int i : IndexRange(1, poly.size() - 2)) {
      triangle_px(to_px(poly[0].hs), to_px(poly[i].hs), to_px(poly[i + 1].hs), id);
    }
  }

  void line(Vert a, Vert b, const float z_offset, const uint id)
  {
    for (const int plane : IndexRange(clip_planes.size() + 1)) {
      const float da = distance(a, plane), db = distance(b, plane);
      if (da < 0.0f && db < 0.0f) {
        return;
      }
      if (da < 0.0f) {
        a = mix(a, b, da / (da - db));
      }
      else if (db < 0.0f) {
        b = mix(a, b, da / (da - db));
      }
    }
    a.hs.z -= z_offset;
    b.hs.z -= z_offset;
    const float3 pa = to_px(a.hs), pb = to_px(b.hs);
    /* One pixel per step along the longer axis. */
    const int axis = fabsf(pb.x - pa.x) >= fabsf(pb.y - pa.y) ? 0 : 1;
    const float3 lo = pa[axis] <= pb[axis] ? pa : pb, hi = pa[axis] <= pb[axis] ? pb : pa;
    const int min = axis == 0 ? rect_clamp.xmin : rect_clamp.ymin, max = axis == 0 ? rect_clamp.xmax : rect_clamp.ymax;
    const float len = hi[axis] - lo[axis];
    for (int i = std::max(int(ceilf(std::max(lo[axis], -1e6f) - 0.5f)), min); i < max; i++) {
      const float t = (float(i) + 0.5f - lo[axis]) / len;
      if (!(t <= 1.0f)) {
        break;
      }
      const float3 p = math::interpolate(lo, hi, t);
      const int other = int(floorf(p[1 - axis]));
      pixel(axis == 0 ? i : other, axis == 0 ? other : i, p.z, id);
    }
  }

  void point(const Vert &v, const float z_offset, const float size, const uint id)
  {
    if (needs_clip(v)) {
      return;
    }
    const float3 p = to_px(v.hs - float4(0.0f, 0.0f, z_offset, 0.0f));
    if (!(fabsf(p.x) < 1e6f && fabsf(p.y) < 1e6f)) {
      return;
    }
    for (int y = int(ceilf(p.y - size * 0.5f - 0.5f)); y + 0.5f < p.y + size * 0.5f; y++) {
      for (int x = int(ceilf(p.x - size * 0.5f - 0.5f)); x + 0.5f < p.x + size * 0.5f; x++) {
        pixel(x, y, p.z, id);
      }
    }
  }

 private:
  float distance(const Vert &v, const int plane) const
  {
    return plane == 0 ? v.hs.w + v.hs.z - 1e-6f * fabsf(v.hs.w) :
                        math::dot(clip_planes[plane - 1], float4(v.ws, 1.0f));
  }

  bool needs_clip(const Vert &v) const
  {
    for (const int plane : IndexRange(clip_planes.size() + 1)) {
      if (distance(v, plane) < 0.0f) {
        return true;
      }
    }
    return false;
  }

  static Vert mix(const Vert &a, const Vert &b, const float t)
  {
    return {math::interpolate(a.hs, b.hs, t), math::interpolate(a.ws, b.ws, t)};
  }

  float3 to_px(const float4 &hs) const
  {
    return float3((float2(hs.x, hs.y) / hs.w + 1.0f) * half_size, hs.z / hs.w);
  }

  void pixel(const int x, const int y, const float z, const uint id)
  {
    if (x < rect_clamp.xmin || x >= rect_clamp.xmax || y < rect_clamp.ymin || y >= rect_clamp.ymax || z > 1.0f) {
      return;
    }
    const int64_t i = int64_t(y - rect.ymin) * stride_ + (x - rect.xmin);
    if (z <= z_[i]) {
      z_[i] = z;
      buf[i] = id;
    }
  }

  void triangle_px(const float3 &a, const float3 &b, const float3 &c, const uint id)
  {
    const float area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    if (area == 0.0f || (cull_back && area < 0.0f)) {
      return;
    }
    const auto [x_min, x_max] = std::minmax({a.x, b.x, c.x});
    const auto [y_min, y_max] = std::minmax({a.y, b.y, c.y});
    if (!(x_max > rect_clamp.xmin && x_min < rect_clamp.xmax && y_max > rect_clamp.ymin && y_min < rect_clamp.ymax)) {
      return;
    }
    const int x0 = int(ceilf(std::max(x_min, float(rect_clamp.xmin)) - 0.5f));
    const int x1 = int(floorf(std::min(x_max, float(rect_clamp.xmax)) - 0.5f));
    const int y0 = int(ceilf(std::max(y_min, float(rect_clamp.ymin)) - 0.5f));
    const int y1 = int(floorf(std::min(y_max, float(rect_clamp.ymax)) - 0.5f));
    const float inv_area = 1.0f / area;
    for (int y = y0; y <= y1; y++) {
      const float py = float(y) + 0.5f;
      for (int x = x0; x <= x1; x++) {
        const float px = float(x) + 0.5f;
        const float w0 = ((b.x - px) * (c.y - py) - (b.y - py) * (c.x - px)) * inv_area;
        const float w1 = ((c.x - px) * (a.y - py) - (c.y - py) * (a.x - px)) * inv_area;
        const float w2 = 1.0f - w0 - w1;
        if (w0 >= 0.0f && w1 >= 0.0f && w2 >= 0.0f) {
          pixel(x, y, w0 * a.z + w1 * b.z + w2 * c.z, id);
        }
      }
    }
  }
};

static void select_buffer_cpu_draw(SELECTID_Context *select_ctx,
                                   ARegion *region,
                                   View3D *v3d,
                                   const rcti *rect,
                                   uint *buf)
{
  const RegionView3D *rv3d = static_cast<const RegionView3D *>(region->regiondata);
  const float4x4 winmat(rv3d->winmat);
  const float4x4 persmat = winmat * float4x4(rv3d->viewmat);
  draw::View::OffsetData offset_data(*rv3d);
  const float offset_edge = winmat[3][2] - offset_data.winmat_polygon_offset(winmat, 1.0f)[3][2];
  const float offset_vert = winmat[3][2] - offset_data.winmat_polygon_offset(winmat, 1.1f)[3][2];
  const float point_size = 2.0f * U.pixelsize *
                           std::max(1.0f, ui::theme::get_value_f(TH_VERTEX_SIZE) * float(M_SQRT2) / 2.0f);

  SelectIdRaster raster(buf, *rect, region);
  raster.cull_back = v3d && (v3d->shading.flag & V3D_SHADING_BACKFACE_CULLING) && v3d->shading.type == OB_SOLID;
  if (v3d && RV3D_CLIPPING_ENABLED(v3d, rv3d)) {
    for (const int i : IndexRange((RV3D_LOCK_FLAGS(rv3d) & RV3D_BOXCLIP) ? 4 : 6)) {
      raster.clip_planes.append(float4(rv3d->clip[i]));
    }
  }

  using Vert = SelectIdRaster::Vert;
  struct Item {
    Array<Vert> verts;
    const BMEditMesh *em = nullptr;
    const BMesh *bm = nullptr; /* Edit Mode. */
    const Mesh *mesh = nullptr; /* Null: draw \a bm itself. */
    ElemIndexRanges ranges;
    bool faces;
    bool facedots;
    bool flip;
  };
  Vector<Item> items;
  const short mode = select_ctx->select_mode;

  for (Object *ob : select_ctx->objects) {
    if (ob->type != OB_MESH) {
      continue;
    }
    Item item;
    item.ranges = select_ctx->elem_ranges.lookup_default(ob, ElemIndexRanges{});
    item.faces = (mode & SCE_SELECT_FACE) || ob->mode != OB_MODE_EDIT || ob->dt >= OB_SOLID;
    Span<float3> bm_positions;
    if (ob->mode == OB_MODE_EDIT) {
      BMEditMesh *em = BKE_editmesh_from_object(ob);
      if (em == nullptr || em->bm == nullptr) {
        continue;
      }
      item.em = em;
      item.bm = em->bm;
      BM_mesh_elem_table_ensure(em->bm, BM_VERT | BM_EDGE | BM_FACE);
      BM_mesh_elem_index_ensure(em->bm, BM_VERT);
      item.facedots = (mode & SCE_SELECT_FACE) && (ob->dt < OB_SOLID || (v3d && (XRAY_FLAG_ENABLED(v3d) || (v3d->overlay.edit_flag & V3D_OVERLAY_EDIT_FACE_DOT))));
      if (const Mesh *cage = BKE_object_get_editmesh_eval_cage(ob)) {
        cage = BKE_mesh_wrapper_ensure_subdivision(const_cast<Mesh *>(cage));
        if (cage->runtime->wrapper_type != ME_WRAPPER_TYPE_BMESH) {
          item.mesh = cage;
        }
        else if (cage->runtime->edit_data) {
          bm_positions = cage->runtime->edit_data->vert_positions;
        }
      }
    }
    else {
      item.facedots = false;
      item.mesh = BKE_object_get_evaluated_mesh(ob);
      if (item.mesh == nullptr) {
        continue;
      }
      item.mesh = BKE_mesh_wrapper_ensure_subdivision(const_cast<Mesh *>(item.mesh));
    }

    const float4x4 &obmat = ob->object_to_world();
    item.flip = math::is_negative(obmat);
    auto vert = [&](const float3 &co) {
      const float3 ws = math::transform_point(obmat, co);
      return Vert{persmat * float4(ws, 1.0f), ws};
    };
    if (item.mesh) {
      const Span<float3> positions = item.mesh->vert_positions();
      item.verts.reinitialize(positions.size());
      threading::parallel_for(positions.index_range(), 4096, [&](const IndexRange range) {
        for (const int i : range) {
          item.verts[i] = vert(positions[i]);
        }
      });
    }
    else {
      item.verts.reinitialize(item.bm->totvert);
      for (const int i : item.verts.index_range()) {
        item.verts[i] = vert(bm_positions.is_empty() ? float3(BM_vert_at_index(const_cast<BMesh *>(item.bm), i)->co) : bm_positions[i]);
      }
    }
    items.append(std::move(item));
  }

  auto orig = [](const CustomData &data) {
    return static_cast<const int *>(CustomData_get_layer(&data, CD_ORIGINDEX));
  };
  auto hidden = [](const BMesh *bm, const char htype, const int i) {
    BMesh *b = const_cast<BMesh *>(bm);
    return bm && BM_elem_flag_test(htype == BM_FACE ? reinterpret_cast<BMElem *>(BM_face_at_index(b, i)) :
                                   htype == BM_EDGE ? reinterpret_cast<BMElem *>(BM_edge_at_index(b, i)) :
                                                      reinterpret_cast<BMElem *>(BM_vert_at_index(b, i)),
                                   BM_ELEM_HIDDEN);
  };

  for (const Item &item : items) {
    if (!item.faces) {
      continue;
    }
    const bool use_id = (mode & SCE_SELECT_FACE) && !item.ranges.face.is_empty();
    const uint start = use_id ? uint(item.ranges.face.start()) : 0;
    auto triangle = [&](const int a, const int b, const int c, const uint id) {
      raster.triangle(item.verts[a], item.verts[item.flip ? c : b], item.verts[item.flip ? b : c], id);
    };
    if (item.mesh) {
      const Mesh &mesh = *item.mesh;
      const Span<int> corner_verts = mesh.corner_verts();
      const Span<int3> corner_tris = mesh.corner_tris();
      const Span<int> tri_faces = mesh.corner_tri_faces();
      const VArray<bool> hide = *mesh.attributes().lookup_or_default<bool>(".hide_poly", bke::AttrDomain::Face, false);
      const VArraySpan<bool> hide_poly(hide);
      const int *orig_index = orig(mesh.face_data);
      for (const int t : corner_tris.index_range()) {
        const int face = tri_faces[t], i = orig_index ? orig_index[face] : face;
        if (item.bm ? (i >= 0 && hidden(item.bm, BM_FACE, i)) : hide_poly[face]) {
          continue;
        }
        const int3 &tri = corner_tris[t];
        triangle(corner_verts[tri[0]], corner_verts[tri[1]], corner_verts[tri[2]], use_id && i >= 0 ? start + i : 0);
      }
    }
    else {
      BM_mesh_elem_index_ensure(const_cast<BMesh *>(item.bm), BM_VERT | BM_FACE);
      for (const std::array<BMLoop *, 3> &tri : item.em->looptris) {
        if (!BM_elem_flag_test(tri[0]->f, BM_ELEM_HIDDEN)) {
          triangle(BM_elem_index_get(tri[0]->v), BM_elem_index_get(tri[1]->v), BM_elem_index_get(tri[2]->v), use_id ? start + BM_elem_index_get(tri[0]->f) : 0);
        }
      }
      if (item.facedots) {
        for (const int i : IndexRange(item.bm->totface)) {
          const BMFace *f = BM_face_at_index(const_cast<BMesh *>(item.bm), i);
          if (!BM_elem_flag_test(f, BM_ELEM_HIDDEN)) {
            Vert center{float4(0.0f), float3(0.0f)};
            const BMLoop *l = BM_FACE_FIRST_LOOP(f);
            for ([[maybe_unused]] const int k : IndexRange(f->len)) {
              const Vert &v = item.verts[BM_elem_index_get(l->v)];
              center = {center.hs + v.hs / float(f->len), center.ws + v.ws / float(f->len)};
              l = l->next;
            }
            raster.point(center, 0.0f, point_size, start + i);
          }
        }
      }
    }
  }
  if (mode & SCE_SELECT_EDGE) {
    for (const Item &item : items) {
      const uint start = uint(item.ranges.edge.start());
      if (item.mesh) {
        const Span<int2> edges = item.mesh->edges();
        const int *orig_index = orig(item.mesh->edge_data);
        for (const int e : edges.index_range()) {
          const int i = orig_index ? orig_index[e] : e;
          if (i >= 0 && !hidden(item.bm, BM_EDGE, i)) {
            raster.line(item.verts[edges[e][0]], item.verts[edges[e][1]], offset_edge, start + i);
          }
        }
      }
      else {
        for (const int i : IndexRange(item.bm->totedge)) {
          const BMEdge *e = BM_edge_at_index(const_cast<BMesh *>(item.bm), i);
          if (!BM_elem_flag_test(e, BM_ELEM_HIDDEN)) {
            raster.line(item.verts[BM_elem_index_get(e->v1)], item.verts[BM_elem_index_get(e->v2)], offset_edge, start + i);
          }
        }
      }
    }
  }
  if (mode & SCE_SELECT_VERTEX) {
    for (const Item &item : items) {
      const uint start = uint(item.ranges.vert.start());
      const int *orig_index = item.mesh ? orig(item.mesh->vert_data) : nullptr;
      const VArraySpan<bool> hide_vert = item.mesh ? VArraySpan<bool>(*item.mesh->attributes().lookup<bool>(".hide_vert", bke::AttrDomain::Point)) : VArraySpan<bool>();
      for (const int v : item.verts.index_range()) {
        const int i = orig_index ? orig_index[v] : v;
        if (i >= 0 && !(item.bm ? hidden(item.bm, BM_VERT, i) : !hide_vert.is_empty() && hide_vert[v])) {
          raster.point(item.verts[v], offset_vert, point_size, start + i);
        }
      }
    }
  }
}
#endif

uint *DRW_select_buffer_read(
    Depsgraph *depsgraph, ARegion *region, View3D *v3d, const rcti *rect, uint *r_buf_len)
{
  uint *buf = nullptr;
  uint buf_len = 0;

  /* Clamp rect. */
  rcti r{};
  r.xmin = 0;
  r.xmax = region->winx;
  r.ymin = 0;
  r.ymax = region->winy;

  /* Make sure that the rect is within the bounds of the viewport.
   * Some GPUs have problems reading pixels off limits. */
  rcti rect_clamp = *rect;
  if (BLI_rcti_isect(&r, &rect_clamp, &rect_clamp) && !BLI_rcti_is_empty(&rect_clamp)) {
    SELECTID_Context *select_ctx = DRW_select_engine_context_get();
    RegionView3D *rv3d = static_cast<RegionView3D *>(region->regiondata);

    DRW_gpu_context_enable();

    if (select_ctx->is_dirty(depsgraph, rv3d)) {
      /* Update drawing. */
      DRW_draw_select_id(depsgraph, region, v3d);
    }

    if (select_ctx->max_index_drawn_len > 1) {
      BLI_assert(region->winx == GPU_texture_width(DRW_engine_select_texture_get()) &&
                 region->winy == GPU_texture_height(DRW_engine_select_texture_get()));

      /* Read the UI32 pixels. */
      buf_len = BLI_rcti_size_x(rect) * BLI_rcti_size_y(rect);
      buf = MEM_new_array_uninitialized<uint>(buf_len, __func__);

#ifdef __EMSCRIPTEN__
      memset(buf, 0, sizeof(uint) * buf_len);
      select_buffer_cpu_draw(select_ctx, region, v3d, rect, buf);
#else
      gpu::FrameBuffer *select_id_fb = DRW_engine_select_framebuffer_get();
      GPU_framebuffer_bind(select_id_fb);
      GPU_framebuffer_read_color(select_id_fb,
                                 rect_clamp.xmin,
                                 rect_clamp.ymin,
                                 BLI_rcti_size_x(&rect_clamp),
                                 BLI_rcti_size_y(&rect_clamp),
                                 1,
                                 0,
                                 GPU_DATA_UINT,
                                 buf);

      if (!BLI_rcti_compare(rect, &rect_clamp)) {
        /* The rect has been clamped so we need to realign the buffer and fill in the blanks */
        GPU_select_buffer_stride_realign(rect, &rect_clamp, buf);
      }

#endif
    }

    GPU_framebuffer_restore();
    DRW_gpu_context_disable();
  }

  if (r_buf_len) {
    *r_buf_len = buf_len;
  }

  return buf;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Select Bitmap from ID's
 *
 * Given a buffer of select ID's, fill in a booleans (true/false) per index.
 * #BLI_bitmap is used for memory efficiency.
 *
 * \{ */

uint *DRW_select_buffer_bitmap_from_rect(
    Depsgraph *depsgraph, ARegion *region, View3D *v3d, const rcti *rect, uint *r_bitmap_len)
{
  SELECTID_Context *select_ctx = DRW_select_engine_context_get();

  rcti rect_px = *rect;
  rect_px.xmax += 1;
  rect_px.ymax += 1;

  uint buf_len;
  uint *buf = DRW_select_buffer_read(depsgraph, region, v3d, &rect_px, &buf_len);
  if (buf == nullptr) {
    return nullptr;
  }

  BLI_assert(select_ctx->max_index_drawn_len > 0);
  const uint bitmap_len = select_ctx->max_index_drawn_len - 1;

  BLI_bitmap *bitmap_buf = BLI_BITMAP_NEW(bitmap_len, __func__);
  const uint *buf_iter = buf;
  while (buf_len--) {
    const uint index = *buf_iter - 1;
    if (index < bitmap_len) {
      BLI_BITMAP_ENABLE(bitmap_buf, index);
    }
    buf_iter++;
  }
  MEM_delete(buf);

  if (r_bitmap_len) {
    *r_bitmap_len = bitmap_len;
  }

  return bitmap_buf;
}

uint *DRW_select_buffer_bitmap_from_circle(Depsgraph *depsgraph,
                                           ARegion *region,
                                           View3D *v3d,
                                           const int center[2],
                                           const int radius,
                                           uint *r_bitmap_len)
{
  SELECTID_Context *select_ctx = DRW_select_engine_context_get();

  rcti rect{};
  rect.xmin = center[0] - radius;
  rect.xmax = center[0] + radius + 1;
  rect.ymin = center[1] - radius;
  rect.ymax = center[1] + radius + 1;

  const uint *buf = DRW_select_buffer_read(depsgraph, region, v3d, &rect, nullptr);

  if (buf == nullptr) {
    return nullptr;
  }

  BLI_assert(select_ctx->max_index_drawn_len > 0);
  const uint bitmap_len = select_ctx->max_index_drawn_len - 1;

  BLI_bitmap *bitmap_buf = BLI_BITMAP_NEW(bitmap_len, __func__);
  const uint *buf_iter = buf;
  const int radius_sq = radius * radius;
  for (int yc = -radius; yc <= radius; yc++) {
    for (int xc = -radius; xc <= radius; xc++, buf_iter++) {
      if (xc * xc + yc * yc < radius_sq) {
        /* Intentionally wrap to max value if this is zero. */
        const uint index = *buf_iter - 1;
        if (index < bitmap_len) {
          BLI_BITMAP_ENABLE(bitmap_buf, index);
        }
      }
    }
  }
  MEM_delete(buf);

  if (r_bitmap_len) {
    *r_bitmap_len = bitmap_len;
  }

  return bitmap_buf;
}

struct PolyMaskData {
  BLI_bitmap *px;
  int width;
};

static void drw_select_mask_px_cb(int x, int x_end, int y, void *user_data)
{
  PolyMaskData *data = static_cast<PolyMaskData *>(user_data);
  BLI_bitmap *px = data->px;
  int i = (y * data->width) + x;
  do {
    BLI_BITMAP_ENABLE(px, i);
    i++;
  } while (++x != x_end);
}

uint *DRW_select_buffer_bitmap_from_poly(Depsgraph *depsgraph,
                                         ARegion *region,
                                         View3D *v3d,
                                         const Span<int2> poly,
                                         const rcti *rect,
                                         uint *r_bitmap_len)
{
  SELECTID_Context *select_ctx = DRW_select_engine_context_get();

  rcti rect_px = *rect;
  rect_px.xmax += 1;
  rect_px.ymax += 1;

  uint buf_len;
  uint *buf = DRW_select_buffer_read(depsgraph, region, v3d, &rect_px, &buf_len);
  if (buf == nullptr) {
    return nullptr;
  }

  BLI_bitmap *buf_mask = BLI_BITMAP_NEW(buf_len, __func__);

  PolyMaskData poly_mask_data;
  poly_mask_data.px = buf_mask;
  poly_mask_data.width = (rect->xmax - rect->xmin) + 1;

  BLI_bitmap_draw_2d_poly_v2i_n(rect_px.xmin,
                                rect_px.ymin,
                                rect_px.xmax,
                                rect_px.ymax,
                                poly,
                                drw_select_mask_px_cb,
                                &poly_mask_data);

  BLI_assert(select_ctx->max_index_drawn_len > 0);
  const uint bitmap_len = select_ctx->max_index_drawn_len - 1;

  BLI_bitmap *bitmap_buf = BLI_BITMAP_NEW(bitmap_len, __func__);
  const uint *buf_iter = buf;
  int i = 0;
  while (buf_len--) {
    const uint index = *buf_iter - 1;
    if (index < bitmap_len && BLI_BITMAP_TEST(buf_mask, i)) {
      BLI_BITMAP_ENABLE(bitmap_buf, index);
    }
    buf_iter++;
    i++;
  }
  MEM_delete(buf);
  MEM_delete(buf_mask);

  if (r_bitmap_len) {
    *r_bitmap_len = bitmap_len;
  }

  return bitmap_buf;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Find Single Select ID's
 *
 * Given a buffer of select ID's, find the a single select id.
 *
 * \{ */

uint DRW_select_buffer_sample_point(Depsgraph *depsgraph,
                                    ARegion *region,
                                    View3D *v3d,
                                    const int center[2])
{
  uint ret = 0;

  rcti rect{};
  rect.xmin = center[0];
  rect.xmax = center[0] + 1;
  rect.ymin = center[1];
  rect.ymax = center[1] + 1;

  uint buf_len;
  uint *buf = DRW_select_buffer_read(depsgraph, region, v3d, &rect, &buf_len);
  if (buf) {
    BLI_assert(0 != buf_len);
    ret = buf[0];
    MEM_delete(buf);
  }

  return ret;
}

struct SelectReadData {
  const void *val_ptr;
  uint id_min;
  uint id_max;
  uint r_index;
};

static bool select_buffer_test_fn(const void *__restrict value, void *__restrict userdata)
{
  SelectReadData *data = static_cast<SelectReadData *>(userdata);
  uint hit_id = *static_cast<uint *>(const_cast<void *>(value));
  if (hit_id && hit_id >= data->id_min && hit_id < data->id_max) {
    /* Start at 1 to confirm. */
    data->val_ptr = value;
    data->r_index = (hit_id - data->id_min) + 1;
    return true;
  }
  return false;
}

uint DRW_select_buffer_find_nearest_to_point(Depsgraph *depsgraph,
                                             ARegion *region,
                                             View3D *v3d,
                                             const int center[2],
                                             const uint id_min,
                                             const uint id_max,
                                             uint *dist)
{
  /* Create region around center (typically the mouse cursor).
   * This must be square and have an odd width. */

  rcti rect;
  BLI_rcti_init_pt_radius(&rect, center, *dist);
  rect.xmax += 1;
  rect.ymax += 1;

  int width = BLI_rcti_size_x(&rect);
  int height = width;

  /* Read from selection framebuffer. */

  uint buf_len;
  const uint *buf = DRW_select_buffer_read(depsgraph, region, v3d, &rect, &buf_len);

  if (buf == nullptr) {
    return 0;
  }

  const int shape[2] = {height, width};
  const int center_yx[2] = {(height - 1) / 2, (width - 1) / 2};
  SelectReadData data = {nullptr, id_min, id_max, 0};
  BLI_array_iter_spiral_square(buf, shape, center_yx, select_buffer_test_fn, &data);

  if (data.val_ptr) {
    size_t offset = (size_t(data.val_ptr) - size_t(buf)) / sizeof(*buf);
    int hit_x = offset % width;
    int hit_y = offset / width;
    *dist = uint(abs(hit_y - center_yx[0]) + abs(hit_x - center_yx[1]));
  }

  MEM_delete(buf);
  return data.r_index;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Object Utils
 * \{ */

bool DRW_select_buffer_elem_get(const uint sel_id,
                                uint &r_elem,
                                uint &r_base_index,
                                char &r_elem_type)
{
  SELECTID_Context *select_ctx = DRW_select_engine_context_get();

  for (const auto &item : select_ctx->elem_ranges.items()) {
    const ElemIndexRanges &ranges = item.value;
    Object *ob = item.key;
    if (!ranges.total.contains(sel_id)) {
      continue;
    }
    if (ranges.face.contains(sel_id)) {
      r_elem = sel_id - ranges.face.start();
      r_elem_type = SCE_SELECT_FACE;
      r_base_index = select_ctx->objects.first_index_of_try(ob);
      return r_base_index != -1;
    }
    if (ranges.edge.contains(sel_id)) {
      r_elem = sel_id - ranges.edge.start();
      r_elem_type = SCE_SELECT_EDGE;
      r_base_index = select_ctx->objects.first_index_of_try(ob);
      return r_base_index != -1;
    }
    if (ranges.vert.contains(sel_id)) {
      r_elem = sel_id - ranges.vert.start();
      r_elem_type = SCE_SELECT_VERTEX;
      r_base_index = select_ctx->objects.first_index_of_try(ob);
      return r_base_index != -1;
    }
  }
  return false;
}

uint DRW_select_buffer_context_offset_for_object_elem(Depsgraph *depsgraph,
                                                      Object *object,
                                                      char elem_type)
{
  SELECTID_Context *select_ctx = DRW_select_engine_context_get();

  Object *ob_eval = DEG_get_evaluated(depsgraph, object);

  const ElemIndexRanges base_ofs = select_ctx->elem_ranges.lookup_default(ob_eval,
                                                                          ElemIndexRanges{});

  if (elem_type == SCE_SELECT_VERTEX) {
    return base_ofs.vert.start();
  }
  if (elem_type == SCE_SELECT_EDGE) {
    return base_ofs.edge.start();
  }
  if (elem_type == SCE_SELECT_FACE) {
    return base_ofs.face.start();
  }
  BLI_assert(0);
  return 0;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Context
 * \{ */

void DRW_select_buffer_context_create(Depsgraph *depsgraph,
                                      const Span<Base *> bases,
                                      short select_mode)
{
  SELECTID_Context *select_ctx = DRW_select_engine_context_get();

  select_ctx->objects.reinitialize(bases.size());

  for (const int i : bases.index_range()) {
    Object *obj = bases[i]->object;
    select_ctx->objects[i] = DEG_get_evaluated(depsgraph, obj);
  }

  select_ctx->select_mode = select_mode;
  select_ctx->persmat = float4x4::zero();
}

/** \} */

}  // namespace blender
