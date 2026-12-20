/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup edmesh
 *
 * WEB (WebGPU) build only: CPU occlusion test for Solid-mode edit-mesh picking/box/lasso select
 * (the GPU select-ID buffer cannot be read back synchronously there). Header-only.
 */

#pragma once

#ifdef __EMSCRIPTEN__

#  include "BLI_math_matrix.hh"
#  include "BLI_math_vector.hh"
#  include "BLI_vector.hh"

#  include "BKE_editmesh.hh"
#  include "BKE_editmesh_bvh.hh"

#  include "DNA_object_types.h"

#  include "ED_view3d.hh"

namespace blender {

/* -------------------------------------------------------------------- */
/** \name Web: CPU occlusion for Solid-mode picking
 * \{ */

/** Faces adjacent to the tested element never occlude it. */
struct WebOccExclude {
  const BMVert *vert;
  const BMEdge *edge;
  const BMFace *face;
};

inline bool web_occ_face_filter(BMFace *f, void *user_data)
{
  const WebOccExclude *ex = static_cast<const WebOccExclude *>(user_data);
  if (ex->vert && BM_vert_in_face(const_cast<BMVert *>(ex->vert), f)) {
    return false;
  }
  if (ex->edge && BM_edge_in_face(const_cast<BMEdge *>(ex->edge), f)) {
    return false;
  }
  if (ex->face == f) {
    return false;
  }
  return true;
}

/** One BVH per edit-mode base, built per pick (cheap for modeling-sized meshes). */
struct WebOccl {
  struct Tree {
    BMBVHTree *bvh;
    float4x4 obmat;
    float4x4 obinv;
  };
  const ViewContext *vc;
  Vector<Tree> trees;

  WebOccl(const ViewContext *vc_, const Span<Object *> objects) : vc(vc_)
  {
    for (Object *ob : objects) {
      BMEditMesh *em = BKE_editmesh_from_object(ob);
      Tree t;
      t.bvh = em ? BKE_bmbvh_new_from_editmesh(em, BKE_editmesh_bmesh_get_for_write(ob), BMBVH_RESPECT_HIDDEN, nullptr, false) : nullptr;
      t.obmat = ob->object_to_world();
      t.obinv = math::invert(t.obmat);
      trees.append(t);
    }
  }
  ~WebOccl()
  {
    for (Tree &t : trees) {
      if (t.bvh) {
        BKE_bmbvh_free(t.bvh);
      }
    }
  }

  /** Is the object-space point \a co_obj of tree \a tree_i, drawn at \a screen_co, visible? */
  bool point_visible(const int tree_i,
                     const float3 &co_obj,
                     const float2 &screen_co,
                     const BMVert *vert,
                     const BMEdge *edge,
                     const BMFace *face = nullptr) const
  {
    float start[3], end[3];
    if (!ED_view3d_win_to_segment_clipped(
            vc->depsgraph, vc->region, vc->v3d, screen_co, start, end, true))
    {
      return true;
    }
    /* Nudge the start a hair into the element's own faces (towards their centres): an element
     * exactly behind another one (box seen along an axis, typical in ortho views) would be tested
     * with a ray through the occluder's corner/edge, which the triangle test misses (G6). */
    float3 co = co_obj;
    float3 inward(0.0f);
    float spread = 0.0f; /* mean distance to the face centres (local size) */
    int faces_num = 0;
    BMIter iter;
    BMFace *f;
    if (vert) {
      BM_ITER_ELEM (f, &iter, const_cast<BMVert *>(vert), BM_FACES_OF_VERT) {
        float c[3];
        BM_face_calc_center_median(f, c);
        inward += float3(c);
        spread += math::distance(float3(c), co_obj);
        faces_num++;
      }
    }
    else if (edge) {
      BM_ITER_ELEM (f, &iter, const_cast<BMEdge *>(edge), BM_FACES_OF_EDGE) {
        float c[3];
        BM_face_calc_center_median(f, c);
        inward += float3(c);
        spread += math::distance(float3(c), co_obj);
        faces_num++;
      }
    }
    if (faces_num) {
      const float3 to_centre = inward / float(faces_num) - co_obj;
      co += to_centre * 1e-3f;
      /* H86: also a hair inside the surface (against the normal). A vertex whose faces are all seen
       * edge-on (cube side in an axis ortho view) would otherwise slide along its own plane and miss
       * the front face it hides behind (inside a flat patch the centre offset above is ~0); desktop's depth buffer hides it. */
      float3 nor(0.0f);
      if (vert) {
        nor = float3(vert->no);
      }
      else if (edge) {
        nor = float3(edge->v1->no) + float3(edge->v2->no);
      }
      if (math::length(nor) > 1e-6f) {
        co -= math::normalize(nor) * (1e-3f * spread / float(faces_num));
      }
    }
    const float3 co_world = math::transform_point(trees[tree_i].obmat, co);
    const float3 to_eye = float3(start) - co_world;
    const float len = math::length(to_eye);
    if (len < 1e-9f) {
      return true;
    }
    /* Start a little off the surface so the element's own neighbourhood is not re-hit. Scaled by
     * the position, not by the distance to the clip start: that is hundreds of units in ortho views
     * and pushed the start 5-10 cm out, past the front of thin parts (G6). */
    const float3 origin_world = co_world +
                                to_eye * (1e-5f * (1.0f + math::length(co_world)) / len);
    const float3 eye_world = float3(start);

    for (const int i : trees.index_range()) {
      if (!trees[i].bvh) {
        continue;
      }
      const float3 o = math::transform_point(trees[i].obinv, origin_world);
      const float3 e = math::transform_point(trees[i].obinv, eye_world);
      float3 dir = e - o;
      float dist = math::length(dir);
      if (dist < 1e-9f) {
        continue;
      }
      dir /= dist;
      WebOccExclude ex = {i == tree_i ? vert : nullptr,
                          i == tree_i ? edge : nullptr,
                          i == tree_i ? face : nullptr};
      if (BKE_bmbvh_ray_cast_filter(
              trees[i].bvh, o, dir, 0.0f, &dist, nullptr, nullptr, web_occ_face_filter, &ex))
      {
        return false;
      }
    }
    return true;
  }

  /** The frontmost face under the cursor (all trees); sets \a r_tree. */
  BMFace *face_under_cursor(const float2 &mval, int &r_tree) const
  {
    float start[3], end[3];
    if (!ED_view3d_win_to_segment_clipped(
            vc->depsgraph, vc->region, vc->v3d, mval, start, end, true))
    {
      return nullptr;
    }
    BMFace *best = nullptr;
    float best_dist = FLT_MAX;
    for (const int i : trees.index_range()) {
      if (!trees[i].bvh) {
        continue;
      }
      const float3 o = math::transform_point(trees[i].obinv, float3(start));
      const float3 e = math::transform_point(trees[i].obinv, float3(end));
      float3 dir = e - o;
      const float len = math::length(dir);
      if (len < 1e-9f) {
        continue;
      }
      dir /= len;
      float dist = FLT_MAX;
      float3 hit;
      BMFace *f = BKE_bmbvh_ray_cast(trees[i].bvh, o, dir, 0.0f, &dist, hit, nullptr);
      if (f) {
        /* Compare in world space (object scale may differ between bases). */
        const float d = math::distance(math::transform_point(trees[i].obmat, hit),
                                       float3(start));
        if (d < best_dist) {
          best_dist = d;
          best = f;
          r_tree = i;
        }
      }
    }
    return best;
  }
};

/** \} */


}  // namespace blender

#endif /* __EMSCRIPTEN__ */
