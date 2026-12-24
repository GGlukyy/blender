/* SPDX-FileCopyrightText: 2021 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup draw
 */

#include "BLI_math_geom.hh"
#include "BLI_string.hh"

#include "BKE_attribute.hh"
#include "BKE_attribute_legacy_convert.hh"
#include "BKE_attribute_math.hh"
#include "BKE_editmesh.hh"
#include "BKE_mesh.hh"

#include "attribute_convert.hh"
#include "draw_attributes.hh"
#include "draw_subdivision.hh"
#include "extract_mesh.hh"

#include "GPU_material.hh"
#include "GPU_vertex_buffer.hh"

namespace blender::draw {

/* ---------------------------------------------------------------------- */
/** \name Extract Attributes
 * \{ */

static GPUVertFormat attribute_vbo_format(const MeshRenderData &mr,
                                          const StringRef name,
                                          const bke::AttrType type)
{
  char attr_name[32], attr_safe_name[GPU_MAX_SAFE_ATTR_NAME];
  GPU_vertformat_safe_attr_name(name, attr_safe_name, GPU_MAX_SAFE_ATTR_NAME);
  /* Attributes use auto-name. */
  SNPRINTF(attr_name, "a%s", attr_safe_name);

  GPUVertFormat format = init_format_for_attribute(type, attr_name);
  GPU_vertformat_deinterleave(&format);

  if (mr.active_color_name && name == mr.active_color_name) {
    GPU_vertformat_alias_add(&format, "ac");
  }
  if (mr.default_color_name && name == mr.default_color_name) {
    GPU_vertformat_alias_add(&format, "c");
  }
  return format;
}

static gpu::VertBufPtr vbo_create(const GPUVertFormat &format, const int size)
{
  gpu::VertBufPtr vbo = gpu::VertBufPtr(GPU_vertbuf_create_with_format(format));
  GPU_vertbuf_data_alloc(*vbo, size);
  return vbo;
}

static int domain_size(const MeshRenderData &mr, const bke::AttrDomain domain)
{
  switch (domain) {
    case bke::AttrDomain::Point:
      return mr.verts_num;
    case bke::AttrDomain::Edge:
      return mr.edges_num;
    case bke::AttrDomain::Face:
      return mr.faces_num;
    case bke::AttrDomain::Corner:
      return mr.corners_num;
    default:
      BLI_assert_unreachable();
      return 0;
  }
}

/**
 * Copy values from vertices, edges, or faces to face corners on the GPU.
 * \param src: A value for every element in \a domain, with the given format.
 */
static gpu::VertBufPtr copy_to_corners_gpu(const MeshRenderData &mr,
                                           MeshBufferCache &cache,
                                           const bke::AttrDomain domain,
                                           gpu::VertBuf &src,
                                           const GPUVertFormat &format)
{
  gpu::VertBufPtr vbo = gpu::VertBufPtr(GPU_vertbuf_create_on_device(format, mr.corners_num));
  switch (domain) {
    case bke::AttrDomain::Point:
      gather_vert_to_corner_gpu(mr, cache, src, *vbo);
      break;
    case bke::AttrDomain::Edge:
      gather_edge_to_corner_gpu(mr, cache, src, *vbo);
      break;
    case bke::AttrDomain::Face:
      scatter_face_to_corner_gpu(mr, cache, src, *vbo);
      break;
    default:
      BLI_assert_unreachable();
  }
  return vbo;
}

/** Convert BMesh attribute values to the GPU format, in the index order of their domain. */
static void extract_data_bmesh(const MeshRenderData &mr,
                               const BMDataLayerLookup &attr,
                               gpu::VertBuf &vbo)
{
  BMesh &bm = *mr.bm;
  bke::attribute_math::to_static_type(attr.type, [&]<typename T>() {
    using Converter = AttributeConverter<T>;
    using VBOType = typename Converter::VBOType;
    if constexpr (!std::is_void_v<VBOType>) {
      MutableSpan data = vbo.data<VBOType>();
      const auto convert = [&](const BMHeader &head) {
        return Converter::convert(*static_cast<const T *>(POINTER_OFFSET(head.data, attr.offset)));
      };
      switch (attr.domain) {
        case bke::AttrDomain::Point:
          threading::parallel_for(IndexRange(bm.totvert), 4096, [&](const IndexRange range) {
            for (const int i : range) {
              data[i] = convert(BM_vert_at_index(&bm, i)->head);
            }
          });
          break;
        case bke::AttrDomain::Edge:
          threading::parallel_for(IndexRange(bm.totedge), 4096, [&](const IndexRange range) {
            for (const int i : range) {
              data[i] = convert(BM_edge_at_index(&bm, i)->head);
            }
          });
          break;
        case bke::AttrDomain::Face:
          threading::parallel_for(IndexRange(bm.totface), 4096, [&](const IndexRange range) {
            for (const int i : range) {
              data[i] = convert(BM_face_at_index(&bm, i)->head);
            }
          });
          break;
        case bke::AttrDomain::Corner:
          threading::parallel_for(IndexRange(bm.totface), 2048, [&](const IndexRange range) {
            for (const int face_index : range) {
              const BMFace &face = *BM_face_at_index(&bm, face_index);
              const BMLoop *loop = BM_FACE_FIRST_LOOP(&face);
              for ([[maybe_unused]] const int i : IndexRange(face.len)) {
                data[BM_elem_index_get(loop)] = convert(loop->head);
                loop = loop->next;
              }
            }
          });
          break;
        default:
          BLI_assert_unreachable();
      }
    }
  });
}

static gpu::VertBufPtr extract_attribute_data(const MeshRenderData &mr,
                                              MeshBufferCache &cache,
                                              const BMDataLayerLookup &attr,
                                              const GPUVertFormat &format)
{
  gpu::VertBufPtr src = vbo_create(format, domain_size(mr, attr.domain));
  extract_data_bmesh(mr, attr, *src);
  if (attr.domain == bke::AttrDomain::Corner) {
    return src;
  }
  return copy_to_corners_gpu(mr, cache, attr.domain, *src, format);
}

static gpu::VertBufPtr extract_attribute_data(const MeshRenderData &mr,
                                              MeshBufferCache &cache,
                                              const bke::GAttributeReader &attr,
                                              const GPUVertFormat &format)
{
  if (attr.varray.is_single()) {
    gpu::VertBufPtr vbo = vbo_create(format, mr.corners_num);
    bke::attribute_math::to_static_type(attr.varray.type(), [&]<typename T>() {
      const VArray<T> &src = attr.varray.typed<T>();
      if constexpr (!std::is_void_v<typename AttributeConverter<T>::VBOType>) {
        using Converter = AttributeConverter<T>;
        using VBOType = typename Converter::VBOType;
        MutableSpan data = vbo->data<VBOType>();
        data.fill(Converter::convert(src.get_internal_single()));
      }
    });
    return vbo;
  }
  gpu::VertBufPtr src = vbo_create(format, domain_size(mr, attr.domain));
  vertbuf_data_extract_direct(GVArraySpan(*attr), *src);
  if (attr.domain == bke::AttrDomain::Corner) {
    return src;
  }
  return copy_to_corners_gpu(mr, cache, attr.domain, *src, format);
}

/**
 * #GPU_TRIANGLE_CORNER_ATTR: every corner gets one of three colors so that all triangles of its face have all three. Interpolated
 * over a triangle they are its barycentric coordinates (in any order), which WebGPU does not have.
 */
static void triangle_corner_colors(const Span<int3> tris, const int corner_start, MutableSpan<int8_t> colors)
{
  colors.fill(-1);
  /* The triangles of a face touch each other at edges: start with one, go on with those that have one corner left. */
  bool changed = true;
  bool first = true;
  while (changed) {
    changed = false;
    for (const int3 &tri : tris) {
      int8_t *c[3] = {&colors[tri[0] - corner_start], &colors[tri[1] - corner_start], &colors[tri[2] - corner_start]};
      const int missing = (*c[0] < 0) + (*c[1] < 0) + (*c[2] < 0);
      if (first) {
        *c[0] = 0;
        *c[1] = 1;
        *c[2] = 2;
        first = false;
        changed = true;
      }
      else if (missing == 1) {
        for (const int i : IndexRange(3)) {
          if (*c[i] < 0) {
            *c[i] = 3 - *c[(i + 1) % 3] - *c[(i + 2) % 3];
          }
        }
        changed = true;
      }
    }
  }
}

static uint32_t triangle_corner_color_to_vbo(const int8_t color)
{
  return 0xFF000000u | (0xFFu << (8 * std::max<int>(color, 0)));
}

static gpu::VertBufPtr extract_triangle_corners(const MeshRenderData &mr, const DRWSubdivCache *subdiv_cache)
{
  char attr_name[32], attr_safe_name[GPU_MAX_SAFE_ATTR_NAME];
  GPU_vertformat_safe_attr_name(GPU_TRIANGLE_CORNER_ATTR, attr_safe_name, GPU_MAX_SAFE_ATTR_NAME);
  SNPRINTF(attr_name, "a%s", attr_safe_name);
  const GPUVertFormat format = GPU_vertformat_from_attribute(attr_name, gpu::VertAttrType::UNORM_8_8_8_8);
  if (subdiv_cache) {
    gpu::VertBufPtr vbo = vbo_create(format, subdiv_cache->num_subdiv_loops);
    MutableSpan<uint32_t> data = vbo->data<uint32_t>();
    threading::parallel_for(data.index_range(), 65536, [&](const IndexRange range) {
      for (const int64_t i : range) {
        /* Quads, the triangles are (0, 1, 2) and (0, 2, 3). */
        const int8_t colors[4] = {0, 1, 2, 1};
        data[i] = triangle_corner_color_to_vbo(colors[i % 4]);
      }
    });
    return vbo;
  }
  gpu::VertBufPtr vbo = vbo_create(format, mr.corners_num);
  MutableSpan<uint32_t> data = vbo->data<uint32_t>();
  threading::parallel_for(IndexRange(mr.faces_num), 2048, [&](const IndexRange range) {
    Vector<int8_t, 64> colors;
    Vector<int3, 64> bm_tris;
    for (const int face_index : range) {
      IndexRange corners;
      Span<int3> tris;
      if (mr.extract_type == MeshExtractType::BMesh) {
        const BMFace &face = *BM_face_at_index(mr.bm, face_index);
        corners = IndexRange(BM_elem_index_get(BM_FACE_FIRST_LOOP(&face)), face.len);
        bm_tris.clear();
        for (const std::array<BMLoop *, 3> &tri :
             mr.edit_bmesh->looptris.as_span().slice(poly_to_tri_count(face_index, corners.start()), face.len - 2))
        {
          bm_tris.append(int3(BM_elem_index_get(tri[0]), BM_elem_index_get(tri[1]), BM_elem_index_get(tri[2])));
        }
        tris = bm_tris;
      }
      else {
        corners = mr.faces[face_index];
        tris = mr.mesh->corner_tris().slice(poly_to_tri_count(face_index, corners.start()), corners.size() - 2);
      }
      colors.resize(corners.size());
      triangle_corner_colors(tris, corners.start(), colors);
      for (const int i : colors.index_range()) {
        data[corners[i]] = triangle_corner_color_to_vbo(colors[i]);
      }
    }
  });
  return vbo;
}

gpu::VertBufPtr extract_attribute(const MeshRenderData &mr,
                                  MeshBufferCache &cache,
                                  const StringRef name)
{
  if (name == GPU_TRIANGLE_CORNER_ATTR) {
    return extract_triangle_corners(mr, nullptr);
  }
  if (mr.extract_type == MeshExtractType::BMesh) {
    const BMDataLayerLookup attr = BM_data_layer_lookup(*mr.bm, name);
    if (!attr) {
      return {};
    }
    return extract_attribute_data(mr, cache, attr, attribute_vbo_format(mr, name, attr.type));
  }
  const bke::AttributeAccessor attributes = mr.mesh->attributes();
  const bke::GAttributeReader attr = attributes.lookup(name);
  if (!attr) {
    return {};
  }
  const bke::AttrType type = bke::cpp_type_to_attribute_type(attr.varray.type());
  return extract_attribute_data(mr, cache, attr, attribute_vbo_format(mr, name, type));
}

gpu::VertBufPtr extract_attribute_subdiv(const MeshRenderData &mr,
                                         MeshBufferCache &cache,
                                         const DRWSubdivCache &subdiv_cache,
                                         const StringRef name)
{
  BLI_assert(mr.corners_num == subdiv_cache.mesh->corners_num);
  if (name == GPU_TRIANGLE_CORNER_ATTR) {
    return extract_triangle_corners(mr, &subdiv_cache);
  }

  /* Extract the attribute on the coarse face corners, to be interpolated to the subdivided face
   * corners. The compute shader only expects floats. */
  gpu::VertBufPtr coarse_vbo;
  bke::AttrType type;
  if (mr.extract_type == MeshExtractType::BMesh) {
    const BMDataLayerLookup attr = BM_data_layer_lookup(*mr.bm, name);
    if (!attr) {
      return {};
    }
    type = attr.type;
    coarse_vbo = extract_attribute_data(mr, cache, attr, init_format_for_attribute(type, "data"));
  }
  else {
    const bke::AttributeAccessor attributes = mr.mesh->attributes();
    const bke::GAttributeReader attr = attributes.lookup(name);
    if (!attr) {
      return {};
    }
    type = bke::cpp_type_to_attribute_type(attr.varray.type());
    coarse_vbo = extract_attribute_data(mr, cache, attr, init_format_for_attribute(type, "data"));
  }

  gpu::VertBufPtr vbo = gpu::VertBufPtr(GPU_vertbuf_create_on_device(
      attribute_vbo_format(mr, name, type), subdiv_cache.num_subdiv_loops));

  bke::attribute_math::to_static_type(type, [&]<typename T>() {
    using Converter = AttributeConverter<T>;
    if constexpr (!std::is_void_v<typename Converter::VBOType>) {
      draw_subdiv_interp_custom_data(subdiv_cache,
                                     *coarse_vbo,
                                     *vbo,
                                     Converter::gpu_component_type,
                                     Converter::gpu_component_len,
                                     0);
    }
  });

  return vbo;
}

gpu::VertBufPtr extract_attr_viewer(const MeshRenderData &mr, MeshBufferCache &cache)
{
  static const GPUVertFormat format = GPU_vertformat_from_attribute(
      "attribute_value", gpu::VertAttrType::SFLOAT_32_32_32_32);
  if (mr.corners_num == 0) {
    /* Domain interpolation can fail with empty domains. */
    return vbo_create(format, 0);
  }
  const StringRefNull attr_name = ".viewer";
  const bke::AttributeAccessor attributes = mr.mesh->attributes();
  bke::GAttributeReader attr = attributes.lookup(
      attr_name, std::nullopt, bke::AttrType::ColorFloat);

  /* The GPU edge to corner gather only uses one edge per corner. Interpolate on the CPU instead,
   * mixing both face edges adjacent to each corner, so the value shows along the edge. */
  if (attr && attr.domain == bke::AttrDomain::Edge) {
    attr = attributes.lookup(attr_name, bke::AttrDomain::Corner, bke::AttrType::ColorFloat);
  }

  return extract_attribute_data(mr, cache, attr, format);
}

/** \} */

}  // namespace blender::draw
