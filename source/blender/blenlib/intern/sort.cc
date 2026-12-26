/* SPDX-FileCopyrightText: 2013 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup bli
 */

#include <cstdlib>

#include "BLI_sort.hh"

namespace blender {

#ifdef min /* For MSVC. */
#  undef min
#endif

/* Intentional null pointer subtraction warns with: CLANG 19.1.7. */
#ifdef __clang__
#  pragma clang diagnostic push
#  pragma clang diagnostic ignored "-Wnull-pointer-subtraction"
#endif

/* Maintained by FreeBSD. */
/* clang-format off */

/**
 * qsort, copied from FreeBSD source.
 * with only very minor edits, see:
 * http://github.com/freebsd/freebsd/blob/master/sys/libkern/qsort.c
 *
 * \note modified to use GLIBC argument order for callbacks.
 */
inline char *med3(char *a, char *b, char *c, BLI_sort_cmp_t cmp, void *thunk);
inline void  swapfunc(char *a, char *b, int n, int swaptype);

#define min(a, b)   (a) < (b) ? (a) : (b)
#define swapcode(TYPE, parmi, parmj, n)     \
{                                           \
  long i = (n) / sizeof(TYPE);            \
  TYPE *pi = (TYPE *) (parmi);            \
  TYPE *pj = (TYPE *) (parmj);            \
  do {                                    \
    TYPE    t = *pi;                    \
    *pi++ = *pj;                        \
    *pj++ = t;                          \
  } while (--i > 0);                      \
}
#define SWAPINIT(a, es) swaptype = ((char *)a - (char *)0) % sizeof(long) || \
  es % sizeof(long) ? 2 : es == sizeof(long)? 0 : 1;

inline void swapfunc(char *a, char *b, int n, int swaptype)
{
  if (swaptype <= 1)
    swapcode(long, a, b, n)
  else
    swapcode(char, a, b, n)
}

#define swap(a, b)                  \
  if (swaptype == 0) {            \
    long t = *(long *)(a);      \
    *(long *)(a) = *(long *)(b);\
    *(long *)(b) = t;           \
  } else                          \
    swapfunc(a, b, es, swaptype)

#define vecswap(a, b, n)    if ((n) > 0) swapfunc(a, b, n, swaptype)
#define CMP(t, x, y) (cmp((x), (y), (t)))

inline char *med3(char *a, char *b, char *c, BLI_sort_cmp_t cmp, void *thunk)
{
  return  CMP(thunk, a, b) < 0 ?
         (CMP(thunk, b, c) < 0 ? b : (CMP(thunk, a, c) < 0 ? c : a )) :
         (CMP(thunk, b, c) > 0 ? b : (CMP(thunk, a, c) < 0 ? a : c ));
}

void BLI_qsort_r(void *a, size_t n, size_t es, BLI_sort_cmp_t cmp, void *thunk)
{
  char *pa, *pb, *pc, *pd, *pl, *pm, *pn;
  int d, r, swaptype, swap_cnt;

loop:
  SWAPINIT(a, es);
  swap_cnt = 0;
  if (n < 7) {
    for (pm = static_cast<char *>(a) + es; pm < static_cast<char *>(a) + n * es; pm += es) {
      for (pl = pm;
           pl > static_cast<char *>(a) && CMP(thunk, pl - es, pl) > 0;
           pl -= es)
      {
        swap(pl, pl - es);
      }
    }
    return;
  }
  pm = static_cast<char *>(a) + (n / 2) * es;
  if (n > 7) {
    pl = static_cast<char *>(a);
    pn = static_cast<char *>(a) + (n - 1) * es;
    if (n > 40) {
      d = (n / 8) * es;
      pl = med3(pl, pl + d, pl + 2 * d, cmp, thunk);
      pm = med3(pm - d, pm, pm + d, cmp, thunk);
      pn = med3(pn - 2 * d, pn - d, pn, cmp, thunk);
    }
    pm = med3(pl, pm, pn, cmp, thunk);
  }
  swap((char *)a, pm);
  pa = pb = static_cast<char *>(a) + es;

  pc = pd = static_cast<char *>(a) + (n - 1) * es;
  for (;;) {
    while (pb <= pc && (r = CMP(thunk, pb, a)) <= 0) {
      if (r == 0) {
        swap_cnt = 1;
        swap(pa, pb);
        pa += es;
      }
      pb += es;
    }
    while (pb <= pc && (r = CMP(thunk, pc, a)) >= 0) {
      if (r == 0) {
        swap_cnt = 1;
        swap(pc, pd);
        pd -= es;
      }
      pc -= es;
    }
    if (pb > pc) {
      break;
    }
    swap(pb, pc);
    swap_cnt = 1;
    pb += es;
    pc -= es;
  }
  if (swap_cnt == 0) {  /* Switch to insertion sort */
    for (pm = static_cast<char *>(a) + es; pm < static_cast<char *>(a) + n * es; pm += es) {
      for (pl = pm;
           pl > static_cast<char *>(a) && CMP(thunk, pl - es, pl) > 0;
           pl -= es)
      {
        swap(pl, pl - es);
      }
    }
    return;
  }

  pn = static_cast<char *>(a) + n * es;
  r = min(pa - (char *)a, pb - pa);
  vecswap((char *)a, pb - r, r);
  r = min(pd - pc, pn - pd - es);
  vecswap(pb, pn - r, r);
  if ((r = pb - pa) > es) {
    BLI_qsort_r(a, r / es, es, cmp, thunk);
  }
  if ((r = pd - pc) > es) {
    /* Iterate rather than recurse to save stack space */
    a = pn - r;
    n = r / es;
    goto loop;
  }
}

/* clang-format on */

#ifdef __clang__
#  pragma clang diagnostic pop
#endif

}  // namespace blender

#ifdef __EMSCRIPTEN__
/* The `qsort` of musl (smooth sort) orders equal elements differently than the desktop builds, tools
 * whose result depends on that (Loop to Region, Weighted Normal, packing of UV islands of the same
 * size, ...) gave another result. This is the merge sort of GLIBC, comparison by comparison; it
 * replaces the one of libc for the whole program. */

#  include <cstring>

namespace {

struct MergeSort {
  size_t size;
  int (*cmp)(const void *, const void *);
  char *tmp;

  template<size_t ConstSize> void sort(char *base, const size_t num) const
  {
    if (num <= 1) {
      return;
    }
    const size_t s = ConstSize ? ConstSize : this->size;
    size_t n1 = num / 2;
    size_t n2 = num - n1;
    char *b1 = base;
    char *b2 = base + n1 * s;
    this->sort<ConstSize>(b1, n1);
    this->sort<ConstSize>(b2, n2);
    char *dst = this->tmp;
    while (n1 > 0 && n2 > 0) {
      if (this->cmp(b1, b2) <= 0) {
        memcpy(dst, b1, s);
        b1 += s;
        n1--;
      }
      else {
        memcpy(dst, b2, s);
        b2 += s;
        n2--;
      }
      dst += s;
    }
    if (n1 > 0) {
      memcpy(dst, b1, n1 * s);
    }
    memcpy(base, this->tmp, (num - n2) * s);
  }
};

int cmp_without_thunk(const void *a, const void *b, void *cmp)
{
  return reinterpret_cast<int (*)(const void *, const void *)>(cmp)(a, b);
}

}  // namespace

extern "C" void qsort(void *base,
                      size_t num,
                      size_t size,
                      int (*cmp)(const void *, const void *))
{
  if (num <= 1 || size == 0) {
    return;
  }
  char stack_buffer[1024];
  char *tmp = stack_buffer;
  if (num > sizeof(stack_buffer) / size) {
    tmp = num <= SIZE_MAX / size ? static_cast<char *>(malloc(num * size)) : nullptr;
    if (tmp == nullptr) {
      blender::BLI_qsort_r(base, num, size, cmp_without_thunk, reinterpret_cast<void *>(cmp));
      return;
    }
  }
  const MergeSort sorter = {size, cmp, tmp};
  char *data = static_cast<char *>(base);
  switch (size) {
    case 4:
      sorter.sort<4>(data, num);
      break;
    case 8:
      sorter.sort<8>(data, num);
      break;
    case 12:
      sorter.sort<12>(data, num);
      break;
    case 16:
      sorter.sort<16>(data, num);
      break;
    default:
      sorter.sort<0>(data, num);
      break;
  }
  if (tmp != stack_buffer) {
    free(tmp);
  }
}
#endif /* __EMSCRIPTEN__ */
