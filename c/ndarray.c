/* ndarray.c — 浮点数组的内核。整个库只通过这里碰 CPU 密集的循环。
 *
 * 数组在 Vela 侧是一个 record:
 *   ( data: List(Float), shape: List(Int) )
 * data 是行优先的扁平缓冲, shape 是每一维的长度。这个文件不认识 record 的
 * 类型名, 只认字段名 data / shape —— 构造和校验都在 src/ndarray.vela 里,
 * 这里的东西只负责"给定两个形状怎么逐元素算"。
 *
 * 约定:
 *   - 任何函数失败都 vela_set_error 然后返回 NULL (调用方会变成诊断)
 *   - 形状不合法 (广播不了、维度不对) 一律报错, 不猜
 *   - 浮点算术按 IEEE: 除以零给 inf/nan, 和 Vela 自己的浮点语义一致
 */

#include "vela.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

VELA_DEFINE_API();

#define NP_MAX_RANK 8

/* ---------------- 读一个 Array ---------------- */

/* 读 shape 字段。返回秩, 失败返回 -1 (已经 set_error)。 */
static int nd_read_shape(const vela_value* a, long* dims) {
  const vela_value* sh;
  size_t i, n;
  if (!a || vela_tag_of(a) != VELA_TAG_RECORD) {
    vela_set_error("ndarray: expected an array (a record with data and shape)");
    return -1;
  }
  sh = vela_field(a, "shape");
  if (!sh || vela_tag_of(sh) != VELA_TAG_LIST) {
    vela_set_error("ndarray: array has no shape field");
    return -1;
  }
  n = vela_len(sh);
  if (n > NP_MAX_RANK) {
    vela_set_error("ndarray: rank exceeds the supported maximum");
    return -1;
  }
  for (i = 0; i < n; ++i) {
    int64_t d = 0;
    if (!vela_int_fits(vela_at(sh, i), &d) || d < 0) {
      vela_set_error("ndarray: shape entries must be non-negative integers");
      return -1;
    }
    dims[i] = (long)d;
  }
  return (int)n;
}

static size_t nd_total(const long* dims, int rank) {
  size_t n = 1;
  int i;
  for (i = 0; i < rank; ++i) n *= (size_t)dims[i];
  return n;
}

static void nd_strides(const long* dims, int rank, long* strides) {
  long k = 1;
  int i;
  for (i = rank - 1; i >= 0; --i) {
    strides[i] = k;
    k *= dims[i];
  }
}

/* 读 data 字段成 double 数组。n 由形状算出来, 和 data 长度对不上就是坏了。 */
static double* nd_read_data(const vela_value* a, size_t n) {
  const vela_value* d;
  double* out;
  size_t i;
  d = vela_field(a, "data");
  if (!d || vela_tag_of(d) != VELA_TAG_LIST) {
    vela_set_error("ndarray: array has no data field");
    return NULL;
  }
  if (vela_len(d) != n) {
    vela_set_error("ndarray: data length does not match shape");
    return NULL;
  }
  out = (double*)malloc((n ? n : 1) * sizeof(double));
  if (!out) {
    vela_set_error("ndarray: out of memory");
    return NULL;
  }
  for (i = 0; i < n; ++i) out[i] = vela_float(vela_at(d, i));
  return out;
}

/* 造一个 Array record。名字的顺序和 Vela 侧的类型声明一致: data, shape。 */
static vela_value* nd_result(const double* vals, size_t n, const long* dims,
                             int rank) {
  const vela_value** items;
  const vela_value** sh_items;
  vela_value* dlist;
  vela_value* slist;
  const char* names[2] = {"data", "shape"};
  const vela_value* fields[2];
  size_t i;
  items = (const vela_value**)malloc((n ? n : 1) * sizeof *items);
  if (!items) {
    vela_set_error("ndarray: out of memory");
    return NULL;
  }
  for (i = 0; i < n; ++i) items[i] = vela_mk_float(vals[i]);
  dlist = vela_mk_list(items, n);
  free(items);
  sh_items = (const vela_value**)malloc(
      ((size_t)rank ? (size_t)rank : 1) * sizeof *sh_items);
  if (!sh_items) {
    vela_set_error("ndarray: out of memory");
    return NULL;
  }
  for (i = 0; i < (size_t)rank; ++i) sh_items[i] = vela_mk_int(dims[i]);
  slist = vela_mk_list(sh_items, (size_t)rank);
  free(sh_items);
  fields[0] = dlist;
  fields[1] = slist;
  return vela_mk_record(names, fields, 2);
}

/* ---------------- 逐元素二元运算 + 广播 ---------------- */

enum { NP_ADD = 0, NP_SUB = 1, NP_MUL = 2, NP_DIV = 3 };

static vela_value* nd_binary(const vela_value* av, const vela_value* bv, int op) {
  long ad[NP_MAX_RANK], bd[NP_MAX_RANK], od[NP_MAX_RANK];
  long astr[NP_MAX_RANK], bstr[NP_MAX_RANK];
  long asr[NP_MAX_RANK], bsr[NP_MAX_RANK];
  int ra, rb, r, i;
  size_t na, nb, no, p, rem, ia, ib;
  double *a, *b, *out;

  ra = nd_read_shape(av, ad);
  if (ra < 0) return NULL;
  rb = nd_read_shape(bv, bd);
  if (rb < 0) return NULL;
  r = ra > rb ? ra : rb;

  /* 从右往左对齐: 缺的维当 1, 1 可以撑到对方那一维。 */
  for (i = 0; i < r; ++i) {
    const long da = (i < r - ra) ? 1 : ad[i - (r - ra)];
    const long db = (i < r - rb) ? 1 : bd[i - (r - rb)];
    if (da == db) od[i] = da;
    else if (da == 1) od[i] = db;
    else if (db == 1) od[i] = da;
    else {
      vela_set_error("ndarray: shapes are not broadcastable");
      return NULL;
    }
  }

  nd_strides(ad, ra, astr);
  nd_strides(bd, rb, bstr);
  for (i = 0; i < r; ++i) {
    const int ka = i - (r - ra);
    const int kb = i - (r - rb);
    asr[i] = (ka < 0) ? 0 : (ad[ka] == 1 ? 0 : astr[ka]);
    bsr[i] = (kb < 0) ? 0 : (bd[kb] == 1 ? 0 : bstr[kb]);
  }

  na = nd_total(ad, ra);
  nb = nd_total(bd, rb);
  no = nd_total(od, r);
  a = nd_read_data(av, na);
  if (!a) return NULL;
  b = nd_read_data(bv, nb);
  if (!b) {
    free(a);
    return NULL;
  }
  out = (double*)malloc((no ? no : 1) * sizeof(double));
  if (!out) {
    free(a);
    free(b);
    vela_set_error("ndarray: out of memory");
    return NULL;
  }

  for (p = 0; p < no; ++p) {
    rem = p;
    ia = 0;
    ib = 0;
    for (i = r - 1; i >= 0; --i) {
      const size_t c = rem % (size_t)od[i];
      rem /= (size_t)od[i];
      ia += c * (size_t)asr[i];
      ib += c * (size_t)bsr[i];
    }
    switch (op) {
      case NP_ADD: out[p] = a[ia] + b[ib]; break;
      case NP_SUB: out[p] = a[ia] - b[ib]; break;
      case NP_MUL: out[p] = a[ia] * b[ib]; break;
      default:     out[p] = a[ia] / b[ib]; break;
    }
  }
  free(a);
  free(b);
  {
    vela_value* res = nd_result(out, no, od, r);
    free(out);
    return res;
  }
}

VELA_FN(vela_nd_add) { return nd_binary(ARG(0), ARG(1), NP_ADD); }
VELA_FN(vela_nd_sub) { return nd_binary(ARG(0), ARG(1), NP_SUB); }
VELA_FN(vela_nd_mul) { return nd_binary(ARG(0), ARG(1), NP_MUL); }
VELA_FN(vela_nd_div) { return nd_binary(ARG(0), ARG(1), NP_DIV); }

/* ---------------- 逐元素一元运算 ---------------- */

enum { NP_NEG = 0, NP_ABS = 1, NP_SQRT = 2, NP_EXP = 3, NP_LOG = 4 };

static vela_value* nd_unary(const vela_value* av, int op) {
  long ad[NP_MAX_RANK];
  int r;
  size_t n, i;
  double *a, *out;

  r = nd_read_shape(av, ad);
  if (r < 0) return NULL;
  n = nd_total(ad, r);
  a = nd_read_data(av, n);
  if (!a) return NULL;
  out = (double*)malloc((n ? n : 1) * sizeof(double));
  if (!out) {
    free(a);
    vela_set_error("ndarray: out of memory");
    return NULL;
  }
  for (i = 0; i < n; ++i) {
    switch (op) {
      case NP_NEG:  out[i] = -a[i]; break;
      case NP_ABS:  out[i] = fabs(a[i]); break;
      case NP_SQRT: out[i] = sqrt(a[i]); break;
      case NP_EXP:  out[i] = exp(a[i]); break;
      default:      out[i] = log(a[i]); break;
    }
  }
  free(a);
  {
    vela_value* res = nd_result(out, n, ad, r);
    free(out);
    return res;
  }
}

VELA_FN(vela_nd_neg)  { return nd_unary(ARG(0), NP_NEG); }
VELA_FN(vela_nd_abs)  { return nd_unary(ARG(0), NP_ABS); }
VELA_FN(vela_nd_sqrt) { return nd_unary(ARG(0), NP_SQRT); }
VELA_FN(vela_nd_exp)  { return nd_unary(ARG(0), NP_EXP); }
VELA_FN(vela_nd_log)  { return nd_unary(ARG(0), NP_LOG); }

/* ---------------- 整体归约 ---------------- */

static int nd_reduce_all_values(const vela_value* av, double* out, int is_max,
                                int is_arg) {
  long ad[NP_MAX_RANK];
  int r;
  size_t n, i;
  double* a;
  double best = 0;
  size_t at_i = 0;

  r = nd_read_shape(av, ad);
  if (r < 0) return 0;
  n = nd_total(ad, r);
  if (n == 0) {
    vela_set_error("ndarray: cannot reduce an empty array");
    return 0;
  }
  a = nd_read_data(av, n);
  if (!a) return 0;
  best = a[0];
  for (i = 1; i < n; ++i) {
    if (is_max ? (a[i] > best) : (a[i] < best)) {
      best = a[i];
      at_i = i;
    }
  }
  free(a);
  *out = is_arg ? (double)at_i : best;
  return 1;
}

VELA_FN(vela_nd_max) { double v; return nd_reduce_all_values(ARG(0), &v, 1, 0) ? vela_mk_float(v) : NULL; }
VELA_FN(vela_nd_min) { double v; return nd_reduce_all_values(ARG(0), &v, 0, 0) ? vela_mk_float(v) : NULL; }
VELA_FN(vela_nd_argmax) { double v; return nd_reduce_all_values(ARG(0), &v, 1, 1) ? vela_mk_int((int64_t)v) : NULL; }
VELA_FN(vela_nd_argmin) { double v; return nd_reduce_all_values(ARG(0), &v, 0, 1) ? vela_mk_int((int64_t)v) : NULL; }

static vela_value* nd_reduce_sum(const vela_value* av, int mean) {
  long ad[NP_MAX_RANK];
  int r;
  size_t n, i;
  double* a;
  double s = 0;

  r = nd_read_shape(av, ad);
  if (r < 0) return NULL;
  n = nd_total(ad, r);
  a = nd_read_data(av, n);
  if (!a) return NULL;
  for (i = 0; i < n; ++i) s += a[i];
  free(a);
  if (mean) {
    if (n == 0) {
      vela_set_error("ndarray: cannot average an empty array");
      return NULL;
    }
    s /= (double)n;
  }
  return vela_mk_float(s);
}

VELA_FN(vela_nd_sum)  { return nd_reduce_sum(ARG(0), 0); }
VELA_FN(vela_nd_mean) { return nd_reduce_sum(ARG(0), 1); }

/* ---------------- 沿一条轴归约 ---------------- */

enum { NP_RSUM = 0, NP_RMEAN, NP_RMAX, NP_RMIN, NP_RARGMAX, NP_RARGMIN };

static vela_value* nd_reduce_axis(const vela_value* av, int64_t axis64, int op) {
  long ad[NP_MAX_RANK], od[NP_MAX_RANK], astr[NP_MAX_RANK], ostr[NP_MAX_RANK];
  int r, axis, d, od_rank;
  size_t n, on, p, i;
  double *a, *out;
  double* best;
  int axis_dim;

  r = nd_read_shape(av, ad);
  if (r < 0) return NULL;
  if (axis64 < 0) axis64 += r;
  if (axis64 < 0 || axis64 >= r) {
    vela_set_error("ndarray: axis out of range");
    return NULL;
  }
  axis = (int)axis64;
  if (ad[axis] == 0) {
    vela_set_error("ndarray: cannot reduce along an empty axis");
    return NULL;
  }
  axis_dim = (int)ad[axis];

  od_rank = r - 1;
  for (d = 0, i = 0; d < r; ++d)
    if (d != axis) od[i++] = ad[d];
  nd_strides(ad, r, astr);
  nd_strides(od, od_rank, ostr);

  n = nd_total(ad, r);
  on = nd_total(od, od_rank);
  a = nd_read_data(av, n);
  if (!a) return NULL;
  out = (double*)malloc((on ? on : 1) * sizeof(double));
  best = (double*)malloc((on ? on : 1) * sizeof(double));
  if (!out || !best) {
    free(a);
    free(out);
    free(best);
    vela_set_error("ndarray: out of memory");
    return NULL;
  }
  for (p = 0; p < on; ++p) {
    out[p] = (op == NP_RSUM || op == NP_RMEAN) ? 0.0 : 0.0;
    best[p] = 0.0;
  }

  for (p = 0; p < n; ++p) {
    size_t rem = p, oidx = 0;
    int odi = 0;
    long coord[NP_MAX_RANK];
    for (d = r - 1; d >= 0; --d) {
      coord[d] = (long)(rem % (size_t)ad[d]);
      rem /= (size_t)ad[d];
    }
    for (d = 0; d < r; ++d) {
      if (d == axis) continue;
      oidx += (size_t)coord[d] * (size_t)ostr[odi];
      ++odi;
    }
    switch (op) {
      case NP_RSUM: out[oidx] += a[p]; break;
      case NP_RMEAN: out[oidx] += a[p]; break;
      case NP_RMAX:
        if (coord[axis] == 0 || a[p] > out[oidx]) out[oidx] = a[p];
        break;
      case NP_RMIN:
        if (coord[axis] == 0 || a[p] < out[oidx]) out[oidx] = a[p];
        break;
      case NP_RARGMAX:
        if (coord[axis] == 0 || a[p] > best[oidx]) {
          best[oidx] = a[p];
          out[oidx] = (double)coord[axis];
        }
        break;
      default:
        if (coord[axis] == 0 || a[p] < best[oidx]) {
          best[oidx] = a[p];
          out[oidx] = (double)coord[axis];
        }
        break;
    }
  }
  if (op == NP_RMEAN)
    for (p = 0; p < on; ++p) out[p] /= (double)axis_dim;
  free(a);
  free(best);
  {
    vela_value* res = nd_result(out, on, od, od_rank);
    free(out);
    return res;
  }
}

VELA_FN(vela_nd_sum_axis)    { int64_t ax; if (!vela_int_fits(ARG(1), &ax)) { vela_set_error("ndarray: axis must be an integer"); return NULL; } return nd_reduce_axis(ARG(0), ax, NP_RSUM); }
VELA_FN(vela_nd_mean_axis)   { int64_t ax; if (!vela_int_fits(ARG(1), &ax)) { vela_set_error("ndarray: axis must be an integer"); return NULL; } return nd_reduce_axis(ARG(0), ax, NP_RMEAN); }
VELA_FN(vela_nd_max_axis)    { int64_t ax; if (!vela_int_fits(ARG(1), &ax)) { vela_set_error("ndarray: axis must be an integer"); return NULL; } return nd_reduce_axis(ARG(0), ax, NP_RMAX); }
VELA_FN(vela_nd_min_axis)    { int64_t ax; if (!vela_int_fits(ARG(1), &ax)) { vela_set_error("ndarray: axis must be an integer"); return NULL; } return nd_reduce_axis(ARG(0), ax, NP_RMIN); }
VELA_FN(vela_nd_argmax_axis) { int64_t ax; if (!vela_int_fits(ARG(1), &ax)) { vela_set_error("ndarray: axis must be an integer"); return NULL; } return nd_reduce_axis(ARG(0), ax, NP_RARGMAX); }
VELA_FN(vela_nd_argmin_axis) { int64_t ax; if (!vela_int_fits(ARG(1), &ax)) { vela_set_error("ndarray: axis must be an integer"); return NULL; } return nd_reduce_axis(ARG(0), ax, NP_RARGMIN); }

/* ---------------- 线性代数 ---------------- */

VELA_FN(vela_nd_matmul) {
  long ad[NP_MAX_RANK], bd[NP_MAX_RANK];
  int ra, rb;
  size_t na, nb, m, k, n, i, j, t;
  double *a, *b, *out;

  ra = nd_read_shape(ARG(0), ad);
  if (ra < 0) return NULL;
  rb = nd_read_shape(ARG(1), bd);
  if (rb < 0) return NULL;
  if (ra != 2 || rb != 2) {
    vela_set_error("ndarray: matmul expects two 2-D arrays");
    return NULL;
  }
  m = (size_t)ad[0];
  k = (size_t)ad[1];
  if ((size_t)bd[0] != k) {
    vela_set_error("ndarray: matmul inner dimensions differ");
    return NULL;
  }
  n = (size_t)bd[1];
  na = m * k;
  nb = k * n;
  a = nd_read_data(ARG(0), na);
  if (!a) return NULL;
  b = nd_read_data(ARG(1), nb);
  if (!b) {
    free(a);
    return NULL;
  }
  out = (double*)malloc((m * n ? m * n : 1) * sizeof(double));
  if (!out) {
    free(a);
    free(b);
    vela_set_error("ndarray: out of memory");
    return NULL;
  }
  for (i = 0; i < m; ++i)
    for (j = 0; j < n; ++j) {
      double s = 0;
      for (t = 0; t < k; ++t) s += a[i * k + t] * b[t * n + j];
      out[i * n + j] = s;
    }
  free(a);
  free(b);
  {
    long od[2];
    vela_value* res;
    od[0] = (long)m;
    od[1] = (long)n;
    res = nd_result(out, m * n, od, 2);
    free(out);
    return res;
  }
}

VELA_FN(vela_nd_dot) {
  long ad[NP_MAX_RANK], bd[NP_MAX_RANK];
  int ra, rb;
  size_t n, i;
  double *a, *b, s = 0;

  ra = nd_read_shape(ARG(0), ad);
  if (ra < 0) return NULL;
  rb = nd_read_shape(ARG(1), bd);
  if (rb < 0) return NULL;
  if (ra != 1 || rb != 1) {
    vela_set_error("ndarray: dot expects two 1-D arrays");
    return NULL;
  }
  if (ad[0] != bd[0]) {
    vela_set_error("ndarray: dot vectors have different lengths");
    return NULL;
  }
  n = (size_t)ad[0];
  a = nd_read_data(ARG(0), n);
  if (!a) return NULL;
  b = nd_read_data(ARG(1), n);
  if (!b) {
    free(a);
    return NULL;
  }
  for (i = 0; i < n; ++i) s += a[i] * b[i];
  free(a);
  free(b);
  return vela_mk_float(s);
}

/* ---------------- 形状变换 ---------------- */

VELA_FN(vela_nd_transpose) {
  long ad[NP_MAX_RANK], od[NP_MAX_RANK], astr[NP_MAX_RANK];
  int r, i;
  size_t n, p;
  double *a, *out;

  r = nd_read_shape(ARG(0), ad);
  if (r < 0) return NULL;
  for (i = 0; i < r; ++i) od[i] = ad[r - 1 - i];
  nd_strides(ad, r, astr);
  n = nd_total(ad, r);
  a = nd_read_data(ARG(0), n);
  if (!a) return NULL;
  out = (double*)malloc((n ? n : 1) * sizeof(double));
  if (!out) {
    free(a);
    vela_set_error("ndarray: out of memory");
    return NULL;
  }
  for (p = 0; p < n; ++p) {
    size_t rem = p, src = 0;
    for (i = r - 1; i >= 0; --i) {
      const size_t c = rem % (size_t)od[i];
      rem /= (size_t)od[i];
      src += c * (size_t)astr[r - 1 - i];
    }
    out[p] = a[src];
  }
  free(a);
  {
    vela_value* res = nd_result(out, n, od, r);
    free(out);
    return res;
  }
}

VELA_FN(vela_nd_slice) {
  long ad[NP_MAX_RANK], od[NP_MAX_RANK], astr[NP_MAX_RANK];
  int r, axis, i;
  int64_t ax, start, stop;
  size_t n, on, p;
  double *a, *out;

  r = nd_read_shape(ARG(0), ad);
  if (r < 0) return NULL;
  if (!vela_int_fits(ARG(1), &ax) || !vela_int_fits(ARG(2), &start) ||
      !vela_int_fits(ARG(3), &stop)) {
    vela_set_error("ndarray: slice expects integer axis, start and stop");
    return NULL;
  }
  if (ax < 0) ax += r;
  if (ax < 0 || ax >= r) {
    vela_set_error("ndarray: slice axis out of range");
    return NULL;
  }
  axis = (int)ax;
  if (start < 0 || stop < start || stop > ad[axis]) {
    vela_set_error("ndarray: slice bounds out of range");
    return NULL;
  }
  for (i = 0; i < r; ++i) od[i] = (i == axis) ? (long)(stop - start) : ad[i];
  nd_strides(ad, r, astr);
  n = nd_total(ad, r);
  on = nd_total(od, r);
  a = nd_read_data(ARG(0), n);
  if (!a) return NULL;
  out = (double*)malloc((on ? on : 1) * sizeof(double));
  if (!out) {
    free(a);
    vela_set_error("ndarray: out of memory");
    return NULL;
  }
  for (p = 0; p < on; ++p) {
    size_t rem = p, src = 0;
    for (i = r - 1; i >= 0; --i) {
      size_t c = rem % (size_t)od[i];
      rem /= (size_t)od[i];
      if (i == axis) c += (size_t)start;
      src += c * (size_t)astr[i];
    }
    out[p] = a[src];
  }
  free(a);
  {
    vela_value* res = nd_result(out, on, od, r);
    free(out);
    return res;
  }
}
