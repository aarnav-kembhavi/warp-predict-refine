// Shared device code: exact-depth reprojection of one current pixel into the previous frame.
// Mirrors src/wpr/reproject/reproject.py (float64 geometry, float32 images, torch grid_sample border/bilinear).
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

struct Geo {
  double A[9];  // R_prev * R_cur^T, row major
  double b[3];  // t_prev - A * t_cur
  double fx, fy, cx, cy;
  int H, W;
  double tau_d; // relative depth (double, as the reference compares python float64)
  float cos_n;  // cos(tau_n)
  float tau_c;  // base colour distance
};

struct GBPtrs {  // one frame's buffers, planar [C,H,W] / [H,W]
  const float* depth;
  const float* normal;
  const float* base;
  const uint8_t* mask;
};

enum { R_VALID = 0, R_OOB = 1, R_DISOCC = 2, R_NORMAL = 3, R_COLOR = 4, R_SKY = 5 };

// Bilinear sample with border padding, replicating torch's float32 arithmetic order.
__device__ __forceinline__ float bilin(const float* __restrict__ img, int W, int H, float ix, float iy) {
  ix = fminf(fmaxf(ix, 0.f), (float)(W - 1));
  iy = fminf(fmaxf(iy, 0.f), (float)(H - 1));
  float fx0 = floorf(ix), fy0 = floorf(iy);
  int x0 = (int)fx0, y0 = (int)fy0, x1 = x0 + 1, y1 = y0 + 1;
  float x1f = fx0 + 1.f, y1f = fy0 + 1.f;
  float nw = (x1f - ix) * (y1f - iy);
  float ne = (ix - fx0) * (y1f - iy);
  float sw = (x1f - ix) * (iy - fy0);
  float se = (ix - fx0) * (iy - fy0);
  float v = 0.f;
  v = __fadd_rn(v, __fmul_rn(__ldg(img + y0 * W + x0), nw));
  if (x1 < W) v = __fadd_rn(v, __fmul_rn(__ldg(img + y0 * W + x1), ne));
  if (y1 < H) v = __fadd_rn(v, __fmul_rn(__ldg(img + y1 * W + x0), sw));
  if (x1 < W && y1 < H) v = __fadd_rn(v, __fmul_rn(__ldg(img + y1 * W + x1), se));
  return v;
}

struct Warp {
  float ix, iy;  // grid_sample pixel coordinates (align_corners=False)
  uint8_t reason;
  float motion;
};

// Geometry + tests for current pixel (x, y). T = double: bit-matching the float64 reference. T = float: the fp32 variant of the kernel study.
template <typename T>
__device__ __forceinline__ Warp reproject_pixel(const Geo& g, const GBPtrs& cur, const GBPtrs& prev, int x, int y) {
  const int H = g.H, W = g.W, HW = H * W, p = y * W + x;
  Warp w;
  T z = (T)__ldg(cur.depth + p);
  T xc0 = ((T)x + (T)0.5 - (T)g.cx) / (T)g.fx * z;
  T xc1 = ((T)y + (T)0.5 - (T)g.cy) / (T)g.fy * z;
  T xp0 = (T)g.A[0] * xc0 + (T)g.A[1] * xc1 + (T)g.A[2] * z + (T)g.b[0];
  T xp1 = (T)g.A[3] * xc0 + (T)g.A[4] * xc1 + (T)g.A[5] * z + (T)g.b[1];
  T zp = (T)g.A[6] * xc0 + (T)g.A[7] * xc1 + (T)g.A[8] * z + (T)g.b[2];
  T sz = zp > (T)1e-6 ? zp : (T)1.0;
  T up = (T)g.fx * xp0 / sz + (T)g.cx;
  T vp = (T)g.fy * xp1 / sz + (T)g.cy;
  float gx = (float)((T)2.0 * up / (T)W - (T)1.0);
  float gy = (float)((T)2.0 * vp / (T)H - (T)1.0);
  w.ix = ((gx + 1.f) * (float)W - 1.f) / 2.f;
  w.iy = ((gy + 1.f) * (float)H - 1.f) / 2.f;
  bool in_bounds = (zp > (T)1e-6) && up >= 0 && up < (T)W && vp >= 0 && vp < (T)H;

  // depth test on all four bilinear taps
  T cx_ = up - (T)0.5, cy_ = vp - (T)0.5;
  T x0 = floor(cx_), y0 = floor(cy_);
  T fx = cx_ - x0, fy = cy_ - y0;
  bool depth_ok = true;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    int dx = k & 1, dy = k >> 1;
    T wt = (dx ? fx : (T)1.0 - fx) * (dy ? fy : (T)1.0 - fy);
    T xi = fmin(fmax(x0 + (T)dx, (T)0.0), (T)(W - 1));
    T yi = fmin(fmax(y0 + (T)dy, (T)0.0), (T)(H - 1));
    int q = (int)yi * W + (int)xi;
    T dt = (T)__ldg(prev.depth + q);
    bool tap_ok = prev.mask[q] && (fabs(dt - zp) <= (T)g.tau_d * fabs(zp));
    depth_ok = depth_ok && (tap_ok || wt <= (T)1e-6);
  }

  // normal test, nearest previous pixel
  int xn = (int)fmin(fmax(floor(up), (T)0.0), (T)(W - 1));
  int yn = (int)fmin(fmax(floor(vp), (T)0.0), (T)(H - 1));
  int qn = yn * W + xn;
  float c0 = __fmul_rn(__ldg(prev.normal + qn), __ldg(cur.normal + p));
  float c1 = __fmul_rn(__ldg(prev.normal + HW + qn), __ldg(cur.normal + HW + p));
  float c2 = __fmul_rn(__ldg(prev.normal + 2 * HW + qn), __ldg(cur.normal + 2 * HW + p));
  float cosang = __fadd_rn(__fadd_rn(c0, c1), c2);
  bool normal_ok = cosang >= g.cos_n;

  // base colour test (previous base colour sampled bilinearly at the same coordinates)
  float s = 0.f;
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    float bw = bilin(prev.base + c * HW, W, H, w.ix, w.iy);
    float d = bw - __ldg(cur.base + c * HW + p);
    s = __fadd_rn(s, __fmul_rn(d, d));
  }
  bool color_ok = sqrtf(s) <= g.tau_c;

  uint8_t r = R_VALID;
  if (!color_ok) r = R_COLOR;
  if (!normal_ok) r = R_NORMAL;
  if (!depth_ok) r = R_DISOCC;
  if (!in_bounds) r = R_OOB;
  if (!cur.mask[p]) r = R_SKY;
  w.reason = r;
  T mx = up - ((T)x + (T)0.5), my = vp - ((T)y + (T)0.5);
  w.motion = (float)sqrt(mx * mx + my * my);
  return w;
}
