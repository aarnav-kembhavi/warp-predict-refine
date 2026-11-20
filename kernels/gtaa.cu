// gtaa.cu: geometry-aware temporal accumulation (fused reproject + YCoCg 3x3 clamp + blend), plus
// an unfused resolve kernel and a no-shared-memory variant for the kernel study. G-K2.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cmath>
#include "geom.cuh"

#define BX 32
#define BY 8

__device__ __forceinline__ void to_ycocg(float r, float g, float b, float* o) {
  o[0] = 0.25f * r + 0.5f * g + 0.25f * b;
  o[1] = 0.5f * r - 0.5f * b;
  o[2] = -0.25f * r + 0.5f * g - 0.25f * b;
}

// Clamp warped history to the 3x3 YCoCg box of the current frame, blend with alpha.
__device__ __forceinline__ void resolve(const float cur_rgb[3], const float hw[3], const float nbmin[3],
                                        const float nbmax[3], float alpha, float out[3]) {
  float h[3];
  to_ycocg(hw[0], hw[1], hw[2], h);
  for (int c = 0; c < 3; ++c) h[c] = fminf(fmaxf(h[c], nbmin[c]), nbmax[c]);
  float hr = h[0] + h[1] - h[2], hg = h[0] + h[2], hb = h[0] - h[1] - h[2];
  out[0] = fminf(fmaxf(alpha * cur_rgb[0] + (1.f - alpha) * hr, 0.f), 1.f);
  out[1] = fminf(fmaxf(alpha * cur_rgb[1] + (1.f - alpha) * hg, 0.f), 1.f);
  out[2] = fminf(fmaxf(alpha * cur_rgb[2] + (1.f - alpha) * hb, 0.f), 1.f);
}

template <bool SMEM>
__global__ void gtaa_fused_kernel(Geo g, GBPtrs cur, GBPtrs prev, const float* __restrict__ cur_img,
                                  const float* __restrict__ hist, float alpha, float* __restrict__ out,
                                  uint8_t* __restrict__ reason) {
  __shared__ float tile[3][BY + 2][BX + 2];
  const int H = g.H, W = g.W, HW = H * W;
  const int x = blockIdx.x * BX + threadIdx.x, y = blockIdx.y * BY + threadIdx.y;
  if (SMEM) {
    // cooperative load of (BY+2)x(BX+2) pixels, coalesced along x, replicate padding at the frame border
    for (int i = threadIdx.y * BX + threadIdx.x; i < (BY + 2) * (BX + 2); i += BX * BY) {
      int ty = i / (BX + 2), tx = i % (BX + 2);
      int gx = min(max((int)blockIdx.x * BX + tx - 1, 0), W - 1);
      int gy = min(max((int)blockIdx.y * BY + ty - 1, 0), H - 1);
      float yc[3];
      to_ycocg(__ldg(cur_img + gy * W + gx), __ldg(cur_img + HW + gy * W + gx), __ldg(cur_img + 2 * HW + gy * W + gx), yc);
      tile[0][ty][tx] = yc[0];
      tile[1][ty][tx] = yc[1];
      tile[2][ty][tx] = yc[2];
    }
    __syncthreads();
  }
  if (x >= W || y >= H) return;
  const int p = y * W + x;
  Warp w = reproject_pixel(g, cur, prev, x, y);
  float cr[3] = {__ldg(cur_img + p), __ldg(cur_img + HW + p), __ldg(cur_img + 2 * HW + p)};
  float o[3];
  if (w.reason != R_VALID) {
    o[0] = cr[0]; o[1] = cr[1]; o[2] = cr[2];
  } else {
    float hw[3];
    for (int c = 0; c < 3; ++c) hw[c] = bilin(hist + c * HW, W, H, w.ix, w.iy);
    float mn[3] = {1e30f, 1e30f, 1e30f}, mx[3] = {-1e30f, -1e30f, -1e30f};
    for (int dy = -1; dy <= 1; ++dy)
      for (int dx = -1; dx <= 1; ++dx) {
        float v[3];
        if (SMEM) {
          for (int c = 0; c < 3; ++c) v[c] = tile[c][threadIdx.y + 1 + dy][threadIdx.x + 1 + dx];
        } else {
          int gx = min(max(x + dx, 0), W - 1), gy = min(max(y + dy, 0), H - 1);
          to_ycocg(__ldg(cur_img + gy * W + gx), __ldg(cur_img + HW + gy * W + gx), __ldg(cur_img + 2 * HW + gy * W + gx), v);
        }
        for (int c = 0; c < 3; ++c) { mn[c] = fminf(mn[c], v[c]); mx[c] = fmaxf(mx[c], v[c]); }
      }
    resolve(cr, hw, mn, mx, alpha, o);
  }
  for (int c = 0; c < 3; ++c) out[c * HW + p] = o[c];
  reason[p] = w.reason;
}

// Unfused second pass: takes the warped history and the reason mask from the reprojection kernel.
__global__ void gtaa_resolve_kernel(int H, int W, const float* __restrict__ cur_img, const float* __restrict__ warped,
                                    const uint8_t* __restrict__ reason, float alpha, float* __restrict__ out) {
  const int x = blockIdx.x * BX + threadIdx.x, y = blockIdx.y * BY + threadIdx.y;
  if (x >= W || y >= H) return;
  const int HW = H * W, p = y * W + x;
  float cr[3] = {__ldg(cur_img + p), __ldg(cur_img + HW + p), __ldg(cur_img + 2 * HW + p)};
  float o[3];
  if (reason[p] != R_VALID) {
    o[0] = cr[0]; o[1] = cr[1]; o[2] = cr[2];
  } else {
    float hw[3] = {__ldg(warped + p), __ldg(warped + HW + p), __ldg(warped + 2 * HW + p)};
    float mn[3] = {1e30f, 1e30f, 1e30f}, mx[3] = {-1e30f, -1e30f, -1e30f};
    for (int dy = -1; dy <= 1; ++dy)
      for (int dx = -1; dx <= 1; ++dx) {
        int gx = min(max(x + dx, 0), W - 1), gy = min(max(y + dy, 0), H - 1);
        float v[3];
        to_ycocg(__ldg(cur_img + gy * W + gx), __ldg(cur_img + HW + gy * W + gx), __ldg(cur_img + 2 * HW + gy * W + gx), v);
        for (int c = 0; c < 3; ++c) { mn[c] = fminf(mn[c], v[c]); mx[c] = fmaxf(mx[c], v[c]); }
      }
    resolve(cr, hw, mn, mx, alpha, o);
  }
  for (int c = 0; c < 3; ++c) out[c * HW + p] = o[c];
}

Geo make_geo(const std::vector<double>& pr, int H, int W, double tau_d, double tau_n_deg, double tau_c) {
  TORCH_CHECK(pr.size() == 16, "params: A(9) b(3) fx fy cx cy");
  Geo g;
  for (int i = 0; i < 9; ++i) g.A[i] = pr[i];
  for (int i = 0; i < 3; ++i) g.b[i] = pr[9 + i];
  g.fx = pr[12]; g.fy = pr[13]; g.cx = pr[14]; g.cy = pr[15];
  g.H = H; g.W = W;
  g.tau_d = tau_d;
  g.cos_n = (float)std::cos(tau_n_deg * M_PI / 180.0);
  g.tau_c = (float)tau_c;
  return g;
}

GBPtrs make_gb(const torch::Tensor& depth, const torch::Tensor& normal, const torch::Tensor& base, const torch::Tensor& mask) {
  TORCH_CHECK(depth.is_cuda() && depth.is_contiguous() && depth.scalar_type() == torch::kFloat, "depth: contiguous float32 cuda");
  TORCH_CHECK(normal.is_contiguous() && base.is_contiguous() && mask.is_contiguous() && mask.scalar_type() == torch::kBool, "gbuffer layout");
  return GBPtrs{depth.data_ptr<float>(), normal.data_ptr<float>(), base.data_ptr<float>(),
                reinterpret_cast<const uint8_t*>(mask.data_ptr<bool>())};
}

std::vector<torch::Tensor> gtaa_fused_cuda(torch::Tensor cur_img, torch::Tensor hist, torch::Tensor depth_p,
                                           torch::Tensor normal_p, torch::Tensor base_p, torch::Tensor mask_p,
                                           torch::Tensor depth_c, torch::Tensor normal_c, torch::Tensor base_c,
                                           torch::Tensor mask_c, std::vector<double> params, double alpha,
                                           double tau_d, double tau_n_deg, double tau_c, bool use_smem) {
  int H = depth_c.size(0), W = depth_c.size(1);
  auto out = torch::empty({3, H, W}, cur_img.options());
  auto reason = torch::empty({H, W}, cur_img.options().dtype(torch::kUInt8));
  Geo g = make_geo(params, H, W, tau_d, tau_n_deg, tau_c);
  dim3 blk(BX, BY), grd((W + BX - 1) / BX, (H + BY - 1) / BY);
  auto st = at::cuda::getCurrentCUDAStream();
  auto cur = make_gb(depth_c, normal_c, base_c, mask_c);
  auto prev = make_gb(depth_p, normal_p, base_p, mask_p);
  if (use_smem)
    gtaa_fused_kernel<true><<<grd, blk, 0, st>>>(g, cur, prev, cur_img.data_ptr<float>(), hist.data_ptr<float>(),
                                                 (float)alpha, out.data_ptr<float>(), reason.data_ptr<uint8_t>());
  else
    gtaa_fused_kernel<false><<<grd, blk, 0, st>>>(g, cur, prev, cur_img.data_ptr<float>(), hist.data_ptr<float>(),
                                                  (float)alpha, out.data_ptr<float>(), reason.data_ptr<uint8_t>());
  return {out, reason};
}

torch::Tensor gtaa_resolve_cuda(torch::Tensor cur_img, torch::Tensor warped, torch::Tensor reason, double alpha) {
  int H = cur_img.size(1), W = cur_img.size(2);
  auto out = torch::empty_like(cur_img);
  dim3 blk(BX, BY), grd((W + BX - 1) / BX, (H + BY - 1) / BY);
  gtaa_resolve_kernel<<<grd, blk, 0, at::cuda::getCurrentCUDAStream()>>>(
      H, W, cur_img.data_ptr<float>(), warped.data_ptr<float>(), reason.data_ptr<uint8_t>(), (float)alpha, out.data_ptr<float>());
  return out;
}
