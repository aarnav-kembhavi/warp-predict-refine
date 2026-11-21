// reproject.cu: reprojection + validity (disocclusion) kernel. G-K1.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include "geom.cuh"

Geo make_geo(const std::vector<double>& pr, int H, int W, double tau_d, double tau_n_deg, double tau_c);
GBPtrs make_gb(const torch::Tensor& depth, const torch::Tensor& normal, const torch::Tensor& base, const torch::Tensor& mask);

template <typename T, bool NAIVE>
__global__ void reproject_kernel(Geo g, GBPtrs cur, GBPtrs prev, const float* __restrict__ prev_out,
                                 float* __restrict__ warped, uint8_t* __restrict__ reason, float* __restrict__ motion) {
  // NAIVE: consecutive threads of a warp step along y (stride W floats) instead of along x: uncoalesced
  int x = NAIVE ? blockIdx.x * blockDim.y + threadIdx.y : blockIdx.x * blockDim.x + threadIdx.x;
  int y = NAIVE ? blockIdx.y * blockDim.x + threadIdx.x : blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= g.W || y >= g.H) return;
  const int HW = g.H * g.W, p = y * g.W + x;
  Warp w = reproject_pixel<T>(g, cur, prev, x, y);
  for (int c = 0; c < 3; ++c) warped[c * HW + p] = bilin(prev_out + c * HW, g.W, g.H, w.ix, w.iy);
  reason[p] = w.reason;
  motion[p] = w.motion;
}

std::vector<torch::Tensor> reproject_cuda(torch::Tensor prev_out, torch::Tensor depth_p, torch::Tensor normal_p,
                                          torch::Tensor base_p, torch::Tensor mask_p, torch::Tensor depth_c,
                                          torch::Tensor normal_c, torch::Tensor base_c, torch::Tensor mask_c,
                                          std::vector<double> params, double tau_d, double tau_n_deg, double tau_c, bool fp64, bool naive) {
  int H = depth_c.size(0), W = depth_c.size(1);
  auto fopt = prev_out.options();
  auto warped = torch::zeros({3, H, W}, fopt);  // zeros, so that a kernel variant that misses pixels is caught by the reference comparison
  auto reason = torch::empty({H, W}, fopt.dtype(torch::kUInt8));
  auto motion = torch::empty({H, W}, fopt);
  Geo g = make_geo(params, H, W, tau_d, tau_n_deg, tau_c);
  dim3 blk(32, 8), grd((W + 31) / 32, (H + 7) / 8);
  if (naive) grd = dim3((W + 7) / 8, (H + 31) / 32);  // naive mapping: x from threadIdx.y (8), y from threadIdx.x (32)
  auto st = at::cuda::getCurrentCUDAStream();
  auto cur = make_gb(depth_c, normal_c, base_c, mask_c);
  auto prev = make_gb(depth_p, normal_p, base_p, mask_p);
#define LAUNCH(T, N) reproject_kernel<T, N><<<grd, blk, 0, st>>>(g, cur, prev, prev_out.data_ptr<float>(), warped.data_ptr<float>(), reason.data_ptr<uint8_t>(), motion.data_ptr<float>())
  if (fp64) { if (naive) LAUNCH(double, true); else LAUNCH(double, false); }
  else { if (naive) LAUNCH(float, true); else LAUNCH(float, false); }
  return {warped, reason, motion};
}
