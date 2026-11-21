// raster.cu: DRAFT CUDA tile rasterizer (depth, world normal, albedo, triangle id). Not final; Track G may own the real one.
//  1. vertex stage:   world -> camera -> pixels, bounding box and tile range per triangle (near plane: triangles with any
//                     vertex nearer than `near` are DISCARDED, not clipped; no back face culling)
//  2. binning:        count pass (atomicAdd per tile), exclusive scan (done in torch), fill pass (atomicAdd cursor)
//  3. tile raster:    one 16x16 block per tile, tile triangle list staged through shared memory in batches of 256,
//                     one thread per pixel: edge functions at the pixel centre, perspective correct depth, nearest wins,
//                     ties broken by the smaller triangle id so the result does not depend on bin order.
//  4. attributes:     perspective correct interpolation of the corner normals, material colour lookup.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>

#define TILE 16
#define BATCH 256

struct STri {  // screen space triangle, 64 bytes (14 words + 2 padding)
  float x[3], y[3], iw[3];  // pixel coords, 1 / camera depth
  float inv_area;           // 1 / edge function area (signed)
  int tx0, tx1, ty0, ty1;   // inclusive tile range; tx0 < 0 means culled
  float pad[2];
};

struct Cam {
  float R[9];
  float t[3];
  float fx, fy, cx, cy;
  float near_;
  int H, W, tilesX, tilesY;
};

__global__ void vertex_kernel(const float* __restrict__ pos, int T, Cam c, STri* __restrict__ out,
                              int* __restrict__ tile_count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= T) return;
  STri s;
  s.tx0 = -1; s.tx1 = -1; s.ty0 = 0; s.ty1 = -1;
  s.inv_area = 0.f;
  bool ok = true;
  for (int k = 0; k < 3; ++k) {
    const float* p = pos + (size_t)i * 9 + 3 * k;
    float X = c.R[0] * p[0] + c.R[1] * p[1] + c.R[2] * p[2] + c.t[0];
    float Y = c.R[3] * p[0] + c.R[4] * p[1] + c.R[5] * p[2] + c.t[1];
    float Z = c.R[6] * p[0] + c.R[7] * p[1] + c.R[8] * p[2] + c.t[2];
    if (Z < c.near_) { ok = false; Z = c.near_; }
    s.x[k] = c.fx * X / Z + c.cx;
    s.y[k] = c.fy * Y / Z + c.cy;
    s.iw[k] = 1.f / Z;
  }
  float area = (s.x[1] - s.x[0]) * (s.y[2] - s.y[0]) - (s.x[2] - s.x[0]) * (s.y[1] - s.y[0]);
  if (ok && fabsf(area) > 1e-12f) {
    float minx = fminf(s.x[0], fminf(s.x[1], s.x[2])), maxx = fmaxf(s.x[0], fmaxf(s.x[1], s.x[2]));
    float miny = fminf(s.y[0], fminf(s.y[1], s.y[2])), maxy = fmaxf(s.y[0], fmaxf(s.y[1], s.y[2]));
    if (maxx >= 0.f && minx < c.W && maxy >= 0.f && miny < c.H) {
      s.inv_area = 1.f / area;
      s.tx0 = max((int)floorf(minx) / TILE, 0);
      s.tx1 = min((int)floorf(maxx) / TILE, c.tilesX - 1);
      s.ty0 = max((int)floorf(miny) / TILE, 0);
      s.ty1 = min((int)floorf(maxy) / TILE, c.tilesY - 1);
      if (minx < 0.f) s.tx0 = 0;
      if (miny < 0.f) s.ty0 = 0;
      for (int ty = s.ty0; ty <= s.ty1; ++ty)
        for (int tx = s.tx0; tx <= s.tx1; ++tx) atomicAdd(&tile_count[ty * c.tilesX + tx], 1);
    }
  }
  out[i] = s;
}

__global__ void fill_kernel(const STri* __restrict__ tris, int T, int tilesX, const int* __restrict__ offset,
                            int* __restrict__ cursor, int* __restrict__ list) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= T) return;
  STri s = tris[i];
  if (s.tx0 < 0) return;
  for (int ty = s.ty0; ty <= s.ty1; ++ty)
    for (int tx = s.tx0; tx <= s.tx1; ++tx) {
      int t = ty * tilesX + tx;
      list[offset[t] + atomicAdd(&cursor[t], 1)] = i;
    }
}

__device__ __forceinline__ void bary(const STri& s, float fx, float fy, float& l0, float& l1, float& l2) {
  float w0 = (s.x[2] - s.x[1]) * (fy - s.y[1]) - (s.y[2] - s.y[1]) * (fx - s.x[1]);
  float w1 = (s.x[0] - s.x[2]) * (fy - s.y[2]) - (s.y[0] - s.y[2]) * (fx - s.x[2]);
  float w2 = (s.x[1] - s.x[0]) * (fy - s.y[0]) - (s.y[1] - s.y[0]) * (fx - s.x[0]);
  l0 = w0 * s.inv_area; l1 = w1 * s.inv_area; l2 = w2 * s.inv_area;
}

__global__ void raster_kernel(const STri* __restrict__ tris, const int* __restrict__ offset, const int* __restrict__ list,
                              const float* __restrict__ nrm, const int* __restrict__ mat,
                              const float* __restrict__ mat_color, int H, int W, int tilesX, float* __restrict__ depth,
                              float* __restrict__ normal, float* __restrict__ albedo, int* __restrict__ tri_id) {
  __shared__ STri sh[BATCH];
  __shared__ int ids[BATCH];
  const int tile = blockIdx.y * tilesX + blockIdx.x;
  const int begin = offset[tile], end = offset[tile + 1];
  const int tid = threadIdx.y * TILE + threadIdx.x;
  const int px = blockIdx.x * TILE + threadIdx.x, py = blockIdx.y * TILE + threadIdx.y;
  const float fx = px + 0.5f, fy = py + 0.5f;
  float best = 3.4e38f;
  int best_id = -1;
  for (int b = begin; b < end; b += BATCH) {
    int n = min(BATCH, end - b);
    __syncthreads();
    if (tid < n) { ids[tid] = list[b + tid]; sh[tid] = tris[ids[tid]]; }
    __syncthreads();
    if (px < W && py < H) {
      for (int j = 0; j < n; ++j) {
        float l0, l1, l2;
        bary(sh[j], fx, fy, l0, l1, l2);
        if (l0 < 0.f || l1 < 0.f || l2 < 0.f) continue;
        float z = 1.f / (l0 * sh[j].iw[0] + l1 * sh[j].iw[1] + l2 * sh[j].iw[2]);
        if (z < best || (z == best && ids[j] < best_id)) { best = z; best_id = ids[j]; }
      }
    }
  }
  if (px >= W || py >= H) return;
  const int p = py * W + px, HW = H * W;
  tri_id[p] = best_id;
  if (best_id < 0) { depth[p] = 0.f; return; }
  STri s = tris[best_id];
  float l0, l1, l2;
  bary(s, fx, fy, l0, l1, l2);
  float b0 = l0 * s.iw[0] * best, b1 = l1 * s.iw[1] * best, b2 = l2 * s.iw[2] * best;  // perspective correct
  const float* n = nrm + (size_t)best_id * 9;
  float nx = b0 * n[0] + b1 * n[3] + b2 * n[6];
  float ny = b0 * n[1] + b1 * n[4] + b2 * n[7];
  float nz = b0 * n[2] + b1 * n[5] + b2 * n[8];
  float inv = rsqrtf(fmaxf(nx * nx + ny * ny + nz * nz, 1e-20f));
  depth[p] = best;
  normal[p] = nx * inv; normal[HW + p] = ny * inv; normal[2 * HW + p] = nz * inv;
  const float* col = mat_color + 3 * mat[best_id];
  albedo[p] = col[0]; albedo[HW + p] = col[1]; albedo[2 * HW + p] = col[2];
}

std::vector<torch::Tensor> raster_cuda(torch::Tensor pos, torch::Tensor nrm, torch::Tensor mat, torch::Tensor mat_color,
                                       std::vector<double> cam, int H, int W, double near_) {
  TORCH_CHECK(pos.is_cuda() && pos.scalar_type() == torch::kFloat && pos.is_contiguous(), "pos: contiguous float32 cuda [T,3,3]");
  TORCH_CHECK(cam.size() == 16, "cam: R(9) t(3) fx fy cx cy");
  static_assert(sizeof(STri) == 64, "STri must be 16 words");
  int T = pos.size(0);
  Cam c;
  for (int i = 0; i < 9; ++i) c.R[i] = (float)cam[i];
  for (int i = 0; i < 3; ++i) c.t[i] = (float)cam[9 + i];
  c.fx = cam[12]; c.fy = cam[13]; c.cx = cam[14]; c.cy = cam[15]; c.near_ = (float)near_;
  c.H = H; c.W = W; c.tilesX = (W + TILE - 1) / TILE; c.tilesY = (H + TILE - 1) / TILE;
  int ntile = c.tilesX * c.tilesY;
  auto st = at::cuda::getCurrentCUDAStream();
  auto iopt = pos.options().dtype(torch::kInt32);
  auto tris = torch::empty({T, 16}, pos.options());
  auto count = torch::zeros({ntile}, iopt);
  vertex_kernel<<<(T + 127) / 128, 128, 0, st>>>(pos.data_ptr<float>(), T, c, reinterpret_cast<STri*>(tris.data_ptr<float>()),
                                                 count.data_ptr<int>());
  auto offset = torch::zeros({ntile + 1}, iopt);
  offset.slice(0, 1, ntile + 1).copy_(torch::cumsum(count, 0).to(torch::kInt32));
  int total = offset[ntile].item<int>();
  auto list = torch::empty({std::max(total, 1)}, iopt);
  auto cursor = torch::zeros({ntile}, iopt);
  fill_kernel<<<(T + 127) / 128, 128, 0, st>>>(reinterpret_cast<STri*>(tris.data_ptr<float>()), T, c.tilesX,
                                               offset.data_ptr<int>(), cursor.data_ptr<int>(), list.data_ptr<int>());
  auto fopt = pos.options();
  auto depth = torch::empty({H, W}, fopt), normal = torch::empty({3, H, W}, fopt), albedo = torch::empty({3, H, W}, fopt);
  auto id = torch::empty({H, W}, iopt);
  raster_kernel<<<dim3(c.tilesX, c.tilesY), dim3(TILE, TILE), 0, st>>>(
      reinterpret_cast<STri*>(tris.data_ptr<float>()), offset.data_ptr<int>(), list.data_ptr<int>(), nrm.data_ptr<float>(),
      mat.data_ptr<int>(), mat_color.data_ptr<float>(), H, W, c.tilesX, depth.data_ptr<float>(), normal.data_ptr<float>(),
      albedo.data_ptr<float>(), id.data_ptr<int>());
  return {depth, normal, albedo, id, count};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("raster", &raster_cuda); }
