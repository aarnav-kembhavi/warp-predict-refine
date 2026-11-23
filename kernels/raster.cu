// raster.cu: DRAFT CUDA tile rasterizer (depth, world normal, albedo, triangle id). Not final; Track G may own the real one.
//  1. vertex stage:   world -> camera, homogeneous clip against the near plane (z >= near) BEFORE the perspective divide
//                     (a clipped triangle becomes 1 or 2 triangles, two slots per input triangle; clipped vertices carry their
//                     barycentrics in the original triangle), then pixels, bounding box and tile range. No back face culling.
//  2. binning:        count pass (atomicAdd per tile), exclusive scan (done in torch), fill pass (atomicAdd cursor)
//  3. tile raster:    one 16x16 block per tile, tile triangle list staged through shared memory in batches of 256,
//                     one thread per pixel: edge functions at the pixel centre, perspective correct depth, nearest wins,
//                     ties broken by the smaller triangle id so the result does not depend on bin order.
//  4. attributes:     perspective correct interpolation of the corner normals, material colour lookup, optional tangent space normal
//                     mapping (per triangle tangent frame from the UV derivatives, bilinear repeat sampling of a uint8 normal map).
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>

#define TILE 16
#define BATCH 256

struct STri {  // screen space triangle, 96 bytes (24 words)
  float x[3], y[3], iw[3];  // pixel coords, 1 / camera depth
  float inv_area;           // 1 / edge function area (signed)
  int tx0, tx1, ty0, ty1;   // inclusive tile range; tx0 < 0 means empty slot
  int src;                  // index of the input triangle
  float bw[9];              // barycentrics (in the INPUT triangle) of the three vertices of this (possibly clipped) triangle
};

struct Cam {
  float R[9];
  float t[3];
  float fx, fy, cx, cy;
  float near_;
  int H, W, tilesX, tilesY;
};

__device__ __forceinline__ void project_tri(STri& s, const float cx3[3][3], const float bw[3][3], const Cam& c, int src, int* tile_count) {
  for (int k = 0; k < 3; ++k) {
    float Z = cx3[k][2];
    s.x[k] = c.fx * cx3[k][0] / Z + c.cx;
    s.y[k] = c.fy * cx3[k][1] / Z + c.cy;
    s.iw[k] = 1.f / Z;
    for (int j = 0; j < 3; ++j) s.bw[3 * k + j] = bw[k][j];
  }
  s.src = src;
  s.tx0 = -1; s.tx1 = -1; s.ty0 = 0; s.ty1 = -1; s.inv_area = 0.f;
  float area = (s.x[1] - s.x[0]) * (s.y[2] - s.y[0]) - (s.x[2] - s.x[0]) * (s.y[1] - s.y[0]);
  if (fabsf(area) <= 1e-12f) return;
  float minx = fminf(s.x[0], fminf(s.x[1], s.x[2])), maxx = fmaxf(s.x[0], fmaxf(s.x[1], s.x[2]));
  float miny = fminf(s.y[0], fminf(s.y[1], s.y[2])), maxy = fmaxf(s.y[0], fmaxf(s.y[1], s.y[2]));
  if (!(maxx >= 0.f && minx < c.W && maxy >= 0.f && miny < c.H)) return;
  s.inv_area = 1.f / area;
  s.tx0 = minx < 0.f ? 0 : max((int)floorf(minx) / TILE, 0);
  s.tx1 = min((int)floorf(maxx) / TILE, c.tilesX - 1);
  s.ty0 = miny < 0.f ? 0 : max((int)floorf(miny) / TILE, 0);
  s.ty1 = min((int)floorf(maxy) / TILE, c.tilesY - 1);
  for (int ty = s.ty0; ty <= s.ty1; ++ty)
    for (int tx = s.tx0; tx <= s.tx1; ++tx) atomicAdd(&tile_count[ty * c.tilesX + tx], 1);
}

__global__ void vertex_kernel(const float* __restrict__ pos, int T, Cam c, STri* __restrict__ out, int* __restrict__ tile_count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= T) return;
  float P[3][3];
  for (int k = 0; k < 3; ++k) {
    const float* p = pos + (size_t)i * 9 + 3 * k;
    P[k][0] = c.R[0] * p[0] + c.R[1] * p[1] + c.R[2] * p[2] + c.t[0];
    P[k][1] = c.R[3] * p[0] + c.R[4] * p[1] + c.R[5] * p[2] + c.t[1];
    P[k][2] = c.R[6] * p[0] + c.R[7] * p[1] + c.R[8] * p[2] + c.t[2];
  }
  // Sutherland-Hodgman against z = near on the triangle (camera space is homogeneous-equivalent: w = z)
  float poly[4][3], pb[4][3];
  int n = 0;
  for (int a = 0; a < 3; ++a) {
    int b = (a + 1) % 3;
    bool ina = P[a][2] >= c.near_, inb = P[b][2] >= c.near_;
    if (ina) {
      for (int j = 0; j < 3; ++j) { poly[n][j] = P[a][j]; pb[n][j] = (j == a) ? 1.f : 0.f; }
      ++n;
    }
    if (ina != inb) {
      float t = (c.near_ - P[a][2]) / (P[b][2] - P[a][2]);
      for (int j = 0; j < 3; ++j) {
        poly[n][j] = P[a][j] + t * (P[b][j] - P[a][j]);
        pb[n][j] = ((j == a) ? 1.f : 0.f) * (1.f - t) + ((j == b) ? 1.f : 0.f) * t;
      }
      poly[n][2] = c.near_;
      ++n;
    }
  }
  STri e;
  e.tx0 = -1; e.tx1 = -1; e.ty0 = 0; e.ty1 = -1; e.inv_area = 0.f; e.src = i;
  for (int k = 0; k < 9; ++k) e.bw[k] = 0.f;
  for (int k = 0; k < 3; ++k) { e.x[k] = e.y[k] = e.iw[k] = 0.f; }
  out[2 * i] = e; out[2 * i + 1] = e;
  if (n >= 3) {
    STri s0 = e;
    float c0[3][3] = {{poly[0][0], poly[0][1], poly[0][2]}, {poly[1][0], poly[1][1], poly[1][2]}, {poly[2][0], poly[2][1], poly[2][2]}};
    float b0[3][3] = {{pb[0][0], pb[0][1], pb[0][2]}, {pb[1][0], pb[1][1], pb[1][2]}, {pb[2][0], pb[2][1], pb[2][2]}};
    project_tri(s0, c0, b0, c, i, tile_count);
    out[2 * i] = s0;
    if (n == 4) {
      STri s1 = e;
      float c1[3][3] = {{poly[0][0], poly[0][1], poly[0][2]}, {poly[2][0], poly[2][1], poly[2][2]}, {poly[3][0], poly[3][1], poly[3][2]}};
      float b1[3][3] = {{pb[0][0], pb[0][1], pb[0][2]}, {pb[2][0], pb[2][1], pb[2][2]}, {pb[3][0], pb[3][1], pb[3][2]}};
      project_tri(s1, c1, b1, c, i, tile_count);
      out[2 * i + 1] = s1;
    }
  }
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

__device__ __forceinline__ float3 f3(float a, float b, float c) { return make_float3(a, b, c); }
__device__ __forceinline__ float dot3(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ float3 cross3(float3 a, float3 b) { return f3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
__device__ __forceinline__ float3 add3(float3 a, float3 b) { return f3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ float3 sub3(float3 a, float3 b) { return f3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ float3 mul3(float3 a, float k) { return f3(a.x * k, a.y * k, a.z * k); }
__device__ __forceinline__ float3 norm3(float3 a) { return mul3(a, rsqrtf(fmaxf(dot3(a, a), 1e-20f))); }

__global__ void raster_kernel(const STri* __restrict__ tris, const int* __restrict__ offset, const int* __restrict__ list,
                              const float* __restrict__ pos, const float* __restrict__ nrm, const float* __restrict__ uv,
                              const int* __restrict__ mat, const float* __restrict__ mat_color,
                              const int* __restrict__ mat_nmap, const uint8_t* __restrict__ nmap, int nmap_res,
                              int H, int W, int tilesX, float* __restrict__ depth,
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
  if (best_id < 0) { tri_id[p] = -1; depth[p] = 0.f; return; }
  STri s = tris[best_id];
  tri_id[p] = s.src;
  float l0, l1, l2;
  bary(s, fx, fy, l0, l1, l2);
  float q0 = l0 * s.iw[0] * best, q1 = l1 * s.iw[1] * best, q2 = l2 * s.iw[2] * best;  // perspective correct, in this (clipped) triangle
  float b0 = q0 * s.bw[0] + q1 * s.bw[3] + q2 * s.bw[6];  // barycentrics in the input triangle
  float b1 = q0 * s.bw[1] + q1 * s.bw[4] + q2 * s.bw[7];
  float b2 = q0 * s.bw[2] + q1 * s.bw[5] + q2 * s.bw[8];
  const float* n = nrm + (size_t)s.src * 9;
  float3 N = norm3(f3(b0 * n[0] + b1 * n[3] + b2 * n[6], b0 * n[1] + b1 * n[4] + b2 * n[7], b0 * n[2] + b1 * n[5] + b2 * n[8]));
  const int nm = (nmap != nullptr) ? mat_nmap[mat[s.src]] : -1;
  if (nm >= 0) {
    const float* P = pos + (size_t)s.src * 9;
    const float* UV = uv + (size_t)s.src * 6;
    float3 e1 = f3(P[3] - P[0], P[4] - P[1], P[5] - P[2]), e2 = f3(P[6] - P[0], P[7] - P[1], P[8] - P[2]);
    float du1x = UV[2] - UV[0], du1y = UV[3] - UV[1], du2x = UV[4] - UV[0], du2y = UV[5] - UV[1];
    float det = du1x * du2y - du2x * du1y;
    if (fabsf(det) > 1e-20f) {
      float idet = 1.f / det;
      float3 T = mul3(sub3(mul3(e1, du2y), mul3(e2, du1y)), idet);
      float3 B = mul3(sub3(mul3(e2, du1x), mul3(e1, du2x)), idet);
      T = norm3(sub3(T, mul3(N, dot3(N, T))));
      float3 Bo = cross3(N, T);
      if (dot3(Bo, B) < 0.f) Bo = mul3(Bo, -1.f);
      float u = b0 * UV[0] + b1 * UV[2] + b2 * UV[4], v = b0 * UV[1] + b1 * UV[3] + b2 * UV[5];
      float fx2 = (u - floorf(u)) * nmap_res - 0.5f, fy2 = (v - floorf(v)) * nmap_res - 0.5f;
      int x0 = (int)floorf(fx2), y0 = (int)floorf(fy2);
      float ax = fx2 - x0, ay = fy2 - y0;
      float c[3] = {0.f, 0.f, 0.f};
      for (int k = 0; k < 4; ++k) {
        int xx = ((x0 + (k & 1)) % nmap_res + nmap_res) % nmap_res, yy = ((y0 + (k >> 1)) % nmap_res + nmap_res) % nmap_res;
        float w = ((k & 1) ? ax : 1.f - ax) * ((k >> 1) ? ay : 1.f - ay);
        const uint8_t* t = nmap + (((size_t)nm * nmap_res + yy) * nmap_res + xx) * 3;
        for (int j = 0; j < 3; ++j) c[j] += w * (t[j] / 255.f);
      }
      float3 tn = f3(2.f * c[0] - 1.f, 2.f * c[1] - 1.f, 2.f * c[2] - 1.f);
      N = norm3(add3(add3(mul3(T, tn.x), mul3(Bo, tn.y)), mul3(N, tn.z)));
    }
  }
  float nx = N.x, ny = N.y, nz = N.z;
  float inv = 1.f;
  depth[p] = best;
  normal[p] = nx * inv; normal[HW + p] = ny * inv; normal[2 * HW + p] = nz * inv;
  const float* col = mat_color + 3 * mat[s.src];
  albedo[p] = col[0]; albedo[HW + p] = col[1]; albedo[2 * HW + p] = col[2];
}

std::vector<torch::Tensor> raster_cuda(torch::Tensor pos, torch::Tensor nrm, torch::Tensor mat, torch::Tensor mat_color,
                                       std::vector<double> cam, int H, int W, double near_, torch::Tensor uv,
                                       torch::Tensor mat_nmap, torch::Tensor nmap) {
  TORCH_CHECK(pos.is_cuda() && pos.scalar_type() == torch::kFloat && pos.is_contiguous(), "pos: contiguous float32 cuda [T,3,3]");
  TORCH_CHECK(cam.size() == 16, "cam: R(9) t(3) fx fy cx cy");
  static_assert(sizeof(STri) == 96, "STri must be 24 words");
  int T = pos.size(0);
  Cam c;
  for (int i = 0; i < 9; ++i) c.R[i] = (float)cam[i];
  for (int i = 0; i < 3; ++i) c.t[i] = (float)cam[9 + i];
  c.fx = cam[12]; c.fy = cam[13]; c.cx = cam[14]; c.cy = cam[15]; c.near_ = (float)near_;
  c.H = H; c.W = W; c.tilesX = (W + TILE - 1) / TILE; c.tilesY = (H + TILE - 1) / TILE;
  int ntile = c.tilesX * c.tilesY;
  auto st = at::cuda::getCurrentCUDAStream();
  auto iopt = pos.options().dtype(torch::kInt32);
  auto tris = torch::empty({2 * (int64_t)T, 24}, pos.options());
  auto count = torch::zeros({ntile}, iopt);
  vertex_kernel<<<(T + 127) / 128, 128, 0, st>>>(pos.data_ptr<float>(), T, c, reinterpret_cast<STri*>(tris.data_ptr<float>()),
                                                 count.data_ptr<int>());
  auto offset = torch::zeros({ntile + 1}, iopt);
  offset.slice(0, 1, ntile + 1).copy_(torch::cumsum(count, 0).to(torch::kInt32));
  int total = offset[ntile].item<int>();
  auto list = torch::empty({std::max(total, 1)}, iopt);
  auto cursor = torch::zeros({ntile}, iopt);
  fill_kernel<<<(2 * T + 127) / 128, 128, 0, st>>>(reinterpret_cast<STri*>(tris.data_ptr<float>()), 2 * T, c.tilesX,
                                               offset.data_ptr<int>(), cursor.data_ptr<int>(), list.data_ptr<int>());
  auto fopt = pos.options();
  auto depth = torch::empty({H, W}, fopt), normal = torch::empty({3, H, W}, fopt), albedo = torch::empty({3, H, W}, fopt);
  auto id = torch::empty({H, W}, iopt);
  raster_kernel<<<dim3(c.tilesX, c.tilesY), dim3(TILE, TILE), 0, st>>>(
      reinterpret_cast<STri*>(tris.data_ptr<float>()), offset.data_ptr<int>(), list.data_ptr<int>(), pos.data_ptr<float>(),
      nrm.data_ptr<float>(), uv.numel() ? uv.data_ptr<float>() : nullptr, mat.data_ptr<int>(), mat_color.data_ptr<float>(),
      mat_nmap.numel() ? mat_nmap.data_ptr<int>() : nullptr, nmap.numel() ? nmap.data_ptr<uint8_t>() : nullptr,
      nmap.numel() ? (int)nmap.size(1) : 0, H, W, c.tilesX, depth.data_ptr<float>(), normal.data_ptr<float>(),
      albedo.data_ptr<float>(), id.data_ptr<int>());
  return {depth, normal, albedo, id, count};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("raster", &raster_cuda); }
