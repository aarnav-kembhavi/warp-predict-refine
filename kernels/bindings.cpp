#include <torch/extension.h>
std::vector<torch::Tensor> reproject_cuda(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                                          torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                                          std::vector<double>, double, double, double, bool, bool);
std::vector<torch::Tensor> gtaa_fused_cuda(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                                           torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                                           std::vector<double>, double, double, double, double, bool, bool);
torch::Tensor gtaa_resolve_cuda(torch::Tensor, torch::Tensor, torch::Tensor, double);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("reproject", &reproject_cuda);
  m.def("gtaa_fused", &gtaa_fused_cuda);
  m.def("gtaa_resolve", &gtaa_resolve_cuda);
}
