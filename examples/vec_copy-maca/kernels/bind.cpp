// pybind11 surface of vec_copy_maca.maca.
//
// Compiled by torch.utils.cpp_extension.load as ordinary host C++; the device
// code and its launcher arrive through libvec_copy_maca.so, built next door by
// mxcc.  No torch-internal symbol is referenced: the stream comes from
// at::cuda::getCurrentCUDAStream, a stable torch export.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

extern "C" int vec_copy_launch(const float* src, float* dst, int n,
                               void* stream);

torch::Tensor vec_copy(torch::Tensor src) {
    TORCH_CHECK(src.is_cuda(), "vec_copy: src must be a device tensor");
    TORCH_CHECK(src.scalar_type() == torch::kFloat32, "vec_copy: src must be f32");
    TORCH_CHECK(src.is_contiguous(), "vec_copy: src must be contiguous");
    auto dst = torch::empty_like(src);
    const int n = static_cast<int>(src.numel());
    const int rc = vec_copy_launch(
        src.data_ptr<float>(), dst.data_ptr<float>(), n,
        reinterpret_cast<void*>(at::cuda::getCurrentCUDAStream().stream()));
    TORCH_CHECK(rc == 0, "vec_copy: launch failed with ", rc);
    return dst;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("vec_copy", &vec_copy, "out = copy(src) (MACA C .maca kernel)");
}
