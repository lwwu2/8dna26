#include <torch/extension.h>

void fetch_cube(
    torch::Tensor img,
    torch::Tensor wi,
    int C,
    torch::Tensor ret
);

void fetch_cube_bwd(
    torch::Tensor grad_in,
    torch::Tensor img, 
    torch::Tensor wi,
    int C,
    torch::Tensor img_grad,
    torch::Tensor wi_grad
);

void rqs(
    torch::Tensor xy,
    torch::Tensor d,
    torch::Tensor input,
    torch::Tensor logdet,
    int input_dim,
    bool inverse
);

void vrqs_pdf(
    torch::Tensor xy,
    torch::Tensor d,
    torch::Tensor input,
    torch::Tensor pdf
);

void vrqs_sample(
    torch::Tensor channel,
    torch::Tensor xy,
    torch::Tensor d,
    torch::Tensor input,
    torch::Tensor output,
    torch::Tensor pdf
);


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fetch_cube", &fetch_cube);
    m.def("fetch_cube_bwd", &fetch_cube_bwd);
    m.def("rqs", &rqs);
    m.def("vrqs_pdf", &vrqs_pdf);
    m.def("vrqs_sample", &vrqs_sample);
}