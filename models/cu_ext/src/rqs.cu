#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <math.h>

#include <stdexcept>

#define KMAX 32

inline __device__ __host__ uint32_t div_round_up(uint32_t a, uint32_t b) {
    return (a+b-1)/b;
}

__device__ int searchsorted(int K, float* cdf, float u) {
     // sample us over cdf
    int left = 0;
    int right = K-1;
    int mid;
    
    // first i such that u<=cdf[i]
    while (left<right) {
        mid = (left+right)/2;
        if (cdf[mid]<u) {
            left = mid + 1;
        } else {
            right = mid;
        }
    }
    
    return left;
}



template <bool inverse, int K> 
__global__ void rqs_kernel (
    int32_t B, int32_t D,
    int32_t input_dim,
    float* xy_g, // Bx2xK
    float* d_g,  // Bx(K+1)
    float* input_g, // Bx2
    float* logdet_g // Bx1
) {
    int b_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (b_idx>=B) {
        return;
    }
    float sorted_v[K];
    
    xy_g += b_idx*2*K;
    d_g += b_idx*D;
    input_g += b_idx*2;
    logdet_g += b_idx;
    
    float input = input_g[input_dim];
   
    if (inverse) {
        #pragma unroll
        for (int i=0; i<K; i++) {
            sorted_v[i] = xy_g[i+K];
        }
    } else {
        #pragma unroll
        for (int i=0; i<K; i++) {
            sorted_v[i] = xy_g[i];
        }
    }

    int idx = searchsorted(K,sorted_v,input);
    
    
    float x0 = -1.0f;
    float y0 = -1.0f;
    if (idx>0) {
        if (inverse) {
            x0 = xy_g[idx-1];
            y0 = sorted_v[idx-1];
        } else {
            x0 = sorted_v[idx-1];
            y0 = xy_g[K+idx-1];
        }
    }
    
    float dx0;
    float dy0;
    
    if (inverse) {
        dx0 = xy_g[idx]-x0;
        dy0 = sorted_v[idx]-y0;
    } else {
        dx0 = sorted_v[idx]-x0;
        dy0 = xy_g[K+idx]-y0;
    } 
    float d_ = dy0/dx0;
    
    float d0 = d_g[idx];
    float d1 = d_g[(idx+1)%D];
    
    if (inverse) {
        float a = (input-y0) * (d0+d1-2*d_) + dy0 * (d_-d0);
        float b = dy0*d0 - (input-y0) * (d0+d1-2*d_);
        float c = -d_ * (input-y0);
        
        float discriminant = b*b - 4.0f*a*c;
        discriminant = fmaxf(discriminant,0.0f);
        float root = ((2.0f*c)/(-b-sqrtf(discriminant)));
        input_g[input_dim] = root*dx0 + x0;

        float theta_one_minus_theta = root * (1-root);
        float denominator = d_ + (d0+d1-2*d_) * theta_one_minus_theta;
        float derivative_numerator = d_*d_ * (
            d1*root*root + 2*d_*theta_one_minus_theta
            + d0*(1-root)*(1-root));
        float logdet = logf(derivative_numerator)-2*logf(denominator);
        logdet_g[0] -= logdet;
    } else {
        float theta = (input-x0)/dx0;
        float theta_one_minus_theta = theta*(1-theta);

        float numerator = dy0 * (d_*theta*theta + d0*theta_one_minus_theta);
        float denominator = d_ + (d0+d1-2*d_) * theta_one_minus_theta;
        input_g[input_dim] = y0 + numerator/denominator;

        float derivative_numerator = d_*d_ * (
            d1*theta*theta + 2*d_*theta_one_minus_theta
            + d0*(1 - theta)*(1 - theta));
        float logdet = logf(derivative_numerator) - 2*logf(denominator);
        logdet_g[0] -= logdet;
    }
}


template <int K> 
__global__ void vrqs_pdf_kernel (
    int32_t B, int32_t D,
    float* xy_g, // Bx3x2xK
    float* d_g,  // Bx3xD
    float* input_g, // B
    float* pdf_g // Bx3
) {
    int b_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (b_idx>=B) {
        return;
    }
    float sorted_v[K];
    
    xy_g += b_idx*3*2*K;
    d_g += b_idx*3*D;
    pdf_g += b_idx*3;
    
    float input = input_g[b_idx];
   
    for (int channel=0; channel<3; channel++) {
        #pragma unroll
        for (int i=0; i<K; i++) {
            sorted_v[i] = xy_g[channel*2*K+K+i];
        }

        int idx = searchsorted(K,sorted_v,input);

        float x0 = -1.0f;
        float y0 = -1.0f;
        if (idx>0) {
            x0 = xy_g[channel*2*K+idx-1];
            y0 = sorted_v[idx-1];
        }
        float dx0 = xy_g[channel*2*K+idx]-x0;
        float dy0 = sorted_v[idx]-y0;
        float d_ = dy0/dx0;

        float d0 = d_g[channel*D+idx];
        float d1 = d_g[channel*D+(idx+1)%D];

        float a = (input-y0) * (d0+d1-2*d_) + dy0 * (d_-d0);
        float b = dy0*d0 - (input-y0) * (d0+d1-2*d_);
        float c = -d_ * (input-y0);

        float discriminant = b*b - 4.0f*a*c;
        discriminant = fmaxf(discriminant,0.0f);
        float root = ((2.0f*c)/(-b-sqrtf(discriminant)));

        float theta_one_minus_theta = root * (1-root);
        float denominator = d_ + (d0+d1-2*d_) * theta_one_minus_theta;
        float derivative_numerator = d_*d_ * (
            d1*root*root + 2*d_*theta_one_minus_theta
            + d0*(1-root)*(1-root));
        pdf_g[channel] = (denominator*denominator)/derivative_numerator;
    }
}


template <int K> 
__global__ void vrqs_sample_kernel (
    int32_t B, int32_t D,
    int* channel_g, // B
    float* xy_g, // Bx3x2xK
    float* d_g,  // Bx3xD
    float* input_g, // B
    float* output_g, //B
    float* pdf_g // Bx3
) {
    int b_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (b_idx>=B) {
        return;
    }
    float sorted_v[K];
    
    xy_g += b_idx*3*2*K;
    d_g += b_idx*3*D;
    pdf_g += b_idx*3;
    input_g += b_idx;
    output_g += b_idx;
    
    int channel = channel_g[b_idx];
    float input = input_g[0];
   
    #pragma unroll
    for (int i=0; i<K; i++) {
        sorted_v[i] = xy_g[channel*2*K+i]; // store x
    }
    
    int idx = searchsorted(K,sorted_v,input);
    float x0 = -1.0f;
    float y0 = -1.0f;
    if (idx>0) {
        x0 = sorted_v[idx-1];
        y0 = xy_g[channel*2*K+K+idx-1];
    }
    float dx0 = sorted_v[idx]-x0;
    float dy0 = xy_g[channel*2*K+K+idx]-y0;
    float d_ = dy0/dx0;

    float d0 = d_g[channel*D+idx];
    float d1 = d_g[channel*D+(idx+1)%D];
    
    float theta = (input-x0)/dx0;
    float theta_one_minus_theta = theta*(1-theta);

    float numerator = dy0 * (d_*theta*theta + d0*theta_one_minus_theta);
    float denominator = d_ + (d0+d1-2*d_) * theta_one_minus_theta;
    input = y0 + numerator/denominator;

    // store sample back
    output_g[0] = input;
    
    float derivative_numerator = d_*d_ * (
            d1*theta*theta + 2*d_*theta_one_minus_theta 
            + d0*(1-theta)*(1-theta));
    pdf_g[channel] = (denominator*denominator)/derivative_numerator;
    
    
    // pdf of others
    for (int offset=0; offset<2; offset++) {
        channel = (channel+1)%3;
        
        #pragma unroll
        for (int i=0; i<K; i++) { // store y
            sorted_v[i] = xy_g[channel*2*K+K+i];
        }
        
        idx = searchsorted(K,sorted_v,input);
        
        x0 = -1.0f;
        y0 = -1.0f;
        if (idx>0) {
            x0 = xy_g[channel*2*K+idx-1];
            y0 = sorted_v[idx-1];
        }
        dx0 = xy_g[channel*2*K+idx]-x0;
        dy0 = sorted_v[idx]-y0;
        d_ = dy0/dx0;

        d0 = d_g[channel*D+idx];
        d1 = d_g[channel*D+(idx+1)%D];
        
        
        float a = (input-y0) * (d0+d1-2*d_) + dy0 * (d_-d0);
        float b = dy0*d0 - (input-y0) * (d0+d1-2*d_);
        float c = -d_ * (input-y0);

        float discriminant = b*b - 4.0f*a*c;
        discriminant = fmaxf(discriminant,0.0f);
        float root = ((2.0f*c)/(-b-sqrtf(discriminant)));

        float theta_one_minus_theta = root * (1-root);
        denominator = d_ + (d0+d1-2*d_) * theta_one_minus_theta;
        derivative_numerator = d_*d_ * (
            d1*root*root + 2*d_*theta_one_minus_theta
            + d0*(1-root)*(1-root));
        pdf_g[channel] = (denominator*denominator)/derivative_numerator;
    }
}





void rqs(
    torch::Tensor xy,
    torch::Tensor d,
    torch::Tensor input,
    torch::Tensor logdet,
    int input_dim,
    bool inverse
) {
    at::cuda::CUDAStream stream = at::cuda::getCurrentCUDAStream();
    int B = xy.size(0);
    int K = xy.size(2);
    int D = d.size(1); // = K if circ else K+1

    dim3 blocks = dim3(div_round_up(B,512),1,1);
    
    switch (K) {
        case 32:
            if (inverse) {
                rqs_kernel<true,32><<<blocks,512,0,stream>>>(
                    B, D, input_dim,
                    xy.data_ptr<float>(),
                    d.data_ptr<float>(),
                    input.data_ptr<float>(),
                    logdet.data_ptr<float>()
                );break;
            } else {
                rqs_kernel<false,32><<<blocks,512,0,stream>>>(
                    B, D, input_dim,
                    xy.data_ptr<float>(),
                    d.data_ptr<float>(),
                    input.data_ptr<float>(),
                    logdet.data_ptr<float>()
                );break;
            }
        case 16:
            if (inverse) {
                rqs_kernel<true,16><<<blocks,512,0,stream>>>(
                    B, D, input_dim,
                    xy.data_ptr<float>(),
                    d.data_ptr<float>(),
                    input.data_ptr<float>(),
                    logdet.data_ptr<float>()
                );break;
            } else {
                rqs_kernel<false,16><<<blocks,512,0,stream>>>(
                    B, D, input_dim,
                    xy.data_ptr<float>(),
                    d.data_ptr<float>(),
                    input.data_ptr<float>(),
                    logdet.data_ptr<float>()
                );break;
            }
        default: throw std::runtime_error{"rqs: K must be 16, 32"};
    }
}


void vrqs_pdf(
    torch::Tensor xy,
    torch::Tensor d,
    torch::Tensor input,
    torch::Tensor pdf
) {
    at::cuda::CUDAStream stream = at::cuda::getCurrentCUDAStream();
    int B = xy.size(0);
    int K = xy.size(3);
    int D = d.size(2); // = K if circ else K+1
    
    dim3 blocks = dim3(div_round_up(B,512),1,1);
    
    switch (K) {
        case 32:
            vrqs_pdf_kernel<32><<<blocks,512,0,stream>>>(
                B, D,
                xy.data_ptr<float>(),
                d.data_ptr<float>(),
                input.data_ptr<float>(),
                pdf.data_ptr<float>()
            );break;
        case 16:
            vrqs_pdf_kernel<16><<<blocks,512,0,stream>>>(
                B, D,
                xy.data_ptr<float>(),
                d.data_ptr<float>(),
                input.data_ptr<float>(),
                pdf.data_ptr<float>()
            );break;
        default: throw std::runtime_error{"vrqs pdf: K must be 16, 32"};
    }
}


void vrqs_sample(
    torch::Tensor channel,
    torch::Tensor xy,
    torch::Tensor d,
    torch::Tensor input,
    torch::Tensor output,
    torch::Tensor pdf
) {
    at::cuda::CUDAStream stream = at::cuda::getCurrentCUDAStream();
    int B = xy.size(0);
    int K = xy.size(3);
    int D = d.size(2); // = K if circ else K+1
    
    dim3 blocks = dim3(div_round_up(B,512),1,1);
    
    switch (K) {
        case 32:
            vrqs_sample_kernel<32><<<blocks,512,0,stream>>>(
                B, D,
                channel.data_ptr<int>(),
                xy.data_ptr<float>(),
                d.data_ptr<float>(),
                input.data_ptr<float>(),
                output.data_ptr<float>(),
                pdf.data_ptr<float>()
            );break;
        case 16:
            vrqs_sample_kernel<16><<<blocks,512,0,stream>>>(
                B, D,
                channel.data_ptr<int>(),
                xy.data_ptr<float>(),
                d.data_ptr<float>(),
                input.data_ptr<float>(),
                output.data_ptr<float>(),
                pdf.data_ptr<float>()
            );break;
        default: throw std::runtime_error{"vrqs sample: K must be 16, 32"};
    }
}