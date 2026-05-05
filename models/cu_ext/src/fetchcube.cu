#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <math.h>

#include <stdexcept>
#include "cuda_math.h"


inline __device__ __host__ uint32_t div_round_up(uint32_t a, uint32_t b) {
    return (a+b-1)/b;
}


/**
    cubemap-direction coordinate transformation
    following convention:
    [(1,2),(2,0),(0,1)]
    (1,u,v),(u,1,v),(u,v,1)
    (-1,-u,-v),(-u,-1,-v),(-u,-v,-1)
*/

__device__ float3 cube2xyz(int j, int i, int side, int N) {
    float u = 2.0f * (((float)i + 0.5f) / (float)N) - 1.0f;
    float v = 2.0f * (((float)j + 0.5f) / (float)N) - 1.0f;

    switch (side) {
        case 0: return safeNormalize(make_float3(1.0f,u,v));
        case 1: return safeNormalize(make_float3(u,1.0f,v));
        case 2: return safeNormalize(make_float3(u,v,1.0f));
        case 3: return safeNormalize(make_float3(-1.0f,u,v));
        case 4: return safeNormalize(make_float3(u,-1.0f,v));
        case 5: return safeNormalize(make_float3(u,v,-1.0f));
    }
    return make_float3(0,0,0);
}

__device__ float3 xyz2cube(float3 wi) {
    float tmax = abs(wi.x);
    float3 uvw;
    if (tmax>abs(wi.y)) {
        if (tmax>abs(wi.z)) {
            uvw.z = wi.x>0? 0:3;
            uvw.x=wi.y/tmax;
            uvw.y=wi.z/tmax;
        } else {
            tmax = abs(wi.z);
            uvw.z = wi.z>0? 2:5;
            uvw.x = wi.x/tmax;
            uvw.y = wi.y/tmax;
        }
    } else {
        tmax = abs(wi.y);
        if (tmax>abs(wi.z)) {
            uvw.z = wi.y>0? 1:4;
            uvw.x = wi.x/tmax;
            uvw.y = wi.z/tmax;
        } else {
            tmax = abs(wi.z);
            uvw.z = wi.z>0? 2:5;
            uvw.x = wi.x/tmax;
            uvw.y = wi.y/tmax;
        }
    }
    uvw.x = uvw.x*0.5+0.5;
    uvw.y = uvw.y*0.5+0.5;
    return uvw;
}


// bilinear interpolate a specific mip level
template <int C>
__device__ void lerp_cube(
    float4* img,
    float3 uvw,
    int resolution,
    float4* f
) {
    float u = clamp(uvw.x*(resolution-1),0.0f,float(resolution-1));
    float v = clamp(uvw.y*(resolution-1),0.0f,float(resolution-1));

    int u0 = int(floor(u));
    int u1 = int(ceil(u));
    int v0 = int(floor(v));
    int v1 = int(ceil(v));
    u = u-u0;
    v = v-v0;

    float _u = (1-u);
    float _v = (1-v);

    float w[4] = {
        _u*_v,_u*v,
        u*_v,u*v
    };

    int idx[4] = {
        (u0*resolution+v0)*C,
        (u0*resolution+v1)*C,
        (u1*resolution+v0)*C,
        (u1*resolution+v1)*C
    };

    #pragma unroll
    for (int i=0; i<4; i++){
        #pragma unroll
        for (int c=0; c<C; c++) {
            f[c] += w[i]*img[idx[i]+c];
        }
    }
}


// bilinear interpolate a cube map query
template <int C>
__global__ void fetch_cube_kernel(
    int32_t B,
    float4* img, //6xresxresxC
    float* wi_, // Bx3
    const int resolution,
    float4* ret //BxC
) {
    int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b>=B) {
        return;
    }

    wi_ += b*3;
    ret += b*C;
    float3 wi = make_float3(wi_[0],wi_[1],wi_[2]);
    float3 uvw = xyz2cube(wi);

    float4 f[C];
    #pragma unroll
    for (int c=0; c<C; c++) {
        f[c] = make_float4(0.0f);
    }
    int offset = int(uvw.z)*resolution*resolution*C;
    lerp_cube<C>(img+offset, uvw, resolution, f);

    #pragma unroll
    for (int c=0; c<C; c++) {
        ret[c] = f[c];
    }
}


// gradient respect to uv
template <int C>
__device__ void imguv_bwd(float4* img, float4* g, 
            float2 uv,
            int resolution, 
            float* duv, float4* img_grad) {
    float u = clamp(uv.x*(resolution-1),0.0f,float(resolution-1));
    float v = clamp(uv.y*(resolution-1),0.0f,float(resolution-1));

    int u0 = int(floor(u));
    int u1 = int(ceil(u));
    int v0 = int(floor(v));
    int v1 = int(ceil(v));
    u = u-u0;
    v = v-v0;

    float _u = (1-u);
    float _v = (1-v);
    
    int idx[4] = {(u0*resolution+v0)*C,(u0*resolution+v1)*C,(u1*resolution+v0)*C,(u1*resolution+v1)*C};
    float gf[4] = {0.0f,0.0f,0.0f,0.0f};
    float w[4] = {
        _u*_v,_u*v,
        u*_v,u*v
    };
    
    #pragma unroll
    for (int k=0; k<4; k++) {
        #pragma unroll
        for (int c=0; c<C; c++) {
            float* f1 = (float*)(img_grad+idx[k]+c);
            atomicAdd(f1,w[k]*g[c].x);
            atomicAdd(f1+1,w[k]*g[c].y);
            atomicAdd(f1+2,w[k]*g[c].z);
            atomicAdd(f1+3,w[k]*g[c].w);
        }
    }


    #pragma unroll
    for (int k=0; k<4; k++) {
        #pragma unroll
        for (int c=0; c<C; c++) {
            gf[k] += dot(g[c],img[idx[k]+c]);
        }
    }
    
    
    // du
    w[0] = -_v;w[1] = -v;
    w[2] = _v;w[3] = v;
    #pragma unroll
    for (int k=0; k<4; k++) {
        duv[0] += w[k]*gf[k]*(resolution-1);
    }

    //dv
    w[0] = -_u;w[1] = _u;
    w[2] = -u;w[3] = u;
    #pragma unroll
    for (int k=0; k<4; k++) {
        duv[1] += w[k]*gf[k]*(resolution-1);
    }
}

// gradient from cubemap uv to direction
__device__ float3 xyz2cube_bwd(int side, float3 wi, float* duv) {
    float3 ret;
    switch (side) {
        case 0:
            ret.x = -(wi.y*duv[0]+wi.z*duv[1])/(wi.x*wi.x);
            ret.y = duv[0]/wi.x;
            ret.z = duv[1]/wi.x;
            break;
        case 1:
            ret.y = -(wi.x*duv[0]+wi.z*duv[1])/(wi.y*wi.y);
            ret.x = duv[0]/wi.y;
            ret.z = duv[1]/wi.y;
            break; 
        case 2: 
            ret.z = -(wi.x*duv[0]+wi.y*duv[1])/(wi.z*wi.z);
            ret.x = duv[0]/wi.z;
            ret.y = duv[1]/wi.z;
            break;
        case 3:
            ret.x = (wi.y*duv[0]+wi.z*duv[1])/(wi.x*wi.x);
            ret.y = -duv[0]/wi.x;
            ret.z = -duv[1]/wi.x;
            break;
        case 4:
            ret.y = (wi.x*duv[0]+wi.z*duv[1])/(wi.y*wi.y);
            ret.x = -duv[0]/wi.y;
            ret.z = -duv[1]/wi.y;
            break; 
        case 5: 
            ret.z = (wi.x*duv[0]+wi.y*duv[1])/(wi.z*wi.z);
            ret.x = -duv[0]/wi.z;
            ret.y = -duv[1]/wi.z;
            break;
    }    
    return ret*0.5f;
}


// gradient of cubemap query respect to feature, query direction, and roughness
template <int C>
__global__ void fetch_cube_bwd_kernel(
    int32_t B,
    float4* grad_in, //BxC
    float4* img, //6xHxHxC
    float* wi_, 
    const int resolution,
    float4* img_grad, //6xHxHxC
    float* wi_grad //Bx3
) {
    int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b>=B) {
        return;
    }

    grad_in += b*C;
    wi_ += b*3;
    wi_grad += b*3;

    float4 g[C];
    #pragma unroll
    for (int c=0; c<C; c++) {
        g[c] = grad_in[c];
    }

    float3 wi = make_float3(wi_[0],wi_[1],wi_[2]);
    float3 uvw = xyz2cube(wi);
    float2 uv = make_float2(uvw.x,uvw.y);
    int side = int(uvw.z);

    float duv[2] = {0.0f,0.0f};

    int offset = side*resolution*resolution*C;
    imguv_bwd<C>(img+offset, g, uv, resolution, duv,img_grad+offset);
    
    
    uvw = xyz2cube_bwd(side, wi, duv);

    wi_grad[0] = uvw.x;
    wi_grad[1] = uvw.y;
    wi_grad[2] = uvw.z;
}






////////////////////////////////////////////////////////////////////////////
// only support feature size of 4, 8, 16, 32

void fetch_cube(
    torch::Tensor img,
    torch::Tensor wi,
    int C,
    torch::Tensor ret
) {
    at::cuda::CUDAStream stream = at::cuda::getCurrentCUDAStream();
    int32_t B = wi.size(0);
    const int32_t resolution = img.size(1);
    dim3 blocks = dim3(div_round_up(B,512),1,1);
    switch (C) {
        case 4: fetch_cube_kernel<1><<<blocks,512,0,stream>>>(
            B,
            (float4*)img.data_ptr<float>(),
            wi.data_ptr<float>(),
            resolution,
            (float4*)ret.data_ptr<float>());break;

        case 8: fetch_cube_kernel<2><<<blocks,512,0,stream>>>(
            B,
            (float4*)img.data_ptr<float>(),
            wi.data_ptr<float>(),
            resolution,
            (float4*)ret.data_ptr<float>());break;
        
        case 16: fetch_cube_kernel<4><<<blocks,512,0,stream>>>(
            B,
            (float4*)img.data_ptr<float>(),
            wi.data_ptr<float>(),
            resolution,
            (float4*)ret.data_ptr<float>());break;
        
        case 32: fetch_cube_kernel<8><<<blocks,512,0,stream>>>(
            B,
            (float4*)img.data_ptr<float>(),
            wi.data_ptr<float>(),
            resolution,
            (float4*)ret.data_ptr<float>());break;

        case 64: fetch_cube_kernel<16><<<blocks,512,0,stream>>>(
            B,
            (float4*)img.data_ptr<float>(),
            wi.data_ptr<float>(),
            resolution,
            (float4*)ret.data_ptr<float>());break;

        case 128: fetch_cube_kernel<32><<<blocks,512,0,stream>>>(
            B,
            (float4*)img.data_ptr<float>(),
            wi.data_ptr<float>(),
            resolution,
            (float4*)ret.data_ptr<float>());break;

        default: throw std::runtime_error{"Feature Cube: C must be 4, 8, 16, 32, 64, 128"};
    }
}


void fetch_cube_bwd(
    torch::Tensor grad_in,
    torch::Tensor img, 
    torch::Tensor wi,
    int C,
    torch::Tensor img_grad,
    torch::Tensor wi_grad
) {
    at::cuda::CUDAStream stream = at::cuda::getCurrentCUDAStream();
    int32_t B = wi.size(0);
    const int32_t resolution = img.size(1);
    dim3 blocks = dim3(div_round_up(B,512),1,1);
    switch (C) {
        case 4: fetch_cube_bwd_kernel<1><<<blocks,512,0,stream>>>(
            B,
            (float4*)grad_in.data_ptr<float>(),
            (float4*)img.data_ptr<float>(),
            wi.data_ptr<float>(),
            resolution,
            (float4*)img_grad.data_ptr<float>(),
            wi_grad.data_ptr<float>());break;

        case 8: fetch_cube_bwd_kernel<2><<<blocks,512,0,stream>>>(
            B,
            (float4*)grad_in.data_ptr<float>(),
            (float4*)img.data_ptr<float>(),
            wi.data_ptr<float>(),
            resolution,
            (float4*)img_grad.data_ptr<float>(),
            wi_grad.data_ptr<float>());break;
        
        case 16: fetch_cube_bwd_kernel<4><<<blocks,512,0,stream>>>(
            B,
            (float4*)grad_in.data_ptr<float>(),
            (float4*)img.data_ptr<float>(),
            wi.data_ptr<float>(),
            resolution,
            (float4*)img_grad.data_ptr<float>(),
            wi_grad.data_ptr<float>());break;

        case 32: fetch_cube_bwd_kernel<8><<<blocks,512,0,stream>>>(
            B,
            (float4*)grad_in.data_ptr<float>(),
            (float4*)img.data_ptr<float>(),
            wi.data_ptr<float>(),
            resolution,
            (float4*)img_grad.data_ptr<float>(),
            wi_grad.data_ptr<float>());break;
            
        case 64: fetch_cube_bwd_kernel<16><<<blocks,512,0,stream>>>(
            B,
            (float4*)grad_in.data_ptr<float>(),
            (float4*)img.data_ptr<float>(),
            wi.data_ptr<float>(),
            resolution,
            (float4*)img_grad.data_ptr<float>(),
            wi_grad.data_ptr<float>());break;

        case 128: fetch_cube_bwd_kernel<32><<<blocks,512,0,stream>>>(
            B,
            (float4*)grad_in.data_ptr<float>(),
            (float4*)img.data_ptr<float>(),
            wi.data_ptr<float>(),
            resolution,
            (float4*)img_grad.data_ptr<float>(),
            wi_grad.data_ptr<float>());break;

        default: throw std::runtime_error{"Feature Cube: C must be 4, 8, 16, 32, 64, 128"};
    }   
}