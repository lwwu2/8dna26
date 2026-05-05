import torch
import torch.nn.functional as NF
from torch.utils.cpp_extension import load
from torch.cuda.amp import custom_bwd, custom_fwd
from pathlib import Path


_ext_src_root = Path(__file__).parent / 'src'
exts = ['.cpp', '.cu']
_ext_src_files = [
    str(f) for f in _ext_src_root.iterdir() 
    if any([f.name.endswith(ext) for ext in exts])
]

extra_include_paths = []
extra_cflags = ["-O3"]
extra_cuda_cflags = [
    "-O3",
    '-U__CUDA_NO_HALF_OPERATORS__', 
    '-U__CUDA_NO_HALF_CONVERSIONS__', 
    '-U__CUDA_NO_HALF2_OPERATORS__',
]

_ext = load(name='cu8dna_ext', 
            sources=_ext_src_files,
            extra_cflags=extra_cflags,
            extra_cuda_cflags=extra_cuda_cflags,
            extra_include_paths=extra_include_paths)

__all__ = ["_ext"]





""" feature map query """

class _fetch_cube(torch.autograd.Function):
    @staticmethod
    @custom_fwd
    def forward(ctx, img, wi):
        """ Cubemap lookup 
        Args:
            img: 6xHxHxC cubamap featrues
            wi: Bx3 query direction
        Returns:
            BxC queried features
        """
        C = img.shape[-1]
        B = wi.shape[0]
        ret = torch.zeros(B,C,device=wi.device)
        
        _ext.fetch_cube(img.contiguous(),wi.contiguous(),C,ret.contiguous())
        
        ctx.save_for_backward(img,wi)
        return ret
    
    @staticmethod
    @custom_bwd
    def backward(ctx, grad_in):
        """
        Args:
            grad_in: BxC input gradient
        Returns:
            img_grad: 6xHxHxC output cubemap feature gradient
            wi_grad: Bx3 output direction gradient
        """
        img,wi = ctx.saved_tensors
        C = img.shape[-1]
        
        img_grad = torch.zeros(img.shape,device=img.device)
        wi_grad = torch.zeros(wi.shape,device=wi.device)
        
        _ext.fetch_cube_bwd(grad_in.contiguous(),
                          img.contiguous(),wi.contiguous(),C,
                          img_grad.contiguous(),wi_grad.contiguous())
        
        return img_grad, wi_grad
    
fetch_cube = _fetch_cube.apply



""" rqs """

def curqs(
    inputs,logdet,input_dim,
    xy,d,
    inverse=False,eps=1e-3
):
    """ CUDA implementation of forward/inverse rqs coupling
    Args:
        inputs: Bxinput_dim inputs in [-1,1]
        logdet: Bx1 log derivative
        input_dim: input dimension
        xy: knot position
        d: knot derivative
        inverse: if inverse coupling
        eps: knot derivative and offset epsilon
    """
    K = xy.shape[-1]
    xy = xy.softmax(-1).mul(1-K*eps).add(eps).cumsum(-1)*2-1
    d = eps + NF.softplus(d)
    
    _ext.rqs(
        xy.contiguous(),d.contiguous(),
        inputs.contiguous(),logdet.contiguous(),
        input_dim,inverse
    )
    return



def cuvrqs_pdf(params,inputs,eps=1e-3):
    """ CUDA implementation of vector-valued rqs coupling pdf
    Args:
        params: vector-valued rqs knot parameters
        inputs: Bx1 input in [-1,1]
        eps: knot derivatie and offset epsilon
    Returns:
        Bx3 vector-valued pdf
    """
    B = params.shape[0]
    params = params.reshape(B,3,-1)
    K = params.shape[-1] // 3
    xy = params[...,:2*K].reshape(B,3,2,K)
    d = params[...,2*K:]

    # Bx3x2xK
    xy = xy.softmax(-1).mul(1-K*eps).add(eps).cumsum(-1)*2-1
    d = eps + NF.softplus(d)
    
    pdf = torch.zeros(B,3,device=params.device)
    _ext.vrqs_pdf(xy.contiguous(),d.contiguous(),
                  inputs.contiguous(),pdf.contiguous())
    return pdf


def cuvrqs_sample(channel,params,inputs,eps=1e-3):
    """ CUDA implementation of vector-valued rqs sampling
    Args:
        channel: which channel to sample
        params: vector-valued rqs knot parameters
        inputs: Bx1 input sample in [-1,1]
        eps: knot derivatie and offset epsilon
    Returns:
        outputs: Bx1 output sample
        pdf: Bx3 corresponding pdf
    """
    B = params.shape[0]
    params = params.reshape(B,3,-1)
    K = params.shape[-1] // 3
    xy = params[...,:2*K].reshape(B,3,2,K)
    d = params[...,2*K:]

    # Bx3x2xK
    xy = xy.softmax(-1).mul(1-K*eps).add(eps).cumsum(-1)*2-1
    d = eps + NF.softplus(d)
    
    outputs = torch.zeros(B,1,device=params.device)
    pdf = torch.zeros(B,3,device=params.device)
    _ext.vrqs_sample(
        channel.int().contiguous(),
        xy.contiguous(),d.contiguous(),
        inputs.contiguous(),
        outputs.contiguous(),
        pdf.contiguous())
    return outputs, pdf