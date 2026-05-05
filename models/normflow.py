import torch
import torch.nn as nn
import torch.nn.functional as NF

import math

from .mlps import make_mlp, make_encoding
from .cu_ext import cuvrqs_pdf, cuvrqs_sample



class VNormFlow(nn.Module):
    """ Vector-valued rqs normalizing flow"""
    def __init__(self, Cond, C, D, K, encode, act):
        """
        Args:
            Cond: condition dim
            C: hidden dim
            D: network depth
            K: rqs knots
            encode: encoding configuration
            act: activation function
        """
        super().__init__()
        self.K = K
        self.C = C
        self.D = D
        Co = self.K*3+1
        self.Co = Co
        
        self.encode_z = make_encoding(**encode)
        
        # p(z)
        self.mlp_z = make_mlp(Cond,Co*3,C,D,act=act)
        # p(phi | z), phi is circular so one less configuration
        self.mlp_phi = make_mlp(Cond+self.encode_z.Co,(Co-1)*3,C,D,act=act)
        
        self.use_cuvrqs = False # inference cuda v-rqs implementation
        

    @torch.no_grad()
    def pdf(self,inputs, cond):
        """ Vector-valued pdf evaluation
        Args:
            inputs: Bx3 input query on sphere
            cond: BxCond input condition
        Returns:
            Bx3 vector-valued pdf p(z,phi|cond)
        """
        # to (z,phi/pi) in [-1,1]
        z,phi = inputs[...,2],torch.atan2(inputs[...,1],inputs[...,0])/math.pi
        
        # pdf(phi|z,cond)
        params_phi = self.mlp_phi(torch.cat([cond,self.encode_z(z.unsqueeze(-1))],-1))
        if self.use_cuvrqs:
            pdf = cuvrqs_pdf(params_phi,phi)
        else:
            logpdf = vrqs(params_phi,phi.unsqueeze(-1),inverse=True)[1]

        # pdf(z|cond)
        params_z = self.mlp_z(cond)
        if self.use_cuvrqs:
            pdf *= cuvrqs_pdf(params_z,z)
            pdf = pdf/(4*math.pi)
        else:
            logpdf += vrqs(params_z,z.unsqueeze(-1),inverse=True)[1]
            pdf = logpdf.exp()/(4*math.pi)
        
        return pdf
    

    @torch.no_grad()
    def sample(self,channel,inputs,cond):
        """ Pdf sampling of a specific channel
        Args:
            channel: channel to sample
            inputs: Bx2 uniform samples in [-1,1] to transform 
            cond: BxCond input condition
        Returns:
            outputs: Bx3 samples on sphere
            pdf: Bx3 vector-valued pdf
        """
        B = inputs.shape[0]

        # sample z ~ p(z|cond)[channel]
        params_z = self.mlp_z(cond)
        if self.use_cuvrqs:
            z,pdf_z = cuvrqs_sample(channel,params_z,inputs[...,0])
        else:
            z,logpdf_z = vrqs(params_z,inputs[...,0].unsqueeze(-1),
                              inverse=False,channel=channel)
        
        # sample phi ~ p(phi|z,cond)[channel]
        params_phi = self.mlp_phi(torch.cat([cond,self.encode_z(z)],-1))
        if self.use_cuvrqs:
            phi,pdf_phi = cuvrqs_sample(channel,params_phi,inputs[...,1])
            pdf = (pdf_z*pdf_phi) / (4*math.pi)
        else:
            phi,logpdf_phi = vrqs(params_phi,inputs[...,1].unsqueeze(-1),
                                  inverse=False,channel=channel)
            pdf = (logpdf_z+logpdf_phi).exp() / (4*math.pi)
        
        # transform (z,phi) to 3D unit vector
        phi *= math.pi
        r = (1-z*z).relu().sqrt()
        outputs = torch.cat([r*torch.cos(phi),r*torch.sin(phi),z],-1)
        
        return outputs, pdf
        

    def forward(self,inputs,cond):
        """
        Args:
            Bx3: input query on sphere
            cond: BxCond input condition
        Returns:
            Bx3 vector-valued log pdf
        """
        # to (z,phi/pi) in [-1,1]
        z,phi = inputs[...,2],torch.atan2(inputs[...,1],inputs[...,0])/math.pi
        
        # logpdf(phi|z,cond)
        params_phi = self.mlp_phi(torch.cat([cond,self.encode_z(z.unsqueeze(-1))],-1))
        logpdf = vrqs(params_phi,phi.unsqueeze(-1),inverse=True)[1]
        
        # logpdf(z|cond)
        params_z = self.mlp_z(cond)
        logpdf = logpdf + vrqs(params_z,z.unsqueeze(-1),inverse=True)[1]

        return logpdf - math.log(4*math.pi)
    
    
    
#@torch.compile
def vrqs(
    params,
    inputs,
    eps=1e-3,
    inverse=False,
    channel=None
):
    """ Vector-valued rqs coupling
    Args:
        params: Bx3x(3*K+1) or Bx3x3*K rqs knot position + derivative
        inputs: Bx1 input query
        eps: epsilon for knot derivative and knot offset
        inverse: inverse or forward coupling
        channel: which channel to sample, used for forward coupling
    Return:
        - Bx1 transformed inputs
        - Bx1 corresponding negative log derivative
    """
    B = params.shape[0]
    params = params.reshape(B,3,-1)
    K = params.shape[-1] // 3
    
    xy = params[...,:2*K].reshape(B,3,2,K)
    d = params[...,2*K:]
    D = d.shape[-1]
    
    # Bx3x2xK knot position
    xy = xy.softmax(-1).mul(1-K*eps).add(eps)
    xy = NF.pad(xy,(1,0),mode='constant',value=0)
    # Bx3xK knot derivative
    x,y = (xy.cumsum(-1)*2-1).unbind(-2)
    d = eps + NF.softplus(d)
    
    
    if not inverse:
        # sampling only a single channel
        channel = channel.reshape(B,1,1)
        inputs = vrqs_sample(
            x.take_along_dim(channel,1).squeeze(1),
            y.take_along_dim(channel,1).squeeze(1),
            d.take_along_dim(channel,1).squeeze(1),
            inputs
        )

    # always compute derivative from inverse direction
    idx = torch.searchsorted(
        y,inputs.unsqueeze(-2).expand(-1,3,-1),right=True).sub(1).clamp(0,K-1)

    # Bx3
    x0 = x.gather(-1, idx).squeeze(-1)
    dx0 = x.gather(-1,idx+1).squeeze(-1)-x0
    
    # Bx3
    y0 = y.gather(-1, idx).squeeze(-1)
    dy0 = y.gather(-1,idx+1).squeeze(-1)-y0

    # Bx3
    d_ = dy0/dx0
    d0 = d.gather(-1, idx).squeeze(-1)
    d1 = d.gather(-1, (idx+1)%D).squeeze(-1)


    a = (inputs-y0) * (d0+d1-2*d_) + dy0 * (d_-d0)
    b = dy0*d0 - (inputs-y0) * (d0+d1-2*d_)
    c = -d_ * (inputs-y0)

    discriminant = b.pow(2) - 4*a*c
    discriminant = discriminant.relu()

    root = ((2*c)/(-b-torch.sqrt(discriminant)))

    theta_one_minus_theta = root * (1-root)
    denominator = d_ + (d0+d1-2*d_) * theta_one_minus_theta
    derivative_numerator = d_.pow(2) * (
        d1*root.pow(2) + 2*d_*theta_one_minus_theta+ d0*(1-root).pow(2))
    
    return inputs,2*torch.log(denominator)-torch.log(derivative_numerator)
   
    
def vrqs_sample(x,y,d,inputs):
    """ Forward coupling
    Args:
        x: Bx(K+1) knot x position
        y: Bx(K+1) knot y position
        d: BxD knot derivative
        inputs: Bx1 coupling input
    Returns:
        - Bx1 coupling output
    """
    K = x.shape[-1]-1
    D = d.shape[-1]
    
    idx = torch.searchsorted(x,inputs,right=True).sub(1).clamp(0,K-1)
    
    x0 = x.gather(-1, idx)
    dx0 = x.gather(-1,idx+1)-x0

    y0 = y.gather(-1, idx)
    dy0 = y.gather(-1,idx+1)-y0
    
    d_ = dy0/dx0

    d0 = d.gather(-1, idx)
    d1 = d.gather(-1, (idx+1)%D)

    theta = (inputs-x0)/dx0
    theta_one_minus_theta = theta*(1-theta)

    numerator = dy0 * (d_*theta.pow(2) + d0*theta_one_minus_theta)
    denominator = d_ + (d0+d1-2*d_) * theta_one_minus_theta
    outputs = y0 + numerator/denominator
    
    return outputs
