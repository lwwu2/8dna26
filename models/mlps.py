import torch
import torch.nn as nn

import math
from .cu_ext import fetch_cube



def make_mlp(Ci, Co, C, D, act='ReLU'):
    act = getattr(nn,act)
    mlps = [nn.Linear(Ci,C),act()]
    for _ in range(D):
        mlps.append(nn.Linear(C,C))
        mlps.append(act())
    mlps.append(nn.Linear(C,Co))
    return nn.Sequential(*mlps)


def fetch_2d(feature,xy):
    """ Bilinear interpolation of 2D feature grid
    Args:
        feature: CxNxN 2D feature grid
        xy: Bx2 input query in [-1,1]
    Returns:
        BxC interpolated feature
    """
    N = feature.shape[-1]

    xy = (xy*0.5+0.5).mul(N-1).clamp(0,N-1)
    xy0 = xy.floor().long().clamp(0,N-1)
    x1,y1 = xy.ceil().long().clamp(0,N-1).unbind(-1)
    x,y = (xy-xy0).unbind(-1)
    x0,y0 = xy0.unbind(-1)
    
    f = feature[:,y0,x0]*(1-x)*(1-y) + feature[:,y0,x1]*x*(1-y)\
      + feature[:,y1,x0]*(1-x)*y     + feature[:,y1,x1]*x*y
    return f.T


# encoding functions

def make_encoding(_type,**kwargs):
    return globals()[_type](**kwargs)

class Identity(nn.Module):
    def __init__(self, C):
        super().__init__()
        self.Co = C
    def forward(self,x):
        return x


class PositionalEncoding(nn.Module):
    """ Positional encoding by sines and cosines """

    def __init__(self, C, L):
        """
        Args:
            C: input dim
            L: number of frequency bands 
        """
        super(PositionalEncoding, self).__init__()
        self.L = L
        self.Co = (L*2+1)*C
        
    def forward(self, inputs):
        freq = 2**torch.arange(self.L,device=inputs.device)*math.pi
        enc = inputs[:,None]*freq[None,:,None]
        ret = torch.cat([
            torch.sin(enc),
            torch.cos(enc)
        ],-1).flatten(1)
        return torch.cat([inputs,ret],-1)


class Grid1D(nn.Module):
    """ 1D feature grid encoding """

    def __init__(self, N, C, init_sigma=0.1):
        """
        Args:
            N: grid resolution
            C: feature dim
            init_sigma: grid initialization std
        """
        super(Grid1D, self).__init__()
        self.Co = C
        self.N = N
        self.feature = nn.Parameter(torch.randn(C,N)*init_sigma)
    
    def forward(self, x):
        """
        Args:
            x: Bx1 input query in [-1,1]
        Returns:
            BxC interpolated feature
        """
        x = (x.squeeze(-1)*0.5+0.5).mul(self.N-1).clamp(0,self.N-1)
        x0 = x.floor().long().clamp(0,self.N-1)
        x1 = x.ceil().long().clamp(0,self.N-1)
        x = (x-x0)
        
        return (self.feature[:,x0]*(1-x)+self.feature[:,x1]*x).T
    


class Grid2D(nn.Module):
    """ 2D feature grid encoding """

    def __init__(self, N, C, init_sigma=0.1):
        """
        Args:
            N: grid resolution
            C: feature dim
            init_sigma: grid initialization std
        """
        super(Grid2D,self).__init__()
        self.Co = C
        self.N = N
        self.feature = nn.Parameter(torch.randn(C,N,N)*init_sigma)
        
    def forward(self, xy):
        """
        Args:
            xy: Bx2 input query in [-1,1]
        Returns:
            BxC interpolated feature
        """
        return fetch_2d(self.feature, xy)


class Triplane(nn.Module):
    """ Triplane feature grid encoding """

    def __init__(self, N, C, init_sigma=0.1):
        """
        Args:
            N: grid resolution
            C: feature dim
            init_sigma: grid initialization std
        """
        super(Triplane,self).__init__()
        self.Co = C*3
        self.N = N
        self.feature = nn.Parameter(torch.randn(3,C,N,N)*init_sigma)
        
    def forward(self,xyz):
        """
        Args:
            xyz: Bx3 input query in [-1,1]
        Returns:
            BxC interpolated feature
        """
        fxy = fetch_2d(self.feature[0],xyz[:,[0,1]])
        fyz = fetch_2d(self.feature[1],xyz[:,[1,2]])
        fzx = fetch_2d(self.feature[2],xyz[:,[2,0]])
        return torch.cat([fxy,fyz,fzx],-1)    
    


class GridCube(nn.Module):
    """ Cubemap feature grid encoding"""

    def __init__(self, N, C, init_sigma=0.1):
        """
        Args:
            N: grid resolution
            C: feature dim
            init_sigma: grid initialization std
        """
        super(GridCube,self).__init__()
        self.Co = C
        self.N = N
        self.feature = nn.Parameter(torch.randn(6,N,N,C)*init_sigma)
    
    def forward(self, w):
        """
        Args:
            w: Bx3 input query on sphere
        Returns:
            BxC interpolated feature
        """
        return fetch_cube(self.feature,w)
