import torch
import math


def angle2xyz(theta,phi):
    z = torch.cos(theta)
    r = torch.sin(theta)
    return torch.stack([
        torch.cos(phi)*r,
        torch.sin(phi)*r,
        z
    ],-1)

def xyz2angle(xyz):
    phi = torch.atan2(xyz[...,1],xyz[...,0])
    theta = torch.acos(xyz[...,2])
    return theta,phi


def sample_hemisphere(sample2):
    theta = torch.acos(sample2[...,0])
    phi = sample2[...,1]*2*math.pi
    return angle2xyz(theta,phi)


def sample_cos(sample2):
    theta = torch.acos(sample2[...,0].sqrt())
    phi = sample2[...,1]*2*math.pi
    return angle2xyz(theta,phi)

def sample_sphere(sample2):
    theta = torch.acos(1-2*sample2[...,0])
    phi = sample2[...,1]*2*math.pi
    return angle2xyz(theta,phi)