import torch
import mitsuba as mi
mi.set_variant('cuda_ad_rgb')


import torch
from torch.utils.data import Dataset
import torch.nn.functional as NF


from tqdm import tqdm

import sys
sys.path.append('..')
from utils import sample_cos, sample_sphere
from utils.light_transport import volume_scatter, surface_scatter

import importlib
from tqdm import tqdm


class PathSamplingDataset(Dataset):
    """ Online path sampling dataset"""
    def __init__(self,scene,N,H,batch_size,device='cpu',SPP=None,bounce=None):
        """
        Args:
            scene: scene name
            N: xi-sampling strata
            H: wi-sampling strata
            batch_size: training batch size
            device: CUDA device ID
            SPP: path sampling batch size
            bounce: whether model direct scattering
        """
        self.N = N
        self.H = H
        if SPP is None:
            SPP = N
        self.SPP = SPP
        self.batch_size = batch_size
        assert (N*N*H*H)%batch_size==0
        assert (N*N)%SPP == 0
        self.device = device
        self.bounce = bounce
        
        
        # buffer of data samples
        L = N*N*H*H
        self.xi = torch.empty(L,3)
        self.wi = torch.empty(L,3)
        self.xo = torch.empty(L,3)
        self.wo = torch.empty(L,3)
        self.throughput = torch.empty(L,3)
        self.mask = torch.empty(L,dtype=torch.bool)
        

        # data shuffle indices
        self.inds = torch.arange(self.H*self.H*self.N*self.N,device=self.device)
    
        

        # load asset
        get_scene = importlib.import_module(f'scenes.{scene}').get_scene
        scene_dict = get_scene(H)
        self.is_vol = 'vol' in scene_dict['integrator']['type']
        self.scatter_fn = volume_scatter if self.is_vol else surface_scatter
        self.scene = mi.load_dict(scene_dict)
        self.integrator = mi.load_dict({
            'type': 'prbvolpath',
            'max_depth': -1,
            'rr_depth': 5,
            'hide_emitters':False
        })
        
        
    def reload(self, seed):
        """ Re-sample the buffer
        """
        sensor = self.scene.sensors()[0]
        SPP = self.SPP
        #sampler, SPP = self.integrator.prepare(sensor, seed, self.SPP, [])
        device = self.device
        
        # prepare stratas
        i = torch.arange(self.H,device=device)
        k = torch.arange(self.N,device=device)
        strata_xi = torch.stack(torch.meshgrid(i,i,indexing='ij'),-1).float().reshape(-1,1,2)
        strata_wi = torch.stack(torch.meshgrid(k,k,indexing='ij'),-1).float().reshape(1,-1,2)
        
        bbox = self.scene.shapes()[0].bbox()
        
        print('reload dataset')
        for idx in tqdm(range((self.N*self.N)//self.SPP)):
            
            # uniformly sample xi over sphere
            sample2 = torch.rand(self.H*self.H,SPP,2,device=device).add(strata_xi).div(self.H).reshape(-1,2)
            xi = sample_sphere(sample2)

            s,t = mi.coordinate_system(xi)
            M = torch.stack([s.torch(),t.torch(),xi],-1)

            # cosine-hemisphere sample wi over xi-frame
            sample2 = torch.rand(self.H*self.H,SPP,2,device=device).add(strata_wi[:,idx*self.SPP:(idx+1)*self.SPP]).div(self.N).reshape(-1,2)
            wi = sample_cos(sample2)
            wi = (M@wi.unsqueeze(-1)).squeeze(-1)

                        
            d = -wi
            o = xi-mi.math.RayEpsilon*d
            ray = mi.Ray3f(mi.Vector3f(o),mi.Vector3f(d))


            seed = torch.randint(0,torch.iinfo(torch.int32).max,(1,)).item()
            sampler, _ = self.integrator.prepare(sensor, seed, SPP, [])
            

            throughput, depth, xi, xo, wo, occluded = self.scatter_fn(
                self.integrator,
                scene=self.scene,
                sampler=sampler.clone(),
                ray=ray,
                depth=mi.UInt32(0),
                active=mi.Bool(True)
            )
            
            valid = (depth>=1) # keep only samples intersect with the asset 
            occluded |= (depth<self.bounce) # optionally exclude direct scattering
            

            # project exitant ray to the bounding box
            last_ray = mi.Ray3f(xo,wo)
            intersected,_,tmax = bbox.ray_intersect(last_ray)
            valid &= intersected
            xo = last_ray(tmax)
            
            

            throughput = throughput.torch()
            valid = valid.torch().bool().unsqueeze(-1)
            xi = xi.torch()
            xo = (xo-bbox.center()).torch()
            wo = wo.torch()
            occluded = occluded.torch().bool().unsqueeze(-1)

            wo = NF.normalize(wo,dim=-1)
            xo = NF.normalize(xo,dim=-1)

            # prevent nan in training
            wo = torch.where(occluded,xo,wo)
            throughput = torch.where(occluded,0,throughput)
            throughput[throughput.isnan()] = 0
            
            
            idx0 = idx*self.SPP*self.H*self.H
            idx1 = (idx+1)*self.SPP*self.H*self.H
            
            self.xi[idx0:idx1] = xi.cpu()
            self.wi[idx0:idx1] = wi.cpu()
            self.xo[idx0:idx1] = xo.cpu()
            self.wo[idx0:idx1] = wo.cpu()
            self.throughput[idx0:idx1] = throughput.cpu()
            self.mask[idx0:idx1] = valid.squeeze(-1).cpu()
    

    def resample(self,):
        """ shuffle the dataset """
        self.inds[:] = torch.randperm(self.H*self.H*self.N*self.N,device=self.device)
    

    def __len__(self,):
        return (self.H*self.H*self.N*self.N)//self.batch_size
    

    def __getitem__(self, idx):
        b0 = idx*self.batch_size
        b1 = b0+self.batch_size
        ind = self.inds[b0:b1].cpu()
        
        xi = self.xi[ind].to(self.device)
        wi = self.wi[ind].to(self.device)
        xo = self.xo[ind].to(self.device)
        wo = self.wo[ind].to(self.device)
        throughput = self.throughput[ind].to(self.device)
        mask = self.mask[ind].to(self.device)
        
        return {
            'xi': xi,
            'wi': wi,
            'xo': xo,
            'wo': wo,
            'throughput': throughput,
            'mask': mask
        }