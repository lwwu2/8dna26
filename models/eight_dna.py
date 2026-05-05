import torch
import torch.nn as nn
import torch.nn.functional as NF

import mitsuba as mi
mi.set_variant('cuda_ad_rgb')
import drjit as dr


from .mlps import make_mlp, make_encoding
from .normflow import VNormFlow




class EightDNA(nn.Module):
    """ 8DNA implementation

    Note we use incident (xi, wi) to denode ray from camera,
    and exitant (xo, wo) to denote ray from light,
    rather than the opposite as in the paper 
    """

    def __init__(
            self,
            xo, wo, albedo,
            encode_xi, encode_wi, encode_xo
        ):
        """
        Args:
            xo: p(xo|xi,wi) config
            wo: p(wo|xo,xi,wi) config
            albedo: albedo(xi,wi) config
            encode_xi: xi encoding
            encode_wi: wi encoding
            encode_xo: xo encoding
        """
        super(EightDNA,self).__init__()
        
        # input encodings
        self.encode_xi = make_encoding(**encode_xi)
        self.encode_wi = make_encoding(**encode_wi)
        self.encode_xo = make_encoding(**encode_xo)
    
        # distribution network
        Cond = self.encode_xi.Co + self.encode_wi.Co
        self.flow_xo = VNormFlow(Cond=Cond,**xo)
        self.flow_wo = VNormFlow(Cond=Cond+self.encode_xo.Co,**wo)
    
        # albedo network
        self.albedo = make_mlp(Ci=Cond,Co=3,**albedo)

        self.C = albedo.C
        self.D = albedo.D
    

    def encode_cond(self, xi, wi):
        """ Encoding xi, wi
        Args:
            xi: Bx3 incident position
            wi: Bx3 incident direction
        Returns:
            BxCond encoded feature
        """
        return torch.cat([
            self.encode_xi(xi),
            self.encode_wi(wi)
        ],-1)
    

    def forward(self,xi, wi, xo, wo):
        """ Compute logp(xo,wo|xi,wi) and albedo(xi,wi) for training
        Args:
            xi,wi: Bx3 incident location/direction
            xo,wo: Bx3 exitant location/direction
        Returns:
            albedo: Bx3 albedo
            logpdf: Bx3 logpdf
        """
        cond = self.encode_cond(xi,wi)
        cond_xo = self.encode_xo(xo)

        albedo = self.albedo(cond)
        
        logpdf = self.flow_xo(xo,cond)\
               + self.flow_wo(wo,torch.cat([cond,cond_xo],-1))
        
        return logpdf, albedo



    """ For inference """

    def sample_xo(self, channel, sample2, cond):
        """ Sample xo ~ p(xo|xi,wi)[channel]
        Args:
            channel: Bx1 channel to sample
            sample2: Bx2 2D uniform samples in [0,1]
            cond: BxCond (xi,wi) encoding
        Returns:
            xo: Bx3 xo samples
            pdf_xo: Bx1 pdf[channel]
            weight_xo: Bx3 pdfxo/pdfxo[channel] 
        """
        xo,vpdf_xo = self.flow_xo.sample(channel, sample2*2-1, cond)
        
        pdf_xo = vpdf_xo.gather(1,channel)
        weight_xo = torch.where(pdf_xo>0,vpdf_xo/pdf_xo,0)
        
        return xo, pdf_xo, weight_xo
    
    
    def sample_wo(self, channel, sample2, xo, cond):
        """ Sample wo ~ p(wo|xo,xi,wi)[channel]
        Args:
            channel: Bx1 channel to sample
            sample2: Bx2 2D uniform samples in [0,1]
            xo: Bx3 exitant location
            cond: BxCond (xi,wi) encoding
        Returns:
            wo: Bx3 wo samples
            pdf_wo: Bx1 pdf[channel]
            weight_wo: Bx3 pdf_wo/pdf_wo[channel] 
        """
        cond_xo = self.encode_xo(xo)

        wo,vpdf_wo = self.flow_wo.sample(channel,sample2*2-1,torch.cat([cond,cond_xo],-1))
        
        pdf_wo = vpdf_wo.gather(1,channel)
        weight = torch.where(pdf_wo>0,vpdf_wo/pdf_wo,0)

        return wo, pdf_wo, weight


    def sample(self,channel,sample2_1,sample2_2,cond):
        """ Sample (xo,wo) ~ p(xo,wo|xi,wi)[channel]
        Args:
            channel: Bx1 channel to sample
            sample2_1, sample2_2: Bx2 2D uniform samples
            cond: BxCond (xi,wi) encoding
        Returns:
            xo: Bx3 exitant location
            wo: Bx3 exitant direction
            pdf: Bx1 pdf[channel]
            weight: Bx3 F(xi,wi,xo,wo)/pdf[channel]
        """
        xo,pdf_xo,weight_xo = self.sample_xo(channel,sample2_1,cond)
        wo,pdf_wo,weight_wo = self.sample_wo(channel,sample2_2,xo,cond)
        
        pdf = pdf_xo*pdf_wo
        weight = weight_xo*weight_wo*self.albedo(cond).relu()
        
        return xo, wo, pdf, weight
    

    def pdf_wo(self, channel, wo, xo, cond):
        """ Pdf evaluation p(wo|xo,xi,wi)[channel]
        Args:
            channel: Bx1 channel to sample
            wo: Bx3 exitant direction
            xo: Bx3 exitant location
            cond: BxCond (xi,wi) encoding
        Returns:
            Bx1 pdf
        """
        cond_xo = self.encode_xo(xo)
        vpdf_wo = self.flow_wo.pdf(wo,torch.cat([cond,cond_xo],-1))
        pdf_wo = vpdf_wo.gather(1,channel)
        return pdf_wo, vpdf_wo
    
    
    
    ''' For mitsuba integrator '''


    def sample_asset(self,scene,
        si,
        m2w, bbox, active_asset,
        channel, sample1,sample2_1,sample2_2,
        bsdf_si, bsdf_sample, bsdf_weight
    ):
        """ Neural asset sampling
        Args:
            scene: mitsuba scene 
            si: incident surface interaction
            m2w: 3x4 torch tensor of asset m2w matrix
            bbox: asset bounding box
            active_asset: asset mask
            channel: channel to sample
            sample1: Bx1 uniform sample
            sample2_1,sample2_2: Bx2 uniform sample
            bsdf_si: exitant surface interaction
            bsdf_sample: exitant bsdf sample
            bsdf_weight: exitant bsdf sampling weight
        """
        mask = active_asset.torch().bool()

        # compute self-visibility
        ray_shadow = si.spawn_ray(bsdf_sample.wo)
        vis = scene.ray_intersect_preliminary(ray_shadow,active_asset).instance.neq_(si.instance)

        # to pytorch 
        wi = si.to_world(si.wi)
        xi = si.p
        wi_ = NF.normalize(wi.torch()[mask]@m2w[:3,:3],dim=-1)
        xi_ = (xi.torch()[mask]-m2w[:3,3:].T)@m2w[:3,:3]
        channel_ = channel.torch().long()[mask].reshape(-1,1)
        
        
        # albedo
        cond_ = self.encode_cond(xi_,wi_)
        weight_ = self.albedo(cond_).relu()


        # xo sampling
        xo_,_,weight_xo_ = self.sample_xo(channel_,sample2_1.torch()[mask],cond_,)
        # wo sampling
        wo_,pdf_wo_,weight_wo_ = self.sample_wo(channel_,sample2_2.torch()[mask],xo_,cond_)
        weight_ *= (weight_xo_*weight_wo_)


        # to mitsuba
        xo = mi.Vector3f(unmask(mask,xo_@m2w[:3,:3].T))
        wo = mi.Vector3f(unmask(mask,NF.normalize(wo_@m2w[:3,:3].T,dim=-1)))
        pdf_wo = mi.Float(unmask(mask,pdf_wo_.squeeze(-1)))
        weight = mi.Vector3f(unmask(mask,weight_))


        # project to bounding box
        ray_prj = mi.Ray3f(bbox.center(),dr.normalize(xo))
        active_prj,_,tmax = bbox.ray_intersect(ray_prj)
        xo = ray_prj(tmax)
        no = bbox_normal(xo,bbox)
        active_prj &= (dr.dot(wo,no)>=0)
        weight = dr.select(active_prj,weight,0)

        si_ref = mi.Interaction3f(
            t=dr.select(active_asset,1.0,float('inf')),
            time=mi.Float(0),wavelengths=mi.Color0f(),
            p=xo,n=no
        )


        # stochastically select between direct and indirect lobe
        m = mi.Float(unmask(mask,weight_.mean(-1)/(weight_+bsdf_weight.torch()[mask]).mean(-1).clamp_min(1e-4)))
        m = dr.select(vis,m,1.0) 
        indir = (sample1<=m)&active_asset
        weight = dr.select(indir,weight/m,bsdf_weight/(1-m))


        # update outputs
        bsdf_sample.eta[indir] = 1.0
        bsdf_sample.pdf[indir] = pdf_wo
        bsdf_weight[active_asset] = weight
        bsdf_sample.wo[indir] = wo
        bsdf_si[indir] = si_ref

        return 



    def eval_asset(self,scene,
        si,
        m2w, bbox, active_asset,
        channel,
        sample2_1, sample2_2
    ):
        """ Neural asset evaluation
        Args:
            scene: mitsuba scene 
            si: mitsuba surface interaction
            m2w: 3x4 torch tensor of asset m2w matrix
            bbox: asset bounding box
            active_asset: asset mask
            channel: channel to sample
            sample2_1,sample2_2: Bx2 uniform sample
        Returns:
            - emit sample
            - emit sampling weight
            - evaluated light transport
            - path sampling pdf
        """
        mask = active_asset.torch().bool()


        # to pytorch
        wi = si.to_world(si.wi)
        xi = si.p
        wi_ = NF.normalize(wi.torch()[mask]@m2w[:3,:3],dim=-1)
        xi_ = (xi.torch()[mask]-m2w[:3,3:].T)@m2w[:3,:3]
        channel_ = channel.torch().long()[mask].reshape(-1,1)
        

        # albedo
        cond_ = self.encode_cond(xi_,wi_)
        weight_ = self.albedo(cond_).relu()

        # xo sampling
        xo_,_,weight_xo_ = self.sample_xo(channel_,sample2_1.torch()[mask],cond_)
        weight_ *= weight_xo_


        # to mitsuba
        xo = mi.Vector3f(unmask(mask,xo_@m2w[:3,:3].T))
        weight = mi.Vector3f(unmask(mask,weight_))


        # project to bounding box
        ray_prj = mi.Ray3f(bbox.center(),dr.normalize(xo))
        active_prj,_,tmax = bbox.ray_intersect(ray_prj)
        xo = ray_prj(tmax)
        no = bbox_normal(xo,bbox)
        weight = dr.select(active_prj,weight,0)
        active_asset = active_asset&active_prj 
        
        si_ref = mi.Interaction3f(
            t = dr.select(active_asset,1.0,float('inf')),
            time=mi.Float(0),wavelengths=mi.Color0f(),
            p=xo,n=no
        )


        # emitter sampling
        ds, emit_weight = scene.sample_emitter_direction(
                si_ref, sample2_2, True, active_asset)
        active_asset &= dr.neq(ds.pdf, 0.0)

        wo = ds.d


        # compute F(xo,wo,xi,wi)
        wo_ = NF.normalize(wo.torch()[mask]@m2w[:3,:3],dim=-1)
        pdf_wo_,vpdf_wo_ = self.pdf_wo(channel_,wo_,xo_,cond_)

        pdf_wo = mi.Float(unmask(mask,pdf_wo_.squeeze(-1)))
        vpdf_wo = mi.Vector3f(unmask(mask,vpdf_wo_))

        asset_value = dr.select(dr.dot(wo,no)>=0,weight*vpdf_wo,0)

        return ds, emit_weight, asset_value, pdf_wo
    




def unmask(mask,v):
    """ Unmask a torch tensor
    Args:
        mask: B1x* mask
        v: B2xC masked tensor
    Returns:
        B1xC unmasked tensor
    """
    ret = torch.zeros(mask.shape[0],*v.shape[1:],device=v.device,dtype=v.dtype)
    ret[mask] = v
    return ret

    
def bbox_normal(x,bbox):
    """ Bounding box surface normal
    Args:
        x: point to query normal
        bbox: mitsuba bounding box
    Returns:
        surface normal query
    """
    xmin = dr.abs(x-bbox.min)
    xmax = dr.abs(x-bbox.max)
    
    x0 = dr.min(xmin)
    x1 = dr.min(xmax)
    
    n1 = dr.select(dr.eq(xmin,x0),-1.,0.)
    n2 = dr.select(dr.eq(xmax,x1),1.,0.)
    return dr.select(x0<x1,n1,n2)