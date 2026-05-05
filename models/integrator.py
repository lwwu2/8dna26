import torch

import mitsuba as mi
mi.set_variant('cuda_ad_rgb')
import drjit as dr
from mitsuba.ad.integrators.common import mis_weight
from mitsuba.ad.integrators.prbvolpath import index_spectrum

from omegaconf import OmegaConf

from .eight_dna import EightDNA




def load_asset(model_type, ckpt, device=0):
    """ Load neural asset
    Args:
        model_type: model type
        ckpt: model ckpt
        device: CUDA device ID
    Returns:
        Neural asset model
    """
    ckpt = torch.load(ckpt,map_location='cpu')
    hparams = OmegaConf.create(ckpt['hyper_parameters'])
    device = torch.device(0)
    
    prefix = 'model.'
    weight = {k[len(prefix):]:v for k,v in ckpt['state_dict'].items() if k.startswith(prefix)}
   
    if model_type == '8dna':
        model = EightDNA(**hparams.model)
        model.flow_xo.use_cuvrqs=True
        model.flow_wo.use_cuvrqs=True
    
    model.load_state_dict(weight)
    model.eval()
    model.requires_grad_(False)
    model.to(device)
    model = torch.compile(model)
    return model




class NeuralPathIntegrator(mi.SamplingIntegrator):
    """ Mitsuba path integrator with neural asset
    """

    def __init__(self,props):
        """
        Args:
            props:
                - max_depth: path tracing depth
                - rr_depth: Russian roulette depth
                - model_type: neural asset model type
                - device: CUDA device ID
                - asset_{NAME}: NAME should match the corresponding asset's shape ID in the scene
        """
        super().__init__(props)
        max_depth = props.get('max_depth',-1)
        self.max_depth = max_depth & 0xFFFFFFFF
        self.rr_depth = props.get('rr_depth',5)
        

        model_type = props['model_type']
        self.device = props.get('device',0)
        

        self.asset_names = []
        self.asset_models = []      
        for k in props.property_names():
            if k.startswith('asset_'):
                self.asset_names.append(k[len('asset_'):])
                self.asset_models.append(load_asset(model_type,props[k],self.device))
        
        self.is_prepared=False
            

    def prepare_scene(self, scene):
        """ Collect m2w matrix and bounding box for each asset in the scene"""
        if self.is_prepared:
            return
        
        shapes = scene.shapes()

        self.asset_m2ws = []
        self.asset_bboxes = []
        self.asset_shapes = []
        for k in self.asset_names:
            for shape in shapes:
                if k == shape.id():
                    self.asset_shapes.append(mi.ShapePtr(shape))
                    m2w = mi.traverse(shape).get('to_world',None)
                    m2w = mi.Transform4f().matrix.torch()[0,:3] if m2w is None else m2w.matrix.torch()[0,:3]
                    self.asset_m2ws.append(m2w)
                    self.asset_bboxes.append(shape.bbox())
        
        self.is_prepared=True
    

    def sample(self, scene, sampler, ray, medium=None, active=True):
        self.prepare_scene(scene)
        bsdf_ctx = mi.BSDFContext()

        ray = mi.Ray3f(ray)
        L=mi.Spectrum(0)
        throughput = mi.Spectrum(1)
        # Variables caching information from the previous bounce
        prev_si         = dr.zeros(mi.Interaction3f)
        prev_bsdf_pdf   = mi.Float(1.0)
        prev_bsdf_delta = mi.Bool(True)
        active = mi.Bool(True)
        depth = mi.UInt(0)
        eta = mi.Float(1.0)

        n_channels = dr.size_v(mi.Spectrum)
        channel = mi.UInt32(dr.minimum(n_channels * sampler.next_1d(active), n_channels - 1))
        

        # Record the following loop in its entirety
        loop = mi.Loop(name="Neural asset path integrator",
                       state=lambda: (sampler, ray, depth, L, throughput, eta, active,
                                      prev_si, prev_bsdf_pdf, prev_bsdf_delta))
        

        # Specify the max. number of loop iterations (this can help avoid
        # costly synchronization when when wavefront-style loops are generated)
        loop.set_max_iterations(self.max_depth)
        
        while loop(active):

            si = scene.ray_intersect(ray)

            # Path-sampling contribution
            emitter = si.emitter(scene)
            active_emit = active&(emitter!=None)
            ds = mi.DirectionSample3f(scene,si=si,ref=prev_si)

            mis = mis_weight(
                prev_bsdf_pdf,
                scene.pdf_emitter_direction(prev_si, ds, ~prev_bsdf_delta)
            )

            L[active_emit] += throughput * mis * ds.emitter.eval(si,active_emit)


            active &= si.is_valid() & (depth + 1 < self.max_depth)
            bsdf = si.bsdf(ray)


            # Emitter sampling (bsdf)
            active_emit = active & (depth+1<self.max_depth) & mi.has_flag(bsdf.flags(), mi.BSDFFlags.Smooth)
            ds, emit_weight = scene.sample_emitter_direction(
                si, sampler.next_2d(), True, active_emit)
            active_emit &= dr.neq(ds.pdf, 0.0)

            wo = ds.d
            bsdf_value_emit, bsdf_pdf_emit = bsdf.eval_pdf(bsdf_ctx, si, si.to_local(wo), active_emit)
            mis_emit = dr.select(ds.delta, 1, mis_weight(ds.pdf, bsdf_pdf_emit))

            L[active_emit] += throughput * mis_emit * bsdf_value_emit * emit_weight


            # Emitter sampling (neural asset)
            for asset_m2w,asset_model,asset_shape,asset_bbox in zip(self.asset_m2ws,self.asset_models,self.asset_shapes,self.asset_bboxes):
                active_asset = active & si.instance.eq_(asset_shape)  & (depth+1<self.max_depth)
                if dr.any(active_asset):
                    ds, emit_weight, asset_value_emit, asset_pdf_emit = asset_model.eval_asset(
                        scene,si,
                        asset_m2w,asset_bbox,active_asset,
                        channel,sampler.next_2d(),sampler.next_2d()
                    )
                    mis_emit = dr.select(ds.delta,1,mis_weight(ds.pdf,asset_pdf_emit))

                    L[active_asset] += throughput * mis_emit * asset_value_emit * emit_weight



            # Path sampling (bsdf)
            bsdf_sample,bsdf_weight = bsdf.sample(bsdf_ctx,si,sampler.next_1d(),sampler.next_2d(),active)

            bsdf_sample.wo = si.to_world(bsdf_sample.wo)
            bsdf_si = mi.Interaction3f(si)
            
            # Path sampling (neural asset)
            for asset_m2w,asset_model,asset_shape,asset_bbox in zip(self.asset_m2ws,self.asset_models,self.asset_shapes,self.asset_bboxes):
                active_asset = active & si.instance.eq_(asset_shape)
                if dr.any(active_asset):
                    asset_model.sample_asset(
                        scene,si,
                        asset_m2w,asset_bbox,active_asset,
                        channel,sampler.next_1d(),sampler.next_2d(),sampler.next_2d(),
                        bsdf_si,bsdf_sample,bsdf_weight
                    )
            
            throughput[active] *= bsdf_weight
            eta[active] *= bsdf_sample.eta
            ray = bsdf_si.spawn_ray(bsdf_sample.wo)
            
            prev_si[active] = bsdf_si
            prev_bsdf_pdf = bsdf_sample.pdf
            prev_bsdf_delta = mi.has_flag(bsdf_sample.sampled_type,mi.BSDFFlags.Delta)

            depth[active] += 1

            # r.r.
            active &= dr.any(dr.neq(throughput, 0.0))
            q = dr.minimum(dr.max(throughput) * dr.sqr(eta), 0.99)
            perform_rr = (depth>=self.rr_depth)
            active &= (sampler.next_1d(active)<q)|(~perform_rr)
            throughput[perform_rr] = throughput * dr.rcp(q)
    
        return L, (depth>0), []
    

class NeuralVolPathIntegrator(NeuralPathIntegrator):
    """ Mitsuba path integrator with volumetric neural asset support"""
    def __init__(self, props):
        super().__init__(props)
        self.handle_null_scattering = False
        

    def prepare_scene(self,scene):
        super().prepare_scene(scene)
        for shape in scene.shapes():
            for medium in [shape.interior_medium(), shape.exterior_medium()]:
                if medium is not None:
                    self.handle_null_scattering = self.handle_null_scattering or (not medium.is_homogeneous())                    
        self.is_prepared=True
        return

    def sample_first_scattering(self,
        scene, sampler, channel, si, active_asset, ray
    ):
        """ Sample first scattering event when ray entering the volumetric asset
        Args:
            scene: mitsuba scene
            sampler: mitsuba sampler
            channel: which channel to sample
            si: mitsuba surface interaction
            active_asset: neural asset mask
            ray: incident ray
        Returns:
            throughput: sampling throughput
            active_scatter: active scattering ray
            si: updated surface interaction
        """
        throughput = mi.Spectrum(1.0)
        active_medium = mi.Bool(active_asset)

        medium = dr.zeros(mi.MediumPtr) # assume entering from empty space
        medium[active_medium] = si.target_medium(ray.d)
        active_medium &= dr.neq(medium,None)


        ray[active_medium] = si.spawn_ray(ray.d)
        si[active_medium] = scene.ray_intersect(ray,active_medium)
        last_scatter_event = mi.Interaction3f(si)
        active_scatter = mi.Bool(False)

        loop = mi.Loop(name=f"Neural asset first scattering event",
                       state=lambda: (sampler, active_medium, ray, medium, si,
                                      throughput,active_scatter,
                                      last_scatter_event
                                     ))

        while loop(active_medium):
            active_medium &= dr.any(dr.neq(throughput,0.0))


            # Handle medium sampling and potential medium escape
            u = sampler.next_1d(active_medium)
            mei = medium.sample_interaction(ray, u, channel, active_medium)
            mei.t = dr.detach(mei.t)

            ray.maxt[active_medium & medium.is_homogeneous() & mei.is_valid()] = mei.t
            mei.t[active_medium & (si.t < mei.t)] = dr.inf

            # Evaluate ratio of transmittance and free-flight PDF
            tr, free_flight_pdf = medium.transmittance_eval_pdf(mei, si, active_medium)
            tr_pdf = index_spectrum(free_flight_pdf, channel)
            weight = mi.Spectrum(1.0)
            weight[active_medium] *= dr.select(tr_pdf > 0.0, tr / dr.detach(tr_pdf), 0.0)

            #escaped_medium = active_medium & ~mei.is_valid()
            active_medium &= mei.is_valid()


            # Handle null and real scatter events
            if self.handle_null_scattering:
                scatter_prob = index_spectrum(mei.sigma_t, channel) / index_spectrum(mei.combined_extinction, channel)
                act_null_scatter = (sampler.next_1d(active_medium) >= scatter_prob) & active_medium
                act_medium_scatter = ~act_null_scatter & active_medium
                weight[act_null_scatter] *= mei.sigma_n / dr.detach(1 - scatter_prob)

                ray.o[act_null_scatter] = dr.detach(mei.p)
                si.t[act_null_scatter] = si.t - dr.detach(mei.t)
            else:
                scatter_prob = mi.Float(1.0)
                act_medium_scatter = active_medium


            weight[act_medium_scatter] *= mei.sigma_s / dr.detach(scatter_prob)
            throughput[active_medium] *= weight
            last_scatter_event[act_medium_scatter] = dr.detach(mei)
            active_scatter |= act_medium_scatter

            active_medium &= (~act_medium_scatter)

        si.p = dr.select(active_scatter,last_scatter_event.p,si.p)

        return throughput, active_scatter, si


    def sample(self, scene, sampler, ray, medium=None, active=True):
        self.prepare_scene(scene)
        bsdf_ctx = mi.BSDFContext()

        ray = mi.Ray3f(ray)
        L=mi.Spectrum(0)
        throughput = mi.Spectrum(1)

        # Variables caching information from the previous bounce
        prev_si         = dr.zeros(mi.Interaction3f)
        prev_bsdf_pdf   = mi.Float(1.0)
        prev_bsdf_delta = mi.Bool(True)
        active = mi.Bool(True)
        depth = mi.UInt(0)
        eta = mi.Float(1.0)

        n_channels = dr.size_v(mi.Spectrum)
        channel = mi.UInt32(dr.minimum(n_channels * sampler.next_1d(active), n_channels - 1))
        
        # Record the following loop in its entirety
        loop = mi.Loop(name="Volumetric neural asset path integrator",
                    state=lambda: (sampler, ray, depth, L, throughput, eta, active,
                                    prev_si, prev_bsdf_pdf, prev_bsdf_delta))
        
        # Specify the max. number of loop iterations (this can help avoid
        # costly synchronization when when wavefront-style loops are generated)
        loop.set_max_iterations(self.max_depth)
        
        while loop(active):

            si = scene.ray_intersect(ray)

            # Path-sampling contribution
            emitter = si.emitter(scene)
            active_emit = active&(emitter!=None)
            ds = mi.DirectionSample3f(scene,si=si,ref=prev_si)

            mis = mis_weight(
                prev_bsdf_pdf,
                scene.pdf_emitter_direction(prev_si, ds, ~prev_bsdf_delta)
            )


            L[active_emit] += throughput * mis * ds.emitter.eval(si,active_emit)
            
            
            active &= si.is_valid() & (depth + 1 < self.max_depth)
            bsdf = si.bsdf(ray)

            # Emitter sampling (bsdf)
            active_emit = active & (depth+1<self.max_depth) & mi.has_flag(bsdf.flags(), mi.BSDFFlags.Smooth)
            ds, emit_weight = scene.sample_emitter_direction(
                si, sampler.next_2d(), True, active_emit)
            active_emit &= dr.neq(ds.pdf, 0.0)

            wo = ds.d
            bsdf_value_emit, bsdf_pdf_emit = bsdf.eval_pdf(bsdf_ctx, si, si.to_local(wo), active_emit)
            mis_emit = dr.select(ds.delta, 1, mis_weight(ds.pdf, bsdf_pdf_emit))

            L[active_emit] += throughput * mis_emit * bsdf_value_emit * emit_weight


            # Emitter sampling (volumetric neural asset)
            active_scatter = mi.Bool(False)
            for asset_m2w,asset_model,asset_shape,asset_bbox in zip(self.asset_m2ws,self.asset_models,self.asset_shapes,self.asset_bboxes):
                active_asset = active & (si.shape.eq_(asset_shape)|si.instance.eq_(asset_shape)) & (depth + 1 < self.max_depth)
                if dr.any(active_asset):
                    # find first scattering event
                    weight_scatter, active_asset_scatter, si = self.sample_first_scattering(scene,sampler,channel,si,active_asset,ray)
                    throughput[active_asset] *= weight_scatter
                    active_asset &= active_asset_scatter
                    active_scatter |= active_asset_scatter

                    ds, emit_weight, asset_value_emit, asset_pdf_emit = asset_model.eval_asset(
                        scene,si,
                        asset_m2w,asset_bbox,active_asset,
                        channel,sampler.next_2d(),sampler.next_2d()
                    )
                    mis_emit = dr.select(ds.delta,1,mis_weight(ds.pdf,asset_pdf_emit))

                    L[active_asset] += throughput * mis_emit * asset_value_emit * emit_weight

            # Path sampling (bsdf)
            bsdf_sample,bsdf_weight = bsdf.sample(bsdf_ctx,si,sampler.next_1d(),sampler.next_2d(),active)

            bsdf_sample.wo = si.to_world(bsdf_sample.wo)
            bsdf_si = mi.Interaction3f(si)
            
            # Path sampling (volumetric neural asset)
            for asset_m2w,asset_model,asset_shape,asset_bbox in zip(self.asset_m2ws,self.asset_models,self.asset_shapes,self.asset_bboxes):
                active_asset = active & (si.shape.eq_(asset_shape)|si.instance.eq_(asset_shape))
                active_asset &= active_scatter

                if dr.any(active_asset):
                    # volumetric asset always model the full light transport
                    bsdf_weight = dr.select(active_asset,0,bsdf_weight)
                    bsdf_sample.sampled_type = dr.select(active_asset,mi.UInt32(+mi.BSDFFlags.GlossyReflection),bsdf_sample.sampled_type)
                
                    asset_model.sample_asset(
                        scene,si,
                        asset_m2w,asset_bbox,active_asset,
                        channel,sampler.next_1d(),sampler.next_2d(),sampler.next_2d(),
                        bsdf_si,bsdf_sample,bsdf_weight
                    )
            
            throughput[active] *= bsdf_weight
            eta[active] *= bsdf_sample.eta
            ray = bsdf_si.spawn_ray(bsdf_sample.wo)
            
            prev_si[active] = bsdf_si
            prev_bsdf_pdf = bsdf_sample.pdf
            prev_bsdf_delta = mi.has_flag(bsdf_sample.sampled_type,mi.BSDFFlags.Delta)

            depth[active] += 1

            # r.r.
            active &= dr.any(dr.neq(throughput, 0.0))
            q = dr.minimum(dr.max(throughput) * dr.sqr(eta), 0.99)
            perform_rr = (depth>=self.rr_depth)
            active &= (sampler.next_1d(active)<q)|(~perform_rr)
            throughput[perform_rr] = throughput * dr.rcp(q)

        return L, (depth>0), []
    



mi.register_integrator('neuralpath', lambda props: NeuralPathIntegrator(props))
mi.register_integrator('neuralvolpath', lambda props: NeuralVolPathIntegrator(props))