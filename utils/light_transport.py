from __future__ import annotations 
import mitsuba as mi
mi.set_variant('cuda_ad_rgb')
import drjit as dr

from mitsuba.ad.integrators.common import mis_weight
from mitsuba.ad.integrators.prbvolpath import index_spectrum

import torch
import torch.nn.functional as NF


class ShellBSDF(mi.BSDF):
    """ Null BSDF but counted as one ray bounce  """
    def __init__(self, props=mi.Properties()):
        super().__init__(props)
        self._null = mi.load_dict({"type": "null"})
        
        reflection_flags   = mi.BSDFFlags.DeltaReflection| \
                        mi.BSDFFlags.FrontSide | mi.BSDFFlags.BackSide
        self.m_components  = [reflection_flags]
        self.m_flags = reflection_flags

    def sample(self, ctx, si, sample1, sample2, active=True):
        bs, weight = self._null.sample(ctx, si, sample1, sample2, active)
        bs.sampled_type = mi.UInt32(+self.m_flags)
        return bs, weight

    def eval(self, ctx, si, wo, active=True):
        return self._null.eval(ctx, si, wo, active)
    
    def eval_null_transmission(self,si, active=True):
        return self._null.eval_null_transmission(si, active)

    def pdf(self, ctx, si, wo, active=True):
        return self._null.pdf(ctx, si, wo, active)
    
    def to_string(self,):
        return 'ShellBSDF'
    
mi.register_bsdf("shell", ShellBSDF)


def volume_scatter(self,
               scene: mi.Scene,
               sampler: mi.Sampler,
               ray: mi.Ray3f,
               active: mi.Bool,
               initial_medium = None,
               **kwargs # Absorbs unused arguments
    ):
    """
    Path sampling with volume, adapted from prbvolpath integrator
    Returns:
        - path sampling throughput
        - if ever intersected the asset geometry
        - incident location over the asset geometry
        - exitant location
        - exitant direction
        - if terminated by rr
    """
    self.prepare_scene(scene)

    ray = mi.Ray3f(ray)
    depth = mi.UInt32(0)                          # Depth of current vertex
    throughput = mi.Spectrum(1)                   # Path throughput weight
    η = mi.Float(1)                               # Index of refraction
    active = mi.Bool(active)

    si = dr.zeros(mi.SurfaceInteraction3f)
    occluded = mi.Bool(False)
    x1 = mi.Point3f(0)
    
    
    needs_intersection = mi.Bool(True)
    last_scatter_event = dr.zeros(mi.Interaction3f)
    last_scatter_event.p = ray.o

    # TODO: support sensors inside media
    if initial_medium is None:
        medium = dr.zeros(mi.MediumPtr)
    else:
        medium = initial_medium
        
    channel = 0
    depth = mi.UInt32(0)

    if mi.is_rgb:
        # Sample a color channel to sample free-flight distances
        n_channels = dr.size_v(mi.Spectrum)
        channel = mi.UInt32(dr.minimum(n_channels * sampler.next_1d(active), n_channels - 1))


    loop = mi.Loop(name=f"Path sampling with volume",
                   state=lambda: (sampler, active, depth, ray, medium, si,
                                  throughput, needs_intersection, 
                                  last_scatter_event, η, #valid_ray,
                                  x1,occluded
                                 ))
    while loop(active):
        active &= dr.any(dr.neq(throughput, 0.0))

        #--------------------- Perform russian roulette --------------------
        
        q = dr.minimum(dr.max(throughput) * dr.sqr(η), 0.99)
        perform_rr = (depth > self.rr_depth)
        continue_ = (sampler.next_1d(active) < q) | ~perform_rr
        occluded[active] |= ~continue_
        active &= continue_
        throughput[perform_rr] = throughput * dr.rcp(q)
        

        active_medium = active & dr.neq(medium, None)
        active_surface = active & ~active_medium

        #--------------------- Sample medium interaction -------------------

        # Handle medium sampling and potential medium escape
        u = sampler.next_1d(active_medium)
        mei = medium.sample_interaction(ray, u, channel, active_medium)
        mei.t = dr.detach(mei.t)

        ray.maxt[active_medium & medium.is_homogeneous() & mei.is_valid()] = mei.t
        intersect = needs_intersection & active_medium
        si[intersect] = scene.ray_intersect(ray, intersect)

        needs_intersection &= ~active_medium
        mei.t[active_medium & (si.t < mei.t)] = dr.inf

        # Evaluate ratio of transmittance and free-flight PDF
        tr, free_flight_pdf = medium.transmittance_eval_pdf(mei, si, active_medium)
        tr_pdf = index_spectrum(free_flight_pdf, channel)
        weight = mi.Spectrum(1.0)
        weight[active_medium] *= dr.select(tr_pdf > 0.0, tr / dr.detach(tr_pdf), 0.0)

        escaped_medium = active_medium & ~mei.is_valid()
        active_medium &= mei.is_valid()

        # Handle null and real scatter events
        if self.handle_null_scattering:
            scatter_prob = index_spectrum(mei.sigma_t, channel) / index_spectrum(mei.combined_extinction, channel)
            act_null_scatter = (sampler.next_1d(active_medium) >= scatter_prob) & active_medium
            act_medium_scatter = ~act_null_scatter & active_medium
            weight[act_null_scatter] *= mei.sigma_n / dr.detach(1 - scatter_prob)
        else:
            scatter_prob = mi.Float(1.0)
            act_medium_scatter = active_medium


        # Don't estimate lighting if we exceeded number of bounces
        if self.handle_null_scattering:
            ray.o[act_null_scatter] = dr.detach(mei.p)
            si.t[act_null_scatter] = si.t - dr.detach(mei.t)

        weight[act_medium_scatter] *= mei.sigma_s / dr.detach(scatter_prob)
        throughput[depth>=1] *= weight # we only estimate the evenet after first bounce
        
        
        depth[act_medium_scatter] += 1
        last_scatter_event[act_medium_scatter] = dr.detach(mei)
        x1[dr.eq(depth,1)&act_medium_scatter] = last_scatter_event.p
        
        active &= depth < self.max_depth
        act_medium_scatter &= active
        
        mei = dr.detach(mei)

        phase_ctx = mi.PhaseFunctionContext(sampler)
        phase = mei.medium.phase_function()
        phase[~act_medium_scatter] = dr.zeros(mi.PhaseFunctionPtr)

        #--------------------- Surface Interactions --------------------

        active_surface |= escaped_medium
        intersect = active_surface & needs_intersection
        si[intersect] = scene.ray_intersect(ray, intersect)

        # ----------------- Intersection with emitters -----------------

        active_surface &= si.is_valid()
        ctx = mi.BSDFContext()
        bsdf = si.bsdf(ray)

          
        #-------------------- Phase function sampling ------------------

        wo, phase_weight, phase_pdf = phase.sample(phase_ctx, mei,
                                                   sampler.next_1d(act_medium_scatter),
                                                   sampler.next_2d(act_medium_scatter),
                                                   act_medium_scatter)
        act_medium_scatter &= phase_pdf > 0.0
        ray[act_medium_scatter] = mei.spawn_ray(wo)
        needs_intersection |= act_medium_scatter
        throughput[act_medium_scatter] *= phase_weight

        # ------------------------ BSDF sampling -----------------------

        bs, bsdf_weight = bsdf.sample(ctx, si,
                                      sampler.next_1d(active_surface),
                                      sampler.next_2d(active_surface),
                                      active_surface)
        active_surface &= bs.pdf > 0


        throughput[active_surface] *= bsdf_weight
        η[active_surface] *= bs.eta
        bsdf_ray = si.spawn_ray(si.to_world(bs.wo))
        ray[active_surface] = bsdf_ray

        needs_intersection |= active_surface
        non_null_bsdf = active_surface & ~mi.has_flag(bs.sampled_type, mi.BSDFFlags.Null)
        depth[non_null_bsdf] += 1

        
        # update the last scatter PDF event if we encountered a non-null scatter event
        last_scatter_event[active_surface] = si
        x1[dr.eq(depth,1)&active_surface] = last_scatter_event.p
        

        has_medium_trans = active_surface & si.is_medium_transition()
        medium[has_medium_trans] = si.target_medium(ray.d)
        active &= (active_surface | active_medium)


    return throughput, depth, x1, last_scatter_event.p,-si.wi,occluded

def surface_scatter(self,
               scene: mi.Scene,
               sampler: mi.Sampler,
               ray: mi.Ray3f,
               active: mi.Bool,
               **kwargs # Absorbs unused arguments
    ):
    """ Path sampling with only surface, adapted from prb integrator
    Returns:
        - path sampling throughput
        - if ever intersected the asset geometry
        - incident location over the asset geometry
        - exitant location
        - exitant direction
        - if terminated by rr
    """

    # Standard BSDF evaluation context for path tracing
    bsdf_ctx = mi.BSDFContext()

    # --------------------- Configure loop state ----------------------

    # Copy input arguments to avoid mutating the caller's state
    ray = mi.Ray3f(dr.detach(ray))
    depth = mi.UInt32(0)                          # Depth of current vertex
    throughput = mi.Spectrum(1)                            # Path throughput weight
    η = mi.Float(1)                               # Index of refraction
    active = mi.Bool(active)                      # Active SIMD lanes

    
    # Variables caching information from the previous bounce
    si = dr.zeros(mi.SurfaceInteraction3f)
    prev_si         = dr.zeros(mi.SurfaceInteraction3f) # record exit intersection
    prev_si.p = ray.o
    prev_si.wi = -ray.d
    occluded = mi.Bool(False) # record rr
    x1 = mi.Point3f(0) # first intersection
    
    loop = mi.Loop(name="Path sampling",
                   state=lambda: (sampler, ray, depth, si, 
                            throughput, η, active, prev_si,x1,occluded))
    loop.set_max_iterations(self.max_depth)
    
    while loop(active):
        si[active] = scene.ray_intersect(ray,active)

        # Get the BSDF, potentially computes texture-space differentials
        bsdf = si.bsdf(ray)

        active &= si.is_valid()
        
        # ------------------ Detached BSDF sampling -------------------

        bsdf_sample, bsdf_weight = bsdf.sample(bsdf_ctx, si,
                                               sampler.next_1d(active),
                                               sampler.next_2d(active),
                                               active)

        # ---- Update loop variables based on current interaction -----
        ray[active] = si.spawn_ray(si.to_world(bsdf_sample.wo))
        η[active] *= bsdf_sample.eta
        throughput[active] *= bsdf_weight

        # Information about the current vertex needed by the next iteration
        prev_si[active] = si
       
        # record tracing depth and x1
        depth[active] += 1        
        x1[dr.eq(depth,1)&active] = si.p
        
        
        # -------------------- Stopping criterion ---------------------

        # Don't run another iteration if the throughput has reached zero
        active &= dr.any(dr.neq(throughput, 0.0))

        # Russian roulette stopping probability (must cancel out ior^2
        # to obtain unitless throughput, enforces a minimum probability)
        throughput_max = dr.max(throughput)
        rr_prob = dr.minimum(throughput_max * η**2, .95)

        # Apply only further along the path since, this introduces variance
        rr_active = depth >= self.rr_depth
        throughput[rr_active] *= dr.rcp(rr_prob)
        rr_continue = sampler.next_1d(active) < rr_prob
        continue_ = ~rr_active | rr_continue
        occluded[active] |= ~continue_
        active &= continue_

    return throughput, depth, x1,prev_si.p,-si.wi,occluded



def render_simple(model,scene,spp=32,seed=3,bounce=2):
    """ Simple path sampling-based single-bounce render for validation. Assume single asset in the scene
    Args:
        model: neural asset model
        scene: mitsuba scene
        spp: spp
        seed: seed
        bounce: whether the asset models direct scattering
    Returns:
        L: neural asset rendering
        L_gt: ground truth rendering
    """

    integrator = scene.integrator()
    sensor = scene.sensors()[0]
    film = sensor.film()
    img_size = film.size()
    sampler, spp = integrator.prepare(sensor, seed, spp, [])

    ray, weight, _ = integrator.sample_rays(scene, sensor, sampler)


    # get first bounce
    si = scene.ray_intersect(ray)
    valid = si.is_valid().torch().bool()

    xi = si.p.torch()[valid]
    wi = -ray.d.torch()[valid]
    wi = NF.normalize(wi,dim=-1)

        

    L = torch.zeros(img_size[0]*img_size[1]*spp,3,device=xi.device)
    
    channel = mi.UInt32(dr.minimum(3*sampler.next_1d(),2)).torch().long()[valid].reshape(-1,1)
    sample2_1 = sampler.next_2d().torch()[valid]
    sample2_2 = sampler.next_2d().torch()[valid]
    
    cond = model.encode_cond(xi,wi)
    xo,wo,_,weight = model.sample(channel,sample2_1,sample2_2,cond)

    # project to 
    bbox = scene.shapes()[-1].bbox()
    ray_prj = mi.Ray3f(
        mi.Point3f(xo)+bbox.center(),
        mi.Vector3f(xo)
    )
    _,_,tmax = bbox.ray_intersect(ray_prj)
    
    
    # compute Le
    ray = mi.Ray3f(ray_prj(tmax+1e-4),mi.Vector3f(wo))
    si = scene.ray_intersect(ray)

    emitter = si.emitter(scene)
    Le = emitter.eval(si).torch()



    L[valid] = Le*weight
    L = L.reshape(*img_size,-1,3).mean(2)
    

    # first-bounce sampling
    integrator_type = 'volpath' if 'Vol' in (type(scene.integrator()).__name__) else 'path'
    direct_integrator = mi.load_dict({'type': integrator_type,'max_depth':bounce})
    L_dir = mi.render(scene,spp=spp,seed=seed,integrator=direct_integrator).torch()

    L += L_dir
    
    # ground truth rendering
    L_gt = mi.render(scene,spp=spp,seed=seed).torch()

    return L, L_gt