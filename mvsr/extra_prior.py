"""JSHDR borrowing #2 (实验记录 §6.3, §7): give the restorer the formation-model inputs it never sees.

The pipeline already supervises a decomposer (mask_pred / spec_pred / coarse, weights mask_pred=0.5 / specular=2.0 /
coarse=1.5) and injects albedo+normal+mask into the DHAN restorer through a zero-init side branch - but in the strong
path the restorer is called as self.restorer(primary, coarse, mask_pred, nrm, alb) and DHANRestorer.forward *ignores*
its `diffuse` argument: the decomposer's diffuse reconstruction, its specular estimate and JSHDR's residual
I - M⊗S never reach it.  This lever widens phys_fuse from 7 to 16 channels - appending coarse(3) + spec_pred(3) +
(I - mask_pred ⊗ spec_pred)(3) - copying the trained weights and zero-initialising the nine new channels, so the
attached model starts bit-identical to its checkpoint and only learns to use the new inputs.  Everything is attached
to the instance; lrc_train and pipeline_pro stay untouched.

    from extra_prior import attach_extra_prior; attach_extra_prior(model, device)
"""
import torch
import torch.nn as nn

from lrc_train import _ckpt_seq


def _restorer_forward_with_prior(self, image, diffuse=None, mask=None, normal=None, albedo=None):
    """checkpointed_dhan_forward (lrc_train.py, copied) with the nine extra channels fed to phys_fuse."""
    p = self.proc
    # DHAN's FrequencyProcessor uses torch.fft; keep the whole DHAN pass in float32 (as the original does).
    with torch.autocast(device_type="cuda", enabled=False):
        image = image.float()
        feat = p.patch_embed(image)
        b, _, h, w = image.shape
        alb = torch.zeros(b, 3, h, w, device=image.device) if albedo is None else albedo.float()
        if normal is None:
            nrm = torch.zeros(b, 3, h, w, device=image.device)
            nrm[:, 2] = 1.0
        else:
            nrm = normal.float()
        msk = torch.zeros(b, 1, h, w, device=image.device) if mask is None else mask.float()
        dif = torch.zeros(b, 3, h, w, device=image.device) if diffuse is None else diffuse.float()
        spec, residual = self._prior  # stashed by the patched pipeline forward just before this call
        spc = torch.zeros(b, 3, h, w, device=image.device) if spec is None else spec.float()
        res = torch.zeros(b, 3, h, w, device=image.device) if residual is None else residual.float()
        feat = feat + self.phys_fuse(torch.cat([alb, nrm, msk, dif, spc, res], dim=1))
        e1 = _ckpt_seq(p.encoder_level1, feat)
        e2 = _ckpt_seq(p.encoder_level2, p.down1_2(e1))
        e3 = _ckpt_seq(p.encoder_level3, p.down2_3(e2))
        latent = _ckpt_seq(p.bottleneck, e3)
        d3 = _ckpt_seq(p.decoder_level3, p.reduce_chan_level3(torch.cat([latent, e3], dim=1)))
        d2 = _ckpt_seq(p.decoder_level2, p.reduce_chan_level2(torch.cat([p.up3_2(d3), e2], dim=1)))
        d1 = _ckpt_seq(p.decoder_level1, p.reduce_chan_level1(torch.cat([p.up2_1(d2), e1], dim=1)))
        ref = _ckpt_seq(p.refinement, d1)
        return (p.output(ref) + image).clamp(0, 1)


def _pipeline_forward_with_prior(self, image, light_int=None, use_refine: bool = True, detach_physics: bool = False):
    """pipeline_pro.MVBRDFSHRPro.forward (copied), with the residual handed to the restorer through the instance."""
    primary, multi = self._prepare_image(image)
    out = self.forward_physics(primary, light_int=light_int, multi=multi)
    render = out["render"]
    phys_spec, phys_mask = render.specular, render.mask
    if detach_physics:
        phys_spec, phys_mask = phys_spec.detach(), phys_mask.detach()
    spec_pred, mask_pred, mask_logit, coarse = self.decomposer(primary, phys_spec, phys_mask)
    out["spec_pred"], out["mask_pred"], out["mask_logit"], out["coarse"] = spec_pred, mask_pred, mask_logit, coarse
    if use_refine:
        diff, msk, nrm, alb = coarse, mask_pred, out["geom"].normal, out["mat"].albedo
        if detach_physics:
            nrm, alb = nrm.detach(), alb.detach()
        self.restorer._prior = (spec_pred, (primary - mask_pred * spec_pred).clamp(0, 1))
        pred = self.restorer(primary, diff, msk, nrm, alb)
    else:
        pred = render.diffuse
    out["pred"] = pred
    out["image"] = primary
    return out


def attach_extra_prior(model, device) -> None:
    r = model.restorer
    old = r.phys_fuse
    assert old.in_channels == 7 and old.kernel_size == (1, 1), f"unexpected phys_fuse {old}"
    new = nn.Conv2d(16, old.out_channels, 1, bias=True)
    with torch.no_grad():  # the nine new channels start at zero: the attached model is bit-identical to its checkpoint
        new.weight[:, :7].copy_(old.weight)
        new.weight[:, 7:].zero_()
        new.bias.copy_(old.bias)
    r.phys_fuse = new.to(device)
    r._prior = (None, None)
    r.forward = _restorer_forward_with_prior.__get__(r)
    model.forward = _pipeline_forward_with_prior.__get__(model)
