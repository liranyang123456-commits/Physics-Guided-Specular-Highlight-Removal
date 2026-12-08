"""Fine-tune a SOTA baseline (DHAN-SHR or TSHRNet) on our simulation crops, the same protocol as our single-image model
(实验记录 §3, §13): 200 px crops of the training sequences, L1 on the diffuse target, selection on the fixed evaluation
crops of the validation sequences.  This is the "SOTA fine-tuned on our dataset" comparison the record was missing.

    python -I -u ft_baseline_sim.py --model dhan --run FTsim_dhan [--steps 4000 --batch 3 --lr 1e-4]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
for folder in (HERE, HERE.parent / "光强响应学习实验_v1", Path("/mnt/g/SpecularReflectionRemoving/mvbrdf_shr"),
               Path("/mnt/g/SpecularReflectionRemoving/mvbrdf_shr/scripts")):
    sys.path.insert(0, str(folder))

import simlib as S  # noqa: E402
from eval_baseline_paired import load_dhan, load_tshrnet  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def forward_dhan(model, image):
    """eval_baseline_paired.predict_dhan is @torch.inference_mode-wrapped, which would cut the training graph; the model
    itself (checked 12-08) contains no no_grad/detach, so this bare copy is differentiable."""
    return model(image).clamp(0, 1)


def forward_tshrnet(nets, image):
    """predict_tshrnet minus the inference_mode decorator. 200 px crops go up to 256 (4x4 kernels deep in the UNet)."""
    _, _, h, w = image.shape
    th, tw = max(256, ((h + 31) // 32) * 32), max(256, ((w + 31) // 32) * 32)
    x = F.interpolate(image, (th, tw), mode="bilinear", align_corners=False) if (th, tw) != (h, w) else image
    x = x * 2 - 1
    diffuse, specular = nets[0](x), nets[1](x)
    refined = nets[2](torch.cat([diffuse, x], 1))
    out = nets[3](torch.cat([refined, specular, x], 1)).add(1).mul(0.5).clamp(0, 1)
    return F.interpolate(out, (h, w), mode="bilinear", align_corners=False) if out.shape[-2:] != (h, w) else out


def dihedral(x, gen):
    k = int(torch.randint(0, 8, (1,), device=x.device, generator=gen))
    if k >= 4:
        x = torch.flip(x, [-1])
    return torch.rot90(x, k % 4, (-2, -1))


def psnr(pred, gt, obj):
    e = ((pred - gt).square().sum(1)[:, None] * obj).flatten(1).sum(1) / (3 * obj.flatten(1).sum(1))
    return float((-10 * e.clamp(min=1e-12).log10()).mean())


@torch.no_grad()
def evaluate(forward, x, obj, device, batch=8):
    img, gt = x[:, 0:3].float() / 255, x[:, 3:6].float() / 255  # x is [A3 | D3 | T1 | S3], uint8 part not yet scaled
    obj = obj.bool()
    p = torch.cat([forward(img[i:i + batch].to(device)) for i in range(0, img.shape[0], batch)]).clamp(0, 1).float().cpu()
    return psnr(p, gt, obj), psnr(img, gt, obj)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", choices=("dhan", "tshrnet"), required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--mem-fraction", type=float, default=0.35)
    a = p.parse_args()
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(a.mem_fraction, 0)
    torch.set_num_threads(4)
    nets = load_dhan(device) if a.model == "dhan" else load_tshrnet(device)
    mods = list(nets.modules()) if a.model == "dhan" else [m for n in nets for m in n.modules()]

    def set_train():
        nets.train() if a.model == "dhan" else [n.train() for n in nets]
        # TSHRNet's UNets are BatchNorm-heavy; training them on our mostly-black crops poisons the running statistics
        # (12-08: train loss fine, eval collapsed to 10-16 dB within 500 steps).  Keep the pre-trained statistics and
        # only train the affine weights, as the standard small-batch fine-tuning practice.
        for m in mods:
            if isinstance(m, torch.nn.BatchNorm2d):
                m.eval()

    def set_eval():
        nets.eval() if a.model == "dhan" else [n.eval() for n in nets]

    forward = (lambda im: forward_dhan(nets, im)) if a.model == "dhan" else (lambda im: forward_tshrnet(nets, im))
    params = list(nets.parameters()) if a.model == "dhan" else [q for n in nets for q in n.parameters()]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4 if a.model == "tshrnet" else 0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps)
    ds = S.SimCrops("train", "L0", length=a.steps * a.batch, sizes=(200,), min_obj=0.25)

    def init_worker(w):
        torch.set_num_threads(1)

    loader = DataLoader(ds, batch_size=a.batch, num_workers=a.workers, drop_last=True, pin_memory=True,
                        persistent_workers=a.workers > 0, worker_init_fn=init_worker)
    x_eval, obj_eval, _, _ = S.eval_crops("val", "L0", min_obj=0.25)
    set_eval()
    base, inp = evaluate(forward, x_eval, obj_eval, device)
    set_train()
    print(f"{a.run}: zero-shot on the evaluation crops {base:.2f} dB (input {inp:.2f})", flush=True)
    out_dir = HERE / "outputs_ftsim" / a.run
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(a), indent=1), encoding="utf-8")
    gen = torch.Generator(device=device).manual_seed(0)
    best, history, t0 = base, [], time.time()
    it = iter(loader)
    for step in range(1, a.steps + 1):
        raw = next(it)  # the loader collates to a dict of stacked tensors, not a list of crops (sim_batch's form)
        b = torch.cat([raw["x"].to(device).float() / 255, raw["s"].to(device).float()], 1)  # [A3 | D3 | T1 | S3]
        b = dihedral(b, gen)  # input AND target through the SAME transform - rotating the input alone (ft3/ft4) silently
        # trains on misaligned pairs: train loss plateaus at the "predict the mean" level, eval collapses to ~11 dB
        pred = forward(b[:, 0:3])  # no autocast: the baselines have regions with autocast disabled, fp16 inputs break them
        loss = (pred.float() - b[:, 3:6]).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == 1:
            print(f"[{a.run}] step {step}/{a.steps} loss {float(loss.detach()):.4f} {(time.time() - t0) / step:.2f}s/it", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            set_eval()
            score, _ = evaluate(forward, x_eval, obj_eval, device)
            set_train()
            history.append(dict(step=step, psnr=score))
            print(f"[{a.run}] step {step} eval crops {score:.2f} dB (best {best:.2f})" + (" *" if score > best else ""), flush=True)
            state = nets.state_dict() if a.model == "dhan" else [n.state_dict() for n in nets]
            torch.save(dict(model=state, step=step, psnr=score, args=vars(a)), out_dir / ("best.pt" if score > best else "last.pt"))
            if score > best:
                best = score
            (out_dir / "history.json").write_text(json.dumps(dict(best=best, history=history), indent=1), encoding="utf-8")
    print(f"done: best {best:.2f} dB (zero-shot {base:.2f}) in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
