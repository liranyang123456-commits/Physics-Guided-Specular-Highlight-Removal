"""Test-time augmentation (TTA) and ensembling on the SHIQ validation half, for our checkpoints and for the official
baseline checkpoints alike: same inputs, same metric functions as the project's cross-dataset protocol.

  none : one forward pass
  d8   : the eight flip / rotation variants, each prediction transformed back and averaged
  d8s  : the same at scales 0.8, 1.0 and 1.28 (24 passes; of a 200-pixel image 160, 200 and 256 pixels - the
         network needs the side to be a multiple of 8, which 1.25 gives 250, not)

    python -I -u tta_eval.py --ours CKPT [CKPT ...] --methods input,ours,ours_ensemble,dhan,tshrnet --tta none,d8,d8s

Validation half only (ids 14001-14500) by default; the test split (--split test --confirm-test) is scored once, for
the final selected model.
Writes results/tta_shiq_<split><tag>.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
for folder in (HERE, HERE.parent / "光强响应学习实验_v1", Path("/mnt/g/SpecularReflectionRemoving/mvbrdf_shr"),
               Path("/mnt/g/SpecularReflectionRemoving/mvbrdf_shr/scripts")):
    sys.path.insert(0, str(folder))

from eval_baseline_paired import load_dhan, predict_dhan, predict_tshrnet  # noqa: E402
from eval_paired_dataset import batch_psnr, batch_ssim  # noqa: E402
from lrc_train import RamSHIQ  # noqa: E402
from shiq_push import SHARE_EDGES, build, specular_share  # noqa: E402


def load_ours(path, device):
    """A checkpoint of any of the forms shiq_push can train: the form is read off the parameter shapes."""
    state = torch.load(path, map_location=device, weights_only=False)
    sd = state["model"] if "model" in state else state
    args = argparse.Namespace(init="", skip_init_load=True, sat_level=0.99,
                              sat_mask=sd["restorer.phys_fuse.weight"].shape[1] == 10,
                              out_form="remove" if "restorer.s_head.weight" in sd else "residual")
    model = build(args, device)
    print(Path(path).parent.name, model.load_state_dict(sd, strict=True), "sat_mask", args.sat_mask, "form", args.out_form, flush=True)
    return model.eval()


def load_tshrnet(device):
    """TSHRNet's four UNets.  Its ``models`` folder is a namespace package, so it loses against DHAN-SHR's regular
    package of the same name as soon as both are on sys.path (the project's script loads one baseline per process);
    the module is loaded by file path instead."""
    import importlib.util
    from collections import OrderedDict

    root = Path("/mnt/g/SpecularReflectionRemoving/mvbrdf_shr/baselines_ext/TSHRNet")
    spec = importlib.util.spec_from_file_location("tshr_unet", root / "models" / "UNet.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def load(ch: int, name: str):
        model = module.UNet(input_channels=ch, output_channels=3)
        state = torch.load(root / "checkpoints_mix_SSHR_SHIQ_PSD" / name, map_location="cpu", weights_only=True)
        model.load_state_dict(OrderedDict((k.removeprefix("module."), v) for k, v in state.items()))
        return model.to(device).eval()

    return [load(3, "UNet1_60.pth"), load(3, "UNet2_60.pth"), load(6, "UNet3_60.pth"), load(9, "UNet4_60.pth")]


def turn(x, k):  # the eight flip / rotation variants of a square image
    if k >= 4:
        x = torch.flip(x, [-1])
    return torch.rot90(x, k % 4, (-2, -1))


def unturn(x, k):
    x = torch.rot90(x, -(k % 4), (-2, -1))
    return torch.flip(x, [-1]) if k >= 4 else x


@torch.inference_mode()
def tta_predict(forwards, image, mode):
    """Average over the models in `forwards` and over the variants of the augmentation mode."""
    if mode == "none":
        return torch.stack([f(image) for f in forwards]).mean(0)
    scales = (1.0,) if mode == "d8" else (0.8, 1.0, 1.28)
    h, w = image.shape[-2:]
    total = torch.zeros_like(image)
    for s in scales:
        x = image if s == 1.0 else F.interpolate(image, (round(h * s), round(w * s)), mode="bilinear", align_corners=False)
        for k in range(8):
            p = unturn(torch.stack([f(turn(x, k)) for f in forwards]).mean(0), k)
            if p.shape[-2:] != (h, w):
                p = F.interpolate(p, (h, w), mode="bilinear", align_corners=False)
            total += p
    return total / (8 * len(scales))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ours", nargs="*", default=[])
    p.add_argument("--methods", default="input,ours,ours_ensemble,dhan,tshrnet")
    p.add_argument("--tta", default="none,d8,d8s")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--mem-fraction", type=float, default=0.2)
    p.add_argument("--tag", default="")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--confirm-test", action="store_true", help="required with --split test: the test half is scored once, for the model selected on validation")
    args = p.parse_args()
    if args.split == "test" and not args.confirm_test:
        p.error("--split test needs --confirm-test: the test half is scored once, for the model selected on validation")
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(args.mem_fraction, 0)
    torch.set_num_threads(4)
    val = RamSHIQ(args.split)
    energy = specular_share(val.x, device)
    methods = {}
    for name in [m for m in args.methods.split(",") if m]:
        if name == "input":
            methods[name] = [lambda im: im]
        elif name == "ours":
            for c in args.ours:
                methods[f"ours:{Path(c).parent.name}"] = [(lambda m: lambda im: m(im, use_refine=True, detach_physics=True)["pred"].float().clamp(0, 1))(load_ours(c, device))]
        elif name == "ours_ensemble" and len(args.ours) > 1:
            methods[name] = [(lambda m: lambda im: m(im, use_refine=True, detach_physics=True)["pred"].float().clamp(0, 1))(load_ours(c, device)) for c in args.ours]
        elif name == "dhan":
            dhan = load_dhan(device)
            methods[name] = [lambda im: predict_dhan(dhan, im)]
        elif name == "tshrnet":
            nets = load_tshrnet(device)
            methods[name] = [lambda im: predict_tshrnet(nets, im)]
        else:
            print("skip", name, flush=True)
    modes = [m for m in args.tta.split(",") if m]
    rows, psnr = {}, {}
    for mode in modes:
        for name, forwards in methods.items():
            ps, ss = [], []
            for start in range(0, len(val), args.batch):
                x = val.batch(list(range(start, min(start + args.batch, len(val)))), device)
                pred = tta_predict(forwards, x[:, 0:3], mode).float().clamp(0, 1)
                ps += batch_psnr(pred, x[:, 3:6]).cpu().tolist()
                ss += batch_ssim(pred, x[:, 3:6]).cpu().tolist()
            ps = np.asarray(ps)
            bands = [float(ps[(energy >= lo) & (energy < hi)].mean()) for lo, hi in zip(SHARE_EDGES, SHARE_EDGES[1:])]
            rows[(mode, name)] = {"psnr": float(ps.mean()), "ssim": float(np.mean(ss)), "bands": bands}
            psnr[(mode, name)] = ps.tolist()
            print(f"{mode:>5} {name:<22} PSNR {ps.mean():7.3f}  SSIM {np.mean(ss):.4f} | by specular share "
                  + " ".join(f"{b:6.2f}" for b in bands), flush=True)
    out = HERE / "results" / f"tta_shiq_{args.split}{args.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"rows": {f"{m}|{n}": r for (m, n), r in rows.items()}, "per_image": {f"{m}|{n}": v for (m, n), v in psnr.items()}},
                              indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
