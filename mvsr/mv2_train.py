"""Train the multi-frame network of mv2_model.py on v2 and evaluate it against the input and the single-image model.

Training samples are random crops of the reference frames of the training sequences (mv2_data.Crops); the loss is L1 +
--ssim x (1 - SSIM) on the object pixels plus the flow loss against the true correspondence.  Every --eval-every steps
the model runs on whole validation frames (every 16th reference frame) and the checkpoint with the best mean PSNR is kept.

    python -I -u mv2_train.py --run MF1 [--steps 20000 --batch 4 --lr 2e-4 --paths orbit,video,approach]
    python -I -u mv2_train.py --eval outputs/MF1/best.pt --single outputs/M2_mix/best.pt [--every 4]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "光强响应学习实验_v1"))
import lrc_train as lrc  # noqa: E402
import mv2_data as D  # noqa: E402
import mv2_model as M  # noqa: E402
import tiled as TP  # noqa: E402

SINGLE = HERE / "outputs" / "M2_mix" / "best.pt"
CROP = TP.TILE  # the window of the crop protocol of evaluate(): the size every training crop of the single-image model arrives at


def amp(device):
    """bfloat16 on the GPU, nothing on the CPU (smoke tests)."""
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda")


def pick_device(a):
    """The GPU under the memory cap, or the CPU with --cpu."""
    if a.cpu:
        torch.set_num_threads(8)
        return torch.device("cpu")
    torch.cuda.set_per_process_memory_fraction(a.mem_fraction, 0)
    return torch.device("cuda")


def psnr(err, m):
    """Per-image PSNR of a squared-error map (B, 1, H, W) over a mask (nan where the mask is empty)."""
    e = (err * m).flatten(1).sum(1) / (3 * m.flatten(1).sum(1).clamp(min=1))
    return (-10 * e.clamp(min=1e-12).log10()).masked_fill(m.flatten(1).sum(1) == 0, float("nan"))


@torch.no_grad()
def forward(model, x, device, ablation="none"):
    """The prediction and the diagnostics for one whole frame (B = 1).  Ablations: `self` - the neighbours replaced by
    the reference frame itself (what the fusion makes of one frame; the flow network then sees identical images);
    `gt-flow` - the fusion given the true flow, the visibility being the network's own."""
    xb = {k: v[None].to(device) for k, v in x.items()}
    if ablation == "self":
        xb["nb"] = xb["ref"][:, None].expand(-1, xb["nb"].shape[1], -1, -1, -1)
    with amp(device):
        pred, aux = model(xb["ref"], xb["nb"], (xb["flow"], xb["vis"], xb["obj"].float()), gt_flow=ablation == "gt-flow")
    return pred.float()[0], aux, xb


def scores(pred, xb, m=None):
    """Per-frame PSNR over the object pixels (or those of the mask `m`): whole, inside the highlight mask, outside it; and
    the mean signed error outside the highlight mask (a darkening bias shows as a negative number)."""
    obj, hl = (xb["obj"] if m is None else m), xb["hl"]
    err = (pred[None] - xb["gt"]).square().sum(1, keepdim=True)
    quiet = obj & ~hl
    bias = ((pred[None] - xb["gt"]) * quiet).sum() / (3 * quiet.sum()).clamp(min=1)
    return dict(all=float(psnr(err, obj)[0]), **{"in": float(psnr(err, obj & hl)[0]), "out": float(psnr(err, obj & ~hl)[0])},
                bias=float(bias) if quiet.any() else float("nan"))


def evaluate(model, items, device, single=None, log=None, ablation="none"):
    """Mean over the frames of each sequence of the per-frame PSNR (object pixels), per path and over all.  With
    `single`: the single-image model on the same frames tile-wise (tiled.py: 200 px tiles, the size all its training
    crops arrive at; given a whole frame as it is, it darkens the image: 实验记录 §10.1), and on the CROP px window with
    the most object pixels of each frame (`c_` rows: its training regime, the window rule of simlib.eval_crops), where
    all three are scored on the object pixels of that window."""
    both = single is not None
    methods = ["input", "multi", *(["tiled", "c_input", "c_multi", "c_single", "c_tiled"] if both else [])]
    rows = []
    for i, (s, k, x) in enumerate(items):
        pred, aux, xb = forward(model, x, device, ablation)
        row = dict(seq=s.seq.root.name, path=s.path, k=k, input=scores(xb["ref"][0], xb), multi=scores(pred, xb), bg_input=haze(xb["ref"][0], xb), bg_multi=haze(pred, xb),
                   epe=float(aux["epe"]) if aux["epe"] is not None else float("nan"))
        if both:
            with torch.no_grad():
                tiles = TP.tiled_predict(single, xb["ref"])[0]
                top, left = s.best_window(k, CROP)
                win = torch.zeros_like(xb["obj"], dtype=torch.bool)  # the object pixels of the window
                win[..., top:top + CROP, left:left + CROP] = xb["obj"][..., top:top + CROP, left:left + CROP].bool()
                crop = single(xb["ref"][..., top:top + CROP, left:left + CROP], use_refine=True, detach_physics=True)["pred"].clamp(0, 1)[0]
                full = torch.zeros_like(xb["ref"][0])  # the frame, with the prediction of the window at its place
                full[..., top:top + CROP, left:left + CROP] = crop
                row |= dict(tiled=scores(tiles, xb), bg_tiled=haze(tiles, xb), c_input=scores(xb["ref"][0], xb, win), c_multi=scores(pred, xb, win),
                            c_single=scores(full, xb, win), c_tiled=scores(tiles, xb, win))
        rows.append(row)
        if log and (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(items)} frames", flush=True)
    out = {}
    for path in ("video", "orbit", "approach", "all"):
        sel = [r for r in rows if path == "all" or r["path"] == path]
        if not sel:
            continue
        out[path] = {m: {key: float(np.nanmean([r[m][key] for r in sel])) for key in ("all", "in", "out", "bias")} for m in methods}
        out[path]["epe"] = float(np.nanmean([r["epe"] for r in sel]))
        out[path]["n"] = len(sel)
        # the haze on the black background around the organ (mean error outside the organ): always for the input and the model
        out[path]["bg"] = {m: float(np.nanmean([r[f"bg_{m}"] for r in sel])) for m in ("input", "multi", "tiled") if f"bg_{m}" in sel[0]}
    return out, rows


def haze(pred, xb):
    """The mean signed error outside the organ: the background is black in the truth, and a model whose loss never sees
    it fills it with grey (实验记录 §12.3)."""
    bg = ~xb["obj"].bool()
    return float(((pred[None] - xb["gt"]) * bg).sum() / (3 * bg.sum()).clamp(min=1)) if bg.any() else float("nan")


def show(out, title):
    cell = lambda v, m: f"{v[m]['all']:7.2f} |{v[m]['in']:7.2f} |{v[m]['out']:7.2f}"  # noqa: E731
    both = "tiled" in out["all"]
    print(f"\n{title}   (PSNR over the object pixels: whole frame | inside the highlight mask | outside)")
    print(f"  {'path':<10}{'n':>5}  {'input':>24}" + (f"   {'single-image, tiled':>24}" if both else "") + f"   {'multi-frame':>24}   flow error")
    for path, v in out.items():
        print(f"  {path:<10}{v['n']:>5}  {cell(v, 'input')}" + (f"   {cell(v, 'tiled')}" if both else "") + f"   {cell(v, 'multi')}   {v['epe']:.2f} px")
    if both:  # the object pixels of the window with the most object pixels: the single-image model on that window, and tile-wise
        print(f"\n  the object pixels of the {CROP} px window with the most object pixels: input | multi-frame on whole frames | single-image on that window | single-image tile-wise")
        for path, v in out.items():
            print(f"  {path:<10}{v['n']:>5}  {cell(v, 'c_input')}   {cell(v, 'c_multi')}   {cell(v, 'c_single')}   {cell(v, 'c_tiled')}")
    print("\n  the mean signed error outside the highlight mask, in units of the full scale (negative: darker than the ground truth)")
    for path, v in out.items():
        print(f"  {path:<10}" + "".join(f"   {m} {v[m]['bias']:+.4f}" for m in v if m not in ("epe", "n", "bg")))
    if "bg" in out["all"]:
        print("\n  the mean error outside the organ, where the truth is black (a positive number is a grey haze around the organ)")
        for path, v in out.items():
            print(f"  {path:<10}" + "".join(f"   {m} {e:+.4f}" for m, e in v["bg"].items()))


def train(a):
    device = pick_device(a)
    out = HERE / "outputs" / a.run
    out.mkdir(parents=True, exist_ok=True)
    paths = tuple(a.paths.split(","))
    model = M.MVSR(n=a.neighbours).to(device)
    if a.init:  # continue from a trained model (other camera paths, more sequences)
        model.load_state_dict(torch.load(a.init, map_location=device, weights_only=False)["model"])
        print(f"initialised from {a.init}", flush=True)
    ds = D.Crops("train", length=(a.steps + 2) * a.batch, paths=paths, seed=a.seed, batch=a.batch)
    print(f"training sequences ({len(ds.seqs)}): " + ", ".join(s.seq.root.name for s in ds.seqs), flush=True)

    def init_worker(w):  # one thread and a stream of its own per loader worker
        torch.set_num_threads(1)
        ds.rng = np.random.default_rng(a.seed * 100 + w)

    loader = torch.utils.data.DataLoader(ds, batch_size=a.batch, num_workers=a.workers, drop_last=True, pin_memory=True, persistent_workers=a.workers > 0,
                                         timeout=120 if a.workers > 0 else 0, worker_init_fn=init_worker)
    val = D.eval_items(D.ROOT, "val", every=a.val_every, paths=paths)
    print(f"validation: {len(val)} whole frames of {len({id(s) for s, _, _ in val})} sequences", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    (out / "config.json").write_text(json.dumps(vars(a), indent=1), encoding="utf-8")
    history, best, t0 = [], -1.0, time.time()
    it = iter(loader)
    for step in range(1, a.steps + 1):
        for g in opt.param_groups:
            g["lr"] = max(a.lr_min, 0.5 * a.lr * (1 + math.cos(math.pi * step / a.steps)))
        b = next(it)
        b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
        with amp(device):
            pred, aux = model(b["ref"], b["nb"], (b["flow"], b["vis"], b["obj"].float()))
        obj, err = b["obj"].float(), (pred.float() - b["gt"]).abs().mean(1, keepdim=True)
        l1 = (err * obj).sum() / obj.sum()  # the organ, as before
        bg = 1 - obj  # the background is black in the truth: a small extra term keeps the model from filling it with grey (haze())
        if bg.any():
            l1 = l1 + a.bg_weight * (err * bg).sum() / bg.sum()
        loss = l1 + a.ssim * M.ssim_loss(pred.float(), b["gt"], obj) + a.flow_weight * aux["flow"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or step == 1:
            print(f"[{a.run}] step {step}/{a.steps} loss {float(loss.detach()):.4f} (l1 {float(l1.detach()):.4f}, flow {float(aux['flow'].detach()):.4f}, "
                  f"epe {float(aux['epe'].detach()):.2f} px) lr {opt.param_groups[0]['lr']:.2e} {time.time() - t0:.0f}s"
                  + (f" peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB" if device.type == "cuda" else ""), flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            model.eval()
            res, _ = evaluate(model, val, device)
            show(res, f"step {step}")
            model.train()
            score = res["all"]["multi"]["all"]
            history.append(dict(step=step, **{p: {m: v[m]["all"] for m in ("input", "multi")} | dict(epe=v["epe"], n=v["n"]) for p, v in res.items()}))
            (out / "history.json").write_text(json.dumps(dict(best=best, history=history), indent=1), encoding="utf-8")
            torch.save(dict(model=model.state_dict(), step=step, val=res, args=vars(a)), out / "last.pt")
            if score > best:
                best = score
                torch.save(dict(model=model.state_dict(), step=step, val=res, args=vars(a)), out / "best.pt")
                (out / "history.json").write_text(json.dumps(dict(best=best, history=history), indent=1), encoding="utf-8")
                print(f"  new best {best:.3f} dB at step {step}", flush=True)
    print(f"done: best mean PSNR {best:.3f} dB in {time.time() - t0:.0f}s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", default="MF1")
    p.add_argument("--init", default="", help="continue from this checkpoint of mv2_train.py (empty: from scratch)")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lr-min", type=float, default=1e-5)
    p.add_argument("--ssim", type=float, default=0.5)
    p.add_argument("--bg-weight", type=float, default=0.25, help="of the L1 loss outside the organ, added to the organ's own (the background is black in the truth, and a model whose loss never sees it fills it with grey: haze())")
    p.add_argument("--flow-weight", type=float, default=1.0, help="of the flow loss on the true correspondence (0: none - an ablation)")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--paths", default="orbit,video,approach")
    p.add_argument("--neighbours", type=int, default=4, help="neighbours per reference frame (4: the OFFSETS of mv2_data; 6: OFFSETS_K6, unsaturated per the mf_knn ablation)")
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--val-every", type=int, default=16, help="of the validation during training: every n-th reference frame")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mem-fraction", type=float, default=0.5)
    p.add_argument("--cpu", action="store_true", help="run on the CPU (smoke tests only)")
    p.add_argument("--eval", default="", help="evaluate this checkpoint on the validation sequences and exit")
    p.add_argument("--split", choices=("val", "test"), default="val", help="of --eval: the validation sequences, or the test split (scored once, for the final selected model)")
    p.add_argument("--single", default=str(SINGLE), help="the single-image model evaluated on the same frames")
    p.add_argument("--every", type=int, default=4, help="of the evaluation: every n-th reference frame")
    p.add_argument("--ablation", choices=["none", "self", "gt-flow"], default="none", help="of the evaluation: see forward()")
    p.add_argument("--window", action="store_true", help="no longer needed (the crop protocol is always run with a single-image model); adds _window to the output name")
    a = p.parse_args()
    D.set_neighbours(a.neighbours)  # before any Seq / eval_items is built; MVSR's fusion input is 3 + 4*n
    if a.eval:
        a.mem_fraction = max(a.mem_fraction, 0.25)  # a whole 512 px frame through the single-image model needs more than 2.4 GiB
        device = pick_device(a)
        ck = torch.load(a.eval, map_location=device, weights_only=False)
        model = M.MVSR(n=a.neighbours).to(device).eval()
        model.load_state_dict(ck["model"])
        single = lrc.build_model(argparse.Namespace(init=a.single), device).eval() if a.single else None
        res, rows = evaluate(model, D.eval_items(D.ROOT, a.split, every=a.every), device, single, log=True, ablation=a.ablation)
        run = Path(a.eval).parent.name + ("" if a.ablation == "none" else f" [{a.ablation}]")
        show(res, f"{run} on the {a.split} sequences (every {a.every}th reference frame)")
        name = HERE / "results" / f"mv2_eval_{Path(a.eval).parent.name}{'' if a.ablation == 'none' else '_' + a.ablation}{'_' + a.split if a.split != 'val' else ''}{'_window' if a.window else ''}.json"
        name.write_text(json.dumps(dict(checkpoint=a.eval, every=a.every, ablation=a.ablation, summary=res, frames=rows), indent=1), encoding="utf-8")
        print("wrote", name, flush=True)
    else:
        train(a)


if __name__ == "__main__":
    main()
