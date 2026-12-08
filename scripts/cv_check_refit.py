"""Cross-validation over the TRAINING views of a fitted world field (label-free generalization check).

For a field that was fitted on the training views T of a scene, the training-view fit check (PSNR_T >= 40 dB) cannot see
a field that explains T but does not generalize.  This script re-fits the field *with the identical recipe*
(initialization, perturbation, optimizer, steps, learning rates; the recipe is read from the checkpoint and its result JSON)
on K-1 folds of the training views, and measures the full-radiance PSNR against the INPUT images of the omitted training
views (PSNR_cv).  Nothing but training images is used: no diffuse ground truth, no held-out-view image or label.  When the
lighting of a field is estimated (unfreeze lighting/both) the lighting of an omitted view is estimated from that view's own
image, exactly as the original protocol does for a new view.  The diffuse ground truth of the omitted views is evaluated
and *stored for reporting only* (``cv.diffuse_psnr``).

Folds are interleaved over the sorted training views (position i belongs to fold i mod K), like the benchmark's held-out
split (every 4th camera of the orbit).

    python scripts/cv_check_refit.py --folds 3 --fold-index 0 --shard 0 --nshards 4
Outputs one JSON per (field, fold) in <out>/folds; analysis in scripts/cv_check_analyze.py.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.utils.cpp_extension

if sys.version_info < (3, 10):      # the conda env that has gsplat is Python 3.9: dataclass(slots=True) does not exist there
    import dataclasses
    _dataclass = dataclasses.dataclass

    def _dataclass_compat(*a, **kw):
        kw.pop("slots", None)
        return _dataclass(*a, **kw)

    _dataclass_compat.__kwdefaults__ = {}
    dataclasses.dataclass = _dataclass_compat

torch.utils.cpp_extension.SUBPROCESS_DECODE_ARGS = ("utf-8", "ignore")

CODE_ROOT = Path(__file__).resolve().parents[1]
# Fitted checkpoints (*.pt) and the rendered benchmark are not part of the release folder; they live in the working project.
ROOT = Path(os.environ.get("CV_RUN_ROOT", r"G:\SpecularReflectionRemoving\mvbrdf_shr"))
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(CODE_ROOT / "scripts"))
from run_sensitivity_unfrozen import (GEOMETRY_LR, apply_perturbation, fit_lighting_of_views,  # noqa: E402
                                      fit_statistics, train_world)
from mvbrdf_shr.world.train import build_pipeline, load_dataset  # noqa: E402

if sys.version_info < (3, 10):
    dataclasses.dataclass = _dataclass

def collect() -> list[tuple[str, str, Path]]:
    """Same enumeration as scripts/eval_view_check.py, rooted at ROOT."""
    out = []
    for n in range(70, 80):
        out.append((f"ten/scene_00{n}", "ten", ROOT / f"outputs/v2/world_scene_00{n}/last.pt"))
    for p in sorted((ROOT / "outputs/v2/material_study").glob("*/last.pt")):
        out.append((f"material/{p.parent.name}", "material", p))
    for p in sorted((ROOT / "outputs/v2/sensitivity").glob("*_seed*.pt")):
        out.append((f"frozen/{p.stem}", "frozen", p))
    for p in sorted((ROOT / "outputs/v2/sensitivity_unfrozen").glob("*.pt")):
        if "_val" not in p.stem:
            out.append((f"unfrozen/{p.stem}", "unfrozen", p))
    return out


OUT_DEFAULT = Path(r"G:\Physics-Guided-Specular-Highlight-Removal\04_实验结果\论文实验输出\v3_reviewer\item3_heldout")


def recipe_of(name: str, group: str, state: dict) -> dict:
    """Optimization options of the field.  The per-field result JSON stores them for the unfrozen study; the other groups
    (ten benchmark scenes, material scenes, frozen sensitivity states) use the plain recipe (materials only)."""
    r = dict(unfreeze="none", geo_scale=1.0, light_lr=1e-2, geo_start=0, blur=0.0, geo_params=tuple(GEOMETRY_LR),
             mat_start=0, geo_eps=1e-8, mask_erode=-1, axis=state.get("axis", "none"), seed=int(state.get("seed", 0)))
    if group == "unfrozen":
        j = json.loads((ROOT / "outputs/v2/sensitivity_unfrozen" / f"{name.split('/')[1]}.json").read_text(encoding="utf-8"))
        r["unfreeze"] = j["unfreeze"]
        r["axis"], r["seed"] = j["axis"], int(j["seed"])
        r["geo_scale"] = j.get("geo_scale", 1.0)
        r["light_lr"] = j.get("light_lr", 1e-2)
        r["geo_start"] = j.get("geo_start") or 0
        r["blur"] = j.get("blur") or 0.0
        r["geo_params"] = tuple((j.get("geo_params") or ",".join(GEOMETRY_LR)).split(","))
        r["mat_start"] = j.get("mat_start") or 0
        r["geo_eps"] = j.get("geo_eps") or 1e-8
        for key in ("surf", "densify", "brdf_ext"):          # not used by any of the 119 fields
            if j.get(key) not in (None, "none"):
                raise NotImplementedError(f"{name}: {key}={j[key]}")
    return r


def folds_of(train_ids: list[int], k: int) -> list[list[int]]:
    ids = sorted(train_ids)
    k = min(k, len(ids))
    return [[v for i, v in enumerate(ids) if i % k == f] for f in range(k)]


def run_task(name: str, group: str, path: Path, k: int, fold: int, out_dir: Path, device) -> None:
    safe = name.replace("/", "__")
    dest = out_dir / "folds" / f"{safe}__K{k}_f{fold}.json"
    if dest.exists():
        return
    state = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dict(state["config"])
    cfg["raster_backend"] = "gsplat"
    train_ids, holdout = list(state["train_ids"]), list(state["holdout_ids"])
    omit = folds_of(train_ids, k)[fold] if fold < min(k, len(train_ids)) else None
    if omit is None:
        return
    sub = [v for v in train_ids if v not in omit]
    rec = recipe_of(name, group, state)
    random.seed(rec["seed"] + 17 * fold)
    np.random.seed(rec["seed"] + 17 * fold)
    torch.manual_seed(rec["seed"] + 17 * fold)
    dataset = load_dataset(cfg)
    pipeline = build_pipeline(dataset, cfg, device, sub)
    generator = torch.Generator().manual_seed(1000 + rec["seed"])
    apply_perturbation(pipeline, rec["axis"], generator)
    start = time.time()
    train_world(pipeline, dataset, cfg, sub, device, rec["unfreeze"], rec["geo_scale"], rec["light_lr"], rec["geo_start"],
                rec["blur"], rec["geo_params"], rec["mask_erode"], None, rec["geo_eps"], [], rec["mat_start"], None)
    fit_seconds = time.time() - start
    if rec["unfreeze"] in ("lighting", "both"):
        fit_lighting_of_views(pipeline, dataset, omit, device)      # lighting of an omitted view: from its own image
    total_seconds = time.time() - start
    row = {"name": name, "group": group, "K": k, "fold": fold, "omit_ids": omit, "fit_ids": sub, "recipe": {a: (list(b) if isinstance(b, tuple) else b) for a, b in rec.items()},
           "fold_train": fit_statistics(pipeline, dataset, sub, device),
           "cv": fit_statistics(pipeline, dataset, omit, device),
           "fit_seconds": fit_seconds, "total_seconds": total_seconds}
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(row, indent=1), encoding="utf-8")
    print(f"{name:55s} K{k} f{fold} omit {omit} | fold-train {row['fold_train']['full_psnr']:6.2f}  CV {row['cv']['full_psnr']:6.2f} "
          f"(med {row['cv']['med_err']:.4f}) | {total_seconds / 60:.1f} min", flush=True)
    del pipeline
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--fold-index", default="0", help="comma list of folds to run")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--nshards", type=int, default=1)
    parser.add_argument("--only", default="", help="substring filter on the field name (comma list)")
    parser.add_argument("--out", default=str(OUT_DEFAULT))
    args = parser.parse_args()
    os.chdir(ROOT)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out)
    known = json.loads((ROOT / "outputs/v2/view_check.json").read_text(encoding="utf-8"))
    fields = [f for f in collect() if f[0] in known]          # the 119 stress fields of the paper
    if args.only:
        keys = args.only.split(",")
        fields = [f for f in fields if any(s in f[0] for s in keys)]
    tasks = [(f, int(fo)) for fo in args.fold_index.split(",") for f in fields]
    for i, ((name, group, path), fold) in enumerate(tasks):
        if i % args.nshards != args.shard:
            continue
        try:
            run_task(name, group, path, args.folds, fold, out_dir, device)
        except Exception as exc:  # keep the shard alive; the failure is logged and can be retried
            import traceback
            traceback.print_exc()
            print("FAILED", name, fold, repr(exc), flush=True)


if __name__ == "__main__":
    main()




