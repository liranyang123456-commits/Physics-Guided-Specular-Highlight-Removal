"""Eval-time ablation of the trained multi-frame model: how many of its four neighbours does it need?  The model stays
as it is; the inputs are cut to the first k neighbours (the far pair first: OFFSETS is ordered near-to-far by absolute
value only within video/approach's (-28,-16,16,28) - so report per k and let the reader mind the order).  实验记录 §12.7.

    python -I scratch/mf_knn.py outputs/MF_final/best.pt [1 2 3 4]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import mv2_data as D  # noqa: E402
import mv2_model as M  # noqa: E402
import mv2_train as T  # noqa: E402

torch.set_num_threads(4)
ck = sys.argv[1]
ks = [int(v) for v in sys.argv[2:]] or [1, 2, 3, 4]
model = M.MVSR().eval()
model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model"])
items = D.eval_items(D.ROOT, "val", every=8)
rows = {k: [] for k in ks}
for s, k, x in items:
    for n in ks:  # the dropped neighbours stay as empty slots (zeros): the fusion keeps its 4 inputs
        xb = dict(x)
        for key in ("nb", "flow", "vis"):
            xb[key] = x[key].clone()
            xb[key][n:] = 0
        pred, _, batch = T.forward(model, xb, torch.device("cpu"))
        rows[n] += [T.scores(pred, batch)]
    print(f"frame {k} done", flush=True)
for n in ks:
    v = rows[n]
    print(f"k={n}: all {np.mean([r['all'] for r in v]):6.2f}  in {np.mean([r['in'] for r in v]):6.2f}  out {np.mean([r['out'] for r in v]):6.2f}")
out = {str(n): dict(all=float(np.mean([r["all"] for r in rows[n]])), **{"in": float(np.mean([r["in"] for r in rows[n]])),
                    "out": float(np.mean([r["out"] for r in rows[n]]))}) for n in ks}
(HERE / "results" / f"mf_knn_{Path(ck).parent.name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
