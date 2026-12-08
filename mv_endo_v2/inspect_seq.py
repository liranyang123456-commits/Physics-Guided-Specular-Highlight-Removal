"""Summarise a generated sequence: what exists, with which exposure rule, and the v2 records (light poses, motion).

    python -I -u inspect_seq.py <sequence dir> [--frame 8]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mvds import io, light  # noqa: E402
from mvds.reader import Sequence  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("--frame", type=int, default=8)
    a = p.parse_args()
    seq = Sequence(a.root)
    meta, k = seq.meta, min(a.frame, len(seq) - 1)
    print(f"{seq.root}: {seq.meta['format_version']}, path {seq.path}, {len(seq)} frames {seq.res}, mesh {meta['scene']['kind']} "
          f"({meta['scene']['vertices']} vertices, deform {meta['scene'].get('deform')})")
    print("variants:", {v: len(seq.frames_of[v]) for v in seq.variants})
    print("exposure rule:", seq.frames.get("exposure_rule"))
    gains = {v: np.round(seq.gain(v), 4).tolist() for v in seq.variants}
    print("gain of L0", gains.get("L0"), " of a bracket", gains.get("D10a", gains.get("I025")))
    if seq.has(k, "L0"):
        print(f"exposures at frame {k}:", {v: round(seq.exposure(k, v), 4) for v in seq.variants if seq.has(k, v)})
    poses = seq.poses
    print("distance:", [round(x["dist"], 2) for x in poses[:: max(len(poses) // 8, 1)]], " theta:", [round(x["theta_deg"], 1) for x in poses[:: max(len(poses) // 8, 1)]])
    if seq.light_poses is not None:
        fr = seq.light_poses["frames"][k]
        print(f"frame {k}: target {np.round(fr['target'], 3).tolist()}")
        for v in seq.variants:
            if not seq.has(k, v):
                continue
            for i, e in enumerate(fr["lights"][v][:2]):
                print(f"  {v}[{i}]: position in camera frame {np.round(e['position_cam'], 3).tolist()}, off-axis from the object centre "
                      f"{e.get('offaxis_centre_deg', float('nan')):.2f} deg, from the look-at target {e['offaxis_deg']:.2f} deg, "
                      f"distance {e['distance_to_target'] if e['distance_to_target'] is None else round(e['distance_to_target'], 3)}, "
                      f"normal irradiance {np.round(e['irradiance_normal'], 3).tolist()}")
        if fr["motion"] is not None:
            print("motion since the previous frame:", {key: (np.round(val, 5).tolist() if isinstance(val, list) else round(val, 4)) for key, val in fr["motion"].items()})
    for v in seq.variants:
        if light.family(v) == "polar" and seq.has(k, v):
            f = seq.polar(k, v)
            d = seq.diffuse(k, v) if (seq.root / f"diffuse/{v}/{k:06d}.nds").exists() else None
            lit = d.max(0) > 1e-4 * d.max() if d is not None else np.ones(f.shape[1:], bool)
            on = f[0][lit]
            print(f"analyser factor {v} at frame {k} (lit pixels): min {on.min():.3f}, median {np.median(on):.3f}, max {on.max():.3f}")
    if (seq.root / "recover.json").exists():
        rec = io.load_json(seq.root / "recover.json")
        print(f"recoverability ({rec['reference_frames']} reference frames, {rec['highlight_pixels']} L0 highlight pixels, {rec['saturated_highlight_pixels']} of them saturated): "
              + "; ".join(f"{name} {100 * x:.1f}%" for name, x in rec["highlight_recoverable"].items()))
        if (seq.root / f"recover/{k:06d}.nds").exists():
            lab = seq.recover(k)
            on = io.load(seq.root / f"gbuf/{k:06d}.nds")["depth"][0] > 0
            print(f"recover labels at frame {k}: " + ", ".join(f"{key} max {int(lab[key].max())}, mean on the object {float(lab[key][0][on].mean()):.2f}" for key in ("count_view", "count_view_l0", "count_light", "count_any")))
    if (seq.root / "preview_brackets.png").exists():
        print("preview_brackets.png:", seq.root / "preview_brackets.png")
    io_ = io.load(seq.root / f"gbuf/{k:06d}.nds") if (seq.root / f"gbuf/{k:06d}.nds").exists() else None
    if io_ is not None:
        print("gbuf keys:", {key: (val.shape, str(val.dtype)) for key, val in io_.items()})


if __name__ == "__main__":
    main()
