"""Write index.json for a produced v2 dataset: every sequence with its split, mesh, seeds, camera path, brackets, size,
gates and the headline numbers of its reports.

    python -I -u make_index.py <out_root>          (train/ val/ test/ below it)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mvds import __version__, io  # noqa: E402

SPLITS = ("train", "val", "test")


def main():
    root = Path(sys.argv[1])
    index = dict(format=f"mvds {__version__}", root=str(root.resolve()), unit="model radius = 1, bounding sphere centred at the origin",
                 camera_paths=["orbit", "video", "approach"], splits={})
    for split in SPLITS:
        entries = []
        for d in sorted((root / split).glob("*__m*__o*__*")) if (root / split).exists() else []:
            if not (d / "scene.json").exists():
                continue
            meta = io.load_json(d / "scene.json")
            tr, br = meta["trajectory"], meta["brackets"]
            frames = io.load_json(d / "frames.json")
            report = io.load_json(d / "verify_report.json") if (d / "verify_report.json").exists() else None
            rec = io.load_json(d / "recover.json") if (d / "recover.json").exists() else None
            size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
            gates = None if report is None else report.get("gates")
            hl = None if report is None else {v: round(x["highlight_fraction_mean"], 5) for v, x in report["inventory"]["variants"].items()}
            entries.append(dict(
                name=d.name, directory=str(d), split=split, camera_path=tr["path"], mesh=meta["scene"]["kind"], material_seed=tr["material_seed"],
                orbit_seed=tr["orbit_seed"], deform=meta["scene"].get("deform"), frames=tr["frames"], distance=tr["distance"],
                resolution=[meta["camera"]["height"], meta["camera"]["width"]], variants=list(meta["variants"]),
                base_variants=[v for v, x in frames["exposure_rule"].items() if x == "auto"],
                brackets=dict(families=br["families"], every=br["every"], frame_variants={v: len(x) for v, x in frames["frames_of"].items()}),
                gib=round(size / 2**30, 3), vertices=meta["scene"]["vertices"],
                highlight_fraction_mean=hl,
                recoverable=None if rec is None else rec["highlight_recoverable"],
                verified=report is not None, gates=gates, passed=None if gates is None else all(gates.values()),
                min_re_render_psnr=None if report is None else round(report["G1_re_render"]["min_hdr_psnr"], 1),
            ))
        index["splits"][split] = entries
    index["totals"] = {s: dict(sequences=len(v), frames=sum(x["frames"] for x in v), gib=round(sum(x["gib"] for x in v), 2)) for s, v in index["splits"].items()}
    by_path = {}
    for v in index["splits"].values():
        for x in v:
            d = by_path.setdefault(x["camera_path"], dict(sequences=0, frames=0, gib=0.0))
            d["sequences"], d["frames"], d["gib"] = d["sequences"] + 1, d["frames"] + x["frames"], d["gib"] + x["gib"]
    index["totals_by_camera_path"] = {p: dict(sequences=d["sequences"], frames=d["frames"], gib=round(d["gib"], 2)) for p, d in by_path.items()}
    io.save_json(root / "index.json", index)
    for s, t in index["totals"].items():
        print(f"{s}: {t['sequences']} sequences, {t['frames']} frames, {t['gib']} GiB")
    for p, t in index["totals_by_camera_path"].items():
        print(f"  path {p}: {t['sequences']} sequences, {t['frames']} frames, {t['gib']} GiB")
    everything = [x for v in index["splits"].values() for x in v]
    missing = [x["name"] for x in everything if not x["verified"]]
    failed = [f"{x['name']}: {[k for k, ok in x['gates'].items() if not ok]}" for x in everything if x["passed"] is False]
    print(f"{len(everything)} sequences, {sum(x['frames'] for x in everything)} frames, {round(sum(x['gib'] for x in everything), 2)} GiB in total")
    print("unverified sequences:", missing if missing else "none")
    print("sequences failing a gate:", failed if failed else "none")


if __name__ == "__main__":
    main()
