"""G7 / Track A stage 1: closed-form per-vertex albedo from multi-view observations (trimmed ridge least squares).

With geometry and lights known, the diffuse radiance of a stored pixel is linear in the albedos of the vertices its
footprint touches.  Where the renderer averages a pixel over its ss x ss samples (`render.shade_image`: under-resolved
lobes, creases, silhouettes) it is their mean, elsewhere it is the sample at the pixel centre:

    D(c, p) = sum_v A(c, p, v) * albedo(c, v),     A(c, p, v) = bary_v * k(c) averaged over the samples that hit
                                                        the surface (or the centre sample's),      k = (ambient + E (n.l)) / pi,

and the specular lobe only adds light.  So albedo must lie on the lower envelope of the unclipped observations:

  1. least squares on all valid pixels with a proximal ridge term (towards the previous estimate),
  2. drop pixels whose observation exceeds the prediction by more than the threshold (specular), re-solve; `rounds` times.

The rows come from the fine G-buffer the data is generated from and follow the renderer's own model of a pixel,
sample by sample.  Describing every pixel by its footprint mean alone is off by up to a per cent of the radiance at
creases, and by its centre sample alone by 1 - 2 % of the frame radiance beyond a few radii (33 - 41 dB against the
stored diffuse, where the footprint model gives 76 dB); either limits the solve.

The solver only sees the stored observations (hdr, or the 8-bit rgb converted back to linear radiance), never the
diffuse ground truth; it is evaluated on held-out frames that take no part in the fit, against the stored diffuse.

Run (WSL, after ``source env.sh``):
  python -I -u albedo_solve.py <sequence dir> --variants L0,L2a --fit 16 --holdout 1,5,9,13 [--observation rgb]
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mvds import io, light, render, sensor  # noqa: E402
from mvds.reader import Sequence  # noqa: E402

REGIONS = ("dry", "normal", "wet", "fluid")


def srgb_to_lin(x):
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055).pow(2.4))


def unit_diffuse_fine(r, fine, lights, strips=8):
    """Diffuse radiance per unit albedo at every sample of the fine G-buffer, shaded in horizontal strips (the whole
    grid with its temporaries does not need to be in memory at once)."""
    out = torch.zeros_like(fine["albedo"])
    fh = out.shape[1]
    for s in range(strips):
        sl = slice(s * fh // strips, (s + 1) * fh // strips)
        part = {key: fine[key][:, sl] for key in render.SHADING_KEYS}
        part["hit"], part["albedo"] = fine["hit"][sl], torch.ones_like(part["albedo"])
        out[:, sl] = render.shade_set(part, lights)[0]
    return out


def footprint_rows(r, sen, seq, k, variants, mode, dev):
    """The rows of the fit for frame k: one per valid object pixel and variant.

    -> per entry: its row (within this frame) and vertex; the coefficient of each colour; the observed radiance per
       row; the number of rows.  Entries with the same (pixel, vertex) are already summed."""
    h, w = seq.res
    K = torch.tensor(seq.K, dtype=torch.float32, device=dev)
    gb, fine = r.frame(seq.c2w(k).to(dev), K, w, h)  # as generate.py: centre samples + the fine grid they are cut from
    ss = render.SS
    fh, fw = fine["hit"].shape
    samples = torch.nonzero(fine["hit"].reshape(-1)).squeeze(1)
    pix = (samples // fw) // ss * w + (samples % fw) // ss  # the pixel of each sample that hit the surface
    n_hit = fine["hit"].reshape(h, ss, w, ss).sum((1, 3)).reshape(-1).clamp(min=1)
    tri = fine["face"].reshape(-1)[samples]
    vertex = r.faces[tri].reshape(-1)  # (3 n): the corners of each sample, sample-major
    bary = fine["bary"].reshape(3, -1)[:, samples].t().reshape(-1)
    key = (pix[:, None] * r.n_faces + tri[:, None]) * 3 + torch.arange(3, device=dev)
    key, inverse = torch.unique(key.reshape(-1), return_inverse=True)  # one per (pixel, triangle, corner)
    row_of = torch.zeros(key.numel(), dtype=torch.long, device=dev).index_copy_(0, inverse, pix.repeat_interleave(3))  # same pixel for a given key
    col_of = torch.zeros(key.numel(), dtype=torch.long, device=dev).index_copy_(0, inverse, vertex)
    # As the renderer stores a pixel (`render.shade_image`): the mean over the samples that hit where it is averaged,
    # elsewhere the centre sample alone
    centre = ((samples // fw) % ss == ss // 2) & ((samples % fw) % ss == ss // 2)
    mean_w, centre_w = bary / n_hit[pix].repeat_interleave(3), bary * centre.repeat_interleave(3)
    blocks = []
    for v in variants:
        lights = [light.Light(**d) for d in seq.light(k, v)]
        averaged = render.footprint_pixels(gb, lights).reshape(-1)[pix].repeat_interleave(3)
        k_unit = unit_diffuse_fine(r, fine, lights).reshape(3, -1)[:, samples]  # diffuse radiance per unit albedo
        vals = k_unit.repeat_interleave(3, 1) * torch.where(averaged, mean_w, centre_w)[None]  # (3, 3 n)
        agg = torch.stack([torch.zeros(key.numel(), device=dev).index_add_(0, inverse, vals[c]) for c in range(3)])
        if mode == "hdr":
            obs = torch.from_numpy(seq.hdr(k, v)).to(dev)
            valid = gb["hit"] & (obs.amax(0) * seq.exposure(k, v) < 0.996)  # not clipped by the camera exposure
        else:
            rgb = torch.from_numpy(np.ascontiguousarray(io.load_png(seq.root / f"rgb/{v}/{k:06d}.png").transpose(2, 0, 1))).to(dev).float() / 255
            g_v = torch.from_numpy(seq.gain(v)).to(dev).view(3, 1, 1)
            obs = srgb_to_lin(rgb) / (seq.exposure(k, v) * g_v * sen.vignette(h, w, dev))
            valid = gb["hit"] & (rgb.amax(0) < 250.0 / 255)
        keep = valid.reshape(-1)[row_of]
        rows, entry_rows = torch.unique(row_of[keep], return_inverse=True)
        blocks.append((entry_rows, col_of[keep], agg[:, keep], obs.permute(1, 2, 0).reshape(-1, 3)[rows], rows.numel()))
    return blocks


def cg(matvec, b, x0, iters, tol=1e-12):
    x, r = x0.clone(), b - matvec(x0)
    p, rs, b2 = r.clone(), float((r * r).sum()), float((b * b).sum())
    for _ in range(iters):
        ap = matvec(p)
        alpha = rs / max(float((p * ap).sum()), 1e-30)
        x, r = x + alpha * p, r - alpha * ap
        rs_new = float((r * r).sum())
        if rs_new < tol * b2:
            break
        p, rs = r + (rs_new / rs) * p, rs_new
    return x


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("root")
    p.add_argument("--variants", default="L0")
    p.add_argument("--fit", type=int, default=16, help="number of frames used for the fit")
    p.add_argument("--holdout", default="0,4,8,12", help="held-out frame indices (evaluation only)")
    p.add_argument("--observation", default="hdr", choices=("hdr", "rgb"))
    p.add_argument("--tau", type=float, default=0.002, help="a pixel counts as specular when, in a channel, observation - prediction exceeds max(tau, tau_rel * prediction); tau in radiance units")
    p.add_argument("--tau-rel", type=float, default=0.0, help="the same threshold relative to the pixel's predicted radiance: the haze around a lobe is a fraction of the diffuse, whatever the distance")
    p.add_argument("--ridge", type=float, default=1e-3)
    p.add_argument("--laplacian", type=float, default=0.0, help="graph-Laplacian smoothing, as a multiple of the ridge scale")
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--iters", type=int, default=400)
    p.add_argument("--mem-fraction", type=float, default=0.25)
    a = p.parse_args()
    t0 = time.time()
    dev = torch.device("cuda")
    seq = Sequence(a.root)
    variants = a.variants.split(",")
    hold = [int(x) for x in a.holdout.split(",")]
    n = len(seq)
    mesh = seq.mesh()
    sc = seq.scene()
    r = render.MeshRenderer(sc, dev, a.mem_fraction)
    n_v = len(mesh["verts"])
    sen = sensor.Sensor(sensor.SensorConfig(**seq.meta["sensor"]), seq.meta["light"]["colour"], 0, dev)
    fit = [int(k) for k in np.unique(np.linspace(0, n - 1, min(n, a.fit + len(hold))).round().astype(int)) if int(k) not in hold][: a.fit]
    rows, cols, vals, obs, n_rows = [], [], [], [], 0
    for k in fit:  # one block per frame; rows of different frames are numbered on
        for entry_rows, col, val, o, m in footprint_rows(r, sen, seq, k, variants, a.observation, dev):
            rows.append(entry_rows + n_rows)
            cols.append(col)
            vals.append(val)
            obs.append(o)
            n_rows += m
    rows, cols, vals = torch.cat(rows), torch.cat(cols), torch.cat(vals, 1)
    obs_c = torch.cat(obs).t().contiguous()  # (3, rows)
    triplets = torch.stack([rows, cols])
    A = [torch.sparse_coo_tensor(triplets, vals[c], (n_rows, n_v)).coalesce().to_sparse_csr() for c in range(3)]
    At = [m.t().to_sparse_csr() for m in A]
    cols = A[0].col_indices()  # the pattern is shared: the light colour is positive in every channel
    row_of_entry = torch.repeat_interleave(torch.arange(n_rows, device=dev), torch.diff(A[0].crow_indices()))
    print(f"{len(fit)} fit frames x {len(variants)} variants -> {n_rows} pixel rows, {cols.numel()} entries, observation = {a.observation}; {time.time() - t0:.0f}s", flush=True)

    gt = torch.from_numpy(mesh["albedo"]).to(dev).T.contiguous()  # (3, V)
    # prior: the global albedo implied by the rows - the constant albedo that explains each row's observation, whose
    # median over the rows is robust to the highlighted ones.  (Taking only rows in which one vertex carries >= 90 %
    # of the coefficient leaves nothing on a coarse mesh seen at a close range, such as the tube.)
    row_sum = torch.stack([torch.sparse.mm(A[c], torch.ones(n_v, 1, device=dev))[:, 0] for c in range(3)])  # (3, rows)
    with_rows = row_sum > 1e-9
    prior = torch.stack([(obs_c[c][with_rows[c]] / row_sum[c][with_rows[c]]).median() for c in range(3)]).clamp(0, 0.95)
    a_hat = prior[:, None].expand(3, n_v).contiguous()
    w = torch.ones(n_rows, device=dev)
    region = torch.from_numpy(mesh["region"]).to(dev)
    seen = torch.zeros(n_v, dtype=torch.bool, device=dev).index_fill_(0, cols.unique(), True)  # vertices that occur in the rows
    rmse = lambda x: float((x - gt)[:, seen].square().mean().sqrt())  # noqa: E731
    # graph Laplacian of the mesh (edges of both directions): albedo is piecewise smooth, which resolves vertices
    # that always appear in the same barycentric combination and are otherwise under-determined
    f = mesh["faces"]
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    src = torch.from_numpy(np.concatenate([e[:, 0], e[:, 1]])).long().to(dev)
    dst = torch.from_numpy(np.concatenate([e[:, 1], e[:, 0]])).long().to(dev)
    degree = torch.zeros(n_v, device=dev).index_add_(0, src, torch.ones_like(src, dtype=torch.float32))

    def laplacian(x):
        return degree * x - torch.zeros(n_v, device=dev).index_add_(0, dst, x[src])

    print(f"prior albedo {prior.cpu().numpy().round(3).tolist()}, {int(degree.gt(0).sum())} connected vertices, {int(seen.sum())} seen", flush=True)
    for round_ in range(a.rounds):
        for c in range(3):
            w_entry = w[row_of_entry]
            lam = a.ridge * float(torch.zeros(n_v, device=dev).index_add_(0, cols, A[c].values().square() * w_entry).mean())
            mu = a.laplacian * lam / a.ridge  # same scale as the ridge term
            rhs = torch.sparse.mm(At[c], (w * obs_c[c])[:, None])[:, 0] + lam * a_hat[c]
            # both products with 2-D right-hand sides: torch densifies the sparse matrix for 1-D operands at this size
            def matvec(x, c=c, lam=lam, mu=mu):
                y = torch.sparse.mm(A[c], x[:, None])[:, 0]
                return torch.sparse.mm(At[c], (w * y)[:, None])[:, 0] + lam * x + mu * laplacian(x)

            a_hat[c] = cg(matvec, rhs, a_hat[c], a.iters)
        a_hat = a_hat.clamp(0, 0.95)
        pred = torch.stack([torch.sparse.mm(A[c], a_hat[c][:, None])[:, 0] for c in range(3)])
        resid = (obs_c - pred).amax(0)
        if round_ + 1 < a.rounds:  # channel by channel: the haze around a lobe is white on reddish tissue, so the blue channel sees it first
            w = (~(obs_c - pred > torch.clamp(a.tau_rel * pred, min=a.tau))).any(0).float() if a.tau_rel > 0 else (resid < a.tau).float()
        print(f"  round {round_}: keeping {float(w.mean()):.4f} of the rows, |residual| median {float(resid.abs().median()):.2e}, "
              f"albedo RMSE on observed vertices {rmse(a_hat):.4f}", flush=True)
    rmse_region = {name: float((a_hat - gt)[:, (region == code) & seen].square().mean().sqrt()) for code, name in enumerate(REGIONS)}

    # ---- held-out frames: re-render the diffuse lobe with the estimated albedo, as the data is stored, and compare
    def renderer_with(albedo):
        s = replace(sc)
        s.albedo = np.ascontiguousarray(albedo, dtype=np.float32)
        return render.MeshRenderer(s, dev, a.mem_fraction)

    r_est = renderer_with(a_hat.permute(1, 0).cpu().numpy())
    r_flat = renderer_with(np.tile(np.array([0.35, 0.16, 0.10], np.float32), (n_v, 1)))
    out = []
    for k in hold:
        K = torch.tensor(seq.K, dtype=torch.float32, device=dev)
        c2w = seq.c2w(k).to(dev)
        m = torch.from_numpy(seq.gbuf(k)["depth"][0] > 0).to(dev)  # the object mask of the frame
        res = dict(frame=k, dist=seq.distance(k))
        for v in variants:
            lights = [light.Light(**d) for d in seq.light(k, v)]
            truth = torch.from_numpy(seq.diffuse(k, v)).to(dev)
            peak = float(truth.amax())

            def psnr(rr):  # the diffuse lobe as generate.py stores it: pixel centres, footprint-averaged where needed
                g, fine = rr.frame(c2w, K, *seq.res)
                pred = rr.shade_image(fine, g, lights)[0]
                return float(10 * torch.log10(peak**2 / (pred - truth).square().sum(0)[m].mean().clamp(min=1e-30)))

            res[v] = dict(solved=psnr(r_est), flat_guess=psnr(r_flat), gt_albedo=psnr(r))
        out.append(res)
    rep = dict(root=str(seq.root), variants=variants, fit_frames=fit, holdout_frames=hold, observation=a.observation, tau=a.tau, tau_rel=a.tau_rel, ridge=a.ridge, laplacian=a.laplacian, prior=prior.tolist(), rows=n_rows, entries=int(cols.numel()),
               observed_vertex_fraction=float(seen.float().mean()), albedo_rmse_observed=rmse(a_hat), albedo_rmse_by_region=rmse_region, kept_row_fraction=float(w.mean()), holdout=out)
    np.save(seq.root / "albedo_est.npy", a_hat.permute(1, 0).cpu().numpy().astype(np.float32))  # for the specular fit (spec_fit.py --albedo est)
    io.save_json(seq.root / f"albedo_solve_{a.observation}.json", rep)
    solved = [x[v]["solved"] for x in out for v in variants]
    for v in variants:
        s = [x[v]["solved"] for x in out]
        print(f"{v}: held-out diffuse PSNR  solved {np.mean(s):.2f} dB (min {np.min(s):.2f}; per frame {np.round(s, 2).tolist()}) | "
              f"GT albedo re-render {np.mean([x[v]['gt_albedo'] for x in out]):.2f} | flat guess {np.mean([x[v]['flat_guess'] for x in out]):.2f}")
    print(f"albedo RMSE on observed vertices ({float(seen.float().mean()):.3f} of all) {rep['albedo_rmse_observed']:.4f} (" + ", ".join(f"{k} {x:.4f}" for k, x in rmse_region.items()) + f"); {time.time() - t0:.0f}s")
    print(f"SUMMARY {seq.root.name} [{','.join(variants)}] tau {a.tau:g} rel {a.tau_rel:g}: held-out PSNR mean {np.mean(solved):.2f} min {np.min(solved):.2f} dB, "
          f"albedo RMSE {rep['albedo_rmse_observed']:.4f}, rows kept {float(w.mean()):.4f}", flush=True)


if __name__ == "__main__":
    main()
