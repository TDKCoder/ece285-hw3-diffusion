"""Memorization and low-variance-tile checks for generated images.

1. Nearest neighbors: for generated images, the closest real training image by L2 distance in
   pixel space at the model resolution (values in [0, 1]). The search covers all 8 flips/90-degree
   rotations of every real image, because training used those augmentations and a memorized sample
   could come out rotated. Two figures: <run>/nearest_neighbors.png for the first --n-show generated
   images (uncurated), and <run>/nearest_neighbors_closest_textured.png for the --n-show textured
   samples (pixel std >= --textured-std) closest to any training image out of all generated images,
   the strongest memorization test. For scale, generated->real NN distances are compared with
   real->real leave-one-out NN distances: a generator that copies training images would sit far
   below the real->real distribution. Real near-duplicate pairs are also counted and characterized.
2. Low-variance tiles: fraction of near-uniform tiles (per-image pixel std below thresholds, 0-255
   scale), split into bright / dark / other by mean intensity, in the real and generated sets.

Also saves <run>/samples_uncurated_2x16.png (first 32 generated images) for the report.
Writes <run>/analysis.json.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torchvision.utils import save_image

from data import load_images
from evaluate import load_folder

STD_THRESHOLDS = (5, 10, 15, 20)
BRIGHT, DARK = 200, 60  # mean-intensity cutoffs (0-255) for classifying low-variance tiles


def dihedral8(x):
    """All 8 flips/rotations: [8 * N, C, H, W], ordered transform-major (row k*N + i is image i)."""
    outs = []
    for flip in (False, True):
        y = x.flip(3) if flip else x
        outs += [torch.rot90(y, r, dims=(2, 3)) for r in range(4)]
    return torch.cat(outs)


@torch.no_grad()
def nn_search(queries, keys, key_owner, query_owner=None, chunk=256):
    """L2 nearest key per query (flattened float vectors). If query_owner is given, keys with the same
    owner as the query are excluded (leave-one-out). Returns (distance, key index)."""
    kn = (keys * keys).sum(1)
    dists, idxs = [], []
    for s in range(0, len(queries), chunk):
        q = queries[s:s + chunk]
        d2 = (q * q).sum(1, keepdim=True) + kn[None] - 2 * q @ keys.T
        if query_owner is not None:
            d2[query_owner[s:s + chunk, None] == key_owner[None]] = float("inf")
        m, i = d2.min(1)
        dists.append(m.clamp(min=0).sqrt())
        idxs.append(i)
    return torch.cat(dists), torch.cat(idxs)


def low_variance_stats(x_uint8):
    x = x_uint8.float()
    std = x.flatten(1).std(1)
    mean = x.flatten(1).mean(1)
    out = {"n": len(x), "std_quantiles": {q: round(std.quantile(q).item(), 2) for q in (0.01, 0.05, 0.5)}}
    for t in STD_THRESHOLDS:
        low = std < t
        out[f"std<{t}"] = {
            "count": int(low.sum()),
            "pct": round(100 * low.float().mean().item(), 2),
            "bright": int((low & (mean > BRIGHT)).sum()),
            "dark": int((low & (mean < DARK)).sum()),
            "other": int((low & (mean >= DARK) & (mean <= BRIGHT)).sum()),
        }
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="runs/ddpm64")
    p.add_argument("--gen", default="gen_ddim100")
    p.add_argument("--data-dir", default="data/raw/data/Histopathology")
    p.add_argument("--n-show", type=int, default=8)
    p.add_argument("--textured-std", type=float, default=20,
                   help="pixel-std threshold (0-255) for a tile to count as textured, not blank")
    p.add_argument("--dup-l2", type=float, default=2.0, help="real->real L2 below which images are near-duplicates")
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False  # exact fp32 distances

    run = Path(args.run)
    fake_u8 = load_folder(run / args.gen)
    real_u8 = load_images(args.data_dir, fake_u8.shape[-1])
    n_real = len(real_u8)
    fake = fake_u8.to(device).float().div(255).flatten(1)
    real = real_u8.to(device).float().div(255)
    keys = dihedral8(real).flatten(1)
    owner = torch.arange(n_real, device=device).repeat(8)  # real image index of each key

    # generated -> real (all generated images, for the distribution)
    g_dist, g_idx = nn_search(fake, keys, owner)
    # real -> other real images (leave-one-out over all 8 transforms of itself)
    r_dist, r_idx = nn_search(real.flatten(1), keys, owner, query_owner=torch.arange(n_real, device=device))
    del keys
    g_dist, g_idx, r_dist, r_idx = g_dist.cpu(), g_idx.cpu(), r_dist.cpu(), r_idx.cpu()
    g_std = fake_u8.float().flatten(1).std(1)
    r_std = real_u8.float().flatten(1).std(1)
    r_mean = real_u8.float().flatten(1).mean(1)
    g_tex, r_tex = g_std >= args.textured_std, r_std >= args.textured_std

    def summary(d):
        return {k: round(v, 3) for k, v in {
            "min": d.min().item(), "p5": d.quantile(0.05).item(), "median": d.median().item(),
            "mean": d.mean().item()}.items()}

    p5_real, p5_real_tex = r_dist.quantile(0.05), r_dist[r_tex].quantile(0.05)
    dup = r_dist < args.dup_l2
    partner = r_idx[dup] % n_real
    results = {
        "nn_l2_note": "L2 over 3x64x64 pixels in [0,1]; RMSE per pixel = L2 / sqrt(12288)",
        "gen_to_real_nn_l2": summary(g_dist),
        "real_to_real_loo_nn_l2": summary(r_dist),
        "gen_frac_below_real_p5": round((g_dist < p5_real).float().mean().item(), 4),
        f"textured_only_std>={args.textured_std}": {
            "gen_n": int(g_tex.sum()), "real_n": int(r_tex.sum()),
            "gen_to_real_nn_l2": summary(g_dist[g_tex]),
            "real_to_real_loo_nn_l2": summary(r_dist[r_tex]),
            "gen_frac_below_real_p5": round((g_dist[g_tex] < p5_real_tex).float().mean().item(), 4),
        },
        f"real_near_duplicates_l2<{args.dup_l2}": {
            "images": int(dup.sum()),
            "both_std<5": int(((r_std[dup] < 5) & (r_std[partner] < 5)).sum()),
            f"both_std<{args.textured_std}": int(((r_std[dup] < args.textured_std)
                                                  & (r_std[partner] < args.textured_std)).sum()),
            "bright_mean>200": int((r_mean[dup] > BRIGHT).sum()),
            "std_max": round(r_std[dup].max().item(), 2) if dup.any() else None,
        },
        "low_variance": {"real": low_variance_stats(real_u8), "generated": low_variance_stats(fake_u8)},
    }

    real_all = dihedral8(real).cpu()

    def pair_figure(gen_ids, name):
        """Generated (top) vs nearest real in the matching orientation (bottom)."""
        k = len(gen_ids)
        fig, axes = plt.subplots(2, k, figsize=(0.95 * k, 2.15))
        pairs = []
        for j, g in enumerate(gen_ids):
            ki = g_idx[g].item()
            axes[0, j].imshow(fake_u8[g].permute(1, 2, 0).numpy())
            axes[1, j].imshow(real_all[ki].permute(1, 2, 0).clamp(0, 1).numpy())
            axes[1, j].set_xlabel(f"L2 {g_dist[g].item():.1f}", fontsize=8, labelpad=2)
            pairs.append({"generated": g, "real_index": ki % n_real, "transform": ki // n_real,
                          "l2": round(g_dist[g].item(), 3), "gen_std": round(g_std[g].item(), 1)})
            for ax in axes[:, j]:
                ax.set_xticks([]), ax.set_yticks([])
        axes[0, 0].set_ylabel("generated", fontsize=8)
        axes[1, 0].set_ylabel("nearest real", fontsize=8)
        fig.tight_layout(pad=0.2, w_pad=0.3, h_pad=0.2)
        for ext in ("png", "pdf"):
            fig.savefig(run / f"{name}.{ext}", dpi=200)
        plt.close(fig)
        return pairs

    # Uncurated: the first n_show generated images.
    results["uncurated_pairs"] = pair_figure(list(range(args.n_show)), "nearest_neighbors")
    # Hardest memorization test: the n_show textured samples (std >= textured_std) closest to any
    # training image, out of all generated images. Blank tiles are excluded because flat images are
    # close in L2 regardless of how they were made.
    tex_ids = g_tex.nonzero().flatten()
    closest = tex_ids[g_dist[tex_ids].argsort()[: args.n_show]].tolist()
    results["closest_textured_pairs"] = pair_figure(closest, "nearest_neighbors_closest_textured")

    # Compact uncurated sample strip (first 32 generated images, 2 rows x 16) for the report.
    save_image(fake_u8[:32].float() / 255, run / "samples_uncurated_2x16.png", nrow=16, padding=1, pad_value=1.0)

    (run / "analysis.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
