"""Generate images from a trained run with its EMA weights.

Writes individual PNGs to <run>/gen_<sampler><steps>/ plus grid.png (first 64 images).
"""

import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image
from torchvision.utils import save_image

from data import to_uint8
from diffusion import GaussianDiffusion
from train import build_model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="runs/ddpm64")
    p.add_argument("--n", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=250)
    p.add_argument("--sampler", choices=["ddim", "ddpm"], default="ddim")
    p.add_argument("--steps", type=int, default=100, help="DDIM steps (ignored for ddpm, which uses T)")
    p.add_argument("--eta", type=float, default=0.0, help="DDIM stochasticity (0 = deterministic)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(Path(args.run) / "ckpt.pt", map_location=device)
    cfg = ck["config"]
    model = build_model(cfg).to(device).eval()
    model.load_state_dict(ck["ema"])
    diffusion = GaussianDiffusion(cfg["T"], cfg["schedule"], device)

    tag = f"ddpm{cfg['T']}" if args.sampler == "ddpm" else f"ddim{args.steps}"
    out = Path(args.out or Path(args.run) / f"gen_{tag}")
    out.mkdir(parents=True, exist_ok=True)
    print(f"sampling {args.n} images ({tag}) from step {ck['step']} -> {out}")

    torch.manual_seed(args.seed)
    size = cfg["image_size"]
    amp = torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg["amp"] == "bf16" and device.type == "cuda")
    t0, done, grid, sample_s = time.time(), 0, [], 0.0
    while done < args.n:
        b = min(args.batch_size, args.n - done)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ts = time.time()
        with amp:
            x = diffusion.sample(model, (b, 3, size, size), device, args.sampler, args.steps, args.eta,
                                 progress=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        sample_s += time.time() - ts
        imgs = to_uint8(x.float()).permute(0, 2, 3, 1).cpu().numpy()
        for i, im in enumerate(imgs):
            Image.fromarray(im).save(out / f"{done + i:05d}.png")
        n_grid = sum(len(g) for g in grid)
        if n_grid < 64:
            grid.append(x.float()[: 64 - n_grid].cpu())
        done += b
        print(f"{done}/{args.n}  {(time.time() - t0) / 60:.1f} min", flush=True)

    save_image(torch.cat(grid).add(1).div(2).clamp(0, 1), out / "grid.png", nrow=8)
    total_s = time.time() - t0
    nfe = cfg["T"] if args.sampler == "ddpm" else args.steps  # network evaluations per image
    timing = {
        "ckpt_step": ck["step"],
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "network_evals_per_image": nfe,
        "sampling_seconds": round(sample_s, 1),  # GPU time in the sampler only
        "total_seconds": round(total_s, 1),  # including PNG writing
        "ms_per_image": round(1000 * sample_s / args.n, 2),
    }
    (out / "sampling.json").write_text(json.dumps({**vars(args), **timing}, indent=2))
    print(json.dumps(timing, indent=2))


if __name__ == "__main__":
    main()
