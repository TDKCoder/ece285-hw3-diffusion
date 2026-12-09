"""Train a DDPM on the Histopathology images.

Outputs in --out:
  config.json            all hyperparameters (for the report)
  loss.csv               step, mean loss over the last log interval, lr, elapsed seconds
  samples/step_*.png     EMA sample grids during training
  ckpt.pt                latest checkpoint (model, EMA, optimizer, step); resumed automatically
"""

import argparse
import copy
import csv
import json
import time
from pathlib import Path

import torch
from torchvision.utils import save_image

from data import load_images, random_dihedral, to_model_range
from diffusion import GaussianDiffusion
from unet import UNet


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data/raw/data/Histopathology")
    p.add_argument("--out", default="runs/ddpm64")
    p.add_argument("--image-size", type=int, default=64)
    # model
    p.add_argument("--ch", type=int, default=64)
    p.add_argument("--ch-mult", default="1,2,4,4")
    p.add_argument("--num-res-blocks", type=int, default=2)
    p.add_argument("--attn-res", default="16")
    p.add_argument("--dropout", type=float, default=0.1)
    # diffusion
    p.add_argument("--T", type=int, default=1000)
    p.add_argument("--schedule", choices=["linear", "cosine"], default="linear")
    # optimization
    p.add_argument("--steps", type=int, default=40000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.9995)
    p.add_argument("--no-augment", action="store_true", help="disable random flips/rot90")
    p.add_argument("--amp", choices=["bf16", "none"], default="bf16")
    p.add_argument("--compile", action="store_true", help="torch.compile the model")
    p.add_argument("--seed", type=int, default=0)
    # logging
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--sample-every", type=int, default=5000)
    p.add_argument("--ckpt-every", type=int, default=2500)
    p.add_argument("--sample-steps", type=int, default=100, help="DDIM steps for preview grids")
    return p.parse_args(argv)


def build_model(cfg):
    return UNet(
        image_size=cfg["image_size"],
        ch=cfg["ch"],
        ch_mult=tuple(int(x) for x in str(cfg["ch_mult"]).split(",")),
        num_res_blocks=cfg["num_res_blocks"],
        attn_res=tuple(int(x) for x in str(cfg["attn_res"]).split(",") if x),
        dropout=cfg["dropout"],
    )


@torch.no_grad()
def ema_update(ema, model, decay):
    for pe, pm in zip(ema.parameters(), model.parameters()):
        pe.lerp_(pm, 1 - decay)
    for be, bm in zip(ema.buffers(), model.buffers()):
        be.copy_(bm)


def main(argv=None):
    args = parse_args(argv)
    cfg = vars(args)
    out = Path(args.out)
    (out / "samples").mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    if device.type == "cuda":
        # On WSL/Windows the driver silently spills to system RAM when VRAM runs out, which makes
        # training ~100x slower. Capping the allocator turns that into an immediate OOM instead.
        torch.cuda.set_per_process_memory_fraction(0.9)

    data = load_images(args.data_dir, args.image_size).to(device)  # uint8, whole set on GPU
    print(f"data: {tuple(data.shape)}")

    model = build_model(cfg).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {n_params / 1e6:.1f}M params")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    diffusion = GaussianDiffusion(args.T, args.schedule, device)

    step = 0
    ckpt_path = out / "ckpt.pt"
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        print(f"resumed from {ckpt_path} at step {step}")
    else:
        (out / "loss.csv").write_text("step,loss,lr,elapsed_s\n")
    cfg["n_params"] = n_params
    cfg["n_images"] = data.shape[0]
    (out / "config.json").write_text(json.dumps(cfg, indent=2))

    fwd = torch.compile(model) if args.compile else model
    amp = torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp == "bf16" and device.type == "cuda")

    def save_ckpt():
        tmp = ckpt_path.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "step": step, "config": cfg}, tmp)
        tmp.replace(ckpt_path)

    def save_preview():
        # Same noise every time so grids are comparable across steps; fork_rng leaves training RNG untouched.
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []), amp:
            torch.manual_seed(1234)
            x = diffusion.sample(ema, (64, 3, args.image_size, args.image_size), device,
                                 sampler="ddim", steps=args.sample_steps)
        save_image(x.float().add(1).div(2).clamp(0, 1), out / "samples" / f"step_{step:07d}.png", nrow=8)

    model.train()
    t0, run_loss, run_n = time.time(), 0.0, 0
    log = open(out / "loss.csv", "a", newline="")
    writer = csv.writer(log)
    while step < args.steps:
        idx = torch.randint(0, data.shape[0], (args.batch_size,), device=device)
        x0 = data[idx]
        if not args.no_augment:
            x0 = random_dihedral(x0)
        x0 = to_model_range(x0)

        lr = args.lr * min(1.0, (step + 1) / args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        with amp:
            loss = diffusion.loss(fwd, x0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        step += 1
        ema_update(ema, model, min(args.ema_decay, (1 + step) / (10 + step)))

        run_loss += loss.detach()  # stays on GPU; synced only at log time
        run_n += 1
        if step % args.log_every == 0:
            mean = float(run_loss) / run_n
            elapsed = time.time() - t0
            writer.writerow([step, f"{mean:.6f}", f"{lr:.3e}", f"{elapsed:.1f}"])
            log.flush()
            print(f"step {step:7d}  loss {mean:.4f}  lr {lr:.2e}  {elapsed / 60:.1f} min", flush=True)
            run_loss, run_n = 0.0, 0
        if step % args.ckpt_every == 0 or step == args.steps:
            save_ckpt()
        if step % args.sample_every == 0 or step == args.steps:
            save_preview()
    log.close()
    print("done")


if __name__ == "__main__":
    main()
