"""Inception Score and FID of generated images, following the PyTorch-Ignite tutorial
https://pytorch-ignite.ai/blog/gan-evaluation-with-fid-and-is/ :

  fid_metric = FID(device=...)
  is_metric  = InceptionScore(device=..., output_transform=lambda x: x[0])
  images resized to 299x299 with PIL bilinear, then ToTensor, evaluated by an ignite Engine
  whose step returns (fake, real).

One deliberate fix: the tutorial passes [-1, 1] tensors to ToPILImage, which expects [0, 1]
and corrupts negative values. Here images go through PIL as uint8, so the metric inputs are
correct [0, 1] tensors.

Note that ignite's default FID ("fid") is computed on Inception's 1000-way softmax output
(num_features=1000), not the 2048-d pool3 features of the original FID paper. Because softmax
probabilities are tiny, its values are much smaller than published FIDs (a barely trained model
scored 0.11 here). The standard 2048-d version is also reported as "fid_pool3" unless --no-pool3.

The real reference set is the cached training images at the model's resolution. FID needs equal
numbers of real and fake images; n = min(#fake, #real, --n), real images drawn at random.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from ignite.engine import Engine
from ignite.metrics import FID, InceptionScore
from ignite.metrics.gan.utils import InceptionModel
from PIL import Image
from torchvision.transforms.functional import to_tensor

from data import load_images


def interpolate(batch_uint8):
    """uint8 [B, 3, H, W] -> float [B, 3, 299, 299] in [0, 1] (PIL bilinear, as in the tutorial)."""
    arr = []
    for img in batch_uint8:
        pil = Image.fromarray(img.permute(1, 2, 0).numpy())
        arr.append(to_tensor(pil.resize((299, 299), Image.BILINEAR)))
    return torch.stack(arr)


def load_folder(folder):
    files = sorted(Path(folder).glob("[0-9]*.png"))
    if not files:
        raise FileNotFoundError(f"no generated PNGs in {folder}")
    return torch.from_numpy(np.stack([np.asarray(Image.open(f).convert("RGB")) for f in files])).permute(0, 3, 1, 2)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fake", required=True, help="folder of generated PNGs (from sample.py)")
    p.add_argument("--data-dir", default="data/raw/data/Histopathology")
    p.add_argument("--n", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--no-pool3", action="store_true", help="skip the standard 2048-d pool3 FID")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    fake = load_folder(args.fake)
    real = load_images(args.data_dir, fake.shape[-1])
    n = min(len(fake), len(real), args.n)
    g = torch.Generator().manual_seed(args.seed)
    real = real[torch.randperm(len(real), generator=g)[:n]]
    fake = fake[:n]
    n -= n % args.batch_size  # FID.update needs equal-size (fake, real) batches; keep batches full
    print(f"evaluating {n} fake vs {n} real images at {fake.shape[-1]}px")

    def evaluation_step(engine, idx):
        sl = slice(idx * args.batch_size, (idx + 1) * args.batch_size)
        return interpolate(fake[sl]).to(device), interpolate(real[sl]).to(device)

    evaluator = Engine(evaluation_step)
    FID(device=device).attach(evaluator, "fid")
    InceptionScore(device=device, output_transform=lambda x: x[0]).attach(evaluator, "is")
    # Reference value: IS of the real images under the same pipeline.
    InceptionScore(device=device, output_transform=lambda x: x[1]).attach(evaluator, "is_real")
    if not args.no_pool3:
        FID(num_features=2048, feature_extractor=InceptionModel(return_features=True, device=device),
            device=device).attach(evaluator, "fid_pool3")

    state = evaluator.run(range(n // args.batch_size), max_epochs=1)
    results = {"n": n, **{k: float(v) for k, v in state.metrics.items()}}
    print(json.dumps(results, indent=2))
    (Path(args.fake) / "metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
