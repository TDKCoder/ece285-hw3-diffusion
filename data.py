"""Histopathology image loading.

All images are decoded once, resized (shorter side -> image_size, then center crop),
and cached as a single uint8 tensor [N, 3, H, W]. The dataset is small (~5k images),
so training keeps the whole cache on the GPU and samples batches from it directly.
The same cache is the "real" reference set for FID/IS in evaluate.py.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def list_images(data_dir):
    files = sorted(p for p in Path(data_dir).rglob("*") if p.suffix.lower() in IMG_EXTS)
    if not files:
        raise FileNotFoundError(f"no images found under {data_dir}")
    return files


def _load_one(args):
    path, size = args
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        scale = size / min(w, h)
        nw, nh = max(size, round(w * scale)), max(size, round(h * scale))
        im = im.resize((nw, nh), Image.Resampling.BICUBIC, reducing_gap=3.0)
        left, top = (nw - size) // 2, (nh - size) // 2
        im = im.crop((left, top, left + size, top + size))
        return np.asarray(im, dtype=np.uint8).transpose(2, 0, 1).copy()


def load_images(data_dir, image_size, cache_dir="data/cache", workers=8):
    """Return a uint8 tensor [N, 3, image_size, image_size], building the cache if needed."""
    cache = Path(cache_dir) / f"{Path(data_dir).name}_{image_size}.pt"
    if cache.exists():
        return torch.load(cache)
    files = list_images(data_dir)
    print(f"decoding {len(files)} images from {data_dir} -> {cache}")
    with ProcessPoolExecutor(workers) as ex:
        arrs = list(ex.map(_load_one, [(f, image_size) for f in files], chunksize=32))
    x = torch.from_numpy(np.stack(arrs))
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(x, cache)
    return x


def to_model_range(x_uint8):
    """uint8 [0, 255] -> float [-1, 1]."""
    return x_uint8.float().div(127.5).sub(1.0)


def to_uint8(x):
    """float [-1, 1] -> uint8 [0, 255]."""
    return x.clamp(-1, 1).add(1).mul(127.5).round().to(torch.uint8)


def random_dihedral(x):
    """Random flips + 90-degree rotations per sample. Tissue patches have no canonical
    orientation, so this multiplies the effective dataset size by 8 without changing
    the image distribution."""
    n = x.shape[0]
    flip = torch.rand(n, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    k = torch.randint(0, 4, (n,), device=x.device)
    out = x.clone()
    for r in (1, 2, 3):
        m = k == r
        if m.any():
            out[m] = torch.rot90(x[m], r, dims=(2, 3))
    return out
