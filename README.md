# Denoising diffusion model for histopathology images (ECE285 Homework 3)

A DDPM (Ho et al. 2020) implemented from scratch in PyTorch and trained on the Histopathology collection (5179 images) of the Kaggle dataset [rushilprajapati/data-final](https://www.kaggle.com/datasets/rushilprajapati/data-final). Generated images are scored with Inception Score and FID, following the [PyTorch-Ignite GAN evaluation tutorial](https://pytorch-ignite.ai/blog/gan-evaluation-with-fid-and-is/).

## Environment

Tested with:

| Package | Version |
|---|---|
| Python | 3.13.13 (miniconda base env) |
| torch | 2.11.0+cu130 |
| torchvision | 0.26.0 |
| pytorch-ignite | 0.5.5 |
| numpy / scipy | 2.4.1 / 1.17.1 |
| pillow / matplotlib / tqdm | 12.2.0 / 3.10.8 / 4.67.1 |
| kaggle (CLI) | 2.2.5 |

GPU: NVIDIA RTX 5070 Laptop (8 GB) under WSL2.

### LD_LIBRARY_PATH workaround

On this machine (Ubuntu 20.04 under WSL2), importing numpy or torch fails with:

```
ImportError: /lib/x86_64-linux-gnu/libstdc++.so.6: version `GLIBCXX_3.4.29' not found
```

The system libstdc++ is older than the one the conda packages were built against. Conda ships a newer copy, so point the dynamic loader at it before running anything:

```bash
export LD_LIBRARY_PATH=$HOME/miniconda3/lib
```

### GPU memory

When VRAM runs out under WSL2, the driver spills to system RAM instead of raising an out-of-memory error, and training becomes about 100× slower. `train.py` caps PyTorch at 90% of VRAM so this fails fast instead. The defaults (base width 64, batch 64, 64×64 images) peak at about 6 GiB. Larger widths need a smaller batch.

## Data

You need a Kaggle account and an API token in `~/.kaggle/kaggle.json` (Kaggle → Settings → API → Create New Token).

```bash
kaggle datasets download rushilprajapati/data-final -p data
unzip -q data/data-final.zip -d data/raw && rm data/data-final.zip
ls data/raw/data/Histopathology | wc -l    # 5179
```

The download is about 2.3 GB and contains six categories; only `data/raw/data/Histopathology/` (256×256 RGB PNGs) is used. On first use the images are resized to 64×64 and cached in `data/cache/`.

## Usage

```bash
export LD_LIBRARY_PATH=$HOME/miniconda3/lib

# 1. Train (default 40k steps, about 3.5 h on the GPU above). Rerunning the same command resumes from runs/ddpm64/ckpt.pt.
python3 train.py --out runs/ddpm64

# 2. Generate 5000 images with the EMA weights (DDIM, 100 steps; --sampler ddpm for the full 1000-step chain)
python3 sample.py --run runs/ddpm64 --n 5000

# 3. Inception Score and FID against the real images, at n=5000 and n=2500, and the real-vs-real floor
python3 evaluate.py --fake runs/ddpm64/gen_ddim100
python3 evaluate.py --fake runs/ddpm64/gen_ddim100 --n 2500 --out runs/ddpm64/gen_ddim100/metrics_n2500.json
python3 evaluate.py --real-halves

# 4. Training loss curve
python3 plot_loss.py --run runs/ddpm64

# Memorization (nearest neighbors) and near-blank tile analysis, plus report figures
python3 analyze.py --run runs/ddpm64

# Report (2 pages, NeurIPS style)
cd report && pdflatex report.tex && pdflatex report.tex
```

All hyperparameters are flags; `python3 train.py --help` lists them.

### Outputs

| Path | Contents |
|---|---|
| `runs/ddpm64/config.json` | All hyperparameters, parameter count, dataset size |
| `runs/ddpm64/loss.csv`, `loss.pdf/.png` | Training loss (mean per 100 steps) and its plot |
| `runs/ddpm64/samples/step_*.png` | 8×8 EMA sample grids during training (fixed noise) |
| `runs/ddpm64/gen_ddim100/grid.png` | 64 generated images |
| `runs/ddpm64/gen_ddim100/sampling.json` | Sampling settings and timing (GPU seconds, ms per image) |
| `runs/ddpm64/gen_ddim100/metrics.json`, `metrics_n2500.json` | IS and FID at n=5000 and n=2500 |
| `runs/real_halves_64/metrics.json` | FID floor: two disjoint halves of the real set (n=2500) |
| `runs/ddpm64/analysis.json` | Nearest-neighbor distances (generated→real vs real→real), near-duplicate and near-blank tile counts |
| `runs/ddpm64/nearest_neighbors*.png` | Generated vs nearest real image: first 8 samples, and the 8 closest textured samples |
| `report/report.pdf` | The report |

### About the metrics

`evaluate.py` follows the ignite tutorial: PIL bilinear resize to 299×299, `FID(device=...)` and `InceptionScore(output_transform=lambda x: x[0])` attached to an ignite `Engine` that yields `(fake, real)` batches. It differs from the tutorial in two ways:

- The tutorial passes [-1, 1] tensors to `ToPILImage`, which expects [0, 1] and corrupts negative values. Here images are passed in the correct [0, 1] range.
- Ignite's default FID (`fid`) is computed on Inception's 1000-way softmax output, so its values are very small and not comparable to published FIDs. The standard FID on 2048-d pool3 features is also reported as `fid_pool3`.

`is_real` is the Inception Score of real images under the same pipeline. Use it as the reference point: histopathology patches do not resemble ImageNet classes, so IS is low even for real data.

## Code

| File | Contents |
|---|---|
| `diffusion.py` | Noise schedules (linear, cosine), epsilon-prediction loss, DDPM and DDIM samplers |
| `unet.py` | Noise-prediction U-Net with timestep embeddings and self-attention |
| `data.py` | Image loading, caching and flip/rotation augmentation |
| `train.py` | Training loop with bf16 autocast, LR warmup, gradient clipping, EMA and checkpoint resume |
| `sample.py`, `evaluate.py`, `plot_loss.py` | Generation, IS/FID, loss plot |
| `analyze.py` | Nearest-neighbor memorization check (over all 8 flips/rotations) and near-blank tile statistics |
