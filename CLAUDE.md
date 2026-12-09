# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Assignment (from Homework_3.pdf)

Implement a denoising diffusion model, train it on the **Histopathology** collection (5179 files) of https://www.kaggle.com/datasets/rushilprajapati/data-final, generate images, and write a **2-page NeurIPS-format report** for Gradescope. The report should cover hyperparameters, training loss curves, **Inception Score and FID computed with the PyTorch-Ignite approach** (https://pytorch-ignite.ai/blog/gan-evaluation-with-fid-and-is/), and example images. Only the report is graded. Original due date: 11:59 pm Dec 4.

## Environment

- Every Python command needs `export LD_LIBRARY_PATH=/home/rohan/miniconda3/lib` first. Without it, numpy/torch fail to import (`GLIBCXX_3.4.29 not found`): Ubuntu 20.04's system libstdc++ is older than the one the conda packages were built against.
- The base conda env (Python 3.13, torch 2.11+cu130, pytorch-ignite 0.5.5) already has everything needed; there is no requirements file.
- The GPU is an RTX 5070 Laptop with 8 GB under WSL2. If VRAM runs out, the driver **silently spills to system RAM and training becomes ~100x slower** instead of raising OOM. `train.py` caps the allocator at 90% so this surfaces as an OOM. Memory is dominated by activations at the top (64x64) U-Net level, so `--ch` and `--batch-size` drive it. Measured with bf16: ch=64, mult 1,2,4,4, batch 64 → 6.0 GiB, 0.31 s/step; ch=128 needs batch ≤ 32.

## Data

`data/raw/data/` holds the full Kaggle download (six categories); only `Histopathology/` is used (5179 RGB PNGs, all 256x256). `data.load_images` resizes and center-crops once and caches a uint8 tensor in `data/cache/Histopathology_<size>.pt`. Delete the cache after changing the preprocessing.

## Commands

```bash
export LD_LIBRARY_PATH=/home/rohan/miniconda3/lib
python3 train.py --out runs/ddpm64                    # ~3.5 h for the default 40k steps; rerun the same command to resume from ckpt.pt
python3 sample.py --run runs/ddpm64 --n 5000          # DDIM-100 by default; --sampler ddpm for the full 1000-step chain
python3 evaluate.py --fake runs/ddpm64/gen_ddim100    # writes metrics.json into that folder
python3 plot_loss.py --run runs/ddpm64                # loss.pdf / loss.png for the report
python3 evaluate.py --real-halves                     # real-vs-real FID floor (n=2500); compare with generated FID at --n 2500
python3 analyze.py --run runs/ddpm64                  # NN memorization check, blank-tile stats, report figures -> analysis.json
cd report && pdflatex report.tex && pdflatex report.tex
```

The report must stay at 2 pages including references. PDF tools (pdftoppm, pdftotext, pdfinfo) are not installed; render pages with PyMuPDF (`import pymupdf`) and check the page count in `report.log`.

Quick end-to-end check (~3 min): `python3 train.py --out <scratch>/smoke --steps 300 --sample-every 300`, then `sample.py --n 200 --steps 20` and `evaluate.py --n 200` on it. There is no test suite.

## Architecture

- `diffusion.py`: `GaussianDiffusion` holds the schedule buffers and provides epsilon-prediction loss, an ancestral DDPM sampler and a DDIM sampler. Timesteps are 0-indexed and x0 is clipped to [-1, 1] during sampling. Both samplers recover x0 exactly when given an oracle noise predictor; that is a good regression check after touching the math.
- `unet.py`: DDPM-style U-Net. Each level has `num_res_blocks` ResBlocks; the up path has `num_res_blocks + 1`, each consuming one skip tensor. Self-attention runs at the resolutions in `attn_res` and in the middle block.
- `train.py`: keeps the whole uint8 dataset on the GPU and samples batches directly, without a DataLoader. Augmentation is random flips and 90° rotations (`data.random_dihedral`). bf16 autocast, linear LR warmup, grad clipping, EMA weights. Writes `config.json`, `loss.csv`, preview grids in `samples/` and `ckpt.pt` (model, EMA, optimizer, step, config). `build_model(cfg)` rebuilds the network from a checkpoint's config; `sample.py` relies on it.
- `evaluate.py`: follows the ignite blog (PIL bilinear resize to 299, `FID(device=...)`, `InceptionScore(output_transform=lambda x: x[0])`, an `Engine` yielding `(fake, real)` pairs) but feeds correct [0, 1] inputs; the blog's [-1, 1] → `ToPILImage` path corrupts negative values. Ignite's default `fid` uses the 1000-d softmax output, so its values are tiny and not comparable to published FIDs. `fid_pool3` is the standard 2048-d FID; report both and say which is which. `is_real` is the IS of real images, for reference. FID requires equal real/fake counts per batch, so n is truncated to a multiple of `--batch-size`.
- `analyze.py`: nearest-neighbor search covers all 8 flips/rotations of each real image, since training used them. Near-blank tiles sit close to each other in L2 regardless of how they were made, so memorization claims use textured samples only (pixel std ≥ 20). Findings so far: no copies; the excess of close samples comes from over-smoothed tiles; generated images have ~2.5× the real rate of near-uniform tiles; all 38 real near-duplicates are blank background tiles.
- Running processes: `pgrep -f <pattern>` matches the invoking shell's own command line here, so use a PID with `kill -0` to check liveness.
