"""Gaussian diffusion (DDPM, Ho et al. 2020) with epsilon prediction.

Forward:  q(x_t | x_0) = N(sqrt(abar_t) x_0, (1 - abar_t) I)
Loss:     || eps - eps_theta(x_t, t) ||^2, t ~ U{0..T-1}
Sampling: ancestral DDPM (T steps) or deterministic/stochastic DDIM (Song et al. 2021) on a
          subsequence of timesteps.
Timesteps are 0-indexed: t = 0 is the first noising step, t = T-1 is (almost) pure noise.
"""

import math

import torch
import torch.nn.functional as F


def make_betas(schedule, T):
    if schedule == "linear":
        scale = 1000 / T
        return torch.linspace(scale * 1e-4, scale * 0.02, T, dtype=torch.float64)
    if schedule == "cosine":  # Nichol & Dhariwal 2021
        s = 0.008
        steps = torch.arange(T + 1, dtype=torch.float64) / T
        f = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
        abar = f / f[0]
        return (1 - abar[1:] / abar[:-1]).clamp(max=0.999)
    raise ValueError(f"unknown schedule {schedule}")


class GaussianDiffusion:
    def __init__(self, T=1000, schedule="linear", device="cpu"):
        self.T = T
        betas = make_betas(schedule, T)
        alphas = 1 - betas
        abar = torch.cumprod(alphas, 0)
        abar_prev = torch.cat([torch.ones(1, dtype=torch.float64), abar[:-1]])
        post_var = betas * (1 - abar_prev) / (1 - abar)
        buffers = {
            "betas": betas,
            "abar": abar,
            "sqrt_abar": abar.sqrt(),
            "sqrt_1m_abar": (1 - abar).sqrt(),
            "sqrt_recip_abar": (1 / abar).sqrt(),
            "sqrt_recipm1_abar": (1 / abar - 1).sqrt(),
            # posterior q(x_{t-1} | x_t, x_0) mean coefficients and (log-clipped) variance
            "post_coef_x0": betas * abar_prev.sqrt() / (1 - abar),
            "post_coef_xt": (1 - abar_prev) * alphas.sqrt() / (1 - abar),
            "post_logvar": torch.log(torch.cat([post_var[1:2], post_var[1:]])),
        }
        for k, v in buffers.items():
            setattr(self, k, v.to(device=device, dtype=torch.float32))

    @staticmethod
    def _at(a, t):
        return a[t][:, None, None, None]

    def q_sample(self, x0, t, noise):
        return self._at(self.sqrt_abar, t) * x0 + self._at(self.sqrt_1m_abar, t) * noise

    def loss(self, model, x0):
        t = torch.randint(0, self.T, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        pred = model(self.q_sample(x0, t, noise), t)
        return F.mse_loss(pred.float(), noise)

    def _pred_x0(self, xt, t, eps):
        x0 = self._at(self.sqrt_recip_abar, t) * xt - self._at(self.sqrt_recipm1_abar, t) * eps
        return x0.clamp(-1, 1)

    @torch.no_grad()
    def ddpm_sample(self, model, shape, device, progress=False):
        x = torch.randn(shape, device=device)
        steps = range(self.T - 1, -1, -1)
        if progress:
            from tqdm import tqdm
            steps = tqdm(steps, desc="ddpm", leave=False)
        for i in steps:
            t = torch.full((shape[0],), i, device=device, dtype=torch.long)
            eps = model(x, t).float()
            x0 = self._pred_x0(x, t, eps)
            mean = self._at(self.post_coef_x0, t) * x0 + self._at(self.post_coef_xt, t) * x
            if i > 0:
                x = mean + (0.5 * self._at(self.post_logvar, t)).exp() * torch.randn_like(x)
            else:
                x = mean
        return x

    @torch.no_grad()
    def ddim_sample(self, model, shape, device, steps=100, eta=0.0, progress=False):
        ts = torch.linspace(0, self.T - 1, steps, device=device).round().long().flip(0)
        x = torch.randn(shape, device=device)
        pairs = list(zip(ts.tolist(), ts[1:].tolist() + [-1]))
        if progress:
            from tqdm import tqdm
            pairs = tqdm(pairs, desc="ddim", leave=False)
        for i, j in pairs:
            t = torch.full((shape[0],), i, device=device, dtype=torch.long)
            eps = model(x, t).float()
            x0 = self._pred_x0(x, t, eps)
            ab = self.abar[i]
            eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()  # consistent with the clipped x0
            ab_prev = self.abar[j] if j >= 0 else torch.ones((), device=device)
            sigma = eta * ((1 - ab_prev) / (1 - ab) * (1 - ab / ab_prev)).sqrt()
            x = ab_prev.sqrt() * x0 + (1 - ab_prev - sigma**2).clamp(min=0).sqrt() * eps
            if j >= 0 and eta > 0:
                x = x + sigma * torch.randn_like(x)
        return x

    def sample(self, model, shape, device, sampler="ddim", steps=100, eta=0.0, progress=False):
        if sampler == "ddpm":
            return self.ddpm_sample(model, shape, device, progress)
        return self.ddim_sample(model, shape, device, steps, eta, progress)
