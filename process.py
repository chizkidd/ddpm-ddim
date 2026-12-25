"""Forward process (domain-specific): the discrete Gaussian diffusion of DDPM.

``q(x_t | x_0) = N(sqrt(abar_t) x_0, (1 - abar_t) I)`` with the linear schedule
``beta_t in [1e-4, 0.02]``, ``T = 1000`` (Ho et al., 2020, Section 4). Everything
the sampler needs (posterior q(x_{t-1} | x_t, x_0), x_0 reconstruction from an
epsilon prediction) lives here, so DDPM and DDIM share a single set of buffers.
"""

import numpy as np
import torch


def _extract(arr, t, shape):
    """Gather ``arr[t]`` and reshape to broadcast over an image batch."""
    out = arr.to(t.device)[t].float()
    return out.view(-1, *([1] * (len(shape) - 1)))


class GaussianDiffusion:
    def __init__(self, beta_start=1e-4, beta_end=0.02, n_timesteps=1000):
        self.T = n_timesteps
        betas = np.linspace(beta_start, beta_end, n_timesteps, dtype=np.float64)
        alphas = 1.0 - betas
        abar = np.cumprod(alphas)
        abar_prev = np.append(1.0, abar[:-1])
        f = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
        self.betas, self.alphas, self.abar, self.abar_prev = f(betas), f(alphas), f(abar), f(abar_prev)
        self.sqrt_abar, self.sqrt_one_minus_abar = f(np.sqrt(abar)), f(np.sqrt(1 - abar))
        self.sqrt_recip_abar, self.sqrt_recipm1_abar = f(np.sqrt(1 / abar)), f(np.sqrt(1 / abar - 1))
        # posterior q(x_{t-1} | x_t, x_0): mean = c0 * x0 + ct * x_t, variance beta_tilde
        self.posterior_variance = f(betas * (1 - abar_prev) / (1 - abar))
        self.posterior_c0 = f(betas * np.sqrt(abar_prev) / (1 - abar))
        self.posterior_ct = f((1 - abar_prev) * np.sqrt(alphas) / (1 - abar))

    def q_sample(self, x0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        return (_extract(self.sqrt_abar, t, x0.shape) * x0
                + _extract(self.sqrt_one_minus_abar, t, x0.shape) * noise)

    def loss(self, model, x0, t=None, noise=None, y=None, p_uncond=0.0, null_label=None):
        """L_simple: ``|| eps - eps_theta(x_t, t) ||^2`` averaged over pixels.

        With labels ``y`` (classifier-free guidance) each label is replaced by the null
        label with probability ``p_uncond``, so one network learns both eps(x, c) and eps(x).
        """
        if t is None:
            t = torch.randint(0, self.T, (x0.shape[0],), device=x0.device)
        if noise is None:
            noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise)
        if y is None:
            pred = model(xt, t)
        else:
            drop = torch.rand(y.shape[0], device=y.device) < p_uncond
            pred = model(xt, t, torch.where(drop, torch.full_like(y, null_label), y))
        return ((pred.float() - noise) ** 2).mean()

    def predict_x0(self, x_t, t, eps):
        return (_extract(self.sqrt_recip_abar, t, x_t.shape) * x_t
                - _extract(self.sqrt_recipm1_abar, t, x_t.shape) * eps)

    def q_posterior_mean(self, x0, x_t, t):
        return (_extract(self.posterior_c0, t, x_t.shape) * x0
                + _extract(self.posterior_ct, t, x_t.shape) * x_t)
