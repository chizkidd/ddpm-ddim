"""Sampling / inference: ancestral DDPM sampling and DDIM.

* ``ddpm_sample``  Algorithm 2 of Ho et al. (2020). ``variance='large'`` uses
  sigma_t^2 = beta_t (what the official CIFAR-10 FID 3.17 model uses),
  ``'small'`` uses the posterior variance beta_tilde_t. Like the official code,
  the intermediate x_0 prediction is clipped to [-1, 1].
* ``ddim_sample``  Eq. (12) of Song et al. (2021) on a sub-sequence of timesteps.
  ``eta = 0`` is the deterministic DDIM, ``eta = 1`` recovers DDPM-like
  stochasticity. Uses ``abar_{-1} = 1`` so the last step lands exactly on x_0.
"""

import numpy as np
import torch

from process import _extract


def guided_eps(model, x, t, y=None, guidance=0.0, null_label=None):
    """Noise prediction, optionally class-conditional with classifier-free guidance.

    ``eps~ = (1 + w) eps(x, c) - w eps(x)`` (Ho and Salimans, Eq. 6): ``w = 0`` is the plain
    conditional model, larger ``w`` trades diversity for per-class fidelity. Both branches run
    in one batched forward pass.
    """
    if y is None:
        return model(x, t)
    if guidance == 0.0:
        return model(x, t, y)
    both = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, torch.full_like(y, null_label)]))
    cond, uncond = both.chunk(2)
    return (1.0 + guidance) * cond - guidance * uncond


def ddim_timesteps(n_steps, T=1000, discr="uniform"):
    """Sub-sequence tau of [0, T), strictly increasing with unique entries.

    ``uniform`` is floor(i * T / S) (float division, so non-divisor step counts neither
    stop early nor collapse); ``quad`` squares a uniform grid in [0, sqrt(0.8 T)] as in
    DDIM. Both include tau = 0 and stay below T; S must satisfy 1 <= S <= T.
    """
    if not isinstance(n_steps, (int, np.integer)) or not 1 <= n_steps <= T:
        raise ValueError(f"n_steps must be an integer in [1, {T}], got {n_steps!r}")
    if discr == "uniform":
        grid = np.arange(n_steps) * (T / n_steps)
    elif discr == "quad":
        grid = np.linspace(0, np.sqrt(T * 0.8), n_steps) ** 2
    else:
        raise ValueError(f"unknown discretization {discr!r}")
    seq = np.maximum.accumulate(np.floor(grid).astype(np.int64))
    for i in range(1, n_steps):
        if seq[i] <= seq[i - 1]:
            seq[i] = seq[i - 1] + 1
    assert seq[0] == 0 and seq[-1] < T and (seq[1:] > seq[:-1]).all()
    return seq


@torch.no_grad()
def ddpm_sample(model, diffusion, shape, device, variance="large", clip=True, x_T=None,
                y=None, guidance=0.0, null_label=None):
    was_training = model.training
    model.eval()
    x = torch.randn(shape, device=device) if x_T is None else x_T
    for i in reversed(range(diffusion.T)):
        t = torch.full((shape[0],), i, device=device, dtype=torch.long)
        eps = guided_eps(model, x, t, y, guidance, null_label)
        x0 = diffusion.predict_x0(x, t, eps)
        if clip:
            x0 = x0.clamp(-1, 1)
        mean = diffusion.q_posterior_mean(x0, x, t)
        if i == 0:
            x = mean
            break
        if variance == "large":
            sigma = _extract(diffusion.betas, t, shape).sqrt()
        else:
            sigma = _extract(diffusion.posterior_variance, t, shape).sqrt()
        x = mean + sigma * torch.randn_like(x)
    if was_training:
        model.train()
    return x.clamp(-1, 1)


@torch.no_grad()
def ddim_sample(model, diffusion, shape, device, steps=50, eta=0.0, discr="uniform",
                clip=False, x_T=None, y=None, guidance=0.0, null_label=None):
    was_training = model.training
    model.eval()
    x = torch.randn(shape, device=device) if x_T is None else x_T
    taus = ddim_timesteps(steps, diffusion.T, discr)
    for k in reversed(range(len(taus))):
        i = int(taus[k])
        t = torch.full((shape[0],), i, device=device, dtype=torch.long)
        abar = diffusion.abar[i].to(device)
        abar_prev = diffusion.abar[int(taus[k - 1])].to(device) if k > 0 else torch.ones((), device=device)
        eps = guided_eps(model, x, t, y, guidance, null_label)
        x0 = (x - (1 - abar).sqrt() * eps) / abar.sqrt()
        if clip:
            x0 = x0.clamp(-1, 1)
            eps = (x - abar.sqrt() * x0) / (1 - abar).sqrt()
        sigma = eta * ((1 - abar_prev) / (1 - abar)).sqrt() * (1 - abar / abar_prev).sqrt()
        x = abar_prev.sqrt() * x0 + (1 - abar_prev - sigma ** 2).clamp(min=0).sqrt() * eps
        if eta > 0 and k > 0:
            x = x + sigma * torch.randn_like(x)
    if was_training:
        model.train()
    return x.clamp(-1, 1)
