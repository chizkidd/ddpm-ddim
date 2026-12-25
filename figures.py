"""Figures that need no trained model: the noise schedule and forward noising of real CIFAR-10 images.
Run: python figures.py --data-root data   (needs matplotlib)"""
import argparse, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torchvision
from process import GaussianDiffusion

ap = argparse.ArgumentParser()
ap.add_argument("--data-root", default="data")
ap.add_argument("--out", default="figures")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.manual_seed(0)
d = GaussianDiffusion()
ds = torchvision.datasets.CIFAR10(a.data_root, train=True, download=True)
x0 = torch.stack([torchvision.transforms.functional.to_tensor(ds[i][0]) for i in range(6)]) * 2 - 1

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(d.sqrt_abar, label=r"signal $\sqrt{\bar\alpha_t}$")
ax.plot(d.sqrt_one_minus_abar, label=r"noise $\sqrt{1-\bar\alpha_t}$")
ax.set_xlabel("timestep t")
ax.set_title("DDPM linear schedule")
ax.legend()
fig.tight_layout()
fig.savefig(f"{a.out}/noise_schedule.png", dpi=150)

steps = [0, 50, 150, 300, 500, 700, 999]
noise = torch.randn_like(x0)
cols = [d.q_sample(x0, torch.full((len(x0),), t), noise) for t in steps]
fig, axes = plt.subplots(len(x0), len(steps), figsize=(len(steps), len(x0) + 0.4))
for i in range(len(x0)):
    for j, t in enumerate(steps):
        axes[i, j].imshow(((cols[j][i].clamp(-1, 1) + 1) / 2).permute(1, 2, 0), interpolation="nearest")
        axes[i, j].axis("off")
        if i == 0:
            axes[i, j].set_title(f"t={t}", fontsize=9)
fig.suptitle("Forward process q(x_t | x_0)", fontsize=10)
fig.tight_layout()
fig.savefig(f"{a.out}/forward_process.png", dpi=150)
