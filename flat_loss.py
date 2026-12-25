"""Why does the training loss go flat while samples keep improving? For each checkpoint, measure the
noise-prediction error by timestep range, for the raw weights and the moving average, on CIFAR-10 test
images with the same noise every time, and draw a DDIM grid for both from the same starting noise.

    python flat_loss.py --out runs/flat --data_root data ckpt_e5.pt ckpt_e20.pt ckpt.pt
"""
import argparse
import csv
import os

import torch
import torchvision

import train
import utils

ap = argparse.ArgumentParser()
ap.add_argument("checkpoints", nargs="+")
ap.add_argument("--out", default="runs/flat")
ap.add_argument("--data_root", default="data")
ap.add_argument("--images", type=int, default=2000)
ap.add_argument("--buckets", type=int, default=10)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ds = torchvision.datasets.CIFAR10(a.data_root, train=False, download=True)
x = torch.stack([torchvision.transforms.functional.to_tensor(ds[i][0]) for i in range(a.images)]).to(device) * 2 - 1
rows = []
for path in a.checkpoints:
    ck = torch.load(path, map_location=device, weights_only=False)
    args = train.parse_args([])
    train._restore_ckpt_args(ck, args)
    args.device = str(device)
    diffusion = train._to_device(train.build_process(args), device)
    for weights in ("raw", "ema"):
        model = train.build_model(args).to(device)
        model.load_state_dict(ck["model"] if weights == "raw" else ck["ema"]["shadow"])
        model.eval()
        gen = torch.Generator().manual_seed(0)
        width = diffusion.T // a.buckets
        for b in range(a.buckets):
            t = torch.randint(b * width, (b + 1) * width, (a.images,), generator=gen).to(device)
            noise = torch.randn(x.shape, generator=gen).to(device)
            total = 0.0
            with torch.no_grad():
                for i in range(0, a.images, 500):
                    n = len(t[i:i + 500])
                    total += diffusion.loss(model, x[i:i + 500], t=t[i:i + 500], noise=noise[i:i + 500]).item() * n
            rows.append({"epoch": ck["epoch"], "weights": weights, "t_from": b * width, "t_to": (b + 1) * width,
                         "loss": round(total / a.images, 6)})
        x_T = torch.randn(64, 3, 32, 32, generator=torch.Generator().manual_seed(1)).to(device)
        utils.save_image_grid(train.ddim(model, diffusion, args, device, 64, x_T=x_T),
                              os.path.join(a.out, f"ddim_{weights}_epoch_{ck['epoch']}.png"))
        print(f"epoch {ck['epoch']} {weights}: mean loss {sum(r['loss'] for r in rows[-a.buckets:]) / a.buckets:.4f} "
              f"(EMA updates {ck['ema']['num_updates']})", flush=True)
with open(os.path.join(a.out, "flat_loss.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
