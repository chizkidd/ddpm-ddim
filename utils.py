"""Helpers: seeding, data, EMA, metrics, logging, plotting.

Heavy metrics (FID/IS) degrade gracefully: if torch-fidelity or its weights are
unavailable they warn and return nothing instead of crashing the run.
"""

import csv
import os
import random
import warnings

import numpy as np
import torch
import torchvision
from torchvision import datasets, transforms

CSV_FIELDS = ["epoch", "step", "loss", "fid", "is", "seconds"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_rng_state():
    """Python, NumPy, torch CPU and CUDA RNG state, for exact-resume checkpoints."""
    return {"py": random.getstate(), "np": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng_state(state):
    if not state:
        return
    random.setstate(state["py"])
    np.random.set_state(state["np"])
    torch.set_rng_state(state["torch"].cpu())
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def bf16_native():
    """True only for GPUs with native bf16 (Ampere and newer). Recent PyTorch reports True on a T4
    through emulation, which is slow and memory hungry, so ask without emulation."""
    if not torch.cuda.is_available():
        return False
    try:
        return torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:  # older PyTorch: fall back to the compute capability
        return torch.cuda.get_device_capability()[0] >= 8


def resolve_amp(args, device):
    """--amp bf16 on a GPU without native bf16 would be emulated (slow); fall back to fp32 with a warning."""
    if args.amp == "bf16" and device.type == "cuda" and not bf16_native():
        print("[warn] this GPU has no native bf16; running in fp32 instead.")
        args.amp = "none"
    return args.amp


def enable_fast_matmul():
    """TF32 matmuls/convs: ~free speedup on Ampere GPUs (A10G/A100)."""
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def get_data_root(override=None):
    if override:
        root = override
    elif os.path.isdir("/kaggle"):
        root = "/kaggle/working/data"
    elif os.path.isdir("/content"):
        root = "/content/data"
    else:
        root = "./data"
    os.makedirs(root, exist_ok=True)
    return root


def get_dataset(name, root):
    """CIFAR-10 / CIFAR-100 in [-1, 1] with random horizontal flips (as in the paper), or ``fake`` noise."""
    tf = transforms.Compose([transforms.RandomHorizontalFlip(), transforms.ToTensor(),
                             transforms.Normalize((0.5,) * 3, (0.5,) * 3)])
    if name == "cifar10":
        return datasets.CIFAR10(root, train=True, download=True, transform=tf)
    if name == "cifar100":
        return datasets.CIFAR100(root, train=True, download=True, transform=tf)
    if name == "fake":  # offline smoke-testing: random images, no download
        return datasets.FakeData(size=2048, image_size=(3, 32, 32), num_classes=10, transform=tf)
    raise ValueError(f"Unknown dataset: {name!r}")


def fid_reference_name(dataset):
    """Registered torch-fidelity==0.4.0 input for the real reference set of ``dataset``."""
    refs = {"cifar10": "cifar10-train", "cifar100": "cifar100-train"}
    if dataset not in refs:
        raise ValueError(f"no registered FID reference set for dataset {dataset!r}; use one of {sorted(refs)}")
    return refs[dataset]


def get_dataloader(args):
    dataset = get_dataset(args.dataset, get_data_root(args.data_root))
    return torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        drop_last=True, pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


class EMA:
    """Exponential moving average of weights with the usual ``(1+n)/(10+n)`` warmup."""

    def __init__(self, model, decay=0.9999):
        self.decay, self.num_updates = decay, 0
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        self.num_updates += 1
        d = min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))
        for k, v in model.state_dict().items():
            if torch.is_floating_point(v):
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1 - d)
            else:
                self.shadow[k].copy_(v)

    def copy_to(self, model):
        model.load_state_dict(self.shadow, strict=True)

    def state_dict(self):
        return {"shadow": self.shadow, "num_updates": self.num_updates}

    def load_state_dict(self, sd):
        self.shadow = {k: v.clone() for k, v in sd["shadow"].items()}
        self.num_updates = sd["num_updates"]


def git_sha():
    """Commit of the running code: git if available, else the GIT_SHA baked into the Modal image."""
    import subprocess

    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:  # no git binary (the Modal image): fall through to the env var
        sha = ""
    return sha or os.environ.get("GIT_SHA") or None


def run_tag(args):
    """Name of what this invocation does, so run records of different phases never collide."""
    if getattr(args, "bench", 0):
        return "bench"
    if getattr(args, "generate", False):
        return "generate"
    return str(getattr(args, "mode", None) or "train")


def write_run_metadata(args, out_dir, tag="run"):
    """Write config.<tag>.<utc>.json + environment.<tag>.<utc>.json (never overwrites an earlier run): git SHA, CLI args, dataset, seed,
    and library versions, so every artifact directory is self-describing."""
    import json
    import platform
    import subprocess

    os.makedirs(out_dir, exist_ok=True)
    stamp = __import__("datetime").datetime.now(__import__("datetime").timezone.utc).strftime("%Y%m%dT%H%M%S")
    sha = git_sha()
    cfg = {"git_sha": sha, "args": {k: v for k, v in vars(args).items()}}
    with open(os.path.join(out_dir, f"config.{tag}.{stamp}.json"), "w") as f:
        json.dump(cfg, f, indent=2, default=str)
    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
    }
    try:
        import torch_fidelity
        env["torch_fidelity"] = torch_fidelity.__version__
    except Exception:
        pass
    with open(os.path.join(out_dir, f"environment.{tag}.{stamp}.json"), "w") as f:
        json.dump(env, f, indent=2, default=str)


def atomic_save(obj, path):
    """Write-then-rename so a preempted container never leaves a corrupt checkpoint."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_image_grid(x, path, nrow=8):
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    torchvision.utils.save_image((x.clamp(-1, 1) + 1) / 2, path, nrow=nrow)


def append_csv(path, row, fields=CSV_FIELDS):
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    exists = os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in fields})


# --- Metrics --------------------------------------------------------------

class _UInt8Images(torch.utils.data.Dataset):
    """Wrap images in [-1, 1] as the uint8 CHW dataset torch-fidelity expects."""

    def __init__(self, images):
        self.data = ((images.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return self.data[i]


def compute_fid_is(fake, device, real_name=None, batch_size=500, want=("fid", "is")):
    """FID / Inception Score (standard TF-Inception weights) against the real reference set.

    ``real_name`` is a registered torch-fidelity input (e.g. ``cifar10-train`` / ``cifar100-train``);
    pass None when FID is not requested so no reference dataset is opened for IS-only evals.
    """
    try:
        from torch_fidelity import calculate_metrics

        m = calculate_metrics(
            input1=_UInt8Images(fake), input2=real_name, cuda=str(device).startswith("cuda"),
            isc="is" in want, fid="fid" in want and real_name is not None, batch_size=batch_size, verbose=False,
            input2_cache_name=real_name, samples_find_deep=False)
        return {"fid": m.get("frechet_inception_distance"), "is": m.get("inception_score_mean")}
    except Exception as e:  # missing torch-fidelity / weights / network
        warnings.warn(f"FID/IS unavailable, skipping: {e}")
        return {}


def evaluate(sample_fn, args, device):
    """Compute requested metrics, warning and continuing on any that fail."""
    known = [m for m in args.metrics if m in ("fid", "is")]
    for name in args.metrics:
        if name not in ("fid", "is"):
            warnings.warn(f"Unknown metric {name!r}, skipping")
    if not known:
        return {}
    fake = sample_fn(args.fid_num_samples)
    real = fid_reference_name(args.dataset) if "fid" in known else None
    out = compute_fid_is(fake, device, real_name=real, batch_size=args.fid_batch_size, want=known)
    return {k: v for k, v in out.items() if v is not None}


# --- Plotting ---------------------------------------------------------------

def plot_metrics(csv_path, out_png):
    """Loss (and FID/IS where logged) vs epoch. Skips quietly without matplotlib."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        warnings.warn("matplotlib not available; skipping plot.")
        return
    if not os.path.exists(csv_path):
        return
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.5))
    for ax, key in zip(axes, ("loss", "fid", "is")):
        pts = [(int(r["epoch"]), float(r[key])) for r in rows if r.get(key) not in (None, "")]
        if pts:
            ax.plot(*zip(*pts), marker=".")
        ax.set(title=key, xlabel="epoch")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
