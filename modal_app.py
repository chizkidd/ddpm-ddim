"""Modal execution layer for ddpm-ddim: a thin wrapper around ``train.py``.

The training logic lives entirely in train.py; this app only packages the local source
into a pinned image, mounts a persistent Volume at /vol, and exposes modes:

    modal run modal_app.py::preflight                 # no GPU: imports, versions, volume
    modal run modal_app.py::smoke         # tiny bounded train + commit/reload check
    modal run modal_app.py::bench       # train.py --bench N, measured cost
    modal run modal_app.py::train --epochs 200 --time-budget-hours 5
    modal run modal_app.py::evaluate --checkpoint /vol/runs/ddpm/ckpt.pt
    modal run modal_app.py::compare
    modal run modal_app.py::flat_loss

GPU selection: set MODAL_GPU (default L4) in the shell that runs `modal run`.
No paid job is started by importing this file. Checkpoints are made durable with an
explicit volume.commit() at checkpoint boundaries (the trainer exits cleanly at its
time budget); readers in a separate container call volume.reload() first.
"""

import os
import subprocess
import sys
import time

import modal

VOL_MOUNT = "/vol"
VOL_NAME = "ddpm-ddim"
GPU = os.environ.get("MODAL_GPU", "L4")  # e.g. MODAL_GPU=A100 modal run ...


def _git_sha():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


app = modal.App("ddpm-ddim")
volume = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.6.0", "torchvision==0.21.0",
                 index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("numpy", "scipy", "torch-fidelity==0.4.0", "matplotlib", "pillow", "tqdm")
    .env({"GIT_SHA": _git_sha()})
    .add_local_python_source("train", "model", "process", "sampler", "utils", "flat_loss")
)

CACHE_ENV = {
    "TORCH_HOME": f"{VOL_MOUNT}/cache/torch",
    "HF_HOME": f"{VOL_MOUNT}/cache/hf",
}


def _run(cmd, timeout_s, commit_every=300):
    """Run ``cmd``; commit the Volume every ``commit_every`` s so checkpoints survive preemption.
    Raises RuntimeError (with the exit code) when the command fails or times out."""
    print("+ " + " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd)
    start = time.time()
    try:
        while True:
            try:
                rc = p.wait(timeout=commit_every)
                break
            except subprocess.TimeoutExpired:
                if time.time() - start > timeout_s:
                    p.kill()
                    raise RuntimeError(f"command timed out after {timeout_s}s: {' '.join(cmd)}")
                try:
                    volume.commit()
                except Exception as e:  # keep training; the final commit still runs
                    print(f"[warn] periodic volume.commit failed: {e}", flush=True)
    except BaseException:
        if p.poll() is None:
            p.kill()
        raise
    if rc != 0:
        raise RuntimeError(f"command failed ({rc}): {' '.join(cmd)}")


@app.function(image=image, volumes={VOL_MOUNT: volume}, timeout=3600)
def preflight():
    import torch
    import torch_fidelity
    print(f"python={sys.version.split()[0]} torch={torch.__version__} "
          f"cuda_available={torch.cuda.is_available()} cuda={torch.version.cuda} "
          f"torch_fidelity={torch_fidelity.__version__}")
    if torch.cuda.is_available():
        print(f"gpu={torch.cuda.get_device_name(0)}")
    volume.reload()
    print(f"volume {VOL_NAME!r} mounted at {VOL_MOUNT}:", os.path.isdir(VOL_MOUNT))
    return {"torch": str(torch.__version__), "cuda": torch.cuda.is_available()}


def _column(csv_path, name):
    import csv
    with open(csv_path) as f:
        return [int(r[name]) for r in csv.DictReader(f)]


@app.function(image=image, volumes={VOL_MOUNT: volume}, gpu=GPU, timeout=5400, secrets=[])
def smoke(epochs: int = 1):
    """Tiny bounded training run; checkpoint must survive commit + reload."""
    # Run twice in a fresh folder: the second call must resume on the GPU, not start over.
    run_dir = f"{VOL_MOUNT}/smoke/{int(time.time())}"
    for n in (epochs, epochs + 1):
        _run([sys.executable, "train.py", "--dataset", "fake", "--epochs", str(n),
              "--ch", "32", "--num_res_blocks", "1", "--max_train_batches", "5",
              "--sample_every", "1", "--eval_every", "0", "--num_samples", "16",
              "--checkpoint", f"{run_dir}/ckpt.pt", "--sample_dir", f"{run_dir}/samples",
              "--log_csv", f"{run_dir}/metrics.csv"], 3600)
        volume.commit()  # durable before the next run reads it
        volume.reload()
    assert os.path.exists(f"{run_dir}/ckpt.pt"), "checkpoint missing after commit+reload"
    seen = _column(f"{run_dir}/metrics.csv", "epoch")
    assert seen == list(range(1, epochs + 2)), f"resume did not continue: epochs logged {seen}"
    print("smoke OK: checkpoint committed, reloaded and resumed")
    return {"checkpoint": f"{run_dir}/ckpt.pt"}


@app.function(image=image, volumes={VOL_MOUNT: volume}, gpu=GPU, timeout=5400)
def bench(steps: int = 30):
    _run([sys.executable, "train.py", "--bench", str(steps)], 3600)
    volume.commit()
    return {"bench_steps": steps}


@app.function(image=image, volumes={VOL_MOUNT: volume}, gpu=GPU, timeout=86400, env=CACHE_ENV)
def train(epochs: int = 200, time_budget_hours: float = 5.0, cfg: bool = False,
          dataset: str = "cifar10", save_every: int = 5):
    run_dir = f"{VOL_MOUNT}/runs/ddpm"
    cmd = [sys.executable, "train.py", "--epochs", str(epochs),
           "--time_budget_hours", str(time_budget_hours), "--dataset", dataset, "--save_every", str(save_every),
           "--data_root", f"{VOL_MOUNT}/data",
           "--checkpoint", f"{run_dir}/ckpt.pt", "--sample_dir", f"{run_dir}/samples",
           "--log_csv", f"{run_dir}/metrics.csv"]
    if cfg:
        cmd.append("--cfg")
    _run(cmd, timeout_s=int(time_budget_hours * 3600) + 1800)
    volume.commit()
    volume.reload()
    assert os.path.exists(f"{run_dir}/ckpt.pt")
    return {"checkpoint": f"{run_dir}/ckpt.pt", "metrics": f"{run_dir}/metrics.csv"}


@app.function(image=image, volumes={VOL_MOUNT: volume}, gpu=GPU, timeout=43200, env=CACHE_ENV)
def evaluate(checkpoint: str = f"{VOL_MOUNT}/runs/ddpm/ckpt.pt", sample_steps: str = "50", ddpm: bool = False,
             fid_num_samples: int = 5000, tag: str = "eval"):
    """FID/IS with DDIM at each of ``sample_steps`` (comma separated; empty for none), plus 1000-step DDPM.
    Each ``tag`` writes its own folder, so jobs running side by side do not overwrite each other."""
    volume.reload()
    out = f"{os.path.dirname(checkpoint)}/{tag}"
    cmd = [sys.executable, "train.py", "--mode", "eval", "--checkpoint", checkpoint,
           "--eval_ddim_steps", sample_steps, "--fid_num_samples", str(fid_num_samples),
           "--data_root", f"{VOL_MOUNT}/data", "--sample_dir", f"{out}/samples", "--log_csv", f"{out}/metrics.csv"]
    if ddpm:
        cmd.append("--eval_ddpm")
    _run(cmd, 39600)
    volume.commit()
    return {"eval_results": f"{out}/eval_results.csv"}


@app.function(image=image, volumes={VOL_MOUNT: volume}, gpu=GPU, timeout=3600, env=CACHE_ENV)
def compare(checkpoint: str = f"{VOL_MOUNT}/runs/ddpm/ckpt.pt", steps: str = "10,20,50,100"):
    """The same starting noise through DDIM at several step counts and 1000-step DDPM."""
    volume.reload()
    out = f"{os.path.dirname(checkpoint)}/samples"
    _run([sys.executable, "train.py", "--mode", "compare", "--checkpoint", checkpoint,
          "--compare_steps", steps, "--sample_dir", out], 3000)
    volume.commit()
    return {"grid": f"{out}/compare_samplers.png"}


@app.function(image=image, volumes={VOL_MOUNT: volume}, gpu=GPU, timeout=14400, env=CACHE_ENV)
def flat_loss(final: str = f"{VOL_MOUNT}/runs/ddpm/ckpt.pt"):
    """Retrain to epochs 5 and 20, keep both checkpoints, then run flat_loss.py on them and on ``final``."""
    import shutil
    volume.reload()
    run_dir = f"{VOL_MOUNT}/runs/flat"
    for epochs in (5, 20):
        kept = f"{run_dir}/ckpt_e{epochs}.pt"
        if not os.path.exists(kept):  # a restarted container carries on from what is already there
            _run([sys.executable, "train.py", "--epochs", str(epochs), "--sample_every", "0", "--save_every", "1",
                  "--data_root", f"{VOL_MOUNT}/data", "--checkpoint", f"{run_dir}/ckpt.pt",
                  "--sample_dir", f"{run_dir}/samples", "--log_csv", f"{run_dir}/metrics.csv"], 7200)
            shutil.copy(f"{run_dir}/ckpt.pt", kept)
            volume.commit()
    _run([sys.executable, "flat_loss.py", "--out", run_dir, "--data_root", f"{VOL_MOUNT}/data",
          f"{run_dir}/ckpt_e5.pt", f"{run_dir}/ckpt_e20.pt", final], 3600)
    volume.commit()
    return {"results": f"{run_dir}/flat_loss.csv"}
