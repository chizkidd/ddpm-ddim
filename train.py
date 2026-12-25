"""Entry point: CLI, training loop, checkpointing, sampling, evaluation, and --test.

DDPM (Ho et al., 2020) trained on CIFAR-10, sampled with DDPM and DDIM
(Song et al., 2021) from the *same* model.

  * Testing   :  python train.py --test
  * Smoke     :  python train.py --dataset fake --epochs 1 --ch 32 --num_res_blocks 1
  * Benchmark :  python train.py --bench 30
  * Train     :  python train.py --epochs 200 --time_budget_hours 5
  * Evaluate  :  python train.py --mode eval --eval_ddim_steps 10,20,50,100 --eval_ddpm
  * Compare   :  python train.py --mode compare --compare_steps 10,20,50,100
  * Guidance  :  python train.py --cfg ...   then   --mode compare --guidance_scales 0,1,2,4
"""

import argparse
import copy
import os
import sys
import time
import warnings

import torch

import utils
from model import UNet
from process import GaussianDiffusion
from sampler import ddim_sample, ddim_timesteps, ddpm_sample, guided_eps


NUM_CLASSES = 10

# Checkpoint metadata keys that must match between a checkpoint and the current run:
# silently resuming or evaluating with a different architecture/schedule/dataset corrupts results.
MODEL_KEYS = ("dataset", "cfg", "ch", "ch_mult", "num_res_blocks", "attn_resolutions",
              "dropout", "beta_start", "beta_end", "n_timesteps")


def num_classes(args):
    """CIFAR-100 has 100 classes (null label 100); CIFAR-10 and fake have 10."""
    return 100 if args.dataset == "cifar100" else NUM_CLASSES


def int_tuple(s):
    return tuple(int(x) for x in str(s).split(",") if x != "")


def float_tuple(s):
    return tuple(float(x) for x in str(s).split(",") if x != "")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="DDPM + DDIM on CIFAR-10.")
    p.add_argument("--mode", default="train", choices=["train", "eval", "compare"])
    # Data / run
    p.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100", "fake"])
    p.add_argument("--data_root", default=None)
    p.add_argument("--batch_size", type=int, default=128, help="Paper: 128.")
    p.add_argument("--epochs", type=int, default=200, help="Paper: 800k steps (~2050 epochs); see README.")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--max_train_batches", type=int, default=0, help="0 = full epoch.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--amp", default="none", choices=["none", "bf16"], help="TF32 matmuls are always on for CUDA.")
    p.add_argument("--compile", action="store_true", help="torch.compile the training forward (faster on GPU, slow first step).")
    # Optimization (paper: Adam 2e-4, warmup 5000, clip 1, EMA 0.9999)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup_steps", type=int, default=5000)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--ema_decay", type=float, default=0.9999)
    # Model (paper: 35.7M params)
    p.add_argument("--ch", type=int, default=128)
    p.add_argument("--ch_mult", type=int_tuple, default=(1, 2, 2, 2))
    p.add_argument("--num_res_blocks", type=int, default=2)
    p.add_argument("--attn_resolutions", type=int_tuple, default=(16,))
    p.add_argument("--dropout", type=float, default=0.1)
    # Diffusion
    p.add_argument("--beta_start", type=float, default=1e-4)
    p.add_argument("--beta_end", type=float, default=0.02)
    p.add_argument("--n_timesteps", type=int, default=1000)
    # Classifier-free guidance (Ho and Salimans, 2022): class-conditional model + label dropout
    p.add_argument("--cfg", action="store_true", help="Train/sample a class-conditional model with label dropout.")
    p.add_argument("--p_uncond", type=float, default=0.1, help="Label-dropout probability (CFG paper: 0.1 to 0.2).")
    p.add_argument("--guidance", type=float, default=0.0, help="Guidance weight w: eps~ = (1+w) eps(c) - w eps(null).")
    p.add_argument("--guidance_scales", type=float_tuple, default=(0.0, 0.5, 1.0, 2.0, 4.0),
                   help="Weights swept by --mode eval / compare when --cfg is set.")
    # Samplers
    p.add_argument("--ddpm_variance", default="large", choices=["large", "small"],
                   help="large: sigma^2=beta_t (paper's CIFAR-10 model); small: posterior variance.")
    p.add_argument("--ddim_steps", type=int, default=50)
    p.add_argument("--ddim_eta", type=float, default=0.0)
    p.add_argument("--ddim_discr", default="uniform", choices=["uniform", "quad"])
    p.add_argument("--sample_every", type=int, default=20, help="Epochs between sample grids; 0 disables.")
    p.add_argument("--sample_ddpm", type=int, default=1, help="Also draw a 1000-step DDPM grid at sample time.")
    p.add_argument("--num_samples", type=int, default=64)
    # Metrics
    p.add_argument("--eval_every", type=int, default=0, help="Epochs between FID/IS evals (DDIM sampler); 0 disables.")
    p.add_argument("--fid_num_samples", type=int, default=5000, help="Paper: 50000.")
    p.add_argument("--fid_batch_size", type=int, default=500)
    p.add_argument("--metrics", type=lambda s: [m for m in s.split(",") if m], default=["fid", "is"])
    p.add_argument("--eval_ddim_steps", type=int_tuple, default=(10, 20, 50, 100))
    p.add_argument("--eval_ddpm", action="store_true", help="--mode eval: also evaluate 1000-step DDPM.")
    p.add_argument("--compare_steps", type=int_tuple, default=(10, 20, 50, 100))
    p.add_argument("--compare_rows", type=int, default=8)
    # Paths / budget
    p.add_argument("--checkpoint", default="checkpoint.pt")
    p.add_argument("--save_every", type=int, default=1)
    p.add_argument("--sample_dir", default="samples")
    p.add_argument("--log_csv", default="metrics.csv")
    p.add_argument("--time_budget_hours", type=float, default=0.0,
                   help="Stop cleanly (checkpoint saved) after this much wall-clock time; 0 = no limit.")
    p.add_argument("--bench", type=int, default=0, help="Time N training steps, print projected cost, exit.")
    p.add_argument("--price_per_hour", type=float, default=1.10)
    p.add_argument("--test", action="store_true", help="Run built-in correctness checks and exit.")
    return p.parse_args(argv)


def build_model(args):
    return UNet(in_ch=3, ch=args.ch, ch_mult=args.ch_mult, num_res_blocks=args.num_res_blocks,
                attn_resolutions=args.attn_resolutions, dropout=args.dropout, image_size=32,
                num_classes=num_classes(args) if args.cfg else 0)


def build_process(args):
    return GaussianDiffusion(args.beta_start, args.beta_end, args.n_timesteps)


def class_labels(args, n, device, start=0):
    """Cyclic labels over a *global* sample index so every class is represented across the whole
    evaluation set (not just the first ``fid_batch_size`` samples); None for an unconditional model."""
    if not args.cfg:
        return None
    return torch.arange(start, start + n, device=device) % num_classes(args)


def cfg_kwargs(args, n, device, y=None, guidance=None, start=0):
    if not args.cfg:
        return {}
    return dict(y=class_labels(args, n, device, start) if y is None else y,
                guidance=args.guidance if guidance is None else guidance, null_label=num_classes(args))


def ddpm(model, diffusion, args, device, n, x_T=None, y=None, guidance=None, start=0):
    return ddpm_sample(model, diffusion, (n, 3, 32, 32), device, variance=args.ddpm_variance, x_T=x_T,
                       **cfg_kwargs(args, n, device, y, guidance, start))


def ddim(model, diffusion, args, device, n, steps=None, x_T=None, y=None, guidance=None, start=0):
    return ddim_sample(model, diffusion, (n, 3, 32, 32), device, steps=steps or args.ddim_steps,
                       eta=args.ddim_eta, discr=args.ddim_discr, x_T=x_T, **cfg_kwargs(args, n, device, y, guidance, start))


def batched(fn, n, bs):
    """Call ``fn(batch_size, start_index)`` over n samples; the global start index keeps the
    cyclic class schedule continuous across batches."""
    out, left, off = [], n, 0
    while left > 0:
        b = min(bs, left)
        out.append(fn(b, off).cpu())
        off += b
        left -= b
    return torch.cat(out)


def lr_at(args, step):
    return args.lr * min(1.0, (step + 1) / args.warmup_steps) if args.warmup_steps > 0 else args.lr


def train_step(model, diffusion, opt, ema, x0, args, step, device, fwd=None, y=None):
    for g in opt.param_groups:
        g["lr"] = lr_at(args, step)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.amp == "bf16"):
        loss = diffusion.loss(fwd if fwd is not None else model, x0,
                              y=y if args.cfg else None, p_uncond=args.p_uncond, null_label=num_classes(args))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    if args.grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
    opt.step()
    if ema is not None:
        ema.update(model)
    return loss


def bench(args):
    device = torch.device(args.device)
    if device.type == "cuda":
        utils.enable_fast_matmul()
    utils.resolve_amp(args, device)
    model = build_model(args).to(device)
    diffusion = build_process(args)
    diffusion = _to_device(diffusion, device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    fwd = torch.compile(model) if args.compile else model
    x0 = torch.randn(args.batch_size, 3, 32, 32, device=device).clamp(-1, 1)
    print(f"Model parameters: {utils.count_params(model):,}")
    warm = 3
    for i in range(args.bench + warm):
        if i == warm:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
        train_step(model, diffusion, opt, None, x0, args, i, device, fwd).item()
    if device.type == "cuda":
        torch.cuda.synchronize()
    sps = (time.time() - t0) / args.bench
    spe = 50000 // args.batch_size
    hours = sps * spe * args.epochs / 3600
    print(f"{sps:.3f} s/step  ({args.batch_size / sps:.0f} img/s)")
    print(f"Projected: {sps * spe:.0f} s/epoch, {hours:.2f} h for {args.epochs} epochs "
          f"= ${hours * args.price_per_hour:.2f} at ${args.price_per_hour}/h (training only, excl. eval)")
    print(f"Sampling: {args.fid_num_samples} FID samples = "
          f"{args.fid_num_samples * args.ddim_steps / 50000 / 3:.1f} epoch-equivalents with DDIM-{args.ddim_steps}, "
          f"{args.fid_num_samples * args.n_timesteps / 50000 / 3:.1f} with {args.n_timesteps}-step DDPM.")


def _to_device(diffusion, device):
    """Diffusion buffers are plain tensors; move them once."""
    for k, v in vars(diffusion).items():
        if torch.is_tensor(v):
            setattr(diffusion, k, v.to(device))
    return diffusion


def train(args):
    utils.set_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        utils.enable_fast_matmul()
    utils.resolve_amp(args, device)
    model = build_model(args).to(device)
    ema_model = build_model(args).to(device)
    diffusion = _to_device(build_process(args), device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    ema = utils.EMA(model, args.ema_decay)
    fwd = torch.compile(model) if args.compile else model
    print(f"Model parameters: {utils.count_params(model):,}")

    start_epoch, step = 0, 0
    if os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        _check_ckpt_args(ckpt, args, context="resume")
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        ema.load_state_dict(ckpt["ema"])
        start_epoch, step = ckpt["epoch"], ckpt["step"]
        utils.set_rng_state(ckpt.get("rng"))  # continue the original noise stream (legacy checkpoints: reseeded)
        print(f"Resumed from {args.checkpoint} at epoch {start_epoch}.")

    loader = utils.get_dataloader(args)
    metrics_list, t_start = [], time.time()

    for epoch in range(start_epoch, args.epochs):
        t_epoch = time.time()
        model.train()
        running, n = 0.0, 0
        for i, (x0, y0) in enumerate(loader):
            if args.max_train_batches and i >= args.max_train_batches:
                break
            loss = train_step(model, diffusion, opt, ema, x0.to(device, non_blocking=True), args, step, device, fwd,
                             y0.to(device, non_blocking=True))
            running += loss.item()
            n += 1
            step += 1
        avg = running / max(n, 1)
        print(f"Epoch {epoch + 1}/{args.epochs}  loss={avg:.4f}  ({time.time() - t_epoch:.0f}s)")
        row = {"epoch": epoch + 1, "step": step, "loss": avg}

        ema.copy_to(ema_model)
        if args.sample_every and (epoch + 1) % args.sample_every == 0:
            x_T = torch.randn(args.num_samples, 3, 32, 32, device=device)  # same noise for both samplers
            utils.save_image_grid(ddim(ema_model, diffusion, args, device, args.num_samples, x_T=x_T),
                                  os.path.join(args.sample_dir, f"ddim_epoch_{epoch + 1}.png"))
            if args.sample_ddpm:
                utils.save_image_grid(ddpm(ema_model, diffusion, args, device, args.num_samples, x_T=x_T),
                                      os.path.join(args.sample_dir, f"ddpm_epoch_{epoch + 1}.png"))
        if args.eval_every and (epoch + 1) % args.eval_every == 0:
            fn = lambda b, off=0: ddim(ema_model, diffusion, args, device, b, start=off)  # noqa: E731
            row.update(utils.evaluate(lambda n_: batched(fn, n_, args.fid_batch_size), args, device))
            print(f"  eval (DDIM-{args.ddim_steps}): { {k: row.get(k) for k in ('fid', 'is')} }")

        row["seconds"] = round(time.time() - t_start, 1)
        metrics_list.append(row)
        utils.append_csv(args.log_csv, row)

        out_of_time = args.time_budget_hours and (time.time() - t_start) / 3600 >= args.time_budget_hours
        if (epoch + 1) % max(args.save_every, 1) == 0 or epoch + 1 == args.epochs or out_of_time:
            utils.atomic_save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                               "epoch": epoch + 1, "step": step, "args": vars(args),
                               "rng": utils.get_rng_state()}, args.checkpoint)
        if out_of_time:
            print(f"Time budget of {args.time_budget_hours} h reached; stopped after epoch {epoch + 1}. "
                  f"Re-run the same command to resume.")
            break

    utils.plot_metrics(args.log_csv, os.path.splitext(args.log_csv)[0] + ".png")
    return {"model": model, "ema": ema_model, "optimizer": opt, "process": diffusion,
            "sampler": ddim, "device": device, "args": args, "metrics": metrics_list}


def _check_ckpt_args(ckpt, args, context):
    """Fail clearly when a checkpoint's saved model/dataset config conflicts with the current CLI."""
    saved = ckpt.get("args")
    if saved is None:
        return
    diffs = {k: (saved.get(k), getattr(args, k)) for k in MODEL_KEYS if k in saved and saved[k] != getattr(args, k)}
    if diffs:
        raise ValueError(f"Checkpoint {args.checkpoint} was saved with a different configuration ({context}): "
                         + ", ".join(f"{k}: saved={v[0]!r} current={v[1]!r}" for k, v in diffs.items()))


def _restore_ckpt_args(ckpt, args):
    """Adopt the saved model/dataset config for evaluation so a checkpoint is never evaluated
    under a different architecture, schedule, dataset or conditioning than it was trained with."""
    saved = ckpt.get("args")
    if saved is None:  # legacy checkpoint: detect conditioning from the label embedding
        args.cfg = any(k.startswith("label_emb") for k in ckpt["ema"]["shadow"])
        return args
    for k in MODEL_KEYS:
        if k in saved:
            setattr(args, k, saved[k])
    return args


def load_ema_model(args):
    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    _restore_ckpt_args(ckpt, args)
    model = build_model(args).to(device)
    ema = utils.EMA(model)
    ema.load_state_dict(ckpt["ema"])
    ema.copy_to(model)
    return model.eval(), _to_device(build_process(args), device), device


def evaluate_checkpoint(args):
    """FID/IS of one model under DDIM at several step counts (and optionally DDPM-1000)."""
    model, diffusion, device = load_ema_model(args)
    rows = []
    ws = args.guidance_scales if args.cfg else (None,)  # CFG: sweep the guidance weight (FID vs IS trade-off)
    tag = lambda w: f"-w{w:g}" if w is not None else ""  # noqa: E731
    jobs = [(f"ddim-{s}{tag(w)}", lambda b, off=0, s=s, w=w: ddim(model, diffusion, args, device, b, steps=s, guidance=w, start=off))
            for s in args.eval_ddim_steps for w in ws]
    if args.eval_ddpm:
        jobs += [(f"ddpm-{args.n_timesteps}{tag(w)}", lambda b, off=0, w=w: ddpm(model, diffusion, args, device, b, guidance=w, start=off))
                 for w in ws]
    for name, fn in jobs:
        t0 = time.time()
        res = utils.evaluate(lambda n_: batched(fn, n_, args.fid_batch_size), args, device)
        rows.append({"sampler": name, "eta": args.ddim_eta if name.startswith("ddim") else "-",
                     **res, "seconds": round(time.time() - t0)})
        print(rows[-1])
    path = os.path.join(os.path.dirname(os.path.abspath(args.log_csv)), "eval_results.csv")
    for r in rows:
        utils.append_csv(path, r, fields=["sampler", "eta", "fid", "is", "seconds"])
    print(f"Wrote {path}")
    return rows


def compare_guidance(args, model, diffusion, device):
    """One column per class, one row per guidance weight, identical noise per column.
    Columns are capped at 10 explicit class IDs so a CIFAR-100 grid stays readable."""
    n_cls = num_classes(args)
    classes = list(range(min(n_cls, 10)))
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    x_T = torch.randn(len(classes), 3, 32, 32, generator=g).to(device)
    y = torch.tensor(classes, device=device)
    rows = [ddim(model, diffusion, args, device, len(classes), x_T=x_T.clone(), y=y, guidance=w).cpu()
            for w in args.guidance_scales]
    path = os.path.join(args.sample_dir, "compare_guidance.png")
    utils.save_image_grid(torch.cat(rows), path, nrow=len(classes))
    print(f"Saved {path}; rows top to bottom: guidance w = {list(args.guidance_scales)}; "
          f"columns = class IDs {classes}")
    return path, list(args.guidance_scales)


def compare(args):
    """Same initial noise through DDPM and DDIM at several step counts -> one image grid."""
    model, diffusion, device = load_ema_model(args)
    if args.cfg:
        return compare_guidance(args, model, diffusion, device)
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    x_T = torch.randn(args.compare_rows, 3, 32, 32, generator=g).to(device)
    rows, labels = [], []
    for s in args.compare_steps:
        rows.append(ddim(model, diffusion, args, device, args.compare_rows, steps=s, x_T=x_T.clone()).cpu())
        labels.append(f"DDIM-{s} (eta={args.ddim_eta})")
    rows.append(ddpm(model, diffusion, args, device, args.compare_rows, x_T=x_T.clone()).cpu())
    labels.append(f"DDPM-{args.n_timesteps}")
    grid = torch.cat(rows)
    path = os.path.join(args.sample_dir, "compare_samplers.png")
    utils.save_image_grid(grid, path, nrow=args.compare_rows)
    print(f"Saved {path}; rows top to bottom: " + " | ".join(labels))
    return path, labels


# --- Built-in correctness verification (--test) -------------------------------

def _test_args(**over):
    args = parse_args([])
    args.device, args.ch, args.ch_mult, args.num_res_blocks, args.dropout = "cpu", 32, (1, 2), 1, 0.0
    args.n_timesteps = 50
    for k, v in over.items():
        setattr(args, k, v)
    return args


def _batch(seed=0, n=4):
    return torch.randn(n, 3, 32, 32, generator=torch.Generator().manual_seed(seed))


class _OracleModel:
    """Exact epsilon-predictor for data ~ N(mu, s^2): E[eps | x_t] in closed form."""
    training = False

    def __init__(self, diffusion, mu, s):
        self.d, self.mu, self.s = diffusion, mu, s

    def eval(self):
        return self

    def train(self, mode=True):
        return self

    def __call__(self, x, t):
        ab = self.d.abar[t].view(-1, 1, 1, 1)
        return (1 - ab).sqrt() * (x - ab.sqrt() * self.mu) / (ab * self.s ** 2 + (1 - ab))


def _check_paper_model(args):
    n = utils.count_params(build_model(parse_args([])))
    assert abs(n - 35.7e6) < 0.2e6, f"default UNet has {n / 1e6:.2f}M params, paper says 35.7M"


def _check_forward(args):
    utils.set_seed(0)
    m = build_model(args).eval()
    x = _batch()
    out = m(x, torch.randint(0, args.n_timesteps, (4,)))
    assert out.shape == x.shape and torch.isfinite(out).all()


def _check_diffusion_math(args):
    d = build_process(parse_args([]))
    assert abs(d.betas[0].item() - 1e-4) < 1e-9 and abs(d.betas[-1].item() - 0.02) < 1e-7 and d.T == 1000
    assert d.abar[-1].item() < 1e-4, "terminal signal should be ~0"
    # Posterior mean formula must match the one obtained from x_0 reconstruction of the true noise.
    x0, noise = _batch(1), _batch(2)
    t = torch.tensor([3, 300, 600, 999])
    xt = d.q_sample(x0, t, noise)
    assert torch.allclose(d.predict_x0(xt, t, noise), x0, atol=1e-4), "predict_x0 does not invert q_sample"
    # q_posterior_mean equals the DDPM Alg.2 mean when x0 is the model's reconstruction
    from process import _extract
    mean_alg2 = (xt - _extract(d.betas, t, xt.shape) / _extract(d.sqrt_one_minus_abar, t, xt.shape) * noise
                 ) / _extract(d.alphas, t, xt.shape).sqrt()
    assert torch.allclose(d.q_posterior_mean(x0, xt, t), mean_alg2, atol=1e-4), "posterior mean != Alg. 2 mean"


def _check_ddim_schedule(args):
    T = 1000
    for n in (1, 10, 20, 30, 50, 100, 600, T):
        for discr in ("uniform", "quad"):
            taus = ddim_timesteps(n, T, discr)
            assert len(taus) == n, f"{discr} n={n}: got {len(taus)} steps"
            assert taus[0] == 0 and taus[-1] < T and (taus[1:] > taus[:-1]).all(), f"{discr} n={n}: bad sequence"
    taus = ddim_timesteps(50, T)
    assert taus[-1] == 980, taus[-1]
    for bad in (0, -5, T + 1, 5000):
        try:
            ddim_timesteps(bad, T)
            raise AssertionError(f"n_steps={bad} must raise ValueError")
        except ValueError:
            pass
    try:
        ddim_timesteps(50, T, "bogus")
        raise AssertionError("unknown discr must raise ValueError")
    except ValueError:
        pass


def _check_loss_decreases(args):
    utils.set_seed(0)
    m, d = build_model(args).train(), build_process(args)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    x0 = _batch()
    losses = []
    for _ in range(60):
        loss = d.loss(m, x0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert sum(losses[-5:]) / 5 < sum(losses[:5]) / 5, "loss did not decrease"


def _check_determinism(args):
    def run(seed):
        utils.set_seed(seed)
        m, d = build_model(args).train(), build_process(args)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        out = []
        for k in range(4):
            loss = d.loss(m, _batch(), t=torch.full((4,), 5 * k), noise=_batch(100 + k))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            out.append(loss.item())
        return out
    a, b = run(7), run(7)
    assert max(abs(x - y) for x, y in zip(a, b)) < 1e-6


def _check_checkpoint(args, tmp="._test_ckpt.pt"):
    utils.set_seed(0)
    d = build_process(args)
    ma = build_model(args)
    oa = torch.optim.Adam(ma.parameters(), lr=1e-3)
    ea = utils.EMA(ma)
    for _ in range(3):
        loss = d.loss(ma, _batch())
        oa.zero_grad(set_to_none=True)
        loss.backward()
        oa.step()
        ea.update(ma)
    utils.atomic_save({"model": ma.state_dict(), "opt": oa.state_dict(), "ema": ea.state_dict()}, tmp)
    mb = build_model(args)
    ob = torch.optim.Adam(mb.parameters(), lr=1e-3)
    eb = utils.EMA(mb)
    ck = torch.load(tmp, weights_only=False)
    mb.load_state_dict(ck["model"])
    ob.load_state_dict(ck["opt"])
    eb.load_state_dict(ck["ema"])
    os.remove(tmp)
    t, n = torch.full((4,), 10), _batch(9)
    ma.eval(); mb.eval()
    assert abs(d.loss(ma, _batch(), t=t, noise=n).item() - d.loss(mb, _batch(), t=t, noise=n).item()) < 1e-5
    assert eb.num_updates == ea.num_updates
    for k, v in ea.shadow.items():
        assert torch.equal(eb.shadow[k], v), f"EMA shadow tensor mismatch at {k}"
    o_state = ob.state_dict()["state"]
    assert len(o_state) > 0, "optimizer state must contain per-parameter entries"
    ref = oa.state_dict()["state"]
    for pid, st in o_state.items():
        assert "step" in st and "exp_avg" in st and "exp_avg_sq" in st
        assert torch.equal(st["exp_avg"], ref[pid]["exp_avg"]), "optimizer exp_avg not restored"


def _check_samplers_oracle(args):
    """With the exact epsilon-predictor, DDPM and DDIM must both recover N(mu, s^2)."""
    mu, s = 0.4, 0.3
    d = build_process(parse_args([]))
    oracle = _OracleModel(d, mu, s)
    cases = [("ddpm-large", lambda: ddpm_sample(oracle, d, (1024, 3, 4, 4), "cpu", "large", clip=False)),
             ("ddpm-small", lambda: ddpm_sample(oracle, d, (1024, 3, 4, 4), "cpu", "small", clip=False)),
             ("ddim-50-eta0", lambda: ddim_sample(oracle, d, (1024, 3, 4, 4), "cpu", 50, 0.0)),
             ("ddim-100-eta0", lambda: ddim_sample(oracle, d, (1024, 3, 4, 4), "cpu", 100, 0.0)),
             ("ddim-250-eta1", lambda: ddim_sample(oracle, d, (1024, 3, 4, 4), "cpu", 250, 1.0))]
    for name, fn in cases:
        utils.set_seed(0)
        out = fn()
        m, sd = out.mean().item(), out.std().item()
        assert abs(m - mu) < 0.04 and abs(sd - s) < 0.04, f"{name}: mean {m:.3f} std {sd:.3f}, want {mu}/{s}"


def _check_ddim_deterministic(args):
    """eta=0 DDIM is a deterministic map x_T -> x_0; eta>0 is not."""
    utils.set_seed(0)
    m, d = build_model(args).eval(), build_process(args)
    torch.nn.init.normal_(m.conv_out.weight, std=0.05)
    x_T = _batch(5, 2)
    a = ddim_sample(m, d, (2, 3, 32, 32), "cpu", 5, 0.0, x_T=x_T.clone())
    b = ddim_sample(m, d, (2, 3, 32, 32), "cpu", 5, 0.0, x_T=x_T.clone())
    assert torch.allclose(a, b), "eta=0 DDIM must be deterministic"
    c = ddim_sample(m, d, (2, 3, 32, 32), "cpu", 5, 1.0, x_T=x_T.clone())
    e = ddim_sample(m, d, (2, 3, 32, 32), "cpu", 5, 1.0, x_T=x_T.clone())
    assert not torch.allclose(c, e), "eta=1 DDIM should be stochastic"


def _randomize(m):
    """Zero-initialised output layers hide conditioning at init; give every such weight a small random value."""
    for p in m.parameters():
        if p.abs().sum() == 0:
            torch.nn.init.normal_(p, std=0.05)
    torch.nn.init.normal_(m.label_emb.weight, std=1.0)
    return m


def _cfg_args(**over):
    return _test_args(cfg=True, **over)


def _check_cfg_model(args):
    """Conditional model: label embedding exists only with --cfg; null label == no label; labels matter."""
    assert build_model(_test_args()).label_emb is None
    a = _cfg_args()
    utils.set_seed(0)
    m = _randomize(build_model(a).eval())
    x, t = _batch(), torch.randint(0, a.n_timesteps, (4,))
    null = torch.full((4,), NUM_CLASSES)
    assert torch.allclose(m(x, t), m(x, t, null)), "y=None must equal the null label"
    assert not torch.allclose(m(x, t, torch.zeros(4, dtype=torch.long)), m(x, t, null)), "labels must change the output"


def _check_cfg_loss(args):
    """Label dropout: p=1 behaves like all-null labels, p=0 keeps the labels."""
    a = _cfg_args()
    utils.set_seed(0)
    m = _randomize(build_model(a).eval())
    d = build_process(a)
    x0, t, n = _batch(1), torch.randint(0, a.n_timesteps, (4,)), _batch(2)
    y = torch.tensor([0, 1, 2, 3])
    kw = dict(t=t, noise=n, null_label=NUM_CLASSES)
    all_null = d.loss(m, x0, y=torch.full((4,), NUM_CLASSES), p_uncond=0.0, **kw)
    assert torch.allclose(d.loss(m, x0, y=y, p_uncond=1.0, **kw), all_null), "p_uncond=1 must drop every label"
    assert not torch.allclose(d.loss(m, x0, y=y, p_uncond=0.0, **kw), all_null), "p_uncond=0 must keep labels"


def _check_guidance_math(args):
    """eps~ = (1+w) eps_c - w eps_u, with w=0 the conditional model; sampling honours it."""
    class Stub:
        training = False
        def eval(self): return self
        def train(self, m=True): return self
        def __call__(self, x, t, y=None):
            v = torch.full((x.shape[0],), 0.3) if y is None else torch.where(y < NUM_CLASSES, 0.1, 0.3)
            return v.view(-1, 1, 1, 1).expand_as(x).clone()
    x, t, y = _batch(), torch.zeros(4, dtype=torch.long), torch.zeros(4, dtype=torch.long)
    for w in (0.0, 1.0, 3.0):
        e = guided_eps(Stub(), x, t, y, w, NUM_CLASSES)
        assert torch.allclose(e, torch.full_like(x, 0.1 + w * (0.1 - 0.3))), w
    # the conditional model with w=0 must give the same DDIM samples as calling it directly
    a = _cfg_args()
    utils.set_seed(0)
    m = _randomize(build_model(a).eval())
    d, x_T, y = build_process(a), _batch(5, 2), torch.tensor([1, 2])
    base = ddim_sample(m, d, (2, 3, 32, 32), "cpu", 4, 0.0, x_T=x_T.clone(), y=y, guidance=0.0, null_label=NUM_CLASSES)
    guided = ddim_sample(m, d, (2, 3, 32, 32), "cpu", 4, 0.0, x_T=x_T.clone(), y=y, guidance=2.0, null_label=NUM_CLASSES)
    assert torch.isfinite(guided).all() and not torch.allclose(base, guided), "guidance must change the samples"
    tg = ddim_sample(m, d, (2, 3, 32, 32), "cpu", 4, 0.0, x_T=x_T.clone(), y=y, guidance=2.0, null_label=NUM_CLASSES)
    assert torch.allclose(guided, tg), "guided DDIM (eta=0) must be deterministic"


def _check_cfg_oracle(args):
    """Two Gaussian classes (means -m, +m). Exact conditional/unconditional eps => guidance sharpens classes.

    With w=0 the samples recover the class mean and std; with w>0 the class-conditional samples
    move further from the other class and become tighter, which is what guidance is for.
    """
    mu, s, d = 0.5, 0.3, build_process(parse_args([]))

    def eps_gauss(x, t, mean, var):
        ab = d.abar[t].view(-1, 1, 1, 1)
        return (1 - ab).sqrt() * (x - ab.sqrt() * mean) / (ab * var + (1 - ab))

    class Oracle:
        training = False
        def eval(self): return self
        def train(self, m=True): return self
        def __call__(self, x, t, y=None):
            if y is None or (y >= 2).all():  # null label: mixture of the two classes (moment-matched Gaussian)
                return eps_gauss(x, t, 0.0, s ** 2 + mu ** 2)
            return eps_gauss(x, t, torch.where(y == 1, mu, -mu).view(-1, 1, 1, 1), s ** 2)

    y = torch.ones(1024, dtype=torch.long)
    out = {}
    for w in (0.0, 2.0):
        utils.set_seed(0)
        out[w] = ddim_sample(Oracle(), d, (1024, 3, 4, 4), "cpu", 100, 0.0, y=y, guidance=w, null_label=2, clip=False)
    assert abs(out[0.0].mean().item() - mu) < 0.05, out[0.0].mean()
    assert out[2.0].mean() > out[0.0].mean() + 0.05, "guidance should push samples toward the class mean"
    assert out[2.0].std() < out[0.0].std(), "guidance should reduce diversity"


def _check_class_schedule(args):
    """CFG labels must cover every class across the *whole* batched evaluation, with counts
    differing by at most one, even when n % fid_batch_size != 0 (10 and 100 classes)."""
    for ds, n_cls in (("cifar10", 10), ("cifar100", 100)):
        a = _cfg_args(dataset=ds)
        assert num_classes(a) == n_cls
        n, bs = 250, 64
        labels = batched(lambda b, off: class_labels(a, b, torch.device("cpu"), off), n, bs)
        assert labels.numel() == n
        counts = torch.bincount(labels, minlength=n_cls)
        assert bool((counts > 0).all()), f"{ds}: classes missing from schedule"
        assert counts.max() - counts.min() <= 1, f"{ds}: imbalanced class counts {counts.tolist()}"


def _check_ckpt_metadata(args, tmp="._test_meta.pt"):
    """Resume/eval must refuse (or restore) mismatched dataset/cfg/architecture metadata."""
    a = _test_args()
    m = build_model(a)
    utils.atomic_save({"model": m.state_dict(), "opt": torch.optim.Adam(m.parameters()).state_dict(),
                       "ema": utils.EMA(m).state_dict(), "epoch": 1, "step": 1, "args": vars(a)}, tmp)
    ck = torch.load(tmp, weights_only=False)
    b = _test_args(dataset="cifar100")
    try:
        _check_ckpt_args(ck, b, context="resume")
        raise AssertionError("dataset mismatch must raise ValueError")
    except ValueError:
        pass
    c = _test_args(cfg=True)
    try:
        _check_ckpt_args(ck, c, context="resume")
        raise AssertionError("cfg mismatch must raise ValueError")
    except ValueError:
        pass
    d = _test_args(dataset="cifar100", cfg=True)
    d.checkpoint = tmp
    load_ema_model(d)
    assert d.dataset == "cifar10" and not d.cfg, "load_ema_model must restore saved metadata"
    os.remove(tmp)
    # D2: RNG state round-trips so a resumed run continues the same noise stream
    utils.set_seed(7)
    st = utils.get_rng_state()
    a1 = torch.randn(4)
    utils.set_rng_state(st)
    assert torch.equal(a1, torch.randn(4)), "set_rng_state must reproduce the stream"
    # D5: unknown datasets have no FID reference (no silent fallback to CIFAR-10)
    try:
        utils.fid_reference_name("fake")
        raise AssertionError("fid_reference_name must reject unregistered datasets")
    except ValueError:
        pass


def _check_metric_dependency(args):
    bad = copy.deepcopy(args)
    bad.metrics = ["phantom_metric"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = utils.evaluate(lambda n: torch.zeros(n, 3, 32, 32), bad, torch.device("cpu"))
    assert result == {} and any("phantom_metric" in str(w.message) for w in caught)


def _check_paths(args):
    explicit = os.path.join(".", "._test_data_root")
    assert utils.get_data_root(explicit) == explicit and os.path.isdir(explicit)
    os.rmdir(explicit)
    assert os.path.isdir(utils.get_data_root(None))


def _check_run_metadata(args):
    import json
    import tempfile
    d = tempfile.mkdtemp()
    _check_git_sha_fallback()
    utils.write_run_metadata(args, d)
    cfg = json.load(open(__import__("glob").glob(os.path.join(d, "config.*.json"))[0]))
    env = json.load(open(__import__("glob").glob(os.path.join(d, "environment.*.json"))[0]))
    assert "args" in cfg and cfg["args"]["dataset"] == args.dataset and "git_sha" in cfg
    assert env["python"] and env["torch"] and "cuda_available" in env


def run_tests():
    args = _test_args()
    checks = [
        ("paper-size model (35.7M)", _check_paper_model),
        ("forward pass", _check_forward),
        ("diffusion math", _check_diffusion_math),
        ("DDIM schedule", _check_ddim_schedule),
        ("loss sanity", _check_loss_decreases),
        ("deterministic reproducibility", _check_determinism),
        ("checkpoint restart", _check_checkpoint),
        ("CFG class schedule across batches", _check_class_schedule),
        ("checkpoint metadata validation", _check_ckpt_metadata),
        ("oracle sampling (DDPM / DDIM)", _check_samplers_oracle),
        ("DDIM determinism", _check_ddim_deterministic),
        ("CFG model / null label", _check_cfg_model),
        ("CFG label dropout", _check_cfg_loss),
        ("CFG guidance maths", _check_guidance_math),
        ("CFG oracle (guidance sharpens classes)", _check_cfg_oracle),
        ("metric dependency", _check_metric_dependency),
        ("path handling", _check_paths),
        ("run metadata (config/environment.json)", _check_run_metadata),
    ]
    for name, fn in checks:
        try:
            fn(args)
        except Exception as e:  # noqa: BLE001
            print(f"Check failed: {name}: {e}")
            return 1
    print("All checks passed.")
    return 0


def _check_git_sha_fallback():
    """Without a git binary (as in the Modal image) the SHA must come from GIT_SHA."""
    import subprocess
    from unittest import mock
    with mock.patch.object(subprocess, "run", side_effect=FileNotFoundError("git")), \
            mock.patch.dict(os.environ, {"GIT_SHA": "abc123"}):
        assert utils.git_sha() == "abc123", "GIT_SHA must be used when git is missing"


def main():
    args = parse_args()
    if args.test:
        sys.exit(run_tests())
    run_dir = os.path.dirname(os.path.abspath(args.checkpoint)) or "."
    utils.write_run_metadata(args, run_dir, utils.run_tag(args))
    if args.bench:
        bench(args)
    elif args.mode == "eval":
        evaluate_checkpoint(args)
    elif args.mode == "compare":
        compare(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
