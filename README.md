# DDPM + DDIM

A PyTorch implementation of [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) (**DDPM**, Ho et al., 2020) and [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502) (**DDIM**, Song et al., 2021) on CIFAR-10. One trained model, two samplers: stochastic ancestral DDPM sampling and deterministic (or eta-stochastic) DDIM sampling with any number of steps. Optional **classifier-free guidance** (Ho and Salimans, 2022) via `--cfg`.

## What matches the papers

| Component | Here | Paper / official code |
|---|---|---|
| Schedule | linear beta 1e-4 to 0.02, T = 1000 | DDPM Sec. 4 |
| Network | Wide-ResNet UNet: ch 128, mult 1-2-2-2, 2 blocks per level, attention at 16x16 and mid, GroupNorm, swish, additive sinusoidal time embedding of the *integer* timestep, dropout 0.1. **35.7M parameters** (checked by `--test`) | DDPM App. B |
| Loss | `L_simple`, epsilon prediction | DDPM Eq. 14 |
| Training | Adam 2e-4, 5000-step warmup, grad clip 1, batch 128, EMA 0.9999 (ramped up, see below), random flips | DDPM App. B |
| DDPM sampler | Algorithm 2 with `sigma_t^2 = beta_t` (`--ddpm_variance small` for the posterior variance); the x0 estimate is clipped to [-1, 1] like the official code | DDPM Alg. 2 |
| DDIM sampler | Eq. 12 on a sub-sequence of timesteps (`uniform` or `quad`), `eta` in [0, 1], `alpha_{-1} = 1` so the last step lands exactly on x0 | DDIM Sec. 4 |
| Metrics | FID and Inception Score (TF-Inception weights via `torch-fidelity`) against the CIFAR-10 train set | 50k samples |
| CFG (`--cfg`) | label embedding added to the time embedding, a null label for unconditional passes, label dropout `--p_uncond 0.1`, sampling with `eps~ = (1 + w) eps(x, c) - w eps(x)` (both branches in one batched pass) | Ho and Salimans, Alg. 1-2 |

The test-suite also verifies the samplers analytically: with the exact epsilon-predictor for Gaussian data, DDPM and DDIM (eta 0 and 1) must recover the data distribution.

## CIFAR-100 extension

`--dataset cifar100` trains the same unconditional model on CIFAR-100 (100 classes, 500 images/class; no architecture change needed since images are still 32x32 RGB). With `--cfg`, the model uses `num_classes=100` and null label 100, and evaluation labels follow a global cyclic schedule so every class is represented across the whole FID sample set regardless of `fid_batch_size`. FID uses the registered `cifar100-train` reference of `torch-fidelity==0.4.0` (pinned in `requirements.txt`); IS-only evals do not open a reference dataset. CIFAR-10 remains the default and the paper-aligned baseline, never compare CIFAR-10 and CIFAR-100 FIDs as the same distribution. Checkpoints record their dataset/cfg/architecture in `args`; resuming with a conflicting configuration fails with a clear error, while `--mode eval` and `--mode compare` use the configuration saved in the checkpoint and ignore the conflicting flags.

## Where it differs (on purpose)

- **Training length.** The paper trains 800k steps (about 2,050 epochs). The default 200 epochs is about 78k steps, so expect an FID above the paper's 3.17.
- **FID sample count** defaults to 5k during training (paper: 50k). A 1000-step DDPM FID costs 20x a DDIM-50 FID, so intermediate evals use DDIM; use `--mode eval --eval_ddpm` once at the end.
- Classifier-free guidance is **off by default**: neither DDPM nor DDIM uses it (CFG is Ho and Salimans, 2022). `--cfg` switches to a class-conditional model, so it is a separate training run and its FID is not comparable to the unconditional paper numbers.
- `--amp bf16` and `--compile` are optional speed-ups that are not in the papers. TF32 matmuls are always on for CUDA, which is slightly less precise than full fp32.
- **EMA ramp.** The decay is `min(0.9999, (1+n)/(10+n))` at update `n`; the official code uses 0.9999 from the start. Over 78,000 steps the ramp never reaches 0.9999 (it ends at 0.99988).
- **Small implementation differences.** Weights use PyTorch's default initialisation, apart from the zeroed output layers (the official code uses `fan_avg` uniform), and the strided downsampling convolutions pad both sides equally, where TensorFlow's `SAME` pads one side.

## Results

**Compute and cost:** one NVIDIA L4 on Modal, about 10.2 hours of training, about $8.50 including CPU, memory and short test runs. The FID evaluation and a follow-up experiment on the loss brought the total to about $12.60 (billed, December 2026).

200 epochs (78,000 steps, batch 128) of CIFAR-10 on one Modal L4, about 10.2 hours of training. Final training loss (noise-prediction MSE) 0.029. FID and Inception Score on 10,000 generated samples from the final moving-average weights, one training run and one sampling run:

| Sampler | Network calls per image | FID | Inception Score |
|---|---|---|---|
| DDIM | 10 | 22.8 | 7.38 |
| DDIM | 20 | 17.0 | 7.78 |
| DDIM | 50 | 14.6 | 7.85 |
| DDIM | 100 | 13.3 | 8.05 |
| DDPM | 1,000 | 8.3 | 8.27 |

DDPM with all 1,000 steps scores best here, and took about 3.3 GPU hours to sample and score, against about 10 minutes for DDIM with 50 steps. The paper reports an FID of 3.17 for DDPM, on 50,000 samples after about ten times as much training, so these numbers are not directly comparable with it.

The same starting noise through each sampler (rows: DDIM with 10, 20, 50 and 100 steps, then DDPM with 1,000). The DDIM rows nearly agree. DDPM adds fresh noise at every step, so its row shows different images.

![Sampler comparison](figures/compare_samplers.png)

Samples after epoch 200, DDPM with 1,000 steps:

![DDPM samples](figures/ddpm_epoch_200.png)

The same model with DDIM, 50 steps and eta 0:

![DDIM samples](figures/ddim_epoch_200.png)

DDIM samples during training. The loss barely moves after the first epochs, but the samples keep improving.

![Progression](figures/progression.png)

![Training loss](figures/train_loss.png)

`python plot_results.py` redraws these from `results/`.

## Figures

Forward noising of real CIFAR-10 images, q(x_t | x_0). No trained model involved.

![Forward process](figures/forward_process.png)

Linear noise schedule.

![Noise schedule](figures/noise_schedule.png)

Redraw with `python figures.py`.

## Quickstart

```bash
pip install -r requirements.txt

python train.py --test                      # correctness suite (CPU, no download)
python train.py --bench 30                  # s/step and projected cost on this GPU
python train.py --dataset fake --epochs 1 --ch 32 --num_res_blocks 1 --max_train_batches 5

# train (resumable: re-run the same command; stops cleanly at the time budget;
# the 200-epoch run took about 10 hours on an L4)
python train.py --epochs 200 --sample_every 20 --eval_every 50 --time_budget_hours 5 \
    --checkpoint /vol/ddpm/ckpt.pt --sample_dir /vol/ddpm/samples --log_csv /vol/ddpm/metrics.csv

# one model, many samplers: FID/IS table for DDIM-{10,20,50,100} (+ 1000-step DDPM)
python train.py --mode eval --eval_ddim_steps 10,20,50,100 --eval_ddpm --fid_num_samples 10000 \
    --checkpoint /vol/ddpm/ckpt.pt --log_csv /vol/ddpm/metrics.csv

# same noise through every sampler -> samples/compare_samplers.png
python train.py --mode compare --compare_steps 10,20,50,100 --checkpoint /vol/ddpm/ckpt.pt
```

Classifier-free guidance (a separate, class-conditional model):

```bash
python train.py --cfg --epochs 200 --checkpoint /vol/cfg/ckpt.pt --log_csv /vol/cfg/metrics.csv   # trains eps(x,c) and eps(x)
python train.py --mode compare --guidance_scales 0,1,2,4 --checkpoint /vol/cfg/ckpt.pt            # rows: w, columns: classes
python train.py --mode eval --eval_ddim_steps 50 --guidance_scales 0,0.5,1,2,4 --fid_num_samples 10000 \
    --checkpoint /vol/cfg/ckpt.pt --log_csv /vol/cfg/metrics.csv                                    # FID/IS vs w
```

Sampling with `w > 0` costs two network passes per step. Checkpoints are detected as conditional automatically.

## Modal runs

`modal_app.py` is a thin execution layer around `train.py` (image with pinned torch and torch-fidelity, local source packaged
in, named Volume `ddpm-ddim` mounted at `/vol`, `volume.commit()` every 5 minutes and when the
run ends, `volume.reload()` before reads). Install the CLI (`pip install modal`) and authenticate
(`modal token new`), then:

```bash
modal run modal_app.py::preflight                                  # no GPU: imports, versions, volume check
# GPU is chosen by env var: MODAL_GPU=A100 modal run ... (default L4)
modal run modal_app.py::smoke                            # tiny train, then resume it from the Volume
modal run modal_app.py::bench    --steps 30                # measured s/step and projected cost
modal run modal_app.py::train    --epochs 200 --time-budget-hours 5   # re-run to resume; 200 epochs took about 10 h on an L4
modal run modal_app.py::evaluate --checkpoint /vol/runs/ddpm/ckpt.pt --sample-steps 50
modal run modal_app.py::compare                            # same noise through every sampler
modal run modal_app.py::flat_loss                          # loss by timestep at epochs 5, 20 and 200
```

Checkpoints, samples, metrics and caches live under `/vol` (`TORCH_HOME`/`HF_HOME` point into
`/vol/cache`).

## Repository structure

```
ddpm-ddim/
├── train.py          # CLI: train / eval / compare (+ --cfg guidance), EMA, checkpoint/resume, --bench, --test
├── modal_app.py      # Modal execution layer: preflight / smoke / bench / train / evaluate / compare / flat_loss
├── model.py          # DDPM UNet (35.7M params)
├── process.py        # Gaussian diffusion: schedule, q(x_t|x_0), posterior, L_simple
├── sampler.py        # DDPM ancestral sampling and DDIM (eta, step sub-sequences), classifier-free guidance
├── utils.py          # seeding, data, EMA, FID/IS, atomic checkpoints, plots
├── flat_loss.py      # loss by timestep range across checkpoints
├── figures.py        # draws the figures that need no trained model
├── plot_results.py   # redraws the result figures from results/
├── results/          # metrics, FID table and sample grids
├── figures/          # images shown above
└── requirements.txt
```

## References

```bibtex
@inproceedings{
    ho2020denoising,
    title={Denoising Diffusion Probabilistic Models},
    author={Jonathan Ho and Ajay Jain and Pieter Abbeel},
    booktitle={Advances in Neural Information Processing Systems},
    year={2020},
    url={https://proceedings.neurips.cc/paper/2020/hash/4c5bcfec8584af0d967f1ab10179ca4b-Abstract.html}
}

@inproceedings{
    song2022ddim,
    title={Denoising Diffusion Implicit Models},
    author={Jiaming Song and Chenlin Meng and Stefano Ermon},
    booktitle={International Conference on Learning Representations},
    year={2022},
    url={https://openreview.net/forum?id=St1giarCHLP}
}
```
