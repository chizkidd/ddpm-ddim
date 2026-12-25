"""Model architecture: the DDPM UNet of Ho et al. (2020), Appendix B.

A Wide-ResNet-style UNet with GroupNorm, swish, self-attention at 16x16 (and in
the middle), additive sinusoidal time embeddings and no scale-shift conditioning,
following the official ``diffusion_tf/models/unet.py`` (initialisation and downsampling padding
differ, see README). With the CIFAR-10
defaults (128 channels, multipliers 1-2-2-2, 2 blocks per level, dropout 0.1) it
has 35.7M parameters, the figure reported in the paper.

The training loop only assumes a callable ``(x, t) -> epsilon_hat`` where ``t``
holds *integer* timesteps in ``[0, T)``.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim):
    """Transformer sinusoidal embedding of integer timesteps (not of t / T)."""
    half = dim // 2
    freq = math.log(10000) / (half - 1)
    freq = torch.exp(torch.arange(half, device=t.device, dtype=torch.float32) * -freq)
    emb = t.float()[:, None] * freq[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
    return F.pad(emb, (0, 1)) if dim % 2 == 1 else emb


def _norm(ch):
    return nn.GroupNorm(32, ch, eps=1e-6)


def _zero(module):
    nn.init.zeros_(module.weight)
    nn.init.zeros_(module.bias)
    return module


class ResnetBlock(nn.Module):
    def __init__(self, in_ch, out_ch, temb_dim, dropout):
        super().__init__()
        self.norm1 = _norm(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.temb_proj = nn.Linear(temb_dim, out_ch)
        self.norm2 = _norm(out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = _zero(nn.Conv2d(out_ch, out_ch, 3, padding=1))
        self.shortcut = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, temb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.temb_proj(F.silu(temb))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return self.shortcut(x) + h


class AttnBlock(nn.Module):
    """Single-head self-attention over the H*W positions."""

    def __init__(self, ch):
        super().__init__()
        self.norm = _norm(ch)
        self.qkv = nn.Conv2d(ch, 3 * ch, 1)
        self.proj = _zero(nn.Conv2d(ch, ch, 1))

    def forward(self, x):
        b, c, height, width = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, c, height * width).unbind(1)
        w = torch.softmax(torch.einsum("bcn,bcm->bnm", q, k) * (c ** -0.5), dim=-1)
        h = torch.einsum("bnm,bcm->bcn", w, v).reshape(b, c, height, width)
        return x + self.proj(h)


class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class UNet(nn.Module):
    def __init__(self, in_ch=3, ch=128, ch_mult=(1, 2, 2, 2), num_res_blocks=2,
                 attn_resolutions=(16,), dropout=0.1, image_size=32, num_classes=0):
        super().__init__()
        self.ch = ch
        self.num_classes = num_classes
        temb_dim = ch * 4
        self.temb = nn.Sequential(nn.Linear(ch, temb_dim), nn.SiLU(), nn.Linear(temb_dim, temb_dim))
        self.label_emb = nn.Embedding(num_classes + 1, temb_dim) if num_classes > 0 else None
        self.conv_in = nn.Conv2d(in_ch, ch, 3, padding=1)

        self.down = nn.ModuleList()
        skip_chs, cur, size = [ch], ch, image_size
        for level, mult in enumerate(ch_mult):
            for _ in range(num_res_blocks):
                self.down.append(ResnetBlock(cur, ch * mult, temb_dim, dropout))
                cur = ch * mult
                if size in attn_resolutions:
                    self.down.append(AttnBlock(cur))
                skip_chs.append(cur)
            if level != len(ch_mult) - 1:
                self.down.append(Downsample(cur))
                skip_chs.append(cur)
                size //= 2

        self.mid = nn.ModuleList([ResnetBlock(cur, cur, temb_dim, dropout), AttnBlock(cur),
                                  ResnetBlock(cur, cur, temb_dim, dropout)])

        self.up = nn.ModuleList()
        for level, mult in reversed(list(enumerate(ch_mult))):
            for _ in range(num_res_blocks + 1):
                self.up.append(ResnetBlock(cur + skip_chs.pop(), ch * mult, temb_dim, dropout))
                cur = ch * mult
                if size in attn_resolutions:
                    self.up.append(AttnBlock(cur))
            if level != 0:
                self.up.append(Upsample(cur))
                size *= 2
        assert not skip_chs

        self.norm_out = _norm(cur)
        self.conv_out = _zero(nn.Conv2d(cur, in_ch, 3, padding=1))

    def forward(self, x, t, y=None):
        temb = self.temb(timestep_embedding(t, self.ch))
        if self.label_emb is not None:
            if y is None:  # unconditional: the null label
                y = torch.full((x.shape[0],), self.num_classes, device=x.device, dtype=torch.long)
            temb = temb + self.label_emb(y)
        hs = [self.conv_in(x)]
        for m in self.down:
            if isinstance(m, ResnetBlock):
                hs.append(m(hs[-1], temb))
            elif isinstance(m, AttnBlock):
                hs[-1] = m(hs[-1])
            else:
                hs.append(m(hs[-1]))
        h = hs[-1]
        for m in self.mid:
            h = m(h, temb) if isinstance(m, ResnetBlock) else m(h)
        for m in self.up:
            if isinstance(m, ResnetBlock):
                h = m(torch.cat([h, hs.pop()], dim=1), temb)
            else:
                h = m(h)
        assert not hs
        return self.conv_out(F.silu(self.norm_out(h)))
