"""A small 3D U-Net.

U-Net = encoder (shrinks the cube, sees bigger context) + decoder (grows it back to full size), with
'skip connections' that pass fine detail from each encoder level straight to the matching decoder level.
Skips matter a lot here: the future snow is mostly the present snow plus small edits, and skips make
'copy the input' easy so the network can spend its capacity on the edits.

Shapes for a 64³ input with channels (16, 32, 64, 128):
    64³ x16  ->  32³ x32  ->  16³ x64  ->  8³ x128 (bottleneck)  ->  16³ x64  ->  32³ x32  ->  64³ x16  -> 64³ x1
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def block(cin, cout):
    """Two 3x3x3 convolutions, each followed by normalisation and a SiLU nonlinearity."""
    return nn.Sequential(
        nn.Conv3d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU(),
        nn.Conv3d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU(),
    )


class UNet3D(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, ch=(16, 32, 64, 128)):
        super().__init__()
        self.enc = nn.ModuleList([block(in_ch, ch[0])] + [block(ch[i], ch[i + 1]) for i in range(len(ch) - 1)])
        self.down = nn.ModuleList([nn.Conv3d(ch[i], ch[i], 2, stride=2) for i in range(len(ch) - 1)])
        self.dec = nn.ModuleList([block(ch[i + 1] + ch[i], ch[i]) for i in reversed(range(len(ch) - 1))])
        self.head = nn.Conv3d(ch[0], out_ch, 1)

    def forward(self, x):
        skips = []
        for i, enc in enumerate(self.enc):
            x = enc(x)
            if i < len(self.down):
                skips.append(x)
                x = self.down[i](x)
        for dec in self.dec:
            x = F.interpolate(x, scale_factor=2, mode="trilinear", align_corners=False)
            x = dec(torch.cat([x, skips.pop()], dim=1))
        return self.head(x)     # logits: >0 means 'probably ice'


# =====================================================================================================
# Stage 3+: the denoiser for diffusion. Same U-Net shape, plus it is told the noise level t.
# =====================================================================================================
def timestep_embedding(t, dim):
    """Turn the integer noise level t into a vector of sines/cosines at different frequencies (the same
    trick transformers use for positions), so the network can tell t=10 and t=900 apart smoothly."""
    half = dim // 2
    freqs = torch.exp(-torch.log(torch.tensor(10000.0)) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


class ResBlock(nn.Module):
    """conv -> add the (projected) embedding -> conv, with a shortcut connection (output = input + change).
    The embedding is how the noise level (and, in Stage 4, temperature etc.) reaches every layer."""

    def __init__(self, cin, cout, emb_dim, film=False):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, cin), nn.Conv3d(cin, cout, 3, padding=1)
        self.film = film
        self.emb = nn.Linear(emb_dim, 2 * cout if film else cout)
        self.n2, self.c2 = nn.GroupNorm(8, cout), nn.Conv3d(cout, cout, 3, padding=1)
        self.skip = nn.Conv3d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, emb):
        h = self.c1(F.silu(self.n1(x)))
        e = self.emb(emb)[:, :, None, None, None]
        if self.film:
            # FiLM / adaptive GroupNorm (Stage 4 v2): the embedding SCALES and SHIFTS the normalised features,
            # a stronger, multiplicative way for noise level + conditions to steer every layer
            scale, shift = e.chunk(2, dim=1)
            h = self.n2(h) * (1 + scale) + shift
        else:
            h = self.n2(h + e)                    # original: the embedding is simply ADDED
        h = self.c2(F.silu(h))
        return self.skip(x) + h


class DenoiserUNet3D(nn.Module):
    """eps_pred = model(x_t, t [, cond_vec]).
    in_ch:    1 for Stage 3 (just the noisy cube). Stage 4 adds the initial snow cube as extra channel(s).
    cond_dim: 0 for Stage 3. Stage 4 passes a vector of conditions (temperature, gradient, time ahead)."""

    def __init__(self, in_ch=1, out_ch=1, ch=(32, 64, 128, 128), emb_dim=128, cond_dim=0, film=False):
        super().__init__()
        self.emb_dim = emb_dim
        self.t_mlp = nn.Sequential(nn.Linear(emb_dim, emb_dim * 2), nn.SiLU(), nn.Linear(emb_dim * 2, emb_dim))
        self.c_mlp = (nn.Sequential(nn.Linear(cond_dim, emb_dim * 2), nn.SiLU(), nn.Linear(emb_dim * 2, emb_dim))
                      if cond_dim else None)
        self.inp = nn.Conv3d(in_ch, ch[0], 3, padding=1)
        self.enc = nn.ModuleList([ResBlock(ch[i], ch[i], emb_dim, film) for i in range(len(ch))])
        self.down = nn.ModuleList([nn.Conv3d(ch[i], ch[i + 1], 3, stride=2, padding=1) for i in range(len(ch) - 1)])
        self.mid = ResBlock(ch[-1], ch[-1], emb_dim, film)
        self.up = nn.ModuleList([nn.Conv3d(ch[i + 1], ch[i], 3, padding=1) for i in reversed(range(len(ch) - 1))])
        self.dec = nn.ModuleList([ResBlock(2 * ch[i], ch[i], emb_dim, film) for i in reversed(range(len(ch) - 1))])
        self.out = nn.Sequential(nn.GroupNorm(8, ch[0]), nn.SiLU(), nn.Conv3d(ch[0], out_ch, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)   # start by predicting 0 noise

    def forward(self, x, t, cond=None):
        emb = self.t_mlp(timestep_embedding(t, self.emb_dim))
        if self.c_mlp is not None:
            emb = emb + self.c_mlp(cond)
        h = self.inp(x)
        skips = []
        for i, blk in enumerate(self.enc):
            h = blk(h, emb)
            if i < len(self.down):
                skips.append(h)
                h = self.down[i](h)
        h = self.mid(h, emb)
        for up, blk in zip(self.up, self.dec):
            h = up(F.interpolate(h, scale_factor=2, mode="nearest"))
            h = blk(torch.cat([h, skips.pop()], 1), emb)
        return self.out(h)


def n_params(model):
    return sum(p.numel() for p in model.parameters())
