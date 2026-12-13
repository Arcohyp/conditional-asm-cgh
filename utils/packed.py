"""Packed inference rewrites for the conditional-asm-cgh models (inference-only,
no model/weight/training changes). Ported from deploy_cpu_exp/opt_pipeline.py.

Three rewrites (each numerically verified against the reference before timing):

  1. Complex conv layers -> stacked [re, im] two-channel real convs
     (one conv call per layer instead of 4 convs + 2 complex casts).
     ComplexConv2d      (W_r + i W_i) becomes a block-matrix conv [[wr,-wi],[wi,wr]];
     ComplexConvTranspose2d becomes [[wr, wi],[-wi, wr]] (transposed signs).
  2. The (z, lambda)-dependent frequency multiplier M is precomputed once
     instead of rebuilding a 4K meshgrid + grid_sample every frame.
  3. fftshift/ifftshift removed from ASM. The original does
     roll(-n/2) -> fft -> mul H -> ifft -> roll(+n/2), i.e. two cancelling
     circular shifts; the H returned by propagation_ASM(return_H=True) is already
     on the unshifted corner convention, so fft -> mul -> ifft is exact
     (verified max|d| ~ 6e-7 in deploy_cpu_exp).

Public entry: ``packed_freq_forward`` builds the packed twin of a
FreqCondCCNNcghModel once (``PackedFreqModel``) and reuses it per frame.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft as tfft

from complexPyTorch.complexLayers import ComplexConvTranspose2d


# ---- rewrite 1: complex conv -> two-channel real block-matrix conv ----

def pack_conv(m):
    wr, wi = m.conv_r.weight.detach(), m.conv_i.weight.detach()
    br, bi = m.conv_r.bias.detach(), m.conv_i.bias.detach()
    cout, cin = wr.shape[0], wr.shape[1]
    W = torch.zeros(2 * cout, 2 * cin, *wr.shape[2:], device=wr.device, dtype=wr.dtype)
    W[:cout, :cin] = wr
    W[:cout, cin:] = -wi
    W[cout:, :cin] = wi
    W[cout:, cin:] = wr
    return W, torch.cat([br - bi, br + bi])


def pack_convT(m):
    wr, wi = m.conv_tran_r.weight.detach(), m.conv_tran_i.weight.detach()
    br, bi = m.conv_tran_r.bias.detach(), m.conv_tran_i.bias.detach()
    cin, cout = wr.shape[0], wr.shape[1]
    W = torch.zeros(2 * cin, 2 * cout, *wr.shape[2:], device=wr.device, dtype=wr.dtype)
    W[:cin, :cout] = wr
    W[:cin, cout:] = wi
    W[cin:, :cout] = -wi
    W[cin:, cout:] = wr
    return W, torch.cat([br - bi, br + bi])


def _match(t2, target):
    th, tw = target if isinstance(target, tuple) else target.shape[-2:]
    if t2.shape[-2] == th and t2.shape[-1] == tw:
        return t2
    C = t2.shape[1] // 2
    return torch.cat([F.interpolate(t2[:, :C], size=(th, tw), mode='bilinear', align_corners=False),
                      F.interpolate(t2[:, C:], size=(th, tw), mode='bilinear', align_corners=False)], 1)


class PackedCNN(nn.Module):
    """A CCNN1/CCNN2 twin holding the same weights in two-channel real form."""

    def __init__(self, ccnn, is_ccnn1=True):
        super().__init__()
        self.is_ccnn1 = is_ccnn1
        self.W, self.B = [], []
        for mod in ccnn.children():
            inner = mod.COV1[0]
            W, B = pack_convT(inner) if isinstance(inner, ComplexConvTranspose2d) else pack_conv(inner)
            self.W.append(nn.Parameter(W, requires_grad=False))
            self.B.append(nn.Parameter(B, requires_grad=False))

    def to_dev(self, dev):
        self.W = [p.to(dev) for p in self.W]
        self.B = [p.to(dev) for p in self.B]
        return self

    def _down(self, x2, i):
        return F.relu(F.conv2d(x2, self.W[i], self.B[i], stride=2, padding=1))

    def _up(self, x2, i, final=False):
        y = F.conv_transpose2d(x2, self.W[i], self.B[i], stride=2, padding=1)
        return y if final else F.relu(y)

    def forward(self, x2):
        h, w = x2.shape[-2:]
        o1 = self._down(x2, 0)
        o2 = self._down(o1, 1)
        o3 = self._down(o2, 2)
        if self.is_ccnn1:
            o4 = self._down(o3, 3)
            u = self._up(o4, 4)
            u = self._up(_match(u, o3) + o3, 5)
            u = self._up(_match(u, o2) + o2, 6)
            u = self._up(_match(u, o1) + o1, 7, final=True)
        else:
            u = self._up(o3, 3)
            u = self._up(_match(u, o2) + o2, 4)
            u = self._up(_match(u, o1) + o1, 5, final=True)
        u = _match(u, (h, w))
        C = u.shape[1] // 2
        return torch.atan2(u[:, C:], u[:, :C])


# ---- rewrite 3: shift-free ASM (H on the unshifted corner convention) ----

def asm_noshift(u, H):
    return tfft.ifft2(tfft.fft2(u, dim=(-2, -1), norm='ortho') * H, dim=(-2, -1), norm='ortho')


def to_2ch(xc):
    return torch.view_as_real(xc).permute(0, 4, 1, 2, 3).reshape(
        xc.shape[0], 2 * xc.shape[1], xc.shape[2], xc.shape[3]).contiguous()


# ---- packed twin of FreqCondCCNNcghModel ----

class PackedFreqModel:
    """Build once per (model, device, resolution); reuse per frame.

    Wraps a FreqCondCCNNcghModel with packed CCNN twins and a cached frequency
    multiplier M. Forward reproduces the reference output to float32 precision.
    """

    def __init__(self, model, device, n, m):
        self.dev = device
        self.n, self.m = n, m
        self.c1 = PackedCNN(model.ccnn1, True).to_dev(device)
        self.c2 = PackedCNN(model.ccnn2, False).to_dev(device)
        self._model = model  # for _cond / freq_mult access

    def build_M(self, z, wavelength, pitch):
        """Precompute the (z, lambda) frequency multiplier M (rewrite 2)."""
        m = self._model
        cond = m._cond(z, wavelength, pitch, 1, self.dev)
        base = F.interpolate(m.freq_mult.base_phase.detach().unsqueeze(1),
                             size=(self.n, self.m), mode='bilinear',
                             align_corners=True).squeeze(1)
        cp = m.freq_mult._radial_to_2d(m.freq_mult.to_radial(cond), self.n, self.m, self.dev)
        return tfft.ifftshift(torch.exp(1j * (base + cp)), dim=(-2, -1)).unsqueeze(1)

    def forward(self, amp, phase, M, H, Hb):
        """One packed forward+reconstruction pass. Returns |recon|."""
        with torch.no_grad():
            x2 = torch.cat([amp * torch.cos(phase), amp * torch.sin(phase)], dim=1)
            p1 = self.c1(x2)
            f = torch.complex(amp * torch.cos(p1), amp * torch.sin(p1))
            f = tfft.ifft2(tfft.fft2(f, dim=(2, 3), norm='ortho') * M, dim=(2, 3), norm='ortho')
            slm = asm_noshift(f, H)
            p2 = self.c2(to_2ch(slm))
            sc = torch.complex(torch.cos(p2), torch.sin(p2))
            return torch.abs(asm_noshift(sc, Hb))
