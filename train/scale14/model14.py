"""Train the v13 reflection-tied grid from its packed, already-folded parameters.

Grid()(uint8_NHWC) -> float32[N,H-14,W-8,5].  The head is layer 6.
Grid(last=2, parts='affine') tunes the final convolution and head scales/biases.
Grid(last=1, parts='bias') tunes the head biases except the horizontal offset.
Set qat=False for a continuous forward pass. export() always quantizes.
The result of export() is just the rANS-encoded stage, with variable length.
"""
from pathlib import Path
import runpy

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
_codec = runpy.run_path(str(ROOT / 'train/entropy7.py'))
encode, decode = _codec['encode'], _codec['decode']
mirror = [0, 7, 6, 5, 4, 3, 2, 1, 8, 9, 10, 11, 12, 13, 14]
_DILATION = (1, 1, 1, 2, 2)


def _ste(x, quantized):
    """Use exactly the encoded value in forward and unit derivative in backward."""
    return quantized.detach() + (x - x.detach())


def _head_tag(step):
    return (128 + 16 * step.double().clamp_min(2.0 ** -8).log2()).round().clamp(0, 255)


class _Layer(nn.Module):
    def __init__(self, codes, scale, bias, head=False):
        super().__init__()
        self.head = head
        # Master weights are in the units of the effective convolution, not
        # integer codes. A fixed reference step decouples code and gain updates.
        s = torch.as_tensor(scale, dtype=torch.float32).clone()
        self.register_buffer('unit', torch.where(s != 0, s.abs(), torch.ones_like(s)))
        self.weight = nn.Parameter(torch.as_tensor(codes, dtype=torch.float32) * self.unit[:, None, None, None])
        self.scale = nn.Parameter(s)
        self.bias = nn.Parameter(torch.as_tensor(bias, dtype=torch.float32).clone())

    def codes(self, quantize):
        x = self.weight / self.unit[:, None, None, None]
        if not quantize:
            return x
        k = 7 if self.head else 3
        x = x.clamp(-k-1, k)
        return _ste(x, x.round())

    def forward(self, qat):
        q = self.codes(qat)
        s, b = self.scale, self.bias
        if qat and self.head:
            # JS multiplies a double exp2 scale by the integer before storing f32.
            s = _ste(s.double(), torch.exp2((_head_tag(s) - 128) / 16))
            b = _ste(b, (b * 48).round().clamp(-128, 127) / 48)
        elif qat:
            s = _ste(s, s.half().float())
            b = _ste(b, b.half().float())
        return (q * s[:, None, None, None]).float(), b


class Grid(nn.Module):
    def __init__(self, stage=None, *, qat=True, last=6, parts='all'):
        super().__init__()
        if stage is None:
            # The frozen v13 release is authoritative even if stage.bin is later replaced.
            blob = (ROOT / 'release/vision-5k-v13.bin').read_bytes()
        else:
            blob = Path(stage).read_bytes() if isinstance(stage, (Path, str)) else bytes(stage)
        raw = decode(blob)
        if len(raw) != 2035 or not blob.startswith(encode(raw)):
            raise ValueError('Expected a canonical v13 rANS stage')
        self.register_buffer('shift', torch.tensor([44.]*8 + [137,115,142,124,94,128,90]))
        self.register_buffer('scale', torch.tensor([37.]*8 + [42,64,54,45,60,64,81]))
        self.register_buffer('mirror', torch.tensor(mirror))
        self.register_buffer('swap', torch.arange(16) ^ 8)
        self.register_buffer('sign', torch.tensor([1., -1., 1., 1., 1.]))
        self.register_buffer('bias_mask', torch.tensor([1., 0., 1., 1., 1.]))

        packed = np.frombuffer(raw, dtype='u1')
        codes = np.unpackbits(packed[:1845], bitorder='little').reshape(-1,3) @ [1,2,-4]
        affine = np.frombuffer(raw,'<f2',80,1845).reshape(5,8,2).astype('f')
        self.layers = nn.ModuleList()
        start = 0
        for i in range(5):
            shape = (8, 15 if i == 0 else 16, 3, 1 if i == 4 else 3)
            stop = start + int(np.prod(shape))
            self.layers.append(_Layer(codes[start:stop].reshape(shape), *affine[i].T))
            start = stop
        assert start == len(codes) == 4920
        nibbles = packed[2005:2025]
        q = np.stack((nibbles & 15, nibbles >> 4), axis=1).astype('i1')
        q[q >= 8] -= 16
        steps = np.exp2((packed[2025:2030].astype('d') - 128) / 16)
        bias = packed[2030:].view('i1').astype('f') / 48
        if bias[1] != 0:
            raise ValueError('Horizontal offsets require zero bias')
        self.head = _Layer(q.reshape(5,8,1,1), steps, bias, head=True)
        self.configure(last=last, parts=parts, qat=qat)

    def configure(self, last=6, parts='all', qat=None):
        """Set the trainable suffix. last=0 freezes all. Rebuild the optimizer after changing."""
        kinds = {'all': ('weight','scale','bias'), 'affine': ('scale','bias'),
                 'weight': ('weight',), 'bias': ('bias',), 'scale': ('scale',)}
        if parts not in kinds or last not in range(7):
            raise ValueError('last must be 0..6 and parts one of '+', '.join(kinds))
        if qat is not None:
            self.qat = bool(qat)
        for i, layer in enumerate([*self.layers, self.head]):
            for name, p in layer.named_parameters():
                p.requires_grad_(i >= 6-last and name in kinds[parts])
                p.grad = None
        return self

    def forward(self, x, features=False):
        if x.ndim != 4 or x.shape[-1] != 15 or x.shape[1] < 15 or x.shape[2] < 9:
            raise ValueError('Expected NHWC raw grid with H >= 15, W >= 9 and 15 channels')
        x = ((x.float()-self.shift)/self.scale).permute(0,3,1,2)
        for i, (layer, d) in enumerate(zip(self.layers, _DILATION)):
            w,b = layer(self.qat)
            reflected = w.index_select(1, self.swap if i else self.mirror).flip(3)
            x = F.silu(F.conv2d(x, torch.cat((w,reflected)), b.repeat(2), dilation=(d,1)))
        w,b = self.head(self.qat)
        full = torch.cat((w, w * self.sign[:,None,None,None]), dim=1)
        z = F.conv2d(x, full, b * self.bias_mask).permute(0,2,3,1)
        if features:
            return z, x.permute(0,2,3,1)
        return z

    @torch.no_grad()
    def export(self):
        """Return encoded stage bytes, excluding the post-classifier and settings."""
        if any(not p.isfinite().all().item() for p in self.parameters()):
            raise ValueError('Non-finite model parameters')
        q = torch.cat([layer.codes(True).flatten() for layer in self.layers]).cpu().numpy().astype('i1')
        bits = np.packbits(((q[:,None] >> np.arange(3)) & 1).ravel(), bitorder='little')
        affine = torch.stack([torch.stack((u.scale,u.bias),1) for u in self.layers]).half()
        if not affine.isfinite().all().item():
            raise ValueError('Convolution affine values overflow FP16')
        h = self.head
        q = h.codes(True).flatten().cpu().numpy().astype('i1') & 15
        head = (q[::2] | (q[1::2] << 4)).astype('u1')
        tag = _head_tag(h.scale).cpu().numpy().astype('u1')
        bias = ((h.bias*self.bias_mask)*48).round().clamp(-128,127).cpu().numpy().astype('i1')
        raw = b''.join((bits.tobytes(), affine.cpu().numpy().astype('<f2').tobytes(),
                        head.tobytes(), tag.tobytes(), bias.tobytes()))
        result = encode(raw)
        if len(raw) != 2035 or decode(result) != raw:
            raise RuntimeError('Invalid stage round trip')
        return result
