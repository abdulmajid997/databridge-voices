"""Turns MIST-TTS-Mini into three small ONNX files for the phone test app.

talk.onnx  the text/speech transformer, one step at a time with its memory passed in and out
flow.onnx  turns the transformer's answer into one 80 ms piece of sound code
sound.onnx turns the sound codes into audio
"""
import math
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from torch import nn

from pocket_tts.modules import conv
from pocket_tts.modules.rope import apply_rope


def transformer(tr, x, past, context=None):
    """pocket-tts' streaming transformer with the memory as a plain tensor [layers*2, batch, heads, time, dim]."""
    old, new = 0 if past is None else past.shape[3], x.shape[1]
    pos_q = old + torch.arange(new)
    delta = pos_q[:, None] - torch.arange(old + new)[None, :]
    mask = delta >= 0
    if context is not None:
        mask = mask & (delta < context)
    present = []
    for i, layer in enumerate(tr.layers):
        a = layer.self_attn
        b, t = x.shape[0], x.shape[1]
        p = a.in_proj(layer.norm1(x))
        q = p[..., : a.attn_dim].reshape(b, t, a.num_heads, a.dim_per_head)
        kv = p[..., a.attn_dim:].reshape(b, t, 2, a.num_kv_heads, a.dim_per_head)
        q, k = apply_rope(q, kv[:, :, 0], offset=old, max_period=a.rope.max_period)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), kv[:, :, 1].transpose(1, 2)
        if past is not None:
            k = torch.cat([past[2 * i], k], 2)
            v = torch.cat([past[2 * i + 1], v], 2)
            present += [k, v]
        groups = a.num_heads // a.num_kv_heads
        kk, vv = (k, v) if groups == 1 else (k.repeat_interleave(groups, 1), v.repeat_interleave(groups, 1))
        w = torch.matmul(q, kk.transpose(2, 3)) / math.sqrt(a.dim_per_head)
        w = torch.softmax(w.masked_fill(~mask, float("-inf")), -1)
        out = torch.matmul(w, vv).transpose(1, 2).reshape(b, t, a.attn_dim)
        x = x + layer.layer_scale_1(a.out_proj(out))
        x = layer._ff_block(x)
    return x, torch.stack(present) if present else None


def plain_convtr(self, x, model_state=None):
    """A first-and-only chunk of the streaming transposed convolution: drop the unfinished tail."""
    y = self.convtr(x)
    tail = self.convtr.kernel_size[0] - self.convtr.stride[0]
    return y[..., : y.shape[-1] - tail] if tail > 0 else y


class Talk(nn.Module):
    def __init__(self, fl):
        super().__init__()
        self.fl = fl

    def forward(self, x, past):
        y, present = transformer(self.fl.transformer, x, past)
        return self.fl.out_norm(y)[:, -1], present


class Flow(nn.Module):
    def __init__(self, fl):
        super().__init__()
        self.fl = fl
        with torch.no_grad():  # the two times are always 0 and 1, so work them out once
            when = [emb(torch.full((1, 1), float(t))) for emb, t in zip(fl.flow_net.time_embed, (0, 1))]
            self.register_buffer("when", sum(when) / len(when))

    def forward(self, z, noise):
        net = self.fl.flow_net
        x, y = net.input_proj(noise), net.cond_embed(z) + self.when
        for block in net.res_blocks:
            x = block(x, y)
        latent = noise + net.final_layer(x, y)
        return latent, self.fl.out_eos(z), self.fl.input_linear(latent[:, None])


class Sound(nn.Module):
    def __init__(self, fl, mimi):
        super().__init__()
        self.fl, self.mimi = fl, mimi

    def forward(self, latents):
        m = self.mimi
        x = m.quantizer((latents * self.fl.emb_std + self.fl.emb_mean).transpose(1, 2))
        x = m.upsample(x, None)
        d = m.decoder_transformer
        x = x.transpose(1, 2)
        if d.input_proj is not None:
            x = d.input_proj(x)
        x, _ = transformer(d.transformer, x, None, d.transformer.layers[0].self_attn.context)
        x = d.output_projs[0](x).transpose(1, 2)
        return m.decoder(x, None)[:, 0]


def empty_past(fl):
    a = fl.transformer.layers[0].self_attn
    return torch.zeros(len(fl.transformer.layers) * 2, 1, a.num_kv_heads, 0, a.dim_per_head)


def export(fl, mimi, out):
    streaming = conv.StreamingConvTranspose1d.forward
    conv.StreamingConvTranspose1d.forward = plain_convtr
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    past = empty_past(fl)
    dim = fl.dim
    some_past = torch.zeros(*past.shape[:3], 3, past.shape[4])
    jobs = [
        ("talk", Talk(fl), (torch.randn(1, 5, dim), some_past), ["x", "past"], ["z", "present"],
         {"x": {1: "new"}, "past": {3: "old"}, "present": {3: "all"}}),
        ("flow", Flow(fl), (torch.randn(1, dim), torch.randn(1, fl.ldim)), ["z", "noise"], ["latent", "eos", "next"], {}),
        ("sound", Sound(fl, mimi), (torch.randn(1, 7, fl.ldim),), ["latents"], ["audio"],
         {"latents": {1: "frames"}, "audio": {1: "samples"}}),
    ]
    for name, mod, args, ins, outs, axes in jobs:
        torch.onnx.export(mod.eval(), args, str(out / f"{name}.onnx"), input_names=ins, output_names=outs,
                          dynamic_axes=axes, opset_version=17, dynamo=False)
    conv.StreamingConvTranspose1d.forward = streaming


@torch.no_grad()
def check(fl, mimi, out):
    """The ONNX files must give the same numbers as PyTorch, at sizes other than the ones used to export."""
    def run(name, **feed):
        s = ort.InferenceSession(str(Path(out) / f"{name}.onnx"), providers=["CPUExecutionProvider"])
        return [torch.from_numpy(r) for r in s.run(None, {k: v.numpy() for k, v in feed.items()})]

    def close(name, a, b):
        err = float((a - b).abs().max())
        print(f"{name}: biggest difference {err:.6f}")
        assert a.shape == b.shape and err < 2e-2 * max(1.0, float(b.abs().max())), name

    from pocket_tts.modules.stateful_module import init_states, increment_steps
    for top in (fl, mimi):
        for name, module in top.named_modules():
            module._module_absolute_name = name
    past = empty_past(fl)
    state = init_states(fl, 1, 64)
    for i, n in enumerate((11, 1, 1)):
        x = torch.randn(1, n, fl.dim)
        want = fl.out_norm(fl.transformer(x, state))[:, -1]
        increment_steps(fl, state, increment=n)
        z, past = run("talk", x=x, past=past)
        close(f"talk step {i}", z, want)
    noise = torch.randn(1, fl.ldim)
    z = torch.randn(1, fl.dim)
    latent, eos, _ = run("flow", z=z, noise=noise)
    close("flow", latent, noise + fl.flow_net(z, noise[..., :1] * 0, noise[..., :1] * 0 + 1, noise))
    close("end", eos, fl.out_eos(z))
    for frames in (3, 40, 300):
        lat = torch.randn(1, frames, fl.ldim)
        st = init_states(mimi, 1, (frames + 8) * round(mimi.encoder_frame_rate / mimi.frame_rate))
        want = mimi.decode_from_latent(lat * fl.emb_std + fl.emb_mean, st)[:, 0]
        close(f"sound {frames}", run("sound", latents=lat)[0], want)


def shrink(out):
    """Whole numbers instead of decimals for the two biggest parts: about 4 times smaller, faster on a phone."""
    from onnxruntime.quantization import QuantType, quantize_dynamic
    for name in ("talk", "flow"):
        full = Path(out) / f"{name}.onnx"
        small = Path(out) / f"{name}.small.onnx"
        quantize_dynamic(str(full), str(small), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"],
                         per_channel=True)
        small.replace(full)
