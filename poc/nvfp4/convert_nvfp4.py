#!/usr/bin/env python3
"""Converts the kiyo-ltx transformer (int8) to an NVFP4 weight file. v1 as it is; v1.1 / v1.2 with the LoRA merged before quantizing.

  python convert_nvfp4.py --version ltx-v1.2 --src ltx-transformer.safetensors --lora ltx-v1.2-lora.safetensors --dst OUT.safetensors
  python convert_nvfp4.py --version ltx-v1   --src ltx-transformer.safetensors --dst OUT.safetensors

8 layers per block go to NVFP4 (384 in 48 blocks): to_q, to_k, to_v and to_out.0 of attn1,
to_q and to_out.0 of attn2, ff.net.0.proj and ff.net.2. The rest stay int8 (with the LoRA merged, if any, and requantized).
  weight          U8  [out, in/2]   two FP4 values per byte
  weight_scale    U8  [roundup(out,128), roundup(in/16,4)]  FP8 scale per 16 values (cuBLAS tile layout)
  weight_scale_2  F32 [1]           scale of the whole tensor
"""
import argparse
import json
import time
from pathlib import Path

import comfy_kitchen as ck
import torch

p = argparse.ArgumentParser()
p.add_argument("--version", required=True, choices=("ltx-v1", "ltx-v1.1", "ltx-v1.2"))
p.add_argument("--src", required=True)
p.add_argument("--lora")
p.add_argument("--dst", required=True)
p.add_argument("--device", default="cuda")
args = p.parse_args()
if (args.version != "ltx-v1") != bool(args.lora):
    p.error("--lora is required for ltx-v1.1 / ltx-v1.2 and not used for ltx-v1")
if Path(args.dst).exists():
    p.error(f"{args.dst} already exists and is not overwritten; delete it or pick another name")

LAYERS = ("attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_out.0", "attn2.to_q", "attn2.to_out.0", "ff.net.0.proj", "ff.net.2")
PREFIX = "model.diffusion_model."
SIZES = {"U8": 1, "I8": 1, "BOOL": 1, "BF16": 2, "F16": 2, "F32": 4, "I32": 4, "I64": 8}
DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "I8": torch.int8}
dev = args.device


def roundup(n, m):
    return -(-n // m) * m


class Tensors:
    def __init__(self, path):
        self.f = open(path, "rb")
        n = int.from_bytes(self.f.read(8), "little")
        self.table = json.loads(self.f.read(n))
        self.meta = self.table.pop("__metadata__", None) or {}
        self.base = 8 + n

    def raw(self, name):
        a, b = self.table[name]["data_offsets"]
        self.f.seek(self.base + a)
        return bytearray(self.f.read(b - a))

    def get(self, name):
        i = self.table[name]
        return torch.frombuffer(self.raw(name), dtype=DTYPES[i["dtype"]]).reshape(i["shape"]).to(dev)


src = Tensors(args.src)
header = src.table
lora = Tensors(args.lora) if args.lora else None
adapted = {}
if lora:
    for k in lora.table:
        if k.endswith(".lora_A.weight"):
            adapted[PREFIX + k.removeprefix("diffusion_model.").removesuffix(".lora_A.weight")] = k
    missing = [n for n in adapted if n + ".weight" not in header]
    assert adapted and not missing, f"the LoRA does not match this transformer: {missing[:3]}"

scaled = {k.removesuffix(".weight_scale") for k in header if k.endswith(".weight_scale")}
targets = {n for n in scaled if ".transformer_blocks." in n and n.endswith(tuple("." + s for s in LAYERS))}
assert len(targets) == 384, f"expected 384 layers to convert, found {len(targets)}"

order = sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0])
plan, off = [], 0
for name, info in order:
    layer, _, leaf = name.rpartition(".")
    if layer in targets and leaf in ("weight", "weight_scale"):
        out_f, in_f = header[layer + ".weight"]["shape"]
        assert header[layer + ".weight"]["dtype"] == "I8" and in_f % 32 == 0 and out_f % 16 == 0, layer
        entries = [(name, "U8", [out_f, in_f // 2])] if leaf == "weight" else [
            (name, "U8", [roundup(out_f, 128), roundup(in_f // 16, 4)]), (layer + ".weight_scale_2", "F32", [1])]
    else:
        entries = [(name, info["dtype"], info["shape"])]
    for ename, dtype, shape in entries:
        size = SIZES[dtype]
        for s in shape:
            size *= s
        plan.append((ename, shape, off, off + size, name))
        header_entry = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + size]}
        plan[-1] += (header_entry,)
        off += size
new_header = {"__metadata__": dict(src.meta, quantization="nvfp4_w4a4+int8_w8a8", kukkiri_version=args.version)}
new_header.update({e[0]: e[5] for e in plan})
hbytes = json.dumps(new_header, separators=(",", ":")).encode()
hbytes += b" " * (-len(hbytes) % 8)

errs, cache = [], {}


def made(layer):
    """The layer's new tensors. A LoRA is merged in float32 with the same formula as kukkiri's _merge_pair, then quantized."""
    if layer in cache:
        return cache[layer]
    cache.clear()
    w = src.get(layer + ".weight")
    if layer in scaled:
        w = w.float() * src.get(layer + ".weight_scale")[:, None]
    dtype = w.dtype
    w = w.float()
    if layer in adapted:
        a = adapted[layer]
        w = w + lora.get(a.replace("lora_A", "lora_B")).float() @ lora.get(a).float()
    if layer in targets:
        w = w.contiguous()
        scale = (w.abs().amax() / (448.0 * 6.0)).reshape(1)
        q, block = ck.quantize_nvfp4(w, scale)
        back = ck.dequantize_nvfp4(q, scale, block, torch.float32)
        errs.append((".".join(layer.split(".")[4:]), float((back - w).norm() / w.norm()), float((w * back).sum() / (w * w).sum())))
        cache[layer] = {"weight": q, "weight_scale": block.view(torch.uint8), "weight_scale_2": scale}
    elif layer in scaled:
        scale = w.abs().amax(1).clamp_min(1e-12) / 127.0
        cache[layer] = {"weight": (w / scale[:, None]).round().clamp(-127, 127).to(torch.int8), "weight_scale": scale}
    else:
        cache[layer] = {"weight": w.to(dtype)}
    return cache[layer]


t0 = time.time()
part = Path(args.dst + ".part")  # renamed at the end, so an interrupted file is never taken for a finished one
with open(part, "wb") as dst:
    dst.write(len(hbytes).to_bytes(8, "little"))
    dst.write(hbytes)
    for ename, shape, a, b, src_name, _ in plan:
        layer, _, leaf = ename.rpartition(".")
        if (layer in targets or layer in adapted) and leaf in ("weight", "weight_scale", "weight_scale_2"):
            t = made(layer)[leaf].cpu().contiguous()
            assert list(t.shape) == shape and t.nbytes == b - a, (ename, t.shape, shape)
            dst.write((t.view(torch.uint8) if t.dtype == torch.bfloat16 else t).numpy().tobytes())
        else:
            dst.write(src.raw(src_name))
    assert dst.tell() == 8 + len(hbytes) + off
part.rename(args.dst)

e = torch.tensor([x[1] for x in errs])
print(f"{args.version}: {len(targets)} layers to NVFP4, LoRA merged into {len(adapted)}, {time.time() - t0:.0f} s, "
      f"{Path(args.dst).stat().st_size} bytes (source {Path(args.src).stat().st_size})")
print(f"relative weight error (before and after quantizing, Frobenius): mean {e.mean():.4f}, min {e.min():.4f}, max {e.max():.4f}")
for k in LAYERS:
    v = torch.tensor([x[1:] for x in errs if x[0] == k])
    print(f"  {k}: relative error mean {v[:, 0].mean():.4f} max {v[:, 0].max():.4f} | gain mean {v[:, 1].mean():.5f}")
