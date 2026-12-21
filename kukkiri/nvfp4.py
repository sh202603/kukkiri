"""Converts a kiyo-ltx transformer to NVFP4 (4-bit) weights, for GPUs with an FP4 matrix product (RTX 50 series).

Eight linear layers per transformer block become NVFP4; everything else stays as it is. The model's adapter is merged
at the chosen strength before quantizing, the way kukkiri merges it into the int8 weights at start, so one file serves
one model at one --ltx-strength. Needs the comfy-kitchen package.

  weight          U8  [out, in/2]                           two FP4 values per byte
  weight_scale    U8  [roundup(out, 128), roundup(in/16, 4)]  an FP8 scale per 16 values, in cuBLAS's tile layout
  weight_scale_2  F32 [1]                                   the scale of the whole tensor
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch

LAYERS = ("attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_out.0", "attn2.to_q", "attn2.to_out.0", "ff.net.0.proj", "ff.net.2")
_SIZES = {"U8": 1, "I8": 1, "BOOL": 1, "BF16": 2, "F16": 2, "F32": 4, "I32": 4, "I64": 8}


def _roundup(n: int, m: int) -> int:
    return -(-n // m) * m


class _Tensors:

    def __init__(self, path: Path, device: str) -> None:
        from kukkiri.ltx import _header

        self.f, self.device = open(path, "rb"), device
        self.table, self.meta, self.base = _header(self.f)

    def raw(self, name: str) -> bytearray:
        a, b = self.table[name]["data_offsets"]
        self.f.seek(self.base + a)
        return bytearray(self.f.read(b - a))

    def get(self, name: str) -> torch.Tensor:
        from kukkiri.ltx import _DTYPES

        info = self.table[name]
        return torch.frombuffer(self.raw(name), dtype=_DTYPES[info["dtype"]]).reshape(info["shape"]).to(self.device)


def convert(weights_dir: Path, version: str, strength: float = 1.0, device: str | None = None, log=print) -> Path:
    import comfy_kitchen as ck

    from kukkiri.ltx import NVFP4_MAX, PREFIX, nvfp4_name
    from kukkiri.weights import adapter_extra, lora_path, ltx_paths

    weights_dir = Path(weights_dir)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    extra = adapter_extra(version, strength)
    paths = [ltx_paths(weights_dir, version)[0]] + ([lora_path(weights_dir, version)] if extra else [])
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing: kukkiri download-weights --model kiyo-{version} gets the model")
    src = _Tensors(paths[0], device)
    lora = _Tensors(paths[1], device) if extra else None
    dst = weights_dir / nvfp4_name(version, strength)

    adapted = {}
    if lora is not None:
        for key in lora.table:
            if key.endswith(".lora_A.weight"):
                adapted[PREFIX + key.removeprefix("diffusion_model.").removesuffix(".lora_A.weight")] = key
        if not adapted or any(f"{name}.weight" not in src.table for name in adapted):
            raise RuntimeError(f"the adapter {paths[1].name} does not fit this model")
    scaled = {k.removesuffix(".weight_scale") for k in src.table if k.endswith(".weight_scale")}
    targets = {n for n in scaled if ".transformer_blocks." in n and n.endswith(tuple("." + s for s in LAYERS))}
    if not targets or len(targets) % len(LAYERS):
        raise RuntimeError(f"{paths[0].name} does not look like a kiyo-ltx int8 transformer ({len(targets)} layers to convert)")

    plan, offset = [], 0
    for name, info in sorted(src.table.items(), key=lambda kv: kv[1]["data_offsets"][0]):
        layer, _, leaf = name.rpartition(".")
        if layer in targets and leaf in ("weight", "weight_scale"):
            out_f, in_f = src.table[f"{layer}.weight"]["shape"]
            if src.table[f"{layer}.weight"]["dtype"] != "I8" or in_f % 32 or out_f % 16:
                raise RuntimeError(f"{layer} cannot become NVFP4 ({out_f} x {in_f})")
            entries = [(name, "U8", [out_f, in_f // 2])] if leaf == "weight" else [
                (name, "U8", [_roundup(out_f, 128), _roundup(in_f // 16, 4)]), (f"{layer}.weight_scale_2", "F32", [1])]
        else:
            entries = [(name, info["dtype"], info["shape"])]
        for new_name, dtype, shape in entries:
            size = _SIZES[dtype]
            for n in shape:
                size *= n
            plan.append((new_name, name, {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}))
            offset += size
    header = {"__metadata__": dict(src.meta, quantization="nvfp4_w4a4+int8_w8a8", kukkiri_version=version,
                                   kukkiri_strength=f"{strength:g}")}
    header.update({new_name: entry for new_name, _, entry in plan})
    head = json.dumps(header, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 8)

    errors, cache = [], {}

    def made(layer: str) -> dict:
        if layer in cache:
            return cache[layer]
        cache.clear()
        w = src.get(f"{layer}.weight")
        dtype = w.dtype
        w = w.float() * src.get(f"{layer}.weight_scale")[:, None] if layer in scaled else w.float()
        if layer in adapted:
            a = adapted[layer]
            w = w + lora.get(a.replace("lora_A", "lora_B")).float() @ lora.get(a).float() * extra
        if layer in targets:
            w = w.contiguous()
            scale = (w.abs().amax() / NVFP4_MAX).reshape(1)
            q, block = ck.quantize_nvfp4(w, scale)
            back = ck.dequantize_nvfp4(q, scale, block, torch.float32)
            errors.append(float((back - w).norm() / w.norm()))
            cache[layer] = {"weight": q, "weight_scale": block.view(torch.uint8), "weight_scale_2": scale}
        elif layer in scaled:
            scale = w.abs().amax(1).clamp_min(1e-12) / 127.0
            cache[layer] = {"weight": (w / scale[:, None]).round().clamp(-127, 127).to(torch.int8), "weight_scale": scale}
        else:
            cache[layer] = {"weight": w.to(dtype)}
        return cache[layer]

    t0 = time.time()
    part = dst.with_name(dst.name + ".part")
    try:
        with open(part, "wb") as out:
            out.write(len(head).to_bytes(8, "little"))
            out.write(head)
            for new_name, old_name, entry in plan:
                layer, _, leaf = new_name.rpartition(".")
                if (layer in targets or layer in adapted) and leaf in ("weight", "weight_scale", "weight_scale_2"):
                    t = made(layer)[leaf].cpu().contiguous()
                    a, b = entry["data_offsets"]
                    if list(t.shape) != entry["shape"] or t.nbytes != b - a:
                        raise RuntimeError(f"{new_name} came out as {list(t.shape)}, not {entry['shape']}")
                    out.write((t.view(torch.uint8) if t.dtype == torch.bfloat16 else t).numpy().tobytes())
                else:
                    out.write(src.raw(old_name))
        os.replace(part, dst)
    finally:
        part.unlink(missing_ok=True)
    mean = sum(errors) / len(errors)
    log(f"{dst.name}: {len(targets)} layers to NVFP4" + (f", the adapter merged at {strength:g}" if adapted else "")
        + f", {time.time() - t0:.0f} s, {dst.stat().st_size / 1e9:.1f} GB, relative weight error {mean:.4f} "
        f"({min(errors):.4f} to {max(errors):.4f})")
    return dst
