from __future__ import annotations

import gc
import json
import logging
import os
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

logger = logging.getLogger(__name__)

PREFIX = "model.diffusion_model."
SIGMAS = (1.0, 0.725, 0.0)
FPS = 30.0
SEED = 42
LEAD_STRENGTH = 0.85


class Int8Linear(torch.nn.Module):

    def __init__(self, in_features: int, out_features: int, bias: bool) -> None:
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.register_buffer("weight", torch.empty(out_features, in_features, dtype=torch.int8))
        self.register_buffer("weight_scale", torch.empty(out_features, dtype=torch.float32))
        self.bias = torch.nn.Parameter(torch.empty(out_features, dtype=torch.bfloat16), False) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rows = x.reshape(-1, x.shape[-1])
        if rows.shape[0] <= 16:
            y = rows.float() @ (self.weight.float() * self.weight_scale[:, None]).t()
        else:
            s = rows.abs().amax(-1, keepdim=True).float().clamp_min(1e-8) / 127.0
            q = (rows.float() / s).round().clamp(-127, 127).to(torch.int8)
            y = torch._int_mm(q, self.weight.t()).float() * s * self.weight_scale
        y = y.to(x.dtype)
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*x.shape[:-1], self.out_features)


_DTYPES = {"I8": torch.int8, "U8": torch.uint8, "BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32,
           "I32": torch.int32, "I64": torch.int64, "BOOL": torch.bool}


def _header(f) -> tuple[dict, dict, int]:
    n = int.from_bytes(f.read(8), "little")
    header = json.loads(f.read(n))
    return header, header.pop("__metadata__", None) or {}, 8 + n


_PIN = []


def _pin_budget() -> int:
    if not _PIN:
        from kukkiri import health

        env = os.environ.get("KUKKIRI_PIN_GB")
        avail, total = health.ram_bytes()
        if env:
            _PIN.append(int(float(env) * 2**30))
        elif os.environ.get("KUKKIRI_LOW_RAM") != "1" or avail is None or total is None:
            _PIN.append(1 << 62)
        else:
            _PIN.append(max(0, min(avail - 8 * 2**30, total // 2)))
        from kukkiri import limits

        cap = limits.ram_pin_budget()
        if cap is not None and not env:
            _PIN[0] = min(_PIN[0], cap)
    return _PIN[0]


class _HostPark:

    RESERVE = 3 * 2**29

    def __init__(self) -> None:
        self.pin, self.bytes, self.reserve = True, 0, None

    def __call__(self, t: torch.Tensor) -> torch.Tensor:
        from kukkiri import health

        if not self.pin:
            return t
        if health.pinned["bytes"] + t.nbytes > _pin_budget():
            if os.environ.get("KUKKIRI_LOW_RAM") == "1":
                why = "Low RAM mode"
            elif os.environ.get("KUKKIRI_PIN_GB"):
                why = "KUKKIRI_PIN_GB"
            else:
                why = "RAM limit"
            health.pinned["refused"] = f"{why}: the rest in ordinary RAM"
            return t
        try:
            if self.reserve is None:
                self.reserve = torch.empty(self.RESERVE, dtype=torch.uint8).pin_memory()
            pinned = t.pin_memory()
            self.bytes += t.nbytes
            from kukkiri import health

            health.pinned["bytes"] += t.nbytes
            return pinned
        except RuntimeError as e:
            self.pin = False
            from kukkiri import health

            health.pinned["refused"] = "Windows refused more"
            self.release()
            try:
                torch.zeros(1, device="cuda").add_(1)
            except RuntimeError:
                pass
            logger.warning(f"kiyo-ltx: no more pinned memory after {self.bytes / 2**30:.1f} GB, the rest uses ordinary "
                           f"memory (slower): {str(e).splitlines()[0]}")
            return t

    def release(self) -> None:
        self.reserve = None
        torch._C._host_emptyCache()


def _read_to_device(path: Path, device: torch.device, on_host=lambda name: False) -> dict[str, torch.Tensor]:
    out, park = {}, _HostPark()
    with open(path, "rb") as f:
        header, _, base = _header(f)
        for name, info in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0]):
            a, b = info["data_offsets"]
            f.seek(base + a)
            buf = bytearray(f.read(b - a))
            t = torch.frombuffer(buf, dtype=_DTYPES[info["dtype"]]) if b > a else torch.empty(0, dtype=_DTYPES[info["dtype"]])
            t = t.reshape(info["shape"])
            out[name] = park(t) if on_host(name) else t.to(device)
            del buf, t
    park.release()
    return out


class _Prefetch:

    SLOTS = 2

    def __init__(self, parked: list, device: torch.device) -> None:
        self.parked, self.device = parked, device
        self.stream = torch.cuda.Stream(device)
        self.slots = None
        self.copied: list = [None] * self.SLOTS
        self.used: list = [None] * self.SLOTS
        self.staged: dict[int, int] = {}

    @staticmethod
    def fits(parked: list) -> bool:
        layout = [(cpu.shape, cpu.dtype) for _, cpu in parked[0]]
        return all([(cpu.shape, cpu.dtype) for _, cpu in p] == layout for p in parked)

    def _fetch(self, i: int) -> None:
        s = i % self.SLOTS
        if self.used[s] is not None:
            self.stream.wait_event(self.used[s])
        with torch.cuda.stream(self.stream):
            for gpu, (_, cpu) in zip(self.slots[s], self.parked[i]):
                gpu.copy_(cpu, non_blocking=True)
        self.copied[s] = torch.cuda.Event()
        self.copied[s].record(self.stream)
        self.staged[i] = s

    def load(self, i: int) -> None:
        if i == 0 or self.slots is None:
            self.staged.clear()
            if self.slots is None:
                self.slots = [[torch.empty(cpu.shape, dtype=cpu.dtype, device=self.device) for _, cpu in self.parked[0]]
                              for _ in range(self.SLOTS)]
                for gpu in (g for slot in self.slots for g in slot):
                    gpu.record_stream(self.stream)
            start = torch.cuda.Event()
            start.record(torch.cuda.current_stream(self.device))
            self.used = [start] * self.SLOTS
        if i not in self.staged:
            self._fetch(i)
        s = self.staged.pop(i)
        torch.cuda.current_stream(self.device).wait_event(self.copied[s])
        for (t, _), gpu in zip(self.parked[i], self.slots[s]):
            t.data = gpu
        if i + 1 < len(self.parked):
            self._fetch(i + 1)

    def unload(self, i: int) -> None:
        s = i % self.SLOTS
        self.used[s] = torch.cuda.Event()
        self.used[s].record(torch.cuda.current_stream(self.device))
        for t, cpu in self.parked[i]:
            t.data = cpu
        if i + 1 == len(self.parked):
            self.slots = None
            self.staged.clear()


def _stream_blocks(blocks: torch.nn.ModuleList, keep: int, device: torch.device) -> None:
    park = _HostPark()
    streamed = []
    for block in list(blocks)[keep:]:
        tensors = list(block.parameters()) + list(block.buffers())
        parked = [(t, t.data if t.device.type == "cpu" else park(t.data.to("cpu"))) for t in tensors]
        for t, cpu in parked:
            t.data = cpu
        streamed.append((block, parked))
    ahead = None
    if os.environ.get("KUKKIRI_LTX_PREFETCH", "1") != "0" and device.type == "cuda" and streamed:
        if not all(cpu.is_pinned() for _, p in streamed for _, cpu in p):
            pass
        elif _Prefetch.fits([p for _, p in streamed]):
            ahead = _Prefetch([p for _, p in streamed], device)
        else:
            logger.warning("kiyo-ltx: the streamed blocks differ in layout, copying them without prefetch")
    for i, (block, parked) in enumerate(streamed):
        if ahead is not None:
            block.register_forward_pre_hook(lambda _mod, _args, i=i: ahead.load(i))
            block.register_forward_hook(lambda _mod, _args, _out, i=i: ahead.unload(i))
            continue

        def load(_mod, _args, parked=parked):
            for t, cpu in parked:
                t.data = cpu.to(device, non_blocking=True)

        def unload(_mod, _args, _out, parked=parked):
            for t, cpu in parked:
                t.data = cpu

        block.register_forward_pre_hook(load)
        block.register_forward_hook(unload)
    park.release()
    torch.cuda.empty_cache()


def _load_transformer(path: Path, device: torch.device, keep: int | None = None) -> torch.nn.Module:
    from ltx_core.model.transformer import LTXVideoOnlyModelConfigurator
    from ltx_core.model.transformer.model import X0Model

    with open(path, "rb") as f:
        meta = _header(f)[1]
    with torch.device("meta"):
        model = LTXVideoOnlyModelConfigurator.from_metadata({"config": json.loads(meta["config"])})
    def on_host(name: str) -> bool:
        parts = name.removeprefix(PREFIX).split(".")
        return keep is not None and parts[0] == "transformer_blocks" and int(parts[1]) >= keep

    state = {k.removeprefix(PREFIX): v for k, v in _read_to_device(path, device, on_host).items()}
    for name, mod in list(model.named_modules()):
        if isinstance(mod, torch.nn.Linear) and f"{name}.weight_scale" in state:
            parent, _, child = name.rpartition(".")
            with torch.device("meta"):
                q = Int8Linear(mod.in_features, mod.out_features, mod.bias is not None)
            setattr(model.get_submodule(parent), child, q)
    model.load_state_dict(state, strict=True, assign=True)
    for t in list(model.parameters()) + list(model.buffers()):
        if t.is_meta:
            raise RuntimeError("transformer tensor missing from the weights file")
    return X0Model(model).eval()


FP16_ENCODER_FP32_FROM = 5


def _fp32_norms(module: torch.nn.Module) -> None:
    for m in module.modules():
        if "norm" in type(m).__name__.lower():
            m.float()
            m.forward = (lambda f: lambda x, *a, **k: f(x.float(), *a, **k).to(x.dtype))(m.forward)


def _fp16_vae(encoder: torch.nn.Module, decoder: torch.nn.Module) -> None:
    _fp32_norms(encoder)
    _fp32_norms(decoder)
    for i, b in enumerate(encoder.down_blocks):
        if i >= FP16_ENCODER_FP32_FROM:
            b.float()
            if i == FP16_ENCODER_FP32_FROM:
                b.register_forward_pre_hook(lambda m, a: tuple(t.float() if torch.is_tensor(t) else t for t in a))
    for name in ("per_channel_statistics", "conv_norm_out", "conv_act", "conv_out"):
        getattr(encoder, name).float()


# an empty op that claims to write its argument: put behind a residual block of the VAE, it makes torch.compile
# write the block's output (input + branch) into a tensor of its own there. Left alone, the compiled code fuses
# that add into the next kernel together with the conv's bias, the norm and SiLU, and that kernel writes a float32
# tensor of the whole layer (0.76 GB at the decoder's last stage) next to the bf16 ones
@torch.library.custom_op("kukkiri::materialize_", mutates_args=("x",))
def _materialize(x: torch.Tensor) -> None:
    return None


@_materialize.register_fake
def _materialize_fake(x):
    return None


def _materialize_res_blocks(*modules: torch.nn.Module) -> None:
    from ltx_core.model.video_vae.resnet import ResnetBlock3D

    def wrap(forward):
        def call(*args, **kwargs):
            y = forward(*args, **kwargs)
            _materialize(y)
            return y

        return call

    for module in modules:
        for m in module.modules():
            if isinstance(m, ResnetBlock3D):
                m.forward = wrap(m.forward)


def _fp16_attention(module: torch.nn.Module) -> None:

    def half(fn):
        def call(q, k, v, heads, *mask):
            m = tuple(x.half() if torch.is_tensor(x) and x.is_floating_point() else x for x in mask)
            return fn(q.half(), k.half(), v.half(), heads, *m).to(q.dtype)

        return call

    for m in module.modules():
        for name in ("attention_function", "masked_attention_function"):
            if callable(getattr(m, name, None)):
                setattr(m, name, half(getattr(m, name)))


def _kitchen_attention(module: torch.nn.Module) -> bool:
    try:
        import comfy_kitchen
    except ImportError:
        return False
    if not comfy_kitchen.int8_attention_is_available():
        return False

    def call(q, k, v, heads):
        b, _, d = q.shape
        q, k, v = (t.view(b, -1, heads, d // heads).transpose(1, 2) for t in (q, k, v))
        return comfy_kitchen.int8_attention(q, k, v).transpose(1, 2).reshape(b, -1, d)

    for name, m in module.named_modules():
        if name.endswith(".attn1") and callable(getattr(m, "attention_function", None)):
            m.attention_function = call
    return True


def pad_len(n: int) -> int:
    return 8 * -(-(n - 1) // 8) + 1


class LtxRestorer:
    canvas = 512

    def __init__(self, weights_dir: str | Path, device: str = "cuda", compile: bool = True,
                 resident_blocks: int | None = None) -> None:
        from ltx_core.model.video_vae.memory_efficient_decode import disable_memory_efficient_decode
        from ltx_pipelines.utils.blocks import ImageConditioner, VideoDecoder

        from kukkiri.weights import ltx_paths

        tr, vae, prompt = ltx_paths(Path(weights_dir))
        from kukkiri import health

        health.pinned.update(bytes=0, refused="")
        self.weights_dir, self.compiled, self.resident_blocks = weights_dir, compile, resident_blocks
        self.device, self.dtype = torch.device(device), torch.bfloat16
        older = torch.cuda.get_device_capability(self.device)[0] < 8
        self.vae_dtype = torch.float16 if older else self.dtype
        self.context = load_file(str(prompt))["video_encoding"].to(self.device, self.dtype)
        try:
            self.model = _load_transformer(tr, self.device, resident_blocks)
        except MemoryError as e:
            raise MemoryError("kiyo-ltx ran out of system memory: on this GPU it keeps part of the model in RAM (up to about "
                              "12 GB). Close other programs, or use kiyo-v4") from e
        self.encoder = ImageConditioner(str(vae), self.vae_dtype, self.device)._encoder_builder.build(
            device=self.device, dtype=self.vae_dtype
        ).eval()
        dec = VideoDecoder(str(vae), self.vae_dtype, self.device)._prepared_builder().build(
            device=self.device, dtype=self.vae_dtype
        )
        self.decoder = disable_memory_efficient_decode(dec.eval())
        if not older and os.environ.get("KUKKIRI_LTX_KITCHEN", "1") != "0":
            from kukkiri import vae_conv

            if vae_conv.replace(self.encoder, self.decoder):
                logger.info("kiyo-ltx: the VAE's 3x3x3 convolutions on comfy-kitchen's fp16 kernel")
        if older:
            _fp16_attention(self.model)
            _fp16_vae(self.encoder, self.decoder)
        if not older and os.environ.get("KUKKIRI_LTX_KITCHEN", "1") != "0" and _kitchen_attention(self.model):
            logger.info("kiyo-ltx: self-attention on comfy-kitchen's int8 kernel")
        if compile:
            from ltx_core.model.transformer.compiling import CompilationConfig, compile_transformer

            compile_transformer(self.model.velocity_model, CompilationConfig())
            if os.environ.get("KUKKIRI_LTX_MATERIALIZE", "1") != "0":
                _materialize_res_blocks(self.encoder, self.decoder)
            self.encoder = torch.compile(self.encoder)
            self.decoder.forward = torch.compile(self.decoder.forward)
        if resident_blocks is not None and resident_blocks < len(self.model.velocity_model.transformer_blocks):
            _stream_blocks(self.model.velocity_model.transformer_blocks, resident_blocks, self.device)

    def warm(self, n_frames: int) -> None:
        self._warming = True
        try:
            self._warm_clips(n_frames)
            failed = None
        except torch.OutOfMemoryError:
            raise
        except Exception as e:
            if not self.compiled:
                raise
            failed = str(e).strip().splitlines()[-1][:300]
        if failed is not None:
            import logging

            logging.getLogger(__name__).warning(f"kiyo-ltx: compiling failed, continuing uncompiled (slower): {failed}")
            torch._dynamo.reset()
            for k in ("model", "encoder", "decoder", "context"):
                setattr(self, k, None)
            gc.collect()
            torch.cuda.empty_cache()
            torch._C._host_emptyCache()
            self.__init__(self.weights_dir, str(self.device), compile=False, resident_blocks=self.resident_blocks)
            self._warming = True
            self._warm_clips(n_frames)
        torch.cuda.synchronize()
        self._warming = False

    def _warm_clips(self, n_frames: int) -> None:
        from kukkiri.geometry import LEAD

        blank = np.zeros((n_frames, self.canvas, self.canvas, 3), np.uint8)
        self.restore_canvas(blank)
        self.restore_canvas(blank, blank[:LEAD])

    def restore_clip(self, tr, sp, cc, lead=None) -> np.ndarray:
        return self.restore_canvas(cc.crops, lead)

    @torch.inference_mode()
    def restore_canvas(self, crops, lead=None) -> np.ndarray:
        from kukkiri import limits

        token = None if getattr(self, "_warming", False) else limits.begin()
        try:
            return self._restore_canvas(crops, lead)
        finally:
            limits.end(token)

    def _drain(self) -> None:
        torch.cuda.current_stream(self.device).synchronize()

    def _restore_canvas(self, crops, lead=None) -> np.ndarray:
        from ltx_core.components.diffusion_steps import EulerDiffusionStep
        from ltx_core.components.noisers import GaussianNoiser
        from ltx_core.components.patchifiers import VideoLatentPatchifier
        from ltx_core.conditioning.types.latent_cond import VideoConditionByLatentIndex
        from ltx_core.conditioning.types.reference_video_cond import VideoConditionByReferenceLatent
        from ltx_core.tools import VideoLatentTools
        from ltx_core.types import SpatioTemporalScaleFactors, VideoLatentShape, VideoPixelShape
        from ltx_pipelines.utils.blocks.diffusion_stage import _build_state
        from ltx_pipelines.utils.denoisers import SimpleDenoiser
        from ltx_pipelines.utils.helpers import create_initial_video_latent
        from ltx_pipelines.utils.samplers import _step_state
        from ltx_pipelines.utils.types import ModalitySpec

        import time

        from kukkiri import health

        t0 = time.time()
        x = crops if isinstance(crops, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(crops))
        x = x.to(self.device).flip(-1)
        n, h, w = x.shape[:3]
        m = pad_len(n)
        if m > n:
            x = torch.cat([x, x[-1:].expand(m - n, -1, -1, -1)])
        video = (x.permute(3, 0, 1, 2)[None].float() / 127.5 - 1.0).to(self.vae_dtype)
        ref = self.encoder(video).to(self.dtype)
        conds = [VideoConditionByReferenceLatent(ref)]
        if lead is not None:
            y = lead if isinstance(lead, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(lead))
            y = (y.to(self.device).flip(-1).permute(3, 0, 1, 2)[None].float() / 127.5 - 1.0).to(self.vae_dtype)
            conds.insert(0, VideoConditionByLatentIndex(self.encoder(y).to(self.dtype), LEAD_STRENGTH, 0))
        if self.resident_blocks is not None:
            del video, x
            self._drain()
            torch.cuda.empty_cache()
        sf = SpatioTemporalScaleFactors.default()
        latent = create_initial_video_latent(
            pixel_shape=VideoPixelShape(batch=1, frames=m, height=h, width=w, fps=FPS),
            device=self.device,
            dtype=self.dtype,
            scale_factors=sf,
        )
        spec = ModalitySpec(
            latent=latent, conditioning_fps=FPS, context=self.context, conditionings=conds
        )
        tools = VideoLatentTools(
            VideoLatentPatchifier(patch_size=1), VideoLatentShape.from_torch_shape(latent.shape), FPS, scale_factors=sf
        )
        g = torch.Generator(device=self.device).manual_seed(SEED)
        state = _build_state(spec, tools, GaussianNoiser(generator=g), self.dtype, self.device)
        sigmas = torch.tensor(SIGMAS)
        for i in range(len(SIGMAS) - 1):
            res, _ = SimpleDenoiser()(self.model, state, None, sigmas.to(self.device), i, self.context, None)
            state = _step_state(state, res.denoised, EulerDiffusionStep(), sigmas, i)
        out = tools.unpatchify(tools.clear_conditioning(state)).latent
        if self.resident_blocks is not None:
            del state, res, spec
            self._drain()
            torch.cuda.empty_cache()
        frames = torch.cat(list(self.decoder.decode_video(out.to(self.vae_dtype), None, g)))
        out = (frames[:n].float().clamp(0, 1) * 255 + 0.5).to(torch.uint8).flip(-1)
        self._drain()
        out = out.cpu().numpy()
        if self.resident_blocks is not None:
            del frames
            torch.cuda.empty_cache()
        if not getattr(self, "_warming", False):
            health.ltx_seconds.append(time.time() - t0)
        return out
