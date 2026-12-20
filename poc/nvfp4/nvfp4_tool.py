#!/usr/bin/env python3
"""Entry point for the NVFP4 tests. Runs this branch's source and leaves the installed kukkiri alone.

  python nvfp4_tool.py smoke                                     does the NVFP4 matrix product work on this GPU, and how fast
  python nvfp4_tool.py convert ltx-v1.2 OUT.safetensors          make the NVFP4 weights from the local int8 weights (and LoRA)
  python nvfp4_tool.py restore IN -o OUT --model kiyo-ltx-v1.2   same as kukkiri restore (arguments are passed through)
  python nvfp4_tool.py capture DIR IN -o OUT --model ...         same, and saves the first 8 clips handed to LTX
  python nvfp4_tool.py clips DIR OUTDIR [--version ltx-v1.2]     restores the saved clips again, keeps times and outputs in OUTDIR
  python nvfp4_tool.py compare REFDIR DIR [DIR ...]              compares the outputs of clips by their Y values

KUKKIRI_LTX_TRANSFORMER names the NVFP4 weights. Without it, int8 is used.
The Python in the Windows app ignores PYTHONPATH, so this file sets the import paths itself.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if (HERE / "kitchen").is_dir():  # comfy-kitchen from pip install --target; otherwise the installed one
    sys.path.insert(0, str(HERE / "kitchen"))
sys.path.insert(0, str(HERE.parent.parent))
APP = Path(sys.executable).resolve().parent
if os.name == "nt":  # same setup as kukkiri.cmd
    os.environ["PATH"] = f"{APP / 'ffmpeg'};{os.environ['PATH']}"
    os.environ.setdefault("KUKKIRI_WEIGHTS_ROOT", str(APP / "models"))


def check_source():
    import kukkiri
    from kukkiri import ltx

    if not hasattr(ltx, "Nvfp4Linear"):
        raise SystemExit(f"this kukkiri does not have the NVFP4 change: {kukkiri.__file__}")
    print(f"kukkiri={kukkiri.__file__} transformer={os.environ.get('KUKKIRI_LTX_TRANSFORMER', 'int8 (default)')} "
          f"kitchen={os.environ.get('KUKKIRI_LTX_KITCHEN', '1')}", flush=True)
    return ltx


def convert(argv):
    import runpy

    from kukkiri.weights import default_dir, has_adapter, lora_path, ltx_paths

    version, dst, *rest = argv
    d = default_dir(version)
    src, lora = ltx_paths(d, version)[0], lora_path(d, version) if has_adapter(version) else None
    for f in filter(None, (src, lora)):
        if not f.is_file():
            raise SystemExit(f"{f} is missing. Get it with: kukkiri download-weights --model kiyo-{version}")
        print(f"source: {f}")
    sys.argv = ["convert_nvfp4.py", "--version", version, "--src", str(src), "--dst", dst, *(["--lora", str(lora)] if lora else []), *rest]
    runpy.run_path(str(Path(__file__).with_name("convert_nvfp4.py")), run_name="__main__")


def restore(argv):
    check_source()
    from kukkiri.cli import main

    sys.argv = ["kukkiri", "restore", *argv]
    return main()


def capture(argv):
    import numpy as np

    ltx = check_source()
    out_dir, count, orig = Path(argv[0]), [0], ltx.LtxRestorer._restore_canvas
    out_dir.mkdir(parents=True, exist_ok=True)

    def host(x):
        return np.zeros((0,), np.uint8) if x is None else x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)

    def wrapped(self, crops, lead=None):
        if not getattr(self, "_warming", False) and count[0] < 8:
            np.savez(out_dir / f"clip{count[0]:03d}.npz", crops=host(crops), lead=host(lead))
            count[0] += 1
        return orig(self, crops, lead)

    ltx.LtxRestorer._restore_canvas = wrapped
    return restore(argv[1:])


def clips(argv):
    import statistics
    import time

    import numpy as np
    import torch

    version = argv[argv.index("--version") + 1] if "--version" in argv else "ltx-v1.2"
    src, dst = Path(argv[0]), Path(argv[1])
    ltx = check_source()
    from kukkiri.geometry import CLIP
    from kukkiri.remaster import _compile_cache_dir
    from kukkiri.weights import default_dir

    files = sorted(src.glob("clip*.npz"))
    if not files:
        raise SystemExit(f"no clips in {src}")
    dst.mkdir(parents=True, exist_ok=True)
    weights = default_dir(version)
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(_compile_cache_dir(weights)))
    t = time.perf_counter()
    r = ltx.LtxRestorer(weights, compile=True, resident_blocks=int(os.environ.get("KUKKIRI_LTX_RESIDENT_BLOCKS") or 0), version=version)
    kinds = {}
    for m in r.model.modules():
        if type(m).__name__ in ("Int8Linear", "Nvfp4Linear"):
            kinds[type(m).__name__] = kinds.get(type(m).__name__, 0) + 1
    print(f"layers {kinds}", flush=True)
    r.warm(CLIP)
    print(f"setup {time.perf_counter() - t:.1f} s, compiled: {'yes' if r.compiled else 'no (do not compare times)'}", flush=True)
    torch.cuda.reset_peak_memory_stats()
    full = []
    for f in files:
        z = np.load(f)
        crops, lead = z["crops"], z["lead"] if z["lead"].size else None
        secs = []
        for _ in range(3):
            t = time.perf_counter()
            out = r.restore_canvas(crops, lead)
            secs.append(time.perf_counter() - t)
        np.save(dst / f"{f.stem}.npy", out)
        mid = statistics.median(secs)
        if len(crops) == CLIP:
            full.append(mid)
        print(f"  {f.stem}: {len(crops)} frames, {mid:.3f} s (median of 3)", flush=True)
    print(f"{CLIP}-frame clips ({len(full)}): median {statistics.median(full) if full else float('nan'):.3f} s, "
          f"peak torch GPU memory: allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} / "
          f"reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB")


def compare(argv):
    import numpy as np

    def luma(path):
        x = np.load(path).astype(np.float32)
        return 0.114 * x[..., 0] + 0.587 * x[..., 1] + 0.299 * x[..., 2]

    ref = Path(argv[0])
    for d in map(Path, argv[1:]):
        rows = []
        for f in sorted(ref.glob("clip*.npy")):
            a, b = luma(f), luma(d / f.name)
            mse = float(((b - a) ** 2).mean(dtype=np.float64))
            rows.append((10 * np.log10(255.0**2 / mse) if mse else float("inf"), float(np.abs(b - a).mean(dtype=np.float64)),
                         float((a * b).sum(dtype=np.float64) / (a * a).sum(dtype=np.float64))))
        if not rows:
            raise SystemExit(f"no outputs in {ref}")
        p, m, g = zip(*rows)
        print(f"{d.name} vs {ref.name} ({len(rows)} clips): Y PSNR {min(p):.2f} to {max(p):.2f} dB, "
              f"mean absolute difference {sum(m) / len(m):.3f}, gain {min(g):.4f} to {max(g):.4f}")


def smoke(argv):
    import time

    import comfy_kitchen as ck
    import torch

    check_source()
    print(f"torch {torch.__version__}, {torch.cuda.get_device_name(0)}, capability {torch.cuda.get_device_capability(0)}, {ck.__file__}")
    torch.manual_seed(0)

    def scale(t):
        return (t.abs().amax().float() / (448.0 * 6.0)).reshape(1)

    def ms(fn, n=30):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t) / n * 1e3

    for k, n in ((4096, 4096), (4096, 16384), (16384, 4096)):
        w = torch.randn(n, k, device="cuda") * 0.02
        x = torch.randn(6656, k, device="cuda", dtype=torch.bfloat16)
        sw, sx = scale(w), scale(x)
        (wq, wb), (xq, xb) = ck.quantize_nvfp4(w, sw), ck.quantize_nvfp4(x, sx)

        def fp4():
            return ck.scaled_mm_nvfp4(xq, wq, sx, sw, xb, wb, bias=None, out_dtype=torch.bfloat16)

        want = ck.dequantize_nvfp4(xq, sx, xb, torch.float32) @ ck.dequantize_nvfp4(wq, sw, wb, torch.float32).t()
        err = float((fp4().float() - want).norm() / want.norm())
        w8, x8 = (w * 1000).clamp(-127, 127).to(torch.int8).t(), (x.float() * 30).clamp(-127, 127).to(torch.int8)
        a, b = ms(fp4), ms(lambda: torch._int_mm(x8, w8))
        print(f"  {k} -> {n}: NVFP4 {a:.2f} ms, int8 {b:.2f} ms ({b / a:.2f}x as fast), relative error against the dequantized product {err:.4f}")


COMMANDS = {"smoke": smoke, "convert": convert, "restore": restore, "capture": capture, "clips": clips, "compare": compare}
if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(__doc__)
    sys.exit(COMMANDS[sys.argv[1]](sys.argv[2:]))
