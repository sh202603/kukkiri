from __future__ import annotations

import inspect
import logging
import os
import queue
import sys
import threading
from pathlib import Path

from kukkiri import limits
from kukkiri.errors import Explained
from kukkiri.video_io import ENCODE_MAX_SIDE

logger = logging.getLogger(__name__)

# RelayVSR over the finished picture, between the restore and the encoder: the whole frame, at the factors its two
# checkpoints were trained for, with no resize after them.
FACTORS = (2, 4)
CODE_ENV = "KUKKIRI_RELAYVSR"
WEIGHTS_ENV = "KUKKIRI_RELAYVSR_WEIGHTS"
FILES = {2: ("wan_x2.safetensors", "flash_x2.safetensors"), 4: ("wan.safetensors", "flash.safetensors")}
NEEDS = ("kv_cache", "wan_weights", "wan_offload")
QUEUE_FRAMES = 16
BITRATE_POWER = 1.5  # detail per pixel falls as the picture grows: 2x gets 2.8 times the bits, 4x gets 8
ONE_PASS_PIXELS = 3416 * 1920  # the largest output measured next to kiyo-ltx in one pass on a 16 GB card

FULL_FRAME_PIXELS, FULL_FRAME_GB = 1280 * 720, 20  # on 16 GB, 720p fits with 2x and 1080p runs out part way
GB_BASE, GB_PER_MP = 1.5, 0.6  # measured next to --full-frame at 854x480: 1.8 GB for 2x, 4.2 GB for 4x, rounded up


def output_size(height: int, width: int, factor: int) -> tuple[int, int]:
    return height * factor, width * factor


def memory_gb(height: int, width: int, factor: int) -> float:
    h, w = output_size(height, width, factor)
    return GB_BASE + h * w / 1e6 * GB_PER_MP


def size_problem(height: int, width: int, factor: int) -> str | None:
    h, w = output_size(height, width, factor)
    if max(h, w) <= ENCODE_MAX_SIDE:
        return None
    return (f"--upscale {factor} would make this {width}x{height} video {w}x{h}, above the {ENCODE_MAX_SIDE} pixels a side "
            "the encoder takes" + (": use --upscale 2" if factor == 4 and max(height, width) * 2 <= ENCODE_MAX_SIDE else ""))


def full_frame_problem(height: int, width: int, gpu_gb: float) -> str | None:
    if height * width <= FULL_FRAME_PIXELS or gpu_gb >= FULL_FRAME_GB:
        return None
    return (f"--full-frame with --upscale does not fit a {gpu_gb:.0f} GB GPU at {width}x{height}, only up to 1280x720: "
            "leave one of the two out")


def weight_files(factor: int) -> tuple[Path, Path]:
    if os.environ.get(WEIGHTS_ENV):
        root = Path(os.environ[WEIGHTS_ENV])
    elif os.environ.get(CODE_ENV):
        root = Path(os.environ[CODE_ENV]) / "weights"
    else:
        from kukkiri.weights import default_dir

        root = default_dir().parent / "relayvsr"
    wan, flash = (root / name for name in FILES[factor])
    return wan, flash


def _build_stream():
    code = os.environ.get(CODE_ENV)
    if code and code not in sys.path:
        sys.path.insert(0, code)
    try:
        from refvsr_inference.runtime.session import build_stream
    except ImportError as e:
        raise Explained(f"--upscale needs RelayVSR, which could not be loaded ({e}): install the sh202603/RelayVSR fork and "
                        f"diffusers==0.37.1 with pip install --no-deps, or point {CODE_ENV} at a checkout of it") from e
    missing = [k for k in NEEDS if k not in inspect.signature(build_stream).parameters]
    if missing:
        raise Explained(f"--upscale needs the sh202603/RelayVSR fork: the RelayVSR found here has no {', '.join(missing)}")
    return build_stream


def check(factor: int) -> None:
    from kukkiri import device

    if not device.nvidia() or not device.nv_video():
        raise Explained("--upscale needs an NVIDIA GPU and its video decoder and encoder")
    _build_stream()
    gone = [p for p in weight_files(factor) if not p.is_file()]
    if gone:
        raise Explained(f"--upscale {factor}: RelayVSR's weights are missing: {', '.join(p.name for p in gone)} in "
                        f"{gone[0].parent} (set {WEIGHTS_ENV} to the folder that holds them)")


def output_matrix(info: dict, encoded_width: int, on_gpu: bool = True) -> str:
    """The matrix to mark the output with. NVIDIA's decoder and encoder follow a tag and otherwise take BT.709 above
    720 pixels of width, so upscaling SD changes the matrix, and an unmarked output would show in other colors."""
    if not on_gpu:
        return "bt601"
    h, w = int(info.get("height") or 0), int(info.get("width") or 0)
    if not info.get("color_space") and w > 720 and h <= 576:
        # Players take an unmarked video this small for BT.601. It was read as BT.709 and goes back the same way, so
        # its YUV values are still the source's.
        return "bt601"
    return "bt709" if encoded_width > 720 else "bt601"


class UpscaleWriter:
    """Takes the restored frames in order and hands them on to ``writer``, ``factor`` times the size."""

    def __init__(self, writer, factor: int):
        self.writer, self.factor = writer, factor
        self._q: queue.Queue = queue.Queue(maxsize=QUEUE_FRAMES)
        self._err: list[BaseException] = []
        self._stop = threading.Event()
        self._repeats: dict[int, int] = {}
        self._th: threading.Thread | None = None
        self._token = None

    def start(self) -> None:
        if self._th is None:
            self._th = threading.Thread(target=self._run, daemon=True, name="kukkiri-upscale")
            self._th.start()

    def write(self, frame_bgr, times: int = 1) -> None:
        import torch

        self.start()
        ev = None
        if frame_bgr.is_cuda:
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream())
        self._put((frame_bgr, ev, times))

    def _put(self, item) -> None:
        while True:
            self._check()
            try:
                self._q.put(item, timeout=1)
                return
            except queue.Full:
                continue

    def _check(self) -> None:
        if self._err:
            raise RuntimeError(f"upscaling failed: {self._err[0]!r}") from self._err[0]

    def _load(self):
        wan, flash = weight_files(self.factor)
        # The K/V cache stays in RAM: what the restore will need on the GPU is not known yet when it is placed.
        model = _build_stream()(wan, flash, wan_weights="fp8", wan_offload=True, kv_cache="cpu")
        if model.scale != self.factor:
            raise Explained(f"{wan.name} upscales {model.scale}x, not {self.factor}x")
        logger.info(f"upscale: RelayVSR {self.factor}x, {model.wan_weights} weights")
        return model

    def _packets(self, item):
        import torch
        from refvsr_inference.runtime.streaming import InputFrame

        i = 0
        while item is not None:
            self._token = limits.begin()
            frame, ev, self._repeats[i] = item
            if ev is not None:
                stream = torch.cuda.current_stream()
                stream.wait_event(ev)
                frame.record_stream(stream)
            yield InputFrame(i, frame.flip(-1).permute(2, 0, 1).contiguous())
            i += 1
            # Not held while waiting: the restore needs its turn to make the next frame.
            self._end_turn()
            item = self._next()

    def _next(self):
        while not self._stop.is_set():
            try:
                return self._q.get(timeout=0.5)
            except queue.Empty:
                continue
        return None

    def _end_turn(self) -> None:
        token, self._token = self._token, None
        if token is not None:
            import torch

            if torch.cuda.is_available():
                torch.cuda.current_stream().synchronize()
            limits.end(token)

    def _upscale(self) -> None:
        first = self._next()
        if first is None:
            return
        for out in self._model.frames(self._packets(first)):
            if self._stop.is_set():
                return
            # Rounded: cutting the fraction off would darken the picture by half a level.
            frame = out.rgb[0].add(1).mul_(127.5).round_().clamp_(0, 255).byte().flip(0).permute(1, 2, 0).contiguous()
            for _ in range(self._repeats.pop(out.index)):
                self.writer.write(frame)

    def _run(self) -> None:
        import torch

        try:
            stream = torch.cuda.Stream() if torch.cuda.is_available() else None
            with torch.cuda.stream(stream), torch.no_grad():
                self._model = self._load()
                self._upscale()
        except BaseException as e:
            self._err.append(e)
        finally:
            self._model = None
            token, self._token = self._token, None
            limits.end(token)

    def close(self):
        if self._th is not None:
            self._put(None)
            self._th.join()
        self._check()
        return self.writer.close()

    def abort(self) -> None:
        self._stop.set()
        if self._th is not None:
            self._th.join(timeout=30)
        self.writer.abort()
