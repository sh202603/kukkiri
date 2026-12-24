import sys
import threading
import types
from argparse import Namespace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from kukkiri import cli, upscale
from kukkiri.errors import Explained
from kukkiri.remaster import RemasterConfig, _above_1080p, made_with


class _Packet:
    def __init__(self, index, rgb):
        self.index, self.rgb = index, rgb


class _Model:
    """Nearest-neighbour stand-in that, like RelayVSR, reads a window ahead before it gives anything back."""

    scale, wan_weights = 2, "fp8"

    def __init__(self, window=16, fail_at=None):
        self.window, self.fail_at = window, fail_at

    def frames(self, source):
        held = []

        def give(p):
            x = p.rgb.float().div(127.5).sub(1)
            x = x.repeat_interleave(2, 1).repeat_interleave(2, 2)[None]
            return types.SimpleNamespace(index=p.index, rgb=x)

        for p in source:
            if p.index == self.fail_at:
                raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 1 GiB")
            held.append(p)
            if len(held) == self.window:
                yield from map(give, held)
                held = []
        yield from map(give, held)


class _Writer:
    def __init__(self):
        self.out, self.closed, self.aborted = [], False, False

    def write(self, f):
        self.out.append(f.cpu())

    def close(self):
        self.closed = True

    def abort(self):
        self.aborted = True


@pytest.fixture
def model(monkeypatch):
    m = _Model()
    streaming = types.ModuleType("refvsr_inference.runtime.streaming")
    streaming.InputFrame = _Packet
    monkeypatch.setitem(sys.modules, "refvsr_inference", types.ModuleType("refvsr_inference"))
    monkeypatch.setitem(sys.modules, "refvsr_inference.runtime", types.ModuleType("refvsr_inference.runtime"))
    monkeypatch.setitem(sys.modules, "refvsr_inference.runtime.streaming", streaming)
    monkeypatch.setattr(upscale.UpscaleWriter, "_load", lambda self: m)
    return m


def _frames(n):
    return [torch.randint(0, 256, (6, 10, 3), dtype=torch.uint8) for _ in range(n)]


@pytest.mark.parametrize("n", [1, 15, 16, 17, 70])
def test_every_frame_comes_out_once_in_order_with_its_colors(model, n):
    w, src = _Writer(), _frames(n)
    up = upscale.UpscaleWriter(w, 2)
    for f in src:
        up.write(f)
    up.close()
    assert w.closed and len(w.out) == n
    for f, o in zip(src, w.out):
        assert torch.equal(o, f.repeat_interleave(2, 0).repeat_interleave(2, 1))


def test_a_repeated_frame_is_upscaled_once_and_written_as_often_as_it_shows(model):
    w, src = _Writer(), _frames(3)
    up = upscale.UpscaleWriter(w, 2)
    for f, times in zip(src, (1, 3, 0)):
        up.write(f, times)
    up.close()
    assert [int(o[0, 0, 0]) for o in w.out] == [int(src[i][0, 0, 0]) for i in (0, 1, 1, 1)]


def test_closing_without_a_frame_does_not_hang(model):
    w = _Writer()
    up = upscale.UpscaleWriter(w, 2)
    up.start()
    up.close()
    assert w.closed and not w.out


def test_running_out_of_memory_reaches_the_restore_and_is_recognised(model, monkeypatch):
    from kukkiri import remaster

    model.fail_at = 2
    up = upscale.UpscaleWriter(_Writer(), 2)
    with pytest.raises(RuntimeError, match="CUDA out of memory") as e:
        for f in _frames(200):
            up.write(f)
    monkeypatch.setattr(remaster, "_ONE_PASS", [True])
    monkeypatch.delenv("KUKKIRI_LTX_STAGED", raising=False)
    assert remaster._one_pass_out_of_memory(e.value)


def test_abort_stops_the_thread_and_the_encoder(model):
    w = _Writer()
    up = upscale.UpscaleWriter(w, 2)
    for f in _frames(5):
        up.write(f)
    up.abort()
    assert w.aborted and not up._th.is_alive()


def test_the_gpu_turn_is_not_held_while_waiting_for_a_frame(model, monkeypatch):
    from kukkiri import limits

    held, waiting = [], threading.Event()
    monkeypatch.setattr(limits, "begin", lambda: held.append(1) or "turn")
    monkeypatch.setattr(limits, "end", lambda t: t and held.pop())
    up = upscale.UpscaleWriter(_Writer(), 2)
    get = up._q.get

    def spy(timeout):
        assert not held
        waiting.set()
        return get(timeout=timeout)

    up._q.get = spy
    for f in _frames(20):
        up.write(f)
    up.close()
    assert waiting.is_set() and not held


def test_sizes():
    assert upscale.output_size(480, 640, 4) == (1920, 2560)
    assert upscale.size_problem(1080, 1920, 2) is None
    assert "--upscale 2" in upscale.size_problem(1080, 1920, 4)
    assert "--upscale 2" not in upscale.size_problem(2160, 3840, 4)


@pytest.mark.parametrize("w,h,tag,out,want", [
    (640, 480, None, 1280, "bt709"), (640, 480, "smpte170m", 1280, "bt709"), (720, 480, "bt709", 1440, "bt709"),
    (854, 480, None, 1708, "bt601"), (854, 480, "smpte170m", 1708, "bt709"), (1280, 720, None, 2560, "bt709"),
    (320, 240, None, 640, "bt601")])
def test_the_matrix_the_output_is_marked_with(w, h, tag, out, want):
    assert upscale.output_matrix({"width": w, "height": h, "color_space": tag}, out) == want


def test_a_large_output_counts_as_a_large_picture():
    info = {"width": 854, "height": 480}
    assert not _above_1080p(info, RemasterConfig(upscale=4))
    assert _above_1080p({"width": 1920, "height": 1080}, RemasterConfig(upscale=2))
    assert not _above_1080p({"width": 1920, "height": 1080}, RemasterConfig())


def test_only_an_upscaled_video_says_so():
    from kukkiri.mux import output_comment

    assert "upscale" not in made_with(RemasterConfig(version="v4"))
    assert "upscaled 2x" in output_comment(made_with(RemasterConfig(version="v4", upscale=2)))


def test_another_relayvsr_is_refused(monkeypatch):
    session = types.ModuleType("refvsr_inference.runtime.session")
    session.build_stream = lambda wan, flash, kv_cache="auto": None
    for name in ("refvsr_inference", "refvsr_inference.runtime"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "refvsr_inference.runtime.session", session)
    monkeypatch.delenv(upscale.CODE_ENV, raising=False)
    with pytest.raises(Explained, match="no wan_weights, wan_offload"):
        upscale._build_stream()


def test_weights_folder(monkeypatch):
    monkeypatch.delenv(upscale.WEIGHTS_ENV, raising=False)
    monkeypatch.setenv(upscale.CODE_ENV, "/relay")
    assert upscale.weight_files(2)[0] == Path("/relay/weights/wan_x2.safetensors")
    monkeypatch.setenv(upscale.WEIGHTS_ENV, "/w")
    assert upscale.weight_files(4)[1] == Path("/w/flash.safetensors")


def test_too_large_is_refused_before_the_restore(monkeypatch):
    monkeypatch.setattr("kukkiri.video_io.probe", lambda src: {"width": 1920, "height": 1080})
    cli._check_upscaled_size(Path("x.mp4"), RemasterConfig(upscale=2))
    with pytest.raises(Explained, match="7680x4320"):
        cli._check_upscaled_size(Path("x.mp4"), RemasterConfig(upscale=4))


def test_the_output_is_named_after_the_factor():
    args = Namespace(cmd="restore", model="kiyo-v4", start=None, duration=None, upscale=2)
    assert cli._tag(args) == ".kukkiri-kiyo-v4-x2"
    args.upscale = None
    assert cli._tag(args) == ".kukkiri-kiyo-v4"


def test_an_upscaled_video_without_mosaics_is_not_called_unchanged():
    assert "the video is unchanged" in cli._nothing_restored()
    assert "only upscaled 2x" in cli._nothing_restored(2) and "unchanged" not in cli._nothing_restored(2)


def test_full_frame_above_720p_is_refused_on_a_small_card():
    assert upscale.full_frame_problem(720, 1280, 15.5) is None
    assert "1920x1080" in upscale.full_frame_problem(1080, 1920, 15.5)
    assert upscale.full_frame_problem(1080, 1920, 24) is None


@pytest.mark.parametrize("gb,blocks,hw,factor,small", [
    (15.5, 0, (720, 1280), 0, False), (15.5, 0, (720, 1280), 2, True), (15.5, 0, (480, 854), 2, False),
    (15.5, 0, (480, 854), 4, False), (24, 24, (720, 1280), 2, False)])
def test_full_frame_leaves_room_for_the_upscaler(monkeypatch, gb, blocks, hw, factor, small):
    from kukkiri import remaster

    monkeypatch.setattr("torch.cuda.get_device_properties", lambda *a: types.SimpleNamespace(total_memory=int(gb * 2**30)))
    monkeypatch.delenv("KUKKIRI_GPU_MEMORY_GB", raising=False)
    monkeypatch.setattr(remaster.device, "rocm", lambda: False)
    cfg = RemasterConfig(full_frame=True, upscale=factor)
    assert remaster._full_frame_low_memory({"height": hw[0], "width": hw[1]}, cfg, blocks) is small
