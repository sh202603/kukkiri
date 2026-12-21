import importlib
import shutil
import subprocess

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import kukkiri
from kukkiri import device, ltx
from kukkiri.video_io_sw import FfmpegFrameStore


@pytest.fixture
def rocm(monkeypatch):
    monkeypatch.setenv("KUKKIRI_ROCM", "1")
    monkeypatch.setattr(device, "pick", lambda: device.Device.CUDA)


def _reload(monkeypatch, torch_version, name, env):
    import importlib.metadata as md

    monkeypatch.setattr(md, "version", lambda pkg: torch_version)
    monkeypatch.setattr(kukkiri.os, "name", name)
    for k in ("MIOPEN_DISABLE_CACHE", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    importlib.reload(kukkiri)
    return kukkiri.os.environ.get("MIOPEN_DISABLE_CACHE")


@pytest.mark.parametrize("version, name, env, want", [
    ("2.14.0+rocm10.2.0", "nt", {}, "1"),
    ("2.14.0+rocm10.2.0", "nt", {"MIOPEN_DISABLE_CACHE": "0"}, "0"),
    ("2.14.0+rocm10.2.0", "posix", {}, None),
    ("2.14.0+cu130", "nt", {}, None)])
def test_miopen_cache_is_off_on_amd_windows_only(monkeypatch, version, name, env, want):
    try:
        assert _reload(monkeypatch, version, name, env) == want
    finally:
        monkeypatch.undo()
        importlib.reload(kukkiri)


def test_expandable_segments_warns_on_amd_only(monkeypatch):
    try:
        with pytest.warns(UserWarning, match="expandable_segments"):
            _reload(monkeypatch, "2.14.0+rocm7.2", "posix", {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _reload(monkeypatch, "2.14.0+cu130", "posix", {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    finally:
        monkeypatch.undo()
        importlib.reload(kukkiri)


def test_nothing_is_page_locked_on_amd_windows(monkeypatch, rocm):
    monkeypatch.setattr(ltx.os, "name", "nt")
    monkeypatch.delenv("KUKKIRI_PIN_GB", raising=False)
    monkeypatch.setattr(ltx, "_PIN", [])
    assert ltx._pin_budget() == 0
    monkeypatch.setenv("KUKKIRI_PIN_GB", "4")
    monkeypatch.setattr(ltx, "_PIN", [])
    assert ltx._pin_budget() == 4 << 30


def test_the_pin_budget_is_unchanged_elsewhere(monkeypatch, rocm):
    monkeypatch.delenv("KUKKIRI_PIN_GB", raising=False)
    monkeypatch.delenv("KUKKIRI_LOW_RAM", raising=False)
    monkeypatch.delenv("KUKKIRI_RAM_GB", raising=False)
    monkeypatch.setattr(ltx.os, "name", "posix")
    monkeypatch.setattr(ltx, "_PIN", [])
    assert ltx._pin_budget() > 1 << 40
    monkeypatch.setattr(ltx.os, "name", "nt")
    monkeypatch.delenv("KUKKIRI_ROCM")
    monkeypatch.setattr(ltx, "_PIN", [])
    assert ltx._pin_budget() > 1 << 40


def test_the_vae_is_tiled_in_time_on_amd_only(monkeypatch):
    pytest.importorskip("ltx_core")
    monkeypatch.setattr(device, "pick", lambda: device.Device.CUDA)
    monkeypatch.delenv("KUKKIRI_ROCM", raising=False)
    monkeypatch.delenv("KUKKIRI_LTX_VAE_TILES", raising=False)
    if torch.version.hip is None:
        assert ltx._vae_tiles() is None
    monkeypatch.setenv("KUKKIRI_ROCM", "1")
    t = ltx._vae_tiles()
    assert (t.frames.tile_size, t.frames.overlap) == (40, 16) and not t.height.tile_size and not t.width.tile_size
    monkeypatch.setenv("KUKKIRI_LTX_VAE_TILES", "0")
    assert ltx._vae_tiles() is None
    monkeypatch.delenv("KUKKIRI_ROCM")
    monkeypatch.setenv("KUKKIRI_LTX_VAE_TILES", "1")
    assert ltx._vae_tiles() is not None


def test_a_large_canvas_is_tiled_on_a_small_card(monkeypatch):
    pytest.importorskip("ltx_core")
    monkeypatch.setattr(device, "pick", lambda: device.Device.CUDA)
    monkeypatch.delenv("KUKKIRI_ROCM", raising=False)
    monkeypatch.delenv("KUKKIRI_LTX_VAE_TILES", raising=False)
    if torch.version.hip is not None:
        pytest.skip("AMD tiles in time at every size")
    monkeypatch.setattr(ltx, "_vae_card_is_small", lambda d: True)
    assert ltx._vae_tiles(512, 512) is None and ltx._vae_tiles(544, 960) is None
    t = ltx._vae_tiles(736, 1280)
    assert (t.frames.tile_size, t.frames.overlap) == (40, 16) and not t.height.tile_size and not t.width.tile_size
    t = ltx._vae_tiles(1088, 1920)
    assert (t.frames.tile_size, t.height.tile_size, t.width.tile_size) == (40, 608, 1024)
    assert (t.height.overlap, t.width.overlap) == (128, 128)
    t = ltx._vae_tiles(1920, 1088)
    assert (t.height.tile_size, t.width.tile_size) == (1024, 608)
    t = ltx._vae_tiles(2016, 608)
    assert t.height.tile_size == 1024 and not t.width.tile_size
    monkeypatch.setenv("KUKKIRI_LTX_VAE_TILES", "0")
    assert ltx._vae_tiles(1088, 1920) is None
    monkeypatch.setenv("KUKKIRI_LTX_VAE_TILES", "1")
    t = ltx._vae_tiles(1088, 1920)
    assert t.frames.tile_size == 40 and not t.height.tile_size
    monkeypatch.delenv("KUKKIRI_LTX_VAE_TILES")
    monkeypatch.setattr(ltx, "_vae_card_is_small", lambda d: False)
    assert ltx._vae_tiles(1088, 1920) is None


def _restorer(monkeypatch, fail):
    r = ltx.LtxRestorer.__new__(ltx.LtxRestorer)
    r._warming = True
    calls, cleared = [], []

    def canvas(crops, lead):
        calls.append(1)
        if len(calls) <= fail:
            raise torch.OutOfMemoryError("out of memory trying to allocate 10.2 GiB")
        return "ok"

    r._restore_canvas = canvas
    monkeypatch.setattr(ltx.gc, "collect", lambda: cleared.append("gc"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cleared.append("cache"))
    return r, calls, cleared


def test_a_clip_that_runs_out_of_gpu_memory_is_tried_once_more(monkeypatch):
    r, calls, cleared = _restorer(monkeypatch, fail=1)
    assert r.restore_canvas([], None) == "ok" and len(calls) == 2 and cleared == ["gc", "cache"]
    r, calls, _ = _restorer(monkeypatch, fail=2)
    with pytest.raises(torch.OutOfMemoryError):
        r.restore_canvas([], None)
    assert len(calls) == 2
    r, calls, cleared = _restorer(monkeypatch, fail=0)
    assert r.restore_canvas([], None) == "ok" and len(calls) == 1 and cleared == []


def test_other_errors_are_not_retried(monkeypatch):
    r = ltx.LtxRestorer.__new__(ltx.LtxRestorer)
    r._warming = True
    calls = []

    def canvas(crops, lead):
        calls.append(1)
        raise RuntimeError("something else")

    r._restore_canvas = canvas
    with pytest.raises(RuntimeError, match="something else"):
        r.restore_canvas([], None)
    assert len(calls) == 1


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
@pytest.mark.parametrize("start, end, stride", [(0, None, 1), (7, 23, 1), (7, None, 1), (6, 25, 2), (5, 25, 2)])
def test_the_ffmpeg_reader_reads_a_range_of_frames(tmp_path, start, end, stride):
    src = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=64x48:rate=10:duration=3", "-c:v",
                    "libx264", "-qp", "0", "-pix_fmt", "yuv444p", str(src)], check=True)

    def read(**kw):
        store = FfmpegFrameStore(src, budget_bytes=0, min_window=64, **kw)
        frames = [f.numpy() for batch in store.iter_batches() for f in batch]
        assert len(store) == len(frames)
        return frames

    every = read()
    assert len(every) == 30
    want = every[-(-start // stride) * stride : end : stride]
    store = FfmpegFrameStore(src, budget_bytes=0, min_window=64, start=start, end=end, stride=stride)
    assert len(store) == len(want)
    got = read(start=start, end=end, stride=stride)
    assert len(got) == len(want) and all(np.array_equal(a, b) for a, b in zip(got, want))


def test_the_apps_amd_meter_reads_the_largest_card(tmp_path):
    pytest.importorskip("PySide6")
    from kukkiri import gui

    for i, (vendor, vram) in enumerate([("0x1002", 2 << 30), ("0x1002", 16 << 30), ("0x10de", 24 << 30)]):
        d = tmp_path / f"card{i}" / "device"
        d.mkdir(parents=True)
        (d / "vendor").write_text(vendor + "\n")
        (d / "gpu_busy_percent").write_text("37\n")
        (d / "mem_info_vram_total").write_text(f"{vram}\n")
        (d / "mem_info_vram_used").write_text(f"{vram // 4}\n")
    assert gui._amd_card(tmp_path) == tmp_path / "card1" / "device"
    assert gui._amd_card(tmp_path / "none") is None
    m = gui.Meters.__new__(gui.Meters)
    m.gpu, m.psutil, m.amd = None, None, gui._amd_card(tmp_path)
    assert m.text() == "GPU 37%   VRAM 4.3/17 GB"
