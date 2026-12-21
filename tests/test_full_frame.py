
import pytest

torch = pytest.importorskip("torch")

from kukkiri import cli, full_frame


class _Frames:
    def __init__(self, n, hw, batch=32):
        self.f = [torch.full((*hw, 3), i % 200, dtype=torch.uint8) for i in range(n)]
        self.batch, self.released = batch, []

    def iter_batches(self):
        for i in range(0, len(self.f), self.batch):
            yield self.f[i : i + self.batch]

    def release(self, i):
        self.released.append(i)


class _Ltx:

    def __init__(self):
        self.shapes = []

    def restore_canvas(self, x, lead=None):
        self.shapes.append(tuple(x.shape))
        return x.numpy()


@pytest.mark.parametrize("n", [1, 12, 13, 95, 96, 97, 108, 109, 180, 181, 300])
def test_every_frame_once_in_order_and_unchanged(n):
    frames, ltx, out = _Frames(n, (30, 50)), _Ltx(), []
    assert full_frame.restore(frames, ltx, lambda i, f: out.append((i, f))) == n
    assert [i for i, _ in out] == list(range(n)) == frames.released
    for i, f in out:
        assert torch.equal(f, frames.f[i])
    assert all(t <= 96 and (h, w) == (32, 64) for t, h, w, _ in ltx.shapes)


def test_padding_repeats_the_edge_without_a_float_copy():
    import torch.nn.functional as F

    x = torch.randint(0, 256, (3, 30, 50, 3), dtype=torch.uint8)
    want = F.pad(x.permute(0, 3, 1, 2).float(), (0, 14, 0, 2), mode="replicate").permute(0, 2, 3, 1).to(torch.uint8)
    got = full_frame._pad(x)
    assert got.dtype == torch.uint8 and torch.equal(got, want)
    y = torch.zeros(2, 32, 64, 3, dtype=torch.uint8)
    assert full_frame._pad(y) is y


def test_a_long_sequence_goes_through_the_feed_forward_in_pieces(monkeypatch):
    import types

    from kukkiri import ltx

    monkeypatch.setattr(ltx, "FF_CHUNK_TOKENS", 4)
    monkeypatch.setattr(ltx, "FF_CHUNK_ABOVE", 8)
    ff = torch.nn.Sequential(torch.nn.Linear(6, 12), torch.nn.GELU(), torch.nn.Linear(12, 6))
    seen = []
    ff[0].register_forward_hook(lambda m, a, out: seen.append(a[0].shape[-2]))
    blocks = [types.SimpleNamespace(ff=ff), types.SimpleNamespace()]
    short, long = torch.randn(1, 8, 6), torch.randn(1, 10, 6)
    want = ff.forward(short), ff.forward(long)
    ltx._chunk_feed_forward(blocks)
    seen.clear()
    assert torch.equal(ff(short), want[0]) and seen == [8]
    seen.clear()
    assert torch.allclose(ff(long), want[1], atol=1e-6) and seen == [4, 4, 2]

def test_too_little_gpu_memory_says_so():
    class Full:
        def restore_canvas(self, x, lead=None):
            raise torch.OutOfMemoryError("x")

    with pytest.raises(MemoryError, match="50x30"):
        full_frame.restore(_Frames(3, (30, 50)), Full(), lambda i, f: None)


@pytest.mark.parametrize("extra", [["--model", "kiyo-v4"], ["--model", "kiyo-ltx-v1", "--vr", "sbs"]])
def test_needs_kiyo_ltx_and_no_vr(monkeypatch, capsys, tmp_path, extra):
    monkeypatch.setattr(cli, "_gpu_problem", lambda: None)
    monkeypatch.setattr(cli, "pick", lambda: cli.Device.CUDA)
    import types

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: types.SimpleNamespace(total_memory=96 * 2**30))
    (tmp_path / "a.mp4").write_bytes(b"x")
    with pytest.raises(SystemExit) as e:
        cli.main(["restore", str(tmp_path / "a.mp4"), "--full-frame", *extra])
    assert e.value.code == 1 and "--full-frame needs" in capsys.readouterr().err
