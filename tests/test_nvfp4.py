import json
import logging

import pytest

torch = pytest.importorskip("torch")

from kukkiri import ltx

VERSION = "ltx-v1.2"


def _file(folder, made_for=VERSION, strength=1.0, name_strength=None):
    meta = {"kukkiri_version": made_for, "kukkiri_strength": f"{strength:g}"}
    head = json.dumps({"__metadata__": meta}).encode()
    path = folder / ltx.nvfp4_name(VERSION, strength if name_strength is None else name_strength)
    path.write_bytes(len(head).to_bytes(8, "little") + head)
    return path


@pytest.fixture
def rtx50(monkeypatch):
    pytest.importorskip("comfy_kitchen")
    monkeypatch.delenv("KUKKIRI_LTX_NVFP4", raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (12, 0))
    return torch.device("cuda")


def test_used_when_the_file_is_there(tmp_path, rtx50):
    assert ltx.nvfp4_path(tmp_path, VERSION, 1.0, rtx50) is None
    path = _file(tmp_path)
    assert ltx.nvfp4_path(tmp_path, VERSION, 1.0, rtx50) == path
    assert ltx.nvfp4_path(tmp_path, None, 1.0, rtx50) is None


def test_a_file_without_a_strength_counts_as_1(tmp_path, rtx50):
    head = json.dumps({"__metadata__": {"kukkiri_version": VERSION}}).encode()
    path = tmp_path / ltx.nvfp4_name(VERSION)
    path.write_bytes(len(head).to_bytes(8, "little") + head)
    assert ltx.nvfp4_path(tmp_path, VERSION, 1.0, rtx50) == path


def test_switched_off(tmp_path, rtx50, monkeypatch):
    _file(tmp_path)
    monkeypatch.setenv("KUKKIRI_LTX_NVFP4", "0")
    assert ltx.nvfp4_path(tmp_path, VERSION, 1.0, rtx50) is None


def test_each_strength_has_its_own_file(tmp_path, rtx50, caplog):
    assert ltx.nvfp4_name(VERSION, 0.8) != ltx.nvfp4_name(VERSION)
    with caplog.at_level(logging.WARNING, logger="kukkiri.ltx"):
        assert ltx.nvfp4_path(tmp_path, VERSION, 0.8, rtx50) is None
    assert not caplog.text
    _file(tmp_path)
    with caplog.at_level(logging.WARNING, logger="kukkiri.ltx"):
        assert ltx.nvfp4_path(tmp_path, VERSION, 0.8, rtx50) is None
    assert "kukkiri nvfp4 --model kiyo-ltx-v1.2 --ltx-strength 0.8" in caplog.text
    path = _file(tmp_path, strength=0.8)
    assert ltx.nvfp4_path(tmp_path, VERSION, 0.8, rtx50) == path
    assert ltx.nvfp4_path(tmp_path, VERSION, 1.0, rtx50) == tmp_path / ltx.nvfp4_name(VERSION)


@pytest.mark.parametrize("made_for, strength, cap, word", [
    ("ltx-v1.1", 1.0, (12, 0), "made for ltx-v1.1"),
    (VERSION, 0.5, (12, 0), "at strength 0.5"),
    (VERSION, 1.0, (8, 9), "RTX 50"),
])
def test_falls_back_to_int8_and_says_why(tmp_path, rtx50, monkeypatch, caplog, made_for, strength, cap, word):
    _file(tmp_path, made_for, strength, name_strength=1.0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: cap)
    with caplog.at_level(logging.WARNING, logger="kukkiri.ltx"):
        assert ltx.nvfp4_path(tmp_path, VERSION, 1.0, rtx50) is None
    assert word in caplog.text and "int8" in caplog.text


def test_not_on_cpu(tmp_path, rtx50):
    _file(tmp_path)
    assert ltx.nvfp4_path(tmp_path, VERSION, 1.0, torch.device("cpu")) is None


BLOCK = "model.diffusion_model.transformer_blocks.0."
OTHER, PLAIN = BLOCK + "attn2.to_k", "model.diffusion_model.proj_out"


@pytest.fixture
def tiny_model(tmp_path):
    ck = pytest.importorskip("comfy_kitchen")
    from safetensors.torch import save_file

    from kukkiri import nvfp4
    from kukkiri.weights import lora_path, ltx_paths

    try:
        ck.quantize_nvfp4(torch.randn(16, 32), torch.ones(1))
    except Exception as e:
        pytest.skip(f"comfy-kitchen cannot quantize to NVFP4 on the CPU here: {e}")
    g = torch.Generator().manual_seed(0)
    weights = tmp_path / VERSION
    tensors, full, lora = {}, {}, {}
    for name in [BLOCK + layer for layer in nvfp4.LAYERS] + [OTHER, PLAIN]:
        a, b = torch.randn(4, 64, generator=g) * 0.1, torch.randn(32, 4, generator=g) * 0.1
        lora[name.removeprefix("model.") + ".lora_A.weight"] = a.to(torch.bfloat16)
        lora[name.removeprefix("model.") + ".lora_B.weight"] = b.to(torch.bfloat16)
        delta = b.to(torch.bfloat16).float() @ a.to(torch.bfloat16).float()
        if name == PLAIN:
            tensors[name + ".weight"] = (torch.randn(32, 64, generator=g) * 0.05).to(torch.bfloat16)
            full[name] = (tensors[name + ".weight"].float(), delta)
            continue
        w = torch.randint(-127, 128, (32, 64), generator=g, dtype=torch.int8)
        scale = torch.rand(32, generator=g) * 0.002 + 0.001
        tensors[name + ".weight"], tensors[name + ".weight_scale"] = w, scale
        tensors[name + ".bias"] = torch.randn(32, generator=g).to(torch.bfloat16)
        full[name] = (w.float() * scale[:, None], delta)
    src = ltx_paths(weights, VERSION)[0]
    src.parent.mkdir(parents=True)
    weights.mkdir(exist_ok=True)
    save_file(tensors, str(src), metadata={"config": "{}"})
    save_file(lora, str(lora_path(weights, VERSION)))
    return weights, tensors, full


@pytest.mark.parametrize("strength", [1.0, 0.5])
def test_convert_merges_the_adapter_then_quantizes(tiny_model, strength):
    import comfy_kitchen as ck
    from safetensors import safe_open
    from safetensors.torch import load_file

    from kukkiri import nvfp4

    weights, tensors, full = tiny_model
    said = []
    dst = nvfp4.convert(weights, VERSION, strength, device="cpu", log=said.append)
    assert dst == weights / ltx.nvfp4_name(VERSION, strength) and not list(weights.glob("*.part"))
    assert "8 layers to NVFP4" in said[0]
    with safe_open(str(dst), "pt") as f:
        meta = f.metadata()
    assert meta["kukkiri_version"] == VERSION and float(meta["kukkiri_strength"]) == strength and meta["config"] == "{}"
    got = load_file(str(dst))
    for layer in nvfp4.LAYERS:
        name = BLOCK + layer
        base, delta = full[name]
        want = base + delta * strength
        assert got[name + ".weight"].dtype == torch.uint8 and tuple(got[name + ".weight"].shape) == (32, 32)
        back = ck.dequantize_nvfp4(got[name + ".weight"], got[name + ".weight_scale_2"],
                                   got[name + ".weight_scale"].view(torch.float8_e4m3fn), torch.float32)
        assert float((back - want).norm() / want.norm()) < 0.15
        assert torch.equal(got[name + ".bias"], tensors[name + ".bias"])
    base, delta = full[OTHER]
    want = base + delta * strength
    back = got[OTHER + ".weight"].float() * got[OTHER + ".weight_scale"][:, None]
    assert got[OTHER + ".weight"].dtype == torch.int8 and float((back - want).norm() / want.norm()) < 0.02
    base, delta = full[PLAIN]
    want = base + delta * strength
    assert float((got[PLAIN + ".weight"].float() - want).norm() / want.norm()) < 0.01


def test_convert_needs_the_model(tmp_path):
    pytest.importorskip("comfy_kitchen")
    from kukkiri import nvfp4

    with pytest.raises(FileNotFoundError, match="download-weights --model kiyo-ltx-v1.2"):
        nvfp4.convert(tmp_path / VERSION, VERSION, device="cpu")
