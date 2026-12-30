import pytest

torch = pytest.importorskip("torch")
ck = pytest.importorskip("comfy_kitchen")
if not torch.cuda.is_available() or not callable(getattr(ck, "fp16_conv3d", None)):
    pytest.skip("needs a CUDA GPU and comfy-kitchen's fp16_conv3d", allow_module_level=True)

import torch.nn.functional as F

from kukkiri import vae_conv


@pytest.mark.parametrize("frames", [3, 9, 33])
@pytest.mark.parametrize("causal", [True, False])
def test_matches_conv3d(frames, causal):
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(1, 64, frames, 32, 32, device="cuda", dtype=torch.float16, generator=g)
    w = torch.randn(64, 64, 3, 3, 3, device="cuda", dtype=torch.float16, generator=g) * 0.05
    b = torch.randn(64, device="cuda", dtype=torch.float16, generator=g)
    front, back = (2, 0) if causal else (1, 1)
    pad = torch.cat([x[:, :, :1].expand(-1, -1, front, -1, -1), x, x[:, :, -1:].expand(-1, -1, back, -1, -1)], 2)
    want = F.conv3d(pad.float(), w.float(), b.float(), padding=(0, 1, 1))
    got = vae_conv.causal_conv3d_fp16(x, w, b, front, back).float()
    assert got.shape == want.shape
    assert (got - want).abs().max() < 0.02 * want.abs().max()


def test_kitchen_attention_matches_sdpa():
    from kukkiri import ltx

    if not ck.int8_attention_is_available():
        pytest.skip("comfy-kitchen's int8 attention is not available here")
    attn = torch.nn.Module()
    attn.attention_function = lambda q, k, v, heads: None
    root = torch.nn.Module()
    root.block = torch.nn.Module()
    root.block.attn1 = attn
    assert ltx._kitchen_attention(root)
    g = torch.Generator(device="cuda").manual_seed(0)
    q, k, v = (torch.randn(1, 512, 256, device="cuda", dtype=torch.bfloat16, generator=g) for _ in range(3))
    got = root.block.attn1.attention_function(q, k, v, 8).float()
    split = lambda t: t.view(1, -1, 8, 32).transpose(1, 2).float()
    want = F.scaled_dot_product_attention(split(q), split(k), split(v)).transpose(1, 2).reshape(1, -1, 256)
    assert (got - want).abs().mean() < 0.05 * want.abs().mean()


def _int8_layer(g, bias=True):
    from kukkiri import ltx

    lin = ltx.Int8Linear(256, 128, bias).to("cuda")
    lin.weight = torch.randint(-127, 128, (128, 256), generator=g, dtype=torch.int8, device="cuda")
    lin.weight_scale = torch.rand(128, generator=g, device="cuda") * 0.01
    if bias:
        lin.bias.data = torch.randn(128, generator=g, device="cuda").bfloat16()
    return lin


@pytest.mark.parametrize("bias", [True, False])
def test_the_kitchen_linear_kernel_matches_the_int8_layer(bias):
    from kukkiri import ltx

    g = torch.Generator(device="cuda").manual_seed(0)
    root = torch.nn.Module()
    root.lin = _int8_layer(g, bias)
    x = (torch.randn(2, 300, 256, generator=g, device="cuda") * torch.rand(2, 300, 1, generator=g, device="cuda") * 50).bfloat16()
    plain = root.lin(x).float()
    exact = x.float() @ (root.lin.weight.float() * root.lin.weight_scale[:, None]).t() + (root.lin.bias.float() if bias else 0)
    assert ltx._kitchen_linear(root, torch.device("cuda")) == 1
    got = root.lin(x)
    assert got.shape == (2, 300, 128) and got.dtype == x.dtype
    assert (got.float() - exact).pow(2).mean().sqrt() < 0.03 * exact.pow(2).mean().sqrt()
    assert (got.float() - plain).pow(2).mean().sqrt() < 0.03 * exact.pow(2).mean().sqrt()


def test_a_layer_with_an_unmerged_lora_and_a_few_rows_stay_off_the_kitchen_kernel(monkeypatch):
    from kukkiri import ltx

    g = torch.Generator(device="cuda").manual_seed(0)
    root = torch.nn.Module()
    root.lin = _int8_layer(g)
    x = torch.randn(1, 64, 256, generator=g, device="cuda").bfloat16()
    few, plain = root.lin(x[:, :8]), root.lin(x)
    assert ltx._kitchen_linear(root, torch.device("cuda")) == 1
    monkeypatch.setattr(ltx, "_int8_linear", lambda *a: pytest.fail("the kitchen kernel was used"))
    assert torch.equal(root.lin(x[:, :8]), few)
    root.lin.register_buffer("lora_a", torch.zeros(4, 256, device="cuda", dtype=torch.bfloat16))
    root.lin.register_buffer("lora_b", torch.zeros(128, 4, device="cuda", dtype=torch.bfloat16))
    assert torch.equal(root.lin(x), plain)


def test_the_kitchen_linear_kernel_is_not_used_off_cuda():
    from kukkiri import ltx

    root = torch.nn.Module()
    root.lin = ltx.Int8Linear(8, 8, False)
    assert ltx._kitchen_linear(root, torch.device("cpu")) == 0 and not root.lin.kitchen
