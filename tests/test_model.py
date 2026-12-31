import pytest
import torch

from model import DiT, build_model, get_2d_sincos_pos_embed


@pytest.fixture
def tiny():
    torch.manual_seed(0)
    return build_model("DiT-tiny", num_classes=10)


def batch(b=4):
    return torch.randn(b, 3, 32, 32), torch.rand(b), torch.randint(0, 10, (b,))


def test_dit_s2_matches_reported_size():
    n_params = sum(p.numel() for p in build_model("DiT-S/2", num_classes=10).parameters())
    assert 30e6 < n_params < 35e6  # README: DiT-S/2, ~30M parameters (exact count: 32.5M)


def test_output_shape_matches_input(tiny):
    x, t, y = batch()
    assert tiny(x, t, y).shape == x.shape


def test_adaln_zero_init_gives_zero_output(tiny):
    # The final layer is zero-initialized, so an untrained model predicts zero velocity.
    x, t, y = batch()
    assert torch.count_nonzero(tiny(x, t, y)) == 0


def test_unpatchify_inverts_patchify(tiny):
    x = torch.randn(2, 3, 32, 32)
    p, b = tiny.patch_size, x.shape[0]
    patches = x.reshape(b, 3, 32 // p, p, 32 // p, p)
    patches = torch.einsum("nchpwq->nhwpqc", patches).reshape(b, (32 // p) ** 2, p * p * 3)
    assert torch.equal(tiny.unpatchify(patches), x)


def test_cfg_mixes_conditional_and_unconditional(tiny):
    for p in tiny.parameters():  # undo the zero init, so that the output depends on the label
        torch.nn.init.normal_(p, std=0.2)
    tiny.eval()
    x, t, y = batch()
    cond, uncond = tiny(x, t, y), tiny(x, t, torch.full_like(y, 10))
    assert (cond - uncond).abs().mean() > 0.01
    for scale in (0.0, 1.0, 1.5):
        expected = uncond + scale * (cond - uncond)
        assert torch.allclose(tiny.forward_with_cfg(x, t, y, scale), expected, atol=1e-4)


def test_label_dropout_only_in_training(tiny):
    emb = tiny.y_embedder
    emb.dropout_prob = 1.0
    y = torch.arange(10)
    null = emb.embedding_table.weight[10]
    assert torch.equal(emb(y, train=True), null.expand(10, -1))
    assert torch.equal(emb(y, train=False), emb.embedding_table(y))


def test_pos_embed_shape_and_uniqueness():
    pe = get_2d_sincos_pos_embed(64, 8)
    assert pe.shape == (64, 64)
    assert torch.unique(pe, dim=0).shape[0] == 64  # every patch position gets a distinct code


def test_unknown_model_name_raises():
    with pytest.raises(ValueError):
        build_model("DiT-XXL/1")


def test_attention_heads_must_divide_width():
    with pytest.raises(AssertionError):
        DiT(hidden_size=30, num_heads=4, depth=1)


def test_every_block_starts_as_identity(tiny):
    # adaLN-Zero: all gates are zero at init, so each block returns its input unchanged.
    x = torch.randn(2, 64, tiny.blocks[0].norm1.normalized_shape[0])
    c = torch.randn(2, x.shape[-1])
    for block in tiny.blocks:
        assert torch.equal(block(x, c), x)
