"""
DiT (Diffusion Transformer) for CIFAR-10, adapted to predict a VELOCITY field
for Rectified Flow instead of noise (as in the original DiT paper).

Architecture reference: Peebles & Xie, "Scalable Diffusion Models with Transformers" (2022)
Conditioning mechanism: adaLN-Zero (each block's residual branches are zero-initialized
so the network starts as an identity function -> much more stable early training).
"""

import math

import torch
import torch.nn as nn


def modulate(x, shift, scale):
    # x: (B, N, D), shift/scale: (B, D)
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class TimestepEmbedder(nn.Module):
    """Sinusoidal embedding of the continuous flow-time t in [0, 1] -> MLP."""

    def __init__(self, hidden_size, freq_dim=256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        # t: (B,) float in [0, 1]. Scale to a wide range like standard sinusoidal embeddings.
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
        args = t[:, None].float() * 1000.0 * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.freq_dim)
        return self.mlp(t_freq)


class LabelEmbedder(nn.Module):
    """Class embedding with classifier-free-guidance dropout support.

    We reserve one extra embedding row as the "null" / unconditional class.
    """

    def __init__(self, num_classes, hidden_size, dropout_prob=0.1):
        super().__init__()
        self.embedding_table = nn.Embedding(num_classes + 1, hidden_size)
        self.num_classes = num_classes
        self.dropout_prob = dropout_prob

    def token_drop(self, labels, force_drop_ids=None):
        if force_drop_ids is None:
            drop_ids = torch.rand(labels.shape[0], device=labels.device) < self.dropout_prob
        else:
            drop_ids = force_drop_ids == 1
        labels = torch.where(drop_ids, self.num_classes, labels)
        return labels

    def forward(self, labels, train, force_drop_ids=None):
        if (train and self.dropout_prob > 0) or (force_drop_ids is not None):
            labels = self.token_drop(labels, force_drop_ids)
        return self.embedding_table(labels)


class PatchEmbed(nn.Module):
    def __init__(self, img_size=32, patch_size=2, in_chans=3, embed_dim=384):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)  # (B, D, H/p, W/p)
        x = x.flatten(2).transpose(1, 2)  # (B, N, D)
        return x


def get_2d_sincos_pos_embed(embed_dim, grid_size):
    """Fixed (non-learned) 2D sin-cos position embedding, standard ViT/DiT recipe."""
    grid_h = torch.arange(grid_size, dtype=torch.float32)
    grid_w = torch.arange(grid_size, dtype=torch.float32)
    grid = torch.meshgrid(grid_w, grid_h, indexing="ij")
    grid = torch.stack(grid, dim=0).reshape(2, 1, grid_size, grid_size)

    def embed_1d(dim, pos):
        omega = torch.arange(dim // 2, dtype=torch.float32) / (dim / 2.0)
        omega = 1.0 / (10000**omega)
        pos = pos.reshape(-1)
        out = pos[:, None] * omega[None, :]
        return torch.cat([torch.sin(out), torch.cos(out)], dim=1)

    emb_h = embed_1d(embed_dim // 2, grid[0])
    emb_w = embed_1d(embed_dim // 2, grid[1])
    return torch.cat([emb_h, emb_w], dim=1)  # (grid_size*grid_size, embed_dim)


class DiTBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden, hidden_size),
        )
        # adaLN-Zero: predict 6 modulation vectors (shift/scale/gate for attn and mlp)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size),
        )

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        h = modulate(self.norm1(x), shift_msa, scale_msa)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + gate_msa.unsqueeze(1) * attn_out
        h = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(h)
        return x


class FinalLayer(nn.Module):
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size),
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = modulate(self.norm_final(x), shift, scale)
        return self.linear(x)


class DiT(nn.Module):
    """DiT-S/2 scale by default: hidden=384, depth=12, heads=6 (~30M params)."""

    def __init__(
        self,
        img_size=32,
        patch_size=2,
        in_chans=3,
        hidden_size=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4.0,
        num_classes=10,
        class_dropout_prob=0.1,
    ):
        super().__init__()
        self.in_chans = in_chans
        self.out_chans = in_chans
        self.patch_size = patch_size
        self.img_size = img_size

        self.x_embedder = PatchEmbed(img_size, patch_size, in_chans, hidden_size)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = LabelEmbedder(num_classes, hidden_size, class_dropout_prob)

        grid_size = img_size // patch_size
        pos_embed = get_2d_sincos_pos_embed(hidden_size, grid_size)
        self.register_buffer("pos_embed", pos_embed.unsqueeze(0), persistent=False)

        self.blocks = nn.ModuleList([DiTBlock(hidden_size, num_heads, mlp_ratio) for _ in range(depth)])
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_chans)

        self.initialize_weights()

    def initialize_weights(self):
        """DiT reference initialization (Peebles & Xie, facebookresearch/DiT).

        The generic Xavier init must run FIRST and the adaLN-Zero layers be zeroed AFTER it;
        the other order re-randomizes them and the blocks no longer start as the identity.
        """

        def _basic_init(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        self.apply(_basic_init)

        w = self.x_embedder.proj.weight.data  # patch embedding initialized like a linear layer
        nn.init.xavier_uniform_(w.view(w.shape[0], -1))
        nn.init.zeros_(self.x_embedder.proj.bias)
        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # adaLN-Zero: zero every modulation layer and the output projection.
        for block in self.blocks:
            nn.init.zeros_(block.adaLN_modulation[-1].weight)
            nn.init.zeros_(block.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.final_layer.linear.weight)
        nn.init.zeros_(self.final_layer.linear.bias)

    def unpatchify(self, x):
        # x: (B, N, patch_size**2 * C) -> (B, C, H, W)
        p = self.patch_size
        c = self.out_chans
        h = w = int(x.shape[1] ** 0.5)
        x = x.reshape(x.shape[0], h, w, p, p, c)
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(x.shape[0], c, h * p, w * p)

    def forward(self, x, t, y, force_drop_ids=None):
        """
        x: (B, C, H, W) noisy/interpolated image
        t: (B,) flow time in [0, 1]
        y: (B,) integer class labels
        Returns velocity prediction of same shape as x.
        """
        x = self.x_embedder(x) + self.pos_embed
        t_emb = self.t_embedder(t)
        y_emb = self.y_embedder(y, self.training, force_drop_ids)
        c = t_emb + y_emb
        for block in self.blocks:
            x = block(x, c)
        x = self.final_layer(x, c)
        return self.unpatchify(x)

    def forward_with_cfg(self, x, t, y, cfg_scale):
        """Classifier-free guidance: run cond + uncond in one batched pass."""
        B = x.shape[0]
        x_in = torch.cat([x, x], dim=0)
        t_in = torch.cat([t, t], dim=0)
        y_null = torch.full_like(y, self.y_embedder.num_classes)
        y_in = torch.cat([y, y_null], dim=0)
        out = self.forward(x_in, t_in, y_in)
        cond, uncond = out[:B], out[B:]
        return uncond + cfg_scale * (cond - uncond)


MODEL_CONFIGS = {
    # The configuration used for every reported result.
    "DiT-S/2": dict(patch_size=2, hidden_size=384, depth=12, num_heads=6),
    # A few-hundred-thousand-parameter model for tests and smoke runs; not meant to be trained.
    "DiT-tiny": dict(patch_size=4, hidden_size=64, depth=2, num_heads=2),
}


def build_model(name="DiT-S/2", **kwargs):
    """Build a DiT from a named configuration in MODEL_CONFIGS."""
    if name not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model {name!r}; choose from {sorted(MODEL_CONFIGS)}")
    return DiT(**MODEL_CONFIGS[name], **kwargs)


def dit_s_2(**kwargs):
    return build_model("DiT-S/2", **kwargs)


def load_model_from_checkpoint(path, device, use_ema=True):
    """Rebuild the model a train.py checkpoint was saved from and load its (EMA) weights, in eval mode.

    Checkpoints written before `model_name` was stored are DiT-S/2. A weights-only file made by
    `export_ema_weights` holds just the EMA weights, so it cannot be loaded with use_ema=False.
    """
    ckpt = torch.load(path, map_location=device)
    key = "ema" if use_ema else "model"
    if key not in ckpt:
        raise KeyError(f"{path} has no {key!r} weights (a weights-only export holds only 'ema')")
    model = build_model(ckpt.get("model_name", "DiT-S/2"), num_classes=10).to(device)
    model.load_state_dict(ckpt[key])
    return model.eval()


def export_ema_weights(ckpt_path, out_path):
    """Write a small weights-only file (EMA weights + model name + step) from a training checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu")
    torch.save({"ema": ckpt["ema"], "model_name": ckpt.get("model_name", "DiT-S/2"), "step": ckpt["step"]}, out_path)


if __name__ == "__main__":
    m = dit_s_2(num_classes=10)
    n_params = sum(p.numel() for p in m.parameters())
    print(f"Params: {n_params / 1e6:.1f}M")
    x = torch.randn(4, 3, 32, 32)
    t = torch.rand(4)
    y = torch.randint(0, 10, (4,))
    out = m(x, t, y)
    print(out.shape)
