"""YunMo Diffusion Transformer (DiT) for anime/donghua video generation.

Tensor shape conventions throughout this module:
- Input video latent: ``(B, C_in, T, H, W)``
- Patchified latent tokens: ``(B, T', H', W', D)`` where ``T'=T//pt, H'=H//ph, W'=W//pw``
- Spatial attention tokens: ``(B * T', H' * W', D)``
- Temporal attention tokens: ``(B * H' * W', T', D)``
- Full attention tokens: ``(B, T' * H' * W', D)``
- Text token embeddings: ``(B, L, D_text)`` with mask ``(B, L)``
- Timestep conditioning vector: ``(B, D)``
- Output velocity prediction: ``(B, C_out, T, H, W)``
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization for QK stability."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize along last dimension: ``(..., D) -> (..., D)``."""
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


def _compute_rope_1d(positions: torch.Tensor, dim: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute 1D rotary cos/sin tables for ``positions: (N,)`` and even ``dim``."""
    if dim == 0:
        empty = torch.ones((positions.shape[0], 0), device=positions.device, dtype=torch.float32)
        return empty, torch.zeros_like(empty)
    half = dim // 2
    freqs = torch.exp(
        -math.log(theta) * torch.arange(0, half, device=positions.device, dtype=torch.float32) / max(1, half)
    )
    angles = positions.float().unsqueeze(-1) * freqs.unsqueeze(0)  # (N, half)
    cos = torch.cos(angles).repeat_interleave(2, dim=-1)  # (N, dim)
    sin = torch.sin(angles).repeat_interleave(2, dim=-1)  # (N, dim)
    return cos, sin


def _apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embedding to ``x: (B, H, N, D_head)`` using ``cos, sin: (N, D_rope)``."""
    d_rope = cos.shape[-1]
    if d_rope == 0:
        return x
    x_rot = x[..., :d_rope]
    x_pass = x[..., d_rope:]
    x1 = x_rot[..., 0::2]
    x2 = x_rot[..., 1::2]
    rotated = torch.stack([-x2, x1], dim=-1).flatten(-2)
    c = cos.unsqueeze(0).unsqueeze(0).to(dtype=x.dtype)
    s = sin.unsqueeze(0).unsqueeze(0).to(dtype=x.dtype)
    out = x_rot * c + rotated * s
    return torch.cat([out, x_pass], dim=-1) if x_pass.shape[-1] > 0 else out


def split_rope_dims(head_dim: int) -> tuple[int, int, int]:
    """Split ``head_dim`` into even dimensions ``(d_t, d_h, d_w)`` for 3D RoPE."""
    pairs = head_dim // 2
    p_t = pairs // 3
    p_h = (pairs - p_t) // 2
    p_w = pairs - p_t - p_h
    return p_t * 2, p_h * 2, p_w * 2


def build_rope_tables(
    t_len: int,
    h_len: int,
    w_len: int,
    head_dim: int,
    device: torch.device,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Build 1D, 2D (spatial), and 3D rotary cos/sin tables for variable ``(T', H', W')``."""
    d_t, d_h, d_w = split_rope_dims(head_dim)
    pos_t = torch.arange(t_len, device=device)
    pos_h = torch.arange(h_len, device=device)
    pos_w = torch.arange(w_len, device=device)

    cos_t, sin_t = _compute_rope_1d(pos_t, d_t)
    cos_h, sin_h = _compute_rope_1d(pos_h, d_h)
    cos_w, sin_w = _compute_rope_1d(pos_w, d_w)

    # 2D spatial: (H'*W', d_h + d_w)
    grid_h, grid_w = torch.meshgrid(torch.arange(h_len, device=device), torch.arange(w_len, device=device), indexing="ij")
    gh_flat, gw_flat = grid_h.reshape(-1), grid_w.reshape(-1)
    cos_2d = torch.cat([cos_h[gh_flat], cos_w[gw_flat]], dim=-1)
    sin_2d = torch.cat([sin_h[gh_flat], sin_w[gw_flat]], dim=-1)

    # 3D full: (T'*H'*W', d_t + d_h + d_w)
    gt, gh, gw = torch.meshgrid(
        torch.arange(t_len, device=device),
        torch.arange(h_len, device=device),
        torch.arange(w_len, device=device),
        indexing="ij",
    )
    cos_3d = torch.cat([cos_t[gt.reshape(-1)], cos_h[gh.reshape(-1)], cos_w[gw.reshape(-1)]], dim=-1)
    sin_3d = torch.cat([sin_t[gt.reshape(-1)], sin_h[gh.reshape(-1)], sin_w[gw.reshape(-1)]], dim=-1)

    return {
        "temporal": (cos_t, sin_t),
        "spatial": (cos_2d, sin_2d),
        "full": (cos_3d, sin_3d),
    }


class TimestepEmbedder(nn.Module):
    """Sinusoidal timestep embedding followed by a 2-layer SiLU MLP: ``(B,) -> (B, D)``."""

    def __init__(self, hidden_size: int, frequency_dim: int = 256) -> None:
        super().__init__()
        self.frequency_dim = frequency_dim
        self.mlp = nn.Sequential(
            nn.Linear(frequency_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Embed scalar timesteps ``t: (B,)`` into ``(B, hidden_size)``."""
        half = self.frequency_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(0, half, device=t.device, dtype=torch.float32) / max(1, half)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.frequency_dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb.to(dtype=self.mlp[0].weight.dtype))


class SelfAttention(nn.Module):
    """Multi-head self-attention with QK-RMSNorm, optional RoPE, and PyTorch SDPA."""

    def __init__(self, hidden_size: int, num_heads: int) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(f"hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads})")
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.qkv = nn.Linear(hidden_size, hidden_size * 3)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(hidden_size, hidden_size)

    def forward(
        self,
        x: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Apply self-attention: ``(B_eff, N, D) -> (B_eff, N, D)``."""
        qkv = self.qkv(x)
        q, k, v = rearrange(qkv, "b n (three h d) -> three b h n d", three=3, h=self.num_heads)
        q = self.q_norm(q)
        k = self.k_norm(k)
        if rope is not None:
            cos, sin = rope
            q = _apply_rotary(q, cos, sin)
            k = _apply_rotary(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v)
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.proj(out)


class CrossAttention(nn.Module):
    """Multi-head cross-attention to text tokens with QK-RMSNorm and PyTorch SDPA."""

    def __init__(self, hidden_size: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.kv_proj = nn.Linear(hidden_size, hidden_size * 2)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(hidden_size, hidden_size)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Cross-attend ``x: (B, N, D)`` to ``context: (B, L, D)`` with optional ``context_mask: (B, L)``."""
        q = rearrange(self.q_proj(x), "b n (h d) -> b h n d", h=self.num_heads)
        kv = rearrange(self.kv_proj(context), "b l (two h d) -> two b h l d", two=2, h=self.num_heads)
        k, v = kv[0], kv[1]
        q = self.q_norm(q)
        k = self.k_norm(k)

        attn_mask: torch.Tensor | None = None
        if context_mask is not None:
            # Boolean mask: True means attend, shape (B, 1, 1, L)
            attn_mask = context_mask.bool().unsqueeze(1).unsqueeze(2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.out_proj(out)


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class YunMoDiTBlock(nn.Module):
    """Transformer block: adaLN-Zero -> spatial/temporal (or full) self-attn -> cross-attn -> MLP."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        attention_mode: str = "factorized",
    ) -> None:
        super().__init__()
        self.attention_mode = attention_mode
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.norm_cross = nn.LayerNorm(hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

        if attention_mode == "factorized":
            self.spatial_attn = SelfAttention(hidden_size, num_heads)
            self.temporal_attn = SelfAttention(hidden_size, num_heads)
        elif attention_mode == "full":
            self.full_attn = SelfAttention(hidden_size, num_heads)
        else:
            raise ValueError(f"Unsupported attention_mode '{attention_mode}'. Expected 'factorized' or 'full'.")

        self.cross_attn = CrossAttention(hidden_size, num_heads)

        mlp_hidden = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden, hidden_size),
        )
        # adaLN-Zero: (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size),
        )
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor | None,
        grid_shape: tuple[int, int, int],
        ropes: dict[str, tuple[torch.Tensor, torch.Tensor]] | None,
    ) -> torch.Tensor:
        """Process ``x: (B, T'*H'*W', D)`` with conditioning ``c: (B, D)`` and text ``context: (B, L, D)``."""
        t_len, h_len, w_len = grid_shape
        b = x.shape[0]
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)

        h = _modulate(self.norm1(x), shift_msa, scale_msa)
        if self.attention_mode == "factorized":
            # Spatial attention within each frame: (B*T', H'*W', D)
            h_sp = rearrange(h, "b (t hw) d -> (b t) hw d", t=t_len, hw=h_len * w_len)
            h_sp = self.spatial_attn(h_sp, rope=ropes["spatial"] if ropes else None)
            h = rearrange(h_sp, "(b t) hw d -> b (t hw) d", b=b, t=t_len)

            # Temporal attention across frames at each spatial position: (B*H'*W', T', D)
            h_tp = rearrange(h, "b (t hw) d -> (b hw) t d", t=t_len, hw=h_len * w_len)
            h_tp = self.temporal_attn(h_tp, rope=ropes["temporal"] if ropes else None)
            h = rearrange(h_tp, "(b hw) t d -> b (t hw) d", b=b, hw=h_len * w_len)
        else:
            h = self.full_attn(h, rope=ropes["full"] if ropes else None)

        x = x + gate_msa.unsqueeze(1) * h
        x = x + self.cross_attn(self.norm_cross(x), context=context, context_mask=context_mask)
        h_mlp = self.mlp(_modulate(self.norm2(x), shift_mlp, scale_mlp))
        x = x + gate_mlp.unsqueeze(1) * h_mlp
        return x


class FinalLayer(nn.Module):
    """Final adaLN + zero-initialized linear projection to patch pixels/latents."""

    def __init__(self, hidden_size: int, patch_volume: int, out_channels: int) -> None:
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size),
        )
        self.linear = nn.Linear(hidden_size, patch_volume * out_channels)
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """Project ``x: (B, N, D)`` -> ``(B, N, pt*ph*pw*C_out)``."""
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = _modulate(self.norm_final(x), shift, scale)
        return self.linear(x)


class YunMoDiT(nn.Module):
    """YunMo 3D Diffusion Transformer for anime/donghua video latents."""

    def __init__(
        self,
        in_channels: int = 16,
        out_channels: int | None = None,
        hidden_size: int = 256,
        depth: int = 8,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        text_dim: int = 512,
        attention_mode: str = "factorized",
        pos_embed: str = "rope_3d",
        use_pooled_text: bool = True,
        gradient_checkpointing: bool = False,
        max_learned_positions: tuple[int, int, int] = (32, 64, 64),
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels if out_channels is not None else in_channels
        self.hidden_size = hidden_size
        self.depth = depth
        self.num_heads = num_heads
        self.patch_size = tuple(patch_size)
        self.attention_mode = attention_mode
        self.pos_embed_mode = pos_embed
        self.use_pooled_text = use_pooled_text
        self.gradient_checkpointing = gradient_checkpointing

        pt, ph, pw = self.patch_size
        self.patch_embed = nn.Conv3d(
            in_channels,
            hidden_size,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.text_proj = nn.Linear(text_dim, hidden_size)
        self.pooled_text_proj = nn.Linear(hidden_size, hidden_size) if use_pooled_text else None

        if pos_embed == "learned":
            max_t, max_h, max_w = max_learned_positions
            self.pos_t = nn.Parameter(torch.randn(1, max_t, 1, 1, hidden_size) * 0.02)
            self.pos_h = nn.Parameter(torch.randn(1, 1, max_h, 1, hidden_size) * 0.02)
            self.pos_w = nn.Parameter(torch.randn(1, 1, 1, max_w, hidden_size) * 0.02)
        elif pos_embed != "rope_3d":
            raise ValueError(f"Unsupported pos_embed '{pos_embed}'. Expected 'rope_3d' or 'learned'.")

        self.blocks = nn.ModuleList(
            [
                YunMoDiTBlock(
                    hidden_size=hidden_size,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    attention_mode=attention_mode,
                )
                for _ in range(depth)
            ]
        )
        self.final_layer = FinalLayer(hidden_size, pt * ph * pw, self.out_channels)

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> YunMoDiT:
        """Instantiate YunMoDiT from a parsed YAML configuration dictionary."""
        m_cfg = cfg["model"]
        v_cfg = cfg.get("vae", {})
        hw_cfg = cfg.get("hardware", {})
        patch_raw = m_cfg.get("patch_size", [1, 2, 2])
        return cls(
            in_channels=int(v_cfg.get("latent_channels", 16)),
            hidden_size=int(m_cfg["hidden_size"]),
            depth=int(m_cfg["depth"]),
            num_heads=int(m_cfg["num_heads"]),
            mlp_ratio=float(m_cfg.get("mlp_ratio", 4.0)),
            patch_size=(int(patch_raw[0]), int(patch_raw[1]), int(patch_raw[2])),
            text_dim=int(m_cfg.get("text_dim", 512)),
            attention_mode=str(m_cfg.get("attention_mode", "factorized")),
            pos_embed=str(m_cfg.get("pos_embed", "rope_3d")),
            use_pooled_text=bool(m_cfg.get("use_pooled_text", True)),
            gradient_checkpointing=bool(hw_cfg.get("gradient_checkpointing", False)),
        )

    def _unpatchify(self, x: torch.Tensor, grid_shape: tuple[int, int, int]) -> torch.Tensor:
        """Unpatchify ``x: (B, T'*H'*W', pt*ph*pw*C_out)`` -> ``(B, C_out, T, H, W)``."""
        t_len, h_len, w_len = grid_shape
        pt, ph, pw = self.patch_size
        return rearrange(
            x,
            "b (t h w) (pt ph pw c) -> b c (t pt) (h ph) (w pw)",
            t=t_len,
            h=h_len,
            w=w_len,
            pt=pt,
            ph=ph,
            pw=pw,
            c=self.out_channels,
        )

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        text_emb: torch.Tensor,
        text_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass of YunMoDiT.

        Args:
            x: Noisy latent tensor ``(B, C_in, T, H, W)``.
            t: Diffusion/flow timesteps ``(B,)``.
            text_emb: Frozen text encoder embeddings ``(B, L, D_text)``.
            text_mask: Optional attention mask ``(B, L)``.

        Returns:
            Predicted velocity tensor ``(B, C_out, T, H, W)``.
        """
        pt, ph, pw = self.patch_size
        _, _, t_in, h_in, w_in = x.shape
        if t_in % pt != 0 or h_in % ph != 0 or w_in % pw != 0:
            raise ValueError(
                f"Input latent spatial/temporal dims {(t_in, h_in, w_in)} must be divisible by patch_size {self.patch_size}"
            )

        # Patch embed: (B, C_in, T, H, W) -> (B, D, T', H', W')
        patches = self.patch_embed(x)
        t_len, h_len, w_len = patches.shape[2], patches.shape[3], patches.shape[4]
        grid_shape = (t_len, h_len, w_len)

        tokens = rearrange(patches, "b d t h w -> b t h w d")
        if self.pos_embed_mode == "learned":
            tokens = tokens + self.pos_t[:, :t_len] + self.pos_h[:, :, :h_len] + self.pos_w[:, :, :, :w_len]
            ropes = None
        else:
            ropes = build_rope_tables(t_len, h_len, w_len, self.hidden_size // self.num_heads, x.device)

        tokens = rearrange(tokens, "b t h w d -> b (t h w) d")

        context = self.text_proj(text_emb)
        c = self.t_embedder(t)
        if self.pooled_text_proj is not None:
            if text_mask is not None:
                mask_f = text_mask.unsqueeze(-1).to(dtype=context.dtype)
                pooled = (context * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
            else:
                pooled = context.mean(dim=1)
            c = c + self.pooled_text_proj(pooled)

        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                tokens = torch.utils.checkpoint.checkpoint(
                    block,
                    tokens,
                    c,
                    context,
                    text_mask,
                    grid_shape,
                    ropes,
                    use_reentrant=False,
                )
            else:
                tokens = block(tokens, c, context, text_mask, grid_shape, ropes)

        out = self.final_layer(tokens, c)
        return self._unpatchify(out, grid_shape)

