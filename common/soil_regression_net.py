"""Spatial and tabular encoders for environmental prediction.

The default spatial path applies a convolutional stem, two successive
multiscale residual blocks each followed by CBAM, coordinate attention,
and parallel average and max pooling. The tabular path uses a feature
tokenizer and a pre-norm Transformer. The prediction head projects the
concatenated features and applies two residual gated feed-forward blocks.
"""

from __future__ import annotations

import random
from typing import Final

import torch
import torch.nn as nn
import torch.nn.functional as F

# Encoder defaults. Constructor arguments override the attention switches.
USE_CBAM: Final = True
USE_COORD_ATT: Final = True
# Hidden-width multiplier for the gated fusion blocks.
SWIGLU_MULT: Final = 3
# Hidden-width multiplier for the tabular feed-forward layers.
TAB_FFN_MULT: Final = 4

# The tabular encoder can use either self-attention or a residual MLP.
USE_FT_TRANSFORMER_TAB: Final = True
FT_N_LAYERS: Final = 2
FT_N_HEADS: Final = 4
FT_ATTN_DROPOUT: Final = 0.2


class _GeluFFN(nn.Module):
    """Feed-forward layer with GELU activation for tabular features."""

    def __init__(self, dim: int, mult: int = TAB_FFN_MULT, dropout: float = 0.0) -> None:
        super().__init__()
        inner = max(8, int(dim * mult))
        self.fc1 = nn.Linear(dim, inner)
        self.fc2 = nn.Linear(inner, dim)
        self.drop = nn.Dropout(float(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.drop(x)
        return self.fc2(x)


class _ResidualGeluFFN(nn.Module):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.ff = _GeluFFN(dim, TAB_FFN_MULT, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.ff(self.norm(x))


class _FusionSwiGLUFFN(nn.Module):
    """Gate the SiLU branch with sigmoid(g / tau) before output projection.

    The gate temperature tau is a positive, learnable scalar.
    """

    def __init__(self, dim: int, mult: int = SWIGLU_MULT, dropout: float = 0.0) -> None:
        super().__init__()
        inner = max(8, int(dim * mult))
        self.w12 = nn.Linear(dim, inner * 2, bias=False)
        self.wo = nn.Linear(inner, dim, bias=False)
        self.drop = nn.Dropout(float(dropout))
        self._log_tau = nn.Parameter(torch.zeros(()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x12 = self.w12(x)
        g, u = x12.chunk(2, dim=-1)
        tau = F.softplus(self._log_tau) + 1e-4
        gate = torch.sigmoid(g / tau)
        hidden = gate * F.silu(u)
        return self.wo(self.drop(hidden))


class _ResidualFusionSwiGLU(nn.Module):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.ff = _FusionSwiGLUFFN(dim, SWIGLU_MULT, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.ff(self.norm(x))


class _FtEncoderLayer(nn.Module):
    """Pre-norm self-attention followed by a residual GELU feed-forward layer."""

    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        nh = int(n_heads)
        while nh > 1 and d_model % nh != 0:
            nh -= 1
        nh = max(1, nh)
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            d_model, num_heads=nh, dropout=float(dropout), batch_first=True
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = _GeluFFN(d_model, TAB_FFN_MULT, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + a
        x = x + self.ff(self.norm2(x))
        return x


class _FtTransformerTabular(nn.Module):
    """Encode numeric features with an FT-Transformer (Gorishniy et al.).

    Each feature has its own affine embedding. The encoder prepends a
    learned CLS token and returns its normalized representation.
    """

    def __init__(
        self,
        n_features: int,
        d_token: int,
        *,
        n_layers: int,
        n_heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.n_features = int(n_features)
        self.d_token = int(d_token)
        self.weight = nn.Parameter(torch.empty(self.n_features, self.d_token))
        self.bias = nn.Parameter(torch.empty(self.n_features, self.d_token))
        self.cls = nn.Parameter(torch.empty(1, 1, self.d_token))
        nn.init.normal_(self.weight, std=0.02)
        nn.init.zeros_(self.bias)
        nn.init.normal_(self.cls, std=0.02)
        self.layers = nn.ModuleList(
            [
                _FtEncoderLayer(self.d_token, n_heads, dropout)
                for _ in range(max(1, int(n_layers)))
            ]
        )
        self.out_norm = nn.LayerNorm(self.d_token)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 2:
            raise ValueError(f"tab expects (B,F), got {tuple(x.shape)}")
        b, f = x.shape
        if f != self.n_features:
            raise ValueError(f"tabular n_features={self.n_features}, got F={f}")
        tok = x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)
        cls = self.cls.expand(b, -1, -1)
        h = torch.cat([cls, tok], dim=1)
        for layer in self.layers:
            h = layer(h)
        return self.out_norm(h[:, 0])


class _ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        r = max(1, min(int(reduction), max(1, channels // 4)))
        hidden = max(8, channels // r)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        ap = F.adaptive_avg_pool2d(x, 1).view(b, c)
        mp = F.adaptive_max_pool2d(x, 1).view(b, c)
        w = torch.sigmoid(self.mlp(ap) + self.mlp(mp)).view(b, c, 1, 1)
        return x * w


class _SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        k = int(kernel_size)
        p = k // 2
        self.conv = nn.Conv2d(2, 1, k, padding=p, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(dim=1, keepdim=True)
        mx, _ = x.max(dim=1, keepdim=True)
        m = torch.cat([avg, mx], dim=1)
        w = torch.sigmoid(self.conv(m))
        return x * w


class _CBAM(nn.Module):
    def __init__(self, channels: int, reduction: int = 8, spatial_k: int = 7) -> None:
        super().__init__()
        self.ca = _ChannelAttention(channels, reduction=reduction)
        self.sa = _SpatialAttention(kernel_size=min(spatial_k, 7))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.sa(self.ca(x))


class _MultiScaleContextResidual(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, patch_size: int = 11) -> None:
        super().__init__()
        mid = max(32, in_channels // 3)
        if patch_size <= 7:
            dilations = [1, 1, 2]
        elif patch_size <= 11:
            dilations = [1, 2, 3]
        else:
            dilations = [1, 2, 4]
        self.b0 = nn.Sequential(
            nn.Conv2d(in_channels, mid, 3, padding=dilations[0], dilation=dilations[0], bias=False),
            nn.BatchNorm2d(mid),
            nn.GELU(),
        )
        self.b1 = nn.Sequential(
            nn.Conv2d(in_channels, mid, 3, padding=dilations[1], dilation=dilations[1], bias=False),
            nn.BatchNorm2d(mid),
            nn.GELU(),
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(in_channels, mid, 3, padding=dilations[2], dilation=dilations[2], bias=False),
            nn.BatchNorm2d(mid),
            nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.Conv2d(3 * mid, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.skip = (
            nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, bias=False), nn.BatchNorm2d(out_channels))
            if in_channels != out_channels
            else nn.Identity()
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.proj(torch.cat([self.b0(x), self.b1(x), self.b2(x)], dim=1))
        return self.act(out + self.skip(x))


class _PlainContextResidual(nn.Module):
    """Single-scale residual block for use without multiscale context."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.skip = (
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            if in_channels != out_channels
            else nn.Identity()
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x) + self.skip(x))


class _CoordAtt2d(nn.Module):
    def __init__(self, channels: int, reduction: int = 32) -> None:
        super().__init__()
        mip = max(8, channels // int(reduction))
        self.conv1 = nn.Conv2d(channels, mip, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.GELU()
        self.conv_h = nn.Conv2d(mip, channels, kernel_size=1, bias=False)
        self.conv_w = nn.Conv2d(mip, channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        xh = F.adaptive_avg_pool2d(x, (h, 1))
        xw = F.adaptive_avg_pool2d(x, (1, w))
        xw = xw.permute(0, 1, 3, 2)
        y = torch.cat([xh, xw], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)
        xh_attn, xw_attn = torch.split(y, [h, w], dim=2)
        xw_attn = xw_attn.permute(0, 1, 3, 2)
        a_h = torch.sigmoid(self.conv_h(xh_attn))
        a_w = torch.sigmoid(self.conv_w(xw_attn))
        return x * a_h * a_w


class SoilRegressionNet(nn.Module):
    """Predict from raster patches and tabular features.

    Inputs have shapes (batch, channels, height, width) and (batch, features).
    The default head returns one regression value per sample. Setting
    num_classes to at least two returns class logits instead.
    """

    def __init__(
        self,
        n_patch_channels: int,
        n_tabular_features: int,
        patch_hidden: int = 128,
        tab_hidden: int = 128,
        fusion_hidden: int = 256,
        dropout: float = 0.12,
        patch_size: int = 11,
        use_nan_mask: bool = False,
        spatial_aug: bool = True,
        num_classes: int | None = None,
        use_cbam: bool = USE_CBAM,
        use_coord_att: bool = USE_COORD_ATT,
        use_ft_transformer_tab: bool = USE_FT_TRANSFORMER_TAB,
        use_swiglu_fusion: bool = True,
        use_multiscale_context: bool = True,
        use_tail_head: bool = False,
        use_tail_prototypes: bool = True,
        tail_num_prototypes: int = 4,
        tail_threshold_z: float = 0.0,
        tail_gate_temperature: float = 1.0,
        tail_head_mode: str = "v1",
        use_quantile_head: bool = False,
        tail_mix_threshold: float = 0.5,
        tail_mix_temperature: float = 0.15,
        tail_target_mode: str = "raw",
        tail_target_mean: float = 0.0,
        tail_target_scale: float = 1.0,
        tail_raw_unit: float = 1.0,
        n_spatial_basis_features: int = 0,
        spatial_basis_hidden: int = 48,
    ) -> None:
        super().__init__()
        if n_patch_channels < 1 or n_tabular_features < 1:
            raise ValueError("patch channels and tabular dim must be >= 1")
        if num_classes is not None and int(num_classes) < 2:
            raise ValueError("num_classes must be >= 2 when set")
        self.num_classes: int | None = int(num_classes) if num_classes is not None else None
        if use_tail_head and self.num_classes is not None:
            raise ValueError("tail-aware head is only available for scalar regression")

        self.spatial_aug = spatial_aug
        self.use_nan_mask = use_nan_mask
        in_ch = n_patch_channels + (1 if use_nan_mask else 0)
        h = int(patch_hidden)
        sa_kernel = min(7, max(3, patch_size // 2 * 2 - 1)) if patch_size <= 9 else 7

        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, h, 3, padding=1, bias=False),
            nn.BatchNorm2d(h),
            nn.GELU(),
            nn.Conv2d(h, h, 3, padding=1, bias=False),
            nn.BatchNorm2d(h),
            nn.GELU(),
        )
        context_factory = (
            (lambda: _MultiScaleContextResidual(h, h, patch_size=patch_size))
            if use_multiscale_context
            else (lambda: _PlainContextResidual(h, h))
        )
        self.ms1 = context_factory()
        self.use_multiscale_context = bool(use_multiscale_context)
        self.use_cbam = bool(use_cbam)
        self.use_coord_att = bool(use_coord_att)
        self.use_swiglu_fusion = bool(use_swiglu_fusion)
        self.cbam1 = _CBAM(h, reduction=8, spatial_k=sa_kernel) if self.use_cbam else nn.Identity()
        self.ms2 = context_factory()
        self.cbam2 = _CBAM(h, reduction=8, spatial_k=sa_kernel) if self.use_cbam else nn.Identity()
        self.coord_att = _CoordAtt2d(h) if self.use_coord_att else None

        self.pool_a = nn.AdaptiveAvgPool2d(1)
        self.pool_m = nn.AdaptiveMaxPool2d(1)

        th = int(tab_hidden)
        self.n_spatial_basis_features = max(0, int(n_spatial_basis_features))
        self.n_environment_features = int(n_tabular_features) - self.n_spatial_basis_features
        if self.n_environment_features < 1:
            raise ValueError("At least one non-spatial environmental feature is required")
        self.use_ft_tab = bool(use_ft_transformer_tab)
        if self.use_ft_tab:
            self.ft_tab = _FtTransformerTabular(
                self.n_environment_features,
                th,
                n_layers=int(FT_N_LAYERS),
                n_heads=int(FT_N_HEADS),
                dropout=float(FT_ATTN_DROPOUT),
            )
            self.tab_in = None
            self.tab_ln = None
            self.tab_blocks = None
        else:
            self.ft_tab = None
            self.tab_in = nn.Linear(self.n_environment_features, th)
            self.tab_ln = nn.LayerNorm(th)
            d1 = float(dropout)
            d2 = float(dropout * 0.75)
            self.tab_blocks = nn.Sequential(
                _ResidualGeluFFN(th, d1),
                _ResidualGeluFFN(th, d2),
            )

        if self.n_spatial_basis_features:
            sh = max(8, int(spatial_basis_hidden))
            self.spatial_basis_branch = nn.Sequential(
                nn.Linear(self.n_spatial_basis_features, sh),
                nn.LayerNorm(sh),
                nn.GELU(),
                _ResidualGeluFFN(sh, float(dropout) * 0.5),
            )
        else:
            sh = 0
            self.spatial_basis_branch = None

        fused_in = 2 * h + th + sh
        fh = int(fusion_hidden)
        n_head_out = 1 if self.num_classes is None else int(self.num_classes)
        self.fused_in = fused_in
        self.head_proj = nn.Linear(fused_in, fh)
        self.head_ln0 = nn.LayerNorm(fh)
        fusion_block = _ResidualFusionSwiGLU if self.use_swiglu_fusion else _ResidualGeluFFN
        self.head_blk1 = fusion_block(fh, dropout)
        self.head_blk2 = fusion_block(fh, dropout * 0.5)
        self.head_out = nn.Linear(fh, n_head_out)
        self.use_tail_head = bool(use_tail_head)
        self.use_tail_prototypes = bool(use_tail_prototypes and self.use_tail_head)
        self.tail_head_mode = str(tail_head_mode)
        if self.tail_head_mode not in {"v1", "v2_increment"}:
            raise ValueError(f"Unknown tail_head_mode: {self.tail_head_mode!r}")
        self.use_quantile_head = bool(use_quantile_head and self.use_tail_head)
        self.tail_num_prototypes = max(1, int(tail_num_prototypes))
        self.tail_gate_temperature = max(float(tail_gate_temperature), 1e-3)
        if not 0.0 < float(tail_mix_threshold) < 1.0:
            raise ValueError("tail_mix_threshold must be between 0 and 1")
        self.tail_mix_temperature = max(float(tail_mix_temperature), 1e-3)
        self.tail_target_mode = str(tail_target_mode).strip().lower()
        if self.tail_target_mode not in {"raw", "log1p", "sqrt", "asinh"}:
            raise ValueError(f"Unknown tail_target_mode: {self.tail_target_mode!r}")
        self.tail_raw_unit = max(float(tail_raw_unit), 1e-6)
        if self.use_tail_head:
            self.register_buffer(
                "tail_threshold_z",
                torch.tensor(float(tail_threshold_z), dtype=torch.float32),
            )
            if self.tail_head_mode == "v2_increment":
                self.register_buffer(
                    "tail_target_mean",
                    torch.tensor(float(tail_target_mean), dtype=torch.float32),
                )
                self.register_buffer(
                    "tail_target_scale",
                    torch.tensor(max(float(tail_target_scale), 1e-8), dtype=torch.float32),
                )
            if self.use_tail_prototypes:
                self.tail_prototypes = nn.Parameter(torch.empty(self.tail_num_prototypes, fh))
                self.tail_query = nn.Linear(fh, fh, bias=False)
                self.tail_context = nn.Linear(2 * fh, fh)
                self.tail_logit_scale = nn.Parameter(torch.tensor(2.3025851))
                nn.init.normal_(self.tail_prototypes, std=0.02)
            else:
                self.register_parameter("tail_prototypes", None)
                self.register_parameter("tail_logit_scale", None)
                self.tail_query = None
                self.tail_context = None
            self.tail_norm = nn.LayerNorm(fh)
            self.tail_block = fusion_block(fh, dropout * 0.5)
            self.tail_excess_out = nn.Linear(fh, 1)
            self.tail_gate_out = nn.Linear(fh, 1)
            if self.use_quantile_head:
                self.tail_quantile_out = nn.Linear(fh, 4)
            else:
                self.tail_quantile_out = None
            self.register_buffer(
                "tail_mix_threshold_logit",
                torch.logit(torch.tensor(float(tail_mix_threshold), dtype=torch.float32)),
            )
        self._init_weights()
        if self.use_tail_head:
            # A bias of log(0.1 / 0.9) gives a sigmoid value of 0.1 at unit temperature.
            nn.init.constant_(self.tail_gate_out.bias, -2.1972246)
            nn.init.constant_(self.tail_excess_out.bias, -2.0)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
                if hasattr(m, "weight") and m.weight is not None:
                    nn.init.ones_(m.weight)
                if hasattr(m, "bias") and m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _spatial_augment(self, patch: torch.Tensor) -> torch.Tensor:
        if not self.training or not self.spatial_aug:
            return patch
        if random.random() > 0.5:
            patch = torch.flip(patch, dims=[-1])
        if random.random() > 0.5:
            patch = torch.flip(patch, dims=[-2])
        k = random.randint(0, 3)
        if k > 0:
            patch = torch.rot90(patch, k, dims=[-2, -1])
        return patch

    def _fused_features(self, patch: torch.Tensor, tab: torch.Tensor) -> torch.Tensor:
        if self.use_nan_mask:
            nan_mask = torch.isnan(patch).any(dim=1, keepdim=True).float()
            patch = torch.nan_to_num(patch, nan=0.0)
            patch = torch.cat([patch, nan_mask], dim=1)
        else:
            patch = torch.nan_to_num(patch, nan=0.0, posinf=0.0, neginf=0.0)

        patch = self._spatial_augment(patch)
        z = self.stem(patch)
        z = self.cbam1(self.ms1(z))
        z = self.cbam2(self.ms2(z))
        if self.coord_att is not None:
            z = self.coord_att(z)
        z_vec = torch.cat([self.pool_a(z).flatten(1), self.pool_m(z).flatten(1)], dim=1)

        environment_tab = (
            tab[:, : self.n_environment_features]
            if self.n_spatial_basis_features
            else tab
        )
        if self.use_ft_tab:
            t = self.ft_tab(environment_tab)
        else:
            assert self.tab_in is not None and self.tab_ln is not None and self.tab_blocks is not None
            t = self.tab_ln(self.tab_in(environment_tab))
            t = self.tab_blocks(t)
        fused_parts = [z_vec, t]
        if self.spatial_basis_branch is not None:
            spatial_tab = tab[:, self.n_environment_features :]
            fused_parts.append(self.spatial_basis_branch(spatial_tab))
        x = torch.cat(fused_parts, dim=1)
        x = self.head_ln0(self.head_proj(x))
        x = self.head_blk1(x)
        x = self.head_blk2(x)
        return x

    def forward_components(
        self, patch: torch.Tensor, tab: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Return predictions, tail components and gate diagnostics.

        Fields ending in _z use the standardized target scale. The increment
        head also returns concentrations on the original scale in _raw fields.
        """

        if not self.use_tail_head:
            raise RuntimeError("forward_components requires use_tail_head=True")
        x = self._fused_features(patch, tab)
        bulk_z = self.head_out(x).squeeze(-1)
        if self.use_tail_prototypes:
            assert self.tail_query is not None and self.tail_context is not None
            assert self.tail_prototypes is not None
            query = F.normalize(self.tail_query(x), dim=-1)
            prototypes = F.normalize(self.tail_prototypes, dim=-1)
            assert self.tail_logit_scale is not None
            logit_scale = torch.exp(torch.clamp(self.tail_logit_scale, min=0.0, max=4.6051702))
            attention = torch.softmax(
                logit_scale * torch.matmul(query, prototypes.transpose(0, 1)), dim=-1
            )
            context = torch.matmul(attention, prototypes)
            tail_features = self.tail_context(torch.cat((x, context), dim=-1))
        else:
            attention = x.new_zeros((x.shape[0], 0))
            tail_features = x
        tail_features = self.tail_block(self.tail_norm(tail_features))
        tail_excess_z = F.softplus(self.tail_excess_out(tail_features).squeeze(-1))
        gate_logit = self.tail_gate_out(tail_features).squeeze(-1)
        gate_probability = torch.sigmoid(gate_logit / self.tail_gate_temperature)
        if self.tail_head_mode == "v2_increment":
            # Use a separate threshold and temperature to scale the positive tail increment.
            mix_probability = torch.sigmoid(
                (gate_logit - self.tail_mix_threshold_logit.to(gate_logit.dtype))
                / self.tail_mix_temperature
            )
            mean = self.tail_target_mean.to(bulk_z.dtype)
            scale = self.tail_target_scale.to(bulk_z.dtype)
            bulk_transformed = bulk_z * scale + mean
            if self.tail_target_mode == "log1p":
                bulk_raw = torch.expm1(torch.clamp(bulk_transformed, max=15.0))
            elif self.tail_target_mode == "sqrt":
                bulk_raw = torch.square(torch.clamp(bulk_transformed, min=0.0))
            elif self.tail_target_mode == "asinh":
                bulk_raw = torch.sinh(torch.clamp(bulk_transformed, min=-10.0, max=10.0))
            else:
                bulk_raw = bulk_transformed
            bulk_raw = torch.clamp(bulk_raw, min=0.0)
            tail_excess_raw = tail_excess_z * self.tail_raw_unit
            tail_raw = bulk_raw + tail_excess_raw
            prediction_raw = bulk_raw + mix_probability * tail_excess_raw

            def raw_to_z(raw: torch.Tensor) -> torch.Tensor:
                if self.tail_target_mode == "log1p":
                    transformed = torch.log1p(torch.clamp(raw, min=0.0))
                elif self.tail_target_mode == "sqrt":
                    transformed = torch.sqrt(torch.clamp(raw, min=0.0))
                elif self.tail_target_mode == "asinh":
                    transformed = torch.asinh(raw)
                else:
                    transformed = raw
                return (transformed - mean) / scale

            tail_z = raw_to_z(tail_raw)
            prediction_z = raw_to_z(prediction_raw)
        else:
            mix_probability = gate_probability
            tail_z = self.tail_threshold_z.to(tail_excess_z.dtype) + tail_excess_z
            prediction_z = (1.0 - gate_probability) * bulk_z + gate_probability * tail_z
            tail_excess_raw = x.new_zeros(x.shape[0])
            tail_raw = x.new_zeros(x.shape[0])
            prediction_raw = x.new_zeros(x.shape[0])
        if self.tail_quantile_out is not None:
            raw_q = self.tail_quantile_out(tail_features)
            if self.tail_head_mode == "v2_increment":
                q50_raw = torch.clamp(prediction_raw + raw_q[:, 0] * self.tail_raw_unit, min=0.0)
                q75_raw = q50_raw + F.softplus(raw_q[:, 1]) * self.tail_raw_unit
                q90_raw = q75_raw + F.softplus(raw_q[:, 2]) * self.tail_raw_unit
                q95_raw = q90_raw + F.softplus(raw_q[:, 3]) * self.tail_raw_unit
                quantile_z = torch.stack(
                    tuple(raw_to_z(value) for value in (q50_raw, q75_raw, q90_raw, q95_raw)),
                    dim=1,
                )
            else:
                q50 = prediction_z + raw_q[:, 0]
                q75 = q50 + F.softplus(raw_q[:, 1])
                q90 = q75 + F.softplus(raw_q[:, 2])
                q95 = q90 + F.softplus(raw_q[:, 3])
                quantile_z = torch.stack((q50, q75, q90, q95), dim=1)
        else:
            quantile_z = x.new_zeros((x.shape[0], 0))
        return {
            "prediction_z": prediction_z,
            "bulk_z": bulk_z,
            "tail_z": tail_z,
            "tail_excess_z": tail_excess_z,
            "tail_excess_raw": tail_excess_raw,
            "tail_raw": tail_raw,
            "prediction_raw": prediction_raw,
            "gate_logit": gate_logit,
            "gate_probability": gate_probability,
            "mix_probability": mix_probability,
            "prototype_attention": attention,
            "quantile_z": quantile_z,
        }

    def forward(self, patch: torch.Tensor, tab: torch.Tensor) -> torch.Tensor:
        if self.use_tail_head:
            return self.forward_components(patch, tab)["prediction_z"]
        x = self._fused_features(patch, tab)
        logits = self.head_out(x)
        if self.num_classes is None:
            return logits.squeeze(-1)
        return logits


class TabularOnlyRegressionNet(nn.Module):
    """Tabular-only model with the same forward signature as SoilRegressionNet.

    The patch argument is ignored.
    """

    def __init__(
        self,
        n_tabular_features: int,
        tab_hidden: int = 128,
        fusion_hidden: int = 256,
        dropout: float = 0.12,
        num_classes: int | None = None,
        use_ft_transformer_tab: bool = USE_FT_TRANSFORMER_TAB,
        use_swiglu_fusion: bool = True,
    ) -> None:
        super().__init__()
        if n_tabular_features < 1:
            raise ValueError("tabular dim must be >= 1")
        if num_classes is not None and int(num_classes) < 2:
            raise ValueError("num_classes must be >= 2 when set")
        self.num_classes: int | None = int(num_classes) if num_classes is not None else None

        th = int(tab_hidden)
        fh = int(fusion_hidden)
        self.use_ft_tab = bool(use_ft_transformer_tab)
        self.use_swiglu_fusion = bool(use_swiglu_fusion)
        if self.use_ft_tab:
            self.ft_tab = _FtTransformerTabular(
                n_tabular_features,
                th,
                n_layers=int(FT_N_LAYERS),
                n_heads=int(FT_N_HEADS),
                dropout=float(FT_ATTN_DROPOUT),
            )
            self.tab_in = None
            self.tab_ln = None
            self.tab_blocks = None
        else:
            self.ft_tab = None
            self.tab_in = nn.Linear(n_tabular_features, th)
            self.tab_ln = nn.LayerNorm(th)
            d1 = float(dropout)
            d2 = float(dropout * 0.75)
            self.tab_blocks = nn.Sequential(
                _ResidualGeluFFN(th, d1),
                _ResidualGeluFFN(th, d2),
            )

        n_head_out = 1 if self.num_classes is None else int(self.num_classes)
        self.head_proj = nn.Linear(th, fh)
        self.head_ln0 = nn.LayerNorm(fh)
        fusion_block = _ResidualFusionSwiGLU if self.use_swiglu_fusion else _ResidualGeluFFN
        self.head_blk1 = fusion_block(fh, dropout)
        self.head_blk2 = fusion_block(fh, dropout * 0.5)
        self.head_out = nn.Linear(fh, n_head_out)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
                if hasattr(m, "weight") and m.weight is not None:
                    nn.init.ones_(m.weight)
                if hasattr(m, "bias") and m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, patch: torch.Tensor, tab: torch.Tensor) -> torch.Tensor:
        _ = patch
        if self.use_ft_tab:
            t = self.ft_tab(tab)
        else:
            assert self.tab_in is not None and self.tab_ln is not None and self.tab_blocks is not None
            t = self.tab_ln(self.tab_in(tab))
            t = self.tab_blocks(t)
        x = self.head_ln0(self.head_proj(t))
        x = self.head_blk1(x)
        x = self.head_blk2(x)
        logits = self.head_out(x)
        if self.num_classes is None:
            return logits.squeeze(-1)
        return logits


class PatchOnlyRegressionNet(nn.Module):
    """Patch-only model with the spatial encoder of SoilRegressionNet."""

    def __init__(
        self,
        n_patch_channels: int,
        patch_hidden: int = 128,
        fusion_hidden: int = 256,
        dropout: float = 0.12,
        patch_size: int = 11,
        use_nan_mask: bool = False,
        spatial_aug: bool = True,
        num_classes: int | None = None,
        use_cbam: bool = USE_CBAM,
        use_coord_att: bool = USE_COORD_ATT,
        use_swiglu_fusion: bool = True,
        use_multiscale_context: bool = True,
    ) -> None:
        super().__init__()
        if n_patch_channels < 1:
            raise ValueError("patch channels must be >= 1")
        if num_classes is not None and int(num_classes) < 2:
            raise ValueError("num_classes must be >= 2 when set")
        self.num_classes: int | None = int(num_classes) if num_classes is not None else None

        self.spatial_aug = spatial_aug
        self.use_nan_mask = use_nan_mask
        in_ch = n_patch_channels + (1 if use_nan_mask else 0)
        h = int(patch_hidden)
        sa_kernel = min(7, max(3, patch_size // 2 * 2 - 1)) if patch_size <= 9 else 7

        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, h, 3, padding=1, bias=False),
            nn.BatchNorm2d(h),
            nn.GELU(),
            nn.Conv2d(h, h, 3, padding=1, bias=False),
            nn.BatchNorm2d(h),
            nn.GELU(),
        )
        context_factory = (
            (lambda: _MultiScaleContextResidual(h, h, patch_size=patch_size))
            if use_multiscale_context
            else (lambda: _PlainContextResidual(h, h))
        )
        self.ms1 = context_factory()
        self.use_multiscale_context = bool(use_multiscale_context)
        self.use_cbam = bool(use_cbam)
        self.use_coord_att = bool(use_coord_att)
        self.use_swiglu_fusion = bool(use_swiglu_fusion)
        self.cbam1 = _CBAM(h, reduction=8, spatial_k=sa_kernel) if self.use_cbam else nn.Identity()
        self.ms2 = context_factory()
        self.cbam2 = _CBAM(h, reduction=8, spatial_k=sa_kernel) if self.use_cbam else nn.Identity()
        self.coord_att = _CoordAtt2d(h) if self.use_coord_att else None
        self.pool_a = nn.AdaptiveAvgPool2d(1)
        self.pool_m = nn.AdaptiveMaxPool2d(1)

        fused_in = 2 * h
        fh = int(fusion_hidden)
        n_head_out = 1 if self.num_classes is None else int(self.num_classes)
        self.head_proj = nn.Linear(fused_in, fh)
        self.head_ln0 = nn.LayerNorm(fh)
        fusion_block = _ResidualFusionSwiGLU if self.use_swiglu_fusion else _ResidualGeluFFN
        self.head_blk1 = fusion_block(fh, dropout)
        self.head_blk2 = fusion_block(fh, dropout * 0.5)
        self.head_out = nn.Linear(fh, n_head_out)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
                if hasattr(m, "weight") and m.weight is not None:
                    nn.init.ones_(m.weight)
                if hasattr(m, "bias") and m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _spatial_augment(self, patch: torch.Tensor) -> torch.Tensor:
        if not self.training or not self.spatial_aug:
            return patch
        if random.random() > 0.5:
            patch = torch.flip(patch, dims=[-1])
        if random.random() > 0.5:
            patch = torch.flip(patch, dims=[-2])
        k = random.randint(0, 3)
        if k > 0:
            patch = torch.rot90(patch, k, dims=[-2, -1])
        return patch

    def forward(self, patch: torch.Tensor, tab: torch.Tensor) -> torch.Tensor:
        _ = tab
        if self.use_nan_mask:
            nan_mask = torch.isnan(patch).any(dim=1, keepdim=True).float()
            patch = torch.nan_to_num(patch, nan=0.0)
            patch = torch.cat([patch, nan_mask], dim=1)
        else:
            patch = torch.nan_to_num(patch, nan=0.0, posinf=0.0, neginf=0.0)

        patch = self._spatial_augment(patch)
        z = self.stem(patch)
        z = self.cbam1(self.ms1(z))
        z = self.cbam2(self.ms2(z))
        if self.coord_att is not None:
            z = self.coord_att(z)
        z_vec = torch.cat([self.pool_a(z).flatten(1), self.pool_m(z).flatten(1)], dim=1)
        x = self.head_ln0(self.head_proj(z_vec))
        x = self.head_blk1(x)
        x = self.head_blk2(x)
        logits = self.head_out(x)
        if self.num_classes is None:
            return logits.squeeze(-1)
        return logits
