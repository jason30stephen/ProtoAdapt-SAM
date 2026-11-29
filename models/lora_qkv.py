import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


SCALE_AWARE_EXPERT_BLOCKS = tuple(range(20, 32))
LORA_B_INIT_STD = 5e-5
SOFT_GATE_BIAS = 0.2
SOFT_GATE_SCALE = 0.5


class LoRAQKV(nn.Module):
    """
    q/v LoRA with prototype-routed MoE.

    Input:
      x: [B, H, W, C]

    Output:
      qkv: [B, H, W, 3*C]
    """

    def __init__(
        self,
        base_qkv: nn.Linear,
        dim: int,
        rank: int = 4,
        alpha: float = 1.0,
        num_experts: int = 4,
        proto_dim: int = 256,
        edge_lambda: float = 1.0,
        runtime_scale: float = 0.1,
        block_idx: Optional[int] = None,
        group_id: Optional[int] = None,
        lambda_r: float = 1.0,
        lambda_e: float = 1.0,
        lambda_p: float = 1.0,
        use_x_edge: bool = True,
        enable_aux_boundary: bool = False,
        edge_hidden_dim: int = 384,
        lora_dropout: float = 0.05,
        router_context_dim: int = 256,
        route_proto_input_dim: Optional[int] = None,
        scale_aware_expert_dilations: Optional[tuple] = None,
        moe_router_temperature: float = 2.0,
        moe_router_temperature_min: float = 1.0,
        moe_router_temperature_anneal_epochs: int = 8,
    ) -> None:
        super().__init__()
        self.base_qkv = base_qkv
        self.dim = dim
        self.rank = rank
        self.alpha = alpha
        self.num_experts = int(num_experts)
        self.proto_dim = proto_dim
        self.scale = alpha / rank
        self.edge_lambda = edge_lambda
        self.runtime_scale = runtime_scale
        self.soft_gate_bias = SOFT_GATE_BIAS
        self.soft_gate_scale = SOFT_GATE_SCALE
        self.block_idx = block_idx
        self.group_id = group_id
        self.lambda_r = lambda_r
        self.lambda_e = lambda_e
        self.lambda_p = lambda_p
        self.use_x_edge = use_x_edge
        self.enable_aux_boundary = enable_aux_boundary
        self.router_context_dim = max(0, int(router_context_dim))
        self.route_proto_input_dim = int(route_proto_input_dim) if route_proto_input_dim is not None else proto_dim * 4
        self._moe_epoch = 0
        self.moe_router_temperature = float(moe_router_temperature)
        self.moe_router_temperature_min = float(moe_router_temperature_min)
        self.moe_router_temperature_anneal_epochs = int(moe_router_temperature_anneal_epochs)
        self.detach_lora_boundary_upstream = True
        self._last_q_residual_map = None
        self._last_v_residual_map = None
        self.lora_dropout_p = float(lora_dropout)
        if self.lora_dropout_p < 0.0 or self.lora_dropout_p >= 1.0:
            raise ValueError(f"lora_dropout must be in [0, 1), got {self.lora_dropout_p}")
        requested_edge_hidden_dim = int(edge_hidden_dim)
        if self.use_x_edge and requested_edge_hidden_dim <= 0:
            raise ValueError(f"edge_hidden_dim must be positive, got {requested_edge_hidden_dim}")
        self.edge_hidden_dim = min(requested_edge_hidden_dim, dim)

        # Aux boundary supervision caches (optionally detached at head input).
        self.last_edge_boundary_logits = None
        self.last_edge_boundary_pred = None
        self.last_edge_fuse = None
        self.enable_boundary_forward = True


        self.lora_q_A = nn.ModuleList([nn.Linear(dim, rank, bias=False) for _ in range(self.num_experts)])
        self.lora_q_B = nn.ModuleList([nn.Linear(rank, dim, bias=False) for _ in range(self.num_experts)])
        self.lora_v_A = nn.ModuleList([nn.Linear(dim, rank, bias=False) for _ in range(self.num_experts)])
        self.lora_v_B = nn.ModuleList([nn.Linear(rank, dim, bias=False) for _ in range(self.num_experts)])
        self.lora_dropout = nn.Dropout(p=self.lora_dropout_p) if self.lora_dropout_p > 0.0 else nn.Identity()
        self.use_scale_aware_lora_experts = block_idx in SCALE_AWARE_EXPERT_BLOCKS
        dilations = tuple(scale_aware_expert_dilations or (1, 3, 5, 7))
        if len(dilations) < self.num_experts:
            repeats = (self.num_experts + len(dilations) - 1) // len(dilations)
            dilations = (dilations * repeats)[:self.num_experts]
        self.scale_aware_expert_dilations = tuple(int(d) for d in dilations[:self.num_experts])
        if self.use_scale_aware_lora_experts:
            self.scale_dwconv = nn.ModuleList(
                [
                    nn.Conv2d(
                        dim,
                        dim,
                        kernel_size=3,
                        padding=dilation,
                        dilation=dilation,
                        groups=dim,
                        bias=False,
                    )
                    for dilation in self.scale_aware_expert_dilations
                ]
            )
        else:
            self.scale_dwconv = None

        if self.use_x_edge:
            hidden = self.edge_hidden_dim
            self.edge_lowpass = (
                nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False)
            )
            self.edge_reduce = nn.Conv2d(dim, hidden, kernel_size=1, bias=False)
            self.edge_dwconv = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=False)
            self.edge_expand = nn.Conv2d(hidden, dim, kernel_size=1, bias=False)
            self.fuse_reduce = nn.Conv2d(dim * 2, hidden, kernel_size=1, bias=False)
            self.fuse_dwconv = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=False)
            self.fuse_expand = nn.Conv2d(hidden, dim, kernel_size=1, bias=False)
            self.edge_gate = nn.Sequential(
                nn.Conv2d(dim + 1, hidden, kernel_size=1, bias=False),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden, 1, kernel_size=1, bias=True),
            )
            self.boundary_head = self._build_boundary_head(dim) if enable_aux_boundary else None
        else:
            self.edge_lowpass = None
            self.edge_reduce = None
            self.edge_dwconv = None
            self.edge_expand = None
            self.fuse_reduce = None
            self.fuse_dwconv = None
            self.fuse_expand = None
            self.edge_gate = None
            self.boundary_head = None

        self.route_mlp = nn.Sequential(
            nn.Linear(self.route_proto_input_dim + self.router_context_dim, proto_dim, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(proto_dim, self.num_experts, bias=True),
        )

        self._P_fg = None
        self._P_bg = None
        self._route_proto_context = None
        self._G_r = None
        self._router_context = None
        self._aligned_G_r = None
        self._last_alpha = None
        self._last_alpha_for_loss = None
        self._last_alpha_entropy = None
        self._last_top1_hist = None
        self._last_active_experts = None
        self._last_route_logits_mean = None
        self._last_route_logits_std = None
        self._last_route_input_shape = None
        self._last_route_proto_context_shape = None
        self._last_scale_aware_enabled = False
        self._last_expert_delta_q_norms = None
        self._last_expert_delta_v_norms = None
        self._last_expert_delta_q_cosine = None
        self._last_scale_residual_norms = None
        self._last_input_shape = None
        self._last_delta_q_shape = None
        self._last_gate_shape = None
        self._last_proto_repeat_factor = 1
        self._last_gate_repeat_factor = 1
        self._last_x_edge_delta_norm = None
        self._last_delta_q_pre_gate_norm = None
        self._last_delta_v_pre_gate_norm = None
        self._last_delta_q_norm = None
        self._last_g_soft_mean = None
        self._last_edge_weight_stats = None
        self._last_q_residual_norm = None
        self._last_v_residual_norm = None
        self.reset_parameters()


    def _build_boundary_head(self, dim: int) -> nn.Module:
        return nn.Conv2d(dim, 1, kernel_size=1, bias=True)

    def reset_parameters(self) -> None:
        for layer in self.lora_q_A:
            nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5))
        for layer in self.lora_q_B:
            self._init_lora_b(layer)
        for layer in self.lora_v_A:
            nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5))
        for layer in self.lora_v_B:
            self._init_lora_b(layer)
        if self.edge_lowpass is not None:
            nn.init.constant_(self.edge_lowpass.weight, 1.0 / 9.0)

    def _init_lora_b(self, layer: nn.Linear) -> None:
        nn.init.normal_(layer.weight, mean=0.0, std=LORA_B_INIT_STD)

    def set_prototype(self, p_fg: torch.Tensor, p_bg: torch.Tensor) -> None:
        self._P_fg = p_fg
        self._P_bg = p_bg

    def set_route_prototype_context(self, route_proto_context: Optional[torch.Tensor]) -> None:
        self._route_proto_context = route_proto_context

    def set_region_gate(self, g_r: torch.Tensor) -> None:
        self._G_r = g_r
        self._aligned_G_r = None

    def set_router_context(self, router_context: Optional[torch.Tensor]) -> None:
        self._router_context = router_context

    def set_moe_epoch(self, epoch: int) -> None:
        self._moe_epoch = int(epoch)

    def set_aligned_region_gate(self, g_aligned: torch.Tensor) -> None:
        self._aligned_G_r = g_aligned


    def set_boundary_forward_enabled(self, enabled: bool) -> None:
        self.enable_boundary_forward = bool(enabled)

    def _align_batch(self, tensor: torch.Tensor, target_batch: int, name: str) -> Tuple[torch.Tensor, int]:
        repeat_factor = 1
        if tensor.shape[0] != target_batch:
            if target_batch % tensor.shape[0] == 0:
                repeat_factor = target_batch // tensor.shape[0]
                tensor = tensor.repeat_interleave(repeat_factor, dim=0)
            else:
                raise RuntimeError(
                    f"{name} batch mismatch cannot be aligned: "
                    f"x={target_batch}, {name}={tensor.shape[0]}"
                )
        return tensor, repeat_factor

    def _build_route_input(self, p_fg: torch.Tensor, p_bg: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if self._route_proto_context is None:
            proto_context = torch.cat([p_fg, p_bg], dim=1)
        else:
            proto_context = self._route_proto_context.to(dtype=x.dtype, device=x.device)
            proto_context, _ = self._align_batch(proto_context, x.shape[0], "route_proto_context")
        if proto_context.shape[1] != self.route_proto_input_dim:
            raise RuntimeError(
                f"route prototype dim mismatch: expected={self.route_proto_input_dim}, got={proto_context.shape[1]}"
            )
        self._last_route_proto_context_shape = tuple(proto_context.shape)
        route_parts = [proto_context]
        if self.router_context_dim > 0:
            if self._router_context is None:
                ctx = x.new_zeros(x.shape[0], self.router_context_dim)
            else:
                ctx = self._router_context.to(dtype=x.dtype, device=x.device)
                ctx, _ = self._align_batch(ctx, x.shape[0], "router_context")
                if ctx.shape[1] != self.router_context_dim:
                    raise RuntimeError(
                        f"router_context dim mismatch: expected={self.router_context_dim}, got={ctx.shape[1]}"
                    )
            route_parts.append(ctx)
        route_input = torch.cat(route_parts, dim=1)
        self._last_route_input_shape = tuple(route_input.shape)
        return route_input

    def _scale_aware_input(self, x_lora: torch.Tensor, expert_idx: int) -> torch.Tensor:
        if self.scale_dwconv is None:
            return x_lora
        x_2d = x_lora.permute(0, 3, 1, 2)
        x_2d = x_2d + self.scale_dwconv[expert_idx](x_2d)
        return x_2d.permute(0, 2, 3, 1)

    def _lowpass(self, x_2d: torch.Tensor) -> torch.Tensor:
        if self.edge_lowpass is not None:
            return self.edge_lowpass(x_2d)
        return F.avg_pool2d(x_2d, kernel_size=3, stride=1, padding=1)

    def _pick_boundary_feature(
        self,
        x_2d: torch.Tensor,
        g_edge: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Recompute gated fuse_out from detached x for fixed boundary supervision."""
        x_bd = x_2d.detach()
        low_bd = self._lowpass(x_bd)
        r_h_bd = x_bd - low_bd
        e_hidden_bd = self.edge_reduce(r_h_bd)
        e_hidden_bd = torch.relu(self.edge_dwconv(e_hidden_bd))
        e_bd = r_h_bd + self.edge_expand(e_hidden_bd)
        x_cat_bd = torch.cat([x_bd, e_bd], dim=1)
        fuse_h_bd = self.fuse_reduce(x_cat_bd)
        fuse_h_bd = torch.relu(self.fuse_dwconv(fuse_h_bd))
        f_bd = self.fuse_expand(fuse_h_bd)
        if g_edge is not None:
            f_bd = torch.sigmoid(self.edge_gate(torch.cat([f_bd, g_edge], dim=1))) * f_bd
        return f_bd

    def _build_x_edge(self, x: torch.Tensor, g_r_aligned: Optional[torch.Tensor] = None) -> torch.Tensor:
        if not self.use_x_edge:
            raise RuntimeError("_build_x_edge() was called for a LoRA block with use_x_edge=False.")

        x_2d = x.permute(0, 3, 1, 2)  # [B, C, H, W]
        low = self._lowpass(x_2d)
        r_h = x_2d - low
        edge_hidden = self.edge_reduce(r_h)
        edge_hidden = torch.relu(self.edge_dwconv(edge_hidden))
        e = r_h + self.edge_expand(edge_hidden)

        x_cat = torch.cat([x_2d, e], dim=1)  # [B, 2C, H, W]
        fuse_hidden = self.fuse_reduce(x_cat)
        fuse_hidden = torch.relu(self.fuse_dwconv(fuse_hidden))
        fuse_out_raw = self.fuse_expand(fuse_hidden)
        fuse_out = fuse_out_raw
        self._last_edge_weight_stats = None
        g_edge = None
        if True and g_r_aligned is not None:
            if g_r_aligned.shape[:3] != x.shape[:3] or g_r_aligned.shape[3] != 1:
                raise RuntimeError(
                    f"Aligned G_r for edge gate must match x spatial shape: "
                    f"x={tuple(x.shape)}, G_r={tuple(g_r_aligned.shape)}"
                )
            g_edge = g_r_aligned.permute(0, 3, 1, 2)  # [B, 1, H, W]
            edge_weight = torch.sigmoid(self.edge_gate(torch.cat([fuse_out, g_edge], dim=1)))
            fuse_out = edge_weight * fuse_out
            self._last_edge_weight_stats = (
                edge_weight.min().detach(),
                edge_weight.max().detach(),
                edge_weight.mean().detach(),
                edge_weight.std(unbiased=False).detach(),
            )
        self.last_edge_fuse = fuse_out
        if self.boundary_head is not None and self.enable_boundary_forward:
            boundary_feat = self._pick_boundary_feature(
                x_2d=x_2d,
                g_edge=g_edge if True and g_r_aligned is not None else None,
            )
            boundary_logits = self.boundary_head(boundary_feat)
            self.last_edge_boundary_logits = boundary_logits
            self.last_edge_boundary_pred = torch.sigmoid(boundary_logits)
        else:
            self.last_edge_boundary_logits = None
            self.last_edge_boundary_pred = None

        x_edge_2d = x_2d + (self.lambda_e * self.edge_lambda) * fuse_out
        return x_edge_2d.permute(0, 2, 3, 1)  # [B, H, W, C]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._P_fg is None or self._P_bg is None:
            raise RuntimeError("LoRAQKV prototype cache is empty. Call set_prototype(P_fg, P_bg) before forward.")
        if self._G_r is None:
            raise RuntimeError("LoRAQKV region gate cache is empty. Call set_region_gate(G_r) before forward.")

        self._last_input_shape = tuple(x.shape)
        qkv = self.base_qkv(x)  # [B, H, W, 3*C]
        q_base, k_base, v_base = torch.chunk(qkv, chunks=3, dim=-1)

        p_fg = self._P_fg.to(dtype=x.dtype, device=x.device)
        p_bg = self._P_bg.to(dtype=x.dtype, device=x.device)
        p_fg, proto_repeat_factor = self._align_batch(p_fg, x.shape[0], "P_fg")
        p_bg, _ = self._align_batch(p_bg, x.shape[0], "P_bg")
        self._last_proto_repeat_factor = proto_repeat_factor

        if self._aligned_G_r is not None:
            g = self._aligned_G_r.to(dtype=x.dtype, device=x.device)
            if g.shape[0] != x.shape[0] or g.shape[1] != x.shape[1] or g.shape[2] != x.shape[2] or g.shape[3] != 1:
                raise RuntimeError(
                    f"Aligned region gate shape mismatch: "
                    f"x={tuple(x.shape)}, aligned_G_r={tuple(g.shape)}"
                )
            gate_repeat_factor = 1
        else:
            g_r = self._G_r.to(dtype=x.dtype, device=x.device)  # [B, 1, Hg, Wg]
            g = torch.nn.functional.interpolate(
                g_r,
                size=(x.shape[1], x.shape[2]),
                mode="bilinear",
                align_corners=False,
            )  # [B, 1, Hx, Wx]
            gate_repeat_factor = 1
            if g.shape[0] != x.shape[0]:
                if x.shape[0] % g.shape[0] == 0:
                    gate_repeat_factor = x.shape[0] // g.shape[0]
                    g = g.repeat_interleave(gate_repeat_factor, dim=0)
                else:
                    raise RuntimeError(
                        f"Region gate batch mismatch cannot be aligned: "
                        f"x={x.shape[0]}, G_r={self._G_r.shape[0]}"
                    )
            g = g.permute(0, 2, 3, 1)  # [Bx, Hx, Wx, 1]
        self._last_gate_repeat_factor = gate_repeat_factor
        self._last_gate_shape = tuple(g.shape)

        p = self._build_route_input(p_fg, p_bg, x)
        route_logits = self.route_mlp(p)
        self._last_route_logits_mean = route_logits.detach().mean()
        self._last_route_logits_std = route_logits.detach().std(unbiased=False)
        temperature = self.moe_router_temperature
        if self.moe_router_temperature_anneal_epochs > 0:
            t = min(1.0, max(0.0, (self._moe_epoch - 1) / max(1, self.moe_router_temperature_anneal_epochs)))
            temperature = self.moe_router_temperature * (1.0 - t) + self.moe_router_temperature_min * t
        alpha = torch.softmax(route_logits / max(temperature, 1e-6), dim=1)  # [B, N]
        self._last_alpha_for_loss = alpha
        self._last_alpha = alpha.detach()
        alpha_safe = alpha.detach().clamp_min(1e-8)
        self._last_alpha_entropy = (-(alpha_safe * alpha_safe.log()).sum(dim=1).mean()).detach()
        top1 = alpha.detach().argmax(dim=1)
        self._last_top1_hist = torch.bincount(top1.cpu(), minlength=self.num_experts).to(alpha.device).detach()
        self._last_active_experts = (alpha.detach().sum(dim=0) > 1e-6).sum().detach()
        if self.use_x_edge:
            x_edge = self._build_x_edge(x, g)  # [B, H, W, C]
            self._last_x_edge_delta_norm = (x_edge - x).norm().detach()
            x_lora = x_edge
        else:
            x_lora = x
            self._last_x_edge_delta_norm = x.new_tensor(0.0).detach()
        x_lora = self.lora_dropout(x_lora)
        self._last_scale_aware_enabled = bool(self.use_scale_aware_lora_experts)

        delta_q = x.new_zeros(x.shape)  # [B, H, W, C]
        delta_v = x.new_zeros(x.shape)  # [B, H, W, C]
        expert_delta_q_norms = []
        expert_delta_v_norms = []
        expert_delta_q_means = []
        scale_residual_norms = []
        for expert_idx in range(self.num_experts):
            alpha_n = alpha[:, expert_idx].view(x.shape[0], 1, 1, 1)  # [B, 1, 1, 1]
            x_expert = self._scale_aware_input(x_lora, expert_idx)
            delta_q_n = self.lora_q_B[expert_idx](self.lora_q_A[expert_idx](x_expert))  # [B, H, W, C]
            delta_v_n = self.lora_v_B[expert_idx](self.lora_v_A[expert_idx](x_expert))  # [B, H, W, C]
            delta_q = delta_q + alpha_n * delta_q_n
            delta_v = delta_v + alpha_n * delta_v_n
        self._last_expert_delta_q_norms = None
        self._last_expert_delta_v_norms = None
        self._last_scale_residual_norms = None
        self._last_expert_delta_q_cosine = None

        delta_q = self.lambda_p * delta_q
        delta_v = self.lambda_p * delta_v
        self._last_delta_q_pre_gate_norm = delta_q.norm().detach()
        self._last_delta_v_pre_gate_norm = delta_v.norm().detach()

        # Keep the current single-path design:
        # X -> X_edge -> DeltaW(P)(X_edge) -> spatial G_r gate -> output.
        g_base = self.soft_gate_bias + self.soft_gate_scale * g
        g_soft = self.lambda_r * g_base
        delta_q = g_soft * delta_q
        delta_v = g_soft * delta_v
        self._last_delta_q_shape = tuple(delta_q.shape)
        self._last_delta_q_norm = delta_q.norm().detach()
        self._last_g_soft_mean = g_soft.mean().detach()


        q_residual = self.runtime_scale * self.scale * delta_q
        v_residual = self.runtime_scale * self.scale * delta_v
        self._last_q_residual_norm = q_residual.norm().detach()
        self._last_v_residual_norm = v_residual.norm().detach()
        q = q_base + q_residual
        k = k_base
        v = v_base + v_residual
        return torch.cat([q, k, v], dim=-1)
