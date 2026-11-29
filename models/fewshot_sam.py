import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .lora_qkv import LoRAQKV
from .resnet_encoder import ResNet50FewShotEncoder

SCALE_AWARE_EXPERT_BLOCKS = tuple(range(20, 32))
PRIOR_EPS = 1e-6
PRIOR_MAX_FG_PIXELS = 256
PRIOR_MAX_BG_PIXELS = 256
LOW_BLOCK_INDEX = 7
MID_BLOCK_INDEX = 15
DEEP_BLOCK_INDEX = 23


LORA_GROUPS = {1: [20, 21, 22, 23], 2: [24, 25, 26, 27], 3: [28, 29, 30, 31]}
LAMBDA_R = {1: 0.7, 2: 0.85, 3: 1.0}
LAMBDA_E = {1: 0.25, 2: 0.3, 3: 0.35}
LAMBDA_P = {1: 0.6, 2: 0.8, 3: 1.0}
EDGE_LORA_BLOCKS = (23, 31)

def get_lora_group(block_idx, groups):
    return next((gid for gid, blocks in groups.items() if block_idx in blocks), None)

class PrototypeSimilarity(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(4.0, dtype=torch.float32))
        self.beta = nn.Parameter(torch.tensor(-0.2, dtype=torch.float32))
        self.eps = PRIOR_EPS
        self.prior_lambda = 0.3
        self.prior_max_fg_pixels = PRIOR_MAX_FG_PIXELS
        self.prior_max_bg_pixels = PRIOR_MAX_BG_PIXELS
        self.fb_bg_gamma = 0.75
        self.hybrid_lambda_sam = 0.6
        self.fusion_weight_delta_scale = 0.1
        self.fg_core_erode_radius = 1
        self.fg_core_min_pixels = 10
        self.fg_core_min_area_ratio = 0.002
        self.prior_lambda_delta = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.hybrid_lambda_delta = nn.Parameter(torch.zeros((), dtype=torch.float32))

    def _sample_pixels(self, feat_pixels: torch.Tensor, max_pixels: int) -> torch.Tensor:
        """Deterministic stride-subsample to at most max_pixels.

        Args:
          feat_pixels: [N, C]

        Returns:
          subsampled: [M, C] with M = min(N, max_pixels)
        """
        n = int(feat_pixels.shape[0])
        if n <= max_pixels:
            return feat_pixels
        idx = torch.linspace(0, n - 1, steps=max_pixels, device=feat_pixels.device).long()
        return feat_pixels[idx]

    def _normalize_score(self, score: torch.Tensor) -> torch.Tensor:
        """Per-sample z-score normalization with clamping.

        Args:
          score: [B, Hf, Wf]

        Returns:
          score_norm: same shape, z-scored per sample
        """
        mu = score.mean(dim=(1, 2), keepdim=True)
        std = score.std(dim=(1, 2), keepdim=True).clamp_min(self.eps)
        z = (score - mu) / std
        return z.clamp(-3.0, 3.0)

    def _effective_prior_lambda(self) -> torch.Tensor:
        base = self.prior_lambda_delta.new_tensor(float(self.prior_lambda))
        base = base + self.fusion_weight_delta_scale * torch.tanh(self.prior_lambda_delta)
        return base.clamp(0.0, 1.0)

    def _effective_hybrid_lambda(self) -> torch.Tensor:
        base = self.hybrid_lambda_delta.new_tensor(float(self.hybrid_lambda_sam))
        base = base + self.fusion_weight_delta_scale * torch.tanh(self.hybrid_lambda_delta)
        return base.clamp(0.0, 1.0)

    def _erode_binary_mask(self, mask: torch.Tensor, radius: int) -> torch.Tensor:
        if radius <= 0:
            return mask
        kernel = 2 * radius + 1
        inv = 1.0 - mask
        eroded = 1.0 - F.max_pool2d(inv, kernel_size=kernel, stride=1, padding=radius)
        return eroded.clamp(0.0, 1.0)

    def _resize_support_mask(self, mask: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
        if mask.shape[-2:] == size:
            return mask.float().clamp(0.0, 1.0)
        return F.interpolate(mask.float(), size=size, mode="area").clamp(0.0, 1.0)

    def compute_prior_score(
        self,
        support_feat: torch.Tensor,
        support_mask: torch.Tensor,
        query_feat: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute pixel-level foreground/background prior similarity map.

        For each query pixel, finds the max cosine similarity to any
        sampled foreground / background support pixel, then returns
        prior_fg - prior_bg.

        Args:
          support_feat: [B, K, C, Hf, Wf]
          support_mask: [B, K, 1, H,  W]
          query_feat:   [B, C, Hf, Wf]

        Returns:
          score_prior: [B, Hf, Wf]
          prior_fg:    [B, Hf, Wf]
          prior_bg:    [B, Hf, Wf]
        """
        bsz, k_shot, channels, h_feat, w_feat = support_feat.shape
        score_prior_all = []
        prior_fg_all = []
        prior_bg_all = []

        for b in range(bsz):
            fg_pixels_all = []
            bg_pixels_all = []

            for k in range(k_shot):
                feat_k = support_feat[b, k]  # [C, Hf, Wf]
                mask_k = support_mask[b, k]  # [1, H, W]
                mask_k = self._resize_support_mask(mask_k[None], size=(h_feat, w_feat))[0]
                mask_fg = mask_k[0] > 0.0
                mask_bg = mask_k[0] < 1.0

                fg_pixels_k = feat_k[:, mask_fg].t()  # [N_fg, C]
                bg_pixels_k = feat_k[:, mask_bg].t()  # [N_bg, C]

                fg_pixels_all.append(fg_pixels_k)
                bg_pixels_all.append(bg_pixels_k)

            fg_pixels = torch.cat(fg_pixels_all, dim=0) if fg_pixels_all else torch.empty(
                0, channels, device=query_feat.device
            )
            bg_pixels = torch.cat(bg_pixels_all, dim=0) if bg_pixels_all else torch.empty(
                0, channels, device=query_feat.device
            )

            if fg_pixels.shape[0] == 0:
                if not hasattr(self, "_warned_empty_fg"):
                    print("[Prior] WARNING: no foreground pixels in support, prior=0")
                    self._warned_empty_fg = True
                zero_map = torch.zeros(h_feat, w_feat, device=query_feat.device)
                score_prior_all.append(zero_map)
                prior_fg_all.append(zero_map)
                prior_bg_all.append(zero_map)
                continue

            fg_pixels = self._sample_pixels(fg_pixels, self.prior_max_fg_pixels)
            bg_pixels = self._sample_pixels(bg_pixels, self.prior_max_bg_pixels)

            if bg_pixels.shape[0] == 0:
                if not hasattr(self, "_warned_empty_bg"):
                    print("[Prior] WARNING: no background pixels in support, using zeros")
                    self._warned_empty_bg = True

            fg_pixels = F.normalize(fg_pixels, dim=1)  # [N_fg_samp, C]
            q_flat = query_feat[b].flatten(1).t()      # [Hf*Wf, C]
            q_flat = F.normalize(q_flat, dim=1)

            sim_fg = q_flat @ fg_pixels.t()             # [Hf*Wf, N_fg_samp]
            prior_fg = sim_fg.max(dim=1).values          # [Hf*Wf]

            if bg_pixels.shape[0] > 0:
                bg_pixels = F.normalize(bg_pixels, dim=1)
                sim_bg = q_flat @ bg_pixels.t()          # [Hf*Wf, N_bg_samp]
                prior_bg = sim_bg.max(dim=1).values       # [Hf*Wf]
            else:
                prior_bg = torch.zeros_like(prior_fg)

            prior_fg_map = prior_fg.reshape(h_feat, w_feat)
            prior_bg_map = prior_bg.reshape(h_feat, w_feat)
            score_prior = prior_fg_map - prior_bg_map
            score_prior_all.append(score_prior)
            prior_fg_all.append(prior_fg_map)
            prior_bg_all.append(prior_bg_map)

        return (
            torch.stack(score_prior_all, dim=0),
            torch.stack(prior_fg_all, dim=0),
            torch.stack(prior_bg_all, dim=0),
        )


    def _compute_proto_score(
        self,
        support_feat: torch.Tensor,
        support_mask: torch.Tensor,
        query_feat: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Dict[str, torch.Tensor],
    ]:
        """Construct foreground mean/max, background and foreground-core prototypes.

        Return a fixed four-prototype context for routing together with the
        foreground/background similarity maps and core fallback statistics.
        """
        bsz, k_shot, channels, h_feat, w_feat = support_feat.shape

        fg_protos_mean = []
        bg_protos_mean = []
        fg_score_protos_mean = []
        # Collect per-shot foreground pixels for multi-proto.
        fg_pixels_all = []  # list of [N_fg, C] per batch
        fg_score_pixels_all = []  # optional fg-core pixels used for G_r score
        core_area_values = []
        core_fallback_values = []

        for k in range(k_shot):
            feat_k = support_feat[:, k]  # [B, C, H', W']
            mask_k = support_mask[:, k]  # [B, 1, H, W]
            mask_k = self._resize_support_mask(mask_k, size=(h_feat, w_feat))
            mask_binary_k = (mask_k > 0.0).float()
            score_mask_k = mask_k
            core_mask = self._erode_binary_mask(mask_binary_k, self.fg_core_erode_radius)
            core_area = core_mask.sum(dim=(2, 3), keepdim=True)
            core_ratio = core_area / float(h_feat * w_feat)
            valid_core = (core_area >= float(self.fg_core_min_pixels)) & (
                core_ratio >= float(self.fg_core_min_area_ratio)
            )
            score_mask_k = torch.where(valid_core, core_mask, mask_k)
            core_area_values.append(core_ratio.view(bsz))
            core_fallback_values.append((~valid_core.view(bsz)).to(dtype=feat_k.dtype))

            fg_sum = (feat_k * mask_k).sum(dim=(2, 3))
            fg_den = mask_k.sum(dim=(2, 3)).clamp_min(self.eps)
            fg_proto = fg_sum / fg_den
            fg_score_sum = (feat_k * score_mask_k).sum(dim=(2, 3))
            fg_score_den = score_mask_k.sum(dim=(2, 3)).clamp_min(self.eps)
            fg_score_proto = fg_score_sum / fg_score_den

            bg_mask = 1.0 - mask_k
            bg_sum = (feat_k * bg_mask).sum(dim=(2, 3))
            bg_den = bg_mask.sum(dim=(2, 3)).clamp_min(self.eps)
            bg_proto = bg_sum / bg_den

            fg_protos_mean.append(fg_proto)
            bg_protos_mean.append(bg_proto)
            fg_score_protos_mean.append(fg_score_proto)

            _mask_fg = mask_k[:, 0] > 0.0  # [B, Hf, Wf]
            _mask_score_fg = score_mask_k[:, 0] > 0.0
            for b in range(bsz):
                _fg = feat_k[b, :, _mask_fg[b]].t()  # [N_fg, C]
                _fg_score = feat_k[b, :, _mask_score_fg[b]].t()  # [N_fg_score, C]
                # Extend lists per-batch; build per-batch later
                while len(fg_pixels_all) <= b:
                    fg_pixels_all.append([])
                    fg_score_pixels_all.append([])
                fg_pixels_all[b].append(_fg)
                fg_score_pixels_all[b].append(_fg_score)

        fg_stack_mean = torch.stack(fg_protos_mean, dim=1)  # [B, K, C]
        bg_stack_mean = torch.stack(bg_protos_mean, dim=1)
        fg_score_stack_mean = torch.stack(fg_score_protos_mean, dim=1)

        P_fg_mean = F.normalize(fg_stack_mean.mean(dim=1), dim=1)  # [B, C]
        P_bg_mean = F.normalize(bg_stack_mean.mean(dim=1), dim=1)
        P_fg_score_mean = F.normalize(fg_score_stack_mean.mean(dim=1), dim=1)
        core_stats = {
            "core_area": torch.stack(core_area_values, dim=0).mean(dim=0),
            "core_fallback_rate": torch.stack(core_fallback_values, dim=0).mean(dim=0),
        }

        q_norm = F.normalize(query_feat, dim=1)  # [B, C, Hf, Wf]


        # --- Multi-prototype: per-batch computation ---
        S_fg_all = []
        S_bg_all = []
        route_protos_all = []
        for b in range(bsz):
            # FG: mean + max
            fg_pix = torch.cat(fg_pixels_all[b], dim=0)  # [N_fg_total, C]
            if fg_pix.shape[0] == 0:
                S_fg_all.append(torch.zeros(h_feat, w_feat, device=query_feat.device))
                S_bg_all.append(torch.zeros(h_feat, w_feat, device=query_feat.device))
                route_protos_all.append(torch.stack(
                    [P_fg_mean[b], P_fg_mean[b], P_bg_mean[b], P_bg_mean[b]], dim=0
                ))
                continue
            fg_score_pix = torch.cat(fg_score_pixels_all[b], dim=0) if len(fg_score_pixels_all) > b else fg_pix
            if fg_score_pix.shape[0] == 0:
                fg_score_pix = fg_pix
            fg_score_pix_n = F.normalize(fg_score_pix, dim=1)
            P_fg_score_mean_b = P_fg_score_mean[b:b + 1]
            P_fg_score_max_b = F.normalize(fg_score_pix_n.max(dim=0).values.unsqueeze(0), dim=1)  # [1, C]
            P_fg_all_b = torch.cat([P_fg_score_mean_b, P_fg_score_max_b], dim=0)  # [2, C]
            fg_route_pix = fg_score_pix
            fg_route_pix_n = F.normalize(fg_route_pix, dim=1)
            P_fg_mean_b = P_fg_score_mean_b
            P_fg_max_b = F.normalize(fg_route_pix_n.max(dim=0).values.unsqueeze(0), dim=1)  # [1, C]

            P_bg_all_b = P_bg_mean[b:b + 1]
            P_bg_route_b = P_bg_all_b

            q_b = q_norm[b]  # [C, Hf, Wf]
            sim_fg = torch.einsum("chw,nc->nhw", q_b, P_fg_all_b)  # [2, Hf, Wf]
            S_fg_all.append(sim_fg.max(dim=0).values)                # [Hf, Wf]

            sim_bg = torch.einsum("chw,nc->nhw", q_b, P_bg_all_b)   # [1, Hf, Wf]
            S_bg_all.append(sim_bg.max(dim=0).values)
            route_protos_all.append(torch.cat([P_fg_mean_b, P_fg_max_b, P_bg_mean[b:b + 1], P_bg_route_b], dim=0))

        S_fg = torch.stack(S_fg_all, dim=0)  # [B, Hf, Wf]
        S_bg = torch.stack(S_bg_all, dim=0)
        score_proto = S_fg - S_bg
        route_protos = torch.stack(route_protos_all, dim=0)  # [B, 4, C]
        route_stats = self._build_route_proto_stats(route_protos)

        return score_proto, S_fg, S_bg, P_fg_mean, P_bg_mean, route_protos, route_stats, core_stats

    def _build_route_proto_stats(self, route_protos: torch.Tensor) -> torch.Tensor:
        """Compact multi-prototype descriptors for MoE routing.

        Args:
          route_protos: [B, 4, C] = fg_mean, fg_extra, bg_mean, bg_extra

        Returns:
          stats: [B, 8]
        """
        fg_mean = route_protos[:, 0]
        fg_extra = route_protos[:, 1]
        bg_mean = route_protos[:, 2]
        bg_extra = route_protos[:, 3]
        fg_delta = fg_extra - fg_mean
        bg_delta = bg_extra - bg_mean
        return torch.stack(
            [
                F.cosine_similarity(fg_mean, fg_extra, dim=1),
                F.cosine_similarity(fg_mean, bg_mean, dim=1),
                F.cosine_similarity(fg_extra, bg_mean, dim=1),
                F.cosine_similarity(bg_mean, bg_extra, dim=1),
                fg_delta.norm(dim=1),
                bg_delta.norm(dim=1),
                fg_extra.abs().mean(dim=1),
                bg_extra.abs().mean(dim=1),
            ],
            dim=1,
        )

    def forward(
        self,
        support_feat: torch.Tensor,
        support_mask: torch.Tensor,
        query_feat: torch.Tensor,
        sam_support_feat: torch.Tensor | None = None,
        sam_query_feat: torch.Tensor | None = None,
        sam_support_mask: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, ...]:
        """
        Args:
          support_feat:     [B, K, C, H', W']  ResNet features
          support_mask:     [B, K, 1, H, W]
          query_feat:       [B, C, H', W']      ResNet features
          sam_support_feat: [B, K, C, H_s, W_s] optional SAM features
          sam_query_feat:   [B, C, H_s, W_s]    optional SAM features
          sam_support_mask: [B, K, 1, H_s, W_s] optional mask at SAM resolution

        Returns:
          P_fg, P_bg, G_r, S_fg, S_bg, score_proto, score_prior,
          route_protos, route_stats, score_gr, core_stats
        """
        # Matching-encoder prototypes remain available to LoRA/router even when
        # their similarity maps are excluded from the feature-level score.
        score_proto, S_fg, S_bg, P_fg, P_bg, route_protos, route_stats, core_stats = self._compute_proto_score(
            support_feat=support_feat,
            support_mask=support_mask,
            query_feat=query_feat,
        )

        # --- Hybrid: fuse SAM prototype scores at S_fg/S_bg level ---
        if sam_support_feat is not None and sam_query_feat is not None:
            sam_mask = sam_support_mask if sam_support_mask is not None else support_mask
            _, S_sam_fg, S_sam_bg, _, _, _, _, _ = self._compute_proto_score(
                support_feat=sam_support_feat,
                support_mask=sam_mask,
                query_feat=sam_query_feat,
            )
            if S_sam_fg.shape[-2:] != S_fg.shape[-2:]:
                S_sam_fg = F.interpolate(
                    S_sam_fg.unsqueeze(1),
                    size=S_fg.shape[-2:], mode="bilinear", align_corners=False,
                ).squeeze(1)
                S_sam_bg = F.interpolate(
                    S_sam_bg.unsqueeze(1),
                    size=S_bg.shape[-2:], mode="bilinear", align_corners=False,
                ).squeeze(1)

            S_sam_fg_norm = self._normalize_score(S_sam_fg)
            S_sam_bg_norm = self._normalize_score(S_sam_bg)
            S_fg_norm = self._normalize_score(S_fg)
            S_bg_norm = self._normalize_score(S_bg)
            hybrid_lambda = self._effective_hybrid_lambda()
            S_fg = (1.0 - hybrid_lambda) * S_fg_norm + hybrid_lambda * S_sam_fg_norm
            S_bg = (1.0 - hybrid_lambda) * S_bg_norm + hybrid_lambda * S_sam_bg_norm
            score_proto = S_fg - S_bg

        # --- Prior map ---
        prior_fg = None
        prior_bg = None
        score_prior, prior_fg, prior_bg = self.compute_prior_score(
            support_feat=support_feat,
            support_mask=support_mask,
            query_feat=query_feat,
        )

        # --- Final score fusion ---
        fg_score = self._normalize_score(S_fg)
        bg_score = self._normalize_score(S_bg)
        if prior_fg is not None and prior_bg is not None:
            prior_lambda = self._effective_prior_lambda()
            prior_fg_norm = self._normalize_score(prior_fg)
            prior_bg_norm = self._normalize_score(prior_bg)
            fg_score = (1.0 - prior_lambda) * fg_score + prior_lambda * prior_fg_norm
            bg_score = (1.0 - prior_lambda) * bg_score + prior_lambda * prior_bg_norm
        score = fg_score - self.fb_bg_gamma * bg_score

        G_r = torch.sigmoid(self.alpha * score + self.beta).unsqueeze(1)
        score_gr = score.unsqueeze(1)

        return P_fg, P_bg, G_r, S_fg, S_bg, score_proto, score_prior, route_protos, route_stats, score_gr, core_stats


class MultiScaleRefine(nn.Module):
    def __init__(
        self,
        low_ch: int = 768,
        mid_ch: int = 768,
        deep_ch: int = 768,
        high_ch: int = 256,
        fuse_ch: int = 128,
    ):
        super().__init__()
        self.guidance_ch = 2
        self.low_proj = nn.Conv2d(low_ch, fuse_ch, kernel_size=1)
        self.mid_proj = nn.Conv2d(mid_ch, fuse_ch, kernel_size=1)
        self.deep_proj = nn.Conv2d(deep_ch, fuse_ch, kernel_size=1)
        self.high_proj = nn.Conv2d(high_ch, fuse_ch, kernel_size=1)
        self.edge_proj = nn.Conv2d(high_ch, fuse_ch, kernel_size=1)
        self.guidance_proj = nn.Conv2d(self.guidance_ch, fuse_ch, kernel_size=1)

        fuse_inputs = 6  # low, mid, deep, high, edge and dense-guidance projections
        self.fuse = nn.Sequential(
            nn.Conv2d(fuse_ch * fuse_inputs, fuse_ch, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(fuse_ch, fuse_ch, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.mask_delta = nn.Conv2d(fuse_ch, 1, kernel_size=1)

    def forward(
        self,
        f_low: torch.Tensor,
        f_mid: torch.Tensor,
        f_deep: torch.Tensor,
        f_high: torch.Tensor,
        m_init_logits: torch.Tensor,
        out_hw: Tuple[int, int],
        f_edge: torch.Tensor = None,
        guidance: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
          f_low:         [B, C_low, H', W']
          f_mid:         [B, C_mid, H', W']
          f_deep:        [B, C_deep, H', W']
          f_high:        [B, C_high, H', W']
          m_init_logits: [B, 1, Hm, Wm]
          out_hw: (H, W)

        Returns:
          m_ref_logits: [B, 1, H, W]
        """
        h_feat, w_feat = f_high.shape[-2:]
        f_low_up = F.interpolate(f_low, size=(h_feat, w_feat), mode="bilinear", align_corners=False)
        f_mid_up = F.interpolate(f_mid, size=(h_feat, w_feat), mode="bilinear", align_corners=False)
        f_deep_up = F.interpolate(f_deep, size=(h_feat, w_feat), mode="bilinear", align_corners=False)

        low_p = self.low_proj(f_low_up)   # [B, F, H', W']
        mid_p = self.mid_proj(f_mid_up)   # [B, F, H', W']
        deep_p = self.deep_proj(f_deep_up) # [B, F, H', W']
        high_p = self.high_proj(f_high)   # [B, F, H', W']
        features = [low_p, mid_p, deep_p, high_p]
        if f_edge is None:
            f_edge = torch.zeros_like(f_high)
        features.append(self.edge_proj(f_edge))  # [B, F, H', W']
        if guidance is None:
            guidance = f_high.new_zeros(f_high.shape[0], self.guidance_ch, h_feat, w_feat)
        else:
            guidance = F.interpolate(
                guidance.float(),
                size=(h_feat, w_feat),
                mode="bilinear",
                align_corners=False,
            )
        features.append(self.guidance_proj(guidance))

        f_ms = self.fuse(torch.cat(features, dim=1))  # [B, F, H', W']
        delta = self.mask_delta(f_ms)  # [B, 1, H', W']

        delta_up = F.interpolate(
            delta, size=m_init_logits.shape[-2:], mode="bilinear", align_corners=False
        )  # [B, 1, Hm, Wm]
        m_ref_logits = m_init_logits + delta_up
        m_ref_logits = F.interpolate(m_ref_logits, size=out_hw, mode="bilinear", align_corners=False)
        return m_ref_logits


class FewShotSAM(nn.Module):
    def __init__(self, cfg) -> None:
        super().__init__()
        from segment_anything import sam_model_registry

        self.cfg = cfg
        self.sam = sam_model_registry["vit_h"](checkpoint=cfg.sam_checkpoint)
        sam_dim = int(self.sam.image_encoder.blocks[0].attn.qkv.in_features)
        self.sam_dim = sam_dim
        self.static_lora_blocks = sorted(block for blocks in LORA_GROUPS.values() for block in blocks)
        self.aux_boundary_blocks = set(EDGE_LORA_BLOCKS)
        self.static_lora_rank = 4
        self.static_lora_alpha = 1.0
        self.static_lora_num_experts = 4
        self.proto_dim = 256
        self.moe_router_context_dim = 256
        self.route_proto_input_dim = self.proto_dim * 4
        self.fewshot_encoder = ResNet50FewShotEncoder()
        self._freeze_sam_base()
        self._inject_static_qv_lora()
        self._enable_lora_trainable()

        self.low_block_index = LOW_BLOCK_INDEX
        self.mid_block_index = MID_BLOCK_INDEX
        self.deep_block_index = DEEP_BLOCK_INDEX
        self.prototype_similarity = PrototypeSimilarity()
        self._validate_lora_cache_safety()
        self.sam_proto_proj = nn.Sequential(
            nn.Conv2d(sam_dim, 256, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.router_context_raw_dim = 256 * 4 + 4
        self.router_context_proj = nn.Sequential(
            nn.Linear(self.router_context_raw_dim, self.moe_router_context_dim, bias=True),
            nn.ReLU(inplace=True),
        )
        self.edge_refine_blocks = list(EDGE_LORA_BLOCKS)
        self.multi_refine = MultiScaleRefine(
            low_ch=sam_dim, mid_ch=sam_dim, deep_ch=sam_dim,
            high_ch=256, fuse_ch=128,
        )
        self.base_proj = nn.Conv2d(256, 256, kernel_size=1, bias=False)
        self.edge_refine_projs = nn.ModuleDict({
            str(block_idx): nn.Sequential(
                nn.Conv2d(sam_dim, 256, kernel_size=1, bias=False),
                nn.ReLU(inplace=True),
            )
            for block_idx in self.edge_refine_blocks
        })
        mean = torch.tensor([123.675, 116.28, 103.53], dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor([58.395, 57.12, 57.375], dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("pixel_mean", mean, persistent=False)
        self.register_buffer("pixel_std", std, persistent=False)
        print("ProtoAdapt-SAM: frozen SAM ViT-H / ResNet-50, spatial gate, four routed experts, MSRM")
        self._print_param_stats()

    def _update_gr_prompt_stats(
        self,
        fallback: str,
        area_ratio: float,
        point_on_border: bool,
        near_full: bool,
    ) -> None:
        if not hasattr(self, "_gr_prompt_stats"):
            self._gr_prompt_stats = {
                "total": 0,
                "connected": 0,
                "low_threshold": 0,
                "topk": 0,
                "center": 0,
                "full_image": 0,
                "point_border": 0,
                "area_sum": 0.0,
                "area_max": 0.0,
            }

        stats = self._gr_prompt_stats
        stats["total"] += 1
        stats["area_sum"] += float(area_ratio)
        stats["area_max"] = max(stats["area_max"], float(area_ratio))
        stats["point_border"] += int(point_on_border)
        stats["full_image"] += int(near_full)

        if fallback == "adaptive":
            stats["connected"] += 1
        elif fallback == "lower_threshold":
            stats["low_threshold"] += 1
        elif fallback.startswith("topk"):
            stats["topk"] += 1
        elif fallback.startswith("center"):
            stats["center"] += 1

        if stats["total"] % 100 == 0:
            total = float(stats["total"])
            print(
                "G_r prompt stats every 100 | "
                f"connected={stats['connected'] / total:.3f} "
                f"low_thr={stats['low_threshold'] / total:.3f} "
                f"topk={stats['topk'] / total:.3f} "
                f"center={stats['center'] / total:.3f} "
                f"full_image={stats['full_image'] / total:.3f} "
                f"area_mean={stats['area_sum'] / total:.4f} "
                f"area_max={stats['area_max']:.4f} "
                f"point_border={stats['point_border'] / total:.3f}"
            )
            self._gr_prompt_stats = {
                "total": 0,
                "connected": 0,
                "low_threshold": 0,
                "topk": 0,
                "center": 0,
                "full_image": 0,
                "point_border": 0,
                "area_sum": 0.0,
                "area_max": 0.0,
            }

    def _validate_lora_cache_safety(self) -> None:
        min_lora = min(self.static_lora_blocks) if self.static_lora_blocks else None
        if min_lora is not None and min_lora <= self.mid_block_index:
            raise RuntimeError(
                "Unsafe LoRA block configuration: hybrid prototype encodes SAM features "
                f"up to mid_block_index={self.mid_block_index} before current episode "
                f"prototype/G_r caches are set, but min LoRA block is {min_lora}. "
                "This may reuse stale LoRAQKV caches or cause batch mismatch when K>1. "
                "Keep LoRA blocks > mid_block_index or implement a raw-SAM encode bypass."
            )

    def _freeze_sam_base(self) -> None:
        """Freeze entire SAM: image encoder, prompt encoder, and mask decoder."""
        for p in self.sam.parameters():
            p.requires_grad = False

    def _encode_sam_to_block(self, x: torch.Tensor, stop_block: int) -> torch.Tensor:
        """Run SAM image encoder from patch_embed through block `stop_block`.

        Args:
          x: [B, 3, H, W]  normalized (already preprocessed for SAM)
          stop_block: block index to stop at (inclusive)

        Returns:
          feat: [B, C_tok, H_tok, W_tok]
        """
        encoder = self.sam.image_encoder
        token = encoder.patch_embed(x)  # [B, H', W', C_tok]
        if encoder.pos_embed is not None:
            bsz, h_tok, w_tok, channels_token = token.shape
            token = token.view(bsz, h_tok * w_tok, channels_token)
            pos_embed = encoder.pos_embed.view(
                1, -1, encoder.pos_embed.shape[-1]
            )
            if pos_embed.shape[1] != token.shape[1]:
                h_old = int(pos_embed.shape[1] ** 0.5)
                w_old = int(pos_embed.shape[1] ** 0.5)
                h_new = int(token.shape[1] ** 0.5)
                w_new = int(token.shape[1] ** 0.5)
                pos_embed = pos_embed.reshape(1, h_old, w_old, -1).permute(0, 3, 1, 2)
                pos_embed = F.interpolate(
                    pos_embed, size=(h_new, w_new),
                    mode="bilinear", align_corners=False,
                )
                pos_embed = pos_embed.flatten(2).permute(0, 2, 1)
            pos_embed = pos_embed.expand(bsz, -1, -1)
            token = token + pos_embed
            token = token.view(bsz, h_tok, w_tok, channels_token)

        for idx, blk in enumerate(encoder.blocks):
            if idx > stop_block:
                break
            token = blk(token)

        return token.permute(0, 3, 1, 2).contiguous()  # [B, C_tok, H_tok, W_tok]

    def _inject_static_qv_lora(self) -> None:
        injected_dims = {}
        injected_groups = {}
        injected_edge_usage = {}
        injected_edge_input_usage = {}
        edge_lora_blocks = set(EDGE_LORA_BLOCKS)
        num_blocks = len(self.sam.image_encoder.blocks)
        for block_idx in self.static_lora_blocks:
            if block_idx >= num_blocks:
                raise RuntimeError(
                    f"Configured LoRA block {block_idx} is out of range for SAM backbone "
                    f"with {num_blocks} encoder blocks."
                )
            block = self.sam.image_encoder.blocks[block_idx]
            base_qkv = block.attn.qkv
            group_id = get_lora_group(block_idx, LORA_GROUPS)
            if group_id is None:
                raise RuntimeError(f"LoRA block {block_idx} is missing a configured group.")
            if isinstance(base_qkv, LoRAQKV):
                injected_dims[block_idx] = base_qkv.dim
                injected_groups[block_idx] = group_id
                injected_edge_usage[block_idx] = base_qkv.use_x_edge
                injected_edge_input_usage[block_idx] = base_qkv.use_x_edge
                continue

            dim = int(base_qkv.in_features)
            use_x_edge = block_idx in edge_lora_blocks
            block.attn.qkv = LoRAQKV(
                base_qkv=base_qkv,
                dim=dim,
                rank=self.static_lora_rank,
                alpha=self.static_lora_alpha,
                num_experts=self.static_lora_num_experts,
                proto_dim=self.proto_dim,
                edge_lambda=1.0,
                runtime_scale=0.1,
                block_idx=block_idx,
                group_id=group_id,
                lambda_r=LAMBDA_R[group_id],
                lambda_e=LAMBDA_E[group_id],
                lambda_p=LAMBDA_P[group_id],
                use_x_edge=use_x_edge,
                enable_aux_boundary=(block_idx in self.aux_boundary_blocks),
                edge_hidden_dim=384,
                lora_dropout=0.05,
                router_context_dim=self.moe_router_context_dim,
                route_proto_input_dim=self.route_proto_input_dim,
                moe_router_temperature=float(2.0),
                moe_router_temperature_min=float(1.0),
                moe_router_temperature_anneal_epochs=int(8),
                scale_aware_expert_dilations=tuple((1, 3, 5, 7)),
            )
            injected_dims[block_idx] = dim
            injected_groups[block_idx] = group_id
            injected_edge_usage[block_idx] = use_x_edge
            injected_edge_input_usage[block_idx] = use_x_edge

        print(f"Injected prototype-routed q/v LoRA into SAM blocks: {self.static_lora_blocks}")
        print(f"LoRA block dimensions: {injected_dims}")
        print(f"LoRA block groups: {injected_groups}")
        print(f"LoRA block has X_edge branch: {injected_edge_usage}")
        print(f"LoRA block injects X_edge into experts: {injected_edge_input_usage}")

    def _enable_lora_trainable(self) -> None:
        """Enable all LoRAQKV-internal parameters except base_qkv.

        Freezes the original SAM qkv weights inside each LoRAQKV wrapper,
        then enables every other submodule (LoRA experts, route_mlp,
        edge bottleneck, boundary_head).
        """
        for block in self.sam.image_encoder.blocks:
            qkv = block.attn.qkv
            if not isinstance(qkv, LoRAQKV):
                continue

            # Freeze the wrapped original qkv.
            for p in qkv.base_qkv.parameters():
                p.requires_grad = False

            # Enable all LoRAQKV-owned parameters except base_qkv.
            for name, p in qkv.named_parameters():
                if name.startswith("base_qkv."):
                    p.requires_grad = False
                else:
                    p.requires_grad = True

    def _set_lora_prototype(self, p_fg: torch.Tensor, p_bg: torch.Tensor) -> None:
        for block in self.sam.image_encoder.blocks:
            qkv = block.attn.qkv
            if isinstance(qkv, LoRAQKV):
                qkv.set_prototype(p_fg, p_bg)

    def _set_lora_region_gate(self, g_r: torch.Tensor) -> None:
        for block in self.sam.image_encoder.blocks:
            qkv = block.attn.qkv
            if isinstance(qkv, LoRAQKV):
                qkv.set_region_gate(g_r)

    def set_moe_epoch(self, epoch: int) -> None:
        for block in self.sam.image_encoder.blocks:
            qkv = block.attn.qkv
            if isinstance(qkv, LoRAQKV):
                qkv.set_moe_epoch(epoch)

    def set_lora_boundary_forward_enabled(self, enabled: bool) -> None:
        for block in self.sam.image_encoder.blocks:
            qkv = block.attn.qkv
            if isinstance(qkv, LoRAQKV):
                qkv.set_boundary_forward_enabled(enabled)

    def _set_lora_router_context(self, router_context: torch.Tensor) -> None:
        for block in self.sam.image_encoder.blocks:
            qkv = block.attn.qkv
            if isinstance(qkv, LoRAQKV):
                qkv.set_router_context(router_context)

    def _set_lora_route_prototype_context(self, route_proto_context: torch.Tensor | None) -> None:
        for block in self.sam.image_encoder.blocks:
            qkv = block.attn.qkv
            if isinstance(qkv, LoRAQKV):
                qkv.set_route_prototype_context(route_proto_context)

    def _build_route_prototype_context(
        self,
        route_protos: torch.Tensor,
    ) -> torch.Tensor | None:
        if route_protos is None:
            raise RuntimeError("Full multi-prototype route is enabled, but route_protos is None.")
        return route_protos.flatten(1)

    def _weighted_gap(self, feat: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if weight.shape[-2:] != feat.shape[-2:]:
            weight = F.interpolate(weight, size=feat.shape[-2:], mode="bilinear", align_corners=False)
        den = weight.sum(dim=(2, 3)).clamp_min(1e-6)
        return (feat * weight).sum(dim=(2, 3)) / den

    def _build_moe_router_context(
        self,
        query_fs: torch.Tensor,
        g_r: torch.Tensor,
        sam_query_feat: torch.Tensor = None,
    ) -> torch.Tensor:
        if self.router_context_proj is None:
            return None


        g_for_router = g_r.detach()
        bsz = query_fs.shape[0]
        zeros = query_fs.new_zeros(bsz, 256)

        q_gap = query_fs.mean(dim=(2, 3))
        q_gr_gap = self._weighted_gap(query_fs, g_for_router)

        if sam_query_feat is not None:
            sam_gap = sam_query_feat.mean(dim=(2, 3))
            sam_gr_gap = self._weighted_gap(sam_query_feat, g_for_router)
        else:
            sam_gap = zeros
            sam_gr_gap = zeros

        g_stats = torch.stack(
            [
                g_for_router.mean(dim=(1, 2, 3)),
                g_for_router.std(dim=(1, 2, 3)),
                g_for_router.amax(dim=(1, 2, 3)),
                (g_for_router > 0.5).to(dtype=query_fs.dtype).mean(dim=(1, 2, 3)),
            ],
            dim=1,
        ).to(dtype=query_fs.dtype)

        context_parts = [q_gap, q_gr_gap, sam_gap, sam_gr_gap, g_stats]

        raw_context = torch.cat(context_parts, dim=1)
        return self.router_context_proj(raw_context)

    def _moe_entropy_loss(self) -> tuple[torch.Tensor, int]:
        """Hinge entropy loss to prevent MoE router collapse.

        Only penalizes blocks where alpha entropy drops below target.
        Works on scale-aware blocks only by default.
        """

        losses = []
        target_entropy = float(getattr(self.cfg, "moe_entropy_target", 0.5))
        scale_blocks = set(SCALE_AWARE_EXPERT_BLOCKS)

        for block in self.sam.image_encoder.blocks:
            qkv = block.attn.qkv
            if not isinstance(qkv, LoRAQKV):
                continue
            if (qkv.block_idx not in scale_blocks or not qkv.use_scale_aware_lora_experts):
                continue

            alpha = getattr(qkv, "_last_alpha_for_loss", None)
            if alpha is None:
                continue

            alpha_safe = alpha.clamp_min(1e-8)
            entropy = -(alpha_safe * alpha_safe.log()).sum(dim=1).mean()
            losses.append(F.relu(alpha.new_tensor(target_entropy) - entropy).square())

        if not losses:
            return next(self.parameters()).new_tensor(0.0), 0

        return torch.stack(losses).mean(), len(losses)


    def _print_param_stats(self) -> None:
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        pe_trainable = sum(
            p.numel() for p in self.sam.prompt_encoder.parameters() if p.requires_grad
        )
        md_trainable = sum(
            p.numel() for p in self.sam.mask_decoder.parameters() if p.requires_grad
        )
        ie_trainable = sum(
            p.numel() for p in self.sam.image_encoder.parameters() if p.requires_grad
        )

        lora_params = 0
        for block in self.sam.image_encoder.blocks:
            qkv = block.attn.qkv
            if not isinstance(qkv, LoRAQKV):
                continue
            for name, p in qkv.named_parameters():
                if not name.startswith("base_qkv."):
                    lora_params += p.numel()

        print(
            f"Parameter stats | total={total_params} | "
            f"trainable={trainable_params} | lora={lora_params}"
        )
        print(
            f"SAM trainable | image_encoder={ie_trainable} | "
            f"prompt_encoder={pe_trainable} | mask_decoder={md_trainable}"
        )
        if pe_trainable > 0 or md_trainable > 0:
            print(
                f"WARNING: SAM prompt_encoder/mask_decoder have trainable params "
                f"(pe={pe_trainable}, md={md_trainable}). Expected 0 for PEFT/LoRA."
            )

    def _preprocess_for_sam(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
          x: [B, 3, H, W] in [0, 1]

        Returns:
          x_norm: [B, 3, H, W] normalized as SAM input
        """
        x = x * 255.0
        x = (x - self.pixel_mean) / self.pixel_std
        return x

    def _encode_multiscale(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Run SAM image encoder blocks and return intermediate multi-scale features.

        Args:
          x: [B, 3, H, W]

        Returns:
          f_low:  [B, C_tok, H', W'] from low_block_index
          f_mid:  [B, C_tok, H', W'] from mid_block_index
          f_deep: [B, C_tok, H', W'] from deep_block_index
          f_high: [B, 256, H', W'] from neck(last block)
        """
        encoder = self.sam.image_encoder
        token = encoder.patch_embed(x)  # [B, H', W', C_tok]
        if encoder.pos_embed is not None:
            bsz, h_tok, w_tok, channels = token.shape
            token = token.view(bsz, h_tok * w_tok, channels)  # [B, N, C]

            pos_embed = encoder.pos_embed.view(1, -1, encoder.pos_embed.shape[-1])  # [1, N_old, C]

            # Adapt absolute position embedding to the current token grid.
            if pos_embed.shape[1] != token.shape[1]:
                h_old = int(pos_embed.shape[1] ** 0.5)
                w_old = int(pos_embed.shape[1] ** 0.5)
                h_new = int(token.shape[1] ** 0.5)
                w_new = int(token.shape[1] ** 0.5)

                # ===== DEBUG CHECK（只用于开发阶段）=====
                assert h_old * w_old == pos_embed.shape[1], \
                    f"pos_embed token count is not square: {pos_embed.shape[1]}"
                assert h_new * w_new == token.shape[1], \
                    f"token count is not square: {token.shape[1]}"
                 # =======================================

                pos_embed = pos_embed.reshape(1, h_old, w_old, -1).permute(0, 3, 1, 2)  # [1, C, H_old, W_old]
                pos_embed = F.interpolate(
                    pos_embed,
                    size=(h_new, w_new),
                    mode="bilinear",
                    align_corners=False,
                )
                pos_embed = pos_embed.flatten(2).permute(0, 2, 1)  # [1, N, C]

            pos_embed = pos_embed.expand(bsz, -1, -1)  # [B, N, C]


            assert token.shape == pos_embed.shape, (
                f"token/pos_embed mismatch after interpolation: "
                f"token={token.shape}, pos_embed={pos_embed.shape}"
            )

            token = token + pos_embed
            token = token.view(bsz, h_tok, w_tok, channels)  # [B, H', W', C]

        f_low = None
        f_mid = None
        f_deep = None
        for idx, blk in enumerate(encoder.blocks):
            token = blk(token)  # [B, H', W', C_tok]
            if idx == self.low_block_index:
                f_low = token.permute(0, 3, 1, 2).contiguous()  # [B, C_tok, H', W']
            if idx == self.mid_block_index:
                f_mid = token.permute(0, 3, 1, 2).contiguous()  # [B, C_tok, H', W']
            if idx == self.deep_block_index:
                f_deep = token.permute(0, 3, 1, 2).contiguous()  # [B, C_tok, H', W']

        if f_low is None or f_mid is None or f_deep is None:
            raise RuntimeError(
                f"Invalid low/mid/deep block index: "
                f"{self.low_block_index}, {self.mid_block_index}, {self.deep_block_index}"
            )

        token_last = token.permute(0, 3, 1, 2).contiguous()  # [B, C_tok, H', W']
        f_high = encoder.neck(token_last)  # [B, 256, H', W']
        return f_low, f_mid, f_deep, f_high

    def _decode_without_explicit_prompt(
        self,
        h: torch.Tensor,
        g_r: torch.Tensor,
        s_fg: torch.Tensor,
        s_bg: torch.Tensor,
        out_hw: Tuple[int, int],
        p_fg: Optional[torch.Tensor] = None,
        p_bg: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Decode mask with SAM decoder using box/point prompts from G_r
        plus an optional SAM-native G_r mask prompt.

        Args:
          h:    [B, 256, H', W']
          g_r:  [B, 1, H', W']
          s_fg: [B, H', W']
          s_bg: [B, H', W']
          out_hw: (H, W) query image size

        Returns:
          m_init_logits: [B, 1, 4H', 4W']
        """
        point_coords, point_labels, boxes = self._build_explicit_prompts_from_gr(
            g_r=g_r,
            s_fg=s_fg,
            s_bg=s_bg,
            out_hw=out_hw,
        )
        mask_prompt = None
        mask_prompt = g_r.detach()
        mask_prompt = mask_prompt.clamp(1e-4, 1.0 - 1e-4)
        mask_prompt = torch.logit(mask_prompt)
        mask_prompt = F.interpolate(
            mask_prompt,
            size=self.sam.prompt_encoder.mask_input_size,
            mode="bilinear",
            align_corners=False,
        )

        boxes_for_prompt = boxes
        sparse_prompt_explicit, dense_prompt_explicit = self._encode_explicit_prompts(
            point_coords=point_coords,
            point_labels=point_labels,
            boxes=boxes_for_prompt,
            out_hw=out_hw,
            masks=mask_prompt,
        )

        bsz, channels, h_feat, w_feat = h.shape

        if dense_prompt_explicit.shape[-2:] != (h_feat, w_feat):
            dense_prompt_explicit = F.interpolate(
                dense_prompt_explicit,
                size=(h_feat, w_feat),
                mode="bilinear",
                align_corners=False,
            )
        dense_prompt = dense_prompt_explicit
        sparse_prompt = sparse_prompt_explicit

        image_pe = self.sam.prompt_encoder.get_dense_pe().to(dtype=h.dtype, device=h.device)
        if image_pe.shape[-2:] != (h_feat, w_feat):
            image_pe = F.interpolate(image_pe, size=(h_feat, w_feat), mode="bilinear", align_corners=False)

        logits_list = []
        for b in range(bsz):
            image_embeddings_b = h[b : b + 1]  # [1, 256, H', W']
            dense_prompt_b = dense_prompt[b : b + 1]  # [1, 256, H', W']
            sparse_prompt_b = sparse_prompt[b : b + 1]  # [1, N, 256]


            masks_b, _ = self.sam.mask_decoder(
                image_embeddings=image_embeddings_b,
                image_pe=image_pe,
                sparse_prompt_embeddings=sparse_prompt_b,
                dense_prompt_embeddings=dense_prompt_b,
                multimask_output=False,
            )  # [1, 1, 4H', 4W']
            logits_list.append(masks_b)

        m_init_logits = torch.cat(logits_list, dim=0)  # [B, 1, 4H', 4W']
        return m_init_logits

    def _build_explicit_prompts_from_gr(
        self,
        g_r: torch.Tensor,
        s_fg: torch.Tensor,
        s_bg: torch.Tensor,
        out_hw: Tuple[int, int],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Build one box, dynamic positive points, and hard-background negative points
        from G_r and prototype scores.

        Args:
          g_r: [B, 1, H', W']
          s_fg: [B, H', W']
          s_bg: [B, H', W']
          out_hw: (H, W)

        Returns:
          point_coords: [B, N, 2] in (x, y) pixel coordinates
          point_labels: [B, N] with labels 1/0/-1 for pos/neg/pad
          boxes: [B, 4] in [x_min, y_min, x_max, y_max]
        """
        h_img, w_img = out_hw
        h_low, w_low = g_r.shape[-2:]
        g_img = F.interpolate(g_r, size=(h_img, w_img), mode="bilinear", align_corners=False)  # [B,1,H,W]
        bg_score = (s_bg - s_fg).unsqueeze(1)
        bg_img = F.interpolate(bg_score, size=(h_img, w_img), mode="bilinear", align_corners=False)  # [B,1,H,W]
        smooth_kernel = int(3)
        if smooth_kernel > 1:
            if smooth_kernel % 2 == 0:
                smooth_kernel += 1
            g_img = F.avg_pool2d(
                g_img,
                kernel_size=smooth_kernel,
                stride=1,
                padding=smooth_kernel // 2,
            )
        max_box_area_ratio = float(0.65)
        max_positive_points = max(1, int(3))
        max_negative_points = max(1, int(1))
        min_dist_ratio = float(0.08)

        point_coords = []
        point_labels = []
        boxes = []

        def scale_box_to_image(box_low, h_low, w_low, h_img, w_img):
            x1, y1, x2, y2 = box_low
            sx = float(w_img) / float(w_low)
            sy = float(h_img) / float(h_low)
            return (
                max(0, int(math.floor(x1 * sx))),
                max(0, int(math.floor(y1 * sy))),
                min(w_img - 1, int(math.ceil((x2 + 1) * sx) - 1)),
                min(h_img - 1, int(math.ceil((y2 + 1) * sy) - 1)),
            )

        def largest_component(mask: torch.Tensor) -> torch.Tensor:
            mask_np = mask.detach().cpu().numpy().astype(bool)
            component = torch.zeros_like(mask, dtype=torch.bool)
            if not mask_np.any():
                return component

            labels = None
            num_labels = 0
            try:
                from scipy import ndimage

                labels, num_labels = ndimage.label(mask_np)
            except Exception:
                try:
                    import cv2

                    num_labels, labels = cv2.connectedComponents(mask_np.astype(np.uint8), connectivity=4)
                    num_labels -= 1
                except Exception:
                    visited = np.zeros_like(mask_np, dtype=bool)
                    best_pixels = []
                    height, width = mask_np.shape
                    for yy in range(height):
                        for xx in range(width):
                            if not mask_np[yy, xx] or visited[yy, xx]:
                                continue
                            stack = [(yy, xx)]
                            visited[yy, xx] = True
                            pixels = []
                            while stack:
                                cy, cx = stack.pop()
                                pixels.append((cy, cx))
                                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                                    if 0 <= ny < height and 0 <= nx < width and mask_np[ny, nx] and not visited[ny, nx]:
                                        visited[ny, nx] = True
                                        stack.append((ny, nx))
                            if len(pixels) > len(best_pixels):
                                best_pixels = pixels
                    if best_pixels:
                        ys = torch.tensor([p[0] for p in best_pixels], device=mask.device, dtype=torch.long)
                        xs = torch.tensor([p[1] for p in best_pixels], device=mask.device, dtype=torch.long)
                        component[ys, xs] = True
                    return component

            if num_labels > 0 and labels is not None:
                counts = np.bincount(labels.reshape(-1))
                counts[0] = 0
                largest_label = int(counts.argmax())
                component_np = labels == largest_label
                component = torch.from_numpy(component_np).to(device=mask.device, dtype=torch.bool)
            return component

        def padded_box_from_mask(mask: torch.Tensor, grid_h: int, grid_w: int) -> Tuple[int, int, int, int]:
            ys, xs = torch.nonzero(mask, as_tuple=True)
            x1 = int(xs.min().item())
            x2 = int(xs.max().item())
            y1 = int(ys.min().item())
            y2 = int(ys.max().item())
            pad = max(2, int(0.03 * max(x2 - x1 + 1, y2 - y1 + 1)))
            return (
                max(0, x1 - pad),
                max(0, y1 - pad),
                min(grid_w - 1, x2 + pad),
                min(grid_h - 1, y2 + pad),
            )

        def box_area_ratio(box: Tuple[int, int, int, int]) -> float:
            x1, y1, x2, y2 = box
            return float((x2 - x1 + 1) * (y2 - y1 + 1)) / float(h_img * w_img)

        def topk_box(g_map_low: torch.Tensor, h_low: int, w_low: int, topk: int = 50) -> Tuple[Tuple[int, int, int, int], torch.Tensor, bool]:
            margin = max(3, int(0.02 * min(h_low, w_low)))
            valid = torch.ones_like(g_map_low, dtype=torch.bool)
            valid[:margin, :] = False
            valid[-margin:, :] = False
            valid[:, :margin] = False
            valid[:, -margin:] = False

            scores = g_map_low.masked_fill(~valid, float("-inf")).flatten()
            k = min(topk, int(torch.isfinite(scores).sum().item()))
            if k <= 0:
                return center_box_low(), torch.zeros_like(g_map_low, dtype=torch.bool), True

            _, indices = torch.topk(scores, k=k)
            ys = indices // w_low
            xs = indices % w_low
            mask = torch.zeros_like(g_map_low, dtype=torch.bool)
            mask[ys, xs] = True
            return padded_box_from_mask(mask, h_low, w_low), mask, False

        def center_box() -> Tuple[int, int, int, int]:
            cx, cy = w_img // 2, h_img // 2
            bw, bh = w_img // 2, h_img // 2
            return (
                max(0, cx - bw // 2),
                max(0, cy - bh // 2),
                min(w_img - 1, cx + bw // 2),
                min(h_img - 1, cy + bh // 2),
            )

        def center_box_low() -> Tuple[int, int, int, int]:
            cx, cy = w_low // 2, h_low // 2
            bw, bh = w_low // 2, h_low // 2
            return (
                max(0, cx - bw // 2),
                max(0, cy - bh // 2),
                min(w_low - 1, cx + bw // 2),
                min(h_low - 1, cy + bh // 2),
            )

        def valid_region_for_points(region: torch.Tensor, box: Tuple[int, int, int, int]) -> torch.Tensor:
            margin = max(3, int(0.02 * min(h_img, w_img)))
            valid = region.clone()
            valid[:margin, :] = False
            valid[-margin:, :] = False
            valid[:, :margin] = False
            valid[:, -margin:] = False

            if not valid.any():
                x1, y1, x2, y2 = box
                valid = torch.zeros_like(region, dtype=torch.bool)
                valid[y1 : y2 + 1, x1 : x2 + 1] = True
                valid[:margin, :] = False
                valid[-margin:, :] = False
                valid[:, :margin] = False
                valid[:, -margin:] = False

            return valid

        def choose_positive_points(g_map: torch.Tensor, region: torch.Tensor, box: Tuple[int, int, int, int]):
            valid = valid_region_for_points(region, box)
            selected = []
            min_dist = max(1, int(min_dist_ratio * min(h_img, w_img)))

            for _ in range(max_positive_points):
                if not valid.any():
                    break
                scores = g_map.masked_fill(~valid, float("-inf"))
                flat_idx = int(torch.argmax(scores).item())
                cx = flat_idx % w_img
                cy = flat_idx // w_img
                selected.append((cx, cy))

                yy, xx = torch.meshgrid(
                    torch.arange(h_img, device=g_map.device),
                    torch.arange(w_img, device=g_map.device),
                    indexing="ij",
                )
                too_close = (xx - cx).pow(2) + (yy - cy).pow(2) <= min_dist * min_dist
                valid = valid & ~too_close

            if selected:
                return selected

            x1, y1, x2, y2 = box
            return [((x1 + x2) // 2, (y1 + y2) // 2)]

        def choose_negative_points(
            bg_map: torch.Tensor,
            box: Tuple[int, int, int, int],
            pos_points,
        ):
            margin = max(3, int(0.02 * min(h_img, w_img)))
            x1, y1, x2, y2 = box
            min_dist = max(1, int(min_dist_ratio * min(h_img, w_img)))

            not_border = torch.ones_like(bg_map, dtype=torch.bool)
            not_border[:margin, :] = False
            not_border[-margin:, :] = False
            not_border[:, :margin] = False
            not_border[:, -margin:] = False

            outside_box = torch.ones_like(bg_map, dtype=torch.bool)
            outside_box[y1 : y2 + 1, x1 : x2 + 1] = False

            yy, xx = torch.meshgrid(
                torch.arange(h_img, device=bg_map.device),
                torch.arange(w_img, device=bg_map.device),
                indexing="ij",
            )

            pos_far = torch.ones_like(bg_map, dtype=torch.bool)
            for cx, cy in pos_points:
                pos_far = pos_far & (((xx - cx).pow(2) + (yy - cy).pow(2)) > min_dist * min_dist)

            selected = []

            def select_from(valid_mask: torch.Tensor):
                valid = valid_mask.clone()
                while len(selected) < max_negative_points and valid.any():
                    scores = bg_map.masked_fill(~valid, float("-inf"))
                    flat_idx = int(torch.argmax(scores).item())
                    if not torch.isfinite(scores.flatten()[flat_idx]):
                        break
                    cx = flat_idx % w_img
                    cy = flat_idx // w_img
                    selected.append((cx, cy))
                    too_close = (xx - cx).pow(2) + (yy - cy).pow(2) <= min_dist * min_dist
                    valid = valid & ~too_close
                return len(selected) >= max_negative_points

            if not select_from(not_border & outside_box & pos_far):
                if not select_from(not_border & pos_far):
                    select_from(pos_far)

            if selected:
                return selected[:max_negative_points]

            return [((x1 + x2) // 2, (y1 + y2) // 2)]

        prompt_diagnostics = None
        for b in range(g_img.shape[0]):
            g_map = g_img[b, 0]  # [H, W]
            g_map_low = g_r[b, 0]  # [H_low, W_low]
            bg_map = bg_img[b, 0]  # [H, W]
            
            g_mean = g_map_low.mean()
            g_std = g_map_low.std()
            
            if g_map_low.max() < 0.1:
                box_low = center_box_low()
                component_low = torch.zeros_like(g_map_low, dtype=torch.bool)
                x1_l, y1_l, x2_l, y2_l = box_low
                component_low[y1_l : y2_l + 1, x1_l : x2_l + 1] = True
                fallback = "center_silent"
            else:
                threshold = torch.maximum(g_mean + 0.5 * g_std, g_map_low.new_tensor(0.5))
                fallback = "adaptive"

                component_low = largest_component(g_map_low > threshold)
                if not component_low.any() or int(component_low.sum().item()) < 4:
                    threshold = torch.maximum(g_mean, g_map_low.new_tensor(0.4))
                    component_low = largest_component(g_map_low > threshold)
                    fallback = "lower_threshold"

            if fallback != "center_silent" and component_low.any() and int(component_low.sum().item()) >= 4:
                box_low = padded_box_from_mask(component_low, h_low, w_low)
            elif fallback != "center_silent":
                box_low, component_low, used_center = topk_box(g_map_low, h_low, w_low)
                fallback = "center" if used_center else "topk"

            if fallback == "center_silent":
                box = center_box()
            else:
                box = scale_box_to_image(box_low, h_low, w_low, h_img, w_img)

            area_ratio = box_area_ratio(box)
            near_full = area_ratio > max_box_area_ratio
            if near_full and fallback != "center_silent":
                box_low, component_low, used_center = topk_box(g_map_low, h_low, w_low)
                fallback = "center" if used_center else "topk_large_box"
                box = scale_box_to_image(box_low, h_low, w_low, h_img, w_img)
                area_ratio = box_area_ratio(box)
                near_full = area_ratio > max_box_area_ratio

            if near_full and fallback != "center_silent":
                box = center_box()
                box_low = center_box_low()
                component_low = torch.zeros_like(g_map_low, dtype=torch.bool)
                x1_l, y1_l, x2_l, y2_l = box_low
                component_low[y1_l : y2_l + 1, x1_l : x2_l + 1] = True
                fallback = "center_large_box"
                area_ratio = box_area_ratio(box)
                near_full = area_ratio > max_box_area_ratio

            component_img = F.interpolate(
                component_low.float()[None, None],
                size=(h_img, w_img),
                mode="nearest",
            )[0, 0].bool()

            pos_points = choose_positive_points(g_map, component_img, box)
            neg_points = choose_negative_points(bg_map, box, pos_points)
            component = component_img
            point_on_border = any(
                cx <= 0 or cy <= 0 or cx >= (w_img - 1) or cy >= (h_img - 1)
                for cx, cy in pos_points
            )
            self._update_gr_prompt_stats(
                fallback=fallback,
                area_ratio=area_ratio,
                point_on_border=point_on_border,
                near_full=near_full,
            )
            if prompt_diagnostics is not None:
                prompt_diagnostics.append(
                    {
                        "fallback": fallback,
                        "box_area_ratio": float(area_ratio),
                        "near_full": bool(near_full),
                        "point_on_border": bool(point_on_border),
                    }
                )

            coords_b = [[float(cx), float(cy)] for cx, cy in pos_points[:max_positive_points]]
            labels_b = [1] * len(coords_b)
            while len(coords_b) < max_positive_points:
                coords_b.append([0.0, 0.0])
                labels_b.append(-1)
            for cx_neg, cy_neg in neg_points[:max_negative_points]:
                coords_b.append([float(cx_neg), float(cy_neg)])
                labels_b.append(0)
            while len(labels_b) < (max_positive_points + max_negative_points):
                coords_b.append([0.0, 0.0])
                labels_b.append(-1)

            point_coords.append(torch.tensor(coords_b, device=g_r.device, dtype=g_r.dtype))
            point_labels.append(torch.tensor(labels_b, device=g_r.device, dtype=torch.int64))

            boxes.append(torch.tensor([float(v) for v in box], device=g_r.device, dtype=g_r.dtype))


        point_coords_t = torch.stack(point_coords, dim=0)  # [B, N, 2]
        point_labels_t = torch.stack(point_labels, dim=0)  # [B, N]
        boxes_t = torch.stack(boxes, dim=0)  # [B, 4]
        return point_coords_t, point_labels_t, boxes_t

    def _as_guidance_map(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        return x

    def _build_dense_guidance(self, g_r, m_init_logits, target_hw):
        """Pack the fixed [G_r, sigmoid(M_init)] dense guidance."""
        maps = [self._as_guidance_map(g_r).float(), torch.sigmoid(m_init_logits)]
        return torch.cat([
            F.interpolate(m, size=target_hw, mode="bilinear", align_corners=False)
            for m in maps
        ], dim=1)

    def _encode_explicit_prompts(
        self,
        point_coords: torch.Tensor,
        point_labels: torch.Tensor,
        boxes: torch.Tensor,
        out_hw: Tuple[int, int],
        masks: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode box + positive/negative point prompts and optional mask prompt with SAM prompt encoder.
        """
        prompt_encoder = self.sam.prompt_encoder
        in_h, in_w = prompt_encoder.input_image_size
        out_h, out_w = out_hw

        scale_x = float(in_w) / float(out_w)
        scale_y = float(in_h) / float(out_h)

        point_coords_scaled = point_coords.clone()
        point_coords_scaled[..., 0] = point_coords_scaled[..., 0] * scale_x
        point_coords_scaled[..., 1] = point_coords_scaled[..., 1] * scale_y

        boxes_scaled = None
        if boxes is not None:
            boxes_scaled = boxes.clone()
            boxes_scaled[..., 0] = boxes_scaled[..., 0] * scale_x
            boxes_scaled[..., 2] = boxes_scaled[..., 2] * scale_x
            boxes_scaled[..., 1] = boxes_scaled[..., 1] * scale_y
            boxes_scaled[..., 3] = boxes_scaled[..., 3] * scale_y

        try:
            sparse_prompt_embeddings, dense_prompt_embeddings = prompt_encoder(
                points=(point_coords_scaled, point_labels),
                boxes=boxes_scaled,
                masks=masks,
            )
        except Exception as exc:
            print(f"[PromptEncoder] ERROR: {type(exc).__name__}: {exc}")
            raise

        return sparse_prompt_embeddings, dense_prompt_embeddings

    def forward(
        self,
        I_s: torch.Tensor,
        M_s: torch.Tensor,
        I_q: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
          I_s: [B, K, 3, H, W]
          M_s: [B, K, 1, H, W]
          I_q: [B, 3, H, W]

        Returns:
          M_init: [B, 1, H, W]
          M_ref:  [B, 1, H, W]
          B_pred: [B, 1, H', W']
          G_r:    [B, 1, H', W']
        """
        bsz, k_shot, _, h_img, w_img = I_s.shape

        I_s_flat = I_s.view(bsz * k_shot, 3, h_img, w_img)  # [B*K, 3, H, W]

        # Few-shot semantic branch: support/query features come from ResNet-50.
        support_fs = self.fewshot_encoder(I_s_flat)  # [B*K, 256, Hr, Wr]
        query_fs = self.fewshot_encoder(I_q)  # [B, 256, Hr, Wr]
        h_fs, w_fs = query_fs.shape[-2:]
        support_fs = support_fs.view(bsz, k_shot, 256, h_fs, w_fs)  # [B, K, 256, Hr, Wr]
        # Hybrid prototype: SAM-space support/query features from block 15.
        I_s_sam = self._preprocess_for_sam(I_s_flat)  # [B*K, 3, H, W]
        sam_support_feat = self._encode_sam_to_block(I_s_sam, stop_block=self.mid_block_index)
        sam_support_feat = self.sam_proto_proj(sam_support_feat)  # [B*K, 256, Hs, Ws]
        sam_h, sam_w = sam_support_feat.shape[-2:]
        sam_support_feat = sam_support_feat.view(bsz, k_shot, 256, sam_h, sam_w)

        I_q_sam = self._preprocess_for_sam(I_q)  # [B, 3, H, W]
        sam_query_feat = self._encode_sam_to_block(I_q_sam, stop_block=self.mid_block_index)
        sam_query_feat = self.sam_proto_proj(sam_query_feat)  # [B, 256, Hs, Ws]

        sam_support_mask = F.interpolate(
            M_s.view(bsz * k_shot, 1, h_img, w_img),
            size=(sam_h, sam_w), mode="area",
        ).view(bsz, k_shot, 1, sam_h, sam_w)

        p_fg, p_bg, g_r, s_fg, s_bg, score_proto, score_prior, route_protos, route_stats, score_gr, core_stats = self.prototype_similarity(
            support_feat=support_fs,
            support_mask=M_s,
            query_feat=query_fs,
            sam_support_feat=sam_support_feat,
            sam_query_feat=sam_query_feat,
            sam_support_mask=sam_support_mask,
        )
        self._set_lora_prototype(p_fg, p_bg)
        route_proto_context = self._build_route_prototype_context(route_protos)
        self._set_lora_route_prototype_context(route_proto_context)
        self._set_lora_region_gate(g_r)
        router_context = self._build_moe_router_context(
            query_fs=query_fs,
            g_r=g_r,
            sam_query_feat=sam_query_feat,
        )
        self._set_lora_router_context(router_context)

        # SAM segmentation branch remains unchanged except internal q/v LoRA is now prototype-routed.
        I_q_norm = self._preprocess_for_sam(I_q)
        f_low_q, f_mid_q, f_deep_q, f_high_q = self._encode_multiscale(I_q_norm)

        # Decode path uses SAM high-resolution feature grid, so align few-shot guidance maps.
        h_feat, w_feat = f_high_q.shape[-2:]
        if g_r.shape[-2:] != (h_feat, w_feat):
            g_r = F.interpolate(g_r, size=(h_feat, w_feat), mode="bilinear", align_corners=False)
            score_gr = F.interpolate(score_gr, size=(h_feat, w_feat), mode="bilinear", align_corners=False)
            s_fg = F.interpolate(s_fg.unsqueeze(1), size=(h_feat, w_feat), mode="bilinear", align_corners=False).squeeze(1)
            s_bg = F.interpolate(s_bg.unsqueeze(1), size=(h_feat, w_feat), mode="bilinear", align_corners=False).squeeze(1)

        h = self.base_proj(f_high_q)  # [B, 256, H', W']

        def _get_refine_edge(block_idx: int) -> torch.Tensor:
            qkv = self.sam.image_encoder.blocks[block_idx].attn.qkv
            edge = getattr(qkv, "last_edge_fuse", None)
            if edge is None or str(block_idx) not in self.edge_refine_projs:
                return torch.zeros_like(h)
            if edge.shape[0] != h.shape[0]:
                return torch.zeros_like(h)
            edge = self.edge_refine_projs[str(block_idx)](edge)
            return F.interpolate(edge, size=h.shape[-2:], mode="bilinear", align_corners=False)

        edge_blocks = self.edge_refine_blocks[-1:]
        edge_ms = _get_refine_edge(edge_blocks[0]) if edge_blocks else None

        m_init_logits = self._decode_without_explicit_prompt(
            h, g_r, s_fg, s_bg,
            out_hw=(h_img, w_img),
            p_fg=p_fg,
            p_bg=p_bg,
        )  # [B, 1, Hm, Wm]
        m_init = torch.sigmoid(
            F.interpolate(m_init_logits, size=(h_img, w_img), mode="bilinear", align_corners=False)
        )  # [B, 1, H, W]

        def _get_lora_boundary_pred(block_idx: int) -> torch.Tensor:
            qkv = self.sam.image_encoder.blocks[block_idx].attn.qkv
            pred = getattr(qkv, "last_edge_boundary_pred", None)
            if pred is None or pred.shape[0] != h.shape[0]:
                return None
            return pred

        def _get_lora_boundary_logits(block_idx: int) -> torch.Tensor:
            qkv = self.sam.image_encoder.blocks[block_idx].attn.qkv
            logits = getattr(qkv, "last_edge_boundary_logits", None)
            if logits is None or logits.shape[0] != h.shape[0]:
                return None
            return logits

        lora_edge_preds = []
        lora_edge_logits = []
        for idx in sorted(self.aux_boundary_blocks):
            pred = _get_lora_boundary_pred(idx)
            if pred is not None:
                lora_edge_preds.append(pred)
            logits = _get_lora_boundary_logits(idx)
            if logits is not None:
                lora_edge_logits.append(logits)


        dense_guidance = self._build_dense_guidance(
            g_r=g_r,
            m_init_logits=m_init_logits,
            target_hw=h.shape[-2:],
        )

        m_ref_logits = self.multi_refine(
            f_low=f_low_q,
            f_mid=f_mid_q,
            f_deep=f_deep_q,
            f_high=h,
            m_init_logits=m_init_logits,
            out_hw=(h_img, w_img),
            f_edge=edge_ms,
            guidance=dense_guidance,
        )  # [B, 1, H, W]
        m_ref = torch.sigmoid(m_ref_logits)
        l_moe_entropy, moe_entropy_blocks = self._moe_entropy_loss()

        output = {
            "M_init": m_init,
            "M_ref": m_ref,
            "B_pred": None,
            "B_lora": lora_edge_preds,
            "B_lora_logits": lora_edge_logits,
            "G_r": g_r,
            "M_ref_logits": m_ref_logits,
            "score_proto": score_proto,
            "score_prior": score_prior,
            "score_gr": score_gr,
            "proto_core_area": core_stats["core_area"],
            "proto_core_fallback_rate": core_stats["core_fallback_rate"],
            "L_moe_entropy": l_moe_entropy,
            "moe_entropy_blocks": moe_entropy_blocks,
        }
        return output


def validate_checkpoint_model(saved: dict) -> None:
    """Reject legacy metadata for a different model before strict weight loading.

    This table validates old checkpoints; it does not configure the model.
    Dataset sampling metadata does not override the release evaluation protocol.
    """
    expected = {
        'sam_type': 'vit_h',
        'fewshot_backbone': 'resnet50',
        'fewshot_pretrained': True,
        'fewshot_freeze_backbone': True,
        'use_lora_adaptation': True,
        'use_edge_lora_input': True,
        'lora_rank': 4,
        'lora_runtime_scale': 0.1,
        'lora_dropout': 0.05,
        'prototype_alpha': 4.0,
        'prototype_beta': -0.2,
        'use_prior_enhanced_gr': True,
        'prior_lambda': 0.3,
        'use_fb_separated_gr': True,
        'fb_bg_gamma': 0.75,
        'use_learned_fusion_weights': True,
        'fusion_weight_delta_scale': 0.1,
        'use_matching_prototype_score': True,
        'use_hybrid_prototype': True,
        'hybrid_lambda_sam': 0.6,
        'use_multi_prototype': True,
        'use_fg_core_prototype': True,
        'fg_core_erode_radius': 1,
        'fg_core_min_pixels': 10,
        'fg_core_min_area_ratio': 0.002,
        'use_fg_core_for_gr': True,
        'use_fg_core_for_router': True,
        'edge_hidden_dim': 384,
        'max_box_area_ratio': 0.65,
        'prompt_gr_smooth_kernel': 3,
        'use_gr_mask_prompt': True,
        'gr_mask_prompt_detach': True,
        'use_box_prompt': True,
        'max_positive_points': 3,
        'max_negative_points': 1,
        'prompt_point_min_dist_ratio': 0.08,
        'moe_experts': 4,
        'scale_aware_expert_dilations': (1, 3, 5, 7),
        'moe_router_temperature': 2.0,
        'moe_router_temperature_min': 1.0,
        'moe_router_temperature_anneal_epochs': 8,
        'use_multiscale_refine': True,
        'use_lightweight_refine': False,
        'use_refine_edge_input': True,
        'use_dense_guidance_refine': True,
        'dense_guidance_names': ('g_r', 'm_init'),
        'dense_guidance_norm': 'minmax',
        'lora_groups': {1: [20, 21, 22, 23], 2: [24, 25, 26, 27], 3: [28, 29, 30, 31]},
        'edge_lora_blocks': [23, 31],
        'aux_boundary_blocks': [23, 31],
        'lambda_r': {1: 0.7, 2: 0.85, 3: 1.0},
        'lambda_e': {1: 0.25, 2: 0.3, 3: 0.35},
        'lambda_p': {1: 0.6, 2: 0.8, 3: 1.0},
    }
    mode = saved.get("gr_lora_gate_mode")
    if mode is None:
        mode = "spatial" if saved.get("use_gr_lora_gate", True) else "none"
    routing = saved.get("moe_routing_mode")
    if routing is None:
        routing = "prototype" if saved.get("use_moe_routing", True) else "none"
    if mode != "spatial" or routing != "prototype":
        raise ValueError(f"Checkpoint is not the full model: gate={mode}, routing={routing}")
    for key, expected_value in expected.items():
        if key in saved:
            value = saved[key]
            if isinstance(expected_value, tuple):
                value = tuple(value)
            if value != expected_value:
                raise ValueError(
                    f"Checkpoint model setting {key}={value!r} conflicts with "
                    f"the full-method release ({expected_value!r})."
                )
