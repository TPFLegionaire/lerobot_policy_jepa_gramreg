"""JEPAGramRegPolicy: Contact-Transitive & Controllability-Gramian JEPA policy for LeRobot."""

from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
from typing import Any, ClassVar
import warnings

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE
from torch import Tensor

from jepa_gramreg.atlas import GatedResidualPredictor
from jepa_gramreg.belief import (
    KalmanWorldBeliefFilter,
    LocalRetinaContrastNorm,
    compute_camera_image_gate,
    compute_spatial_softmax_precision,
    infer_complementary_stereo_subspace,
)
from jepa_gramreg.gramreg import (
    ContactTransitiveGramReg,
    KalmanMinimalGramReg,
    SupplyCoupledBalancedGramReg,
)
from jepa_gramreg.integrations import DINOv2ControlAdapter, PretrainedViTGramRegAdapter, SpatialSoftmaxPool2d
from jepa_gramreg.multitask import (
    MultiTaskSharedActuatorGramReg,
    infer_multitask_world_subspace,
)
from jepa_gramreg.subspace_flow import (
    PRAGReflowActionDistiller,
    align_subspace_procrustes,
    infer_contact_transitive_subspace,
    infer_controllable_subspace,
    infer_kalman_task_subspace,
    selective_contact_nullspace_mask,
)

from lerobot_policy_jepa_gramreg.configuration_jepa_gramreg import JEPAGramRegConfig


class _SpotlightConvTokenBackbone(nn.Module):
    """Spatially local DrQ/ViT-style convolutional patch-token extractor (zero cross-frame or global-image norm leakage)."""

    def __init__(
        self,
        in_channels: int = 3,
        token_dim: int = 96,
        *,
        local_contrast_norm: bool = False,
        affine_contrast_norm: bool = False,
    ) -> None:
        super().__init__()
        self.token_dim = int(token_dim)
        self.grid_hw = (32, 32)
        self.retina_norm: LocalRetinaContrastNorm | None = (
            LocalRetinaContrastNorm(in_channels=in_channels, affine_invariant=bool(affine_contrast_norm))
            if local_contrast_norm
            else None
        )
        stem_in = self.retina_norm.out_channels if self.retina_norm is not None else int(in_channels)
        self.stem = nn.Sequential(
            nn.Conv2d(stem_in, 32, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, self.token_dim, kernel_size=1, stride=1, padding=0),
            nn.SiLU(),
        )

    def forward(self, img: Tensor) -> Tensor:
        x = self.retina_norm(img) if self.retina_norm is not None else img
        feat = self.stem(x)
        if feat.shape[-2:] != self.grid_hw:
            feat = F.adaptive_avg_pool2d(feat, self.grid_hw)
        return feat.flatten(2).transpose(1, 2).contiguous()  # [B, 1024, C_tok]


class _ResGroupBlock2d(nn.Module):
    """Batch-size-independent GroupNorm residual block (zero BatchNorm cross-frame or lighting-stat drift)."""

    def __init__(self, channels: int, groups: int = 8, dilation: int = 1) -> None:
        super().__init__()
        pad = int(dilation)
        self.block = nn.Sequential(
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=pad, dilation=pad, bias=False),
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.block(x)


class _SpotlightResNetTokenBackbone(nn.Module):
    """Multi-scale CoordConv + GroupNorm Residual Pyramid (`v0.9.0`, `16x16` tokens, full-arm receptive field).

    Resolves identical-color multi-link kinematic chains (e.g. 6-DoF matte-black `SO-101` base/shoulder/elbow/wrist)
    where a 2-layer `7x7`-receptive-field stem aliases adjacent links, while keeping `LocalRetinaContrastNorm`
    front-end glare/lighting invariance and zero `BatchNorm2d` batch-stat leakage.
    """

    def __init__(
        self,
        in_channels: int = 3,
        token_dim: int = 128,
        *,
        local_contrast_norm: bool = True,
        affine_contrast_norm: bool = False,
    ) -> None:
        super().__init__()
        self.token_dim = int(token_dim)
        self.grid_hw = (16, 16)
        self.retina_norm: LocalRetinaContrastNorm | None = (
            LocalRetinaContrastNorm(
                in_channels=in_channels,
                kernel_size=5 if affine_contrast_norm else 7,
                contrast_floor=0.035 if affine_contrast_norm else 0.04,
                affine_invariant=bool(affine_contrast_norm),
                macro_kernel_size=11,
            )
            if local_contrast_norm
            else None
        )
        vis_ch = self.retina_norm.out_channels if self.retina_norm is not None else int(in_channels)
        # +2 CoordConv (x, y) spatial channels (masked to 0 on dead/constant frames so blackouts stay 0)
        self.stage1 = nn.Sequential(
            nn.Conv2d(vis_ch + 2, 48, kernel_size=3, stride=2, padding=1, bias=False),
            _ResGroupBlock2d(48, groups=6, dilation=1),
        )
        self.stage2 = nn.Sequential(
            nn.GroupNorm(6, 48),
            nn.SiLU(),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False),
            _ResGroupBlock2d(96, groups=8, dilation=1),
            _ResGroupBlock2d(96, groups=8, dilation=2),
        )
        self.proj = nn.Sequential(
            nn.GroupNorm(8, 96),
            nn.SiLU(),
            nn.Conv2d(96, self.token_dim, kernel_size=1, stride=1, padding=0),
        )
        # Coarse 8x8 -> 4x4 kinematic chain pyramid (matches ResNet-18 4x4 full-arm spatial grid without BatchNorm)
        self.grid_cell_dim = 48
        self.grid_out_dim = 16 * self.grid_cell_dim
        self.stage3_4 = nn.Sequential(
            nn.GroupNorm(8, 96),
            nn.SiLU(),
            nn.Conv2d(96, 160, kernel_size=3, stride=2, padding=1, bias=False),
            _ResGroupBlock2d(160, groups=8, dilation=1),
            nn.GroupNorm(8, 160),
            nn.SiLU(),
            nn.Conv2d(160, 192, kernel_size=3, stride=2, padding=1, bias=False),
            _ResGroupBlock2d(192, groups=8, dilation=1),
            nn.GroupNorm(8, 192),
            nn.SiLU(),
            nn.Conv2d(192, self.grid_cell_dim, kernel_size=1, stride=1, padding=0),
        )

    def forward_with_grid(self, img: Tensor) -> tuple[Tensor, Tensor]:
        bsz, _, h, w = img.shape
        if bsz == 0:
            return (
                torch.zeros((0, self.grid_hw[0] * self.grid_hw[1], self.token_dim), device=img.device, dtype=img.dtype),
                torch.zeros((0, self.grid_out_dim), device=img.device, dtype=img.dtype),
            )
        x = self.retina_norm(img) if self.retina_norm is not None else img
        active = (x.flatten(1).abs().amax(dim=-1) > 1.0e-5).to(dtype=x.dtype).view(bsz, 1, 1, 1)
        gy = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype).view(1, 1, h, 1).expand(bsz, 1, h, w)
        gx = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype).view(1, 1, 1, w).expand(bsz, 1, h, w)
        h1 = self.stage1(torch.cat([x, gx * active, gy * active], dim=1))
        h2 = self.stage2(h1)
        feat = self.proj(h2)
        if feat.shape[-2:] != self.grid_hw:
            feat = F.adaptive_avg_pool2d(feat, self.grid_hw)
        g4 = self.stage3_4(h2)
        if g4.shape[-2:] != (4, 4):
            g4 = F.adaptive_avg_pool2d(g4, (4, 4))
        # Suppress top ceiling/backdrop strip (row 0 of 4x4 corresponds to y in [-1.0, -0.5]) against room-mover clutter
        row_mask = torch.tensor([0.15, 1.0, 1.0, 1.0], device=g4.device, dtype=g4.dtype).view(1, 1, 4, 1)
        g4_flat = (g4 * row_mask * active).reshape(bsz, self.grid_out_dim)
        return feat.flatten(2).transpose(1, 2).contiguous(), g4_flat

    def forward(self, img: Tensor) -> Tensor:
        toks, _ = self.forward_with_grid(img)
        return toks


class _SpotlightMultimodalEncoder(nn.Module):
    """Encodes multi-camera images + optional proprio/env state into `(z_t [B, D], h_pre [B, H_p])`."""

    def __init__(self, config: JEPAGramRegConfig) -> None:
        super().__init__()
        self.config = config
        self.image_keys = list(config.image_features.keys()) if config.image_features else []
        self.has_robot_state = config.robot_state_feature is not None
        self.has_env_state = config.env_state_feature is not None
        self.include_second_moments = bool(getattr(config, "include_second_moments", False))
        kp_geom_mult = 5 if self.include_second_moments else 2
        kp_full_mult = 6 if self.include_second_moments else 3
        grid_extra = (16 * 48) if config.vision_backbone == "spotlight_resnet" else 0
        self.cam_feat_dim = (
            (kp_geom_mult * int(config.spatial_channels))
            if (config.vision_backbone != "dinov2_vits14" and int(config.attended_value_dim) == 0)
            else (int(config.spatial_channels) * (kp_full_mult + int(config.attended_value_dim)))
        ) + grid_extra

        pre_dim = 0
        sp_ch = int(config.spatial_channels)
        val_dim = int(config.attended_value_dim)
        cam_feat_dim = self.cam_feat_dim
        self.multi_cam_belief = bool(config.use_belief_filter and len(self.image_keys) > 1)
        self.multi_cam_stems = bool(self.multi_cam_belief and config.vision_backbone != "dinov2_vits14")

        if self.image_keys:
            first_ft = next(iter(config.image_features.values()))
            in_ch = int(first_ft.shape[0])
            if config.vision_backbone == "dinov2_vits14":
                unfreeze_n = 0 if config.freeze_vision_backbone else 2
                self.dinov2: DINOv2ControlAdapter | None = DINOv2ControlAdapter.from_pretrained(
                    accept_upstream_license=True,
                    pretrained=config.pretrained_dinov2,
                    unfreeze_last_n_blocks=unfreeze_n,
                    latent_dim=config.latent_dim,
                    spatial_channels=sp_ch,
                    attended_value_dim=val_dim,
                    softmax_temp=config.spotlight_temperature,
                    include_second_moments=self.include_second_moments,
                )
                # Freeze unused adapter sub-heads since _SpotlightMultimodalEncoder applies unified multimodal projector
                for p in self.dinov2.adapter.projector.parameters():
                    p.requires_grad_(False)
                for p in self.dinov2.adapter.token_predictor.parameters():
                    p.requires_grad_(False)
                if bool(getattr(config, "per_camera_dinov2_adapters", False)) and len(self.image_keys) > 1:
                    for p in self.dinov2.adapter.parameters():
                        p.requires_grad_(False)
                    t_dim = int(self.dinov2.adapter.token_dim)
                    n_pref = int(self.dinov2.adapter.num_prefix_tokens)
                    self.cam_dino_adapters: nn.ModuleList | None = nn.ModuleList(
                        [
                            PretrainedViTGramRegAdapter(
                                token_dim=t_dim,
                                latent_dim=config.latent_dim,
                                spatial_channels=sp_ch,
                                attended_value_dim=val_dim,
                                num_prefix_tokens=n_pref,
                                softmax_temp=config.spotlight_temperature,
                                include_second_moments=self.include_second_moments,
                            )
                            for _ in self.image_keys
                        ]
                    )
                    for cad in self.cam_dino_adapters:
                        for p in cad.projector.parameters():
                            p.requires_grad_(False)
                        for p in cad.token_predictor.parameters():
                            p.requires_grad_(False)
                else:
                    self.cam_dino_adapters = None
                self.conv_backbone: _SpotlightConvTokenBackbone | None = None
                self.token_filter: nn.Module | None = None
                self.value_filter: nn.Module | None = None
                self.spatial_pool: SpatialSoftmaxPool2d | None = None
                self.cam_conv_backbones: nn.ModuleList | None = None
                self.cam_token_filters: nn.ModuleList | None = None
                self.cam_value_filters: nn.ModuleList | None = None
            elif self.multi_cam_stems:
                self.dinov2 = None
                self.cam_dino_adapters = None
                self.conv_backbone = None
                self.token_filter = None
                self.value_filter = None
                is_res = config.vision_backbone == "spotlight_resnet"
                tok_dim = 128 if is_res else 96
                bb_cls = _SpotlightResNetTokenBackbone if is_res else _SpotlightConvTokenBackbone
                self.cam_conv_backbones = nn.ModuleList(
                    [
                        bb_cls(
                            in_channels=int(config.image_features[k].shape[0]),
                            token_dim=tok_dim,
                            local_contrast_norm=bool(config.local_contrast_norm),
                            affine_contrast_norm=bool(getattr(config, "affine_contrast_norm", False)),
                        )
                        for k in self.image_keys
                    ]
                )
                self.cam_token_filters = nn.ModuleList(
                    [nn.Sequential(nn.LayerNorm(tok_dim), nn.Linear(tok_dim, sp_ch)) for _ in self.image_keys]
                )
                self.cam_value_filters = (
                    nn.ModuleList(
                        [nn.Sequential(nn.LayerNorm(tok_dim), nn.Linear(tok_dim, val_dim)) for _ in self.image_keys]
                    )
                    if val_dim > 0
                    else None
                )
                self.spatial_pool = SpatialSoftmaxPool2d(
                    temperature=config.spotlight_temperature,
                    include_second_moments=self.include_second_moments,
                )
            else:
                self.dinov2 = None
                self.cam_dino_adapters = None
                self.cam_conv_backbones = None
                self.cam_token_filters = None
                self.cam_value_filters = None
                is_res = config.vision_backbone == "spotlight_resnet"
                tok_dim = 128 if is_res else 96
                bb_cls = _SpotlightResNetTokenBackbone if is_res else _SpotlightConvTokenBackbone
                self.conv_backbone = bb_cls(
                    in_channels=in_ch,
                    token_dim=tok_dim,
                    local_contrast_norm=bool(config.local_contrast_norm),
                    affine_contrast_norm=bool(getattr(config, "affine_contrast_norm", False)),
                )
                self.token_filter = nn.Sequential(nn.LayerNorm(tok_dim), nn.Linear(tok_dim, sp_ch))
                self.value_filter = (
                    nn.Sequential(nn.LayerNorm(tok_dim), nn.Linear(tok_dim, val_dim))
                    if val_dim > 0
                    else None
                )
                self.spatial_pool = SpatialSoftmaxPool2d(
                    temperature=config.spotlight_temperature,
                    include_second_moments=self.include_second_moments,
                )
            pre_dim += cam_feat_dim if self.multi_cam_belief else (len(self.image_keys) * cam_feat_dim)
        else:
            self.dinov2 = None
            self.cam_dino_adapters = None
            self.conv_backbone = None
            self.token_filter = None
            self.value_filter = None
            self.spatial_pool = None
            self.cam_conv_backbones = None
            self.cam_token_filters = None
            self.cam_value_filters = None

        state_in_dim = 0
        if self.has_robot_state and config.robot_state_feature is not None:
            state_in_dim += int(config.robot_state_feature.shape[0])
        if self.has_env_state and config.env_state_feature is not None:
            state_in_dim += int(config.env_state_feature.shape[0])

        if state_in_dim > 0:
            self.state_in_dim = state_in_dim
            base_target = min(64, max(16, state_in_dim * 4))
            mlp_out = base_target - state_in_dim if base_target > state_in_dim else 16
            self.state_embed_dim = state_in_dim + mlp_out
            self.state_mlp: nn.Module | None = nn.Sequential(
                nn.Linear(state_in_dim, self.state_embed_dim),
                nn.SiLU(),
                nn.Linear(self.state_embed_dim, mlp_out),
            )
            if not self.image_keys:
                pre_dim += self.state_embed_dim
        else:
            self.state_in_dim = 0
            self.state_embed_dim = 0
            self.state_mlp = None

        self.pre_dim = pre_dim
        n_aux = max(0, len(self.image_keys) - 1) if self.multi_cam_belief else 0
        raw_comp = int(getattr(config, "stereo_complementary_dims", 0))
        max_comp = min(raw_comp, int(config.latent_dim) // 3, max(0, int(config.latent_dim) - 4))
        self.stereo_comp_dim = max_comp if (n_aux > 0 and max_comp > 0) else 0
        self.primary_latent_dim = int(config.latent_dim) - self.stereo_comp_dim
        self.projector = nn.Linear(pre_dim, self.primary_latent_dim)
        cam_hid = max(64, int(config.hidden_dim) // 2)
        self.cam_heads: nn.ModuleList | None = (
            nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(self.cam_feat_dim, cam_hid),
                        nn.LayerNorm(cam_hid),
                        nn.SiLU(),
                        nn.Linear(cam_hid, self.primary_latent_dim),
                    )
                    for _ in range(n_aux)
                ]
            )
            if n_aux > 0
            else None
        )
        if n_aux > 0:
            self.register_buffer(
                "aux_blackout_ridge_w",
                torch.zeros((n_aux, self.cam_feat_dim + 1, self.primary_latent_dim), dtype=torch.float32),
            )
            self.register_buffer("aux_blackout_active", torch.tensor(False, dtype=torch.bool))
        self._aux_stereo_slots: list[tuple[int, int]] = []
        if bool(getattr(config, "primary_clean_keypoint_filter", False)) and self.multi_cam_belief and len(self.image_keys) >= 1:
            self.register_buffer("prim_cam_proj", torch.eye(self.cam_feat_dim, dtype=torch.float32))
            self.register_buffer("prim_cam_mean", torch.zeros((self.cam_feat_dim,), dtype=torch.float32))
        if n_aux > 0:
            eye_aux = torch.eye(self.cam_feat_dim, dtype=torch.float32).unsqueeze(0).repeat(n_aux, 1, 1)
            self.register_buffer("aux_cam_proj", eye_aux)
            self.register_buffer("aux_cam_mean", torch.zeros((n_aux, self.cam_feat_dim), dtype=torch.float32))
            if self.stereo_comp_dim > 0:
                for c_i in range(n_aux):
                    s0 = (c_i * self.stereo_comp_dim) // n_aux
                    s1 = ((c_i + 1) * self.stereo_comp_dim) // n_aux
                    self._aux_stereo_slots.append((s0, s1))
                self.register_buffer(
                    "aux_stereo_basis",
                    torch.zeros((n_aux, self.cam_feat_dim, self.stereo_comp_dim), dtype=torch.float32),
                )
                self.register_buffer(
                    "aux_stereo_scale",
                    torch.ones((n_aux, self.stereo_comp_dim), dtype=torch.float32),
                )
                self.register_buffer(
                    "aux_stereo_active",
                    torch.ones((n_aux, self.stereo_comp_dim), dtype=torch.bool)
                    if config.vision_backbone == "spotlight_resnet"
                    else torch.zeros((n_aux, self.stereo_comp_dim), dtype=torch.bool),
                )
        self.aux_stereo_heads: nn.ModuleList | None = (
            nn.ModuleList(
                [
                    (
                        nn.Sequential(
                            nn.Linear(self.cam_feat_dim, cam_hid),
                            nn.LayerNorm(cam_hid),
                            nn.SiLU(),
                            nn.Linear(cam_hid, s1 - s0),
                        )
                        if s1 > s0
                        else nn.Identity()
                    )
                    for s0, s1 in self._aux_stereo_slots
                ]
            )
            if (n_aux > 0 and self.stereo_comp_dim > 0 and config.vision_backbone == "spotlight_resnet")
            else None
        )
        self._cached_prim_xy_curr: Tensor | None = None
        self._cached_prim_xy_next: Tensor | None = None
        self._cached_aux_xy_curr: list[Tensor] | None = None
        self._cached_aux_xy_next: list[Tensor] | None = None
        self.last_camera_gates: Tensor | None = None

    def _encode_single_camera_with_gate(self, img: Tensor, cam_idx: int = 0) -> tuple[Tensor, Tensor]:
        proj_dev = self.projector.weight.device
        proj_dt = self.projector.weight.dtype
        if img.ndim == 5:
            img = img[:, -1]
        if int(img.shape[0]) == 0:
            return (
                torch.zeros((0, self.cam_feat_dim), device=proj_dev, dtype=proj_dt),
                torch.zeros((0,), device=proj_dev, dtype=proj_dt),
            )
        img = img.to(device=proj_dev)
        if img.dtype == torch.uint8:
            img_f = img.to(dtype=torch.float32) / 255.0
        else:
            img_f = img.to(dtype=torch.float32)
        finite_img = torch.isfinite(img_f).flatten(1).all(dim=-1)
        img_safe_f32 = torch.nan_to_num(img_f, nan=0.0, posinf=0.0, neginf=0.0)

        if self.dinov2 is not None:
            # DINOv2ControlAdapter expects [0, 1] float RGB and applies ImageNet mean/std internally
            x01_f32 = torch.clamp(img_safe_f32, 0.0, 1.0)
            dino_dt = next(self.dinov2.parameters()).dtype
            toks = self.dinov2.extract_tokens(x01_f32.to(dtype=dino_dt))
            ad_mod = self.cam_dino_adapters[cam_idx] if self.cam_dino_adapters is not None else self.dinov2.adapter
            ad_dt = next(ad_mod.parameters()).dtype
            feat_raw, attn_d, _ = ad_mod.encode_pre_projector_with_attention(toks.to(dtype=ad_dt))
            feat = feat_raw.to(dtype=proj_dt)
            if self.cam_dino_adapters is not None:
                gate = compute_spatial_softmax_precision(attn_d, raw_image=x01_f32)
            else:
                gate = compute_camera_image_gate(x01_f32)
            gate = torch.where(finite_img, gate, torch.zeros_like(gate)).to(dtype=proj_dt)
            feat = torch.where((gate > 0.0).unsqueeze(-1), feat, torch.zeros_like(feat))
            return feat, gate

        assert self.spatial_pool is not None
        if self.multi_cam_stems:
            assert self.cam_conv_backbones is not None and self.cam_token_filters is not None
            c_backbone = self.cam_conv_backbones[cam_idx]
            c_tok_filter = self.cam_token_filters[cam_idx]
            c_val_filter = self.cam_value_filters[cam_idx] if self.cam_value_filters is not None else None
        else:
            assert self.conv_backbone is not None and self.token_filter is not None
            c_backbone = self.conv_backbone
            c_tok_filter = self.token_filter
            c_val_filter = self.value_filter

        bb_dt = next(c_backbone.parameters()).dtype
        img_in = (
            torch.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0).to(dtype=bb_dt)
            if (img.dtype == torch.float64 and bb_dt == torch.float64)
            else img_safe_f32.to(dtype=bb_dt)
        )
        if isinstance(c_backbone, _SpotlightResNetTokenBackbone):
            toks, grid_4x4 = c_backbone.forward_with_grid(img_in)
        else:
            toks = c_backbone(img_in)  # [B, 1024, tok_dim]
            grid_4x4 = None
        kp_maps = c_tok_filter(toks)
        pooled, attn = self.spatial_pool.forward_with_attention(kp_maps, grid_hw=c_backbone.grid_hw)
        gate = compute_spatial_softmax_precision(attn, raw_image=img_f)
        gate = torch.where(finite_img, gate, torch.zeros_like(gate)).to(dtype=proj_dt)

        if c_val_filter is not None:
            vals = c_val_filter(toks).to(dtype=proj_dt)
            att_vals = torch.einsum("bkn,bnv->bkv", attn.to(dtype=proj_dt), vals).reshape(
                toks.shape[0], self.config.spatial_channels * self.config.attended_value_dim
            )
            feat = torch.cat([pooled.to(dtype=proj_dt), att_vals], dim=-1)
        elif self.include_second_moments:
            # Pure 2D spatial keypoint centroids + centered second-order orientation moments [B, 5*K] (Theorem 21.2)
            sp_c = int(self.config.spatial_channels)
            feat = torch.cat([pooled[:, : 2 * sp_c], pooled[:, 3 * sp_c : 6 * sp_c]], dim=-1).to(dtype=proj_dt)
        else:
            # Pure 2D spatial keypoint centroids [B, 2*K] (invariant to illumination & vignette intensity shifts)
            feat = pooled[:, : 2 * self.config.spatial_channels].to(dtype=proj_dt)
        if grid_4x4 is not None:
            feat = torch.cat([feat, grid_4x4.to(dtype=proj_dt)], dim=-1)
        if self.config.use_belief_filter:
            feat = torch.where((gate > 0.0).unsqueeze(-1), feat, torch.zeros_like(feat))
        return feat, gate

    def _encode_single_camera(self, img: Tensor, cam_idx: int = 0) -> Tensor:
        feat, _ = self._encode_single_camera_with_gate(img, cam_idx=cam_idx)
        return feat

    def encode_state_context(
        self,
        batch: dict[str, Tensor],
        *,
        key_prefix: str = "",
        time_index: int | None = None,
    ) -> Tensor | None:
        st_dev = self.state_mlp[0].weight.device if self.state_mlp is not None else self.projector.weight.device
        st_dt = self.state_mlp[0].weight.dtype if self.state_mlp is not None else self.projector.weight.dtype
        state_parts: list[Tensor] = []
        if self.has_robot_state:
            sk = f"{key_prefix}{OBS_STATE}" if f"{key_prefix}{OBS_STATE}" in batch else OBS_STATE
            st = batch[sk].to(device=st_dev, dtype=st_dt)
            if time_index is not None and st.ndim == 3:
                st = st[:, time_index]
            elif st.ndim == 3:
                st = st[:, -1]
            state_parts.append(st)
        if self.has_env_state:
            ek = f"{key_prefix}{OBS_ENV_STATE}" if f"{key_prefix}{OBS_ENV_STATE}" in batch else OBS_ENV_STATE
            est = batch[ek].to(device=st_dev, dtype=st_dt)
            if time_index is not None and est.ndim == 3:
                est = est[:, time_index]
            elif est.ndim == 3:
                est = est[:, -1]
            state_parts.append(est)
        if state_parts:
            raw_st = torch.cat(state_parts, dim=-1)
            if self.state_mlp is not None:
                return torch.cat([raw_st, self.state_mlp(raw_st)], dim=-1)
            return raw_st
        return None

    def encode_with_cameras(
        self,
        batch: dict[str, Tensor],
        *,
        key_prefix: str = "",
        time_index: int | None = None,
    ) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None]:
        """Return `(z, h_pre, cam_latents [B, C, D] | None, cam_gates [B, C] | None)`."""
        parts: list[Tensor] = []
        gates: list[Tensor] = []
        if self.dinov2 is not None and len(self.image_keys) > 1:
            cam_tensors: list[Tensor] = []
            for cam_key in self.image_keys:
                k_use = f"{key_prefix}{cam_key}" if f"{key_prefix}{cam_key}" in batch else cam_key
                cam_t = batch[k_use]
                if time_index is not None and cam_t.ndim == 5:
                    cam_t = cam_t[:, time_index]
                elif cam_t.ndim == 5:
                    cam_t = cam_t[:, -1]
                cam_tensors.append(cam_t)
            same_shape = all(ct.shape == cam_tensors[0].shape for ct in cam_tensors)
            bsz_c = int(cam_tensors[0].shape[0])
            if same_shape and bsz_c > 0:
                proj_dev = self.projector.weight.device
                proj_dt = self.projector.weight.dtype
                dino_dt = next(self.dinov2.parameters()).dtype
                fin_list: list[Tensor] = []
                x01_list: list[Tensor] = []
                for ct in cam_tensors:
                    ct_dev = ct.to(device=proj_dev)
                    cf = ct_dev.to(dtype=torch.float32) / 255.0 if ct_dev.dtype == torch.uint8 else ct_dev.to(dtype=torch.float32)
                    fin_list.append(torch.isfinite(cf).flatten(1).all(dim=-1))
                    x01_list.append(torch.clamp(torch.nan_to_num(cf, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0))
                toks_cat = self.dinov2.extract_tokens(torch.cat(x01_list, dim=0).to(dtype=dino_dt))
                toks_split = toks_cat.split([bsz_c] * len(self.image_keys), dim=0)
                for c_idx in range(len(self.image_keys)):
                    ad_mod = self.cam_dino_adapters[c_idx] if self.cam_dino_adapters is not None else self.dinov2.adapter
                    ad_dt = next(ad_mod.parameters()).dtype
                    f_raw, attn_d, _ = ad_mod.encode_pre_projector_with_attention(toks_split[c_idx].to(dtype=ad_dt))
                    feat_c = f_raw.to(dtype=proj_dt)
                    if self.cam_dino_adapters is not None:
                        gate_c = compute_spatial_softmax_precision(attn_d, raw_image=x01_list[c_idx])
                    else:
                        gate_c = compute_camera_image_gate(x01_list[c_idx])
                    gate_c = torch.where(fin_list[c_idx], gate_c, torch.zeros_like(gate_c)).to(dtype=proj_dt)
                    feat_c = torch.where((gate_c > 0.0).unsqueeze(-1), feat_c, torch.zeros_like(feat_c))
                    parts.append(feat_c)
                    gates.append(gate_c)
            else:
                for c_idx, ct in enumerate(cam_tensors):
                    feat_c, gate_c = self._encode_single_camera_with_gate(ct, cam_idx=c_idx)
                    parts.append(feat_c)
                    gates.append(gate_c)
        else:
            for c_idx, cam_key in enumerate(self.image_keys):
                k_use = f"{key_prefix}{cam_key}" if f"{key_prefix}{cam_key}" in batch else cam_key
                cam_t = batch[k_use]
                if time_index is not None and cam_t.ndim == 5:
                    cam_t = cam_t[:, time_index]
                feat_c, gate_c = self._encode_single_camera_with_gate(cam_t, cam_idx=c_idx)
                parts.append(feat_c)
                gates.append(gate_c)

        if not parts:
            st_ctx = self.encode_state_context(batch, key_prefix=key_prefix, time_index=time_index)
            assert st_ctx is not None
            h_pre = st_ctx
            z = self.projector(h_pre)
            return z, h_pre, None, None

        h_pre_raw = parts[0] if self.multi_cam_belief else torch.cat(parts, dim=-1)
        if self.multi_cam_belief and (len(parts) > 1 or hasattr(self, "prim_cam_proj")):
            xy_d = min(self.cam_feat_dim, 2 * int(self.config.spatial_channels))
            prim_xy = parts[0][:, :xy_d].detach()
            aux_xy = [p[:, :xy_d].detach() for p in parts[1:]]
            if key_prefix == "next." or time_index == 1:
                self._cached_prim_xy_next = prim_xy
                self._cached_aux_xy_next = aux_xy
            elif key_prefix == "" and time_index in (None, 0):
                self._cached_prim_xy_curr = prim_xy
                self._cached_aux_xy_curr = aux_xy
        if self.multi_cam_belief and hasattr(self, "prim_cam_proj"):
            mu_p = self.prim_cam_mean.to(device=h_pre_raw.device, dtype=h_pre_raw.dtype).clone()
            pr_p = self.prim_cam_proj.to(device=h_pre_raw.device, dtype=h_pre_raw.dtype).clone()
            h_pre = (h_pre_raw - mu_p) @ pr_p + mu_p
            if self.config.use_belief_filter:
                h_pre = torch.where((gates[0] > 0.0).unsqueeze(-1), h_pre, torch.zeros_like(h_pre))
        else:
            h_pre = h_pre_raw
        z_prim = self.projector(h_pre)
        if not self.config.use_belief_filter:
            return z_prim, h_pre, None, None

        cam_gates = torch.stack(gates, dim=1)  # [B, C]
        if self.cam_heads is not None and self.multi_cam_belief:
            aux_zs: list[Tensor] = []
            z_comp_sum = (
                torch.zeros((z_prim.shape[0], self.stereo_comp_dim), device=z_prim.device, dtype=z_prim.dtype)
                if self.stereo_comp_dim > 0
                else None
            )
            for c_i in range(len(parts) - 1):
                p_aux = parts[c_i + 1]
                mu_c = self.aux_cam_mean[c_i].to(device=p_aux.device, dtype=p_aux.dtype).clone()
                pr_c = self.aux_cam_proj[c_i].to(device=p_aux.device, dtype=p_aux.dtype).clone()
                p_clean = (p_aux - mu_c) @ pr_c + mu_c
                g_mask = (gates[c_i + 1] > 0.0).unsqueeze(-1)
                p_clean = torch.where(g_mask, p_clean, torch.zeros_like(p_clean))
                z_aux_prim = self.cam_heads[c_i](p_clean)
                if self.stereo_comp_dim > 0 and z_comp_sum is not None:
                    if self.aux_stereo_heads is not None and c_i < len(self.aux_stereo_heads):
                        s0, s1 = self._aux_stereo_slots[c_i]
                        z_c_comp = torch.zeros(
                            (z_prim.shape[0], self.stereo_comp_dim), device=z_prim.device, dtype=z_prim.dtype
                        )
                        if s1 > s0:
                            raw_sc = self.aux_stereo_heads[c_i](p_clean)
                            z_c_comp[:, s0:s1] = torch.where(
                                g_mask, raw_sc[:, : s1 - s0], torch.zeros_like(raw_sc[:, : s1 - s0])
                            )
                    else:
                        b_st = self.aux_stereo_basis[c_i].to(device=p_aux.device, dtype=p_aux.dtype).clone()
                        s_st = self.aux_stereo_scale[c_i].to(device=p_aux.device, dtype=p_aux.dtype).clamp_min(1.0e-3).clone()
                        act_st = self.aux_stereo_active[c_i].to(device=p_aux.device).to(dtype=p_aux.dtype).unsqueeze(0)
                        p_cent = torch.where(g_mask, p_clean - mu_c, torch.zeros_like(p_clean))
                        z_c_comp = ((p_cent @ b_st) / s_st) * act_st
                    z_comp_sum = z_comp_sum + z_c_comp
                    aux_zs.append(torch.cat([z_aux_prim, z_c_comp], dim=-1))
                else:
                    aux_zs.append(z_aux_prim)
            if self.stereo_comp_dim > 0 and z_comp_sum is not None:
                cam0_z = torch.cat(
                    [z_prim, torch.zeros((z_prim.shape[0], self.stereo_comp_dim), device=z_prim.device, dtype=z_prim.dtype)],
                    dim=-1,
                )
                z = torch.cat([z_prim, z_comp_sum], dim=-1)
                cam_latents = torch.stack([cam0_z, *aux_zs], dim=1)  # [B, C, D]
            else:
                z = z_prim
                cam_latents = torch.stack([z_prim, *aux_zs], dim=1)  # [B, C, D]
        else:
            # Single-camera case: unified projector maps h_pre -> z [B, D]
            z = z_prim
            cam_latents = z_prim.unsqueeze(1).expand(-1, len(parts), -1)
        self.last_camera_gates = cam_gates.detach() if cam_gates is not None else None
        self.last_aux_ridge_prim: list[Tensor] | None = None
        if (
            self.cam_heads is not None
            and self.multi_cam_belief
            and hasattr(self, "aux_blackout_active")
            and bool(self.aux_blackout_active.item())
        ):
            ridge_list: list[Tensor] = []
            for c_i in range(len(parts) - 1):
                p_aux = parts[c_i + 1]
                mu_c = self.aux_cam_mean[c_i].to(device=p_aux.device, dtype=p_aux.dtype)
                pr_c = self.aux_cam_proj[c_i].to(device=p_aux.device, dtype=p_aux.dtype)
                p_cl = (p_aux - mu_c) @ pr_c + mu_c
                ones_c = torch.ones((p_cl.shape[0], 1), device=p_cl.device, dtype=p_cl.dtype)
                w_r = self.aux_blackout_ridge_w[c_i].to(device=p_cl.device, dtype=p_cl.dtype)
                z_r = torch.cat([p_cl, ones_c], dim=-1) @ w_r
                z_r = torch.where((gates[c_i + 1] > 0.0).unsqueeze(-1), z_r, torch.zeros_like(z_r))
                ridge_list.append(z_r)
            self.last_aux_ridge_prim = ridge_list
        return z, h_pre, cam_latents, cam_gates

    def forward(
        self,
        batch: dict[str, Tensor],
        *,
        key_prefix: str = "",
        time_index: int | None = None,
    ) -> tuple[Tensor, Tensor]:
        z, h_pre, _, _ = self.encode_with_cameras(batch, key_prefix=key_prefix, time_index=time_index)
        return z, h_pre


class _ContactPhaseActionChunkHead(nn.Module):
    """2-Phase Contact-Switch Action-Chunk Generator operating strictly on `z @ P_world`.

    Synthesizes separate approach/flank (`flank_head`) and contact-push (`push_head`) action
    chunks `[B, chunk_size, action_dim]` gated per-step by a learned closed-loop contact-phase
    gate `g_k in (0, 1)`.
    """

    def __init__(self, latent_dim: int, chunk_size: int, action_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.chunk_size = int(chunk_size)
        self.action_dim = int(action_dim)
        self.trunk = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        out_dim = self.chunk_size * self.action_dim
        self.flank_head = nn.Linear(hidden_dim, out_dim)
        self.push_head = nn.Linear(hidden_dim, out_dim)
        self.gate_head = nn.Linear(hidden_dim, self.chunk_size)

    def forward(self, z_world_proj: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        bsz = z_world_proj.shape[0]
        h = self.trunk(z_world_proj)
        a_flank = self.flank_head(h).view(bsz, self.chunk_size, self.action_dim)
        a_push = self.push_head(h).view(bsz, self.chunk_size, self.action_dim)
        gate = torch.sigmoid(self.gate_head(h)).unsqueeze(-1)  # [B, K, 1]
        a_blend = (1.0 - gate) * a_flank + gate * a_push
        return a_blend, a_flank, a_push, gate


class _CrossAttnChunkDecoderLayer(nn.Module):
    """Pre-norm Transformer Action-Chunk Decoder block (Self-Attn over `K` queries + Cross-Attn over `U_world` tokens)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.norm_sa = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_ca = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, q: Tensor, mem: Tensor) -> Tensor:
        q_n = self.norm_sa(q)
        sa_out, _ = self.self_attn(q_n, q_n, q_n, need_weights=False)
        q = q + sa_out
        q_c = self.norm_ca(q)
        ca_out, _ = self.cross_attn(q_c, mem, mem, need_weights=False)
        q = q + ca_out
        q = q + self.ffn(self.norm_ff(q))
        return q


class _CrossAttentionActionChunkHead(nn.Module):
    """Per-Step Query Cross-Attention Action-Chunk Decoder (`v0.9.0`, Lean Theorem 21 Part 3a).

    Decodes `K = chunk_size` future joint/end-effector commands via `K` learned temporal queries
    cross-attending over structured `U_world`-projected stereo/belief memory tokens, pairing `ACT`-grade
    multi-phase kinematic trajectory smoothness (`<4.5 deg` clean studio accuracy) with Gramian clutter
    quenching and precision-gated camera-blackout immunity.
    """

    def __init__(
        self,
        cond_dim: int,
        chunk_size: int,
        action_dim: int,
        hidden_dim: int,
        dropout: float,
        n_heads: int = 4,
        n_layers: int = 2,
        n_mem_tokens: int = 6,
    ) -> None:
        super().__init__()
        self.chunk_size = int(chunk_size)
        self.action_dim = int(action_dim)
        heads = max(1, int(n_heads))
        d_model = max(heads * 8, ((int(hidden_dim) + heads - 1) // heads) * heads)
        self.d_model = d_model
        self.n_mem_tokens = max(2, int(n_mem_tokens))

        self.mem_proj = nn.Sequential(
            nn.Linear(int(cond_dim), d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, self.n_mem_tokens * d_model),
        )
        self.mem_pos = nn.Parameter(torch.randn(1, self.n_mem_tokens, d_model) * 0.02)
        self.mem_norm = nn.LayerNorm(d_model)

        # Sinusoidal + learned temporal query embeddings for steps k = 0 .. chunk_size - 1
        pos = torch.arange(self.chunk_size, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(1000.0) / float(d_model)))
        pe = torch.zeros((1, self.chunk_size, d_model), dtype=torch.float32)
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div[: pe[0, :, 1::2].shape[1]])
        self.register_buffer("sin_query_pe", pe, persistent=False)
        self.query_embed = nn.Parameter(torch.randn(1, self.chunk_size, d_model) * 0.02)

        self.layers = nn.ModuleList(
            [_CrossAttnChunkDecoderLayer(d_model, heads, float(dropout)) for _ in range(max(1, int(n_layers)))]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.action_out = nn.Linear(d_model, self.action_dim)

    def forward(self, z_world_proj: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        bsz = int(z_world_proj.shape[0])
        out_dt = z_world_proj.dtype if z_world_proj.dtype.is_floating_point else torch.float32
        if bsz == 0:
            empty = torch.zeros((0, self.chunk_size, self.action_dim), device=z_world_proj.device, dtype=out_dt)
            empty_g = torch.zeros((0, self.chunk_size, 1), device=z_world_proj.device, dtype=out_dt)
            return empty, empty, empty, empty_g
        w_dt = self.action_out.weight.dtype
        z_in = z_world_proj.to(dtype=w_dt)
        mem = self.mem_proj(z_in).view(bsz, self.n_mem_tokens, self.d_model)
        mem = self.mem_norm(mem + self.mem_pos.to(dtype=w_dt))
        q_base = self.query_embed.to(dtype=w_dt) + self.sin_query_pe.to(device=z_in.device, dtype=w_dt)
        q = q_base.expand(bsz, -1, -1)
        for layer in self.layers:
            q = layer(q, mem)
        pred = self.action_out(self.final_norm(q)).to(dtype=out_dt)
        gate = torch.full((bsz, self.chunk_size, 1), 0.5, device=z_world_proj.device, dtype=out_dt)
        return pred, pred, pred, gate


class _SubspaceFlowActionChunkHead(nn.Module):
    """`U_world`-Conditioned Flow-Matching Action-Chunk Generator (`v0.2.0`, Lean Theorem 9).

    Eliminates left/right flank averaging in deterministic L1 action chunking by learning an
    `x_1`-endpoint conditional flow denoiser `f_theta(a_tau, tau, cond)` strictly conditioned on
    `[z @ P_world, state_ctx]` (`0.9%` domain-shift nuisance). At inference, integrates `K`
    persisted antipodal branches via 2nd-order Heun ODE steps and selects the minimum
    fixed-point velocity residual mode (`argmin_k ||f_theta(x_1^{(k)}, 0.985, cond) - x_1^{(k)}||^2`),
    guaranteeing deterministic checkpoint reproducibility and sharp multimodal branch commitment.
    """

    def __init__(
        self,
        cond_dim: int,
        chunk_size: int,
        action_dim: int,
        hidden_dim: int,
        dropout: float,
        max_branches: int = 8,
    ) -> None:
        super().__init__()
        self.chunk_size = int(chunk_size)
        self.action_dim = int(action_dim)
        self.flat_dim = self.chunk_size * self.action_dim
        self.max_branches = max(2, int(max_branches))

        self.cond_net = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        # 16D sinusoidal Fourier time features (8 frequencies sin/cos) + noisy chunk a_tau
        self.time_mlp = nn.Sequential(
            nn.Linear(16, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.in_proj = nn.Linear(self.flat_dim, hidden_dim)
        self.block1 = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.block2 = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.out_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.flat_dim),
        )

        # Persisted antipodal orthonormal seed directions [+e_0, -e_0, +e_1, -e_1, ...] for reproducible modes
        half_b = (self.max_branches + 1) // 2
        g_seed = torch.Generator().manual_seed(202602)
        raw_s = torch.randn((self.flat_dim, max(half_b, 1)), generator=g_seed)
        if self.flat_dim >= half_b:
            q_s, _ = torch.linalg.qr(raw_s)
            pos_seeds = q_s.T[:half_b] * math.sqrt(float(self.flat_dim))
        else:
            pos_seeds = F.normalize(raw_s.T, dim=-1) * math.sqrt(float(self.flat_dim))
        antipodal = torch.stack([pos_seeds, -pos_seeds], dim=1).reshape(-1, self.flat_dim)[: self.max_branches]
        self.register_buffer("branch_seeds", antipodal.to(dtype=torch.float32))
        freqs = (2.0 ** torch.arange(8, dtype=torch.float32)) * math.pi
        self.register_buffer("time_freqs", freqs)

    def _denoise_x1(self, a_tau: Tensor, tau: Tensor, cond_emb: Tensor) -> Tensor:
        ang = tau * self.time_freqs.to(device=a_tau.device, dtype=a_tau.dtype).unsqueeze(0)
        t_feat = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        h = self.in_proj(a_tau) + cond_emb + self.time_mlp(t_feat)
        h = h + self.block1(h)
        h = h + self.block2(h)
        return self.out_head(h)

    def flow_matching_loss(
        self,
        cond: Tensor,
        target_chunk: Tensor,
        valid_mask: Tensor | None = None,
        *,
        num_mc_samples: int = 4,
    ) -> Tensor:
        """Compute quadratic late-bridge-weighted `x_1` conditional flow-matching loss (`num_mc_samples` draws/row)."""
        bsz = cond.shape[0]
        k_mc = max(1, int(num_mc_samples))
        cond_emb = self.cond_net(cond)
        if k_mc > 1:
            cond_emb = cond_emb.repeat(k_mc, 1)
            target_rep = target_chunk.repeat(k_mc, 1, 1)
            mask_rep = valid_mask.repeat(k_mc, 1, 1) if valid_mask is not None else None
        else:
            target_rep = target_chunk
            mask_rep = valid_mask

        n_tot = target_rep.shape[0]
        x1 = target_rep.reshape(n_tot, self.flat_dim)
        x0 = torch.randn_like(x1)
        tau = torch.rand((n_tot, 1), device=x1.device, dtype=x1.dtype) * 0.98 + 0.01
        x_tau = (1.0 - tau) * x0 + tau * x1

        x1_hat = self._denoise_x1(x_tau, tau, cond_emb).view(n_tot, self.chunk_size, self.action_dim)

        # Late-bridge quadratic weight sharpens endpoint bifurcation resolution near tau -> 1
        w_tau = (0.5 + 1.5 * (tau * tau)).view(n_tot, 1, 1)
        sq_err = w_tau * (x1_hat - target_rep).square()
        if mask_rep is not None:
            denom = (mask_rep.sum() * sq_err.shape[-1]).clamp_min(1.0)
            return (sq_err * mask_rep).sum() / denom
        return sq_err.mean()

    @torch.no_grad()
    def sample_branches_and_best(
        self,
        cond: Tensor,
        *,
        num_steps: int = 10,
        num_branches: int = 4,
        noise_scale: float = 0.45,
    ) -> tuple[Tensor, Tensor]:
        """Integrate `K` antipodal Heun ODE branches and select the stationary mode `[B, chunk_size, action_dim]`."""
        bsz = cond.shape[0]
        k_use = max(1, min(int(num_branches), int(self.branch_seeds.shape[0])))
        cond_emb = self.cond_net(cond)  # [B, H]
        cond_rep = cond_emb.unsqueeze(1).expand(bsz, k_use, -1).reshape(bsz * k_use, -1)

        if k_use == 1 and noise_scale <= 0.0:
            x = torch.zeros((bsz, self.flat_dim), device=cond.device, dtype=cond.dtype)
        else:
            seeds = self.branch_seeds[:k_use].to(device=cond.device, dtype=cond.dtype) * float(noise_scale)
            x = seeds.unsqueeze(0).expand(bsz, k_use, self.flat_dim).reshape(bsz * k_use, self.flat_dim).clone()

        n_st = max(1, int(num_steps))
        dt = 1.0 / float(n_st)
        for s_i in range(n_st):
            t0_val = max(0.01, min(0.98, s_i * dt))
            t1_val = max(0.02, min(0.99, (s_i + 1) * dt))
            t0 = torch.full((x.shape[0], 1), t0_val, device=cond.device, dtype=cond.dtype)
            x1_p = self._denoise_x1(x, t0, cond_rep)
            v0 = (x1_p - x) / max(1.0 - t0_val, 0.04)
            x_euler = x + dt * v0
            if s_i + 1 < n_st:
                t1 = torch.full((x.shape[0], 1), t1_val, device=cond.device, dtype=cond.dtype)
                x1_c = self._denoise_x1(x_euler, t1, cond_rep)
                v1 = (x1_c - x_euler) / max(1.0 - t1_val, 0.04)
                x = x + 0.5 * dt * (v0 + v1)
            else:
                x = x1_p

        # Final endpoint polish & fixed-point mode stationarity scoring (rejects unstable midpoint saddles!)
        t_end = torch.full((x.shape[0], 1), 0.985, device=cond.device, dtype=cond.dtype)
        x_polished = self._denoise_x1(x, t_end, cond_rep)
        stationarity_err = (x_polished - x).square().mean(dim=-1).view(bsz, k_use)
        all_branches = x_polished.view(bsz, k_use, self.chunk_size, self.action_dim)
        # Sort branches per batch item by ascending stationarity error so branch 0 is best_chunk
        # and all k_use distinct antipodal branches remain preserved without duplication!
        sort_ix = torch.argsort(stationarity_err, dim=-1, descending=False)
        gather_br = sort_ix.unsqueeze(-1).unsqueeze(-1).expand(bsz, k_use, self.chunk_size, self.action_dim)
        ordered_branches = torch.gather(all_branches, dim=1, index=gather_br)
        best_chunk = ordered_branches[:, 0]
        return best_chunk, ordered_branches

    @torch.no_grad()
    def sample_unsorted_branches(
        self,
        cond: Tensor,
        *,
        num_steps: int = 3,
        num_branches: int = 2,
        noise_scale: float = 0.45,
        init_anchors: Tensor | None = None,
    ) -> Tensor:
        """Integrate `K` antipodal Heun ODE branches preserving fixed `[+e_0, -e_0, ...]` anchor index order."""
        bsz = cond.shape[0]
        max_k = int(init_anchors.shape[0]) if init_anchors is not None else int(self.branch_seeds.shape[0])
        k_use = max(1, min(int(num_branches), max_k))
        cond_emb = self.cond_net(cond)
        cond_rep = cond_emb.unsqueeze(1).expand(bsz, k_use, -1).reshape(bsz * k_use, -1)
        if init_anchors is not None:
            raw_seeds = init_anchors[:k_use].reshape(k_use, self.flat_dim).to(device=cond.device, dtype=cond.dtype)
        else:
            raw_seeds = self.branch_seeds[:k_use].to(device=cond.device, dtype=cond.dtype)
        seeds = raw_seeds * float(noise_scale)
        x = seeds.unsqueeze(0).expand(bsz, k_use, self.flat_dim).reshape(bsz * k_use, self.flat_dim).clone()

        n_st = max(1, int(num_steps))
        dt = 1.0 / float(n_st)
        for s_i in range(n_st):
            t0_val = max(0.01, min(0.98, s_i * dt))
            t1_val = max(0.02, min(0.99, (s_i + 1) * dt))
            t0 = torch.full((x.shape[0], 1), t0_val, device=cond.device, dtype=cond.dtype)
            x1_p = self._denoise_x1(x, t0, cond_rep)
            v0 = (x1_p - x) / max(1.0 - t0_val, 0.04)
            x_euler = x + dt * v0
            if s_i + 1 < n_st:
                t1 = torch.full((x.shape[0], 1), t1_val, device=cond.device, dtype=cond.dtype)
                x1_c = self._denoise_x1(x_euler, t1, cond_rep)
                v1 = (x1_c - x_euler) / max(1.0 - t1_val, 0.04)
                x = x + 0.5 * dt * (v0 + v1)
            else:
                x = x1_p
        t_end = torch.full((x.shape[0], 1), 0.985, device=cond.device, dtype=cond.dtype)
        x_polished = self._denoise_x1(x, t_end, cond_rep)
        return x_polished.view(bsz, k_use, self.chunk_size, self.action_dim)


class JEPAGramRegPolicy(PreTrainedPolicy):
    """Official LeRobot PreTrainedPolicy plugin backed by Contact-Transitive & Controllability GramReg."""

    config_class: ClassVar[type[JEPAGramRegConfig]] = JEPAGramRegConfig
    name: ClassVar[str] = "jepa_gramreg"
    _action_queue_attrs: ClassVar[tuple[str, ...]] = ("_queues", "_action_queue", "_te_chunk_history")

    def __init__(self, config: JEPAGramRegConfig, **kwargs: Any) -> None:
        super().__init__(config)
        config.validate_features()
        self.config: JEPAGramRegConfig = config

        assert config.action_feature is not None
        self.action_dim = int(config.action_feature.shape[0])
        self.latent_dim = int(config.latent_dim)

        self.encoder = _SpotlightMultimodalEncoder(config)
        self.predictor = GatedResidualPredictor(
            self.latent_dim,
            self.action_dim,
            hidden_dim=config.hidden_dim,
        )
        self.idm_head = nn.Sequential(
            nn.Linear(2 * self.latent_dim, config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, self.action_dim),
        )
        self.use_visual_belief = bool(config.use_belief_filter and len(self.encoder.image_keys) > 0)
        init_obs_mask: Tensor | None = None
        if self.use_visual_belief and (bool(config.belief_anisotropic_precision) or self.encoder.stereo_comp_dim > 0):
            n_c = len(self.encoder.image_keys)
            init_obs_mask = torch.ones((n_c, self.latent_dim), dtype=torch.float32)
            if self.encoder.stereo_comp_dim > 0:
                init_obs_mask[:, self.encoder.primary_latent_dim :] = 0.0
        self.belief_filter: KalmanWorldBeliefFilter | None = (
            KalmanWorldBeliefFilter(
                latent_dim=self.latent_dim,
                num_cameras=len(self.encoder.image_keys),
                init_prior_precision=config.belief_init_prior_precision,
                init_camera_precision=config.belief_init_camera_precision,
                velocity_ema_beta=config.belief_velocity_ema_beta,
                learnable_precisions=True,
                anisotropic_precision=bool(config.belief_anisotropic_precision),
                camera_obs_mask=init_obs_mask,
            )
            if self.use_visual_belief
            else None
        )
        self.num_tasks = max(1, int(getattr(config, "num_tasks", 1)))
        task_emb_dim = int(getattr(config, "task_embedding_dim", 16)) if self.num_tasks > 1 else 0
        self.task_embedding: nn.Embedding | None = (
            nn.Embedding(self.num_tasks, task_emb_dim) if task_emb_dim > 0 else None
        )
        self._active_task_index: int = 0
        self._cached_tr_task_ids: Tensor | None = None

        vel_dim = self.latent_dim if (self.use_visual_belief and config.belief_include_velocity) else 0
        base_z_dim = self.latent_dim + vel_dim
        self.task_z_gate: nn.Linear | None = (
            nn.Linear(task_emb_dim, base_z_dim) if task_emb_dim > 0 else None
        )
        if self.task_z_gate is not None:
            nn.init.zeros_(self.task_z_gate.weight)
            nn.init.zeros_(self.task_z_gate.bias)
        goal_cond_dim = (2 * self.latent_dim) if bool(getattr(config, "goal_conditioned_policy", False)) else 0
        chunk_cond_dim = (
            base_z_dim
            + goal_cond_dim
            + (self.encoder.state_embed_dim if self.encoder.image_keys else 0)
            + task_emb_dim
        )
        if config.chunk_head_type == "flow_matching":
            self.flow_chunk_head: _SubspaceFlowActionChunkHead | None = _SubspaceFlowActionChunkHead(
                cond_dim=chunk_cond_dim,
                chunk_size=config.chunk_size,
                action_dim=self.action_dim,
                hidden_dim=config.hidden_dim,
                dropout=config.dropout,
                max_branches=max(config.flow_max_branches, config.flow_num_branches),
            )
            self.chunk_head: _ContactPhaseActionChunkHead | _CrossAttentionActionChunkHead | None = None
        elif config.chunk_head_type == "cross_attention":
            self.flow_chunk_head = None
            self.chunk_head = _CrossAttentionActionChunkHead(
                cond_dim=chunk_cond_dim,
                chunk_size=config.chunk_size,
                action_dim=self.action_dim,
                hidden_dim=config.hidden_dim,
                dropout=config.dropout,
                n_heads=int(getattr(config, "cross_attn_heads", 4)),
                n_layers=int(getattr(config, "cross_attn_layers", 2)),
            )
        else:
            self.flow_chunk_head = None
            self.chunk_head = _ContactPhaseActionChunkHead(
                latent_dim=chunk_cond_dim,
                chunk_size=config.chunk_size,
                action_dim=self.action_dim,
                hidden_dim=config.hidden_dim,
                dropout=config.dropout,
            )
        self.reflow_distiller: PRAGReflowActionDistiller | None = (
            PRAGReflowActionDistiller(
                cond_dim=chunk_cond_dim,
                chunk_size=config.chunk_size,
                action_dim=self.action_dim,
                hidden_dim=config.hidden_dim,
                dropout=config.dropout,
                max_antipodal_pairs=max(2, (max(config.flow_max_branches, config.flow_num_branches) + 1) // 2),
            )
            if bool(getattr(config, "enable_prag_reflow_distill", False))
            else None
        )

        use_mt_gramreg = (config.gramreg_mode == "multitask_sim2wild") or (
            config.gramreg_mode == "auto" and self.num_tasks > 1
        )
        if use_mt_gramreg:
            self.gramreg: (
                MultiTaskSharedActuatorGramReg
                | ContactTransitiveGramReg
                | KalmanMinimalGramReg
                | SupplyCoupledBalancedGramReg
            ) = MultiTaskSharedActuatorGramReg(
                horizon=config.gramreg_horizon,
                temper_alpha=config.temper_alpha,
                nullspace_weight=config.nullspace_weight,
                ctrl_threshold_rel=config.ctrl_threshold_rel,
                obs_mp_safety=config.obs_mp_safety,
                fisher_wachter_safety=config.fisher_wachter_safety,
                impulse_cca_safety=config.impulse_cca_safety,
                min_contact_event_fraction=config.min_contact_event_fraction,
                min_var_per_ctrl_dim=config.min_var_per_ctrl_dim,
                supply_weight=0.0,
                window_size=config.ctc_window_size,
            )
        elif config.gramreg_mode in ("auto", "contact_transitive"):
            self.gramreg = (
                ContactTransitiveGramReg(
                    horizon=config.gramreg_horizon,
                    temper_alpha=config.temper_alpha,
                    nullspace_weight=config.nullspace_weight,
                    ctrl_threshold_rel=config.ctrl_threshold_rel,
                    obs_mp_safety=config.obs_mp_safety,
                    fisher_wachter_safety=config.fisher_wachter_safety,
                    impulse_cca_safety=config.impulse_cca_safety,
                    min_contact_event_fraction=config.min_contact_event_fraction,
                    min_var_per_ctrl_dim=config.min_var_per_ctrl_dim,
                    supply_weight=0.0,
                    window_size=config.ctc_window_size,
                )
            )
        elif config.gramreg_mode == "kalman_minimal":
            self.gramreg = KalmanMinimalGramReg(
                horizon=config.gramreg_horizon,
                temper_alpha=config.temper_alpha,
                nullspace_weight=config.nullspace_weight,
                ctrl_threshold_rel=config.ctrl_threshold_rel,
                obs_mp_safety=config.obs_mp_safety,
                min_var_per_ctrl_dim=config.min_var_per_ctrl_dim,
                supply_weight=0.25,
            )
        else:
            self.gramreg = SupplyCoupledBalancedGramReg(
                horizon=config.gramreg_horizon,
                temper_alpha=config.temper_alpha,
                nullspace_weight=config.nullspace_weight,
                ctrl_threshold_rel=config.ctrl_threshold_rel,
                min_var_per_ctrl_dim=config.min_var_per_ctrl_dim,
                supply_weight=0.25,
            )

        # Persisted safetensors buffers storing the Procrustes-aligned subspaces, anchor orientations, and projector lock
        self.register_buffer("ctrl_basis_full", torch.eye(self.latent_dim, dtype=torch.float32))
        self.register_buffer("active_ctrl_dim", torch.tensor(self.latent_dim, dtype=torch.long))
        self.register_buffer("world_basis_full", torch.eye(self.latent_dim, dtype=torch.float32))
        self.register_buffer("active_world_dim", torch.tensor(self.latent_dim, dtype=torch.long))
        self.register_buffer("basis_initialized", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("train_step_count", torch.tensor(0, dtype=torch.long))
        self.register_buffer("proj_locked", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("world_basis_locked", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("locked_proj_weight", torch.zeros_like(self.encoder.projector.weight))
        self.register_buffer("locked_proj_bias", torch.zeros_like(self.encoder.projector.bias))
        anchor_cams = 1 if self.encoder.multi_cam_belief else len(self.encoder.image_keys)
        anchor_dim = (
            anchor_cams * 2 * int(self.config.spatial_channels)
            if self.encoder.image_keys
            else min(self.encoder.pre_dim, max(32, self.latent_dim * 2))
        )
        self.register_buffer("prev_uc_anchor", torch.zeros((anchor_dim, self.latent_dim), dtype=torch.float64))
        self.register_buffer("prev_uc_cols", torch.tensor(0, dtype=torch.long))
        self.register_buffer("prev_up_anchor", torch.zeros((anchor_dim, self.latent_dim), dtype=torch.float64))
        self.register_buffer("prev_up_cols", torch.tensor(0, dtype=torch.long))

        self._last_ctc_rank = 0
        self._last_holo_pruned = 0
        self._rank_dip_streak = 0
        self._aux_ctc_windows: list[tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor] | None] = [
            None for _ in range(max(0, len(self.encoder.image_keys) - 1) if self.encoder.multi_cam_belief else 0)
        ]
        self._aux_stereo_obs_slots: set[int] = set()
        self.__dict__["_hierarchical_planner"] = None
        self._last_eval_z_world: Tensor | None = None
        self._prev_eval_z_world: Tensor | None = None
        self._prev_eval_z_pred: Tensor | None = None
        self._in_select_action: bool = False
        self.last_edge_surgery_diagnostics: Any | None = None
        self._action_queue: deque[Tensor] = deque([], maxlen=self.config.n_action_steps)
        self._te_chunk_history: deque[Tensor] = deque([], maxlen=self.config.chunk_size)
        self.register_load_state_dict_pre_hook(self._backfill_legacy_v09_buffers_hook)
        self.reset()

    @staticmethod
    def _backfill_legacy_v09_buffers_hook(
        module: nn.Module,
        state_dict: dict[str, Any],
        prefix: str,
        _local_metadata: Any,
        _strict: bool,
        _missing_keys: list[str],
        _unexpected_keys: list[str],
        _error_msgs: list[str],
    ) -> None:
        """Populate optional v0.9.0 buffers when loading v0.1..v0.8.0 checkpoints under strict=True."""
        wb_key = f"{prefix}world_basis_locked"
        if wb_key not in state_dict and hasattr(module, "world_basis_locked"):
            state_dict[wb_key] = getattr(module, "world_basis_locked").detach().clone()
        enc = getattr(module, "encoder", None)
        if enc is not None:
            rw_key = f"{prefix}encoder.aux_blackout_ridge_w"
            if rw_key not in state_dict and hasattr(enc, "aux_blackout_ridge_w"):
                state_dict[rw_key] = getattr(enc, "aux_blackout_ridge_w").detach().clone()
            ra_key = f"{prefix}encoder.aux_blackout_active"
            if ra_key not in state_dict and hasattr(enc, "aux_blackout_active"):
                state_dict[ra_key] = getattr(enc, "aux_blackout_active").detach().clone()

    @classmethod
    def _load_checkpoint(
        cls, model: JEPAGramRegPolicy, checkpoint: Any, map_location: str, strict: bool
    ) -> JEPAGramRegPolicy:
        from safetensors.torch import load_file

        dev_str = str(map_location) if map_location else "cpu"
        if len(checkpoint.files) == 1:
            state = load_file(str(checkpoint.files[0]), device=dev_str)
            model.load_state_dict(state, strict=strict)
            return model
        merged: dict[str, Tensor] = {}
        for f_path in checkpoint.files:
            merged.update(load_file(str(f_path), device=dev_str))
        model.load_state_dict(merged, strict=strict)
        return model

    def _apply(self, fn: Any) -> JEPAGramRegPolicy:
        super()._apply(fn)
        hp = self.__dict__.get("_hierarchical_planner")
        if isinstance(hp, nn.Module):
            hp._apply(fn)
        return self

    def _save_pretrained(self, save_directory: Path) -> None:
        super()._save_pretrained(save_directory)
        save_dir = Path(save_directory)
        if not (save_dir / "config.json").is_file():
            return
        meta_path = save_dir / "hierarchical_planner.json"
        st_path = save_dir / "hierarchical_planner.safetensors"
        hp = self.__dict__.get("_hierarchical_planner")
        if hp is not None and getattr(hp, "is_built", False) and hasattr(hp, "get_extra_state"):
            from safetensors.torch import save_file

            extra = hp.get_extra_state()
            tensors_to_save: dict[str, Tensor] = {}
            scalars: dict[str, Any] = {}
            for k_e, v_e in extra.items():
                if isinstance(v_e, Tensor):
                    tensors_to_save[k_e] = v_e.detach().cpu().contiguous()
                elif v_e is not None:
                    scalars[k_e] = v_e
            init_kwargs: dict[str, Any] = {}
            for attr_name in (
                "max_nodes",
                "lookahead_steps",
                "direct_snap_scale",
                "bidirectional_kinematic_edges",
                "fallback_to_goal_when_disconnected",
                "goal_mode",
                "edge_radius_scale",
                "midpoint_density_guard",
                "step_hop_penalty",
                "detour_stretch_snap",
                "subgoal_blend",
            ):
                if hasattr(hp, attr_name):
                    init_kwargs[attr_name] = getattr(hp, attr_name)
            save_file(tensors_to_save, str(st_path))
            meta_payload = {
                "planner_class": type(hp).__name__,
                "init_kwargs": init_kwargs,
                "extra_scalars": scalars,
                "tensor_keys": sorted(tensors_to_save.keys()),
            }
            meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
        else:
            if meta_path.is_file():
                meta_path.unlink()
            if st_path.is_file():
                st_path.unlink()

    @classmethod
    def from_pretrained(
        cls,
        pretrained_name_or_path: str | Path,
        *,
        config: JEPAGramRegConfig | None = None,
        force_download: bool = False,
        resume_download: bool | None = None,
        proxies: dict | None = None,
        token: str | bool | None = None,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        revision: str | None = None,
        strict: bool = False,
        **kwargs: Any,
    ) -> JEPAGramRegPolicy:
        """Load checkpoint with transparent v0.1.0..v0.8.0 backward-compatibility (direct or via make_policy)."""
        from copy import copy
        from dataclasses import fields as _dc_fields

        cfg_file: Path | None = None
        cand_local = Path(pretrained_name_or_path) / "config.json"
        if cand_local.is_file():
            cfg_file = cand_local
        elif isinstance(pretrained_name_or_path, str) and "/" in pretrained_name_or_path:
            try:
                from huggingface_hub import hf_hub_download

                dl = hf_hub_download(
                    repo_id=pretrained_name_or_path,
                    filename="config.json",
                    force_download=force_download,
                    proxies=proxies,
                    token=token,
                    cache_dir=str(cache_dir) if cache_dir is not None else None,
                    local_files_only=local_files_only,
                    revision=revision,
                )
                cfg_file = Path(dl)
            except Exception as exc:  # noqa: BLE001
                if config is None:
                    err_name = type(exc).__name__
                    if "NotFound" not in err_name and "404" not in str(exc):
                        warnings.warn(
                            f"Could not pre-fetch config.json from {pretrained_name_or_path!r} for legacy field migration "
                            f"({err_name}: {exc}); delegating to PreTrainedPolicy.from_pretrained.",
                            stacklevel=2,
                        )
                cfg_file = None

        if cfg_file is not None and cfg_file.is_file():
            raw_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            if config is None:
                loaded_cfg = JEPAGramRegConfig.from_pretrained(
                    pretrained_name_or_path,
                    force_download=force_download,
                    resume_download=resume_download,
                    proxies=proxies,
                    token=token,
                    cache_dir=cache_dir,
                    local_files_only=local_files_only,
                    revision=revision,
                )
                config = JEPAGramRegConfig.apply_legacy_checkpoint_defaults(loaded_cfg, raw_cfg)
            else:
                # Handles make_policy(cfg=PreTrainedConfig.from_pretrained(...)) while preserving caller overrides
                cfg_copy = copy(config)
                cls_defaults = {f.name: f.default for f in _dc_fields(JEPAGramRegConfig)}
                effective_raw = dict(raw_cfg)
                for f_name, f_def in cls_defaults.items():
                    if f_name not in effective_raw and getattr(cfg_copy, f_name, f_def) != f_def:
                        effective_raw[f_name] = getattr(cfg_copy, f_name)
                config = JEPAGramRegConfig.apply_legacy_checkpoint_defaults(cfg_copy, effective_raw)
        policy = super().from_pretrained(
            pretrained_name_or_path,
            config=config,
            force_download=force_download,
            resume_download=resume_download,
            proxies=proxies,
            token=token,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            revision=revision,
            strict=strict,
            **kwargs,
        )
        hp_meta_file: Path | None = None
        hp_st_file: Path | None = None
        local_dir = Path(pretrained_name_or_path)
        if (local_dir / "hierarchical_planner.json").is_file() and (
            local_dir / "hierarchical_planner.safetensors"
        ).is_file():
            hp_meta_file = local_dir / "hierarchical_planner.json"
            hp_st_file = local_dir / "hierarchical_planner.safetensors"
        elif (
            isinstance(pretrained_name_or_path, str)
            and "/" in pretrained_name_or_path
            and not local_dir.exists()
        ):
            try:
                from huggingface_hub import hf_hub_download

                hp_meta_file = Path(
                    hf_hub_download(
                        repo_id=pretrained_name_or_path,
                        filename="hierarchical_planner.json",
                        force_download=force_download,
                        proxies=proxies,
                        token=token,
                        cache_dir=str(cache_dir) if cache_dir is not None else None,
                        local_files_only=local_files_only,
                        revision=revision,
                    )
                )
                hp_st_file = Path(
                    hf_hub_download(
                        repo_id=pretrained_name_or_path,
                        filename="hierarchical_planner.safetensors",
                        force_download=force_download,
                        proxies=proxies,
                        token=token,
                        cache_dir=str(cache_dir) if cache_dir is not None else None,
                        local_files_only=local_files_only,
                        revision=revision,
                    )
                )
            except Exception:  # noqa: BLE001
                hp_meta_file = None
                hp_st_file = None

        if hp_meta_file is not None and hp_st_file is not None:
            from jepa_gramreg import HierarchicalGramianPlanner
            from safetensors.torch import load_file

            meta_obj = json.loads(hp_meta_file.read_text(encoding="utf-8"))
            hp_inst = HierarchicalGramianPlanner(**meta_obj.get("init_kwargs", {}))
            pol_param = next(policy.parameters(), None)
            if pol_param is not None:
                hp_inst.to(device=pol_param.device)
            restored_extra: dict[str, Any] = dict(meta_obj.get("extra_scalars", {}))
            loaded_tensors = load_file(str(hp_st_file))
            restored_extra.update(loaded_tensors)
            hp_inst.set_extra_state(restored_extra)
            policy.attach_hierarchical_planner(hp_inst)
        return policy

    def attach_hierarchical_planner(self, planner: Any | None) -> None:
        """Attach an optional `HierarchicalGramianPlanner` (`H-JEPA`) for dead-end barrier detours."""
        if "_hierarchical_planner" in self._modules:
            del self._modules["_hierarchical_planner"]
        if isinstance(planner, nn.Module):
            pol_param = next(self.parameters(), None)
            if pol_param is not None:
                planner.to(device=pol_param.device)
        self.__dict__["_hierarchical_planner"] = planner

    def get_optim_params(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def set_task_index(self, task_index: int) -> None:
        """Select active task intent `m in [0, num_tasks - 1]` for continuous multi-task rollouts (`Theorem 17.2`).

        Flushes queued stale actions when switching tasks while preserving online `belief_filter` world tracking.
        """
        idx = int(task_index)
        if idx < 0 or idx >= self.num_tasks:
            raise ValueError(f"task_index={idx} out of range for num_tasks={self.num_tasks}.")
        if idx != self._active_task_index:
            self._active_task_index = idx
            self._action_queue.clear()
            self._te_chunk_history.clear()

    def _extract_task_ids(self, batch: dict[str, Tensor], bsz: int, device: torch.device) -> Tensor:
        if "task_index" in batch:
            raw_t = batch["task_index"].reshape(-1).to(device=device, dtype=torch.long)
            if raw_t.shape[0] == 1 and bsz > 1:
                raw_t = raw_t.expand(bsz)
            elif raw_t.shape[0] != bsz:
                raise ValueError(f"batch['task_index'] length {int(raw_t.shape[0])} must match batch size {bsz}.")
            if raw_t.numel() > 0 and bool(((raw_t < 0) | (raw_t >= self.num_tasks)).any().item()):
                bad_vals = sorted({int(v) for v in raw_t.detach().cpu().tolist() if v < 0 or v >= self.num_tasks})
                raise ValueError(
                    f"batch['task_index'] values {bad_vals} out of range for num_tasks={self.num_tasks}."
                )
            if not self.training and raw_t.numel() > 0:
                first_idx = int(raw_t[0].item())
                if bool((raw_t == first_idx).all().item()) and first_idx != self._active_task_index:
                    self._active_task_index = first_idx
                    self._action_queue.clear()
                    self._te_chunk_history.clear()
            return raw_t
        return torch.full((bsz,), self._active_task_index, device=device, dtype=torch.long)

    def reset(self) -> None:
        """Clear cached action chunk queue, temporal ensemble history, belief filter, and edge-surgery memory."""
        self._action_queue = deque([], maxlen=self.config.n_action_steps)
        self._te_chunk_history = deque([], maxlen=self.config.chunk_size)
        self._last_eval_z_world = None
        self._prev_eval_z_world = None
        self._prev_eval_z_pred = None
        self.last_edge_surgery_diagnostics = None
        if self.belief_filter is not None:
            self.belief_filter.reset()

    @torch.no_grad()
    def _maybe_check_edge_surgery(self, z_obs_world: Tensor) -> bool:
        if (
            self.config.enable_online_edge_surgery
            and self._hierarchical_planner is not None
            and getattr(self._hierarchical_planner, "is_built", False)
            and hasattr(self._hierarchical_planner, "sever_edge_on_surprise")
            and self._prev_eval_z_world is not None
            and self._prev_eval_z_pred is not None
            and self._prev_eval_z_world.shape == z_obs_world.shape
        ):
            prev_w = self._prev_eval_z_world
            prev_p = self._prev_eval_z_pred
            # Consume step transition memory once so immediate replanning does not re-check the same pair
            self._prev_eval_z_world = None
            self._prev_eval_z_pred = None
            diag = self._hierarchical_planner.sever_edge_on_surprise(
                prev_w,
                z_obs_world,
                prev_p,
                surprise_threshold=float(self.config.edge_surgery_surprise_threshold),
            )
            self.last_edge_surgery_diagnostics = diag
            return bool(getattr(diag, "triggered_surgery", False))
        return False

    @torch.no_grad()
    def _record_edge_surgery_prediction(self, z_obs_world: Tensor, act_step: Tensor) -> None:
        if self.config.enable_online_edge_surgery and self._hierarchical_planner is not None:
            self._prev_eval_z_world = z_obs_world.detach()
            z_p = self.predictor(z_obs_world, act_step)
            self._prev_eval_z_pred = self.project_to_world_subspace(z_p).detach()

    @property
    def ctrl_basis(self) -> Tensor:
        d_c = max(1, min(self.latent_dim, int(self.active_ctrl_dim.item())))
        return self.ctrl_basis_full[:, :d_c]

    @property
    def world_basis(self) -> Tensor:
        d_w = max(1, min(self.latent_dim, int(self.active_world_dim.item())))
        return self.world_basis_full[:, :d_w]

    @property
    def ctc_basis(self) -> Tensor:
        """Passive contact-transitive object subspace `U_ctc = U_world[:, d_ctrl:d_world]`."""
        d_c = max(1, min(self.latent_dim, int(self.active_ctrl_dim.item())))
        d_w = max(d_c, min(self.latent_dim, int(self.active_world_dim.item())))
        return self.world_basis_full[:, d_c:d_w]

    def project_to_world_subspace(self, z: Tensor) -> Tensor:
        """Project latent `z [B, D]` onto `U_world`, zeroing `ker W_H` clutter & holonomic shadows."""
        if not bool(self.basis_initialized.item()):
            return z
        u_w = self.world_basis.detach().clone().to(device=z.device, dtype=z.dtype)
        return (z @ u_w) @ u_w.T

    def _active_stereo_comp_indices(self) -> list[int]:
        if self.encoder.stereo_comp_dim > 0 and hasattr(self.encoder, "aux_stereo_active"):
            act_any = self.encoder.aux_stereo_active.any(dim=0)
            return [int(i) for i in torch.nonzero(act_any, as_tuple=False).reshape(-1).tolist()]
        return []

    def _active_stereo_comp_rank(self) -> int:
        return len(self._active_stereo_comp_indices())

    def _current_primary_dims(self) -> tuple[int, int]:
        d_p = self.encoder.primary_latent_dim
        if not bool(self.basis_initialized.item()):
            return d_p, d_p
        d_c_act = max(1, min(self.latent_dim, int(self.active_ctrl_dim.item())))
        d_w_act = max(d_c_act, min(self.latent_dim, int(self.active_world_dim.item())))
        d_c_p = max(1, min(d_p, int((self.ctrl_basis_full[:d_p, :d_c_act].norm(dim=0) > 0.5).sum().item())))
        d_w_p = max(d_c_p, min(d_p, int((self.world_basis_full[:d_p, :d_w_act].norm(dim=0) > 0.5).sum().item())))
        return d_c_p, d_w_p

    @torch.no_grad()
    def _compose_primary_and_stereo_bases(
        self,
        uc_prim: Tensor,
        uw_prim: Tensor,
        d_c_prim: int,
        d_w_prim: int,
    ) -> tuple[int, int]:
        """Compose `[U_ctrl_0, U_stereo_ctrl | U_ctc_0, U_stereo_obs]` into `ctrl_basis_full` & `world_basis_full`."""
        dev = self.ctrl_basis_full.device
        d_p = self.encoder.primary_latent_dim
        comp_indices = self._active_stereo_comp_indices()
        obs_set = getattr(self, "_aux_stereo_obs_slots", set())
        ctrl_comp = [j for j in comp_indices if j not in obs_set]
        obs_comp = [j for j in comp_indices if j in obs_set]

        d_ctc = max(0, int(d_w_prim) - int(d_c_prim))
        d_c_tot = min(self.latent_dim, int(d_c_prim) + len(ctrl_comp))
        take_ctc = min(d_ctc, max(0, self.latent_dim - d_c_tot))
        take_obs = min(len(obs_comp), max(0, self.latent_dim - d_c_tot - take_ctc))
        d_w_tot = min(self.latent_dim, d_c_tot + take_ctc + take_obs)

        self.ctrl_basis_full.zero_()
        self.ctrl_basis_full[:d_p, :d_c_prim].copy_(uc_prim[:, :d_c_prim].to(device=dev, dtype=torch.float32))
        for k_idx, slot_j in enumerate(ctrl_comp):
            if d_c_prim + k_idx < self.latent_dim:
                self.ctrl_basis_full[d_p + slot_j, d_c_prim + k_idx] = 1.0
        self.active_ctrl_dim.fill_(d_c_tot)

        self.world_basis_full.zero_()
        self.world_basis_full[:d_p, :d_c_prim].copy_(uw_prim[:, :d_c_prim].to(device=dev, dtype=torch.float32))
        for k_idx, slot_j in enumerate(ctrl_comp):
            if d_c_prim + k_idx < self.latent_dim:
                self.world_basis_full[d_p + slot_j, d_c_prim + k_idx] = 1.0
        if take_ctc > 0:
            self.world_basis_full[:d_p, d_c_tot : d_c_tot + take_ctc].copy_(
                uw_prim[:, d_c_prim : d_c_prim + take_ctc].to(device=dev, dtype=torch.float32)
            )
        base_obs_col = d_c_tot + take_ctc
        for k_idx in range(take_obs):
            slot_j = obs_comp[k_idx]
            if base_obs_col + k_idx < self.latent_dim:
                self.world_basis_full[d_p + slot_j, base_obs_col + k_idx] = 1.0
        self.active_world_dim.fill_(d_w_tot)

        if self.belief_filter is not None and self.encoder.stereo_comp_dim > 0 and hasattr(self.encoder, "aux_stereo_active"):
            n_c = len(self.encoder.image_keys)
            mask = torch.ones((n_c, self.latent_dim), device=dev, dtype=torch.float32)
            mask[:, d_p:] = 0.0
            act_m = self.encoder.aux_stereo_active.to(device=dev, dtype=torch.float32)
            mask[1 : 1 + act_m.shape[0], d_p : d_p + act_m.shape[1]] = act_m
            self.belief_filter.set_camera_obs_mask(mask)

        return d_c_tot, d_w_tot

    def _route_aux_surrogate_when_primary_dead(
        self,
        cam_latents: Tensor,
        cam_gates: Tensor,
        aux_ridge_prim: list[Tensor] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Route calibrated closed-form auxiliary ridge surrogate into slot `0` strictly when `Camera 0` drops."""
        if (
            not hasattr(self.encoder, "aux_blackout_active")
            or not bool(self.encoder.aux_blackout_active.item())
            or aux_ridge_prim is None
            or len(aux_ridge_prim) == 0
            or cam_latents.ndim != 3
            or cam_latents.shape[1] < 2
            or int(cam_latents.shape[0]) == 0
        ):
            return cam_latents, cam_gates
        prim_dead = cam_gates[:, 0] <= 1.0e-4
        aux_g = cam_gates[:, 1:]
        aux_sum = aux_g.sum(dim=-1, keepdim=True)
        use_surr = prim_dead & (aux_sum.squeeze(-1) > 1.0e-4)
        if not bool(use_surr.any().item()):
            return cam_latents, cam_gates
        d_p = self.encoder.primary_latent_dim
        w_aux = aux_g / aux_sum.clamp_min(1.0e-6)
        r_stack = torch.stack(aux_ridge_prim, dim=1)  # [B, C-1, d_p]
        z_surr_p = (r_stack * w_aux.unsqueeze(-1)).sum(dim=1)
        c0_surr = torch.cat([z_surr_p, cam_latents[:, 0, d_p:]], dim=-1)
        c0_new = torch.where(use_surr.unsqueeze(-1), c0_surr, cam_latents[:, 0])
        g0_new = torch.where(use_surr, 0.90 * aux_g.amax(dim=-1), cam_gates[:, 0])
        aux_lat_new = torch.cat(
            [
                torch.where(use_surr.view(-1, 1, 1), r_stack, cam_latents[:, 1:, :d_p]),
                cam_latents[:, 1:, d_p:],
            ],
            dim=-1,
        )
        return (
            torch.cat([c0_new.unsqueeze(1), aux_lat_new], dim=1),
            torch.cat([g0_new.unsqueeze(1), aux_g], dim=1),
        )

    @torch.no_grad()
    def _refresh_subspace_buffers(
        self,
        z_t: Tensor,
        a_0: Tensor,
        z_next: Tensor,
        *,
        task_ids: Tensor | None = None,
        force: bool = False,
    ) -> tuple[int, int, int, int]:
        """Update `ctrl_basis_full` and `world_basis_full` with orthogonal Procrustes anchoring."""
        if bool(self.world_basis_locked.item()) and not force:
            return (
                int(self.active_ctrl_dim.item()),
                self._last_ctc_rank,
                int(self.active_world_dim.item()),
                self._last_holo_pruned,
            )
        min_n = max(16, self.action_dim + 4)
        d_prim = int(z_t.shape[1])
        prev_c_prim, prev_w_prim = self._current_primary_dims()
        prev_comp = self._active_stereo_comp_rank()
        if isinstance(self.gramreg, (ContactTransitiveGramReg, MultiTaskSharedActuatorGramReg)):
            if self.gramreg.last_latent_subspace is not None:
                u_world_new, u_ctrl_new, ctc_d = self.gramreg.last_latent_subspace
                d_c = max(1, min(d_prim, int(ctc_d.controllable_rank)))
                d_w = max(d_c, min(d_prim, int(ctc_d.world_rank)))
                obj_rk = (
                    int(ctc_d.union_object_rank)
                    if hasattr(ctc_d, "union_object_rank")
                    else int(ctc_d.contact_transitive_rank)
                )
                self._last_ctc_rank = obj_rk
                self._last_holo_pruned = int(ctc_d.holonomic_shadow_pruned_rank)
            elif self.gramreg.last_diagnostics is not None:
                # Pre-projector anchor mode (`h_t, h_next` passed): aligns `z_0` directly onto
                # canonical basis columns `I[:, :d_ctrl]` and `I[:, d_ctrl:d_world]`.
                diag_last = self.gramreg.last_diagnostics
                d_c = max(1, min(d_prim, int(diag_last.controllable_rank)))
                d_w = max(d_c, min(d_prim, int(diag_last.world_rank)))
                if bool(self.basis_initialized.item()):
                    prev_p = max(0, prev_w_prim - prev_c_prim)
                    cur_p = max(0, d_w - d_c)
                    if 0 < (prev_p - cur_p) <= 2:
                        self._rank_dip_streak += 1
                        if self._rank_dip_streak < 3:
                            # Guard against 1-2 step window flicker amputating discovered passive axes
                            d_w = min(d_prim, d_c + prev_p)
                        else:
                            # Persistent rank reduction (e.g. post-warmup convergence 5 -> 4): accept cur_p & trim anchor
                            if self.gramreg._prev_up_src is not None:
                                self.gramreg._prev_up_src = self.gramreg._prev_up_src[:, :cur_p]
                            self.prev_up_cols.fill_(min(cur_p, int(self.prev_up_cols.item())))
                            self._rank_dip_streak = 0
                    else:
                        self._rank_dip_streak = 0
                eye_d = torch.eye(d_prim, device=self.ctrl_basis_full.device, dtype=torch.float32)
                u_ctrl_new = eye_d[:, :d_c]
                u_world_new = eye_d[:, :d_w]
                self._last_ctc_rank = max(0, d_w - d_c)
                self._last_holo_pruned = int(diag_last.holonomic_shadow_pruned_rank)
            elif isinstance(self.gramreg, MultiTaskSharedActuatorGramReg):
                z_w0, a_w0, z_w1, tid_w0 = self.gramreg.get_window_transitions(z_t, a_0, z_next, task_ids=task_ids)
                if z_w0.shape[0] < min_n:
                    return (
                        int(self.active_ctrl_dim.item()),
                        self._last_ctc_rank,
                        int(self.active_world_dim.item()),
                        self._last_holo_pruned,
                    )
                u_world_new, u_ctrl_new, _, mt_d = infer_multitask_world_subspace(
                    z_w0,
                    a_w0,
                    z_w1,
                    task_ids=tid_w0,
                    horizon=self.config.gramreg_horizon,
                    fisher_wachter_safety=self.config.fisher_wachter_safety,
                    impulse_cca_safety=self.config.impulse_cca_safety,
                    min_contact_event_fraction=self.config.min_contact_event_fraction,
                    obs_mp_safety=self.config.obs_mp_safety,
                    ctc_quench_deadzone=True,
                    ctrl_quenched_var_floor=0.05,
                )
                d_c = max(1, min(d_prim, int(mt_d.controllable_rank)))
                d_w = max(d_c, min(d_prim, int(mt_d.world_rank)))
                self._last_ctc_rank = int(mt_d.union_object_rank)
                self._last_holo_pruned = int(mt_d.holonomic_shadow_pruned_rank)
            else:
                z_w0, a_w0, z_w1 = self.gramreg.get_window_transitions(z_t, a_0, z_next)
                if z_w0.shape[0] < min_n:
                    return (
                        int(self.active_ctrl_dim.item()),
                        self._last_ctc_rank,
                        int(self.active_world_dim.item()),
                        self._last_holo_pruned,
                    )
                u_world_new, u_ctrl_new, _, ctc_d = infer_contact_transitive_subspace(
                    z_w0,
                    a_w0,
                    z_w1,
                    horizon=self.config.gramreg_horizon,
                    fisher_wachter_safety=self.config.fisher_wachter_safety,
                    impulse_cca_safety=self.config.impulse_cca_safety,
                    min_contact_event_fraction=self.config.min_contact_event_fraction,
                    obs_mp_safety=self.config.obs_mp_safety,
                    ctc_quench_deadzone=True,
                    ctrl_quenched_var_floor=0.05,
                )
                d_c = max(1, min(d_prim, int(ctc_d.controllable_rank)))
                d_w = max(d_c, min(d_prim, int(ctc_d.world_rank)))
                self._last_ctc_rank = int(ctc_d.contact_transitive_rank)
                self._last_holo_pruned = int(ctc_d.holonomic_shadow_pruned_rank)
        elif isinstance(self.gramreg, KalmanMinimalGramReg):
            if z_t.shape[0] < min_n:
                return int(self.active_ctrl_dim.item()), 0, int(self.active_world_dim.item()), 0
            u_world_new, u_ctrl_new, _, kd = infer_kalman_task_subspace(
                z_t,
                a_0,
                z_next,
                horizon=self.config.gramreg_horizon,
                obs_mp_safety=self.config.obs_mp_safety,
                obs_var_floor=0.14,
                obs_quench_deadzone=True,
                ctrl_quenched_var_floor=0.05,
            )
            d_c = max(1, min(d_prim, int(kd.controllable_rank)))
            d_w = max(d_c, min(d_prim, int(kd.minimal_task_rank)))
            self._last_ctc_rank = max(0, d_w - d_c)
            self._last_holo_pruned = 0
        else:
            if z_t.shape[0] < min_n:
                return int(self.active_ctrl_dim.item()), 0, int(self.active_world_dim.item()), 0
            u_ctrl_new, cd = infer_controllable_subspace(
                z_t,
                a_0,
                z_next,
                horizon=self.config.gramreg_horizon,
                quenched_var_floor=0.05,
            )
            u_world_new = u_ctrl_new
            d_c = max(1, min(d_prim, int(cd.inferred_rank)))
            d_w = d_c
            self._last_ctc_rank = 0
            self._last_holo_pruned = 0

        uc_f = u_ctrl_new[:, :d_c].to(device=self.ctrl_basis_full.device, dtype=torch.float32)
        if bool(self.basis_initialized.item()) and prev_c_prim == d_c:
            uc_f, _ = align_subspace_procrustes(uc_f, self.ctrl_basis_full[:d_prim, :d_c])

        uw_f = u_world_new[:, :d_w].to(device=self.world_basis_full.device, dtype=torch.float32)
        if bool(self.basis_initialized.item()) and prev_w_prim == d_w:
            prev_ctc = max(0, prev_w_prim - prev_c_prim)
            prev_uw = torch.cat(
                [
                    self.world_basis_full[:d_prim, :prev_c_prim],
                    self.world_basis_full[:d_prim, prev_c_prim + prev_comp : prev_c_prim + prev_comp + prev_ctc],
                ],
                dim=1,
            )
            if prev_uw.shape == uw_f.shape:
                uw_f, _ = align_subspace_procrustes(uw_f, prev_uw)

        if bool(getattr(self.config, "selective_bilinear_nullspace_quench", False)) and d_w < d_prim:
            # Rescue curved revolute-joint cos(q) & bilinear contact harmonics (Delta cos q = -sin(q)*a) in U_world^perp!
            proj_perp = torch.eye(d_prim, device=uw_f.device, dtype=torch.float32) - (uw_f @ uw_f.T)
            u_p, s_p, _ = torch.linalg.svd(proj_perp, full_matrices=False)
            k_p = int((s_p > 0.5).sum().item())
            if k_p > 0:
                u_cand = u_p[:, :k_p]
                if int(z_t.shape[0]) >= 64:
                    z0_f = z_t.to(device=uw_f.device, dtype=torch.float32)
                    z1_f = z_next.to(device=uw_f.device, dtype=torch.float32)
                    a0_f = a_0.to(device=uw_f.device, dtype=torch.float32)
                    q_mask = selective_contact_nullspace_mask(
                        z0_f @ u_cand,
                        z1_f @ u_cand,
                        z0_f @ uc_f,
                        a0_f,
                        unpred_ratio_cutoff=0.75,
                    )
                    u_rescue = u_cand[:, ~q_mask]
                else:
                    u_rescue = u_cand
                if int(u_rescue.shape[1]) > 0:
                    uw_f = torch.cat([uw_f, u_rescue], dim=1)
                    d_w = int(uw_f.shape[1])

        d_c_tot, d_w_tot = self._compose_primary_and_stereo_bases(uc_f, uw_f, d_c, d_w)
        self.basis_initialized.fill_(True)
        return d_c_tot, self._last_ctc_rank, d_w_tot, self._last_holo_pruned

    @torch.no_grad()
    def lock_world_subspace(self, batch: dict[str, Tensor]) -> tuple[int, int]:
        """Estimate `ctrl_basis_full` & `world_basis_full` on a large (`N >= 256`) transition batch and lock it.

        Prevents small-minibatch (`N ~ D`) eigenvalue/nullspace flicker from rotating `U_world` during the
        final cosine-LR convergence phase while keeping `encoder` and `projector` weights trainable.
        """
        was_training = self.training
        self.eval()
        try:
            if ACTION not in batch:
                raise ValueError(f"lock_world_subspace requires '{ACTION}' in calibration batch.")
            z_curr, h_curr, _, _ = self.encoder.encode_with_cameras(batch)
            act_dt = z_curr.dtype if z_curr.dtype.is_floating_point else torch.float32
            raw_act = batch[ACTION].to(device=z_curr.device, dtype=act_dt)
            a_first = raw_act[:, 0, :] if raw_act.ndim >= 3 else raw_act
            z_tr0, a_tr0, z_tr1, _, _, has_real_next = self._extract_transition_targets(batch, z_curr, h_curr, a_first)
            min_req = max(16, self.action_dim + 4)
            if not has_real_next or int(z_tr0.shape[0]) < min_req:
                raise ValueError(
                    f"lock_world_subspace requires >= {min_req} valid (t -> t+1) transitions "
                    f"(via 'next.observation.*', 5D image windows, or contiguous episode_index/frame_index); "
                    f"got has_real_next={has_real_next}, N={int(z_tr0.shape[0])}."
                )
            d_prim = self.encoder.primary_latent_dim
            if isinstance(self.gramreg, (ContactTransitiveGramReg, MultiTaskSharedActuatorGramReg)):
                self.gramreg.last_latent_subspace = None
                self.gramreg.last_diagnostics = None
            tids = (
                self._cached_tr_task_ids
                if (self._cached_tr_task_ids is not None and self._cached_tr_task_ids.shape[0] == z_tr0.shape[0])
                else self._extract_task_ids(batch, int(z_tr0.shape[0]), z_tr0.device)
            )
            dc_tot, _, dw_tot, _ = self._refresh_subspace_buffers(
                z_tr0[:, :d_prim],
                a_tr0,
                z_tr1[:, :d_prim],
                task_ids=tids,
                force=True,
            )
            self.world_basis_locked.fill_(True)
            self._sync_ddp_subspace_buffers()
            return dc_tot, dw_tot
        finally:
            if was_training:
                self.train(True)

    def _resolve_goal_world_latent(
        self,
        z_world: Tensor,
        batch: dict[str, Tensor],
        *,
        z_fallback: Tensor | None = None,
        route_via_planner: bool = False,
    ) -> Tensor:
        """Resolve `[B, D]` goal/waypoint latent in `U_world` (optionally Voronoi-subgoal-routed, Theorem 20.1)."""
        z_goal_raw: Tensor
        if "goal_latent" in batch:
            zg = batch["goal_latent"].to(device=z_world.device, dtype=z_world.dtype)
            z_goal_raw = zg.expand(z_world.shape[0], -1) if (zg.shape[0] == 1 and z_world.shape[0] != 1) else zg
        elif any(k.startswith("goal.observation.") for k in batch):
            zg, _ = self.encoder(batch, key_prefix="goal.")
            zg = zg.to(device=z_world.device, dtype=z_world.dtype)
            z_goal_raw = zg.expand(z_world.shape[0], -1) if (zg.shape[0] == 1 and z_world.shape[0] != 1) else zg
        elif z_fallback is not None and z_fallback.shape == z_world.shape:
            z_goal_raw = z_fallback.to(device=z_world.device, dtype=z_world.dtype)
        else:
            z_goal_raw = z_world
        z_goal_w = self.project_to_world_subspace(z_goal_raw)
        if (
            route_via_planner
            and self._hierarchical_planner is not None
            and getattr(self._hierarchical_planner, "is_built", False)
            and hasattr(self._hierarchical_planner, "route_subgoal_latent")
        ):
            z_routed, _ = self._hierarchical_planner.route_subgoal_latent(z_world, z_goal_w)
            return z_routed.to(device=z_world.device, dtype=z_world.dtype)
        return z_goal_w

    def _compose_chunk_head_input(
        self,
        z_world: Tensor,
        batch: dict[str, Tensor],
        *,
        z_vel: Tensor | None = None,
        z_goal_fallback: Tensor | None = None,
        route_via_planner: bool = False,
    ) -> Tensor:
        z_parts: list[Tensor] = [z_world]
        if self.use_visual_belief and self.config.belief_include_velocity:
            z_parts.append(z_vel if z_vel is not None else torch.zeros_like(z_world))
        z_base = torch.cat(z_parts, dim=-1) if len(z_parts) > 1 else z_parts[0]

        t_emb: Tensor | None = None
        if self.task_embedding is not None:
            tids = self._extract_task_ids(batch, z_world.shape[0], z_world.device)
            t_emb = self.task_embedding(tids).to(dtype=z_world.dtype)
            if self.task_z_gate is not None:
                z_base = z_base * (2.0 * torch.sigmoid(self.task_z_gate(t_emb)))

        parts: list[Tensor] = [z_base]
        if bool(getattr(self.config, "goal_conditioned_policy", False)):
            zg_w = self._resolve_goal_world_latent(
                z_world,
                batch,
                z_fallback=z_goal_fallback,
                route_via_planner=route_via_planner,
            )
            if self.training and bool(self.basis_initialized.item()):
                zg_w = zg_w.detach()
            parts.extend([zg_w, zg_w - z_world])
        if self.encoder.image_keys and self.encoder.state_embed_dim > 0:
            st_ctx = self.encoder.encode_state_context(batch)
            if st_ctx is not None:
                parts.append(st_ctx)
        if t_emb is not None:
            parts.append(t_emb)
        return torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]

    def _active_world_basis_or_none(self, device: torch.device, dtype: torch.dtype) -> Tensor | None:
        if not bool(self.basis_initialized.item()):
            return None
        return self.world_basis.to(device=device, dtype=dtype)

    def _sample_training_occlusion_gates(
        self,
        cam_gates: Tensor,
        *,
        allow_total_blackout: bool,
        prob_scale: float = 1.0,
    ) -> Tensor:
        """Apply stochastic single-camera (and brief dual-camera when prior exists) dropout during training."""
        p_drop = float(self.config.belief_camera_dropout_prob) * float(prob_scale)
        if not self.training or p_drop <= 0.0:
            return cam_gates
        bsz, n_cams = cam_gates.shape
        if n_cams == 1:
            if not allow_total_blackout:
                return cam_gates
            keep = (torch.rand((bsz, 1), device=cam_gates.device) >= (0.5 * p_drop)).to(dtype=cam_gates.dtype)
            return cam_gates * keep

        keep = (torch.rand((bsz, n_cams), device=cam_gates.device) >= p_drop).to(dtype=cam_gates.dtype)
        if not allow_total_blackout:
            all_dropped = keep.sum(dim=1) == 0
            if bool(all_dropped.any().item()):
                rescue_c = torch.randint(0, n_cams, (bsz,), device=cam_gates.device)
                rescue_oh = F.one_hot(rescue_c, num_classes=n_cams).to(dtype=cam_gates.dtype)
                keep = torch.where(all_dropped.unsqueeze(-1), rescue_oh, keep)
        return cam_gates * keep

    def _extract_transition_targets(
        self,
        batch: dict[str, Tensor],
        z_curr: Tensor,
        h_curr: Tensor,
        a_first: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, bool]:
        """Extract `(z_tr0, a_tr0, z_tr1, h_tr0, h_tr1, has_real_next)` from pairs, 5D windows, or contiguous rows."""
        bsz = z_curr.shape[0]
        tids_all = self._extract_task_ids(batch, bsz, z_curr.device)
        self._cached_tr_task_ids = tids_all
        has_explicit_next = any(k.startswith("next.observation.") for k in batch)
        if has_explicit_next:
            z_next, h_next = self.encoder(batch, key_prefix="next.")
            return z_curr, a_first, z_next, h_curr, h_next, True

        for cam_key in self.encoder.image_keys:
            if cam_key in batch and batch[cam_key].ndim == 5 and batch[cam_key].shape[1] >= 2:
                z_t0, h_t0 = self.encoder(batch, time_index=0)
                z_t1, h_t1 = self.encoder(batch, time_index=1)
                return z_t0, a_first, z_t1, h_t0, h_t1, True

        if bsz >= 14 and "episode_index" in batch and "frame_index" in batch:
            ep = batch["episode_index"].reshape(-1)
            fr = batch["frame_index"].reshape(-1)
            valid = (ep[:-1] == ep[1:]) & ((fr[1:] - fr[:-1]) == 1)
            if "task_index" in batch:
                valid = valid & (tids_all[:-1] == tids_all[1:])
            if int(valid.sum().item()) >= 12:
                self._cached_tr_task_ids = tids_all[:-1][valid]
                if self.encoder._cached_prim_xy_curr is not None:
                    p_prim = self.encoder._cached_prim_xy_curr
                    self.encoder._cached_prim_xy_curr = p_prim[:-1][valid]
                    self.encoder._cached_prim_xy_next = p_prim[1:][valid]
                if self.encoder._cached_aux_xy_curr is not None:
                    prev_aux = self.encoder._cached_aux_xy_curr
                    self.encoder._cached_aux_xy_curr = [x[:-1][valid] for x in prev_aux]
                    self.encoder._cached_aux_xy_next = [x[1:][valid] for x in prev_aux]
                return (
                    z_curr[:-1][valid],
                    a_first[:-1][valid],
                    z_curr[1:][valid],
                    h_curr[:-1][valid],
                    h_curr[1:][valid],
                    True,
                )

        return z_curr, a_first, z_curr, h_curr, h_curr, False

    def _gramreg_pre_features(self, h0: Tensor, h1: Tensor) -> tuple[Tensor, Tensor]:
        """Extract pure 2D SpatialSoftmax keypoint coordinates `[B, 2*K*anchor_cams]` when available."""
        if self.encoder.image_keys:
            sp_ch = int(self.config.spatial_channels)
            stride = int(self.encoder.cam_feat_dim)
            n_cams = 1 if self.encoder.multi_cam_belief else len(self.encoder.image_keys)
            if h0.shape[1] == n_cams * stride and stride >= 2 * sp_ch:
                xy0_parts = []
                xy1_parts = []
                for c_i in range(n_cams):
                    base = c_i * stride
                    xy0_parts.append(h0[:, base : base + 2 * sp_ch])
                    xy1_parts.append(h1[:, base : base + 2 * sp_ch])
                return torch.cat(xy0_parts, dim=-1), torch.cat(xy1_parts, dim=-1)
        lim = min(h0.shape[1], max(32, self.latent_dim * 2))
        return h0[:, :lim], h1[:, :lim]

    @staticmethod
    def _is_ddp_active() -> bool:
        return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1

    @torch.no_grad()
    def _sync_ddp_subspace_buffers(self) -> None:
        """Broadcast rank-0 subspace and lock buffers across DDP replicas so world bases never diverge."""
        if not self._is_ddp_active():
            return
        sync_bufs: list[Tensor] = [
            self.ctrl_basis_full,
            self.active_ctrl_dim,
            self.world_basis_full,
            self.active_world_dim,
            self.basis_initialized,
            self.proj_locked,
            self.world_basis_locked,
            self.locked_proj_weight,
            self.locked_proj_bias,
            self.prev_uc_anchor,
            self.prev_uc_cols,
            self.prev_up_anchor,
            self.prev_up_cols,
        ]
        if hasattr(self.encoder, "prim_cam_proj") and hasattr(self.encoder, "prim_cam_mean"):
            sync_bufs.extend([self.encoder.prim_cam_proj, self.encoder.prim_cam_mean])
        if hasattr(self.encoder, "aux_cam_proj") and hasattr(self.encoder, "aux_cam_mean"):
            sync_bufs.extend([self.encoder.aux_cam_proj, self.encoder.aux_cam_mean])
        if hasattr(self.encoder, "aux_blackout_ridge_w") and hasattr(self.encoder, "aux_blackout_active"):
            sync_bufs.extend([self.encoder.aux_blackout_ridge_w, self.encoder.aux_blackout_active])
        if hasattr(self.encoder, "aux_stereo_basis"):
            sync_bufs.extend(
                [self.encoder.aux_stereo_basis, self.encoder.aux_stereo_scale, self.encoder.aux_stereo_active]
            )
        if self.belief_filter is not None and self.belief_filter.camera_obs_mask is not None:
            sync_bufs.append(self.belief_filter.camera_obs_mask)
        for buf in sync_bufs:
            dist.broadcast(buf, src=0)
        d_c = int(self.active_ctrl_dim.item())
        d_w = int(self.active_world_dim.item())
        self._last_ctc_rank = max(0, d_w - d_c)

    @torch.no_grad()
    def _update_aux_camera_clean_subspaces(
        self,
        a_tr0: Tensor,
        row_mask: Tensor | None,
        *,
        task_ids: Tensor | None = None,
        force_refresh: bool = False,
        step_idx: int = 0,
    ) -> None:
        """Prune holonomic shadows & clutter on auxiliary cameras (`c >= 1`) and extract complementary 3D stereo modes."""
        if (
            not self.training
            or not self.encoder.multi_cam_belief
            or self.encoder.cam_heads is None
        ):
            return
        prim0_raw = self.encoder._cached_prim_xy_curr
        prim1_raw = self.encoder._cached_prim_xy_next
        aux0_list = self.encoder._cached_aux_xy_curr
        aux1_list = self.encoder._cached_aux_xy_next
        if aux0_list is None or aux1_list is None or len(aux0_list) != len(aux1_list):
            return
        if aux0_list[0].shape[0] != a_tr0.shape[0] or aux1_list[0].shape[0] != a_tr0.shape[0]:
            return
        has_prim = (
            prim0_raw is not None
            and prim1_raw is not None
            and prim0_raw.shape[0] == a_tr0.shape[0]
            and prim1_raw.shape[0] == a_tr0.shape[0]
        )

        win_cap = max(256, int(self.config.ctc_window_size))
        stereo_updated = False
        prev_comp_before = self._active_stereo_comp_rank()
        for c_i in range(len(aux0_list)):
            hc0 = aux0_list[c_i]
            hc1 = aux1_list[c_i]
            hp0 = prim0_raw if has_prim and prim0_raw is not None else hc0
            hp1 = prim1_raw if has_prim and prim1_raw is not None else hc1
            ac0 = a_tr0.detach()
            tc0 = (
                task_ids.detach().reshape(-1).to(device=hc0.device, dtype=torch.long)
                if (task_ids is not None and int(task_ids.numel()) == hc0.shape[0])
                else torch.zeros((hc0.shape[0],), device=hc0.device, dtype=torch.long)
            )
            if row_mask is not None and row_mask.shape[0] == hc0.shape[0]:
                hc0, ac0, hc1 = hc0[row_mask], ac0[row_mask], hc1[row_mask]
                hp0, hp1 = hp0[row_mask], hp1[row_mask]
                tc0 = tc0[row_mask]
            if hc0.shape[0] < 12:
                continue
            prev_w = self._aux_ctc_windows[c_i]
            if prev_w is None:
                wp0, w0, wa, wp1, w1, wtid = hp0, hc0, ac0, hp1, hc1, tc0
            else:
                wp0 = torch.cat([prev_w[0], hp0], dim=0)[-win_cap:]
                w0 = torch.cat([prev_w[1], hc0], dim=0)[-win_cap:]
                wa = torch.cat([prev_w[2], ac0], dim=0)[-win_cap:]
                wp1 = torch.cat([prev_w[3], hp1], dim=0)[-win_cap:]
                w1 = torch.cat([prev_w[4], hc1], dim=0)[-win_cap:]
                wtid = torch.cat([prev_w[5], tc0], dim=0)[-win_cap:]
            self._aux_ctc_windows[c_i] = (wp0, w0, wa, wp1, w1, wtid)

            xy_d = int(w0.shape[1])
            min_need = max(64, 3 * xy_d)
            if w0.shape[0] < min_need:
                continue
            if not force_refresh and (step_idx % 12 != 0) and step_idx not in (0, 4, 8):
                continue
            sp_ch = int(self.config.spatial_channels)
            lock_s = int(self.config.subspace_lock_steps)
            prim_can_update = (
                c_i == 0
                and has_prim
                and hasattr(self.encoder, "prim_cam_proj")
                and not bool(self.proj_locked.item())
                and not force_refresh
                and (lock_s <= 0 or step_idx <= max(16, lock_s - 36))
            )
            if prim_can_update:
                prim_stem_frozen = (
                    self.encoder.cam_conv_backbones is not None
                    and self.encoder.cam_token_filters is not None
                    and len(self.encoder.cam_conv_backbones) >= 1
                    and not any(p.requires_grad for p in self.encoder.cam_conv_backbones[0].parameters())
                    and not any(p.requires_grad for p in self.encoder.cam_token_filters[0].parameters())
                )
                if self.encoder.dinov2 is None and xy_d == 2 * sp_ch and sp_ch >= 4 and prim_stem_frozen:
                    proj_p0 = self._select_clean_spatial_keypoint_projector(
                        wp0, wa, wp1, sp_ch=sp_ch, task_ids=wtid
                    )
                    self.encoder.prim_cam_proj.copy_(
                        torch.eye(self.encoder.cam_feat_dim, device=wp0.device, dtype=torch.float32)
                    )
                    self.encoder.prim_cam_proj[:xy_d, :xy_d].copy_(proj_p0)
                    self.encoder.prim_cam_mean.zero_()
                    self.encoder.prim_cam_mean[:xy_d].copy_(wp0.mean(dim=0))
            aux_stem_frozen = (
                self.encoder.cam_conv_backbones is not None
                and self.encoder.cam_token_filters is not None
                and c_i + 1 < len(self.encoder.cam_conv_backbones)
                and not any(p.requires_grad for p in self.encoder.cam_conv_backbones[c_i + 1].parameters())
                and not any(p.requires_grad for p in self.encoder.cam_token_filters[c_i + 1].parameters())
            )
            if self.encoder.dinov2 is None and xy_d == 2 * sp_ch and sp_ch >= 4 and aux_stem_frozen:
                proj_mat = self._select_clean_spatial_keypoint_projector(
                    w0, wa, w1, sp_ch=sp_ch, task_ids=wtid
                )
                self.encoder.aux_cam_proj[c_i].copy_(
                    torch.eye(self.encoder.cam_feat_dim, device=w0.device, dtype=torch.float32)
                )
                self.encoder.aux_cam_proj[c_i, :xy_d, :xy_d].copy_(proj_mat)
                self.encoder.aux_cam_mean[c_i].zero_()
                self.encoder.aux_cam_mean[c_i, :xy_d].copy_(w0.mean(dim=0))
            elif aux_stem_frozen or not bool(getattr(self.config, "selective_bilinear_nullspace_quench", False)):
                u_wc_raw, _, _, _ = infer_contact_transitive_subspace(
                    w0,
                    wa,
                    w1,
                    horizon=self.config.gramreg_horizon,
                    fisher_wachter_safety=self.config.fisher_wachter_safety,
                    impulse_cca_safety=self.config.impulse_cca_safety,
                    min_contact_event_fraction=self.config.min_contact_event_fraction,
                    obs_mp_safety=self.config.obs_mp_safety,
                    ctc_quench_deadzone=False,
                )
                u_wc = u_wc_raw.to(device=w0.device, dtype=torch.float32)
                if u_wc.shape[1] >= 1:
                    self.encoder.aux_cam_proj[c_i].copy_(
                        torch.eye(self.encoder.cam_feat_dim, device=w0.device, dtype=torch.float32)
                    )
                    self.encoder.aux_cam_proj[c_i, :xy_d, :xy_d].copy_(u_wc @ u_wc.T)
                    self.encoder.aux_cam_mean[c_i].zero_()
                    self.encoder.aux_cam_mean[c_i, :xy_d].copy_(w0.mean(dim=0))

            #Theorem 16: Extract orthogonal complementary 3D control modes U_{aux \ primary} on clean auxiliary features
            if (
                has_prim
                and self.encoder.stereo_comp_dim > 0
                and self.encoder.aux_stereo_heads is None
                and c_i < len(self.encoder._aux_stereo_slots)
            ):
                s0, s1 = self.encoder._aux_stereo_slots[c_i]
                slot_cap = max(0, s1 - s0)
                if slot_cap > 0:
                    mu_xy = self.encoder.aux_cam_mean[c_i, :xy_d].to(device=w0.device, dtype=w0.dtype)
                    pr_xy = self.encoder.aux_cam_proj[c_i, :xy_d, :xy_d].to(device=w0.device, dtype=w0.dtype)
                    w0_clean = (w0 - mu_xy) @ pr_xy
                    w1_clean = (w1 - mu_xy) @ pr_xy
                    if hasattr(self.encoder, "prim_cam_proj"):
                        mu_p_xy = self.encoder.prim_cam_mean[:xy_d].to(device=wp0.device, dtype=wp0.dtype)
                        pr_p_xy = self.encoder.prim_cam_proj[:xy_d, :xy_d].to(device=wp0.device, dtype=wp0.dtype)
                        wp0_in = (wp0 - mu_p_xy) @ pr_p_xy
                        wp1_in = (wp1 - mu_p_xy) @ pr_p_xy
                    else:
                        wp0_in, wp1_in = wp0, wp1
                    u_comp, sig_comp, comp_diag = infer_complementary_stereo_subspace(
                        wp0_in,
                        wp1_in,
                        w0_clean,
                        w1_clean,
                        wa,
                        max_complementary_dim=slot_cap,
                        horizon=self.config.gramreg_horizon,
                        task_ids=wtid,
                    )
                    k_comp = min(slot_cap, int(u_comp.shape[1]))
                    n_c_sub = min(k_comp, int(comp_diag.controllable_complementary_rank))
                    prev_act_mask = self.encoder.aux_stereo_active[c_i, s0:s1]
                    prev_k = int(prev_act_mask.sum().item())
                    prev_obs_cnt = sum(1 for sl in range(s0, s0 + prev_k) if sl in self._aux_stereo_obs_slots)
                    prev_c_cnt = prev_k - prev_obs_cnt
                    for sl in range(s0, s1):
                        self._aux_stereo_obs_slots.discard(sl)
                    for sl in range(s0 + n_c_sub, s0 + k_comp):
                        self._aux_stereo_obs_slots.add(sl)
                    if k_comp > 0 and prev_k == k_comp:
                        prev_u = self.encoder.aux_stereo_basis[c_i, :xy_d, s0 : s0 + k_comp].to(
                            device=u_comp.device, dtype=u_comp.dtype
                        )
                        if float(prev_u.norm().item()) > 1.0e-5:
                            if 0 < n_c_sub < k_comp and prev_c_cnt == n_c_sub:
                                uc_al, _ = align_subspace_procrustes(u_comp[:, :n_c_sub], prev_u[:, :n_c_sub])
                                uo_al, _ = align_subspace_procrustes(u_comp[:, n_c_sub:k_comp], prev_u[:, n_c_sub:k_comp])
                                u_comp_al = torch.cat([uc_al, uo_al], dim=1)
                            else:
                                u_comp_al, _ = align_subspace_procrustes(u_comp[:, :k_comp], prev_u)
                            # Recompute scale along aligned orthonormal columns
                            y_al = w0_clean.to(dtype=torch.float32) @ u_comp_al.to(dtype=torch.float32)
                            sig_comp = torch.sqrt(y_al.square().mean(dim=0) + 1.0e-6).clamp_min(1.0e-2)
                            u_comp = u_comp_al
                    self.encoder.aux_stereo_basis[c_i, :, s0:s1].zero_()
                    self.encoder.aux_stereo_scale[c_i, s0:s1].fill_(1.0)
                    self.encoder.aux_stereo_active[c_i, s0:s1].fill_(False)
                    if k_comp > 0:
                        self.encoder.aux_stereo_basis[c_i, :xy_d, s0 : s0 + k_comp].copy_(
                            u_comp[:, :k_comp].to(device=self.encoder.aux_stereo_basis.device, dtype=torch.float32)
                        )
                        self.encoder.aux_stereo_scale[c_i, s0 : s0 + k_comp].copy_(
                            sig_comp[:k_comp].to(device=self.encoder.aux_stereo_scale.device, dtype=torch.float32)
                        )
                        self.encoder.aux_stereo_active[c_i, s0 : s0 + k_comp].fill_(True)
                    stereo_updated = True

        if stereo_updated and bool(self.basis_initialized.item()):
            d_p = self.encoder.primary_latent_dim
            d_c_act = max(1, min(self.latent_dim, int(self.active_ctrl_dim.item())))
            d_w_act = max(d_c_act, min(self.latent_dim, int(self.active_world_dim.item())))
            c_mask = self.ctrl_basis_full[:d_p, :d_c_act].norm(dim=0) > 0.5
            w_mask = self.world_basis_full[:d_p, :d_w_act].norm(dim=0) > 0.5
            uc_p = self.ctrl_basis_full[:d_p, :d_c_act][:, c_mask].clone()
            uw_p = self.world_basis_full[:d_p, :d_w_act][:, w_mask].clone()
            if uc_p.shape[1] == 0:
                uc_p = torch.eye(d_p, device=self.ctrl_basis_full.device, dtype=torch.float32)[:, :1]
            if uw_p.shape[1] < uc_p.shape[1]:
                uw_p = uc_p.clone()
            d_c_p = int(uc_p.shape[1])
            d_w_p = int(uw_p.shape[1])
            self._compose_primary_and_stereo_bases(uc_p, uw_p, d_c_p, d_w_p)

    @torch.no_grad()
    def _select_clean_spatial_keypoint_projector(
        self,
        w0: Tensor,
        wa: Tensor,
        w1: Tensor,
        *,
        sp_ch: int,
        task_ids: Tensor | None = None,
    ) -> Tensor:
        """Select non-holonomic actuated + contact-transitive 2D `(x_k, y_k)` keypoints on oblique cameras."""
        n_n = int(w0.shape[0])
        dev = w0.device
        w0_f = w0.to(dtype=torch.float32)
        w1_f = w1.to(dtype=torch.float32)
        wa_f = wa.to(dtype=torch.float32)
        dh = w1_f - w0_f
        ones = torch.ones((n_n, 1), device=dev, dtype=torch.float32)

        def _ridge_solve(x_mat: Tensor, y_mat: Tensor, reg: float = 1.0e-5) -> Tensor:
            """SPD ridge solver avoiding CUDA `gels` rank-deficient NaN/Inf on collinear or border keypoints."""
            p_cols = int(x_mat.shape[1])
            scale = 1.0 / float(max(int(x_mat.shape[0]), 1))
            gram = (x_mat.T @ x_mat) * scale + reg * torch.eye(p_cols, device=x_mat.device, dtype=x_mat.dtype)
            rhs = (x_mat.T @ y_mat) * scale
            return torch.linalg.solve(gram, rhs)

        act_r2 = torch.zeros((sp_ch,), device=dev, dtype=torch.float32)
        const_jac_r2 = torch.zeros((sp_ch,), device=dev, dtype=torch.float32)
        pk_vars = torch.zeros((sp_ch,), device=dev, dtype=torch.float32)
        xa_only = torch.cat([wa_f, ones], dim=1)
        for k in range(sp_ch):
            pk0 = torch.stack([w0_f[:, k], w0_f[:, sp_ch + k]], dim=1)
            yk = torch.stack([dh[:, k], dh[:, sp_ch + k]], dim=1)
            pk_vars[k] = (pk0 - pk0.mean(dim=0, keepdim=True)).square().mean()
            x0 = torch.cat([pk0, ones], dim=1)
            xa = torch.cat([pk0, wa_f, ones], dim=1)
            r0 = yk - x0 @ _ridge_solve(x0, yk)
            ra = yk - xa @ _ridge_solve(xa, yk)
            act_r2[k] = (1.0 - ra.square().sum() / (r0.square().sum() + 1.0e-8)).clamp_min(0.0)
            yk_c = yk - yk.mean(dim=0, keepdim=True)
            ry_a = yk - xa_only @ _ridge_solve(xa_only, yk)
            const_jac_r2[k] = (1.0 - ry_a.square().sum() / (yk_c.square().sum() + 1.0e-8)).clamp_min(0.0)

        amp_factor = (pk_vars / pk_vars.amax().clamp_min(1.0e-6)).clamp_min(0.04).sqrt()
        # Weight conditional responsiveness by constant-Jacobian kinematic straightness and spatial reach
        # so full-workspace physical robot links outrank compressed curved specular reflections!
        ctrl_score = act_r2 * (0.35 + 0.65 * const_jac_r2) * amp_factor

        mp_act = 6.0 * float(wa_f.shape[1]) / float(max(n_n, 1))
        ctrl_kps: list[int] = []
        for k in torch.argsort(ctrl_score, descending=True).tolist():
            if float(act_r2[k].item()) <= max(0.08, mp_act):
                continue
            pk = torch.stack([w0_f[:, k], w0_f[:, sp_ch + k]], dim=1)
            if ctrl_kps:
                c_pts = torch.cat([torch.stack([w0_f[:, c], w0_f[:, sp_ch + c]], dim=1) for c in ctrl_kps], dim=1)
                poly = [c_pts, c_pts.square()]
                for i in range(c_pts.shape[1]):
                    for j in range(i + 1, c_pts.shape[1]):
                        poly.append(c_pts[:, i : i + 1] * c_pts[:, j : j + 1])
                xp = torch.cat([*poly, ones], dim=1)
                pred_p = xp @ _ridge_solve(xp, pk)
                holo_r2 = 1.0 - (pk - pred_p).square().sum() / ((pk - pk.mean(dim=0)).square().sum() + 1.0e-8)
                if float(holo_r2.item()) > 0.35:
                    continue
            ctrl_kps.append(int(k))
        if not ctrl_kps:
            ctrl_kps = [int(torch.argmax(ctrl_score).item())]

        ctc_kps: list[int] = []
        max_ctc_kps = max(0, (int(self._last_ctc_rank) + 1) // 2)
        if max_ctc_kps > 0:
            c_all = torch.cat([torch.stack([w0_f[:, c], w0_f[:, sp_ch + c]], dim=1) for c in ctrl_kps], dim=1)
            dc_all = torch.cat([torch.stack([dh[:, c], dh[:, sp_ch + c]], dim=1) for c in ctrl_kps], dim=1)
            poly_c = torch.cat([c_all, c_all.square(), ones], dim=1)
            fisher_min = max(4.0, 5.5 * float(self.config.fisher_wachter_safety))
            imp_scale = max(1.5, 1.65 * float(self.config.impulse_cca_safety))
            cands: list[tuple[float, float, int]] = []
            for k in range(sp_ch):
                if k in ctrl_kps:
                    continue
                pk0 = torch.stack([w0_f[:, k], w0_f[:, sp_ch + k]], dim=1)
                pred_c = poly_c @ _ridge_solve(poly_c, pk0)
                holo_pos_r2 = 1.0 - (pk0 - pred_c).square().sum() / ((pk0 - pk0.mean(dim=0)).square().sum() + 1.0e-8)
                if float(holo_pos_r2.item()) > 0.25:
                    continue
                yk = torch.stack([dh[:, k], dh[:, sp_ch + k]], dim=1)
                x0 = torch.cat([pk0, ones], dim=1)
                x_imp = torch.cat([pk0, c_all, wa_f, dc_all, ones], dim=1)
                r0 = yk - x0 @ _ridge_solve(x0, yk)
                ri = yk - x_imp @ _ridge_solve(x_imp, yk)
                imp_r2 = float((1.0 - ri.square().sum() / (r0.square().sum() + 1.0e-8)).clamp_min(0.0).item())
                ss, _ = torch.sort(r0.square().sum(dim=-1))
                fisher = float((ss[int(0.85 * n_n) :].mean() / (ss[: max(1, int(0.60 * n_n))].mean() + 1.0e-7)).item())
                if imp_r2 > max(0.045, imp_scale * mp_act) and fisher > fisher_min:
                    cands.append((imp_r2 * math.log1p(fisher), imp_r2, int(k)))
            if cands:
                cands.sort(reverse=True)
                best_imp = max(c[1] for c in cands)
                ctc_kps = [c[2] for c in cands if c[1] >= 0.55 * best_imp][:max_ctc_kps]

        obs_kps: list[int] = []
        allow_obs_kps = (
            self.config.gramreg_mode == "kalman_minimal"
            or (len(ctc_kps) == 0 and int(self._last_ctc_rank) == 0)
            or self.encoder.stereo_comp_dim > 0
        )
        if allow_obs_kps:
            c_all_o = torch.cat([torch.stack([w0_f[:, c], w0_f[:, sp_ch + c]], dim=1) for c in ctrl_kps], dim=1)
            dc_all_o = torch.cat([torch.stack([dh[:, c], dh[:, sp_ch + c]], dim=1) for c in ctrl_kps], dim=1)
            vel_basis_o = torch.cat([dc_all_o, c_all_o * dc_all_o, ones], dim=1)
            poly_parts_o = [c_all_o, c_all_o.square()]
            for i in range(c_all_o.shape[1]):
                for j in range(i + 1, c_all_o.shape[1]):
                    poly_parts_o.append(c_all_o[:, i : i + 1] * c_all_o[:, j : j + 1])
            poly_co = torch.cat([*poly_parts_o, ones], dim=1)

            task_slices: list[Tensor | None] = [None]
            if task_ids is not None and int(task_ids.numel()) == n_n:
                tid_flat = task_ids.reshape(-1)
                valid_t = [
                    int(tv)
                    for tv in torch.unique(tid_flat, sorted=True).tolist()
                    if int((tid_flat == tv).sum().item()) >= 24
                ]
                if len(valid_t) >= 2:
                    task_slices = [tid_flat == tv for tv in valid_t]

            m_slices = len(task_slices)
            obs_cands: list[tuple[float, int]] = []
            for k in range(sp_ch):
                if k in ctrl_kps or k in ctc_kps:
                    continue
                pk0 = torch.stack([w0_f[:, k], w0_f[:, sp_ch + k]], dim=1)
                pk1 = torch.stack([w1_f[:, k], w1_f[:, sp_ch + k]], dim=1)
                yk_o = pk1 - pk0
                pred_co = poly_co @ _ridge_solve(poly_co, pk0, reg=1.0e-3)
                holo_pos_r2 = 1.0 - (pk0 - pred_co).square().sum() / ((pk0 - pk0.mean(dim=0)).square().sum() + 1.0e-8)
                pred_vo = vel_basis_o @ _ridge_solve(vel_basis_o, yk_o, reg=1.0e-3)
                holo_vel_r2 = 1.0 - (yk_o - pred_vo).square().sum() / ((yk_o - yk_o.mean(dim=0)).square().sum() + 1.0e-8)
                # Reject co-moving holonomic shadows/glare (holo_vel_r2 > 0.20 or holo_pos_r2 > 0.85) while
                # preserving static pre-contact targets that the arm approaches late in goal-directed demos!
                if float(holo_pos_r2.item()) > 0.85 or float(holo_vel_r2.item()) > 0.20:
                    continue

                pk0_c = pk0 - pk0.mean(dim=0, keepdim=True)
                pk1_c = pk1 - pk1.mean(dim=0, keepdim=True)
                persist_pk = float(
                    (pk0_c * pk1_c).sum().clamp_min(0.0).square().item()
                    / ((pk0_c.square().sum() * pk1_c.square().sum()).item() + 1.0e-8)
                )
                if persist_pk <= 0.35:
                    continue

                # Theorem 17.2: Evaluate per-task observability R^2 within each task slice so task-specific
                # manipulands are never diluted by (1/M)^2 across tasks that manipulate other objects!
                best_slice_margin = -1.0
                best_slice_r2 = 0.0
                for sl_mask in task_slices:
                    p_m = pk0 if sl_mask is None else pk0[sl_mask]
                    poly_m = poly_co if sl_mask is None else poly_co[sl_mask]
                    wa_m = wa_f if sl_mask is None else wa_f[sl_mask]
                    n_sm = int(p_m.shape[0])
                    ones_m = torch.ones((n_sm, 1), device=dev, dtype=torch.float32)
                    wa_res_m = wa_m - poly_m @ _ridge_solve(poly_m, wa_m, reg=1.0e-3)
                    wa_res_mc = wa_res_m - wa_res_m.mean(dim=0, keepdim=True)
                    wa_ss_m = wa_res_mc.square().sum(dim=0).clamp_min(1.0e-8)
                    x_pkm = torch.cat([p_m, ones_m], dim=1)
                    wa_hat_m = x_pkm @ _ridge_solve(x_pkm, wa_res_mc, reg=1.0e-3)
                    ax_r2_m = 1.0 - (wa_res_mc - wa_hat_m).square().sum(dim=0) / wa_ss_m
                    r2_m = float(ax_r2_m.amax().item())
                    fl_m = max(0.14 if m_slices == 1 else 0.16, (12.0 if m_slices == 1 else 15.0) * 2.0 / float(max(n_sm, 32)))
                    if r2_m - fl_m > best_slice_margin:
                        best_slice_margin = r2_m - fl_m
                        best_slice_r2 = r2_m
                if best_slice_margin > 0.0:
                    obs_cands.append((best_slice_r2, int(k)))
            if obs_cands:
                obs_cands.sort(reverse=True)
                best_obs = max(c[0] for c in obs_cands)
                max_obs = max(2 * m_slices, int(self.config.stereo_complementary_dims))
                obs_kps = [c[1] for c in obs_cands if c[0] >= 0.40 * best_obs][:max_obs]

        keep_mask = torch.zeros((2 * sp_ch,), device=dev, dtype=torch.float32)
        for k in [*ctrl_kps, *ctc_kps, *obs_kps]:
            keep_mask[k] = 1.0
            keep_mask[sp_ch + k] = 1.0
        return torch.diag(keep_mask)

    def _restore_persisted_ctc_anchors(self, feat_dim: int, device: torch.device) -> None:
        """Hydrate ContactTransitive/MultiTask anchor bases from persisted safetensors buffers after checkpoint load."""
        if not isinstance(self.gramreg, (ContactTransitiveGramReg, MultiTaskSharedActuatorGramReg)):
            return
        if self.prev_uc_anchor.shape[0] != feat_dim:
            return
        c_cols = int(self.prev_uc_cols.item())
        p_cols = int(self.prev_up_cols.item())
        if self.gramreg._prev_uc_src is None and c_cols > 0:
            self.gramreg._prev_uc_src = self.prev_uc_anchor[:, :c_cols].to(device=device, dtype=torch.float64).clone()
        if self.gramreg._prev_up_src is None and p_cols > 0:
            self.gramreg._prev_up_src = self.prev_up_anchor[:, :p_cols].to(device=device, dtype=torch.float64).clone()

    def _persist_ctc_anchors(self) -> None:
        """Save ContactTransitive/MultiTask Procrustes anchor bases into registered safetensors buffers."""
        if not isinstance(self.gramreg, (ContactTransitiveGramReg, MultiTaskSharedActuatorGramReg)):
            return
        uc_s = self.gramreg._prev_uc_src
        up_s = self.gramreg._prev_up_src
        if uc_s is not None and uc_s.shape[0] == self.prev_uc_anchor.shape[0]:
            kc = min(int(uc_s.shape[1]), self.latent_dim)
            self.prev_uc_anchor.zero_()
            self.prev_uc_anchor[:, :kc].copy_(uc_s[:, :kc].detach().to(device=self.prev_uc_anchor.device, dtype=torch.float64))
            self.prev_uc_cols.fill_(kc)
        if up_s is not None and up_s.shape[0] == self.prev_up_anchor.shape[0]:
            kp = min(int(up_s.shape[1]), self.latent_dim)
            self.prev_up_anchor.zero_()
            self.prev_up_anchor[:, :kp].copy_(up_s[:, :kp].detach().to(device=self.prev_up_anchor.device, dtype=torch.float64))
            self.prev_up_cols.fill_(kp)

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict[str, Any]]:
        """Compute combined Contact-Switch Action-Chunk L1 + JEPA World-Model + GramReg training loss."""
        step_idx = int(self.train_step_count.item())
        if self.training:
            self.train_step_count.add_(1)
        self.encoder._cached_prim_xy_curr = None
        self.encoder._cached_prim_xy_next = None
        self.encoder._cached_aux_xy_curr = None
        self.encoder._cached_aux_xy_next = None

        z_curr, h_curr, cam_latents_curr, cam_gates_curr = self.encoder.encode_with_cameras(batch)
        act_dt = z_curr.dtype if z_curr.dtype.is_floating_point else torch.float32
        raw_act = batch[ACTION].to(device=z_curr.device, dtype=act_dt)
        if raw_act.ndim == 2:
            target_chunk = raw_act.unsqueeze(1).expand(-1, self.config.chunk_size, -1)
        else:
            target_chunk = raw_act[:, : self.config.chunk_size, :]
            if target_chunk.shape[1] < self.config.chunk_size:
                pad_n = self.config.chunk_size - target_chunk.shape[1]
                target_chunk = torch.cat([target_chunk, target_chunk[:, -1:, :].expand(-1, pad_n, -1)], dim=1)

        a_first = target_chunk[:, 0, :]

        # World-model transition loss + GramReg
        z_tr0, a_tr0, z_tr1, h_tr0, h_tr1, has_real_next = self._extract_transition_targets(
            batch, z_curr, h_curr, a_first
        )

        d_prim = self.encoder.primary_latent_dim
        if has_real_next:
            # Route world-model / IDM gradients into upstream visual tokens while isolating the linear
            # projector W_proj strictly to GramReg once active (preventing IDM from re-injecting shadows).
            z_proj0_det = self.encoder.projector(h_tr0.detach())
            z_proj1_det = self.encoder.projector(h_tr1.detach())
            if z_tr0.shape[0] >= 12 and step_idx >= int(self.config.gramreg_warmup_steps):
                z_wm0_prim = (z_tr0[:, :d_prim] - z_proj0_det) + z_proj0_det.detach()
                z_wm1_prim = (z_tr1[:, :d_prim] - z_proj1_det) + z_proj1_det.detach()
                if self.encoder.stereo_comp_dim > 0:
                    z_wm0 = torch.cat([z_wm0_prim, z_tr0[:, d_prim:]], dim=-1)
                    z_wm1 = torch.cat([z_wm1_prim, z_tr1[:, d_prim:]], dim=-1)
                else:
                    z_wm0, z_wm1 = z_wm0_prim, z_wm1_prim
            else:
                z_wm0, z_wm1 = z_tr0, z_tr1

            z_pred = self.predictor(z_wm0, a_tr0)
            loss_pred = F.mse_loss(z_pred, z_wm1)
            w_prag = float(self.config.prag_weight)
            idm_dt = next(self.idm_head.parameters()).dtype
            with torch.amp.autocast(device_type=z_wm0.device.type, enabled=False):
                z0_orag = z_wm0.to(dtype=idm_dt)
                z1_orag = z_wm1.to(dtype=idm_dt)
                atr_f = a_tr0.to(dtype=torch.float32)
                a_idm = self.idm_head(torch.cat([z0_orag, z1_orag - z0_orag], dim=-1)).to(dtype=torch.float32)
                loss_orag = F.mse_loss(a_idm, atr_f)
                if w_prag > 0.0:
                    z0_p = self.project_to_world_subspace(z_wm0.detach()).to(dtype=idm_dt)
                    zp_p = self.project_to_world_subspace(z_pred).to(dtype=idm_dt)
                    a_prag = self.idm_head(torch.cat([z0_p, zp_p - z0_p], dim=-1)).to(dtype=torch.float32)
                    loss_prag = F.mse_loss(a_prag, atr_f)
                    loss_idm = (1.0 - w_prag) * loss_orag + w_prag * loss_prag
                else:
                    loss_prag = loss_orag.new_zeros(())
                    loss_idm = loss_orag

            if z_tr0.shape[0] >= 12 and step_idx >= int(self.config.gramreg_warmup_steps):
                if bool(self.proj_locked.item()):
                    w_l = self.locked_proj_weight.to(device=z_proj0_det.device, dtype=z_proj0_det.dtype)
                    b_l = self.locked_proj_bias.to(device=z_proj0_det.device, dtype=z_proj0_det.dtype)
                    z_lock0 = F.linear(h_tr0.detach(), w_l, b_l)
                    z_lock1 = F.linear(h_tr1.detach(), w_l, b_l)
                    loss_gram = 0.5 * (F.mse_loss(z_proj0_det, z_lock0) + F.mse_loss(z_proj1_det, z_lock1))
                    ctrl_rk = int(self.active_ctrl_dim.item())
                    ctc_rk = self._last_ctc_rank
                    world_rk = int(self.active_world_dim.item())
                    holo_rk = self._last_holo_pruned
                elif bool(self.world_basis_locked.item()):
                    z_proj0_full = (
                        torch.cat(
                            [
                                z_proj0_det,
                                torch.zeros(
                                    (z_proj0_det.shape[0], self.encoder.stereo_comp_dim),
                                    device=z_proj0_det.device,
                                    dtype=z_proj0_det.dtype,
                                ),
                            ],
                            dim=-1,
                        )
                        if self.encoder.stereo_comp_dim > 0
                        else z_proj0_det
                    )
                    z_proj0_w = self.project_to_world_subspace(z_proj0_full)[:, :d_prim]
                    p_perp0 = z_proj0_det - z_proj0_w
                    loss_null_lock = float(self.config.nullspace_weight) * p_perp0.square().mean()
                    # Anchor active primary U_world coordinates against AdamW weight-decay shrinkage
                    uw_full = self.world_basis.to(device=z_proj0_det.device, dtype=z_proj0_det.dtype)
                    uw_prim_block = uw_full[:d_prim, :]
                    prim_col_mask = uw_prim_block.square().sum(dim=0) > 0.5
                    if bool(prim_col_mask.any().item()) and int(z_proj0_det.shape[0]) >= 2:
                        coords_w = z_proj0_det @ uw_prim_block[:, prim_col_mask]
                        var_w = coords_w.var(dim=0, unbiased=False)
                        loss_var_floor = F.relu(float(self.config.min_var_per_ctrl_dim) - var_w).mean()
                    else:
                        loss_var_floor = loss_null_lock.new_zeros(())
                    loss_gram = loss_null_lock + loss_var_floor
                    ctrl_rk = int(self.active_ctrl_dim.item())
                    ctc_rk = self._last_ctc_rank
                    world_rk = int(self.active_world_dim.item())
                    holo_rk = self._last_holo_pruned
                else:
                    hk0, hk1 = self._gramreg_pre_features(h_tr0, h_tr1)
                    hk0_d, hk1_d = hk0.detach(), hk1.detach()
                    self._restore_persisted_ctc_anchors(int(hk0_d.shape[1]), hk0_d.device)
                    z_proj0, z_proj1 = z_proj0_det, z_proj1_det
                    z_g0, a_g0, z_g1, h_g0, h_g1 = z_proj0, a_tr0, z_proj1, hk0_d, hk1_d
                    gram_row_mask: Tensor | None = None
                    # 1. Explicit play mask (`is_play`) isolates exploratory play rows when mixed with demos.
                    # 2. Otherwise, if `pad.time.action` / `action_is_pad` marks LeRobot end-of-episode tail
                    #    padding frames, EXCLUDE step-0 padded rows so zero-action tail padding never corrupts GramReg!
                    if "is_play" in batch and batch["is_play"].shape[0] == z_tr0.shape[0]:
                        play_m = batch["is_play"].reshape(-1).to(dtype=torch.bool)
                        if int(play_m.sum().item()) >= 16:
                            z_g0, a_g0, z_g1 = z_proj0[play_m], a_tr0[play_m], z_proj1[play_m]
                            h_g0, h_g1 = hk0_d[play_m], hk1_d[play_m]
                            gram_row_mask = play_m
                    else:
                        p_key = (
                            "pad.time.action"
                            if "pad.time.action" in batch
                            else ("action_is_pad" if "action_is_pad" in batch else None)
                        )
                        if p_key is not None and batch[p_key].shape[0] == z_tr0.shape[0]:
                            pad_t = batch[p_key]
                            step0_padded = pad_t[:, 0].to(dtype=torch.bool) if pad_t.ndim >= 2 else pad_t.to(dtype=torch.bool)
                            valid_tr = ~step0_padded
                            if int(valid_tr.sum().item()) >= 12:
                                z_g0, a_g0, z_g1 = z_proj0[valid_tr], a_tr0[valid_tr], z_proj1[valid_tr]
                                h_g0, h_g1 = hk0_d[valid_tr], hk1_d[valid_tr]
                                gram_row_mask = valid_tr

                    tids_tr = (
                        self._cached_tr_task_ids
                        if (self._cached_tr_task_ids is not None and self._cached_tr_task_ids.shape[0] == z_tr0.shape[0])
                        else self._extract_task_ids(batch, z_tr0.shape[0], z_tr0.device)
                    )
                    tids_g0 = tids_tr[gram_row_mask] if gram_row_mask is not None else tids_tr

                    if isinstance(self.gramreg, (ContactTransitiveGramReg, MultiTaskSharedActuatorGramReg)):
                        ddp_window_updated = False
                        if self._is_ddp_active() and self.gramreg.window_size > 0:
                            ddp_window_updated = self._ddp_sync_gramreg_window(h_g0, a_g0, h_g1, tids_g0)
                        saved_uc = self.gramreg._prev_uc_src
                        saved_up = self.gramreg._prev_up_src
                        if isinstance(self.gramreg, MultiTaskSharedActuatorGramReg):
                            loss_gram = self.gramreg(
                                z_g0,
                                a_g0,
                                z_g1,
                                task_ids=tids_g0,
                                h_t=h_g0,
                                h_next=h_g1,
                                update_window=(not ddp_window_updated),
                            )
                        else:
                            loss_gram = self.gramreg(
                                z_g0,
                                a_g0,
                                z_g1,
                                h_t=h_g0,
                                h_next=h_g1,
                                update_window=(not ddp_window_updated),
                            )
                        # Preserve canonical Procrustes sign memory across transient 1-2 step passive-rank dips
                        cur_uc = self.gramreg._prev_uc_src
                        cur_up = self.gramreg._prev_up_src
                        if (
                            self.training
                            and self._rank_dip_streak < 3
                            and saved_up is not None
                            and cur_up is not None
                            and cur_uc is not None
                            and cur_up.shape[0] == saved_up.shape[0]
                            and 0 < (saved_up.shape[1] - cur_up.shape[1]) <= 2
                        ):
                            with torch.no_grad():
                                k_cur = int(cur_up.shape[1])
                                tail = saved_up[:, k_cur:].to(device=cur_up.device, dtype=cur_up.dtype)
                                occ = torch.cat([cur_uc, cur_up], dim=1) if k_cur > 0 else cur_uc
                                tail = tail - occ @ (occ.T @ tail)
                                if tail.shape[1] > 0 and float(tail.norm().item()) > 1.0e-6:
                                    q_tail, r_tail = torch.linalg.qr(tail)
                                    sgn_r = torch.where(
                                        torch.diagonal(r_tail) >= 0.0,
                                        torch.ones_like(torch.diagonal(r_tail)),
                                        -torch.ones_like(torch.diagonal(r_tail)),
                                    )
                                    q_tail = q_tail * sgn_r.unsqueeze(0)
                                    self.gramreg._prev_up_src = (
                                        torch.cat([cur_up, q_tail], dim=1) if k_cur > 0 else q_tail
                                    )
                    else:
                        loss_gram = self.gramreg(z_g0, a_g0, z_g1, h_t=h_g0)
                    if self.training:
                        ctrl_rk, ctc_rk, world_rk, holo_rk = self._refresh_subspace_buffers(
                            z_g0.detach(), a_g0.detach(), z_g1.detach(), task_ids=tids_g0.detach()
                        )
                        self._persist_ctc_anchors()
                        lock_s = int(self.config.subspace_lock_steps)
                        diag_ctc = self.gramreg.last_diagnostics if isinstance(self.gramreg, ContactTransitiveGramReg) else None
                        zero_contact_confirmed = (
                            self.config.gramreg_mode == "auto"
                            and diag_ctc is not None
                            and ctc_rk == 0
                            and float(diag_ctc.max_fisher_contact_ratio) <= float(diag_ctc.fisher_wachter_threshold)
                        )
                        will_lock = (
                            lock_s > 0
                            and step_idx >= lock_s
                            and (
                                (
                                    self._rank_dip_streak == 0
                                    and (
                                        ctc_rk >= ctrl_rk
                                        or (isinstance(self.gramreg, MultiTaskSharedActuatorGramReg) and ctc_rk >= 1)
                                        or self.config.gramreg_mode not in ("contact_transitive", "multitask_sim2wild", "auto")
                                        or zero_contact_confirmed
                                    )
                                )
                                or step_idx >= lock_s + 96
                            )
                        )
                        self._update_aux_camera_clean_subspaces(
                            a_tr0, gram_row_mask, task_ids=tids_tr, force_refresh=will_lock, step_idx=step_idx
                        )
                        if will_lock:
                            self.locked_proj_weight.copy_(self.encoder.projector.weight.detach())
                            self.locked_proj_bias.copy_(self.encoder.projector.bias.detach())
                            self.proj_locked.fill_(True)
                        self._sync_ddp_subspace_buffers()
                        ctrl_rk = int(self.active_ctrl_dim.item())
                        world_rk = int(self.active_world_dim.item())
                        ctc_rk = self._last_ctc_rank
                    else:
                        ctrl_rk = int(self.active_ctrl_dim.item())
                        ctc_rk = self._last_ctc_rank
                        world_rk = int(self.active_world_dim.item())
                        holo_rk = self._last_holo_pruned
            else:
                loss_gram = 0.05 * z_tr0.square().mean()
                ctrl_rk = int(self.active_ctrl_dim.item())
                ctc_rk = self._last_ctc_rank
                world_rk = int(self.active_world_dim.item())
                holo_rk = self._last_holo_pruned
        else:
            # Shuffled single-frame chunk batch fallback: multi-step predictor-IDM cycle consistency
            z_step1 = self.predictor(z_curr, a_first)
            w_prag_fb = float(self.config.prag_weight)
            idm_dt_fb = next(self.idm_head.parameters()).dtype
            with torch.amp.autocast(device_type=z_curr.device.type, enabled=False):
                atr_fb = a_first.to(dtype=torch.float32)
                zc_fb = z_curr.to(dtype=idm_dt_fb)
                zs1_fb = z_step1.to(dtype=idm_dt_fb)
                a_rec_orag = self.idm_head(torch.cat([zc_fb, zs1_fb - zc_fb], dim=-1)).to(dtype=torch.float32)
                l_orag_fb = F.mse_loss(a_rec_orag, atr_fb)
                if w_prag_fb > 0.0:
                    z0_p_fb = self.project_to_world_subspace(z_curr.detach()).to(dtype=idm_dt_fb)
                    zp_p_fb = self.project_to_world_subspace(z_step1).to(dtype=idm_dt_fb)
                    a_rec_prag = self.idm_head(torch.cat([z0_p_fb, zp_p_fb - z0_p_fb], dim=-1)).to(dtype=torch.float32)
                    l_prag_fb = F.mse_loss(a_rec_prag, atr_fb)
                    loss_idm = (1.0 - w_prag_fb) * l_orag_fb + w_prag_fb * l_prag_fb
                    loss_prag = l_prag_fb.detach()
                else:
                    loss_idm = l_orag_fb
                    loss_prag = l_orag_fb.new_zeros(())
            loss_pred = 1.0e-2 * (z_step1 - z_curr.detach()).square().mean()
            if z_curr.shape[0] >= 12:
                hk0, _ = self._gramreg_pre_features(h_curr, h_curr)
                if isinstance(self.gramreg, MultiTaskSharedActuatorGramReg):
                    tids_shuf = self._extract_task_ids(batch, z_curr.shape[0], z_curr.device)
                    loss_gram = self.gramreg(
                        z_curr[:, :d_prim], a_first, z_step1[:, :d_prim], task_ids=tids_shuf, h_t=hk0
                    )
                else:
                    loss_gram = self.gramreg(z_curr[:, :d_prim], a_first, z_step1[:, :d_prim], h_t=hk0)
            else:
                loss_gram = 1.0e-2 * z_curr[:, :d_prim].square().mean()
            ctrl_rk = int(self.active_ctrl_dim.item())
            ctc_rk = self._last_ctc_rank
            world_rk = int(self.active_world_dim.item())
            holo_rk = self._last_holo_pruned

        # Project visual z_curr through P_world = U_world @ U_world.T. Once the causal world basis is
        # initialized (post-warmup), detach z_world into chunk_head so imitation-learning task shortcuts
        # cannot re-inject holonomic cast shadows into the world-model projector!
        z_world = self.project_to_world_subspace(z_curr)
        z_vel_head: Tensor | None = None
        loss_belief = torch.zeros((), device=z_curr.device, dtype=z_curr.dtype)

        if self.belief_filter is not None and cam_latents_curr is not None and cam_gates_curr is not None:
            u_w_opt = self._active_world_basis_or_none(z_curr.device, z_curr.dtype)
            z_world_target = (z_world if bool(self.basis_initialized.item()) else z_curr).detach()

            # 1. Align auxiliary camera heads (c >= 1) onto Camera 0's canonical primary U_world coordinates
            #    while preserving Camera c's orthogonal complementary 3D stereo coordinates [d_prim:]!
            loss_cam_align = torch.zeros((), device=z_curr.device, dtype=z_curr.dtype)
            if self.encoder.cam_heads is not None and cam_latents_curr.shape[1] > 1:
                n_aux = cam_latents_curr.shape[1] - 1
                for c_i in range(1, cam_latents_curr.shape[1]):
                    zc_w = self.project_to_world_subspace(cam_latents_curr[:, c_i])[:, :d_prim]
                    g_ci = (cam_gates_curr[:, c_i : c_i + 1] * (cam_gates_curr[:, 0:1] > 0.0).to(dtype=z_curr.dtype)).detach()
                    denom_ci = (g_ci.sum() * zc_w.shape[-1]).clamp_min(1.0)
                    loss_cam_align = (
                        loss_cam_align + ((zc_w - z_world_target[:, :d_prim]).square() * g_ci).sum() / denom_ci
                    )
                loss_cam_align = loss_cam_align / float(n_aux)

            # Detach Camera 0 and self-targeted complementary stereo slices [d_prim:] inside belief calibration:
            # differentiating ||(1-b)*w_prior + b*z_target - sg(z_target)||^2 w.r.t. z_target causes concave blow-up!
            if cam_latents_curr.shape[1] > 1:
                if self.encoder.stereo_comp_dim > 0:
                    aux_cal = torch.cat(
                        [cam_latents_curr[:, 1:, :d_prim], cam_latents_curr[:, 1:, d_prim:].detach()],
                        dim=-1,
                    )
                else:
                    aux_cal = cam_latents_curr[:, 1:]
                cam_lat_cal = torch.cat([cam_latents_curr[:, :1].detach(), aux_cal], dim=1)
            else:
                cam_lat_cal = cam_latents_curr.detach()

            # Detach canonical U_world observations before action-chunk conditioning once basis is initialized
            # (or scale through chunk_encoder_grad_scale in [0, 1] since fuse_single_step projects through U_world).
            enc_g = float(max(0.0, min(1.0, getattr(self.config, "chunk_encoder_grad_scale", 0.0))))
            if self.training and bool(self.basis_initialized.item()):
                if enc_g <= 0.0:
                    cam_lat_for_head = cam_latents_curr.detach()
                elif self.encoder.aux_stereo_heads is not None and cam_latents_curr.shape[1] > 1:
                    # Prevent 0.5*(z_0 + z_1_surr) co-adaptation: train cam_0 [:d_prim] and cam_1 [d_prim:] live,
                    # while keeping cam_1 [:d_prim] trained strictly as an unbiased UpBlk surrogate via loss_cam_align!
                    c0_live = enc_g * cam_latents_curr[:, :1, :] + (1.0 - enc_g) * cam_latents_curr[:, :1, :].detach()
                    c_aux_surr = cam_latents_curr[:, 1:, :d_prim].detach()
                    c_aux_st = enc_g * cam_latents_curr[:, 1:, d_prim:] + (1.0 - enc_g) * cam_latents_curr[:, 1:, d_prim:].detach()
                    cam_lat_for_head = torch.cat([c0_live, torch.cat([c_aux_surr, c_aux_st], dim=-1)], dim=1)
                else:
                    cam_lat_for_head = enc_g * cam_latents_curr + (1.0 - enc_g) * cam_latents_curr.detach()
            else:
                cam_lat_for_head = cam_latents_curr
            drop_ready = step_idx >= max(int(self.config.gramreg_warmup_steps), int(self.config.subspace_lock_steps))

            # 2. Causal belief & velocity fusion (with optional prev.observation.* or contiguous transition history)
            has_prev_obs = any(k.startswith("prev.observation.") for k in batch) and ("prev.action" in batch)
            if has_prev_obs:
                _, _, cam_lat_prev, cam_gates_prev = self.encoder.encode_with_cameras(batch, key_prefix="prev.")
                assert cam_lat_prev is not None and cam_gates_prev is not None
                w_prev_b, _, _ = self.belief_filter.fuse_single_step(
                    cam_lat_prev.detach(),
                    cam_gates_prev.detach(),
                    w_prior=None,
                    world_basis=u_w_opt,
                )
                prev_act = batch["prev.action"].to(device=z_curr.device, dtype=z_curr.dtype)
                if prev_act.ndim == 3:
                    prev_act = prev_act[:, 0, :]
                w_prior_curr = self.project_to_world_subspace(self.predictor(w_prev_b.detach(), prev_act))
                prev_pad_mask = (
                    batch["prev_is_pad"].reshape(-1).to(device=z_curr.device, dtype=torch.bool)
                    if "prev_is_pad" in batch
                    else torch.zeros((z_curr.shape[0],), device=z_curr.device, dtype=torch.bool)
                )
                valid_prev_col = (~prev_pad_mask).unsqueeze(-1)

                gates_occ_cal = self._sample_training_occlusion_gates(cam_gates_curr, allow_total_blackout=True)
                w_cal_prior, _, _ = self.belief_filter.fuse_single_step(
                    cam_lat_cal,
                    gates_occ_cal,
                    w_prior=w_prior_curr,
                    w_prev=w_prev_b.detach(),
                    world_basis=u_w_opt,
                )
                gates_noprior_cal = self._sample_training_occlusion_gates(cam_gates_curr, allow_total_blackout=False)
                w_cal_noprior, _, _ = self.belief_filter.fuse_single_step(
                    cam_lat_cal,
                    gates_noprior_cal,
                    w_prior=None,
                    world_basis=u_w_opt,
                )
                w_cal_eff = torch.where(valid_prev_col, w_cal_prior, w_cal_noprior) + 0.0 * torch.nan_to_num(
                    w_cal_prior, nan=0.0, posinf=0.0, neginf=0.0
                )
                loss_belief = (
                    F.mse_loss(w_cal_eff, z_world_target)
                    + 0.35 * F.mse_loss(w_cal_noprior, z_world_target)
                    + 1.8 * loss_cam_align
                )

                head_drop_scale = 0.85 if enc_g > 0.0 else 0.35
                gates_head = (
                    self._sample_training_occlusion_gates(
                        cam_gates_curr, allow_total_blackout=False, prob_scale=head_drop_scale
                    )
                    if drop_ready
                    else cam_gates_curr
                )
                w_curr_prior, vel_curr_prior, _ = self.belief_filter.fuse_single_step(
                    cam_lat_for_head,
                    gates_head.detach(),
                    w_prior=w_prior_curr.detach(),
                    w_prev=w_prev_b.detach(),
                    world_basis=u_w_opt,
                )
                w_curr_noprior, _, _ = self.belief_filter.fuse_single_step(
                    cam_lat_for_head,
                    gates_head.detach(),
                    w_prior=None,
                    world_basis=u_w_opt,
                )
                lp_gate_tr = float(getattr(self.config, "belief_live_passthrough_gate", 0.0))
                if lp_gate_tr > 0.0 and int(gates_head.shape[0]) > 0:
                    all_live_tr = gates_head.detach().amin(dim=-1, keepdim=True) >= lp_gate_tr
                    if self.encoder.aux_stereo_heads is not None:
                        z_canon_tr = self.project_to_world_subspace(
                            enc_g * z_curr + (1.0 - enc_g) * z_curr.detach()
                            if (self.training and bool(self.basis_initialized.item()))
                            else z_curr
                        )
                        z_base_tr = torch.where(valid_prev_col, w_curr_prior, w_curr_noprior)
                        z_vis_head = torch.where(all_live_tr, z_canon_tr, z_base_tr)
                    else:
                        use_prior_col = valid_prev_col & (~all_live_tr)
                        z_vis_head = torch.where(use_prior_col, w_curr_prior, w_curr_noprior)
                else:
                    z_vis_head = torch.where(valid_prev_col, w_curr_prior, w_curr_noprior)
                z_vel_head = torch.where(valid_prev_col, vel_curr_prior, torch.zeros_like(vel_curr_prior))
            else:
                # Calibrate prior & camera precisions on (t -> t+1) when next.* exists, or zero-action self-prior on Layout B
                if has_real_next and any(k.startswith("next.observation.") for k in batch):
                    _, _, cam_lat_next, cam_gates_next = self.encoder.encode_with_cameras(batch, key_prefix="next.")
                    assert cam_lat_next is not None and cam_gates_next is not None
                    if cam_lat_next.shape[1] > 1:
                        if self.encoder.stereo_comp_dim > 0:
                            aux_next_cal = torch.cat(
                                [cam_lat_next[:, 1:, :d_prim], cam_lat_next[:, 1:, d_prim:].detach()],
                                dim=-1,
                            )
                        else:
                            aux_next_cal = cam_lat_next[:, 1:]
                        cam_lat_next_cal = torch.cat([cam_lat_next[:, :1].detach(), aux_next_cal], dim=1)
                    else:
                        cam_lat_next_cal = cam_lat_next.detach()
                    w0_b, _, _ = self.belief_filter.fuse_single_step(
                        cam_lat_cal,
                        cam_gates_curr,
                        w_prior=None,
                        world_basis=u_w_opt,
                    )
                    w_prior_next = self.project_to_world_subspace(self.predictor(w0_b.detach(), a_first))
                    gates_next_occ = self._sample_training_occlusion_gates(cam_gates_next, allow_total_blackout=True)
                    w1_b, _, _ = self.belief_filter.fuse_single_step(
                        cam_lat_next_cal,
                        gates_next_occ,
                        w_prior=w_prior_next,
                        w_prev=w0_b.detach(),
                        world_basis=u_w_opt,
                    )
                    z1_target = self.project_to_world_subspace(z_tr1).detach()
                    loss_belief = F.mse_loss(w1_b, z1_target) + 0.5 * F.mse_loss(w0_b, z_world_target) + 2.5 * loss_cam_align
                else:
                    w_prior_self = self.project_to_world_subspace(
                        self.predictor(z_world_target, torch.zeros_like(a_first))
                    )
                    gates_occ_b = self._sample_training_occlusion_gates(cam_gates_curr, allow_total_blackout=False)
                    w0_b, _, _ = self.belief_filter.fuse_single_step(
                        cam_lat_cal,
                        gates_occ_b,
                        w_prior=w_prior_self,
                        world_basis=u_w_opt,
                    )
                    loss_belief = F.mse_loss(w0_b, z_world_target) + 2.5 * loss_cam_align

                gates_head = self._sample_training_occlusion_gates(cam_gates_curr, allow_total_blackout=False)
                w_head, vel_head, _ = self.belief_filter.fuse_single_step(
                    cam_lat_for_head,
                    gates_head,
                    w_prior=None,
                    world_basis=u_w_opt,
                )
                # Populate real incoming velocity on contiguous Layout C rows when available
                if "episode_index" in batch and "frame_index" in batch and z_curr.shape[0] >= 2:
                    ep = batch["episode_index"].reshape(-1)
                    fr = batch["frame_index"].reshape(-1)
                    contig = (ep[1:] == ep[:-1]) & ((fr[1:] - fr[:-1]) == 1)
                    vel_full = torch.zeros_like(w_head)
                    if bool(contig.any().item()):
                        vel_full[1:][contig] = self.project_to_world_subspace(
                            w_head[1:][contig].detach() - w_head[:-1][contig].detach()
                        )
                    vel_head = vel_full
                z_vis_head = w_head
                z_vel_head = vel_head
        else:
            enc_g_nb = float(max(0.0, min(1.0, getattr(self.config, "chunk_encoder_grad_scale", 0.0))))
            if self.training and not bool(self.basis_initialized.item()):
                z_vis_head = z_curr
            elif self.training and enc_g_nb > 0.0:
                z_vis_head = enc_g_nb * z_world + (1.0 - enc_g_nb) * z_world.detach()
            else:
                z_vis_head = z_world.detach() if self.training else z_world

        z_goal_fb = z_tr1.detach() if (has_real_next and z_tr1.shape == z_vis_head.shape) else None
        chunk_in = self._compose_chunk_head_input(z_vis_head, batch, z_vel=z_vel_head, z_goal_fallback=z_goal_fb)
        pad_key = "pad.time.action" if "pad.time.action" in batch else ("action_is_pad" if "action_is_pad" in batch else None)
        valid_mask: Tensor | None = None
        if pad_key is not None:
            pad_mask = batch[pad_key][:, : self.config.chunk_size]
            valid_mask = (~pad_mask).unsqueeze(-1).to(dtype=target_chunk.dtype)

        loss_reflow = torch.zeros((), device=z_curr.device, dtype=target_chunk.dtype)
        if self.flow_chunk_head is not None:
            loss_action = self.flow_chunk_head.flow_matching_loss(chunk_in, target_chunk, valid_mask=valid_mask)
            if self.reflow_distiller is not None:
                if float(self.config.reflow_distill_coeff) > 0.0:
                    k_rf = max(2, min(4, self.config.flow_num_branches))
                    with torch.no_grad():
                        rf_anchors = self.reflow_distiller.get_antipodal_anchors(
                            k_rf,
                            device=chunk_in.device,
                            dtype=chunk_in.dtype,
                        )
                        teacher_br = self.flow_chunk_head.sample_unsorted_branches(
                            chunk_in.detach(),
                            num_steps=self.config.reflow_teacher_steps,
                            num_branches=k_rf,
                            noise_scale=self.config.flow_inference_noise_scale,
                            init_anchors=rf_anchors,
                        )
                    u_w_rf = self._active_world_basis_or_none(z_vis_head.device, torch.float32)
                    if u_w_rf is not None:
                        u_w_rf = u_w_rf.clone()
                    step_mix = min(
                        float(self.config.reflow_teacher_mix),
                        0.05 + float(self.train_step_count.item()) / 400.0,
                    )
                    pred_dt = next(self.predictor.parameters()).dtype
                    idm_rf_dt = next(self.idm_head.parameters()).dtype
                    loss_reflow = self.reflow_distiller.distillation_loss(
                        chunk_in.detach(),
                        z_vis_head.detach(),
                        teacher_br,
                        lambda z_r, a_s: self.predictor(z_r.to(dtype=pred_dt), a_s.to(dtype=pred_dt)),
                        lambda z0, z1: self.idm_head(
                            torch.cat([z0.to(dtype=idm_rf_dt), (z1 - z0).to(dtype=idm_rf_dt)], dim=-1)
                        ),
                        target_chunk=target_chunk,
                        u_world=u_w_rf,
                        teacher_mix=step_mix,
                        valid_mask=valid_mask,
                    ).to(dtype=target_chunk.dtype)
                elif self.training:
                    loss_reflow = sum(
                        (0.0 * p.sum().to(dtype=target_chunk.dtype) for p in self.reflow_distiller.parameters()),
                        start=loss_reflow,
                    )
        else:
            assert self.chunk_head is not None
            pred_chunk, _, _, _ = self.chunk_head(chunk_in)
            abs_err = F.l1_loss(pred_chunk, target_chunk, reduction="none")
            if valid_mask is not None:
                denom = (valid_mask.sum() * abs_err.shape[-1]).clamp_min(1.0)
                loss_action = (abs_err * valid_mask).sum() / denom
            else:
                loss_action = abs_err.mean()

        total_loss = (
            self.config.action_chunk_coeff * loss_action
            + self.config.reflow_distill_coeff * loss_reflow
            + self.config.jepa_pred_coeff * loss_pred
            + self.config.idm_coeff * loss_idm
            + self.config.gramreg_coeff * loss_gram
            + self.config.belief_loss_coeff * loss_belief
        )
        loss_dict: dict[str, Any] = {
            "action_l1_loss": float(loss_action.detach().item()),
            "reflow_distill_loss": float(loss_reflow.detach().item()),
            "jepa_pred_loss": float(loss_pred.detach().item()),
            "idm_loss": float(loss_idm.detach().item()),
            "prag_loss": float(loss_prag.detach().item()),
            "gramreg_loss": float(loss_gram.detach().item()),
            "belief_loss": float(loss_belief.detach().item()),
            "controllable_rank": int(ctrl_rk),
            "contact_transitive_rank": int(ctc_rk),
            "stereo_complementary_rank": int(self._active_stereo_comp_rank()),
            "world_rank": int(world_rk),
            "holonomic_shadow_pruned_rank": int(holo_rk),
        }
        return total_loss, loss_dict

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], **kwargs: Any) -> Tensor:
        """Predict `[B, chunk_size, action_dim]` (advancing online `belief_filter` state when enabled)."""
        was_training = self.training
        self.eval()
        try:
            return self._predict_action_chunk_eval(batch)
        finally:
            if was_training:
                self.train(True)

    @torch.no_grad()
    def calibrate_auxiliary_surrogate_heads(
        self,
        aux_batches: list[dict[str, Tensor]],
        *,
        kp_ridge: float = 1.5,
        grid_ridge: float = 90.0,
    ) -> float:
        """Closed-form float64 anisotropic SPD ridge calibration for `Camera 0` blackout (`UpBlk`).

        Leaves 100% of trained weights (`encoder`, `cam_heads`, `aux_stereo_heads`, `belief_filter`,
        `chunk_head`) untouched—guaranteeing `0.00e+00` bit-identical predictions whenever `Camera 0` is
        live (`Clean`, `Shift`, `SideBlk`)—and stores a closed-form ridge map `aux_blackout_ridge_w`
        (strongly shrinking raw `4x4` grid background cells via `grid_ridge` while trusting geometric
        `SpatialSoftmax` keypoints/moments via `kp_ridge`) that activates strictly when `Camera 0` drops.
        """
        if (
            not hasattr(self.encoder, "aux_blackout_ridge_w")
            or self.belief_filter is None
            or len(self.encoder.image_keys) < 2
            or not aux_batches
        ):
            return 0.0
        was_training = self.training
        self.eval()
        try:
            n_aux = len(self.encoder.image_keys) - 1
            p_feats_list: list[list[Tensor]] = [[] for _ in range(n_aux)]
            z0_tgt_per_aux: list[list[Tensor]] = [[] for _ in range(n_aux)]
            d_prim = self.encoder.primary_latent_dim

            for b_d in aux_batches:
                z_c, _, _, cam_g_b = self.encoder.encode_with_cameras(b_d)
                g0_live = (
                    (cam_g_b[:, 0] > 0.0)
                    if (cam_g_b is not None and cam_g_b.ndim == 2 and cam_g_b.shape[1] >= 1)
                    else torch.ones((z_c.shape[0],), device=z_c.device, dtype=torch.bool)
                )
                z0_w_b = self.project_to_world_subspace(z_c)[:, :d_prim].to(dtype=torch.float64)
                for c_i in range(n_aux):
                    cam_k = self.encoder.image_keys[c_i + 1]
                    ft_c, g_c = self.encoder._encode_single_camera_with_gate(b_d[cam_k], cam_idx=c_i + 1)
                    valid_pair = g0_live & (g_c > 0.0)
                    if not bool(valid_pair.any().item()):
                        continue
                    mu_c = self.encoder.aux_cam_mean[c_i].to(device=ft_c.device, dtype=ft_c.dtype)
                    pr_c = self.encoder.aux_cam_proj[c_i].to(device=ft_c.device, dtype=ft_c.dtype)
                    p_cl = (ft_c[valid_pair] - mu_c) @ pr_c + mu_c
                    p_feats_list[c_i].append(p_cl.to(dtype=torch.float64))
                    z0_tgt_per_aux[c_i].append(z0_w_b[valid_pair])

            if any(sum(int(t.shape[0]) for t in p_feats_list[c_i]) < 8 for c_i in range(n_aux)):
                return 0.0

            dev = p_feats_list[0][0].device
            f_dim = int(self.encoder.cam_feat_dim)
            sp_c = int(self.config.spatial_channels)
            val_d = int(self.config.attended_value_dim)
            use_full_kp = (self.config.vision_backbone == "dinov2_vits14") or (val_d > 0)
            kp_mult = (6 if use_full_kp else 5) if self.encoder.include_second_moments else (3 if use_full_kp else 2)
            kp_dim = min(f_dim, sp_c * (kp_mult + max(0, val_d)))
            pen = torch.full((f_dim + 1,), float(grid_ridge), device=dev, dtype=torch.float64)
            pen[:kp_dim] = float(kp_ridge)
            pen[-1] = 1.0e-4
            reg_mat = torch.diag(pen)

            mse_vals: list[float] = []
            for c_i in range(n_aux):
                x_f = torch.cat(p_feats_list[c_i], dim=0)
                y_tgt_c = torch.cat(z0_tgt_per_aux[c_i], dim=0)
                n_rows_c = int(y_tgt_c.shape[0])
                ones = torch.ones((n_rows_c, 1), device=dev, dtype=torch.float64)
                x_aug = torch.cat([x_f, ones], dim=-1)
                gram = (x_aug.T @ x_aug) / float(n_rows_c) + reg_mat / float(max(n_rows_c, 64))
                rhs = (x_aug.T @ y_tgt_c) / float(n_rows_c)
                w_sol = torch.linalg.solve(gram, rhs)
                self.encoder.aux_blackout_ridge_w[c_i].copy_(w_sol.to(dtype=torch.float32))
                mse_vals.append(float((x_aug @ w_sol - y_tgt_c).square().mean().item()))

            self.encoder.aux_blackout_active.fill_(True)
            self._sync_ddp_subspace_buffers()
            return float(sum(mse_vals) / max(1, len(mse_vals)))
        finally:
            if was_training:
                self.train(True)

    def _step_eval_belief_with_live_passthrough(
        self,
        z_curr: Tensor,
        cam_latents: Tensor | None,
        cam_gates: Tensor | None,
    ) -> tuple[Tensor, Tensor | None]:
        """Advance online belief by one frame with unified live-passthrough gating & consistent velocity."""
        if self.belief_filter is None or cam_latents is None or cam_gates is None:
            return self.project_to_world_subspace(z_curr), None
        u_w_opt = self._active_world_basis_or_none(z_curr.device, z_curr.dtype)
        prev_bel = (
            self.belief_filter._belief_state.clone()
            if (
                self.belief_filter._belief_state is not None
                and self.belief_filter._belief_state.shape[0] == cam_latents.shape[0]
                and self.belief_filter._belief_state.device == cam_latents.device
            )
            else None
        )
        prev_vel = (
            self.belief_filter._velocity_state.clone()
            if (
                self.belief_filter._velocity_state is not None
                and self.belief_filter._velocity_state.shape[0] == cam_latents.shape[0]
                and self.belief_filter._velocity_state.device == cam_latents.device
            )
            else None
        )
        prev_has = (
            self.belief_filter._has_state.clone()
            if (
                self.belief_filter._has_state is not None
                and self.belief_filter._has_state.shape[0] == cam_latents.shape[0]
            )
            else None
        )
        cam_lat_ev, cam_g_ev = self._route_aux_surrogate_when_primary_dead(
            cam_latents,
            cam_gates,
            getattr(self.encoder, "last_aux_ridge_prim", None),
        )
        z_bel_step, z_vel_step, _ = self.belief_filter.step(
            cam_lat_ev,
            cam_g_ev,
            predictor_fn=self.predictor,
            world_basis=u_w_opt,
        )
        lp_gate = float(getattr(self.config, "belief_live_passthrough_gate", 0.0))
        if lp_gate > 0.0 and int(cam_gates.shape[0]) > 0:
            all_live = cam_gates.amin(dim=-1, keepdim=True) >= lp_gate
            if self.encoder.aux_stereo_heads is not None:
                z_live_w = self.project_to_world_subspace(z_curr)
            else:
                z_live_w, _, _ = self.belief_filter.fuse_single_step(
                    cam_latents,
                    cam_gates,
                    w_prior=None,
                    world_basis=u_w_opt,
                )
            z_world = torch.where(all_live, z_live_w, z_bel_step)
            if prev_bel is not None:
                dw_live = self.project_to_world_subspace(
                    z_world - prev_bel.to(device=z_world.device, dtype=z_world.dtype)
                )
                valid_p = (
                    prev_has.to(device=z_world.device, dtype=torch.bool).view(-1, 1)
                    if prev_has is not None
                    else torch.ones((z_world.shape[0], 1), device=z_world.device, dtype=torch.bool)
                )
                dw_live = torch.where(valid_p, dw_live, torch.zeros_like(dw_live))
                beta_v = float(self.belief_filter.velocity_ema_beta)
                if prev_vel is not None and beta_v > 0.0:
                    z_vel_live = (1.0 - beta_v) * dw_live + beta_v * prev_vel.to(
                        device=z_world.device, dtype=z_world.dtype
                    )
                    z_vel_live = torch.where(valid_p, z_vel_live, torch.zeros_like(z_vel_live))
                else:
                    z_vel_live = dw_live
                z_vel = torch.where(all_live, z_vel_live, z_vel_step)
            else:
                z_vel = torch.where(all_live, torch.zeros_like(z_vel_step), z_vel_step)
            if self.belief_filter._belief_state is not None:
                self.belief_filter._belief_state = z_world.detach().to(
                    dtype=self.belief_filter._belief_state.dtype
                )
            if self.belief_filter._velocity_state is not None:
                self.belief_filter._velocity_state = z_vel.detach().to(
                    dtype=self.belief_filter._velocity_state.dtype
                )
            return z_world, z_vel
        return z_bel_step, z_vel_step

    def _predict_action_chunk_eval(
        self,
        batch: dict[str, Tensor],
        *,
        _preencoded_state: tuple[Tensor, Tensor, Tensor | None] | None = None,
    ) -> Tensor:
        if _preencoded_state is not None:
            z_curr, z_world, z_vel = _preencoded_state
            self._last_eval_z_world = z_world.detach()
        else:
            z_curr, _, cam_latents, cam_gates = self.encoder.encode_with_cameras(batch)
            z_world, z_vel = self._step_eval_belief_with_live_passthrough(z_curr, cam_latents, cam_gates)
            self._last_eval_z_world = z_world.detach()
            self._maybe_check_edge_surgery(z_world)
        use_subgoal_reflow = bool(
            getattr(self.config, "goal_conditioned_policy", False)
            and getattr(self.config, "subgoal_routed_reflow", True)
        )
        chunk_in = self._compose_chunk_head_input(
            z_world,
            batch,
            z_vel=z_vel,
            route_via_planner=use_subgoal_reflow,
        )
        flow_branches: Tensor | None = None
        used_one_step_reflow = bool(
            self.reflow_distiller is not None and bool(getattr(self.config, "use_one_step_reflow_eval", True))
        )
        has_goal_obs = any(k.startswith("goal.observation.") for k in batch)
        has_explicit_goal = ("goal_latent" in batch) or has_goal_obs
        use_hier_active = bool(
            self._hierarchical_planner is not None and getattr(self._hierarchical_planner, "is_built", False)
        )
        if used_one_step_reflow:
            assert self.reflow_distiller is not None
            base_chunk = self.reflow_distiller.predict_one_step(chunk_in, anchor_index=0)
            if bool(getattr(self.config, "reflow_bypass_mpc", True)) and (
                use_subgoal_reflow or (not has_explicit_goal and not use_hier_active)
            ):
                if not self._in_select_action:
                    self._record_edge_surgery_prediction(z_world, base_chunk[:, 0, :])
                return base_chunk
            alt_chunk = (
                self.reflow_distiller.predict_one_step(chunk_in, anchor_index=1)
                if int(self.reflow_distiller.antipodal_anchors.shape[0]) >= 2
                else base_chunk
            )
            flank_chunk = alt_chunk
            push_chunk = alt_chunk
        elif self.flow_chunk_head is not None:
            base_chunk, flow_branches = self.flow_chunk_head.sample_branches_and_best(
                chunk_in,
                num_steps=self.config.flow_num_steps,
                num_branches=self.config.flow_num_branches,
                noise_scale=self.config.flow_inference_noise_scale,
            )
            flank_chunk = base_chunk
            push_chunk = base_chunk
        else:
            assert self.chunk_head is not None
            base_chunk, flank_chunk, push_chunk, _ = self.chunk_head(chunk_in)

        if not self.config.use_contact_switch_mpc or self.config.mpc_num_candidates <= 1:
            if not self._in_select_action:
                self._record_edge_surgery_prediction(z_world, base_chunk[:, 0, :])
            return base_chunk

        bsz = z_curr.shape[0]
        n_cands = int(self.config.mpc_num_candidates)
        n_elites = min(int(self.config.mpc_num_elites), n_cands)
        h_steps = min(int(self.config.mpc_horizon), self.config.chunk_size)

        # Optional goal conditioning (`goal.*` prefix or `goal_latent`) masks nuisance ego pose via U_ctc!
        z_goal: Tensor | None = None
        if "goal_latent" in batch:
            z_goal = batch["goal_latent"].to(device=z_curr.device, dtype=z_curr.dtype)
        elif has_goal_obs:
            z_goal, _ = self.encoder(batch, key_prefix="goal.")

        noise_scale = float(self.config.mpc_noise_std) if z_goal is not None else (0.35 * float(self.config.mpc_noise_std))
        noise = torch.randn(
            (bsz, n_cands, self.config.chunk_size, self.action_dim),
            device=z_curr.device,
            dtype=z_curr.dtype,
        ) * noise_scale
        cands = base_chunk.unsqueeze(1) + noise
        cands[:, 0] = base_chunk
        if flow_branches is not None and z_goal is not None:
            # ordered_branches[:, 0] is already base_chunk and slots 1..k_fb-1 hold all remaining distinct modes
            k_fb = min(int(flow_branches.shape[1]), n_cands)
            cands[:, :k_fb] = flow_branches[:, :k_fb]
        elif flow_branches is None and z_goal is not None and n_cands >= 3:
            half_k = max(1, h_steps // 2)
            two_phase = torch.cat([flank_chunk[:, :half_k], push_chunk[:, half_k:]], dim=1)
            cands[:, 1] = two_phase
            cands[:, 2] = push_chunk

        u_w = self.world_basis.to(device=z_curr.device, dtype=z_curr.dtype)
        u_ctc = self.ctc_basis.to(device=z_curr.device, dtype=z_curr.dtype)
        u_obj = u_ctc if (bool(self.basis_initialized.item()) and u_ctc.shape[1] > 0) else u_w

        z_roll = z_world.unsqueeze(1).expand(bsz, n_cands, self.latent_dim).reshape(bsz * n_cands, self.latent_dim)
        idm_consist_cost = torch.zeros((bsz * n_cands,), device=z_curr.device, dtype=z_curr.dtype)

        for t_i in range(h_steps):
            a_ti = cands[:, :, t_i, :].reshape(bsz * n_cands, self.action_dim)
            z_next_raw = self.predictor(z_roll, a_ti)
            z_next = (z_next_raw @ u_w) @ u_w.T if bool(self.basis_initialized.item()) else z_next_raw
            a_back = self.idm_head(torch.cat([z_roll, z_next - z_roll], dim=-1))
            idm_consist_cost = idm_consist_cost + (a_back - a_ti).square().mean(dim=-1)
            z_roll = z_next

        z_end = z_roll.view(bsz, n_cands, self.latent_dim)
        use_hier = (
            self._hierarchical_planner is not None
            and getattr(self._hierarchical_planner, "is_built", False)
            and z_goal is not None
        )
        trust_w = 0.05 * float(self.config.mpc_trust_weight) if use_hier else float(self.config.mpc_trust_weight)
        trust = trust_w * (cands - base_chunk.unsqueeze(1)).square().mean(dim=(-2, -1))

        if z_goal is not None:
            # When a built H-JEPA HierarchicalGramianPlanner is attached, steer toward its barrier-free subgoal!
            if use_hier:
                assert self._hierarchical_planner is not None
                subgoal_coord, _ = self._hierarchical_planner.select_subgoal(z_world, z_goal)
                u_plan = getattr(self._hierarchical_planner, "_u_plan", None)
                if u_plan is not None:
                    u_plan_f = u_plan.to(device=z_curr.device, dtype=z_curr.dtype)
                    goal_cost = ((z_end @ u_plan_f) - subgoal_coord.to(device=z_curr.device, dtype=z_curr.dtype).unsqueeze(1)).square().sum(dim=-1)
                else:
                    goal_cost = ((z_end @ u_obj) - subgoal_coord.to(device=z_curr.device, dtype=z_curr.dtype).unsqueeze(1)).square().sum(dim=-1)
            else:
                # Strictly evaluate terminal goal alignment in passive object subspace U_ctc when available!
                goal_cost = ((z_end @ u_obj) - (z_goal @ u_obj).unsqueeze(1)).square().sum(dim=-1)
            total_cost = goal_cost + 0.15 * (idm_consist_cost.view(bsz, n_cands) / float(h_steps)) + trust
        else:
            total_cost = (idm_consist_cost.view(bsz, n_cands) / float(h_steps)) + trust

        elite_ix = torch.topk(total_cost, k=n_elites, dim=-1, largest=False, sorted=True).indices  # [B, K_el]
        gather_ix = elite_ix.unsqueeze(-1).unsqueeze(-1).expand(
            bsz, n_elites, self.config.chunk_size, self.action_dim
        )
        elites = torch.gather(cands, dim=1, index=gather_ix)
        # Homotopy-local elite averaging: only average elites inside the winning candidate's basin so
        # symmetric left/right detour branches never average across an obstacle into zero!
        best_cand = elites[:, 0]
        dist_to_best = (elites - best_cand.unsqueeze(1)).norm(dim=-1).mean(dim=-1)
        basin_rad = max(0.25, 1.75 * noise_scale * math.sqrt(float(self.action_dim)))
        in_basin = (dist_to_best <= basin_rad).to(dtype=elites.dtype)
        in_basin[:, 0] = 1.0
        basin_w = in_basin / in_basin.sum(dim=1, keepdim=True).clamp_min(1.0)
        chosen_chunk = (elites * basin_w.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)
        if not self._in_select_action:
            self._record_edge_surgery_prediction(z_world, chosen_chunk[:, 0, :])
        return chosen_chunk

    @torch.no_grad()
    def _ddp_sync_gramreg_window(
        self,
        h_g0: Tensor,
        a_g0: Tensor,
        h_g1: Tensor,
        tids_g0: Tensor,
        *,
        all_gather_fn: Any | None = None,
        world_size: int | None = None,
    ) -> bool:
        """Gather variable-length valid transitions across DDP ranks safely without double-inserting local rows."""
        if not isinstance(self.gramreg, (ContactTransitiveGramReg, MultiTaskSharedActuatorGramReg)):
            return False
        ws = int(world_size) if world_size is not None else int(dist.get_world_size())
        if ws <= 1 or self.gramreg.window_size <= 0:
            return False
        gather_op = all_gather_fn if all_gather_fn is not None else dist.all_gather

        dev = h_g0.device
        loc_n = int(h_g0.shape[0])
        n_tensor = torch.tensor([loc_n], device=dev, dtype=torch.long)
        n_list = [torch.zeros((1,), device=dev, dtype=torch.long) for _ in range(ws)]
        gather_op(n_list, n_tensor)
        counts = [max(0, int(x.item())) for x in n_list]
        max_n = max(counts, default=0)
        if max_n <= 0:
            return False

        def _pad_rows_2d(x: Tensor) -> Tensor:
            xc = x.detach().contiguous()
            if int(xc.shape[0]) >= max_n:
                return xc[:max_n]
            pad_r = max_n - int(xc.shape[0])
            return torch.cat([xc, torch.zeros((pad_r, int(xc.shape[1])), device=dev, dtype=xc.dtype)], dim=0)

        h0_pad = _pad_rows_2d(h_g0)
        a0_pad = _pad_rows_2d(a_g0)
        h1_pad = _pad_rows_2d(h_g1)
        g_h0 = [torch.zeros_like(h0_pad) for _ in range(ws)]
        g_a0 = [torch.zeros_like(a0_pad) for _ in range(ws)]
        g_h1 = [torch.zeros_like(h1_pad) for _ in range(ws)]
        gather_op(g_h0, h0_pad)
        gather_op(g_a0, a0_pad)
        gather_op(g_h1, h1_pad)

        cat_h0 = torch.cat([g_h0[r][: counts[r]] for r in range(ws) if counts[r] > 0], dim=0)
        cat_a0 = torch.cat([g_a0[r][: counts[r]] for r in range(ws) if counts[r] > 0], dim=0)
        cat_h1 = torch.cat([g_h1[r][: counts[r]] for r in range(ws) if counts[r] > 0], dim=0)

        if isinstance(self.gramreg, MultiTaskSharedActuatorGramReg):
            tc = tids_g0.detach().reshape(-1).contiguous()
            tid_pad = (
                tc[:max_n]
                if int(tc.shape[0]) >= max_n
                else torch.cat([tc, torch.zeros((max_n - int(tc.shape[0]),), device=dev, dtype=tc.dtype)], dim=0)
            )
            g_tid = [torch.zeros_like(tid_pad) for _ in range(ws)]
            gather_op(g_tid, tid_pad)
            cat_tid = torch.cat([g_tid[r][: counts[r]] for r in range(ws) if counts[r] > 0], dim=0)
            self.gramreg._update_and_get_window(cat_h0, cat_a0, cat_h1, cat_tid)
        else:
            self.gramreg._update_and_get_window(cat_h0, cat_a0, cat_h1)
        return True

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor], **kwargs: Any) -> Tensor:
        """Return single-step action `[B, action_dim]` using `_action_queue` or optional temporal ensembling."""
        self.eval()
        first_obs_t = next((v for k, v in batch.items() if k != "task_index" and isinstance(v, Tensor) and v.ndim >= 1), None)
        if first_obs_t is not None and int(first_obs_t.shape[0]) == 0:
            out_dt = self.encoder.projector.weight.dtype
            return torch.zeros((0, self.action_dim), device=self.encoder.projector.weight.device, dtype=out_dt)
        if first_obs_t is not None and len(self._action_queue) > 0 and int(self._action_queue[0].shape[0]) != int(first_obs_t.shape[0]):
            self._action_queue.clear()

        if "task_index" in batch:
            sample_t = next((v for k, v in batch.items() if k != "task_index" and isinstance(v, Tensor)), None)
            bsz_t = int(sample_t.shape[0]) if (sample_t is not None and sample_t.ndim >= 1) else 1
            dev_t = sample_t.device if sample_t is not None else self.ctrl_basis_full.device
            self._extract_task_ids(batch, bsz_t, dev_t)

        te_coeff = getattr(self.config, "temporal_ensemble_coeff", None)
        if te_coeff is not None:
            self._in_select_action = True
            try:
                z_c, _, cam_lat, cam_g = self.encoder.encode_with_cameras(batch)
                z_obs_te, z_vel_te = self._step_eval_belief_with_live_passthrough(z_c, cam_lat, cam_g)
                if self._maybe_check_edge_surgery(z_obs_te):
                    self._te_chunk_history.clear()
                full_chunk = self._predict_action_chunk_eval(
                    batch, _preencoded_state=(z_c, z_obs_te, z_vel_te)
                )[:, : self.config.chunk_size]
            finally:
                self._in_select_action = False
            if int(full_chunk.shape[0]) == 0:
                return full_chunk[:, 0, :] if full_chunk.shape[1] > 0 else torch.zeros(
                    (0, self.action_dim), device=full_chunk.device, dtype=full_chunk.dtype
                )
            if len(self._te_chunk_history) > 0 and self._te_chunk_history[-1].shape[0] != full_chunk.shape[0]:
                self._te_chunk_history.clear()
            self._te_chunk_history.append(full_chunk.detach())
            n_h = len(self._te_chunk_history)
            # hist[i] was predicted (n_h - 1 - i) steps ago, so its step index for right now is (n_h - 1 - i)
            cand_acts = torch.stack(
                [self._te_chunk_history[i][:, n_h - 1 - i, :] for i in range(n_h)],
                dim=1,
            )  # [B, n_h, A]
            ages = torch.arange(n_h - 1, -1, -1, device=full_chunk.device, dtype=torch.float32)
            weights = torch.exp(-float(te_coeff) * ages)
            weights = (weights / weights.sum().clamp_min(1.0e-8)).to(dtype=full_chunk.dtype)
            act_te = (cand_acts * weights.view(1, n_h, 1)).sum(dim=1)
            self._record_edge_surgery_prediction(z_obs_te, act_te)
            if self.belief_filter is not None:
                self.belief_filter.record_action(act_te)
            return act_te

        need_midqueue_obs = (self.belief_filter is not None) or (
            self.config.enable_online_edge_surgery and self._hierarchical_planner is not None
        )
        z_obs_w: Tensor | None = None
        if len(self._action_queue) == 0:
            self._in_select_action = True
            try:
                actions = self.predict_action_chunk(batch, **kwargs)[:, : self.config.n_action_steps]
            finally:
                self._in_select_action = False
            self._action_queue.extend(actions.transpose(0, 1))
            if need_midqueue_obs:
                z_obs_w = (
                    self._last_eval_z_world
                    if self._last_eval_z_world is not None
                    else self.project_to_world_subspace(self.encoder.encode_with_cameras(batch)[0])
                )
        elif need_midqueue_obs:
            z_c, _, cam_lat, cam_g = self.encoder.encode_with_cameras(batch)
            z_obs_w, z_vel_cur = self._step_eval_belief_with_live_passthrough(z_c, cam_lat, cam_g)
            triggered_now = self._maybe_check_edge_surgery(z_obs_w)
            # If edge surgery just severed a doorway mid-queue, flush stale queued steps and replan
            # using the already-stepped belief state (never double-stepping KalmanWorldBeliefFilter)!
            if triggered_now:
                self._action_queue.clear()
                self._in_select_action = True
                was_training = self.training
                self.eval()
                try:
                    actions = self._predict_action_chunk_eval(
                        batch, _preencoded_state=(z_c, z_obs_w, z_vel_cur)
                    )[:, : self.config.n_action_steps]
                finally:
                    if was_training:
                        self.train(True)
                    self._in_select_action = False
                self._action_queue.extend(actions.transpose(0, 1))
                if self._last_eval_z_world is not None:
                    z_obs_w = self._last_eval_z_world
        act_out = self._action_queue.popleft()
        if z_obs_w is not None:
            self._record_edge_surgery_prediction(z_obs_w, act_out)
        if self.belief_filter is not None:
            self.belief_filter.record_action(act_out)
        return act_out
