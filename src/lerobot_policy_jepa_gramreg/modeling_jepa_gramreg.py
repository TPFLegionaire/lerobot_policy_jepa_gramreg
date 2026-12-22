"""JEPAGramRegPolicy: Contact-Transitive & Controllability-Gramian JEPA policy for LeRobot."""

from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
from typing import Any, ClassVar

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE
from torch import Tensor

from jepa_gramreg.atlas import GatedResidualPredictor
from jepa_gramreg.gramreg import (
    ContactTransitiveGramReg,
    KalmanMinimalGramReg,
    SupplyCoupledBalancedGramReg,
)
from jepa_gramreg.integrations import DINOv2ControlAdapter, SpatialSoftmaxPool2d
from jepa_gramreg.subspace_flow import (
    align_subspace_procrustes,
    infer_contact_transitive_subspace,
    infer_controllable_subspace,
    infer_kalman_task_subspace,
)

from lerobot_policy_jepa_gramreg.configuration_jepa_gramreg import JEPAGramRegConfig


class _SpotlightConvTokenBackbone(nn.Module):
    """Spatially local DrQ/ViT-style convolutional patch-token extractor (zero cross-frame or global-image norm leakage)."""

    def __init__(self, in_channels: int = 3, token_dim: int = 96) -> None:
        super().__init__()
        self.token_dim = int(token_dim)
        self.grid_hw = (32, 32)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, self.token_dim, kernel_size=1, stride=1, padding=0),
            nn.SiLU(),
        )

    def forward(self, img: Tensor) -> Tensor:
        feat = self.stem(img)
        if feat.shape[-2:] != self.grid_hw:
            feat = F.adaptive_avg_pool2d(feat, self.grid_hw)
        return feat.flatten(2).transpose(1, 2).contiguous()  # [B, 1024, C_tok]


class _SpotlightMultimodalEncoder(nn.Module):
    """Encodes multi-camera images + optional proprio/env state into `(z_t [B, D], h_pre [B, H_p])`."""

    def __init__(self, config: JEPAGramRegConfig) -> None:
        super().__init__()
        self.config = config
        self.image_keys = list(config.image_features.keys()) if config.image_features else []
        self.has_robot_state = config.robot_state_feature is not None
        self.has_env_state = config.env_state_feature is not None

        pre_dim = 0
        sp_ch = int(config.spatial_channels)
        val_dim = int(config.attended_value_dim)
        cam_feat_dim = (2 * sp_ch) if (config.vision_backbone != "dinov2_vits14" and val_dim == 0) else (sp_ch * (3 + val_dim))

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
                )
                # Freeze unused adapter sub-heads since _SpotlightMultimodalEncoder applies unified multimodal projector
                for p in self.dinov2.adapter.projector.parameters():
                    p.requires_grad_(False)
                for p in self.dinov2.adapter.token_predictor.parameters():
                    p.requires_grad_(False)
                self.conv_backbone: _SpotlightConvTokenBackbone | None = None
                self.token_filter: nn.Module | None = None
                self.value_filter: nn.Module | None = None
                self.spatial_pool: SpatialSoftmaxPool2d | None = None
            else:
                self.dinov2 = None
                tok_dim = 96
                self.conv_backbone = _SpotlightConvTokenBackbone(in_channels=in_ch, token_dim=tok_dim)
                self.token_filter = nn.Sequential(nn.LayerNorm(tok_dim), nn.Linear(tok_dim, sp_ch))
                self.value_filter = (
                    nn.Sequential(nn.LayerNorm(tok_dim), nn.Linear(tok_dim, val_dim))
                    if val_dim > 0
                    else None
                )
                self.spatial_pool = SpatialSoftmaxPool2d(temperature=config.spotlight_temperature)
            pre_dim += len(self.image_keys) * cam_feat_dim
        else:
            self.dinov2 = None
            self.conv_backbone = None
            self.token_filter = None
            self.value_filter = None
            self.spatial_pool = None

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
        self.projector = nn.Linear(pre_dim, config.latent_dim)

    def _encode_single_camera(self, img: Tensor) -> Tensor:
        if img.ndim == 5:
            img = img[:, -1]
        if img.dtype == torch.uint8:
            img = img.to(dtype=torch.float32) / 255.0
        else:
            img = img.to(dtype=torch.float32)
        if self.dinov2 is not None:
            # DINOv2ControlAdapter expects [0, 1] float RGB and applies ImageNet mean/std internally
            x01 = torch.clamp(img, 0.0, 1.0)
            toks = self.dinov2.extract_tokens(x01)
            return self.dinov2.adapter.encode_pre_projector(toks)
        assert self.conv_backbone is not None and self.token_filter is not None and self.spatial_pool is not None
        toks = self.conv_backbone(img)  # [B, 1024, tok_dim]
        kp_maps = self.token_filter(toks)
        pooled, attn = self.spatial_pool.forward_with_attention(kp_maps, grid_hw=self.conv_backbone.grid_hw)
        if self.value_filter is not None:
            vals = self.value_filter(toks).to(dtype=torch.float32)
            att_vals = torch.einsum("bkn,bnv->bkv", attn, vals).reshape(
                toks.shape[0], self.config.spatial_channels * self.config.attended_value_dim
            )
            return torch.cat([pooled.to(dtype=torch.float32), att_vals], dim=-1)
        # Pure 2D spatial keypoint centroids [B, 2*K] (invariant to illumination & vignette intensity shifts)
        return pooled[:, : 2 * self.config.spatial_channels].to(dtype=torch.float32)

    def encode_state_context(
        self,
        batch: dict[str, Tensor],
        *,
        key_prefix: str = "",
        time_index: int | None = None,
    ) -> Tensor | None:
        state_parts: list[Tensor] = []
        if self.has_robot_state:
            sk = f"{key_prefix}{OBS_STATE}" if f"{key_prefix}{OBS_STATE}" in batch else OBS_STATE
            st = batch[sk].to(dtype=torch.float32)
            if time_index is not None and st.ndim == 3:
                st = st[:, time_index]
            elif st.ndim == 3:
                st = st[:, -1]
            state_parts.append(st)
        if self.has_env_state:
            ek = f"{key_prefix}{OBS_ENV_STATE}" if f"{key_prefix}{OBS_ENV_STATE}" in batch else OBS_ENV_STATE
            est = batch[ek].to(dtype=torch.float32)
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

    def forward(
        self,
        batch: dict[str, Tensor],
        *,
        key_prefix: str = "",
        time_index: int | None = None,
    ) -> tuple[Tensor, Tensor]:
        parts: list[Tensor] = []
        for cam_key in self.image_keys:
            k_use = f"{key_prefix}{cam_key}" if f"{key_prefix}{cam_key}" in batch else cam_key
            cam_t = batch[k_use]
            if time_index is not None and cam_t.ndim == 5:
                cam_t = cam_t[:, time_index]
            parts.append(self._encode_single_camera(cam_t))

        if not parts:
            st_ctx = self.encode_state_context(batch, key_prefix=key_prefix, time_index=time_index)
            assert st_ctx is not None
            parts.append(st_ctx)

        h_pre = torch.cat(parts, dim=-1)
        z = self.projector(h_pre)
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
    ) -> Tensor:
        """Compute quadratic late-bridge-weighted `x_1` conditional flow-matching loss."""
        bsz = cond.shape[0]
        x1 = target_chunk.reshape(bsz, self.flat_dim)
        x0 = torch.randn_like(x1)
        tau = torch.rand((bsz, 1), device=x1.device, dtype=x1.dtype) * 0.98 + 0.01
        x_tau = (1.0 - tau) * x0 + tau * x1

        cond_emb = self.cond_net(cond)
        x1_hat = self._denoise_x1(x_tau, tau, cond_emb).view(bsz, self.chunk_size, self.action_dim)

        # Late-bridge quadratic weight sharpens endpoint bifurcation resolution near tau -> 1
        w_tau = (0.5 + 1.5 * (tau * tau)).view(bsz, 1, 1)
        sq_err = w_tau * (x1_hat - target_chunk).square()
        if valid_mask is not None:
            denom = (valid_mask.sum() * sq_err.shape[-1]).clamp_min(1.0)
            return (sq_err * valid_mask).sum() / denom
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


class JEPAGramRegPolicy(PreTrainedPolicy):
    """Official LeRobot PreTrainedPolicy plugin backed by Contact-Transitive & Controllability GramReg."""

    config_class: ClassVar[type[JEPAGramRegConfig]] = JEPAGramRegConfig
    name: ClassVar[str] = "jepa_gramreg"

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
        chunk_cond_dim = self.latent_dim + (self.encoder.state_embed_dim if self.encoder.image_keys else 0)
        if config.chunk_head_type == "flow_matching":
            self.flow_chunk_head: _SubspaceFlowActionChunkHead | None = _SubspaceFlowActionChunkHead(
                cond_dim=chunk_cond_dim,
                chunk_size=config.chunk_size,
                action_dim=self.action_dim,
                hidden_dim=config.hidden_dim,
                dropout=config.dropout,
                max_branches=max(config.flow_max_branches, config.flow_num_branches),
            )
            self.chunk_head: _ContactPhaseActionChunkHead | None = None
        else:
            self.flow_chunk_head = None
            self.chunk_head = _ContactPhaseActionChunkHead(
                latent_dim=chunk_cond_dim,
                chunk_size=config.chunk_size,
                action_dim=self.action_dim,
                hidden_dim=config.hidden_dim,
                dropout=config.dropout,
            )

        if config.gramreg_mode in ("auto", "contact_transitive"):
            self.gramreg: ContactTransitiveGramReg | KalmanMinimalGramReg | SupplyCoupledBalancedGramReg = (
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
        self.register_buffer("locked_proj_weight", torch.zeros_like(self.encoder.projector.weight))
        self.register_buffer("locked_proj_bias", torch.zeros_like(self.encoder.projector.bias))
        anchor_dim = (
            len(self.encoder.image_keys) * 2 * int(self.config.spatial_channels)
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
        self._hierarchical_planner: Any | None = None
        self._action_queue: deque[Tensor] = deque([], maxlen=self.config.n_action_steps)
        self.reset()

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
        """Load checkpoint with transparent v0.1.0 backward-compatibility when `chunk_head_type` is absent."""
        local_cfg_path = Path(pretrained_name_or_path) / "config.json"
        if config is None and local_cfg_path.is_file():
            raw_cfg = json.loads(local_cfg_path.read_text(encoding="utf-8"))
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
            if "chunk_head_type" not in raw_cfg:
                loaded_cfg.chunk_head_type = "deterministic"
            if "gramreg_mode" not in raw_cfg:
                loaded_cfg.gramreg_mode = "contact_transitive"
            config = loaded_cfg
        return super().from_pretrained(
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

    def attach_hierarchical_planner(self, planner: Any | None) -> None:
        """Attach an optional `HierarchicalGramianPlanner` (`H-JEPA`) for dead-end barrier detours."""
        self._hierarchical_planner = planner

    def get_optim_params(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def reset(self) -> None:
        """Clear cached action chunk queue at episode start (`env.reset()`)."""
        self._action_queue = deque([], maxlen=self.config.n_action_steps)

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
        u_w = self.world_basis.to(device=z.device, dtype=z.dtype)
        return (z @ u_w) @ u_w.T

    @torch.no_grad()
    def _refresh_subspace_buffers(
        self,
        z_t: Tensor,
        a_0: Tensor,
        z_next: Tensor,
    ) -> tuple[int, int, int, int]:
        """Update `ctrl_basis_full` and `world_basis_full` with orthogonal Procrustes anchoring."""
        min_n = max(16, self.action_dim + 4)
        if isinstance(self.gramreg, ContactTransitiveGramReg):
            if self.gramreg.last_latent_subspace is not None:
                u_world_new, u_ctrl_new, ctc_d = self.gramreg.last_latent_subspace
                d_c = max(1, min(self.latent_dim, int(ctc_d.controllable_rank)))
                d_w = max(d_c, min(self.latent_dim, int(ctc_d.world_rank)))
                self._last_ctc_rank = int(ctc_d.contact_transitive_rank)
                self._last_holo_pruned = int(ctc_d.holonomic_shadow_pruned_rank)
            elif self.gramreg.last_diagnostics is not None:
                # Pre-projector anchor mode (`h_t, h_next` passed): ContactTransitiveGramReg
                # aligns `z` directly onto canonical basis columns `I[:, :d_ctrl]` and `I[:, d_ctrl:d_world]`.
                diag_last = self.gramreg.last_diagnostics
                d_c = max(1, min(self.latent_dim, int(diag_last.controllable_rank)))
                d_w = max(d_c, min(self.latent_dim, int(diag_last.world_rank)))
                if bool(self.basis_initialized.item()):
                    prev_c = int(self.active_ctrl_dim.item())
                    prev_w = int(self.active_world_dim.item())
                    prev_p = max(0, prev_w - prev_c)
                    cur_p = max(0, d_w - d_c)
                    if 0 < (prev_p - cur_p) <= 2:
                        self._rank_dip_streak += 1
                        if self._rank_dip_streak < 3:
                            # Guard against 1-2 step window flicker amputating discovered passive axes
                            d_w = min(self.latent_dim, d_c + prev_p)
                        else:
                            # Persistent rank reduction (e.g. post-warmup convergence 5 -> 4): accept cur_p & trim anchor
                            if self.gramreg._prev_up_src is not None:
                                self.gramreg._prev_up_src = self.gramreg._prev_up_src[:, :cur_p]
                            self.prev_up_cols.fill_(min(cur_p, int(self.prev_up_cols.item())))
                            self._rank_dip_streak = 0
                    else:
                        self._rank_dip_streak = 0
                eye_d = torch.eye(self.latent_dim, device=self.ctrl_basis_full.device, dtype=torch.float32)
                u_ctrl_new = eye_d[:, :d_c]
                u_world_new = eye_d[:, :d_w]
                self._last_ctc_rank = max(0, d_w - d_c)
                self._last_holo_pruned = int(diag_last.holonomic_shadow_pruned_rank)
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
                d_c = max(1, min(self.latent_dim, int(ctc_d.controllable_rank)))
                d_w = max(d_c, min(self.latent_dim, int(ctc_d.world_rank)))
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
            d_c = max(1, min(self.latent_dim, int(kd.controllable_rank)))
            d_w = max(d_c, min(self.latent_dim, int(kd.minimal_task_rank)))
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
            d_c = max(1, min(self.latent_dim, int(cd.inferred_rank)))
            d_w = d_c
            self._last_ctc_rank = 0
            self._last_holo_pruned = 0

        uc_f = u_ctrl_new[:, :d_c].to(device=self.ctrl_basis_full.device, dtype=torch.float32)
        if bool(self.basis_initialized.item()) and int(self.active_ctrl_dim.item()) == d_c:
            uc_f, _ = align_subspace_procrustes(uc_f, self.ctrl_basis_full[:, :d_c])
        self.ctrl_basis_full.zero_()
        self.ctrl_basis_full[:, :d_c].copy_(uc_f)
        self.active_ctrl_dim.fill_(d_c)

        uw_f = u_world_new[:, :d_w].to(device=self.world_basis_full.device, dtype=torch.float32)
        if bool(self.basis_initialized.item()) and int(self.active_world_dim.item()) == d_w:
            uw_f, _ = align_subspace_procrustes(uw_f, self.world_basis_full[:, :d_w])
        self.world_basis_full.zero_()
        self.world_basis_full[:, :d_w].copy_(uw_f)
        self.active_world_dim.fill_(d_w)
        self.basis_initialized.fill_(True)
        return d_c, self._last_ctc_rank, d_w, self._last_holo_pruned

    def _compose_chunk_head_input(self, z_world: Tensor, batch: dict[str, Tensor]) -> Tensor:
        if self.encoder.image_keys and self.encoder.state_embed_dim > 0:
            st_ctx = self.encoder.encode_state_context(batch)
            if st_ctx is not None:
                return torch.cat([z_world, st_ctx], dim=-1)
        return z_world

    def _extract_transition_targets(
        self,
        batch: dict[str, Tensor],
        z_curr: Tensor,
        h_curr: Tensor,
        a_first: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, bool]:
        """Extract `(z_tr0, a_tr0, z_tr1, h_tr0, h_tr1, has_real_next)` from pairs, 5D windows, or contiguous rows."""
        has_explicit_next = any(k.startswith("next.observation.") for k in batch)
        if has_explicit_next:
            z_next, h_next = self.encoder(batch, key_prefix="next.")
            return z_curr, a_first, z_next, h_curr, h_next, True

        for cam_key in self.encoder.image_keys:
            if cam_key in batch and batch[cam_key].ndim == 5 and batch[cam_key].shape[1] >= 2:
                z_t0, h_t0 = self.encoder(batch, time_index=0)
                z_t1, h_t1 = self.encoder(batch, time_index=1)
                return z_t0, a_first, z_t1, h_t0, h_t1, True

        bsz = z_curr.shape[0]
        if bsz >= 14 and "episode_index" in batch and "frame_index" in batch:
            ep = batch["episode_index"].reshape(-1)
            fr = batch["frame_index"].reshape(-1)
            valid = (ep[:-1] == ep[1:]) & ((fr[1:] - fr[:-1]) == 1)
            if int(valid.sum().item()) >= 12:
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
        """Extract pure 2D SpatialSoftmax keypoint coordinates `[B, 2*K*cams]` when available."""
        if self.encoder.image_keys:
            sp_ch = int(self.config.spatial_channels)
            val_dim = int(self.config.attended_value_dim)
            stride = sp_ch * (3 + val_dim)
            n_cams = len(self.encoder.image_keys)
            if h0.shape[1] == n_cams * stride:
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
        for buf in (
            self.ctrl_basis_full,
            self.active_ctrl_dim,
            self.world_basis_full,
            self.active_world_dim,
            self.basis_initialized,
            self.proj_locked,
            self.locked_proj_weight,
            self.locked_proj_bias,
            self.prev_uc_anchor,
            self.prev_uc_cols,
            self.prev_up_anchor,
            self.prev_up_cols,
        ):
            dist.broadcast(buf, src=0)
        d_c = int(self.active_ctrl_dim.item())
        d_w = int(self.active_world_dim.item())
        self._last_ctc_rank = max(0, d_w - d_c)

    def _restore_persisted_ctc_anchors(self, feat_dim: int, device: torch.device) -> None:
        """Hydrate ContactTransitiveGramReg anchor bases from persisted safetensors buffers after checkpoint load."""
        if not isinstance(self.gramreg, ContactTransitiveGramReg):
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
        """Save ContactTransitiveGramReg Procrustes anchor bases into registered safetensors buffers."""
        if not isinstance(self.gramreg, ContactTransitiveGramReg):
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

        z_curr, h_curr = self.encoder(batch)
        raw_act = batch[ACTION].to(dtype=torch.float32)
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

        if has_real_next:
            # Route world-model / IDM gradients into upstream visual tokens while isolating the linear
            # projector W_proj strictly to GramReg once active (preventing IDM from re-injecting shadows).
            z_proj0_det = self.encoder.projector(h_tr0.detach())
            z_proj1_det = self.encoder.projector(h_tr1.detach())
            if z_tr0.shape[0] >= 12 and step_idx >= int(self.config.gramreg_warmup_steps):
                z_wm0 = (z_tr0 - z_proj0_det) + z_proj0_det.detach()
                z_wm1 = (z_tr1 - z_proj1_det) + z_proj1_det.detach()
            else:
                z_wm0, z_wm1 = z_tr0, z_tr1

            z_pred = self.predictor(z_wm0, a_tr0)
            loss_pred = F.mse_loss(z_pred, z_wm1)
            a_idm = self.idm_head(torch.cat([z_wm0, z_wm1 - z_wm0], dim=-1))
            loss_idm = F.mse_loss(a_idm, a_tr0)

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
                else:
                    hk0, hk1 = self._gramreg_pre_features(h_tr0, h_tr1)
                    hk0_d, hk1_d = hk0.detach(), hk1.detach()
                    self._restore_persisted_ctc_anchors(int(hk0_d.shape[1]), hk0_d.device)
                    z_proj0, z_proj1 = z_proj0_det, z_proj1_det
                    z_g0, a_g0, z_g1, h_g0, h_g1 = z_proj0, a_tr0, z_proj1, hk0_d, hk1_d
                    # 1. Explicit play mask (`is_play`) isolates exploratory play rows when mixed with demos.
                    # 2. Otherwise, if `pad.time.action` / `action_is_pad` marks LeRobot end-of-episode tail
                    #    padding frames, EXCLUDE step-0 padded rows so zero-action tail padding never corrupts GramReg!
                    if "is_play" in batch and batch["is_play"].shape[0] == z_tr0.shape[0]:
                        play_m = batch["is_play"].reshape(-1).to(dtype=torch.bool)
                        if int(play_m.sum().item()) >= 16:
                            z_g0, a_g0, z_g1 = z_proj0[play_m], a_tr0[play_m], z_proj1[play_m]
                            h_g0, h_g1 = hk0_d[play_m], hk1_d[play_m]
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

                    if isinstance(self.gramreg, ContactTransitiveGramReg):
                        if self._is_ddp_active() and self.gramreg.window_size > 0:
                            with torch.no_grad():
                                ws = dist.get_world_size()
                                g_h0 = [torch.zeros_like(h_g0) for _ in range(ws)]
                                g_a0 = [torch.zeros_like(a_g0) for _ in range(ws)]
                                g_h1 = [torch.zeros_like(h_g1) for _ in range(ws)]
                                dist.all_gather(g_h0, h_g0.detach().contiguous())
                                dist.all_gather(g_a0, a_g0.detach().contiguous())
                                dist.all_gather(g_h1, h_g1.detach().contiguous())
                                self.gramreg._update_and_get_window(
                                    torch.cat(g_h0, dim=0),
                                    torch.cat(g_a0, dim=0),
                                    torch.cat(g_h1, dim=0),
                                )
                        saved_uc = self.gramreg._prev_uc_src
                        saved_up = self.gramreg._prev_up_src
                        loss_gram = self.gramreg(z_g0, a_g0, z_g1, h_t=h_g0, h_next=h_g1)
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
                            z_g0.detach(), a_g0.detach(), z_g1.detach()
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
                        if (
                            lock_s > 0
                            and step_idx >= lock_s
                            and (
                                (
                                    self._rank_dip_streak == 0
                                    and (
                                        ctc_rk >= ctrl_rk
                                        or self.config.gramreg_mode not in ("contact_transitive", "auto")
                                        or zero_contact_confirmed
                                    )
                                )
                                or step_idx >= lock_s + 96
                            )
                        ):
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
                loss_gram = 1.0e-2 * z_tr0.square().mean()
                ctrl_rk = int(self.active_ctrl_dim.item())
                ctc_rk = self._last_ctc_rank
                world_rk = int(self.active_world_dim.item())
                holo_rk = self._last_holo_pruned
        else:
            # Shuffled single-frame chunk batch fallback: multi-step predictor-IDM cycle consistency
            z_step1 = self.predictor(z_curr, a_first)
            a_rec = self.idm_head(torch.cat([z_curr, z_step1 - z_curr], dim=-1))
            loss_idm = F.mse_loss(a_rec, a_first)
            loss_pred = 1.0e-2 * (z_step1 - z_curr.detach()).square().mean()
            if z_curr.shape[0] >= 12:
                hk0, _ = self._gramreg_pre_features(h_curr, h_curr)
                loss_gram = self.gramreg(z_curr, a_first, z_step1, h_t=hk0)
            else:
                loss_gram = 1.0e-2 * z_curr.square().mean()
            ctrl_rk = int(self.active_ctrl_dim.item())
            ctc_rk = self._last_ctc_rank
            world_rk = int(self.active_world_dim.item())
            holo_rk = self._last_holo_pruned

        # Project visual z_curr through P_world = U_world @ U_world.T. Once the causal world basis is
        # initialized (post-warmup), detach z_world into chunk_head so imitation-learning task shortcuts
        # cannot re-inject holonomic cast shadows into the world-model projector!
        z_world = self.project_to_world_subspace(z_curr)
        if self.training and not bool(self.basis_initialized.item()):
            z_vis_head = z_curr
        else:
            z_vis_head = z_world.detach() if self.training else z_world
        chunk_in = self._compose_chunk_head_input(z_vis_head, batch)
        pad_key = "pad.time.action" if "pad.time.action" in batch else ("action_is_pad" if "action_is_pad" in batch else None)
        valid_mask: Tensor | None = None
        if pad_key is not None:
            pad_mask = batch[pad_key][:, : self.config.chunk_size]
            valid_mask = (~pad_mask).unsqueeze(-1).to(dtype=target_chunk.dtype)

        if self.flow_chunk_head is not None:
            loss_action = self.flow_chunk_head.flow_matching_loss(chunk_in, target_chunk, valid_mask=valid_mask)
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
            + self.config.jepa_pred_coeff * loss_pred
            + self.config.idm_coeff * loss_idm
            + self.config.gramreg_coeff * loss_gram
        )
        loss_dict: dict[str, Any] = {
            "action_l1_loss": float(loss_action.detach().item()),
            "jepa_pred_loss": float(loss_pred.detach().item()),
            "idm_loss": float(loss_idm.detach().item()),
            "gramreg_loss": float(loss_gram.detach().item()),
            "controllable_rank": int(ctrl_rk),
            "contact_transitive_rank": int(ctc_rk),
            "world_rank": int(world_rk),
            "holonomic_shadow_pruned_rank": int(holo_rk),
        }
        return total_loss, loss_dict

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], **kwargs: Any) -> Tensor:
        """Predict `[B, chunk_size, action_dim]` via Contact-Switch Action-Chunk Head + Subspace MPC."""
        was_training = self.training
        self.eval()
        try:
            return self._predict_action_chunk_eval(batch)
        finally:
            if was_training:
                self.train(True)

    def _predict_action_chunk_eval(self, batch: dict[str, Tensor]) -> Tensor:
        z_curr, _ = self.encoder(batch)
        z_world = self.project_to_world_subspace(z_curr)
        chunk_in = self._compose_chunk_head_input(z_world, batch)
        flow_branches: Tensor | None = None
        if self.flow_chunk_head is not None:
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
            return base_chunk

        bsz = z_curr.shape[0]
        n_cands = int(self.config.mpc_num_candidates)
        n_elites = min(int(self.config.mpc_num_elites), n_cands)
        h_steps = min(int(self.config.mpc_horizon), self.config.chunk_size)

        # Optional goal conditioning (`goal.*` prefix or `goal_latent`) masks nuisance ego pose via U_ctc!
        has_goal_obs = any(k.startswith("goal.observation.") for k in batch)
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
        return (elites * basin_w.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor], **kwargs: Any) -> Tensor:
        """Return single-step action `[B, action_dim]` using LeRobot's `_action_queue` chunk buffer."""
        self.eval()
        if len(self._action_queue) == 0:
            actions = self.predict_action_chunk(batch, **kwargs)[:, : self.config.n_action_steps]
            self._action_queue.extend(actions.transpose(0, 1))
        return self._action_queue.popleft()
