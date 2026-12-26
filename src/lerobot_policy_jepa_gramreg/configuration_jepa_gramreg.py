"""Configuration for the JEPAGramRegPolicy third-party LeRobot plugin."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

from lerobot.configs import NormalizationMode, PreTrainedConfig
from lerobot.optim import AdamWConfig

VALID_GRAMREG_MODES = ("auto", "multitask_sim2wild", "contact_transitive", "kalman_minimal", "balanced")
VALID_VISION_BACKBONES = ("spotlight_conv", "spotlight_resnet", "dinov2_vits14")
VALID_CHUNK_HEAD_TYPES = ("flow_matching", "deterministic", "cross_attention")


@PreTrainedConfig.register_subclass("jepa_gramreg")
@dataclass
class JEPAGramRegConfig(PreTrainedConfig):
    """Configuration class for :class:`JEPAGramRegPolicy`.

    Registered under ``"jepa_gramreg"`` so ``lerobot-train --policy.type=jepa_gramreg`` and
    ``lerobot-eval`` auto-discover the plugin once ``lerobot_policy_jepa_gramreg`` is installed.

    Combines SpatialSoftmax keypoint-spotlight visual encoding, Contact-Transitive / Kalman /
    Balanced Controllability-Gramian latent regularization (quenching background clutter in
    ``ker W_H`` and pruning holonomic ego-shadows), and 2-Phase Contact-Switch Subspace MPC
    action-chunk generation.
    """

    n_obs_steps: int = 1
    chunk_size: int = 8
    n_action_steps: int = 4

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.MEAN_STD,
            "STATE": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MEAN_STD,
        }
    )

    # Visual encoder & latent space
    # Note: when vision_backbone == "dinov2_vits14", __post_init__ sets VISUAL normalization
    # to IDENTITY if left at the default MEAN_STD, because DINOv2ControlAdapter internally
    # applies exact ImageNet RGB standardization to [0, 1] tensors.
    auto_identity_visual_norm_for_dinov2: bool = True
    vision_backbone: str = "spotlight_conv"
    pretrained_dinov2: bool = True
    freeze_vision_backbone: bool = True
    spatial_channels: int = 12
    attended_value_dim: int = 8
    spotlight_temperature: float = 0.08
    include_second_moments: bool = False
    local_contrast_norm: bool = True
    affine_contrast_norm: bool = False
    per_camera_dinov2_adapters: bool = False
    latent_dim: int = 24
    hidden_dim: int = 192
    dropout: float = 0.05

    # Controllability / Contact-Transitive GramReg world-model parameters
    # "auto" unifies contact_transitive manipulation with balanced zero-contact fallback.
    gramreg_mode: str = "auto"
    gramreg_horizon: int = 4
    temper_alpha: float = 0.25
    nullspace_weight: float = 0.65
    ctrl_threshold_rel: float = 1.0e-4
    obs_mp_safety: float = 1.30
    fisher_wachter_safety: float = 1.35
    impulse_cca_safety: float = 1.45
    min_contact_event_fraction: float = 0.015
    min_var_per_ctrl_dim: float = 0.85
    ctc_window_size: int = 0
    gramreg_warmup_steps: int = 0
    subspace_lock_steps: int = 0

    # Action-chunk generator ("flow_matching", "deterministic", or "cross_attention" conditioned on U_world)
    chunk_head_type: str = "flow_matching"
    flow_num_steps: int = 10
    flow_num_branches: int = 4
    flow_max_branches: int = 16
    flow_inference_noise_scale: float = 0.45
    cross_attn_heads: int = 4
    cross_attn_layers: int = 2
    temporal_ensemble_coeff: float | None = None

    # Multi-task shared-actuator co-training & task-intent routing (v0.5.0, Theorem 17)
    # When num_tasks == 1 (default), zero task-embedding parameters are added for 0.00e+00 v0.1..v0.4 parity.
    num_tasks: int = 1
    task_embedding_dim: int = 16

    # Multi-camera occlusion-persistent & complementary 3D stereo Kalman belief filtering (v0.3-v0.4, Theorems 15 & 16)
    use_belief_filter: bool = True
    belief_include_velocity: bool = True
    belief_anisotropic_precision: bool = True
    stereo_complementary_dims: int = 4
    # Applies symmetric 2D SpatialSoftmax keypoint holonomy glare pruning (`prim_cam_proj`) to Camera 0
    # when using frozen multi-camera `spotlight_conv` stems (`spatial_channels >= 4`; leaves `attended_value_dim`
    # channels untouched and is a no-op for end-to-end trainable stems or `dinov2_vits14`).
    primary_clean_keypoint_filter: bool = False
    belief_init_prior_precision: float = 1.2
    belief_init_camera_precision: float = 2.5
    belief_velocity_ema_beta: float = 0.35
    belief_camera_dropout_prob: float = 0.25
    belief_live_passthrough_gate: float = 0.0
    chunk_encoder_grad_scale: float = 0.0
    selective_bilinear_nullspace_quench: bool = False

    # Multi-term training weights
    action_chunk_coeff: float = 1.0
    jepa_pred_coeff: float = 0.45
    idm_coeff: float = 0.60
    prag_weight: float = 0.0
    gramreg_coeff: float = 1.10
    belief_loss_coeff: float = 0.45

    # Online Contact-Switch Subspace MPC & Zero-Gradient Voronoi Edge Surgery (v0.6.0, Theorem 18)
    use_contact_switch_mpc: bool = True
    mpc_horizon: int = 4
    mpc_num_candidates: int = 24
    mpc_num_elites: int = 6
    mpc_noise_std: float = 0.18
    mpc_trust_weight: float = 0.35
    enable_online_edge_surgery: bool = False
    edge_surgery_surprise_threshold: float = 0.05

    # 1-Step Markovian PRAG-Selected Reflow Action-Chunk Distillation (v0.7.0, Theorem 19)
    # When enable_prag_reflow_distill == False (default), zero distiller parameters are added for 0.00e+00 v0.1..v0.6.1 parity.
    enable_prag_reflow_distill: bool = False
    reflow_distill_coeff: float = 0.55
    reflow_teacher_steps: int = 3
    reflow_teacher_mix: float = 0.35
    use_one_step_reflow_eval: bool = True
    reflow_bypass_mpc: bool = True
    goal_conditioned_policy: bool = False
    subgoal_routed_reflow: bool = True

    # Optimizer preset
    optimizer_lr: float = 3.0e-4
    optimizer_weight_decay: float = 1.0e-4
    optimizer_fused: bool | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.gramreg_mode not in VALID_GRAMREG_MODES:
            raise ValueError(
                f"gramreg_mode must be one of {VALID_GRAMREG_MODES}, got {self.gramreg_mode!r}."
            )
        if self.vision_backbone not in VALID_VISION_BACKBONES:
            raise ValueError(
                f"vision_backbone must be one of {VALID_VISION_BACKBONES}, got {self.vision_backbone!r}."
            )
        if self.chunk_head_type not in VALID_CHUNK_HEAD_TYPES:
            raise ValueError(
                f"chunk_head_type must be one of {VALID_CHUNK_HEAD_TYPES}, got {self.chunk_head_type!r}."
            )
        if self.flow_num_steps < 1:
            raise ValueError(f"flow_num_steps must be >= 1, got {self.flow_num_steps}.")
        if self.flow_num_branches < 1:
            raise ValueError(f"flow_num_branches must be >= 1, got {self.flow_num_branches}.")
        if self.flow_max_branches < max(2, self.flow_num_branches):
            raise ValueError(
                f"flow_max_branches ({self.flow_max_branches}) must be >= max(2, flow_num_branches={self.flow_num_branches})."
            )
        if not (math.isfinite(self.flow_inference_noise_scale) and self.flow_inference_noise_scale >= 0.0):
            raise ValueError(
                f"flow_inference_noise_scale must be finite and >= 0.0, got {self.flow_inference_noise_scale!r}."
            )
        if not (math.isfinite(self.min_contact_event_fraction) and 0.0 <= self.min_contact_event_fraction < 1.0):
            raise ValueError(
                f"min_contact_event_fraction must be finite in [0.0, 1.0), got {self.min_contact_event_fraction!r}."
            )
        if not (math.isfinite(self.belief_init_prior_precision) and self.belief_init_prior_precision > 0.0):
            raise ValueError(
                f"belief_init_prior_precision must be finite and > 0, got {self.belief_init_prior_precision!r}."
            )
        if not (math.isfinite(self.belief_init_camera_precision) and self.belief_init_camera_precision > 0.0):
            raise ValueError(
                f"belief_init_camera_precision must be finite and > 0, got {self.belief_init_camera_precision!r}."
            )
        if not (math.isfinite(self.belief_velocity_ema_beta) and 0.0 <= self.belief_velocity_ema_beta < 1.0):
            raise ValueError(
                f"belief_velocity_ema_beta must lie in [0.0, 1.0), got {self.belief_velocity_ema_beta!r}."
            )
        if not (math.isfinite(self.belief_camera_dropout_prob) and 0.0 <= self.belief_camera_dropout_prob < 1.0):
            raise ValueError(
                f"belief_camera_dropout_prob must lie in [0.0, 1.0), got {self.belief_camera_dropout_prob!r}."
            )
        if not (math.isfinite(self.belief_live_passthrough_gate) and 0.0 <= self.belief_live_passthrough_gate <= 1.0):
            raise ValueError(
                f"belief_live_passthrough_gate must lie in [0.0, 1.0], got {self.belief_live_passthrough_gate!r}."
            )
        if int(self.cross_attn_heads) < 1:
            raise ValueError(f"cross_attn_heads must be >= 1, got {self.cross_attn_heads!r}.")
        if int(self.cross_attn_layers) < 1:
            raise ValueError(f"cross_attn_layers must be >= 1, got {self.cross_attn_layers!r}.")
        if self.temporal_ensemble_coeff is not None and not (
            math.isfinite(self.temporal_ensemble_coeff) and float(self.temporal_ensemble_coeff) >= 0.0
        ):
            raise ValueError(
                f"temporal_ensemble_coeff must be None or finite >= 0.0, got {self.temporal_ensemble_coeff!r}."
            )
        if int(self.stereo_complementary_dims) < 0:
            raise ValueError(
                f"stereo_complementary_dims must be >= 0, got {self.stereo_complementary_dims!r}."
            )
        if int(self.num_tasks) < 1:
            raise ValueError(f"num_tasks must be >= 1, got {self.num_tasks!r}.")
        if int(self.task_embedding_dim) < 0:
            raise ValueError(f"task_embedding_dim must be >= 0, got {self.task_embedding_dim!r}.")
        if int(self.num_tasks) > 1 and int(self.task_embedding_dim) < 1:
            raise ValueError(
                f"task_embedding_dim must be >= 1 when num_tasks={self.num_tasks} > 1, got {self.task_embedding_dim!r}."
            )
        if not (math.isfinite(self.prag_weight) and 0.0 <= self.prag_weight <= 1.0):
            raise ValueError(f"prag_weight must lie in [0.0, 1.0], got {self.prag_weight!r}.")
        if not (math.isfinite(self.edge_surgery_surprise_threshold) and self.edge_surgery_surprise_threshold >= 0.0):
            raise ValueError(
                f"edge_surgery_surprise_threshold must be finite and >= 0.0, got {self.edge_surgery_surprise_threshold!r}."
            )
        if not (math.isfinite(self.reflow_distill_coeff) and self.reflow_distill_coeff >= 0.0):
            raise ValueError(
                f"reflow_distill_coeff must be finite and >= 0.0, got {self.reflow_distill_coeff!r}."
            )
        if int(self.reflow_teacher_steps) < 1:
            raise ValueError(f"reflow_teacher_steps must be >= 1, got {self.reflow_teacher_steps!r}.")
        if not (math.isfinite(self.reflow_teacher_mix) and 0.0 <= self.reflow_teacher_mix <= 1.0):
            raise ValueError(f"reflow_teacher_mix must lie in [0.0, 1.0], got {self.reflow_teacher_mix!r}.")
        if bool(self.enable_prag_reflow_distill) and self.chunk_head_type != "flow_matching":
            raise ValueError(
                "enable_prag_reflow_distill=True requires chunk_head_type='flow_matching' so antipodal flow branches exist."
            )
        if self.n_obs_steps != 1:
            raise ValueError(
                f"JEPAGramRegConfig requires n_obs_steps=1 for LeRobot chunk serving, got {self.n_obs_steps}."
            )
        if self.chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {self.chunk_size}.")
        if self.n_action_steps < 1 or self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"n_action_steps={self.n_action_steps} must satisfy 1 <= n_action_steps <= chunk_size ({self.chunk_size})."
            )
        if self.latent_dim < 4:
            raise ValueError(f"latent_dim must be >= 4, got {self.latent_dim}.")
        if (
            self.vision_backbone == "dinov2_vits14"
            and self.auto_identity_visual_norm_for_dinov2
            and self.normalization_mapping.get("VISUAL") == NormalizationMode.MEAN_STD
        ):
            self.normalization_mapping = dict(self.normalization_mapping)
            self.normalization_mapping["VISUAL"] = NormalizationMode.IDENTITY

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            weight_decay=self.optimizer_weight_decay,
            fused=self.optimizer_fused,
        )

    def get_scheduler_preset(self) -> None:
        return None

    def validate_features(self) -> None:
        if not self.image_features and self.env_state_feature is None and self.robot_state_feature is None:
            raise ValueError(
                "JEPAGramRegPolicy requires at least one visual camera, environment_state, or robot state feature."
            )
        if self.action_feature is None:
            raise ValueError("JEPAGramRegPolicy requires an 'action' output feature.")

    @property
    def observation_delta_indices(self) -> None:
        return None

    @property
    def action_delta_indices(self) -> list[int]:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None

    @staticmethod
    def apply_legacy_checkpoint_defaults(cfg: JEPAGramRegConfig, raw_cfg: dict[str, object]) -> JEPAGramRegConfig:
        """Backfill pre-v0.9.0 schema defaults when loading v0.1..v0.8.0 checkpoints (including via make_policy)."""
        legacy_defaults: tuple[tuple[str, object], ...] = (
            ("chunk_head_type", "deterministic"),
            ("gramreg_mode", "contact_transitive"),
            ("use_belief_filter", False),
            ("local_contrast_norm", False),
            ("belief_anisotropic_precision", False),
            ("stereo_complementary_dims", 0),
            ("primary_clean_keypoint_filter", False),
            ("num_tasks", 1),
            ("task_embedding_dim", 16),
            ("prag_weight", 0.0),
            ("enable_online_edge_surgery", False),
            ("edge_surgery_surprise_threshold", 0.05),
            ("enable_prag_reflow_distill", False),
            ("reflow_distill_coeff", 0.55),
            ("reflow_teacher_steps", 3),
            ("reflow_teacher_mix", 0.35),
            ("use_one_step_reflow_eval", True),
            ("reflow_bypass_mpc", True),
            ("affine_contrast_norm", False),
            ("per_camera_dinov2_adapters", False),
            ("goal_conditioned_policy", False),
            ("subgoal_routed_reflow", False),
            ("include_second_moments", False),
            ("belief_live_passthrough_gate", 0.0),
            ("chunk_encoder_grad_scale", 0.0),
            ("selective_bilinear_nullspace_quench", False),
            ("temporal_ensemble_coeff", None),
        )
        for field_name, legacy_val in legacy_defaults:
            if field_name not in raw_cfg:
                setattr(cfg, field_name, legacy_val)
        return cfg

    @classmethod
    def from_pretrained(
        cls,
        pretrained_name_or_path: str | Path,
        *,
        force_download: bool = False,
        resume_download: bool | None = None,
        proxies: dict[object, object] | None = None,
        token: str | bool | None = None,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        revision: str | None = None,
        trust_remote_code: bool = False,
        **policy_kwargs: object,
    ) -> JEPAGramRegConfig:
        import json
        from pathlib import Path as _Path

        raw_cfg: dict[str, object] | None = None
        cand_local = _Path(pretrained_name_or_path) / "config.json"
        if cand_local.is_file():
            raw_cfg = json.loads(cand_local.read_text(encoding="utf-8"))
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
                raw_cfg = json.loads(_Path(dl).read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                raw_cfg = None

        cli_overrides = list(policy_kwargs.get("cli_overrides", [])) if "cli_overrides" in policy_kwargs else []
        loaded = super().from_pretrained(
            pretrained_name_or_path,
            force_download=force_download,
            resume_download=resume_download,
            proxies=proxies,
            token=token,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            revision=revision,
            trust_remote_code=trust_remote_code,
            **policy_kwargs,
        )
        if raw_cfg is not None:
            overridden_keys = {
                arg.lstrip("-").split("=", 1)[0].replace("-", "_")
                for arg in cli_overrides
                if isinstance(arg, str) and "=" in arg
            }
            filtered_raw = dict(raw_cfg)
            for ok in overridden_keys:
                filtered_raw.setdefault(ok, getattr(loaded, ok, None))
            cls.apply_legacy_checkpoint_defaults(loaded, filtered_raw)
        return loaded
