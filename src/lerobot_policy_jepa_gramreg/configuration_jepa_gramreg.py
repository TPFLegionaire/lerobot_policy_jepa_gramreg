"""Configuration for the JEPAGramRegPolicy third-party LeRobot plugin."""

from __future__ import annotations

from dataclasses import dataclass, field

from lerobot.configs import NormalizationMode, PreTrainedConfig
from lerobot.optim import AdamWConfig

VALID_GRAMREG_MODES = ("contact_transitive", "kalman_minimal", "balanced")
VALID_VISION_BACKBONES = ("spotlight_conv", "dinov2_vits14")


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
    latent_dim: int = 24
    hidden_dim: int = 192
    dropout: float = 0.05

    # Controllability / Contact-Transitive GramReg world-model parameters
    gramreg_mode: str = "contact_transitive"
    gramreg_horizon: int = 4
    temper_alpha: float = 0.25
    nullspace_weight: float = 0.65
    ctrl_threshold_rel: float = 1.0e-4
    obs_mp_safety: float = 1.30
    fisher_wachter_safety: float = 1.35
    impulse_cca_safety: float = 1.45
    min_var_per_ctrl_dim: float = 0.85
    ctc_window_size: int = 0
    gramreg_warmup_steps: int = 0
    subspace_lock_steps: int = 0

    # Multi-term training weights
    action_chunk_coeff: float = 1.0
    jepa_pred_coeff: float = 0.45
    idm_coeff: float = 0.60
    gramreg_coeff: float = 1.10

    # Online Contact-Switch Subspace MPC refinement during predict_action_chunk
    use_contact_switch_mpc: bool = True
    mpc_horizon: int = 4
    mpc_num_candidates: int = 24
    mpc_num_elites: int = 6
    mpc_noise_std: float = 0.18
    mpc_trust_weight: float = 0.35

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
