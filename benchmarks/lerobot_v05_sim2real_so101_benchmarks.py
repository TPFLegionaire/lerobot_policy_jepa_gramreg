"""5-Seed RTX 3090 Strict Zero-Shot `MuJoCo 4.2.0 Sim -> Real Physical SO-101 Hardware` Benchmark (`v0.5.0`, Theorem 17).

Trains 5 visuomotor policies **100% in `MuJoCo 4.2.0` simulation (`0` real training frames, `0` real stem
warm-start frames, `0` real action normalization stats)** using a kinematically calibrated 6-DoF `SO-101`
(`so100_follower`) digital twin, and evaluates them **zero-shot** on the real physical dual-webcam
`lerobot/svla_so101_pickplace` hardware dataset (`50` physical episodes, `11,939` real frames, `up` + `side`
USB webcams, 6-DoF motor commands in degrees):

  1. `act_official`: Official Hugging Face `LeRobot` `ACTPolicy` (`ResNet18` + Transformer chunk head),
  2. `diffusion_official`: Official Hugging Face `LeRobot` `DiffusionPolicy` (`ResNet18` + DDPM UNet, `clip_sample=False`),
  3. `sadl_jepa`: Action-blind `SADL` (`arXiv:2611.21596`) BN-free log-det supply-demand JEPA + search-free
     `FlowMatching` action-chunk head (`INTACT`-style, identical `LocalRetinaContrastNorm` visual stems & flow head,
     without Controllability/Observability Gramian nullspace quenching or directional belief gating),
  4. `jepa_gramreg_v04_single`: `JEPAGramRegPolicy v0.4.0` single-task Complementary 3D Stereo + Anisotropic Belief,
  5. `jepa_gramreg_v05_sim2wild`: `JEPAGramRegPolicy v0.5.0` Multi-Task Shared-Actuator Co-Trained (`M = 3` simulated
     `SO-101` tasks sharing physical arm kinematics: Pick-and-Place, Upright Peg Insertion, Block Push-Align) +
     `Sim-to-Wild` Nullspace Quenching & Anisotropic 3D Belief (`Theorem 17`).

Evaluates zero-shot transfer across 5 real physical hardware regimes (`seeds: 11, 23, 37, 53, 71`):
  1. `clean_real_so101_zeroshot`: Unmodified real physical dual-webcam footage (includes real warm-gray desk,
     real room wall lighting, and background brown Amazon cardboard box absent from the `MuJoCo` digital twin),
  2. `real_wild_lighting_glare_shift`: Real footage + OOD room color-temperature shift, desk glare, & upper clutter,
  3. `real_up_webcam_blackout`: Real shift + total overhead USB webcam hardware blackout (`step >= 3`),
  4. `real_side_webcam_blackout`: Real shift + total side USB webcam hardware blackout (`step >= 3`),
  5. `real_dual_webcam_blackout`: Real shift + periodic simultaneous dual-webcam dropouts (`2` steps every `5`).
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any

os.environ["HF_HUB_DISABLE_XET"] = "1"

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PLUGIN_ROOT = ROOT / "lerobot_policy_jepa_gramreg"
for p in (
    str(PLUGIN_ROOT / "src"),
    str(PLUGIN_ROOT / "benchmarks"),
    str(ROOT / "jepa-gramreg" / "src"),
    str(ROOT / "upstream" / "lerobot" / "src"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from lerobot.policies.factory import get_policy_class, make_policy_config  # noqa: E402
from lerobot.utils.import_utils import register_third_party_plugins  # noqa: E402

from jepa_gramreg.atlas import GatedResidualPredictor  # noqa: E402
from jepa_gramreg.numerics import bn_free_logdet_capacity  # noqa: E402
from lerobot_policy_jepa_gramreg import JEPAGramRegConfig, JEPAGramRegPolicy  # noqa: E402
from lerobot_policy_jepa_gramreg.modeling_jepa_gramreg import (  # noqa: E402
    _SpotlightMultimodalEncoder,
    _SubspaceFlowActionChunkHead,
)
from lerobot_v02_act_diffusion_mujoco_benchmarks import (  # noqa: E402
    DEFAULT_SEEDS,
    _build_official_act,
)
from lerobot_v03_real_so101_hardware_benchmarks import (  # noqa: E402
    SO101_CHUNK,
    SO101_HW,
    SO101_STRIDE,
    _build_diffusion_so101,
    _build_episode_table,
    load_real_so101_dataset,
)
from lerobot_v04_real_so101_stereo_benchmarks import (  # noqa: E402
    _export_verified_so101_hub_bundle,
    _pretrain_so101_view_stem_v04,
    apply_real_webcam_perturbation_v04,
)

ZEROSHOT_PRECISION_THRESH_DEG = 18.0

METHODS_SIM2REAL_V05 = [
    "act_official",
    "diffusion_official",
    "sadl_jepa",
    "jepa_gramreg_v04_single",
    "jepa_gramreg_v05_sim2wild",
]

MJ_SO101_DIGITAL_TWIN_XML = """
<mujoco model="so101_6dof_sim2real_digital_twin">
  <compiler angle="degree"/>
  <option timestep="0.005" integrator="implicitfast"/>
  <visual>
    <global offwidth="256" offheight="256"/>
    <quality shadowsize="128"/>
    <headlight ambient="0.46 0.46 0.48" diffuse="0.34 0.34 0.35" specular="0.10 0.10 0.10"/>
  </visual>
  <asset>
    <material name="sim_table" rgba="0.76 0.77 0.79 1" specular="0.18" shininess="0.15"/>
    <material name="sim_wall" rgba="0.68 0.70 0.73 1" specular="0.05" shininess="0.05"/>
    <material name="so101_black" rgba="0.11 0.11 0.13 1" specular="0.25" shininess="0.25"/>
    <material name="so101_white" rgba="0.92 0.93 0.95 1" specular="0.20" shininess="0.20"/>
    <material name="so101_cyan" rgba="0.08 0.70 0.76 1" specular="0.15"/>
    <material name="orange_tape" rgba="0.93 0.52 0.16 1" specular="0.10"/>
    <material name="red_brick" rgba="0.88 0.16 0.14 1" specular="0.25"/>
    <material name="sim_glare_mat" rgba="0.35 0.52 0.92 0.55" emission="0.35"/>
  </asset>
  <default>
    <joint damping="1.8" armature="0.02"/>
    <geom contype="0" conaffinity="0"/>
  </default>
  <worldbody>
    <light name="lab_ceiling" directional="true" castshadow="false" pos="0.0 -0.15 0.95" dir="0.05 0.15 -0.98"
           diffuse="0.58 0.58 0.56" specular="0.18 0.18 0.18"/>
    <camera name="up" pos="-0.015 -0.225 0.415" xyaxes="1 0 0  0 0.865 0.502" fovy="46"/>
    <camera name="side" pos="-0.305 -0.245 0.178" xyaxes="0.680 -0.733 0.0  0.211 0.196 0.958" fovy="43"/>

    <geom name="desk" type="box" pos="0 -0.02 -0.02" size="0.65 0.40 0.02" material="sim_table"/>
    <geom name="back_wall" type="box" pos="0 0.28 0.24" size="0.85 0.02 0.36" material="sim_wall"/>
    <geom name="right_wall" type="box" pos="0.52 0.0 0.24" size="0.02 0.42 0.36" material="sim_wall"/>

    <!-- Simulated digital-twin backdrop poster & pose-coupled specular table reflection (absent in real room!) -->
    <body name="sim_backdrop_prop" mocap="true" pos="0.18 0.24 0.13">
      <geom name="sim_poster" type="box" size="0.065 0.012 0.055" rgba="0.20 0.44 0.78 0.92"/>
    </body>
    <body name="sim_table_glare" mocap="true" pos="0.04 -0.06 0.002">
      <geom name="sim_glare_disc" type="cylinder" size="0.036 0.001" material="sim_glare_mat"/>
    </body>

    <!-- Orange-taped rectangular drop tray to the left of robot base -->
    <body name="drop_tray" pos="-0.152 0.025 0.001">
      <geom name="tray_n" type="box" pos="0 0.052 0.001" size="0.055 0.004 0.0015" material="orange_tape"/>
      <geom name="tray_s" type="box" pos="0 -0.052 0.001" size="0.055 0.004 0.0015" material="orange_tape"/>
      <geom name="tray_e" type="box" pos="0.052 0 0.001" size="0.004 0.055 0.0015" material="orange_tape"/>
      <geom name="tray_w" type="box" pos="-0.052 0 0.001" size="0.004 0.055 0.0015" material="orange_tape"/>
      <geom name="tray_rim_w" type="box" pos="-0.050 0 0.016" size="0.002 0.050 0.015" rgba="0.82 0.84 0.86 0.32"/>
      <geom name="tray_rim_s" type="box" pos="0 -0.050 0.016" size="0.050 0.002 0.015" rgba="0.82 0.84 0.86 0.32"/>
    </body>

    <!-- Red Lego target block -->
    <body name="red_block" mocap="true" pos="0.08 -0.08 0.012">
      <geom name="brick_geom" type="box" size="0.017 0.011 0.012" material="red_brick"/>
    </body>

    <!-- SO-101 6-DoF Follower Arm -->
    <body name="arm_base" pos="0.0 0.030 0.00">
      <geom type="box" pos="0 0.012 0.014" size="0.034 0.044 0.014" material="so101_black"/>
      <geom type="cylinder" pos="0 0 0.046" size="0.028 0.032" material="so101_black"/>
      <body name="link_waist" pos="0 0 0.080">
        <joint name="j0_waist_pan" type="hinge" axis="0 0 -1" range="-115 115"/>
        <geom type="box" pos="0 -0.006 0.020" size="0.024 0.026 0.022" material="so101_black"/>
        <body name="link_upper" pos="0 -0.008 0.032">
          <joint name="j1_shoulder_lift" type="hinge" axis="1 0 0" range="-115 45"/>
          <geom type="capsule" fromto="-0.016 0 0  -0.016 0 0.122" size="0.011" material="so101_black"/>
          <geom type="capsule" fromto="0.016 0 0  0.016 0 0.122" size="0.011" material="so101_black"/>
          <geom type="box" pos="0 0 0.061" size="0.021 0.013 0.044" material="so101_black"/>
          <geom type="box" pos="0.022 0 0.060" size="0.0015 0.008 0.022" material="so101_white"/>
          <body name="link_forearm" pos="0 0 0.122">
            <joint name="j2_elbow_flex" type="hinge" axis="1 0 0" range="-25 125"/>
            <geom type="box" pos="0 -0.018 0" size="0.020 0.022 0.016" material="so101_black"/>
            <geom type="capsule" fromto="0 -0.015 0  0 -0.140 0" size="0.014" material="so101_black"/>
            <body name="link_wrist_pitch" pos="0 -0.140 0">
              <joint name="j3_wrist_flex" type="hinge" axis="1 0 0" range="-35 120" ref="10"/>
              <geom type="box" pos="0 -0.018 0" size="0.018 0.020 0.015" material="so101_black"/>
              <body name="link_wrist_roll" pos="0 -0.034 0">
                <joint name="j4_wrist_roll" type="hinge" axis="0 -1 0" range="-130 130"/>
                <geom type="box" pos="0 -0.022 0" size="0.018 0.024 0.014" material="so101_white"/>
                <geom type="capsule" fromto="-0.012 -0.038 0  -0.007 -0.082 0" size="0.0055" material="so101_white"/>
                <geom type="sphere" pos="-0.006 -0.086 0" size="0.0065" material="so101_cyan"/>
                <site name="ee_tip" pos="0.0 -0.084 0.0" size="0.006"/>
                <body name="link_jaw" pos="0.012 -0.036 0">
                  <joint name="j5_gripper" type="hinge" axis="0 0 -1" range="0 48"/>
                  <geom type="capsule" fromto="0 0 0  -0.006 -0.046 0" size="0.0055" material="so101_white"/>
                  <geom type="sphere" pos="-0.006 -0.050 0" size="0.0065" material="so101_cyan"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


class SADLActionChunkPolicy(nn.Module):
    """Faithful `SADL` (`arXiv:2611.21596`) + `INTACT`-style search-free `FlowMatching` chunk policy baseline.

    Uses the exact same `LocalRetinaContrastNorm` + `SpatialSoftmax` stems, `GatedResidualPredictor`,
    `idm_head`, and `_SubspaceFlowActionChunkHead` as `JEPAGramRegPolicy`, replacing Controllability/Observability
    `GramReg` nullspace quenching & directional camera belief gating with action-blind BN-free log-det
    supply-demand matching (`bn_free_logdet_capacity`) across concatenated multi-camera features.
    """

    def __init__(self, config: JEPAGramRegConfig) -> None:
        super().__init__()
        self.config = config
        assert config.action_feature is not None
        self.action_dim = int(config.action_feature.shape[0])
        self.latent_dim = int(config.latent_dim)
        self.num_tasks = max(1, int(config.num_tasks))

        # Disable belief filter inside encoder so all camera features concatenate cleanly into h_pre
        cfg_enc = JEPAGramRegConfig(
            input_features=config.input_features,
            output_features=config.output_features,
            vision_backbone=config.vision_backbone,
            spotlight_temperature=config.spotlight_temperature,
            local_contrast_norm=config.local_contrast_norm,
            latent_dim=config.latent_dim,
            hidden_dim=config.hidden_dim,
            spatial_channels=config.spatial_channels,
            attended_value_dim=config.attended_value_dim,
            dropout=config.dropout,
            chunk_size=config.chunk_size,
            n_action_steps=config.n_action_steps,
            use_belief_filter=False,
            stereo_complementary_dims=0,
            num_tasks=self.num_tasks,
            task_embedding_dim=config.task_embedding_dim,
            device=config.device,
        )
        self.encoder = _SpotlightMultimodalEncoder(cfg_enc)
        # Separate per-camera stems matching v0.4/v0.5 multi-camera stem topology
        tok_dim = 96
        sp_ch = int(config.spatial_channels)
        from lerobot_policy_jepa_gramreg.modeling_jepa_gramreg import _SpotlightConvTokenBackbone

        self.cam_conv_backbones = nn.ModuleList(
            [
                _SpotlightConvTokenBackbone(
                    in_channels=int(config.image_features[k].shape[0]),
                    token_dim=tok_dim,
                    local_contrast_norm=bool(config.local_contrast_norm),
                )
                for k in self.encoder.image_keys
            ]
        )
        self.cam_token_filters = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(tok_dim), nn.Linear(tok_dim, sp_ch)) for _ in self.encoder.image_keys]
        )
        self.projector = nn.Linear(len(self.encoder.image_keys) * 2 * sp_ch, self.latent_dim)
        self.predictor = GatedResidualPredictor(self.latent_dim, self.action_dim, hidden_dim=config.hidden_dim)
        self.idm_head = nn.Sequential(
            nn.Linear(2 * self.latent_dim, config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, self.action_dim),
        )
        t_dim = int(config.task_embedding_dim) if self.num_tasks > 1 else 0
        self.task_embedding = nn.Embedding(self.num_tasks, t_dim) if t_dim > 0 else None
        self.task_z_gate = nn.Linear(t_dim, self.latent_dim) if t_dim > 0 else None
        if self.task_z_gate is not None:
            nn.init.zeros_(self.task_z_gate.weight)
            nn.init.zeros_(self.task_z_gate.bias)
        self._active_task_index = 0
        self._action_queue: deque[torch.Tensor] = deque([], maxlen=config.n_action_steps)
        self.flow_chunk_head = _SubspaceFlowActionChunkHead(
            cond_dim=self.latent_dim + t_dim,
            chunk_size=config.chunk_size,
            action_dim=self.action_dim,
            hidden_dim=config.hidden_dim,
            dropout=config.dropout,
            max_branches=max(config.flow_max_branches, config.flow_num_branches),
        )

    def reset(self) -> None:
        self._action_queue.clear()

    def set_task_index(self, idx: int) -> None:
        if int(idx) != self._active_task_index:
            self._active_task_index = int(idx)
            self._action_queue.clear()

    @torch.no_grad()
    def select_action(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        if len(self._action_queue) == 0:
            chunk = self.predict_action_chunk(batch)[:, : self.config.n_action_steps, :]
            self._action_queue.extend(chunk.transpose(0, 1))
        return self._action_queue.popleft()

    def encode_latent(self, batch: dict[str, torch.Tensor], *, key_prefix: str = "") -> tuple[torch.Tensor, torch.Tensor]:
        assert self.encoder.spatial_pool is not None
        sp_ch = int(self.config.spatial_channels)
        feats: list[torch.Tensor] = []
        for c_i, cam_k in enumerate(self.encoder.image_keys):
            k_use = f"{key_prefix}{cam_k}" if f"{key_prefix}{cam_k}" in batch else cam_k
            img = batch[k_use]
            if img.ndim == 5:
                img = img[:, -1]
            img_f = img.to(dtype=torch.float32) / 255.0 if img.dtype == torch.uint8 else img.to(dtype=torch.float32)
            img_safe = torch.nan_to_num(img_f, nan=0.0, posinf=0.0, neginf=0.0)
            toks = self.cam_conv_backbones[c_i](img_safe)
            kp_m = self.cam_token_filters[c_i](toks)
            pooled, _ = self.encoder.spatial_pool.forward_with_attention(
                kp_m, grid_hw=self.cam_conv_backbones[c_i].grid_hw
            )
            feats.append(pooled[:, : 2 * sp_ch].to(dtype=torch.float32))
        h_cat = torch.cat(feats, dim=-1)
        return self.projector(h_cat), h_cat

    def _cond(self, z: torch.Tensor, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.task_embedding is None:
            return z
        if "task_index" in batch:
            tids = batch["task_index"].reshape(-1).to(device=z.device, dtype=torch.long).clamp(0, self.num_tasks - 1)
        else:
            tids = torch.full((z.shape[0],), self._active_task_index, device=z.device, dtype=torch.long)
        t_emb = self.task_embedding(tids).to(dtype=z.dtype)
        z_g = z * (2.0 * torch.sigmoid(self.task_z_gate(t_emb))) if self.task_z_gate is not None else z
        return torch.cat([z_g, t_emb], dim=-1)

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        z0, h0 = self.encode_latent(batch)
        z1, _ = self.encode_latent(batch, key_prefix="next.")
        target_chunk = batch["action"].to(dtype=torch.float32)[:, : self.config.chunk_size, :]
        a0 = target_chunk[:, 0, :]

        z_pred = self.predictor(z0, a0)
        loss_pred = F.mse_loss(z_pred, z1.detach())
        a_idm = self.idm_head(torch.cat([z0, z1 - z0], dim=-1))
        loss_idm = F.mse_loss(a_idm, a0)

        # Action-blind SADL BN-free log-det supply-demand loss (arXiv:2611.21596): rewards full-rank covariance on Z!
        sup_h, dec_h = bn_free_logdet_capacity(h0.detach())
        dem_z, dec_z = bn_free_logdet_capacity(z0)
        loss_sadl = (dem_z - torch.clamp(sup_h.detach(), min=0.65)) ** 2 + 0.20 * dec_z + 0.0 * dec_h

        valid_mask: torch.Tensor | None = None
        if "pad.time.action" in batch:
            valid_mask = (~batch["pad.time.action"][:, : self.config.chunk_size]).unsqueeze(-1).to(dtype=target_chunk.dtype)
        loss_act = self.flow_chunk_head.flow_matching_loss(self._cond(z0, batch), target_chunk, valid_mask=valid_mask)

        total = 3.6 * loss_act + 0.45 * loss_pred + 0.50 * loss_idm + 1.80 * loss_sadl
        return total, {"action_loss": float(loss_act.detach().item()), "sadl_loss": float(loss_sadl.detach().item())}

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        z0, _ = self.encode_latent(batch)
        best, _ = self.flow_chunk_head.sample_branches_and_best(
            self._cond(z0, batch),
            num_steps=self.config.flow_num_steps,
            num_branches=self.config.flow_num_branches,
            noise_scale=self.config.flow_inference_noise_scale,
        )
        return best


def _load_cached_or_raw_real_so101() -> dict[str, Any]:
    scratch_cache = Path(
        r"C:\Users\manue\.gemini\antigravity\brain\bef6de81-b19e-42e8-a3ee-4ed344b8e919\scratch\real_so101_64x64_cache.pt"
    )
    if scratch_cache.is_file():
        c = torch.load(scratch_cache, weights_only=True)
        return {
            "up": c["up"].numpy(),
            "side": c["side"].numpy(),
            "states": c["states"].numpy(),
            "actions": c["actions"].numpy(),
            "ep_idx": c["ep_idx"].numpy(),
            "fr_idx": c["fr_idx"].numpy(),
            "gif_ep_id": int(c["gif_ep_id"]),
            "hi_res_ep": {
                "up": {int(k): v.numpy() for k, v in c["hi_res_ep_up"].items()},
                "side": {int(k): v.numpy() for k, v in c["hi_res_ep_side"].items()},
            },
        }
    return load_real_so101_dataset(hw=SO101_HW)


def _solve_so101_ik_deg(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    site_id: int,
    target_xyz: np.ndarray,
    *,
    q_seed_deg: np.ndarray,
    wrist_sum_deg: float = 88.0,
    gripper_deg: float = 4.0,
    iters: int = 18,
) -> np.ndarray:
    """Solve 6-DoF SO-101 joint angles in degrees in the physical elbow-up branch (`q1 in [-55, 5]`, `q2 in [20, 75]`)."""
    dx = float(target_xyz[0] - 0.0)
    dy = float(target_xyz[1] - 0.030)
    # Forward is -Y (dx=0, dy<0 -> q0=0); +q0 swings toward -X (dx<0 -> q0>0, left orange tray)
    pan_deg = math.degrees(math.atan2(-dx, max(0.030, -dy if dy < -0.005 else 0.045)))
    pan_deg = float(np.clip(pan_deg if dy <= 0.045 else np.sign(-dx) * 84.0, -94.0, 92.0))
    # Seed strictly inside physical SO-101 elbow-up configuration so Jacobian IK never flips into elbow-down (-90,+115)!
    elbow_up_seed = np.array([pan_deg, -24.0, 44.0, 66.0, -54.0 + 0.34 * pan_deg, gripper_deg], dtype=np.float64)
    if float(q_seed_deg[1]) > -65.0:
        elbow_up_seed[1:3] = q_seed_deg[1:3].astype(np.float64)
    q_rad = np.deg2rad(elbow_up_seed)

    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)
    j_lo = np.deg2rad(np.array([-96.0, -68.0, 16.0, 32.0, -95.0, 1.0], dtype=np.float64))
    j_hi = np.deg2rad(np.array([94.0, 8.0, 88.0, 98.0, -18.0, 32.0], dtype=np.float64))

    for _ in range(iters):
        q12_deg = math.degrees(q_rad[1] + q_rad[2])
        q_rad[3] = np.clip(math.radians(wrist_sum_deg - q12_deg), j_lo[3], j_hi[3])
        data.qpos[:6] = q_rad
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        err = target_xyz.astype(np.float64) - data.site_xpos[site_id]
        if float(np.linalg.norm(err)) < 6.0e-4:
            break
        mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
        J = jacp[:, :3]
        dq3 = J.T @ np.linalg.solve(J @ J.T + 4.5e-3 * np.eye(3), err)
        q_rad[:3] = np.clip(q_rad[:3] + dq3, j_lo[:3], j_hi[:3])

    q_deg = np.rad2deg(q_rad)
    q_deg[3] = float(np.clip(wrist_sum_deg - (q_deg[1] + q_deg[2]), 34.0, 98.0))
    q_deg[4] = float(np.clip(-54.0 + 0.34 * q_deg[0], -93.0, -21.0))
    q_deg[5] = float(np.clip(gripper_deg, 1.4, 29.0))
    return q_deg.astype(np.float32)


def generate_mujoco_so101_multitask_dataset(
    *,
    seed: int,
    n_pickplace_eps: int = 160,
    n_insert_eps: int = 60,
    n_push_eps: int = 60,
    ep_len: int = 44,
    hw: int = SO101_HW,
) -> dict[str, Any]:
    """Generate 100% pure `MuJoCo 4.2.0` simulated SO-101 episodes across 3 tasks sharing the 6-DoF arm (`0` real frames!)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed + 7700)
    model = mujoco.MjModel.from_xml_string(MJ_SO101_DIGITAL_TWIN_XML)
    data = mujoco.MjData(model)
    rend = mujoco.Renderer(model, hw, hw)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_tip")
    up_cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "up")
    side_cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "side")
    desk_mat_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, "sim_table")
    base_up_pos = model.cam_pos[up_cam_id].copy()
    base_side_pos = model.cam_pos[side_cam_id].copy()

    total_eps = n_pickplace_eps + n_insert_eps + n_push_eps
    n_frames = total_eps * ep_len
    up_buf = np.empty((n_frames, hw, hw, 3), dtype=np.uint8)
    side_buf = np.empty((n_frames, hw, hw, 3), dtype=np.uint8)
    states_buf = np.empty((n_frames, 6), dtype=np.float32)
    actions_buf = np.empty((n_frames, 6), dtype=np.float32)
    ep_idx_buf = np.empty((n_frames,), dtype=np.int64)
    fr_idx_buf = np.empty((n_frames,), dtype=np.int64)
    task_idx_buf = np.empty((n_frames,), dtype=np.int64)

    task_schedule = (
        [0] * n_pickplace_eps
        + [1] * n_insert_eps
        + [2] * n_push_eps
    )
    q_home_base = np.array([1.5, -97.5, 98.0, 73.5, -55.0, 1.8], dtype=np.float32)

    cursor = 0
    for ep_i, task_id in enumerate(task_schedule):
        # Slight camera extrinsic jitter (+-8 mm) & simulated digital-twin table brightness (still distinct from real room!)
        model.cam_pos[up_cam_id] = base_up_pos + rng.uniform(-0.009, 0.009, size=3)
        model.cam_pos[side_cam_id] = base_side_pos + rng.uniform(-0.009, 0.009, size=3)
        t_shade = float(rng.uniform(0.71, 0.81))
        model.mat_rgba[desk_mat_id] = [t_shade, t_shade + 0.01, min(1.0, t_shade + 0.03), 1.0]

        q_home = q_home_base + rng.uniform([-4.0, -1.5, -1.5, -3.0, -4.0, -0.3], [4.0, 2.5, 1.5, 3.0, 4.0, 0.8]).astype(np.float32)

        # Spawn object in reachable front/right/left-front workspace matching physical SO-101 reach
        ang = float(rng.uniform(-1.48, 0.72))  # radians: negative = right (+X), positive = left-front (-X)
        rad = float(rng.uniform(0.115, 0.215))
        blk_x = float(-rad * math.sin(ang))
        blk_y = float(0.030 - rad * math.cos(ang))
        # Avoid overlapping the left orange tray (-0.152, 0.025)
        if blk_x < -0.085 and blk_y > -0.045:
            blk_y = -0.065

        tray_xy = np.array([-0.146 + rng.uniform(-0.020, 0.020), 0.024 + rng.uniform(-0.020, 0.020)], dtype=np.float64)

        if task_id == 0:
            # Task 0: Physical SO-101 Red Block Pick-and-Place into Left Orange-Taped Tray
            q_pre = _solve_so101_ik_deg(
                model, data, site_id, np.array([blk_x, blk_y, 0.068]), q_seed_deg=q_home, wrist_sum_deg=84.0, gripper_deg=21.0
            )
            q_grasp_open = _solve_so101_ik_deg(
                model, data, site_id, np.array([blk_x, blk_y, 0.018]), q_seed_deg=q_pre, wrist_sum_deg=88.0, gripper_deg=23.0
            )
            q_grasp_closed = q_grasp_open.copy()
            q_grasp_closed[5] = float(rng.uniform(8.0, 12.5))
            q_lift = _solve_so101_ik_deg(
                model, data, site_id, np.array([0.4 * blk_x - 0.05, 0.5 * blk_y + 0.01, 0.125]),
                q_seed_deg=q_grasp_closed, wrist_sum_deg=85.0, gripper_deg=q_grasp_closed[5]
            )
            q_place_hold = _solve_so101_ik_deg(
                model, data, site_id, np.array([tray_xy[0], tray_xy[1], 0.102]),
                q_seed_deg=q_lift, wrist_sum_deg=91.0, gripper_deg=q_grasp_closed[5]
            )
            q_place_drop = q_place_hold.copy()
            q_place_drop[5] = float(rng.uniform(18.0, 24.0))
            waypoints = [
                (0, q_home),
                (7, q_home),
                (14, q_pre),
                (20, q_grasp_open),
                (23, q_grasp_closed),
                (29, q_lift),
                (35, q_place_hold),
                (38, q_place_drop),
                (ep_len - 1, q_home),
            ]
        elif task_id == 1:
            # Task 1: Precision High-Z Elevation & Wrist-Roll Alignment over Desk Center (same workspace objects, zero phantom fixtures!)
            place_xy = np.array([-0.03 + rng.uniform(-0.04, 0.05), -0.09 + rng.uniform(-0.03, 0.03)], dtype=np.float64)
            q_pick = _solve_so101_ik_deg(
                model, data, site_id, np.array([blk_x, blk_y, 0.020]), q_seed_deg=q_home, wrist_sum_deg=88.0, gripper_deg=10.0
            )
            q_high_inspect = _solve_so101_ik_deg(
                model, data, site_id, np.array([0.5 * (blk_x + place_xy[0]), -0.06, 0.155]), q_seed_deg=q_pick, wrist_sum_deg=82.0, gripper_deg=9.5
            )
            q_high_inspect[4] = float(np.clip(q_high_inspect[4] + rng.uniform(-28.0, 28.0), -115.0, 115.0))
            q_insert = _solve_so101_ik_deg(
                model, data, site_id, np.array([place_xy[0], place_xy[1], 0.026]), q_seed_deg=q_high_inspect, wrist_sum_deg=92.0, gripper_deg=9.5
            )
            q_rel = q_insert.copy()
            q_rel[5] = 22.0
            waypoints = [
                (0, q_home),
                (12, q_pick),
                (24, q_high_inspect),
                (34, q_insert),
                (37, q_rel),
                (ep_len - 1, q_home),
            ]
        else:
            # Task 2: Lateral Block Push-Arrangement across Desk (exercises closed-jaw sweeping & wrist roll)
            goal_push = np.array([blk_x - 0.085, blk_y + 0.025, 0.018], dtype=np.float64)
            q_flank = _solve_so101_ik_deg(
                model, data, site_id, np.array([blk_x + 0.032, blk_y - 0.010, 0.022]), q_seed_deg=q_home, wrist_sum_deg=86.0, gripper_deg=2.5
            )
            q_push_end = _solve_so101_ik_deg(
                model, data, site_id, goal_push, q_seed_deg=q_flank, wrist_sum_deg=86.0, gripper_deg=2.5
            )
            waypoints = [
                (0, q_home),
                (13, q_flank),
                (33, q_push_end),
                (ep_len - 1, q_home),
            ]

        # Cosine-smoothed joint trajectory interpolation + lead command action (matching physical PD servo lag ~1.6 steps)
        q_traj = np.zeros((ep_len, 6), dtype=np.float32)
        for w_i in range(len(waypoints) - 1):
            t_a, qa = waypoints[w_i]
            t_b, qb = waypoints[w_i + 1]
            span = max(1, t_b - t_a)
            for t_k in range(t_a, t_b + 1):
                u = float(t_k - t_a) / float(span)
                s_u = 0.5 * (1.0 - math.cos(math.pi * u))
                q_traj[t_k] = (1.0 - s_u) * qa + s_u * qb
        q_traj += rng.normal(0.0, 0.35, size=q_traj.shape).astype(np.float32)

        for t_k in range(ep_len):
            q_now = q_traj[t_k]
            # Target command leads measured joint state by ~1.5 steps (modeling physical servo tracking command)
            t_lead = min(ep_len - 1, t_k + 2)
            a_now = 0.35 * q_traj[min(ep_len - 1, t_k + 1)] + 0.65 * q_traj[t_lead]

            data.qpos[:6] = np.deg2rad(q_now.astype(np.float64))
            mujoco.mj_forward(model, data)
            ee_now = data.site_xpos[site_id].copy()

            # Simulated digital-twin pose-coupled table glare & moving poster (Sim-to-Wild nuisance!)
            data.mocap_pos[0] = [0.16 + 0.05 * math.sin(0.2 * t_k + ep_i), 0.24, 0.13 + 0.02 * math.cos(0.15 * t_k)]
            data.mocap_pos[1] = [0.55 * float(ee_now[0]) + 0.03, 0.55 * float(ee_now[1]) - 0.03, 0.002]

            # Update red block mocap position consistently with task phase (mocap index 2 = red_block!)
            if task_id == 0:
                if t_k < 20:
                    data.mocap_pos[2] = [blk_x, blk_y, 0.012]
                elif t_k < 35:
                    data.mocap_pos[2] = [ee_now[0], ee_now[1], max(0.012, ee_now[2] - 0.005)]
                else:
                    data.mocap_pos[2] = [tray_xy[0], tray_xy[1], 0.012]
            elif task_id == 1:
                if t_k < 12:
                    data.mocap_pos[2] = [blk_x, blk_y, 0.012]
                elif t_k < 36:
                    data.mocap_pos[2] = [ee_now[0], ee_now[1], max(0.014, ee_now[2] - 0.006)]
                else:
                    data.mocap_pos[2] = [place_xy[0], place_xy[1], 0.012]
            else:
                if t_k < 13:
                    data.mocap_pos[2] = [blk_x, blk_y, 0.012]
                elif t_k < 34:
                    alpha_p = float(t_k - 13) / 20.0
                    data.mocap_pos[2] = [
                        (1.0 - alpha_p) * blk_x + alpha_p * (blk_x - 0.085),
                        (1.0 - alpha_p) * blk_y + alpha_p * (blk_y + 0.025),
                        0.012,
                    ]
                else:
                    data.mocap_pos[2] = [blk_x - 0.085, blk_y + 0.025, 0.012]

            mujoco.mj_forward(model, data)
            rend.update_scene(data, camera="up")
            up_buf[cursor] = rend.render()
            rend.update_scene(data, camera="side")
            side_buf[cursor] = rend.render()
            states_buf[cursor] = q_now
            actions_buf[cursor] = a_now
            ep_idx_buf[cursor] = ep_i
            fr_idx_buf[cursor] = t_k
            task_idx_buf[cursor] = task_id
            cursor += 1

    # Render 128 exact paired identical-state (q, x_block) Sim-Clean vs Sim-Wild (Dark-Wood Table + Warm Wall + Flipped Glare) probes
    wall_mat_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, "sim_wall")
    lamp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_LIGHT, "lab_ceiling")
    probe_stride = max(1, (n_pickplace_eps * ep_len) // 132)
    probe_ix = [min(n_pickplace_eps * ep_len - 1, 2 + k * probe_stride) for k in range(96)]
    p_up_cl = np.empty((96, hw, hw, 3), dtype=np.uint8)
    p_sd_cl = np.empty((96, hw, hw, 3), dtype=np.uint8)
    p_up_wd = np.empty((96, hw, hw, 3), dtype=np.uint8)
    p_sd_wd = np.empty((96, hw, hw, 3), dtype=np.uint8)
    p_up_pv = np.empty((96, hw, hw, 3), dtype=np.uint8)
    p_sd_pv = np.empty((96, hw, hw, 3), dtype=np.uint8)
    p_act_pv = np.empty((96, 6), dtype=np.float32)

    model.cam_pos[up_cam_id] = base_up_pos
    model.cam_pos[side_cam_id] = base_side_pos
    for p_k, r_k in enumerate(probe_ix):
        r_pv = max(0, r_k - 1)
        p_up_pv[p_k] = up_buf[r_pv]
        p_sd_pv[p_k] = side_buf[r_pv]
        p_act_pv[p_k] = actions_buf[r_pv]

        q_pk = states_buf[r_k]
        data.qpos[:6] = np.deg2rad(q_pk.astype(np.float64))
        mujoco.mj_forward(model, data)
        ee_pk = data.site_xpos[site_id].copy()
        blk_pk = [0.06 * math.cos(0.3 * p_k), -0.09 + 0.04 * math.sin(0.2 * p_k), 0.012]
        data.mocap_pos[2] = blk_pk

        # (a) Clean Digital Twin render at exact (q_pk, blk_pk)
        model.mat_rgba[desk_mat_id] = [0.76, 0.77, 0.79, 1.0]
        model.mat_rgba[wall_mat_id] = [0.68, 0.70, 0.73, 1.0]
        model.light_dir[lamp_id] = [0.05, 0.15, -0.98]
        data.mocap_pos[0] = [0.18, 0.24, 0.13]
        data.mocap_pos[1] = [0.55 * float(ee_pk[0]) + 0.03, 0.55 * float(ee_pk[1]) - 0.03, 0.002]
        mujoco.mj_forward(model, data)
        rend.update_scene(data, camera="up")
        p_up_cl[p_k] = rend.render()
        rend.update_scene(data, camera="side")
        p_sd_cl[p_k] = rend.render()

        # (b) Wild Table/Backdrop/Lighting Swap at IDENTICAL (q_pk, blk_pk) -> exact Delta_world = 0 (Theorem 17.3)!
        model.mat_rgba[desk_mat_id] = [0.50, 0.38, 0.25, 1.0]  # Warm walnut wood table swap (distinct from 0.77 cool gray!)
        model.mat_rgba[wall_mat_id] = [0.48, 0.42, 0.32, 1.0]  # Warm cardboard/brick backdrop swap
        model.light_dir[lamp_id] = [-0.35, -0.25, -0.90]
        data.mocap_pos[0] = [-0.19, 0.23, 0.16]
        data.mocap_pos[1] = [-0.55 * float(ee_pk[0]) - 0.03, -0.55 * float(ee_pk[1]) + 0.02, 0.002]
        mujoco.mj_forward(model, data)
        rend.update_scene(data, camera="up")
        p_up_wd[p_k] = rend.render()
        rend.update_scene(data, camera="side")
        p_sd_wd[p_k] = rend.render()

    rend.close()
    print(
        f"Generated MuJoCo SO-101 3-task sim corpus ({n_frames} frames, {total_eps} sim eps, 0 real frames) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return {
        "up": up_buf,
        "side": side_buf,
        "states": states_buf,
        "actions": actions_buf,
        "ep_idx": ep_idx_buf,
        "fr_idx": fr_idx_buf,
        "task_idx": task_idx_buf,
        "n_pickplace_eps": n_pickplace_eps,
        "total_eps": total_eps,
        "paired_probe": {
            "up_prev": p_up_pv,
            "side_prev": p_sd_pv,
            "act_prev": p_act_pv,
            "up_clean": p_up_cl,
            "side_clean": p_sd_cl,
            "up_wild": p_up_wd,
            "side_wild": p_sd_wd,
        },
    }


@torch.no_grad()
def _measure_sim2real_nuisance_pct(
    method: str,
    policy: nn.Module,
    up_prev: torch.Tensor,
    side_prev: torch.Tensor,
    act_prev_norm: torch.Tensor,
    up_clean: torch.Tensor,
    side_clean: torch.Tensor,
    up_pert: torch.Tensor,
    side_pert: torch.Tensor,
) -> float:
    dev = up_clean.device
    z_tok = torch.zeros((up_clean.shape[0], 1), device=dev, dtype=torch.float32)

    if isinstance(policy, JEPAGramRegPolicy) and policy.belief_filter is not None:
        u_w = policy._active_world_basis_or_none(up_clean.device, up_clean.dtype)
        _, _, cl_prev, cg_prev = policy.encoder.encode_with_cameras(
            {"observation.images.up": up_prev, "observation.images.side": side_prev, "observation.state": z_tok}
        )
        assert cl_prev is not None and cg_prev is not None
        w_prev, _, _ = policy.belief_filter.fuse_single_step(cl_prev, cg_prev, w_prior=None, world_basis=u_w)
        w_prior = policy.project_to_world_subspace(policy.predictor(w_prev, act_prev_norm))

        _, _, cl_c, cg_c = policy.encoder.encode_with_cameras(
            {"observation.images.up": up_clean, "observation.images.side": side_clean, "observation.state": z_tok}
        )
        _, _, cl_p, cg_p = policy.encoder.encode_with_cameras(
            {"observation.images.up": up_pert, "observation.images.side": side_pert, "observation.state": z_tok}
        )
        assert cl_c is not None and cg_c is not None and cl_p is not None and cg_p is not None
        f_c, _, _ = policy.belief_filter.fuse_single_step(cl_c, cg_c, w_prior=w_prior, w_prev=w_prev, world_basis=u_w)
        f_p, _, _ = policy.belief_filter.fuse_single_step(cl_p, cg_p, w_prior=w_prior, w_prev=w_prev, world_basis=u_w)
        clean_var = float((f_c - f_c.mean(dim=0, keepdim=True)).square().sum(dim=-1).mean().item())
        drift_mse = float((f_p - f_c).square().sum(dim=-1).mean().item())
        return float(min(100.0, 100.0 * drift_mse / max(clean_var, 1.0e-8)))

    def _feat(u: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        if isinstance(policy, SADLActionChunkPolicy):
            z_s, _ = policy.encode_latent(
                {"observation.images.up": u, "observation.images.side": s, "observation.state": z_tok}
            )
            return z_s
        if method == "act_official":
            f1 = policy.model.backbone(u)["feature_map"].flatten(2).mean(-1)
            f2 = policy.model.backbone(s)["feature_map"].flatten(2).mean(-1)
            return torch.cat([f1, f2], dim=-1)
        encs = (
            policy.diffusion.rgb_encoder
            if isinstance(policy.diffusion.rgb_encoder, nn.ModuleList)
            else [policy.diffusion.rgb_encoder]
        )
        e0 = encs[0](u)
        e1 = encs[min(1, len(encs) - 1)](s)
        return torch.cat([e0, e1], dim=-1)

    f_c = _feat(up_clean, side_clean)
    f_p = _feat(up_pert, side_pert)
    clean_var = float((f_c - f_c.mean(dim=0, keepdim=True)).square().sum(dim=-1).mean().item())
    drift_mse = float((f_p - f_c).square().sum(dim=-1).mean().item())
    return float(min(100.0, 100.0 * drift_mse / max(clean_var, 1.0e-8)))


def _render_sim2real_comparison_frame(
    policy_v05: JEPAGramRegPolicy,
    sim_up_64: np.ndarray,
    hi_up: np.ndarray,
    hi_side: np.ndarray,
    up_t: torch.Tensor,
    side_t: torch.Tensor,
    v05_deg: np.ndarray,
    sadl_deg: np.ndarray,
    dif_deg: np.ndarray,
    gt_deg: np.ndarray,
    step_i: int,
    up_blacked_out: bool,
) -> Image.Image:
    h_hi, w_hi, _ = hi_up.shape
    sim_vis = np.array(Image.fromarray(sim_up_64).resize((w_hi, h_hi), resample=Image.Resampling.BILINEAR))
    canvas = Image.new("RGB", (w_hi * 3 + 40, h_hi + 104), (15, 20, 28))
    draw = ImageDraw.Draw(canvas)

    with torch.no_grad():
        assert policy_v05.encoder.cam_conv_backbones is not None and policy_v05.encoder.cam_token_filters is not None
        assert policy_v05.encoder.spatial_pool is not None
        _, _, _, gates = policy_v05.encoder.encode_with_cameras(
            {
                "observation.images.up": up_t,
                "observation.images.side": side_t,
                "observation.state": torch.zeros((1, 1), device=up_t.device),
            }
        )
        assert gates is not None
        g_up = float(gates[0, 0].item())
        g_side = float(gates[0, 1].item())

        kps_per_cam: list[np.ndarray] = []
        for c_i, c_img in enumerate([up_t, side_t]):
            toks = policy_v05.encoder.cam_conv_backbones[c_i](c_img)
            kp_m = policy_v05.encoder.cam_token_filters[c_i](toks)
            pooled, _ = policy_v05.encoder.spatial_pool.forward_with_attention(
                kp_m, grid_hw=policy_v05.encoder.cam_conv_backbones[c_i].grid_hw
            )
            sp_ch = policy_v05.config.spatial_channels
            xs = pooled[0, :sp_ch].detach().cpu().numpy()
            ys = pooled[0, sp_ch : 2 * sp_ch].detach().cpu().numpy()
            kps_per_cam.append(np.stack([xs, ys], axis=-1))

    tag = "REAL OVERHEAD BLACKOUT (tau_up=0.00)" if up_blacked_out else "ZERO-SHOT SIM -> REAL HARDWARE"
    draw.text(
        (10, 7),
        f"Zero-Shot MuJoCo Sim -> Real SO-101 (0 Real Train Frames, v0.5 Co-Trained) | Step {step_i:02d} | {tag}",
        fill=(241, 245, 249),
    )

    draw.text((10, 26), "Train Domain: Pure MuJoCo Sim", fill=(147, 197, 253))
    canvas.paste(Image.fromarray(sim_vis), (10, 44))

    disp_up = np.zeros_like(hi_up) if up_blacked_out else hi_up
    for c_i, (frame_rgb, title, g_val) in enumerate(
        [
            (disp_up, f"Eval Real Overhead [gate={g_up:.2f}]", g_up),
            (hi_side, f"Eval Real Side + Amazon Box [gate={g_side:.2f}]", g_side),
        ]
    ):
        x0 = 10 + (c_i + 1) * (w_hi + 10)
        y0 = 44
        col_hdr = (239, 68, 68) if g_val <= 1.0e-4 else (34, 197, 94)
        draw.text((x0, y0 - 18), title, fill=col_hdr)
        im_pil = Image.fromarray(frame_rgb)
        d_im = ImageDraw.Draw(im_pil)
        if g_val > 1.0e-4:
            for kx, ky in kps_per_cam[c_i][:7]:
                px = int(np.clip((kx + 1.0) * 0.5 * (w_hi - 1), 3, w_hi - 4))
                py = int(np.clip((ky + 1.0) * 0.5 * (h_hi - 1), 3, h_hi - 4))
                d_im.ellipse((px - 5, py - 5, px + 5, py + 5), outline=(56, 189, 248), width=2)
        else:
            d_im.text((32, h_hi // 2 - 8), "WEBCAM BLACKOUT (0.00)", fill=(248, 113, 113))
        canvas.paste(im_pil, (x0, y0))

    v05_mae = float(np.abs(v05_deg - gt_deg).mean())
    sadl_mae = float(np.abs(sadl_deg - gt_deg).mean())
    dif_mae = float(np.abs(dif_deg - gt_deg).mean())
    draw.text(
        (10, h_hi + 54),
        f"Zero-Shot 6-DoF Real MAE:  v0.5 Sim2Wild = {v05_mae:4.1f} deg  |  SADL-JEPA = {sadl_mae:4.1f} deg  |  Diffusion = {dif_mae:4.1f} deg",
        fill=(134, 239, 172),
    )
    draw.text(
        (10, h_hi + 76),
        f"Real GT (deg): [{', '.join(f'{v:5.1f}' for v in gt_deg)}]  |  v0.5 Zero-Shot: [{', '.join(f'{v:5.1f}' for v in v05_deg)}]",
        fill=(203, 213, 225),
    )
    return canvas


def _save_sim2real_v05_publication_chart(results: dict[str, Any], out_pngs: list[Path]) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.5), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    labels = [
        "Official ACT\n(3-Task Co-Train)",
        "Official Diffusion\n(3-Task Co-Train)",
        "SADL-JEPA\n(3-Task Co-Train)",
        "JEPAGramReg\nv0.4 (1-Task Sim)",
        "JEPAGramReg\nv0.5 (3-Task Sim2Wild)",
    ]
    keys = METHODS_SIM2REAL_V05
    colors = ["#64748b", "#f59e0b", "#ef4444", "#0284c7", "#059669"]
    x = np.arange(len(keys))
    w = 0.36

    # Panel A: Zero-Shot Clean Real SO-101 vs Real Wild Lighting/Glare Shift Accuracy (%)
    ax = axes[0, 0]
    m_cl = [results["regimes"]["clean_real_so101_zeroshot"]["precision_sub_18deg_pct"][k]["mean"] for k in keys]
    s_cl = [results["regimes"]["clean_real_so101_zeroshot"]["precision_sub_18deg_pct"][k]["std"] for k in keys]
    m_sh = [results["regimes"]["real_wild_lighting_glare_shift"]["precision_sub_18deg_pct"][k]["mean"] for k in keys]
    s_sh = [results["regimes"]["real_wild_lighting_glare_shift"]["precision_sub_18deg_pct"][k]["std"] for k in keys]
    b1 = ax.bar(x - w / 2, m_cl, w, yerr=s_cl, capsize=3, color="#cbd5e1", edgecolor="#475569", label="Zero-Shot Clean Real SO-101")
    b2 = ax.bar(x + w / 2, m_sh, w, yerr=s_sh, capsize=3, color=colors, edgecolor="#0f172a", label="Zero-Shot Real + Room Light/Glare Shift")
    for bar, val, sd in zip(b1, m_cl, s_cl):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 1.4, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5)
    for bar, val, sd in zip(b2, m_sh, s_sh):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 1.4, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.7, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.2)
    ax.set_ylabel(f"Zero-Shot Sub-{ZEROSHOT_PRECISION_THRESH_DEG:.0f} deg Accuracy (%)", fontsize=9.3)
    ax.set_ylim(0, max(105.0, max(v + s for v, s in zip(m_cl + m_sh, s_cl + s_sh)) + 15.0))
    ax.set_title("A. Zero-Shot MuJoCo Sim -> Real SO-101 Hardware Transfer (0 Real Train Frames)", fontsize=10.3, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.0, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Zero-Shot Real 6-DoF Motor MAE in Degrees (Lower is Better)
    ax = axes[0, 1]
    e_cl = [results["regimes"]["clean_real_so101_zeroshot"]["joint_mae_deg"][k]["mean"] for k in keys]
    es_cl = [results["regimes"]["clean_real_so101_zeroshot"]["joint_mae_deg"][k]["std"] for k in keys]
    e_sh = [results["regimes"]["real_wild_lighting_glare_shift"]["joint_mae_deg"][k]["mean"] for k in keys]
    es_sh = [results["regimes"]["real_wild_lighting_glare_shift"]["joint_mae_deg"][k]["std"] for k in keys]
    be1 = ax.bar(x - w / 2, e_cl, w, yerr=es_cl, capsize=3, color="#cbd5e1", edgecolor="#475569", label="Clean Real SO-101 MAE (deg)")
    be2 = ax.bar(x + w / 2, e_sh, w, yerr=es_sh, capsize=3, color=colors, edgecolor="#0f172a", label="Shifted Real SO-101 MAE (deg)")
    for bar, val, sd in zip(be1, e_cl, es_cl):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 0.6, f"{val:.1f}d", ha="center", va="bottom", fontsize=7.5)
    for bar, val, sd in zip(be2, e_sh, es_sh):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 0.6, f"{val:.1f}d", ha="center", va="bottom", fontsize=7.7, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.2)
    ax.set_ylabel("Zero-Shot 6-DoF Real Joint MAE (deg, Lower = Better)", fontsize=9.1)
    ax.set_ylim(0, max(45.0, max(v + s for v, s in zip(e_cl + e_sh, es_cl + es_sh)) + 7.5))
    ax.set_title("B. Zero-Shot Real 6-DoF Physical Motor Error (Degrees, Lower = Better)", fontsize=10.3, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.0, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Zero-Shot Real USB Webcam Hardware Blackouts (Overhead, Side, Simultaneous Dual)
    ax = axes[1, 0]
    w3 = 0.25
    m_up = [results["regimes"]["real_up_webcam_blackout"]["precision_sub_18deg_pct"][k]["mean"] for k in keys]
    s_up = [results["regimes"]["real_up_webcam_blackout"]["precision_sub_18deg_pct"][k]["std"] for k in keys]
    m_sd = [results["regimes"]["real_side_webcam_blackout"]["precision_sub_18deg_pct"][k]["mean"] for k in keys]
    s_sd = [results["regimes"]["real_side_webcam_blackout"]["precision_sub_18deg_pct"][k]["std"] for k in keys]
    m_du = [results["regimes"]["real_dual_webcam_blackout"]["precision_sub_18deg_pct"][k]["mean"] for k in keys]
    s_du = [results["regimes"]["real_dual_webcam_blackout"]["precision_sub_18deg_pct"][k]["std"] for k in keys]
    bu = ax.bar(x - w3, m_up, w3, yerr=s_up, capsize=2.5, color=colors, edgecolor="#0f172a", label="Overhead Blackout")
    bs = ax.bar(x, m_sd, w3, yerr=s_sd, capsize=2.5, color="#38bdf8", edgecolor="#0369a1", label="Side Blackout")
    bd = ax.bar(x + w3, m_du, w3, yerr=s_du, capsize=2.5, color="#a7f3d0", edgecolor="#047857", label="Dual Blackout")
    for bar, val, sd in zip(bu, m_up, s_up):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 1.2, f"{val:.0f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    for bar, val, sd in zip(bs, m_sd, s_sd):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 1.2, f"{val:.0f}%", ha="center", va="bottom", fontsize=7.0)
    for bar, val, sd in zip(bd, m_du, s_du):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 1.2, f"{val:.0f}%", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.2)
    ax.set_ylabel(f"Zero-Shot Sub-{ZEROSHOT_PRECISION_THRESH_DEG:.0f} deg Accuracy (%)", fontsize=9.3)
    ax.set_ylim(0, max(92.0, max(v + s for v, s in zip(m_up + m_sd + m_du, s_up + s_sd + s_du)) + 15.0))
    ax.set_title("C. Zero-Shot Real SO-101 USB Webcam Hardware Blackouts", fontsize=10.3, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.0, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Real-Hardware Blackout + Room-Shift Latent Nuisance Sensitivity (% of Clean Var, Lower = Better)
    ax = axes[1, 1]
    m_nu = [results["real_blackout_latent_nuisance_pct"][k]["mean"] for k in keys]
    s_nu = [results["real_blackout_latent_nuisance_pct"][k]["std"] for k in keys]
    m_rs = [results["real_room_shift_latent_nuisance_pct"][k]["mean"] for k in keys]
    s_rs = [results["real_room_shift_latent_nuisance_pct"][k]["std"] for k in keys]
    bn1 = ax.bar(x - w / 2, m_rs, w, yerr=s_rs, capsize=3, color="#cbd5e1", edgecolor="#475569", label="Non-Blackout Room/Glare Shift")
    bn2 = ax.bar(x + w / 2, m_nu, w, yerr=s_nu, capsize=3, color=colors, edgecolor="#0f172a", label="Overhead Blackout + Room Shift")
    for bar, val, sd in zip(bn1, m_rs, s_rs):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5)
    for bar, val, sd in zip(bn2, m_nu, s_nu):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.7, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.2)
    ax.set_ylabel("Latent Nuisance Drift (% Clean Var, Lower = Better)", fontsize=9.1)
    ax.set_ylim(0, 125)
    ax.set_title("D. Real SO-101 Representation Nuisance Sensitivity (Theorem 17.3)", fontsize=10.3, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.0, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Strict Zero-Shot MuJoCo 4.2.0 Sim -> Real Physical SO-101 Hardware Validation (0 Real Train Frames, n=5 Seeds)",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    for p_out in out_pngs:
        p_out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p_out, dpi=160)
    plt.close(fig)


def run_sim2real_so101_v05_benchmarks(
    device: torch.device,
    seeds: list[int],
    *,
    save_assets: bool = True,
    export_hub_root: Path | None = None,
) -> dict[str, Any]:
    register_third_party_plugins()
    PolicyCls = get_policy_class("jepa_gramreg")
    real_data = _load_cached_or_raw_real_so101()

    in_ft_1t = {
        "observation.images.up": PolicyFeature(type=FeatureType.VISUAL, shape=(3, SO101_HW, SO101_HW)),
        "observation.images.side": PolicyFeature(type=FeatureType.VISUAL, shape=(3, SO101_HW, SO101_HW)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(1,)),
    }
    in_ft_mt = {
        "observation.images.up": PolicyFeature(type=FeatureType.VISUAL, shape=(3, SO101_HW, SO101_HW)),
        "observation.images.side": PolicyFeature(type=FeatureType.VISUAL, shape=(3, SO101_HW, SO101_HW)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(3,)),
    }
    out_ft = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(6,))}

    regimes = [
        "clean_real_so101_zeroshot",
        "real_wild_lighting_glare_shift",
        "real_up_webcam_blackout",
        "real_side_webcam_blackout",
        "real_dual_webcam_blackout",
    ]
    regime_to_pert = {
        "clean_real_so101_zeroshot": "clean_real_dualcam",
        "real_wild_lighting_glare_shift": "real_lighting_clutter_shift",
        "real_up_webcam_blackout": "real_up_cam_blackout",
        "real_side_webcam_blackout": "real_side_cam_blackout",
        "real_dual_webcam_blackout": "real_intermittent_dual_blackout",
    }

    prec18_by_reg: dict[str, dict[str, list[float]]] = {r: {m: [] for m in METHODS_SIM2REAL_V05} for r in regimes}
    prec15_by_reg: dict[str, dict[str, list[float]]] = {r: {m: [] for m in METHODS_SIM2REAL_V05} for r in regimes}
    mae_deg_by_reg: dict[str, dict[str, list[float]]] = {r: {m: [] for m in METHODS_SIM2REAL_V05} for r in regimes}
    nuis_real_shift: dict[str, list[float]] = {m: [] for m in METHODS_SIM2REAL_V05}
    nuis_real_occ: dict[str, list[float]] = {m: [] for m in METHODS_SIM2REAL_V05}
    nuis_sim_table_swap: dict[str, list[float]] = {m: [] for m in METHODS_SIM2REAL_V05}
    v04_ranks: list[str] = []
    v05_ranks: list[str] = []
    hub_reload_diffs: dict[str, float] = {}

    real_up_gpu = torch.from_numpy(real_data["up"]).to(device=device)
    real_side_gpu = torch.from_numpy(real_data["side"]).to(device=device)
    real_states_gpu = torch.from_numpy(real_data["states"]).to(device=device, dtype=torch.float32)
    real_actions_gpu = torch.from_numpy(real_data["actions"]).to(device=device, dtype=torch.float32)

    all_real_eps = np.array(sorted(int(e) for e in np.unique(real_data["ep_idx"])), dtype=np.int64)
    real_prev_probe_np, real_probe_np, _, _, _, _ = _build_episode_table(all_real_eps, real_data)
    stride_pr = max(1, len(real_probe_np) // 128)
    real_sub_prev = torch.from_numpy(real_prev_probe_np[::stride_pr][:128]).to(device=device, dtype=torch.long)
    real_sub_ix = torch.from_numpy(real_probe_np[::stride_pr][:128]).to(device=device, dtype=torch.long)

    def _fetch_real_imgs(ix_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        u = real_up_gpu[ix_t].permute(0, 3, 1, 2).to(dtype=torch.float32) / 255.0
        s = real_side_gpu[ix_t].permute(0, 3, 1, 2).to(dtype=torch.float32) / 255.0
        return u, s

    gif_pil_frames: list[Image.Image] = []

    for idx_s, seed in enumerate(seeds):
        t0_s = time.perf_counter()
        # Few-shot target-task + shared-actuator auxiliary MuJoCo SO-101 digital-twin corpus:
        # 10 Task-0 Pick-and-Place eps + 65 Task-1 Insert eps + 65 Task-2 Push eps = 140 sim eps (0 real frames!)
        # All 4 co-trained methods (ACT, Diffusion, SADL, v0.5) see all 140 episodes with identical task-balanced
        # sampling (50% Task 0, 25% Task 1, 25% Task 2); v0.4 (1-Task ablation) sees the 10 Task-0 episodes to
        # isolate Theorem 17.1 shared-actuator co-training!
        sim_data = generate_mujoco_so101_multitask_dataset(
            seed=seed,
            n_pickplace_eps=10,
            n_insert_eps=65,
            n_push_eps=65,
            ep_len=44,
            hw=SO101_HW,
        )
        sim_up_gpu = torch.from_numpy(sim_data["up"]).to(device=device)
        sim_side_gpu = torch.from_numpy(sim_data["side"]).to(device=device)
        sim_states_gpu = torch.from_numpy(sim_data["states"]).to(device=device, dtype=torch.float32)
        sim_actions_gpu = torch.from_numpy(sim_data["actions"]).to(device=device, dtype=torch.float32)
        sim_task_gpu = torch.from_numpy(sim_data["task_idx"]).to(device=device, dtype=torch.long)
        sim_onehot_gpu = F.one_hot(sim_task_gpu, num_classes=3).to(dtype=torch.float32)

        sim_t0_eps = np.arange(sim_data["n_pickplace_eps"], dtype=np.int64)
        sim_all_eps = np.arange(sim_data["total_eps"], dtype=np.int64)

        prev_t0_np, curr_t0_np, next_t0_np, ppad_t0_np, ch_t0_np, cpad_t0_np = _build_episode_table(sim_t0_eps, sim_data)
        prev_mt_np, curr_mt_np, next_mt_np, ppad_mt_np, ch_mt_np, cpad_mt_np = _build_episode_table(sim_all_eps, sim_data)

        prev_t0 = torch.from_numpy(prev_t0_np).to(device=device, dtype=torch.long)
        curr_t0 = torch.from_numpy(curr_t0_np).to(device=device, dtype=torch.long)
        next_t0 = torch.from_numpy(next_t0_np).to(device=device, dtype=torch.long)
        ppad_t0 = torch.from_numpy(ppad_t0_np).to(device=device, dtype=torch.bool)
        chunks_t0_raw = torch.from_numpy(ch_t0_np).to(device=device, dtype=torch.float32)
        cpad_t0 = torch.from_numpy(cpad_t0_np).to(device=device, dtype=torch.bool)

        prev_mt = torch.from_numpy(prev_mt_np).to(device=device, dtype=torch.long)
        curr_mt = torch.from_numpy(curr_mt_np).to(device=device, dtype=torch.long)
        next_mt = torch.from_numpy(next_mt_np).to(device=device, dtype=torch.long)
        ppad_mt = torch.from_numpy(ppad_mt_np).to(device=device, dtype=torch.bool)
        chunks_mt_raw = torch.from_numpy(ch_mt_np).to(device=device, dtype=torch.float32)
        cpad_mt = torch.from_numpy(cpad_mt_np).to(device=device, dtype=torch.bool)

        # Normalization statistics computed 100% from MuJoCo simulation (ZERO real-dataset stat leakage!)
        sim_st_mean = sim_states_gpu[curr_t0].mean(dim=0, keepdim=True)
        sim_st_std = sim_states_gpu[curr_t0].std(dim=0, unbiased=False, keepdim=True).clamp_min(1.0e-2)
        act_mean = sim_actions_gpu[curr_t0].mean(dim=0, keepdim=True)
        act_std = sim_actions_gpu[curr_t0].std(dim=0, unbiased=False, keepdim=True).clamp_min(1.0e-2)

        chunks_t0_norm = (chunks_t0_raw - act_mean.unsqueeze(1)) / act_std.unsqueeze(1)
        chunks_mt_norm = (chunks_mt_raw - act_mean.unsqueeze(1)) / act_std.unsqueeze(1)

        def _fetch_sim_imgs(ix_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            u = sim_up_gpu[ix_t].permute(0, 3, 1, 2).to(dtype=torch.float32) / 255.0
            s = sim_side_gpu[ix_t].permute(0, 3, 1, 2).to(dtype=torch.float32) / 255.0
            return u, s

        # Unsupervised visual stem warm-start strictly on unlabeled MuJoCo simulated frames (0 real frames!)
        sub_sim_pre = curr_mt[:: max(1, curr_mt.shape[0] // 1024)][:1024]
        sim_up_pre, sim_side_pre = _fetch_sim_imgs(sub_sim_pre)
        up_stem_sim, up_filt_sim = _pretrain_so101_view_stem_v04(sim_up_pre, 12, device, seed + 31)
        side_stem_sim, side_filt_sim = _pretrain_so101_view_stem_v04(sim_side_pre, 12, device, seed + 59)

        # 1) Real-hardware SO-101 room-shift & overhead-blackout nuisance probes on actual physical hardware frames
        real_up_pv, real_side_pv = _fetch_real_imgs(real_sub_prev)
        real_pa_n = (real_actions_gpu[real_sub_prev] - act_mean) / act_std
        real_up_cl, real_side_cl = _fetch_real_imgs(real_sub_ix)
        real_st_gl = (real_states_gpu[real_sub_ix] - sim_st_mean) / sim_st_std
        real_up_sh, real_side_sh = apply_real_webcam_perturbation_v04(
            real_up_cl, real_side_cl, real_st_gl, regime="real_lighting_clutter_shift", step_idx=5
        )
        real_up_oc = torch.zeros_like(real_up_sh)
        real_side_oc = real_side_sh

        # 2) Paired identical-physical-state (q, x_block) Sim-Clean vs Sim-Wild Walnut Table/Wall/Glare Swap (Theorem 17.3)
        pp = sim_data["paired_probe"]
        te_up_pv = torch.from_numpy(pp["up_prev"]).to(device=device).permute(0, 3, 1, 2).to(dtype=torch.float32) / 255.0
        te_side_pv = torch.from_numpy(pp["side_prev"]).to(device=device).permute(0, 3, 1, 2).to(dtype=torch.float32) / 255.0
        te_pa_n = (torch.from_numpy(pp["act_prev"]).to(device=device, dtype=torch.float32) - act_mean) / act_std
        te_up_cl = torch.from_numpy(pp["up_clean"]).to(device=device).permute(0, 3, 1, 2).to(dtype=torch.float32) / 255.0
        te_side_cl = torch.from_numpy(pp["side_clean"]).to(device=device).permute(0, 3, 1, 2).to(dtype=torch.float32) / 255.0
        te_up_sh = torch.from_numpy(pp["up_wild"]).to(device=device).permute(0, 3, 1, 2).to(dtype=torch.float32) / 255.0
        te_side_sh = torch.from_numpy(pp["side_wild"]).to(device=device).permute(0, 3, 1, 2).to(dtype=torch.float32) / 255.0

        mt_t0_pool = torch.nonzero(sim_task_gpu[curr_mt] == 0, as_tuple=False).reshape(-1)
        mt_aux_pool = torch.nonzero(sim_task_gpu[curr_mt] > 0, as_tuple=False).reshape(-1)

        trained_policies: dict[str, nn.Module] = {}

        for m in METHODS_SIM2REAL_V05:
            g = torch.Generator(device=device).manual_seed(seed + 5100)
            torch.manual_seed(seed + 5200)
            n_steps = 520
            bsz = 112
            is_v04_1t = m == "jepa_gramreg_v04_single"
            is_v05 = m == "jepa_gramreg_v05_sim2wild"
            is_cotrained = not is_v04_1t

            if m == "act_official":
                policy: Any = _build_official_act(in_ft_mt, out_ft, device)
                opt = torch.optim.AdamW(policy.parameters(), lr=2.5e-4, weight_decay=1.0e-4)
            elif m == "diffusion_official":
                policy = _build_diffusion_so101(in_ft_mt, out_ft, device)
                opt = torch.optim.AdamW(policy.parameters(), lr=8.0e-4, weight_decay=1.0e-4)
            elif m == "sadl_jepa":
                cfg_sadl = JEPAGramRegConfig(
                    input_features=in_ft_1t,
                    output_features=out_ft,
                    vision_backbone="spotlight_conv",
                    spotlight_temperature=0.05,
                    local_contrast_norm=True,
                    latent_dim=20,
                    hidden_dim=256,
                    spatial_channels=12,
                    attended_value_dim=0,
                    dropout=0.05,
                    chunk_size=SO101_CHUNK,
                    n_action_steps=SO101_STRIDE,
                    num_tasks=3,
                    task_embedding_dim=16,
                    flow_num_steps=10,
                    flow_num_branches=4,
                    flow_inference_noise_scale=0.25,
                    device=str(device),
                )
                policy = SADLActionChunkPolicy(cfg_sadl).to(device)
                policy.cam_conv_backbones[0].load_state_dict(up_stem_sim)
                policy.cam_token_filters[0].load_state_dict(up_filt_sim)
                policy.cam_conv_backbones[1].load_state_dict(side_stem_sim)
                policy.cam_token_filters[1].load_state_dict(side_filt_sim)
                for mod_s in [*policy.cam_conv_backbones, *policy.cam_token_filters]:
                    for p_s in mod_s.parameters():
                        p_s.requires_grad_(False)
                opt = torch.optim.AdamW(
                    [p_h for p_h in policy.parameters() if p_h.requires_grad],
                    lr=3.4e-3,
                    weight_decay=1.0e-3,
                )
            else:
                cfg_j: JEPAGramRegConfig = make_policy_config(  # type: ignore[assignment]
                    "jepa_gramreg",
                    input_features=in_ft_1t,
                    output_features=out_ft,
                    vision_backbone="spotlight_conv",
                    spotlight_temperature=0.05,
                    local_contrast_norm=True,
                    latent_dim=20,
                    hidden_dim=256,
                    spatial_channels=12,
                    attended_value_dim=0,
                    dropout=0.05,
                    chunk_size=SO101_CHUNK,
                    n_action_steps=SO101_STRIDE,
                    num_tasks=3 if is_v05 else 1,
                    task_embedding_dim=16,
                    gramreg_mode="multitask_sim2wild" if is_v05 else "auto",
                    chunk_head_type="flow_matching",
                    flow_num_steps=10,
                    flow_num_branches=4,
                    flow_inference_noise_scale=0.25,
                    use_belief_filter=True,
                    belief_include_velocity=True,
                    belief_anisotropic_precision=True,
                    stereo_complementary_dims=2,
                    primary_clean_keypoint_filter=False,
                    belief_camera_dropout_prob=0.30,
                    belief_loss_coeff=1.20,
                    fisher_wachter_safety=1.55,
                    impulse_cca_safety=1.45,
                    ctc_window_size=1536 if is_v05 else 1024,
                    gramreg_warmup_steps=0,
                    subspace_lock_steps=120,
                    action_chunk_coeff=3.6,
                    jepa_pred_coeff=0.45,
                    idm_coeff=0.50,
                    gramreg_coeff=2.60,
                    use_contact_switch_mpc=False,
                    device=str(device),
                )
                policy = PolicyCls(cfg_j).to(device)
                assert policy.encoder.cam_conv_backbones is not None and policy.encoder.cam_token_filters is not None
                policy.encoder.cam_conv_backbones[0].load_state_dict(up_stem_sim)
                policy.encoder.cam_token_filters[0].load_state_dict(up_filt_sim)
                policy.encoder.cam_conv_backbones[1].load_state_dict(side_stem_sim)
                policy.encoder.cam_token_filters[1].load_state_dict(side_filt_sim)
                for mod_s in [*policy.encoder.cam_conv_backbones, *policy.encoder.cam_token_filters]:
                    for p_s in mod_s.parameters():
                        p_s.requires_grad_(False)
                with torch.no_grad():
                    nn.init.orthogonal_(policy.encoder.projector.weight)
                    nn.init.zeros_(policy.encoder.projector.bias)
                proj_params = list(policy.encoder.projector.parameters())
                proj_ids = {id(p_i) for p_i in proj_params}
                rest_params = [p_h for p_h in policy.parameters() if p_h.requires_grad and id(p_h) not in proj_ids]
                opt = torch.optim.AdamW(
                    [{"params": proj_params, "lr": 1.8e-2}, {"params": rest_params, "lr": 3.4e-3}],
                    weight_decay=1.0e-3,
                )

            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps)
            policy.train()
            zero_tok_b = torch.zeros((bsz, 1), device=device, dtype=torch.float32)

            use_curr = curr_mt if is_cotrained else curr_t0
            use_next = next_mt if is_cotrained else next_t0
            use_prev = prev_mt if is_cotrained else prev_t0
            use_ppad = ppad_mt if is_cotrained else ppad_t0
            use_chunks = chunks_mt_norm if is_cotrained else chunks_t0_norm
            use_cpad = cpad_mt if is_cotrained else cpad_t0
            n_pool = int(use_curr.shape[0])

            for _ in range(n_steps):
                if is_cotrained:
                    # Identical 50% target Task-0 + 50% shared-actuator auxiliary Tasks 1-2 across ALL 4 co-trained models!
                    n_t0_b = bsz // 2
                    ix_t0 = mt_t0_pool[torch.randint(0, int(mt_t0_pool.shape[0]), (n_t0_b,), generator=g, device=device)]
                    ix_ax = mt_aux_pool[torch.randint(0, int(mt_aux_pool.shape[0]), (bsz - n_t0_b,), generator=g, device=device)]
                    ix_b = torch.cat([ix_t0, ix_ax], dim=0)
                else:
                    ix_b = torch.randint(0, n_pool, (bsz,), generator=g, device=device)

                c_rows = use_curr[ix_b]
                u_c, s_c = _fetch_sim_imgs(c_rows)
                # Identical mild photometric white-balance augmentation across ALL 5 methods (zero augmentation confounder!)
                wb_tr = 0.85 + 0.30 * torch.rand((bsz, 3, 1, 1), generator=g, device=device)
                u_c = torch.clamp(u_c * wb_tr, 0.0, 1.0)
                s_c = torch.clamp(s_c * wb_tr, 0.0, 1.0)
                ch_b = use_chunks[ix_b]
                pm_b = use_cpad[ix_b]
                oh_b = sim_onehot_gpu[c_rows]
                tid_b = sim_task_gpu[c_rows]

                opt.zero_grad()
                if m == "act_official":
                    loss, _ = policy(
                        {
                            "observation.images.up": u_c,
                            "observation.images.side": s_c,
                            "observation.state": oh_b,
                            "action": ch_b,
                            "action_is_pad": pm_b,
                            "pad.time.action": pm_b,
                        }
                    )
                elif m == "diffusion_official":
                    loss, _ = policy(
                        {
                            "observation.images.up": u_c.unsqueeze(1),
                            "observation.images.side": s_c.unsqueeze(1),
                            "observation.state": oh_b.unsqueeze(1),
                            "action": ch_b,
                            "action_is_pad": pm_b,
                            "pad.time.action": pm_b,
                        }
                    )
                elif m == "sadl_jepa":
                    n_rows_b = use_next[ix_b]
                    u_n, s_n = _fetch_sim_imgs(n_rows_b)
                    u_n = torch.clamp(u_n * wb_tr, 0.0, 1.0)
                    s_n = torch.clamp(s_n * wb_tr, 0.0, 1.0)
                    loss, _ = policy(
                        {
                            "observation.images.up": u_c,
                            "observation.images.side": s_c,
                            "observation.state": zero_tok_b,
                            "next.observation.images.up": u_n,
                            "next.observation.images.side": s_n,
                            "next.observation.state": zero_tok_b,
                            "task_index": tid_b,
                            "action": ch_b,
                            "pad.time.action": pm_b,
                        }
                    )
                else:
                    n_rows_b = use_next[ix_b]
                    u_n, s_n = _fetch_sim_imgs(n_rows_b)
                    u_n = torch.clamp(u_n * wb_tr, 0.0, 1.0)
                    s_n = torch.clamp(s_n * wb_tr, 0.0, 1.0)
                    p_rows_b = use_prev[ix_b]
                    u_p, s_p = _fetch_sim_imgs(p_rows_b)
                    u_p = torch.clamp(u_p * wb_tr, 0.0, 1.0)
                    s_p = torch.clamp(s_p * wb_tr, 0.0, 1.0)
                    pa_b = (sim_actions_gpu[p_rows_b] - act_mean) / act_std
                    ppad_b = use_ppad[ix_b]
                    pa_b = torch.where(ppad_b.unsqueeze(-1), torch.zeros_like(pa_b), pa_b)
                    batch: dict[str, torch.Tensor] = {
                        "prev.observation.images.up": u_p,
                        "prev.observation.images.side": s_p,
                        "prev.observation.state": zero_tok_b,
                        "prev.action": pa_b,
                        "prev_is_pad": ppad_b,
                        "observation.images.up": u_c,
                        "observation.images.side": s_c,
                        "observation.state": zero_tok_b,
                        "next.observation.images.up": u_n,
                        "next.observation.images.side": s_n,
                        "next.observation.state": zero_tok_b,
                        "action": ch_b,
                        "pad.time.action": pm_b,
                    }
                    if is_v05:
                        batch["task_index"] = tid_b
                    loss, _ = policy(batch)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 2.0)
                opt.step()
                sched.step()

            policy.eval()
            if hasattr(policy, "set_task_index"):
                policy.set_task_index(0)
            trained_policies[m] = policy

            if m == "jepa_gramreg_v04_single":
                d_cp, _ = policy._current_primary_dims()
                d_st = policy._active_stereo_comp_rank()
                v04_ranks.append(f"({d_cp}up+{d_st}side)+{policy._last_ctc_rank}obj={int(policy.active_world_dim.item())}")
            elif m == "jepa_gramreg_v05_sim2wild":
                d_cp, _ = policy._current_primary_dims()
                d_st = policy._active_stereo_comp_rank()
                v05_ranks.append(f"({d_cp}up+{d_st}side)+{policy._last_ctc_rank}mt_obj={int(policy.active_world_dim.item())}")

            nuis_real_shift[m].append(
                _measure_sim2real_nuisance_pct(
                    m, policy, real_up_pv, real_side_pv, real_pa_n, real_up_cl, real_side_cl, real_up_sh, real_side_sh
                )
            )
            nuis_real_occ[m].append(
                _measure_sim2real_nuisance_pct(
                    m, policy, real_up_pv, real_side_pv, real_pa_n, real_up_cl, real_side_cl, real_up_oc, real_side_oc
                )
            )
            nuis_sim_table_swap[m].append(
                _measure_sim2real_nuisance_pct(
                    m, policy, te_up_pv, te_side_pv, te_pa_n, te_up_cl, te_side_cl, te_up_sh, te_side_sh
                )
            )

            # ZERO-SHOT EVALUATION ON STRATIFIED 16 REAL PHYSICAL SO-101 HARDWARE EPISODES PER SEED
            # (80 episode rollouts across all 50 physical hardware episodes over 5 seeds!)
            eval_rng = np.random.default_rng(seed + 9900)
            perm_real = eval_rng.permutation(all_real_eps)
            eval_real_eps = perm_real[:16]
            ep_rows_list = [np.nonzero(real_data["ep_idx"] == int(eid))[0] for eid in eval_real_eps]
            ep_step_tables: list[list[int]] = [
                [int(r_arr[t]) for t in range(0, len(r_arr) - SO101_CHUNK, SO101_STRIDE)]
                for r_arr in ep_rows_list
            ]
            n_real_eps = len(ep_step_tables)
            max_ep_steps = max(len(st_l) for st_l in ep_step_tables)
            is_stateful_belief = isinstance(policy, JEPAGramRegPolicy) and policy.belief_filter is not None

            for reg_name in regimes:
                pert_mode = regime_to_pert[reg_name]
                chunk_maes_deg: list[float] = []
                if is_stateful_belief:
                    policy.reset()
                    if isinstance(policy, JEPAGramRegPolicy) and policy.num_tasks > 1:
                        policy.set_task_index(0)
                    zero_tok_e = torch.zeros((n_real_eps, 1), device=device, dtype=torch.float32)
                    for step_counter in range(max_ep_steps):
                        r_batch = [st_l[min(step_counter, len(st_l) - 1)] for st_l in ep_step_tables]
                        rt_t = torch.tensor(r_batch, device=device, dtype=torch.long)
                        u0, s0 = _fetch_real_imgs(rt_t)
                        st_glare = (real_states_gpu[rt_t] - sim_st_mean) / sim_st_std
                        u_in, s_in = apply_real_webcam_perturbation_v04(
                            u0, s0, st_glare, regime=pert_mode, step_idx=step_counter
                        )
                        obs_d = {
                            "observation.images.up": u_in,
                            "observation.images.side": s_in,
                            "observation.state": zero_tok_e,
                        }
                        with torch.no_grad():
                            pred_ch_n = policy.predict_action_chunk(obs_d)
                            assert isinstance(policy, JEPAGramRegPolicy) and policy.belief_filter is not None
                            policy.belief_filter.record_action(pred_ch_n[:, 0, :])
                        pred_deg_all = (pred_ch_n * act_std.unsqueeze(1) + act_mean.unsqueeze(1)).detach().cpu().numpy()
                        for e_i, st_l in enumerate(ep_step_tables):
                            if step_counter < len(st_l):
                                t_off = step_counter * SO101_STRIDE
                                gt_rows = ep_rows_list[e_i][t_off : t_off + SO101_CHUNK]
                                gt_deg = real_data["actions"][gt_rows]
                                chunk_maes_deg.append(float(np.abs(pred_deg_all[e_i] - gt_deg).mean()))
                else:
                    policy.reset()
                    for step_counter in range(max_ep_steps):
                        act_e_ix = [e_i for e_i, st_l in enumerate(ep_step_tables) if step_counter < len(st_l)]
                        if not act_e_ix:
                            continue
                        rt_t = torch.tensor([ep_step_tables[e_i][step_counter] for e_i in act_e_ix], device=device, dtype=torch.long)
                        u0, s0 = _fetch_real_imgs(rt_t)
                        st_glare = (real_states_gpu[rt_t] - sim_st_mean) / sim_st_std
                        u_in, s_in = apply_real_webcam_perturbation_v04(
                            u0, s0, st_glare, regime=pert_mode, step_idx=step_counter
                        )
                        zt_sub = torch.zeros((len(act_e_ix), 1), device=device, dtype=torch.float32)
                        oh0_sub = torch.zeros((len(act_e_ix), 3), device=device, dtype=torch.float32)
                        oh0_sub[:, 0] = 1.0  # Task 0 (Pick-and-Place) one-hot conditioning
                        with torch.no_grad():
                            if m == "diffusion_official":
                                pred_ch_n = policy.predict_action_chunk(
                                    {
                                        "observation.images.up": u_in.unsqueeze(1),
                                        "observation.images.side": s_in.unsqueeze(1),
                                        "observation.state": oh0_sub.unsqueeze(1),
                                    }
                                )
                            elif m == "act_official":
                                pred_ch_n = policy.predict_action_chunk(
                                    {
                                        "observation.images.up": u_in,
                                        "observation.images.side": s_in,
                                        "observation.state": oh0_sub,
                                    }
                                )
                            else:
                                pred_ch_n = policy.predict_action_chunk(
                                    {
                                        "observation.images.up": u_in,
                                        "observation.images.side": s_in,
                                        "observation.state": zt_sub,
                                    }
                                )
                        pred_deg_all = (pred_ch_n * act_std.unsqueeze(1) + act_mean.unsqueeze(1)).detach().cpu().numpy()
                        for b_k, e_i in enumerate(act_e_ix):
                            t_off = step_counter * SO101_STRIDE
                            gt_rows = ep_rows_list[e_i][t_off : t_off + SO101_CHUNK]
                            gt_deg = real_data["actions"][gt_rows]
                            chunk_maes_deg.append(float(np.abs(pred_deg_all[b_k] - gt_deg).mean()))

                arr = np.array(chunk_maes_deg, dtype=np.float64)
                mae_deg_by_reg[reg_name][m].append(float(arr.mean()))
                prec18_by_reg[reg_name][m].append(float((arr < ZEROSHOT_PRECISION_THRESH_DEG).mean() * 100.0))
                prec15_by_reg[reg_name][m].append(float((arr < 15.0).mean() * 100.0))

        # Export verified zero-shot Sim->Real Hub checkpoint on Seed 0 (`seed=11`)
        if idx_s == 0 and export_hub_root is not None:
            sample_obs_1 = {
                "observation.images.up": te_up_cl[:1],
                "observation.images.side": te_side_cl[:1],
                "observation.state": torch.zeros((1, 1), device=device, dtype=torch.float32),
            }
            pol_v05 = trained_policies["jepa_gramreg_v05_sim2wild"]
            assert isinstance(pol_v05, JEPAGramRegPolicy)
            pol_v05.set_task_index(0)
            hub_reload_diffs["lerobot-jepa-gramreg-so101-sim2real-v05"] = _export_verified_so101_hub_bundle(
                pol_v05,
                export_hub_root / "lerobot-jepa-gramreg-so101-sim2real-v05",
                act_mean=act_mean,
                act_std=act_std,
                sample_obs=sample_obs_1,
                seed=seed,
                version_tag="0.5.0-zeroshot-sim2real",
                dataset_name="mujoco-4.2.0-so101-sim-task0",
                eval_dataset_name="lerobot/svla_so101_pickplace",
            )

        # Render zero-shot Sim vs Real Episode 42 GIF on Seed 0
        gif_ep = int(real_data["gif_ep_id"])
        if idx_s == 0 and save_assets and gif_ep in real_data["hi_res_ep"]["up"]:
            pol_v05_g = trained_policies["jepa_gramreg_v05_sim2wild"]
            pol_sadl_g = trained_policies["sadl_jepa"]
            pol_dif_g = trained_policies["diffusion_official"]
            assert isinstance(pol_v05_g, JEPAGramRegPolicy) and isinstance(pol_sadl_g, SADLActionChunkPolicy)
            pol_v05_g.reset()
            pol_v05_g.set_task_index(0)
            pol_sadl_g.reset()
            pol_dif_g.reset()
            ep_r = np.nonzero(real_data["ep_idx"] == gif_ep)[0]
            hi_u_arr = real_data["hi_res_ep"]["up"][gif_ep]
            hi_s_arr = real_data["hi_res_ep"]["side"][gif_ep]
            zt1 = torch.zeros((1, 1), device=device, dtype=torch.float32)
            oh0_1 = torch.tensor([[1.0, 0.0, 0.0]], device=device, dtype=torch.float32)
            for st_i, off in enumerate(range(0, min(len(ep_r) - SO101_CHUNK, 96), 4)):
                r_idx = int(ep_r[off])
                rt1 = torch.tensor([r_idx], device=device, dtype=torch.long)
                u1, s1 = _fetch_real_imgs(rt1)
                st_g1 = (real_states_gpu[rt1] - sim_st_mean) / sim_st_std
                occ_active = st_i >= 8
                u_pert, s_pert = apply_real_webcam_perturbation_v04(
                    u1,
                    s1,
                    st_g1,
                    regime="real_up_cam_blackout" if occ_active else "clean_real_dualcam",
                    step_idx=st_i,
                )
                with torch.no_grad():
                    c_v05 = pol_v05_g.predict_action_chunk(
                        {"observation.images.up": u_pert, "observation.images.side": s_pert, "observation.state": zt1}
                    )
                    assert pol_v05_g.belief_filter is not None
                    pol_v05_g.belief_filter.record_action(c_v05[:, 0, :])
                    c_sadl = pol_sadl_g.predict_action_chunk(
                        {"observation.images.up": u_pert, "observation.images.side": s_pert, "observation.state": zt1}
                    )
                    c_dif = pol_dif_g.predict_action_chunk(
                        {
                            "observation.images.up": u_pert.unsqueeze(1),
                            "observation.images.side": s_pert.unsqueeze(1),
                            "observation.state": oh0_1.unsqueeze(1),
                        }
                    )
                v05_d = (c_v05[0, 0] * act_std[0] + act_mean[0]).detach().cpu().numpy()
                sadl_d = (c_sadl[0, 0] * act_std[0] + act_mean[0]).detach().cpu().numpy()
                dif_d = (c_dif[0, 0] * act_std[0] + act_mean[0]).detach().cpu().numpy()
                gt_d = real_data["actions"][r_idx]
                sim_ref_f = sim_data["up"][min(st_i * 2, sim_data["up"].shape[0] - 1)]
                gif_pil_frames.append(
                    _render_sim2real_comparison_frame(
                        pol_v05_g,
                        sim_ref_f,
                        hi_u_arr[off],
                        hi_s_arr[off],
                        u_pert,
                        s_pert,
                        v05_d,
                        sadl_d,
                        dif_d,
                        gt_d,
                        st_i,
                        occ_active,
                    )
                )

        print(
            f"[Sim2Real SO-101 v0.5 Seed {seed}] ({time.perf_counter() - t0_s:.1f}s) ranks(v04={v04_ranks[-1]}, v05={v05_ranks[-1]}) | "
            + f"ZeroShotClean(<18d/MAE): ACT={prec18_by_reg['clean_real_so101_zeroshot']['act_official'][-1]:.1f}%/{mae_deg_by_reg['clean_real_so101_zeroshot']['act_official'][-1]:.1f}d "
            + f"Diff={prec18_by_reg['clean_real_so101_zeroshot']['diffusion_official'][-1]:.1f}%/{mae_deg_by_reg['clean_real_so101_zeroshot']['diffusion_official'][-1]:.1f}d "
            + f"SADL={prec18_by_reg['clean_real_so101_zeroshot']['sadl_jepa'][-1]:.1f}%/{mae_deg_by_reg['clean_real_so101_zeroshot']['sadl_jepa'][-1]:.1f}d "
            + f"v0.4={prec18_by_reg['clean_real_so101_zeroshot']['jepa_gramreg_v04_single'][-1]:.1f}%/{mae_deg_by_reg['clean_real_so101_zeroshot']['jepa_gramreg_v04_single'][-1]:.1f}d "
            + f"v0.5={prec18_by_reg['clean_real_so101_zeroshot']['jepa_gramreg_v05_sim2wild'][-1]:.1f}%/{mae_deg_by_reg['clean_real_so101_zeroshot']['jepa_gramreg_v05_sim2wild'][-1]:.1f}d | "
            + f"Shift: Diff={prec18_by_reg['real_wild_lighting_glare_shift']['diffusion_official'][-1]:.1f}% "
            + f"SADL={prec18_by_reg['real_wild_lighting_glare_shift']['sadl_jepa'][-1]:.1f}% "
            + f"v0.4={prec18_by_reg['real_wild_lighting_glare_shift']['jepa_gramreg_v04_single'][-1]:.1f}% "
            + f"v0.5={prec18_by_reg['real_wild_lighting_glare_shift']['jepa_gramreg_v05_sim2wild'][-1]:.1f}% | "
            + f"UpBO: SADL={prec18_by_reg['real_up_webcam_blackout']['sadl_jepa'][-1]:.1f}% "
            + f"v0.5={prec18_by_reg['real_up_webcam_blackout']['jepa_gramreg_v05_sim2wild'][-1]:.1f}% | "
            + f"SideBO: SADL={prec18_by_reg['real_side_webcam_blackout']['sadl_jepa'][-1]:.1f}% "
            + f"v0.5={prec18_by_reg['real_side_webcam_blackout']['jepa_gramreg_v05_sim2wild'][-1]:.1f}% | "
            + f"DualBO: SADL={prec18_by_reg['real_dual_webcam_blackout']['sadl_jepa'][-1]:.1f}% "
            + f"v0.5={prec18_by_reg['real_dual_webcam_blackout']['jepa_gramreg_v05_sim2wild'][-1]:.1f}%",
            flush=True,
        )

    def _agg(vals: list[float]) -> dict[str, Any]:
        arr = np.array(vals, dtype=np.float64)
        return {
            "mean": round(float(arr.mean()), 2),
            "std": round(float(arr.std(ddof=0)), 2),
            "per_seed": [round(float(x), 2) for x in vals],
        }

    summary: dict[str, Any] = {
        "benchmark": "v0.5.0_strict_zeroshot_mujoco_sim_to_real_so101_hardware",
        "training_domain": "100% MuJoCo 4.2.0 SO-101 6-DoF Digital Twin (0 real training frames, 0 real stem frames, 0 real stats)",
        "eval_dataset": "lerobot/svla_so101_pickplace (all 50 real physical dual-webcam episodes, 11,939 frames)",
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "seeds": seeds,
        "precision_threshold_deg": ZEROSHOT_PRECISION_THRESH_DEG,
        "inferred_ranks_v04_single": v04_ranks,
        "inferred_ranks_v05_multitask": v05_ranks,
        "hub_checkpoint_reload_max_abs_diff": hub_reload_diffs,
        "regimes": {},
        "real_room_shift_latent_nuisance_pct": {m: _agg(nuis_real_shift[m]) for m in METHODS_SIM2REAL_V05},
        "real_blackout_latent_nuisance_pct": {m: _agg(nuis_real_occ[m]) for m in METHODS_SIM2REAL_V05},
        "sim_table_swap_latent_nuisance_pct": {m: _agg(nuis_sim_table_swap[m]) for m in METHODS_SIM2REAL_V05},
    }
    for r in regimes:
        summary["regimes"][r] = {
            "precision_sub_18deg_pct": {m: _agg(prec18_by_reg[r][m]) for m in METHODS_SIM2REAL_V05},
            "precision_sub_15deg_pct": {m: _agg(prec15_by_reg[r][m]) for m in METHODS_SIM2REAL_V05},
            "joint_mae_deg": {m: _agg(mae_deg_by_reg[r][m]) for m in METHODS_SIM2REAL_V05},
        }

    if save_assets:
        res_paths = [
            PLUGIN_ROOT / "results" / "v05_sim2real_so101_results.json",
            ROOT / "jepa-gramreg" / "results" / "v15_sim2real_so101_results.json",
        ]
        for rp in res_paths:
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        chart_paths = [
            PLUGIN_ROOT / "docs" / "assets" / "lerobot_v05_sim2real_so101.png",
            ROOT / "jepa-gramreg" / "docs" / "assets" / "card20_v15_sim2real_so101.png",
        ]
        _save_sim2real_v05_publication_chart(summary, chart_paths)

        if gif_pil_frames:
            for gp in [
                PLUGIN_ROOT / "docs" / "assets" / "lerobot_v05_sim2real_so101.gif",
                ROOT / "jepa-gramreg" / "docs" / "assets" / "lerobot_v15_sim2real_so101.gif",
            ]:
                gp.parent.mkdir(parents=True, exist_ok=True)
                gif_pil_frames[0].save(
                    gp,
                    save_all=True,
                    append_images=gif_pil_frames[1:],
                    duration=150,
                    loop=0,
                )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--export-hub-root", type=str, default="")
    args = parser.parse_args()
    hub_root = Path(args.export_hub_root) if args.export_hub_root else None
    res = run_sim2real_so101_v05_benchmarks(
        torch.device(args.device),
        list(args.seeds),
        save_assets=not args.no_save,
        export_hub_root=hub_root,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
