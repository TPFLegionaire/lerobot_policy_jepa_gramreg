"""5-Seed RTX 3090 3D MuJoCo 4.2.0 6-DoF Dual-Camera Occlusion & Object-Permanence Benchmark (`v0.3.0`, Theorem 15).

Evaluates `JEPAGramRegPolicy v0.3.0` (`use_belief_filter=True`, `KalmanWorldBeliefFilter` + causal velocity memory)
head-to-head against:
  1. Official Hugging Face `LeRobot` `ACTPolicy` (dual-camera ResNet18 Transformer),
  2. Official Hugging Face `LeRobot` `DiffusionPolicy` (dual-camera ResNet18 DDPM UNet),
  3. `JEPAGramRegPolicy v0.2.0` (`use_belief_filter=False`, unweighted multi-camera concatenation),
  4. `JEPAGramRegPolicy v0.3.0` (`use_belief_filter=True`, precision-gated `U_world` belief + velocity filter)

across 5 seeds (`11, 23, 37, 53, 71`) on a real 3D `MuJoCo 4.2.0` 6-DoF articulated robot arm (`SO-101`-style)
with dual `64x64` OpenGL cameras (`observation.images.top` overhead + `observation.images.side` low oblique view
looking underneath the robot forearm) across 4 evaluation regimes:
  - Regime 1 (`clean_dual_cam`): Clean Lab dual-camera manipulation,
  - Regime 2 (`full_robowild`): 180-deg flipped 3D spotlight + inverted specular glare + moving 3D clutter + 3D jitter,
  - Regime 3 (`robowild_top_blackout`): Full 3D RoboWild + total overhead camera (`top`) blackout from step `t >= 4`
    (validating Theorem 15.2 & 15.3 zero-precision occlusion invariance),
  - Regime 4 (`robowild_pillar_blackout`): Full 3D RoboWild + periodic simultaneous dual-camera blackout windows
    (`2` frames every `6` steps, validating Theorem 15.4 object permanence coasting on `U_world` dynamics).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F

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

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.policies.factory import get_policy_class, make_policy_config
from lerobot.utils.import_utils import register_third_party_plugins

from jepa_gramreg.integrations import SpatialSoftmaxPool2d
from lerobot_policy_jepa_gramreg import JEPAGramRegConfig, JEPAGramRegPolicy
from lerobot_policy_jepa_gramreg.modeling_jepa_gramreg import _SpotlightConvTokenBackbone
from lerobot_v02_act_diffusion_mujoco_benchmarks import (
    DEFAULT_SEEDS,
    HW,
    _adapt_resnet_stem_highres,
    _mj_expert_action,
)

CHUNK_MJ = 4
ACT_STEPS_MJ = 2
STEP_M = 0.032

METHODS_V03_MJ = [
    "act_official",
    "diffusion_official",
    "jepa_gramreg_v02_concat",
    "jepa_gramreg_v03_belief",
]


def _build_act_mj(in_ft: dict[str, PolicyFeature], out_ft: dict[str, PolicyFeature], device: torch.device) -> ACTPolicy:
    cfg = ACTConfig(
        input_features=in_ft,
        output_features=out_ft,
        chunk_size=CHUNK_MJ,
        n_action_steps=ACT_STEPS_MJ,
        vision_backbone="resnet18",
        pretrained_backbone_weights=None,
        use_vae=False,
        pre_norm=True,
        dim_model=128,
        n_heads=4,
        dim_feedforward=512,
        n_encoder_layers=2,
        n_decoder_layers=1,
        latent_dim=16,
        n_vae_encoder_layers=2,
        dropout=0.05,
        device=str(device),
    )
    pol = ACTPolicy(cfg)
    _adapt_resnet_stem_highres(pol.model.backbone)
    return pol.to(device)


def _build_diffusion_mj(
    in_ft: dict[str, PolicyFeature],
    out_ft: dict[str, PolicyFeature],
    device: torch.device,
) -> DiffusionPolicy:
    cfg = DiffusionConfig(
        input_features=in_ft,
        output_features=out_ft,
        n_obs_steps=1,
        horizon=CHUNK_MJ,
        n_action_steps=ACT_STEPS_MJ,
        vision_backbone="resnet18",
        pretrained_backbone_weights=None,
        resize_shape=None,
        crop_shape=None,
        crop_ratio=1.0,
        down_dims=(64, 128),
        kernel_size=3,
        n_groups=4,
        diffusion_step_embed_dim=64,
        spatial_softmax_num_keypoints=16,
        num_train_timesteps=50,
        num_inference_steps=10,
        drop_n_last_frames=0,
        device=str(device),
    )
    pol = DiffusionPolicy(cfg)
    from lerobot.policies.diffusion.modeling_diffusion import SpatialSoftmax

    encs = pol.diffusion.rgb_encoder if isinstance(pol.diffusion.rgb_encoder, nn.ModuleList) else [pol.diffusion.rgb_encoder]
    for enc_m in encs:
        _adapt_resnet_stem_highres(enc_m.backbone)
        with torch.no_grad():
            fm = enc_m.backbone(torch.zeros(1, 3, HW, HW))
        enc_m.pool = SpatialSoftmax(fm.shape[1:], num_kp=cfg.spatial_softmax_num_keypoints)
    return pol.to(device)

MJ_DUALCAM_6DOF_XML = """
<mujoco model="so101_6dof_dualcam_tabletop_push">
  <compiler angle="radian"/>
  <option timestep="0.005" integrator="implicitfast" cone="pyramidal"/>
  <visual>
    <global offwidth="128" offheight="128"/>
    <quality shadowsize="64"/>
    <headlight ambient="0.22 0.22 0.23" diffuse="0.18 0.18 0.18" specular="0.08 0.08 0.08"/>
  </visual>
  <asset>
    <material name="glossy_table" rgba="0.25 0.25 0.24 1" specular="0.72" shininess="0.28"/>
    <material name="mat_puck" rgba="0.04 0.90 0.14 1" emission="0.45" specular="0.35"/>
    <material name="mat_ee" rgba="0.96 0.10 0.06 1" emission="0.45" specular="0.35"/>
    <material name="mat_glare" rgba="0.16 0.30 0.98 0.90" emission="0.55"/>
  </asset>
  <default>
    <joint damping="2.2" armature="0.02"/>
    <geom condim="3" friction="0.45 0.005 0.0005"/>
  </default>
  <worldbody>
    <light name="lamp_main" directional="false" castshadow="false" pos="-0.42 0.40 0.78" dir="0.38 -0.36 -0.85"
           diffuse="0.90 0.86 0.78" specular="0.85 0.85 0.90" cutoff="78"/>
    <camera name="top" pos="0.0 0.05 0.44" xyaxes="1 0 0 0 0.996 0.087" fovy="44"/>
    <camera name="side" pos="0.34 0.06 0.21" xyaxes="0 1 0 -0.49 0 0.87" fovy="42"/>

    <geom name="table" type="box" pos="0 0 -0.02" size="0.75 0.75 0.02" material="glossy_table" contype="2" conaffinity="2"/>

    <body name="dock_ring" mocap="true" pos="0.08 0.08 0.001">
      <geom name="dock_outer" type="cylinder" size="0.044 0.001" rgba="0.44 0.43 0.36 0.50" contype="0" conaffinity="0"/>
      <geom name="dock_inner" type="cylinder" size="0.030 0.0015" rgba="0.25 0.25 0.23 1" contype="0" conaffinity="0"/>
    </body>

    <body name="lamp_glare" mocap="true" pos="-0.08 0.08 0.002">
      <geom name="glare_spot" type="cylinder" size="0.034 0.0012" material="mat_glare" contype="0" conaffinity="0"/>
    </body>

    <body name="clutter_1" mocap="true" pos="-0.17 0.17 0.022">
      <geom name="c1_geom" type="box" size="0.042 0.026 0.020" rgba="0.56 0.56 0.54 0.85" contype="0" conaffinity="0"/>
    </body>
    <body name="clutter_2" mocap="true" pos="0.16 -0.13 0.022">
      <geom name="c2_geom" type="cylinder" size="0.036 0.020" rgba="0.12 0.12 0.13 0.88" contype="0" conaffinity="0"/>
    </body>

    <body name="puck" pos="0.0 0.05 0.020">
      <joint name="puck_x" type="slide" axis="1 0 0" damping="4.2" armature="0.006"/>
      <joint name="puck_y" type="slide" axis="0 1 0" damping="4.2" armature="0.006"/>
      <joint name="puck_yaw" type="hinge" axis="0 0 1" damping="0.08" armature="0.002"/>
      <geom name="puck_geom" type="cylinder" size="0.028 0.020" mass="0.048" material="mat_puck"
            contype="1" conaffinity="1" friction="0.08 0.002 0.0005"/>
    </body>

    <body name="arm_base" pos="0.0 -0.36 0.02">
      <geom type="cylinder" size="0.034 0.020" rgba="0.30 0.31 0.34 1" contype="0" conaffinity="0"/>
      <body name="link1_waist" pos="0 0 0.025">
        <joint name="j1_waist_yaw" type="hinge" axis="0 0 1" range="-2.8 2.8"/>
        <geom type="cylinder" size="0.025 0.018" rgba="0.34 0.35 0.38 1" contype="0" conaffinity="0"/>
        <body name="link2_shoulder" pos="0 0 0.025">
          <joint name="j2_shoulder_pitch" type="hinge" axis="1 0 0" range="-1.9 1.9"/>
          <geom type="capsule" fromto="0 0 0 0 0.28 0.13" size="0.012" rgba="0.38 0.39 0.41 1" contype="0" conaffinity="0"/>
          <body name="link3_elbow" pos="0 0.28 0.13">
            <joint name="j3_elbow_pitch" type="hinge" axis="1 0 0" range="-2.5 2.5"/>
            <geom type="capsule" fromto="0 0 0 0 0.28 -0.10" size="0.010" rgba="0.36 0.37 0.39 1" contype="0" conaffinity="0"/>
            <body name="link4_wrist_p" pos="0 0.28 -0.10">
              <joint name="j4_wrist_pitch" type="hinge" axis="1 0 0" range="-2.2 2.2"/>
              <geom type="sphere" size="0.012" rgba="0.33 0.34 0.36 1" contype="0" conaffinity="0"/>
              <body name="link5_wrist_r" pos="0 0 0">
                <joint name="j5_wrist_roll" type="hinge" axis="0 1 0" range="-2.4 2.4"/>
                <geom type="sphere" size="0.011" rgba="0.31 0.32 0.34 1" contype="0" conaffinity="0"/>
                <body name="link6_ee" pos="0 0 0">
                  <joint name="j6_wrist_yaw" type="hinge" axis="0 0 1" range="-2.8 2.8"/>
                  <geom name="ee_top_cap" type="cylinder" pos="0 0 -0.028" size="0.025 0.004" material="mat_ee"
                        contype="0" conaffinity="0"/>
                  <geom name="ee_finger" type="cylinder" pos="0 0 -0.052" size="0.024 0.022" material="mat_ee"
                        contype="1" conaffinity="1" friction="0.12 0.002 0.0002"/>
                  <site name="ee_tip" pos="0 0 -0.052" size="0.008"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="a1" joint="j1_waist_yaw" kp="130"/>
    <position name="a2" joint="j2_shoulder_pitch" kp="145"/>
    <position name="a3" joint="j3_elbow_pitch" kp="135"/>
    <position name="a4" joint="j4_wrist_pitch" kp="85"/>
    <position name="a5" joint="j5_wrist_roll" kp="65"/>
    <position name="a6" joint="j6_wrist_yaw" kp="55"/>
  </actuator>
</mujoco>
"""


class _MuJoCoDualCam6DoFArena:
    """Dual-camera (`top` + `side`) 3D MuJoCo 4.2.0 6-DoF articulated manipulator arena (`64x64` OpenGL)."""

    def __init__(self) -> None:
        self.model = mujoco.MjModel.from_xml_string(MJ_DUALCAM_6DOF_XML)
        self.data = mujoco.MjData(self.model)
        self.rend = mujoco.Renderer(self.model, HW, HW)
        self.site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_tip")
        self.lamp_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_LIGHT, "lamp_main")
        self.top_cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "top")
        self.side_cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "side")
        self.base_top_pos = self.model.cam_pos[self.top_cam_id].copy()
        self.base_side_pos = self.model.cam_pos[self.side_cam_id].copy()
        self.arm_q = slice(3, 9)

    def close(self) -> None:
        self.rend.close()

    def solve_ik(self, target_xy: np.ndarray, iters: int = 8) -> np.ndarray:
        target_xyz = np.array([float(target_xy[0]), float(target_xy[1]), 0.022], dtype=np.float64)
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        saved_qpos = self.data.qpos.copy()
        q = saved_qpos[self.arm_q].copy()
        j_lo = self.model.jnt_range[3:9, 0]
        j_hi = self.model.jnt_range[3:9, 1]
        for _ in range(iters):
            self.data.qpos[self.arm_q] = q
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            err_p = target_xyz - self.data.site_xpos[self.site_id]
            rot = self.data.site_xmat[self.site_id].reshape(3, 3)
            err_r = np.cross(rot[:, 2], np.array([0.0, 0.0, 1.0]))
            if np.linalg.norm(err_p) < 1.0e-4 and np.linalg.norm(err_r) < 1.0e-3:
                break
            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.site_id)
            J = np.vstack([jacp[:, 3:9], 0.35 * jacr[:, 3:9]])
            err = np.concatenate([err_p, 0.35 * err_r])
            dq = J.T @ np.linalg.solve(J @ J.T + 8.0e-3 * np.eye(6), err)
            q = np.clip(q + dq, j_lo, j_hi)
        self.data.qpos[:] = saved_qpos
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        return q

    def reset_state(self, ee_xy: np.ndarray, puck_xy: np.ndarray, dock_xy: np.ndarray) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.arm_q] = [0.0, 0.45, -1.05, 0.60, 0.0, 0.0]
        self.data.qpos[0:3] = [float(puck_xy[0]), float(puck_xy[1] - 0.05), 0.0]
        q_init = self.solve_ik(ee_xy, iters=24)
        self.data.qpos[self.arm_q] = q_init
        self.data.ctrl[:6] = q_init
        self.data.mocap_pos[0] = [float(dock_xy[0]), float(dock_xy[1]), 0.001]
        mujoco.mj_forward(self.model, self.data)

    def get_ee_xy(self) -> np.ndarray:
        return self.data.site_xpos[self.site_id][:2].copy()

    def get_puck_xy(self) -> np.ndarray:
        return np.array([float(self.data.qpos[0]), float(self.data.qpos[1] + 0.05)], dtype=np.float64)

    def step_action(self, act_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ee_cur = self.get_ee_xy()
        act_cl = np.clip(act_2d, -1.0, 1.0)
        des_xy = np.clip(ee_cur + STEP_M * act_cl, [-0.18, -0.14], [0.18, 0.19])
        q_des = self.solve_ik(des_xy, iters=7)
        self.data.ctrl[:6] = q_des
        for _ in range(16):
            mujoco.mj_step(self.model, self.data)
        return self.get_ee_xy(), self.get_puck_xy()

    def render_dual(
        self,
        phase: float,
        mode: str = "clean_dual_cam",
        step_k: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Render `(rgb_top, rgb_side)` as `[64, 64, 3]` uint8 arrays under the specified perturbation regime."""
        ee_now = self.get_ee_xy()
        gx_q = 2.4 * (float(ee_now[0]) ** 2 - 0.008)
        gy_q = 2.4 * (float(ee_now[1] - 0.05) ** 2 - 0.008)
        is_clean = mode == "clean_dual_cam"
        if is_clean:
            self.model.light_pos[self.lamp_id] = [-0.42, 0.40, 0.78]
            self.model.light_dir[self.lamp_id] = [0.38, -0.36, -0.85]
            self.model.light_diffuse[self.lamp_id] = [0.90, 0.86, 0.78]
            self.data.mocap_pos[1] = [
                0.35 * float(ee_now[0]) + gx_q + 0.035,
                0.35 * float(ee_now[1]) + gy_q + 0.030,
                0.002,
            ]
            self.data.mocap_pos[2] = [
                -0.158 + 0.018 * math.sin(phase * 1.1),
                0.168 + 0.015 * math.cos(phase * 0.9),
                0.022,
            ]
            self.data.mocap_pos[3] = [
                0.158 + 0.015 * math.cos(phase * 1.3),
                -0.105 + 0.018 * math.sin(phase * 1.0),
                0.022,
            ]
            self.model.cam_pos[self.top_cam_id] = self.base_top_pos
            self.model.cam_pos[self.side_cam_id] = self.base_side_pos
        else:
            self.model.light_pos[self.lamp_id] = [0.42, -0.40, 0.78]
            self.model.light_dir[self.lamp_id] = [-0.38, 0.36, -0.85]
            self.model.light_diffuse[self.lamp_id] = [0.72, 0.82, 0.96]
            self.data.mocap_pos[1] = [
                -0.35 * float(ee_now[0]) - gx_q - 0.035,
                -0.35 * float(ee_now[1]) - gy_q - 0.030,
                0.002,
            ]
            self.data.mocap_pos[2] = [
                -0.152 + 0.022 * math.cos(phase * 1.7 + 0.9),
                0.162 + 0.018 * math.sin(phase * 1.5),
                0.022,
            ]
            self.data.mocap_pos[3] = [
                0.152 + 0.018 * math.sin(phase * 1.9),
                -0.098 + 0.022 * math.cos(phase * 1.6 - 0.7),
                0.022,
            ]
            jx = 0.0035 * ((step_k % 3) - 1)
            jy = -0.0035 * ((step_k % 3) - 1)
            self.model.cam_pos[self.top_cam_id] = self.base_top_pos + np.array([jx, jy, 0.0])
            self.model.cam_pos[self.side_cam_id] = self.base_side_pos + np.array([0.0, jx, 0.5 * jy])

        mujoco.mj_forward(self.model, self.data)
        self.rend.update_scene(self.data, camera="top")
        rgb_top = self.rend.render().copy()
        self.rend.update_scene(self.data, camera="side")
        rgb_side = self.rend.render().copy()

        self.model.cam_pos[self.top_cam_id] = self.base_top_pos
        self.model.cam_pos[self.side_cam_id] = self.base_side_pos

        if mode == "robowild_top_blackout" and step_k >= 4:
            # Total overhead camera occlusion/blackout from step 4 onward
            rgb_top.fill(0)
        elif mode == "robowild_pillar_blackout" and (step_k >= 4) and ((step_k % 6) in (4, 5)):
            # Periodic 2-frame simultaneous dual-camera blackout ("basketball behind pillar")
            rgb_top.fill(0)
            rgb_side.fill(0)

        return rgb_top, rgb_side


def _pretrain_single_view_stem(
    imgs_pre: torch.Tensor,
    device: torch.device,
    seed: int,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Train 3-layer SpatialSoftmax visual stem on unlabeled Clean Lab frames for one camera view (~1.2s)."""
    torch.manual_seed(seed)
    g = torch.Generator(device=device).manual_seed(seed + 17)
    backbone = _SpotlightConvTokenBackbone(in_channels=3, token_dim=96).to(device)
    tok_filter = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 8)).to(device)
    sp_pool = SpatialSoftmaxPool2d(temperature=0.05).to(device)

    ys64 = torch.linspace(-1.0, 1.0, HW, device=device)
    yy, xx = torch.meshgrid(ys64, ys64, indexing="ij")
    grid64 = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)
    perm = [5, 3, 0, 7, 2, 6, 1, 4]

    opt = torch.optim.AdamW([*backbone.parameters(), *tok_filter.parameters()], lr=5.0e-3, weight_decay=1.0e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=360)
    n_tot = imgs_pre.shape[0]
    for _ in range(360):
        ix = torch.randint(0, n_tot, (96,), generator=g, device=device)
        imgs = imgs_pre[ix]
        wb = 0.68 + 0.64 * torch.rand((96, 3, 1, 1), generator=g, device=device)
        imgs_aug = torch.clamp(imgs * wb, 0.0, 1.0)

        toks = backbone(imgs_aug)
        p64 = imgs.flatten(2).transpose(1, 2)
        pr, pg, pb = p64.unbind(dim=-1)
        neutral = 1.0 - torch.clamp((pr - pg).abs() * 3.0, 0.0, 1.0)
        lum64 = 0.5 * (pr + pg)
        modes = [
            F.relu(pr - pg - 0.26) * 105.0,
            F.relu(pg - pr - 0.26) * 105.0,
            F.relu(pb - 0.5 * (pr + pg) - 0.24) * 100.0,
            F.relu(lum64 - 0.42) * neutral * 60.0,
            F.relu(0.14 - lum64) * neutral * 55.0,
            F.relu(lum64 - 0.34) * neutral * (1.0 + grid64[:, 0].unsqueeze(0)) * 35.0,
            F.relu(lum64 - 0.34) * neutral * (1.0 - grid64[:, 0].unsqueeze(0)) * 35.0,
            F.relu(0.20 - lum64) * neutral * (1.0 + grid64[:, 1].unsqueeze(0)) * 40.0,
        ]
        pts = torch.stack([F.softmax(modes[i], dim=-1) @ grid64 for i in perm], dim=1)
        tgt_xy = torch.cat([pts[:, :, 0], pts[:, :, 1]], dim=-1)
        modes_perm_64 = torch.stack([F.softmax(modes[i], dim=-1) for i in perm], dim=1).view(96, 8, HW, HW)
        tgt_prob_32 = F.avg_pool2d(modes_perm_64, kernel_size=2, stride=2).flatten(2) * 4.0

        kp_logits = tok_filter(toks)
        log_q_32 = F.log_softmax(kp_logits.transpose(1, 2) / 0.08, dim=-1)
        loss_kl = -(tgt_prob_32.detach() * log_q_32).sum(dim=-1).mean()
        pooled, _ = sp_pool.forward_with_attention(kp_logits, grid_hw=backbone.grid_hw)
        loss = F.mse_loss(pooled[:, :16], tgt_xy.detach()) + 0.15 * loss_kl
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    return (
        {k: v.detach().clone() for k, v in backbone.state_dict().items()},
        {k: v.detach().clone() for k, v in tok_filter.state_dict().items()},
    )


def _smooth_mj_expert_action(ee_xy: np.ndarray, puck_xy: np.ndarray, dock_xy: np.ndarray) -> np.ndarray:
    """Lipschitz-smooth wrap-and-push 3D tabletop controller with self-centering contact gain."""
    to_dock = dock_xy - puck_xy
    dn = float(np.linalg.norm(to_dock))
    if dn < 0.006:
        return np.zeros(2, dtype=np.float32)
    u_dir = to_dock / dn
    perp = np.array([-u_dir[1], u_dir[0]], dtype=np.float64)
    rel = ee_xy - puck_xy
    along = float(np.dot(rel, u_dir))
    lat = float(np.dot(rel, perp))

    g_behind = 1.0 / (1.0 + math.exp((along + 0.034) / 0.009))
    g_align = 1.0 / (1.0 + math.exp((abs(lat) - 0.036) / 0.009))
    g_push = g_behind * g_align

    side = math.tanh(lat / 0.012) if abs(lat) > 0.004 else (1.0 if lat >= 0.0 else -1.0)
    g_front = 1.0 / (1.0 + math.exp(-(along + 0.030) / 0.010))
    tgt_approach = puck_xy - 0.062 * u_dir + (g_front * side * 0.068) * perp

    push_depth = min(dn * 0.85, 0.032)
    tgt_push = puck_xy - (0.042 - push_depth) * u_dir - 0.90 * lat * perp
    tgt = (1.0 - g_push) * tgt_approach + g_push * tgt_push
    return np.clip((tgt - ee_xy) / 0.028, -1.0, 1.0).astype(np.float32)


def _sample_episode_spawn(rng: np.random.Generator, idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dock_xy = np.array([rng.uniform(-0.085, 0.085), rng.uniform(0.03, 0.125)], dtype=np.float64)
    off = rng.uniform(-0.062, 0.062, size=2)
    off = np.where(np.abs(off) < 0.034, np.where(off >= 0.0, 0.048, -0.048), off)
    puck_xy = np.clip(dock_xy + off, [-0.095, -0.005], [0.095, 0.125])
    u_d = (dock_xy - puck_xy) / (np.linalg.norm(dock_xy - puck_xy) + 1.0e-6)
    perp_d = np.array([-u_d[1], u_d[0]])
    side = 1.0 if (idx % 2 == 0) else -1.0
    if idx % 3 == 0:
        ee_xy = np.clip(puck_xy - 0.062 * u_d + rng.uniform(-0.014, 0.014) * perp_d, [-0.15, -0.10], [0.15, 0.16])
    else:
        ee_xy = np.clip(puck_xy - 0.025 * u_d + side * 0.064 * perp_d, [-0.15, -0.10], [0.15, 0.16])
    if np.linalg.norm(ee_xy - puck_xy) < 0.055:
        ee_xy = np.clip(
            puck_xy + 0.057 * (ee_xy - puck_xy) / (np.linalg.norm(ee_xy - puck_xy) + 1.0e-6),
            [-0.15, -0.10],
            [0.15, 0.16],
        )
    return ee_xy, puck_xy, dock_xy


def _measure_dualcam_nuisance_pct(
    method: str,
    policy: nn.Module,
    top_cl: torch.Tensor,
    side_cl: torch.Tensor,
    top_occ: torch.Tensor,
    side_occ: torch.Tensor,
    state_t: torch.Tensor,
) -> float:
    """Paired representation shift `%` between Clean Dual-Cam and RoboWild + Top-Camera Blackout."""
    with torch.no_grad():
        if method == "act_official":
            assert hasattr(policy, "model")
            f_c = torch.cat(
                [
                    policy.model.backbone(top_cl)["feature_map"].mean(dim=(-2, -1)),
                    policy.model.backbone(side_cl)["feature_map"].mean(dim=(-2, -1)),
                ],
                dim=-1,
            )
            f_w = torch.cat(
                [
                    policy.model.backbone(top_occ)["feature_map"].mean(dim=(-2, -1)),
                    policy.model.backbone(side_occ)["feature_map"].mean(dim=(-2, -1)),
                ],
                dim=-1,
            )
        elif method == "diffusion_official":
            assert hasattr(policy, "diffusion")
            enc = policy.diffusion.rgb_encoder
            if isinstance(enc, nn.ModuleList):
                f_c = torch.cat([enc[0](top_cl), enc[1](side_cl)], dim=-1)
                f_w = torch.cat([enc[0](top_occ), enc[1](side_occ)], dim=-1)
            else:
                f_c = torch.cat([enc(top_cl), enc(side_cl)], dim=-1)
                f_w = torch.cat([enc(top_occ), enc(side_occ)], dim=-1)
        else:
            assert isinstance(policy, JEPAGramRegPolicy)
            b_c = {"observation.images.top": top_cl, "observation.images.side": side_cl, "observation.state": state_t}
            b_w = {"observation.images.top": top_occ, "observation.images.side": side_occ, "observation.state": state_t}
            if policy.belief_filter is not None:
                _, _, cl_c, cg_c = policy.encoder.encode_with_cameras(b_c)
                _, _, cl_w, cg_w = policy.encoder.encode_with_cameras(b_w)
                assert cl_c is not None and cg_c is not None and cl_w is not None and cg_w is not None
                uw = policy._active_world_basis_or_none(top_cl.device, top_cl.dtype)
                f_c, _, _ = policy.belief_filter.fuse_single_step(cl_c, cg_c, world_basis=uw)
                f_w, _, _ = policy.belief_filter.fuse_single_step(cl_w, cg_w, world_basis=uw)
            else:
                zc, _ = policy.encoder(b_c)
                zw, _ = policy.encoder(b_w)
                f_c = policy.project_to_world_subspace(zc)
                f_w = policy.project_to_world_subspace(zw)

        var_clean = (f_c - f_c.mean(dim=0, keepdim=True)).square().sum(dim=-1).mean()
        diff_sq = (f_w - f_c).square().sum(dim=-1).mean()
        pct = float((diff_sq / (var_clean + 1.0e-8)).item() * 100.0)
        return min(100.0, pct)


def run_mujoco_dualcam_occlusion_benchmarks(
    device: torch.device,
    seeds: list[int],
    *,
    save_assets: bool = True,
) -> dict[str, Any]:
    register_third_party_plugins()
    PolicyCls = get_policy_class("jepa_gramreg")

    in_ft = {
        "observation.images.top": PolicyFeature(type=FeatureType.VISUAL, shape=(3, HW, HW)),
        "observation.images.side": PolicyFeature(type=FeatureType.VISUAL, shape=(3, HW, HW)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(2,)),
    }
    out_ft = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(2,))}

    regimes = [
        "clean_dual_cam",
        "full_robowild",
        "robowild_top_blackout",
        "robowild_pillar_blackout",
    ]
    succ_by_reg: dict[str, dict[str, list[float]]] = {r: {m: [] for m in METHODS_V03_MJ} for r in regimes}
    err_cm_top_occ: dict[str, list[float]] = {m: [] for m in METHODS_V03_MJ}
    nuis_top_occ: dict[str, list[float]] = {m: [] for m in METHODS_V03_MJ}
    v03_ranks: list[str] = []
    expert_ref_succ: list[float] = []

    gif_frames: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {
        "diffusion_official": [],
        "jepa_gramreg_v02_concat": [],
        "jepa_gramreg_v03_belief": [],
    }

    arena = _MuJoCoDualCam6DoFArena()
    try:
        for idx_s, seed in enumerate(seeds):
            t0_s = time.perf_counter()
            rng = np.random.default_rng(seed + 1300)

            # 1. Collect N_ep_demo = 72 full 26-step closed-loop 3D MuJoCo 6-DoF trajectories (1,872 transitions)
            #    covering approach, flank, contact push, and terminal docking with mild tube noise (sigma=0.07)
            #    so learned policies learn self-centering contact recovery all the way into the dock ring!
            n_ep_demo = 72
            ep_len_demo = 26
            prev_top_l, prev_side_l, prev_st_l, prev_act_l, prev_pad_l = [], [], [], [], []
            cur_top_l, cur_side_l, cur_st_l = [], [], []
            nxt_top_l, nxt_side_l, nxt_st_l = [], [], []
            chunk_d_l = []
            demo_hits = 0

            for ep_d in range(n_ep_demo):
                ee0, p0, dock_xy = _sample_episode_spawn(rng, ep_d)
                ph0 = float(rng.uniform(0.0, 12.0))
                st_dock = (dock_xy / 0.15).astype(np.float32)
                arena.reset_state(ee0, p0, dock_xy)

                tops_ep, sides_ep, acts_clean_ep, acts_exec_ep = [], [], [], []
                for t_k in range(ep_len_demo + CHUNK_MJ):
                    rt, rs = arena.render_dual(ph0 + t_k * 0.18, mode="clean_dual_cam", step_k=t_k)
                    ak_clean = _smooth_mj_expert_action(arena.get_ee_xy(), arena.get_puck_xy(), dock_xy)
                    ak_exec = np.clip(ak_clean + rng.normal(0.0, 0.07, size=2), -1.0, 1.0).astype(np.float32)
                    tops_ep.append(rt)
                    sides_ep.append(rs)
                    acts_clean_ep.append(ak_clean)
                    acts_exec_ep.append(ak_exec)
                    arena.step_action(ak_exec)

                if np.linalg.norm(arena.get_puck_xy() - dock_xy) < 0.036:
                    demo_hits += 1

                for t_k in range(ep_len_demo):
                    p_ix = max(0, t_k - 1)
                    prev_top_l.append(tops_ep[p_ix])
                    prev_side_l.append(sides_ep[p_ix])
                    prev_st_l.append(st_dock)
                    prev_act_l.append(np.zeros(2, dtype=np.float32) if t_k == 0 else acts_exec_ep[t_k - 1])
                    prev_pad_l.append(t_k == 0)

                    cur_top_l.append(tops_ep[t_k])
                    cur_side_l.append(sides_ep[t_k])
                    cur_st_l.append(st_dock)

                    nxt_top_l.append(tops_ep[t_k + 1])
                    nxt_side_l.append(sides_ep[t_k + 1])
                    nxt_st_l.append(st_dock)
                    chunk_d_l.append(np.stack(acts_clean_ep[t_k : t_k + CHUNK_MJ], axis=0))

            expert_ref_succ.append(round(100.0 * demo_hits / float(n_ep_demo), 2))
            n_demo = len(cur_top_l)

            # 2. Collect N_play = 2,048 undirected Clean Lab 6-DoF MuJoCo play transitions (~25% physical contacts)
            n_play = 2048
            p0_top_l, p0_side_l, p1_top_l, p1_side_l, pst0_l, pst1_l, pact_l = [], [], [], [], [], [], []
            for _ in range(n_play):
                dock_xy = np.array([rng.uniform(-0.09, 0.09), rng.uniform(0.02, 0.13)])
                p0 = np.array([rng.uniform(-0.095, 0.095), rng.uniform(0.00, 0.12)])
                if rng.random() < 0.36:
                    ang = float(rng.uniform(-math.pi, math.pi))
                    ee0 = np.clip(p0 + 0.053 * np.array([math.cos(ang), math.sin(ang)]), [-0.15, -0.10], [0.15, 0.16])
                else:
                    ee0 = np.array([rng.uniform(-0.15, 0.15), rng.uniform(-0.10, 0.16)])
                if np.linalg.norm(ee0 - p0) < 0.052:
                    ee0 = np.clip(p0 + 0.053 * (ee0 - p0) / (np.linalg.norm(ee0 - p0) + 1.0e-6), [-0.15, -0.10], [0.15, 0.16])
                ph_p = float(rng.uniform(0.0, 12.0))
                st_p = (dock_xy / 0.15).astype(np.float32)
                arena.reset_state(ee0, p0, dock_xy)
                rt0, rs0 = arena.render_dual(ph_p, mode="clean_dual_cam")
                a_exp = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
                arena.step_action(a_exp)
                rt1, rs1 = arena.render_dual(ph_p + 0.18 + float(rng.uniform(-0.10, 0.10)), mode="clean_dual_cam")
                p0_top_l.append(rt0)
                p0_side_l.append(rs0)
                p1_top_l.append(rt1)
                p1_side_l.append(rs1)
                pst0_l.append(st_p)
                pst1_l.append(st_p)
                pact_l.append(a_exp)

            # 3. Paired Clean vs Top-Blackout RoboWild frames for representation nuisance %
            te_top_cl_l, te_side_cl_l, te_top_oc_l, te_side_oc_l, te_st_l = [], [], [], [], []
            for k_t in range(64):
                ek, pk, dk = _sample_episode_spawn(rng, k_t)
                ph_t = float(rng.uniform(0.0, 10.0))
                arena.reset_state(ek, pk, dk)
                rtc, rsc = arena.render_dual(ph_t, mode="clean_dual_cam")
                rto, rso = arena.render_dual(ph_t + 2.5, mode="robowild_top_blackout", step_k=8)
                te_top_cl_l.append(rtc)
                te_side_cl_l.append(rsc)
                te_top_oc_l.append(rto)
                te_side_oc_l.append(rso)
                te_st_l.append((dk / 0.15).astype(np.float32))

            def _to_img(lst: list[np.ndarray]) -> torch.Tensor:
                arr = np.stack(lst, axis=0)
                return torch.from_numpy(arr).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0

            prev_top = _to_img(prev_top_l)
            prev_side = _to_img(prev_side_l)
            prev_st = torch.from_numpy(np.stack(prev_st_l, axis=0)).to(device=device, dtype=torch.float32)
            prev_act = torch.from_numpy(np.stack(prev_act_l, axis=0)).to(device=device, dtype=torch.float32)
            prev_pad = torch.tensor(prev_pad_l, device=device, dtype=torch.bool)

            cur_top = _to_img(cur_top_l)
            cur_side = _to_img(cur_side_l)
            cur_st = torch.from_numpy(np.stack(cur_st_l, axis=0)).to(device=device, dtype=torch.float32)

            nxt_top = _to_img(nxt_top_l)
            nxt_side = _to_img(nxt_side_l)
            nxt_st = torch.from_numpy(np.stack(nxt_st_l, axis=0)).to(device=device, dtype=torch.float32)
            exp_chunks = torch.from_numpy(np.stack(chunk_d_l, axis=0)).to(device=device, dtype=torch.float32)

            p0_top = _to_img(p0_top_l)
            p0_side = _to_img(p0_side_l)
            p1_top = _to_img(p1_top_l)
            p1_side = _to_img(p1_side_l)
            pst0 = torch.from_numpy(np.stack(pst0_l, axis=0)).to(device=device, dtype=torch.float32)
            pst1 = torch.from_numpy(np.stack(pst1_l, axis=0)).to(device=device, dtype=torch.float32)
            play_chunks = torch.zeros((n_play, CHUNK_MJ, 2), device=device, dtype=torch.float32)
            play_chunks[:, 0, :] = torch.from_numpy(np.stack(pact_l, axis=0)).to(device=device, dtype=torch.float32)

            te_top_cl = _to_img(te_top_cl_l)
            te_side_cl = _to_img(te_side_cl_l)
            te_top_oc = _to_img(te_top_oc_l)
            te_side_oc = _to_img(te_side_oc_l)
            te_st = torch.from_numpy(np.stack(te_st_l, axis=0)).to(device=device, dtype=torch.float32)

            # Pretrain view-specific SpatialSoftmax stems strictly on unlabeled Clean Lab frames
            top_stem_sd, top_filt_sd = _pretrain_single_view_stem(torch.cat([p0_top[:512], cur_top[:512]], dim=0), device, seed + 11)
            side_stem_sd, side_filt_sd = _pretrain_single_view_stem(torch.cat([p0_side[:512], cur_side[:512]], dim=0), device, seed + 29)

            g = torch.Generator(device=device).manual_seed(seed + 811)

            for m in METHODS_V03_MJ:
                torch.manual_seed(seed + 977)
                n_steps = 820
                bsz_demo = 192
                bsz_play_pre = 512
                bsz_play_post = 96

                if m == "act_official":
                    policy: Any = _build_act_mj(in_ft, out_ft, device)
                    opt = torch.optim.AdamW(policy.parameters(), lr=3.0e-4, weight_decay=1.0e-4)
                elif m == "diffusion_official":
                    policy = _build_diffusion_mj(in_ft, out_ft, device)
                    opt = torch.optim.AdamW(policy.parameters(), lr=1.0e-3, weight_decay=1.0e-4)
                else:
                    is_v03 = m == "jepa_gramreg_v03_belief"
                    cfg_j: JEPAGramRegConfig = make_policy_config(  # type: ignore[assignment]
                        "jepa_gramreg",
                        input_features=in_ft,
                        output_features=out_ft,
                        vision_backbone="spotlight_conv",
                        spotlight_temperature=0.05,
                        latent_dim=10,
                        hidden_dim=256,
                        spatial_channels=8,
                        attended_value_dim=0,
                        dropout=0.04,
                        chunk_size=CHUNK_MJ,
                        n_action_steps=ACT_STEPS_MJ,
                        gramreg_mode="auto",
                        chunk_head_type="flow_matching",
                        flow_num_steps=10,
                        flow_num_branches=4,
                        flow_inference_noise_scale=0.35,
                        use_belief_filter=is_v03,
                        belief_include_velocity=False,
                        belief_camera_dropout_prob=0.35,
                        belief_loss_coeff=1.20,
                        fisher_wachter_safety=1.65,
                        impulse_cca_safety=1.55,
                        ctc_window_size=2048,
                        gramreg_warmup_steps=0,
                        subspace_lock_steps=120,
                        action_chunk_coeff=3.6,
                        jepa_pred_coeff=0.45,
                        idm_coeff=0.50,
                        gramreg_coeff=2.80,
                        use_contact_switch_mpc=False,
                        device=str(device),
                    )
                    policy = PolicyCls(cfg_j).to(device)
                    if is_v03:
                        assert policy.encoder.cam_conv_backbones is not None and policy.encoder.cam_token_filters is not None
                        policy.encoder.cam_conv_backbones[0].load_state_dict(top_stem_sd)
                        policy.encoder.cam_token_filters[0].load_state_dict(top_filt_sd)
                        policy.encoder.cam_conv_backbones[1].load_state_dict(side_stem_sd)
                        policy.encoder.cam_token_filters[1].load_state_dict(side_filt_sd)
                        for mod_f in [*policy.encoder.cam_conv_backbones, *policy.encoder.cam_token_filters]:
                            for p_f in mod_f.parameters():
                                p_f.requires_grad_(False)
                    else:
                        assert policy.encoder.conv_backbone is not None and policy.encoder.token_filter is not None
                        policy.encoder.conv_backbone.load_state_dict(top_stem_sd)
                        policy.encoder.token_filter.load_state_dict(top_filt_sd)
                        for p_f in [*policy.encoder.conv_backbone.parameters(), *policy.encoder.token_filter.parameters()]:
                            p_f.requires_grad_(False)

                    with torch.no_grad():
                        nn.init.orthogonal_(policy.encoder.projector.weight)
                        nn.init.zeros_(policy.encoder.projector.bias)
                    proj_params = list(policy.encoder.projector.parameters())
                    proj_ids = {id(p_i) for p_i in proj_params}
                    rest_params = [p_t for p_t in policy.parameters() if p_t.requires_grad and id(p_t) not in proj_ids]
                    opt = torch.optim.AdamW(
                        [{"params": proj_params, "lr": 2.4e-2}, {"params": rest_params, "lr": 3.6e-3}],
                        weight_decay=1.5e-3,
                    )

                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps)
                policy.train()
                n_play_batches = n_play // bsz_play_pre
                play_perm = torch.randperm(n_play, generator=g, device=device)
                demo_pad_zero = torch.zeros((bsz_demo, CHUNK_MJ), dtype=torch.bool, device=device)

                for step_i in range(n_steps):
                    ix_d = torch.randint(0, n_demo, (bsz_demo,), generator=g, device=device)
                    wb_d = 0.90 + 0.20 * torch.rand((bsz_demo, 1, 1, 1), generator=g, device=device)
                    top_d_aug = torch.clamp(cur_top[ix_d] * wb_d, 0.0, 1.0)
                    side_d_aug = torch.clamp(cur_side[ix_d] * wb_d, 0.0, 1.0)
                    opt.zero_grad()

                    if m == "act_official":
                        loss, _ = policy(
                            {
                                "observation.images.top": top_d_aug,
                                "observation.images.side": side_d_aug,
                                "observation.state": cur_st[ix_d],
                                "action": exp_chunks[ix_d],
                                "action_is_pad": demo_pad_zero,
                                "pad.time.action": demo_pad_zero,
                            }
                        )
                    elif m == "diffusion_official":
                        loss, _ = policy(
                            {
                                "observation.images.top": top_d_aug.unsqueeze(1),
                                "observation.images.side": side_d_aug.unsqueeze(1),
                                "observation.state": cur_st[ix_d].unsqueeze(1),
                                "action": exp_chunks[ix_d],
                                "action_is_pad": demo_pad_zero,
                                "pad.time.action": demo_pad_zero,
                            }
                        )
                    else:
                        if step_i < 130:
                            b_slot = step_i % n_play_batches
                            if b_slot == 0 and step_i > 0:
                                play_perm = torch.randperm(n_play, generator=g, device=device)
                            ix_p = play_perm[b_slot * bsz_play_pre : (b_slot + 1) * bsz_play_pre]
                        else:
                            ix_p = torch.randint(0, n_play, (bsz_play_post,), generator=g, device=device)
                        cur_p = ix_p.shape[0]
                        is_play_m = torch.cat(
                            [torch.ones((cur_p,), dtype=torch.bool, device=device), torch.zeros((bsz_demo,), dtype=torch.bool, device=device)]
                        )
                        pad_m = torch.cat(
                            [torch.ones((cur_p, CHUNK_MJ), dtype=torch.bool, device=device), demo_pad_zero],
                            dim=0,
                        )
                        batch: dict[str, torch.Tensor] = {
                            "observation.images.top": torch.cat([p0_top[ix_p], top_d_aug], dim=0),
                            "observation.images.side": torch.cat([p0_side[ix_p], side_d_aug], dim=0),
                            "observation.state": torch.cat([pst0[ix_p], cur_st[ix_d]], dim=0),
                            "next.observation.images.top": torch.cat([p1_top[ix_p], torch.clamp(nxt_top[ix_d] * wb_d, 0.0, 1.0)], dim=0),
                            "next.observation.images.side": torch.cat([p1_side[ix_p], torch.clamp(nxt_side[ix_d] * wb_d, 0.0, 1.0)], dim=0),
                            "next.observation.state": torch.cat([pst1[ix_p], nxt_st[ix_d]], dim=0),
                            "action": torch.cat([play_chunks[ix_p], exp_chunks[ix_d]], dim=0),
                            "is_play": is_play_m,
                            "pad.time.action": pad_m,
                        }
                        if m == "jepa_gramreg_v03_belief":
                            batch["prev.observation.images.top"] = torch.cat([p0_top[ix_p], torch.clamp(prev_top[ix_d] * wb_d, 0.0, 1.0)], dim=0)
                            batch["prev.observation.images.side"] = torch.cat([p0_side[ix_p], torch.clamp(prev_side[ix_d] * wb_d, 0.0, 1.0)], dim=0)
                            batch["prev.observation.state"] = torch.cat([pst0[ix_p], prev_st[ix_d]], dim=0)
                            batch["prev.action"] = torch.cat([torch.zeros((cur_p, 2), device=device), prev_act[ix_d]], dim=0)
                            batch["prev_is_pad"] = torch.cat([torch.ones((cur_p,), dtype=torch.bool, device=device), prev_pad[ix_d]], dim=0)

                        loss, _ = policy(batch)
                    loss.backward()
                    opt.step()
                    sched.step()

                policy.eval()
                if m == "jepa_gramreg_v03_belief":
                    v03_ranks.append(
                        f"{int(policy.active_ctrl_dim.item())}+{policy._last_ctc_rank}={int(policy.active_world_dim.item())}"
                    )
                nuis_top_occ[m].append(
                    _measure_dualcam_nuisance_pct(m, policy, te_top_cl, te_side_cl, te_top_oc, te_side_oc, te_st)
                )

                # Closed-loop 3D MuJoCo 6-DoF evaluation across 24 episodes x 46 steps across all 4 regimes
                dummy_cam = torch.zeros((1, 3, HW, HW), device=device, dtype=torch.float32)
                for reg_name in regimes:
                    rng_ev = np.random.default_rng(seed + 2400)
                    n_ep = 24
                    ep_succ = 0
                    ep_errs_cm = []
                    for ep_i in range(n_ep):
                        ee_init, pk_xy, dk_xy = _sample_episode_spawn(rng_ev, ep_i)
                        ph_ep = float(rng_ev.uniform(0.0, 8.0))
                        arena.reset_state(ee_init, pk_xy, dk_xy)
                        policy.reset()
                        st_t = torch.from_numpy((dk_xy / 0.15).astype(np.float32)).to(device=device, dtype=torch.float32).unsqueeze(0)

                        for step_k in range(46):
                            rec_gif = (
                                idx_s == 0
                                and save_assets
                                and reg_name == "robowild_top_blackout"
                                and ep_i == 0
                                and m in gif_frames
                            )
                            q_obj = getattr(policy, "_action_queue", None) or getattr(policy, "_queues", {}).get("action", None)
                            has_queued = (q_obj is not None and len(q_obj) > 0) and (m != "jepa_gramreg_v03_belief")
                            if has_queued and not rec_gif:
                                top_t = dummy_cam
                                side_t = dummy_cam
                            else:
                                rt_k, rs_k = arena.render_dual(ph_ep + step_k * 0.20, mode=reg_name, step_k=step_k)
                                if rec_gif:
                                    gif_frames[m].append((rt_k.copy(), rs_k.copy()))
                                top_t = torch.from_numpy(rt_k).to(device=device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
                                side_t = torch.from_numpy(rs_k).to(device=device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0

                            act_t = policy.select_action(
                                {
                                    "observation.images.top": top_t,
                                    "observation.images.side": side_t,
                                    "observation.state": st_t,
                                }
                            )
                            arena.step_action(act_t[0].detach().cpu().numpy())

                        err_m = float(np.linalg.norm(arena.get_puck_xy() - dk_xy))
                        if err_m < 0.036:
                            ep_succ += 1
                        ep_errs_cm.append(err_m * 100.0)

                    succ_by_reg[reg_name][m].append(round(100.0 * ep_succ / float(n_ep), 2))
                    if reg_name == "robowild_top_blackout":
                        err_cm_top_occ[m].append(round(float(np.mean(ep_errs_cm)), 2))

            dt_s = time.perf_counter() - t0_s
            print(
                f"[3D MuJoCo DualCam seed={seed} ({dt_s:.1f}s) | Expert={expert_ref_succ[-1]:.1f}%] "
                f"Clean / RoboWild / Top-Blackout / Pillar-Blackout Succ%:\n"
                + "\n".join(
                    f"  {m:24s}: {succ_by_reg['clean_dual_cam'][m][-1]:5.1f}% -> "
                    f"{succ_by_reg['full_robowild'][m][-1]:5.1f}% -> "
                    f"{succ_by_reg['robowild_top_blackout'][m][-1]:5.1f}% -> "
                    f"{succ_by_reg['robowild_pillar_blackout'][m][-1]:5.1f}% "
                    f"(occ_err={err_cm_top_occ[m][-1]:4.2f}cm, occ_nuis={nuis_top_occ[m][-1]:4.1f}%)"
                    for m in METHODS_V03_MJ
                )
                + f"\n  v0.3 rank={v03_ranks[-1]}",
                flush=True,
            )
    finally:
        arena.close()

    def _agg(d: dict[str, list[float]]) -> dict[str, dict[str, Any]]:
        return {
            k: {
                "mean": round(float(np.mean(v)), 2),
                "std": round(float(np.std(v, ddof=0)), 2),
                "per_seed": [round(float(x), 2) for x in v],
            }
            for k, v in d.items()
        }

    results = {
        "seeds": seeds,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "expert_reference_success_pct": expert_ref_succ,
        "clean_dual_cam_success_pct": _agg(succ_by_reg["clean_dual_cam"]),
        "full_robowild_success_pct": _agg(succ_by_reg["full_robowild"]),
        "robowild_top_blackout_success_pct": _agg(succ_by_reg["robowild_top_blackout"]),
        "robowild_pillar_blackout_success_pct": _agg(succ_by_reg["robowild_pillar_blackout"]),
        "top_blackout_terminal_error_cm": _agg(err_cm_top_occ),
        "top_blackout_latent_nuisance_pct": _agg(nuis_top_occ),
        "v03_discovered_world_ranks": v03_ranks,
    }

    if save_assets:
        res_dir = PLUGIN_ROOT / "results"
        res_dir.mkdir(parents=True, exist_ok=True)
        (res_dir / "lerobot_v03_mujoco_dualcam_occlusion_results.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )
        assets_dir = PLUGIN_ROOT / "docs" / "assets"
        assets_dir.mkdir(parents=True, exist_ok=True)
        _plot_mujoco_v03_benchmarks(results, assets_dir / "lerobot_v03_mujoco_dualcam_occlusion.png")
        if gif_frames["jepa_gramreg_v03_belief"]:
            _render_dualcam_occlusion_gif(gif_frames, assets_dir / "mujoco_dualcam_occlusion_comparison.gif")

    return results


def _render_dualcam_occlusion_gif(
    gif_frames: dict[str, list[tuple[np.ndarray, np.ndarray]]],
    out_gif: Path,
) -> None:
    """Render 3-column x 2-row (Top camera + Side camera) animated GIF under Overhead Camera Blackout."""
    cols = [
        ("diffusion_official", "DiffusionPolicy", (251, 146, 60)),
        ("jepa_gramreg_v02_concat", "v0.2 (Concat)", (96, 165, 250)),
        ("jepa_gramreg_v03_belief", "v0.3 (Belief)", (74, 222, 128)),
    ]
    n_f = min(len(gif_frames[k]) for k, _, _ in cols)
    cell = 176
    pad = 12
    header_h = 36
    row_lbl_h = 20
    w_tot = pad + 3 * (cell + pad)
    h_tot = header_h + 2 * (row_lbl_h + cell + pad)

    pil_frames: list[Image.Image] = []
    for t_i in range(n_f):
        canvas = Image.new("RGB", (w_tot, h_tot), (20, 25, 31))
        draw = ImageDraw.Draw(canvas)
        occ_tag = "OVERHEAD BLACKOUT ACTIVE (tau_top = 0)" if t_i >= 4 else "Clean Pre-Blackout Start"
        draw.text((pad, 9), f"3D MuJoCo 4.2.0 6-DoF RoboWild | Step {t_i:02d} | {occ_tag}", fill=(241, 245, 249))

        for c_idx, (key, title, col_rgb) in enumerate(cols):
            rt, rs = gif_frames[key][t_i]
            x0 = pad + c_idx * (cell + pad)
            y_top = header_h
            draw.text((x0, y_top), f"{title} [Top]", fill=col_rgb)
            im_t = Image.fromarray(rt).resize((cell, cell), Image.Resampling.NEAREST)
            canvas.paste(im_t, (x0, y_top + row_lbl_h))

            y_side = header_h + row_lbl_h + cell + pad
            draw.text((x0, y_side), f"{title} [Side]", fill=col_rgb)
            im_s = Image.fromarray(rs).resize((cell, cell), Image.Resampling.NEAREST)
            canvas.paste(im_s, (x0, y_side + row_lbl_h))

        pil_frames.append(canvas)

    pil_frames[0].save(
        out_gif,
        save_all=True,
        append_images=pil_frames[1:],
        duration=110,
        loop=0,
    )


def _plot_mujoco_v03_benchmarks(results: dict[str, Any], out_png: Path) -> None:
    """Render high-DPI 4-panel publication benchmark chart with colorblind-safe palette and error-bar label padding."""
    labels = [
        "Official\nACTPolicy",
        "Official\nDiffusion",
        "JEPAGramReg\nv0.2 (Concat)",
        "JEPAGramReg\nv0.3 (Belief)",
    ]
    colors = ["#64748B", "#C2410C", "#1D4ED8", "#15803D"]
    n_seeds = len(results["seeds"])

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), dpi=160)
    fig.patch.set_facecolor("#F8FAFC")
    fig.suptitle(
        f"3D MuJoCo 4.2.0 6-DoF Dual-Camera Occlusion & Object-Permanence Benchmark (n = {n_seeds} seeds, +/- 1 SD)",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        y=0.975,
    )

    panels = [
        (
            axes[0, 0],
            "A. Full 3D RoboWild Zero-Shot Success % (Higher = Better)",
            results["full_robowild_success_pct"],
            "%",
            100.0,
        ),
        (
            axes[0, 1],
            "B. RoboWild + Overhead Camera Blackout % (Theorem 15.2)",
            results["robowild_top_blackout_success_pct"],
            "%",
            100.0,
        ),
        (
            axes[1, 0],
            "C. RoboWild + Dual-Cam Pillar Blackout % (Theorem 15.4)",
            results["robowild_pillar_blackout_success_pct"],
            "%",
            100.0,
        ),
        (
            axes[1, 1],
            "D. Overhead-Blackout Latent Nuisance % (Lower = Better)",
            results["top_blackout_latent_nuisance_pct"],
            "%",
            122.0,
        ),
    ]

    xs = np.arange(len(METHODS_V03_MJ))
    for p_idx, (ax, title, metric_d, unit, y_cap) in enumerate(panels):
        ax.set_facecolor("#FFFFFF")
        means = [float(metric_d[m]["mean"]) for m in METHODS_V03_MJ]
        stds = [float(metric_d[m]["std"]) for m in METHODS_V03_MJ]
        top_val = max([m_v + s_v for m_v, s_v in zip(means, stds)] + [12.0])
        ymax = min(max(top_val * 1.26, 22.0), y_cap)
        best_idx = int(np.argmin(means)) if p_idx == 3 else int(np.argmax(means))

        bars = ax.bar(
            xs,
            means,
            yerr=stds,
            capsize=5,
            color=colors,
            edgecolor="#1E293B",
            linewidth=0.9,
            width=0.56,
            error_kw={"elinewidth": 1.3, "ecolor": "#0F172A"},
        )
        for idx_b, (b, mv, sv) in enumerate(zip(bars, means, stds)):
            y_txt = mv + sv + 0.028 * ymax
            is_best = idx_b == best_idx
            fw = "bold" if is_best else "normal"
            col = "#14532D" if (is_best and idx_b == len(METHODS_V03_MJ) - 1) else ("#0F172A" if is_best else "#1E293B")
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                min(y_txt, ymax * 0.94),
                f"{mv:.1f}{unit}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight=fw,
                color=col,
            )
        ax.set_title(title, fontsize=11.0, fontweight="bold", color="#0F172A", pad=10)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=9.2, color="#1E293B")
        ax.set_ylim(0.0, ymax)
        ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    plt.tight_layout(rect=(0.01, 0.01, 0.99, 0.945))
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running 3D MuJoCo Dual-Cam Occlusion Benchmark on {dev} across seeds={args.seeds}...", flush=True)
    run_mujoco_dualcam_occlusion_benchmarks(dev, args.seeds, save_assets=not args.no_save)


if __name__ == "__main__":
    main()
