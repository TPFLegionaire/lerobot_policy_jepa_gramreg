"""5-Seed RTX 3090 3D MuJoCo 4.2.0 6-DoF Complementary Stereo & Multi-Camera Occlusion Benchmark (`v0.4.0`, Theorem 16).

Evaluates 5 policies head-to-head on a true 3D `(X, Y, Z)` 6-DoF articulated robot arm (`SO-101`-style)
spatial reach-and-hover task in `MuJoCo 4.2.0` with orthogonal `64x64` OpenGL cameras:
  - `observation.images.top`: Overhead camera along `-Z` (resolves `(X, Y)`, foreshortens vertical `Z`),
  - `observation.images.side`: Horizontal side camera along `-X` (resolves `(Y, Z)`, foreshortens lateral `X`),
  - `observation.state`: 1D constant zero task token (pure dual-camera 3D visuomotor control, zero proprio/target cheat).

Compares:
  1. `act_official` (Official Hugging Face `LeRobot` `ACTPolicy`),
  2. `diffusion_official` (Official Hugging Face `LeRobot` `DiffusionPolicy`, `clip_sample=False`),
  3. `jepa_gramreg_v02_concat` (`v0.2.0`, unweighted multi-camera concatenation),
  4. `jepa_gramreg_v03_belief` (`v0.3.0`, Camera-0 anchored isotropic `U_world` belief filter, Theorem 15),
  5. `jepa_gramreg_v04_stereo` (`v0.4.0`, Complementary 3D Stereo `U_0 (+) U_{1\\0}` + anisotropic directional
     camera precision + `LocalRetinaContrastNorm`, Theorem 16)

across 5 seeds (`11, 23, 37, 53, 71`) and 5 regimes:
  - `clean_3d_stereo`: Clean Lab 3D `(X, Y, Z)` docking (`< 3.8 cm` 3D Euclidean radius),
  - `robowild_3d_shift`: 180-deg flipped 3D spotlight + pose-coupled 3D glare + moving 3D clutter + camera jitter,
  - `robowild_top_blackout`: 3D RoboWild + total overhead camera (`top`) blackout from step `t >= 3`,
  - `robowild_side_blackout`: 3D RoboWild + total side camera (`side`) blackout from step `t >= 3`,
  - `robowild_dual_blackout`: 3D RoboWild + periodic simultaneous dual-camera blackouts (`2` frames every `5` steps).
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
)

CHUNK_3D = 4
ACT_STEPS_3D = 2
STEP_3D_M = 0.036
DOCK_3D_THRESH_M = 0.040

METHODS_MJ_V04 = [
    "act_official",
    "diffusion_official",
    "jepa_gramreg_v02_concat",
    "jepa_gramreg_v03_belief",
    "jepa_gramreg_v04_stereo",
]

MJ_3D_STEREO_6DOF_XML = """
<mujoco model="so101_6dof_3d_stereo_spatial_reach">
  <compiler angle="radian"/>
  <option timestep="0.005" integrator="implicitfast" cone="pyramidal"/>
  <visual>
    <global offwidth="128" offheight="128"/>
    <quality shadowsize="64"/>
    <headlight ambient="0.22 0.22 0.24" diffuse="0.18 0.18 0.18" specular="0.08 0.08 0.08"/>
  </visual>
  <asset>
    <material name="glossy_table" rgba="0.22 0.23 0.25 1" specular="0.65" shininess="0.25"/>
    <material name="mat_target" rgba="0.04 0.92 0.18 1" emission="0.52" specular="0.30"/>
    <material name="mat_ee" rgba="0.96 0.12 0.08 1" emission="0.52" specular="0.30"/>
    <material name="mat_glare" rgba="0.18 0.34 0.98 0.88" emission="0.58"/>
  </asset>
  <default>
    <joint damping="2.2" armature="0.02"/>
    <geom condim="3" friction="0.40 0.005 0.0005"/>
  </default>
  <worldbody>
    <light name="lamp_main" directional="false" castshadow="false" pos="-0.40 0.38 0.82" dir="0.38 -0.35 -0.85"
           diffuse="0.88 0.85 0.78" specular="0.80 0.80 0.88" cutoff="78"/>
    <camera name="top" pos="0.0 0.05 0.50" xyaxes="1 0 0 0 1 0" fovy="42"/>
    <camera name="side" pos="0.44 0.05 0.105" xyaxes="0 1 0 0 0 1" fovy="40"/>

    <geom name="table" type="box" pos="0 0 -0.02" size="0.75 0.75 0.02" material="glossy_table" contype="0" conaffinity="0"/>

    <body name="target_orb" mocap="true" pos="0.06 0.07 0.10">
      <geom name="target_sphere" type="sphere" size="0.022" material="mat_target" contype="0" conaffinity="0"/>
    </body>

    <body name="lamp_glare" mocap="true" pos="-0.08 0.08 0.06">
      <geom name="glare_orb" type="sphere" size="0.028" material="mat_glare" contype="0" conaffinity="0"/>
    </body>

    <body name="clutter_1" mocap="true" pos="-0.16 0.18 0.04">
      <geom name="c1_geom" type="box" size="0.035 0.024 0.024" rgba="0.54 0.54 0.52 0.85" contype="0" conaffinity="0"/>
    </body>
    <body name="clutter_2" mocap="true" pos="0.15 -0.11 0.15">
      <geom name="c2_geom" type="cylinder" size="0.030 0.022" rgba="0.14 0.14 0.16 0.88" contype="0" conaffinity="0"/>
    </body>

    <body name="arm_base" pos="0.0 -0.34 0.00">
      <geom type="cylinder" size="0.032 0.018" rgba="0.30 0.31 0.34 1" contype="0" conaffinity="0"/>
      <body name="link1_waist" pos="0 0 0.022">
        <joint name="j1_waist_yaw" type="hinge" axis="0 0 1" range="-2.8 2.8"/>
        <geom type="cylinder" size="0.024 0.016" rgba="0.34 0.35 0.38 1" contype="0" conaffinity="0"/>
        <body name="link2_shoulder" pos="0 0 0.022">
          <joint name="j2_shoulder_pitch" type="hinge" axis="1 0 0" range="-1.9 1.9"/>
          <geom type="capsule" fromto="0 0 0 0 0.27 0.15" size="0.011" rgba="0.38 0.39 0.41 1" contype="0" conaffinity="0"/>
          <body name="link3_elbow" pos="0 0.27 0.15">
            <joint name="j3_elbow_pitch" type="hinge" axis="1 0 0" range="-2.5 2.5"/>
            <geom type="capsule" fromto="0 0 0 0 0.27 -0.08" size="0.009" rgba="0.36 0.37 0.39 1" contype="0" conaffinity="0"/>
            <body name="link4_wrist_p" pos="0 0.27 -0.08">
              <joint name="j4_wrist_pitch" type="hinge" axis="1 0 0" range="-2.2 2.2"/>
              <geom type="sphere" size="0.011" rgba="0.33 0.34 0.36 1" contype="0" conaffinity="0"/>
              <body name="link5_wrist_r" pos="0 0 0">
                <joint name="j5_wrist_roll" type="hinge" axis="0 1 0" range="-2.4 2.4"/>
                <geom type="sphere" size="0.010" rgba="0.31 0.32 0.34 1" contype="0" conaffinity="0"/>
                <body name="link6_ee" pos="0 0 0">
                  <joint name="j6_wrist_yaw" type="hinge" axis="0 0 1" range="-2.8 2.8"/>
                  <geom name="ee_sphere" type="sphere" pos="0 0 -0.042" size="0.023" material="mat_ee" contype="0" conaffinity="0"/>
                  <site name="ee_tip" pos="0 0 -0.042" size="0.008"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="a1" joint="j1_waist_yaw" kp="135"/>
    <position name="a2" joint="j2_shoulder_pitch" kp="150"/>
    <position name="a3" joint="j3_elbow_pitch" kp="140"/>
    <position name="a4" joint="j4_wrist_pitch" kp="90"/>
    <position name="a5" joint="j5_wrist_roll" kp="65"/>
    <position name="a6" joint="j6_wrist_yaw" kp="55"/>
  </actuator>
</mujoco>
"""


def _build_act_mj3d(
    in_ft: dict[str, PolicyFeature], out_ft: dict[str, PolicyFeature], device: torch.device
) -> ACTPolicy:
    cfg = ACTConfig(
        input_features=in_ft,
        output_features=out_ft,
        chunk_size=CHUNK_3D,
        n_action_steps=ACT_STEPS_3D,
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


def _build_diffusion_mj3d(
    in_ft: dict[str, PolicyFeature], out_ft: dict[str, PolicyFeature], device: torch.device
) -> DiffusionPolicy:
    cfg = DiffusionConfig(
        input_features=in_ft,
        output_features=out_ft,
        n_obs_steps=1,
        horizon=CHUNK_3D,
        n_action_steps=ACT_STEPS_3D,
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
        clip_sample=False,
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


class _MuJoCo3DStereo6DoFArena:
    """Orthogonal dual-camera (`top` XY + `side` YZ) 3D MuJoCo 4.2.0 6-DoF spatial reach arena."""

    def __init__(self) -> None:
        self.model = mujoco.MjModel.from_xml_string(MJ_3D_STEREO_6DOF_XML)
        self.data = mujoco.MjData(self.model)
        self.rend = mujoco.Renderer(self.model, HW, HW)
        self.site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_tip")
        self.lamp_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_LIGHT, "lamp_main")
        self.top_cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "top")
        self.side_cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "side")
        self.base_top_pos = self.model.cam_pos[self.top_cam_id].copy()
        self.base_side_pos = self.model.cam_pos[self.side_cam_id].copy()

    def close(self) -> None:
        self.rend.close()

    def solve_ik_3d(self, target_xyz: np.ndarray, iters: int = 10) -> np.ndarray:
        tgt = np.clip(target_xyz, [-0.14, -0.06, 0.025], [0.14, 0.16, 0.185]).astype(np.float64)
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        saved_q = self.data.qpos.copy()
        q = saved_q[:6].copy()
        j_lo = self.model.jnt_range[:6, 0]
        j_hi = self.model.jnt_range[:6, 1]
        for _ in range(iters):
            self.data.qpos[:6] = q
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            err_p = tgt - self.data.site_xpos[self.site_id]
            if np.linalg.norm(err_p) < 1.0e-4:
                break
            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.site_id)
            J = jacp[:, :6]
            dq = J.T @ np.linalg.solve(J @ J.T + 6.0e-3 * np.eye(3), err_p)
            q = np.clip(q + dq, j_lo, j_hi)
        self.data.qpos[:] = saved_q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        return q

    def reset_state(self, ee_xyz: np.ndarray, target_xyz: np.ndarray) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:6] = [0.0, 0.35, -0.95, 0.55, 0.0, 0.0]
        q_init = self.solve_ik_3d(ee_xyz, iters=24)
        self.data.qpos[:6] = q_init
        self.data.ctrl[:6] = q_init
        self.data.mocap_pos[0] = target_xyz.astype(np.float64)
        mujoco.mj_forward(self.model, self.data)

    def get_ee_xyz(self) -> np.ndarray:
        return self.data.site_xpos[self.site_id].copy()

    def get_target_xyz(self) -> np.ndarray:
        return self.data.mocap_pos[0].copy()

    def step_action_3d(self, act_3d: np.ndarray) -> np.ndarray:
        a = np.clip(np.asarray(act_3d, dtype=np.float64), -1.0, 1.0)
        cur_xyz = self.get_ee_xyz()
        des_xyz = np.clip(cur_xyz + STEP_3D_M * a, [-0.13, -0.05, 0.028], [0.13, 0.15, 0.180])
        q_cmd = self.solve_ik_3d(des_xyz, iters=10)
        self.data.ctrl[:6] = q_cmd
        for _ in range(16):
            mujoco.mj_step(self.model, self.data)
        return self.get_ee_xyz()

    def render_dual(self, phase: float, *, mode: str, step_k: int = 0) -> tuple[np.ndarray, np.ndarray]:
        ee = self.get_ee_xyz()
        gx_q = 7.5 * (float(ee[0]) ** 2 - 0.005)
        gz_q = 7.5 * (float(ee[2] - 0.10) ** 2 - 0.003)
        is_wild = mode != "clean_3d_stereo"
        if not is_wild:
            self.model.light_pos[self.lamp_id] = [-0.40, 0.38, 0.82]
            self.model.light_dir[self.lamp_id] = [0.38, -0.35, -0.85]
            self.model.light_diffuse[self.lamp_id] = [0.88, 0.85, 0.78]
            # Clean Lab: pose-coupled 3D specular glare (+0.45 * ee + quad) + 2 uncontrolled moving 3D clutter bodies!
            self.data.mocap_pos[1] = [
                0.45 * float(ee[0]) + gx_q + 0.030,
                0.05 + 0.35 * float(ee[1] - 0.05),
                0.10 + 0.45 * float(ee[2] - 0.10) + gz_q,
            ]
            self.data.mocap_pos[2] = [-0.155 + 0.022 * math.sin(phase * 1.1), 0.165 + 0.016 * math.cos(phase * 0.9), 0.045 + 0.020 * math.sin(phase)]
            self.data.mocap_pos[3] = [0.155 + 0.018 * math.cos(phase * 1.3), -0.100 + 0.020 * math.sin(phase * 1.0), 0.150 + 0.018 * math.cos(phase)]
            self.model.cam_pos[self.top_cam_id] = self.base_top_pos
            self.model.cam_pos[self.side_cam_id] = self.base_side_pos
        else:
            # 180-deg flipped 3D spotlight + INVERTED pose-coupled 3D specular glare (-0.45 * ee - quad) + shifted 3D clutter + cam jitter
            self.model.light_pos[self.lamp_id] = [0.42, -0.34, 0.76]
            self.model.light_dir[self.lamp_id] = [-0.40, 0.32, -0.85]
            self.model.light_diffuse[self.lamp_id] = [0.68, 0.84, 1.05]
            self.data.mocap_pos[1] = [
                -0.45 * float(ee[0]) - gx_q - 0.030,
                0.05 - 0.35 * float(ee[1] - 0.05),
                0.10 - 0.45 * float(ee[2] - 0.10) - gz_q,
            ]
            self.data.mocap_pos[2] = [-0.150 + 0.026 * math.cos(phase * 1.7 + 0.8), 0.158 + 0.020 * math.sin(phase * 1.5), 0.050 + 0.024 * math.cos(phase)]
            self.data.mocap_pos[3] = [0.148 + 0.022 * math.sin(phase * 1.8), -0.095 + 0.024 * math.cos(phase * 1.6 - 0.6), 0.145 + 0.022 * math.sin(phase)]
            self.model.cam_pos[self.top_cam_id] = self.base_top_pos + np.array([0.003 * math.sin(phase), -0.003 * math.cos(phase), 0.0])
            self.model.cam_pos[self.side_cam_id] = self.base_side_pos + np.array([0.0, 0.003 * math.cos(phase), 0.003 * math.sin(phase)])

        mujoco.mj_forward(self.model, self.data)
        self.rend.update_scene(self.data, camera="top")
        top_rgb = self.rend.render().copy()
        self.rend.update_scene(self.data, camera="side")
        side_rgb = self.rend.render().copy()

        if is_wild:
            # Smooth chromatic room-lighting & glare dome on camera sensors
            yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, HW), np.linspace(-1.0, 1.0, HW), indexing="ij")
            dome = np.exp(-((xx + 0.3 * math.sin(phase)) ** 2 + (yy - 0.2 * math.cos(phase)) ** 2) / (2.0 * 0.32 * 0.32))
            wb = np.array([0.76, 0.92, 1.24], dtype=np.float32).reshape(1, 1, 3)
            gl = (dome[:, :, None] * np.array([42.0, 58.0, 88.0], dtype=np.float32)).astype(np.float32)
            top_rgb = np.clip(top_rgb.astype(np.float32) * wb + gl, 0, 255).astype(np.uint8)
            side_rgb = np.clip(side_rgb.astype(np.float32) * wb + gl, 0, 255).astype(np.uint8)

        if mode == "robowild_top_blackout" and step_k >= 3:
            top_rgb = np.zeros_like(top_rgb)
        elif mode == "robowild_side_blackout" and step_k >= 3:
            side_rgb = np.zeros_like(side_rgb)
        elif mode == "robowild_dual_blackout" and step_k >= 2 and ((step_k % 5) in (2, 3)):
            top_rgb = np.zeros_like(top_rgb)
            side_rgb = np.zeros_like(side_rgb)
        return top_rgb, side_rgb


def _expert_3d_action(ee_xyz: np.ndarray, tgt_xyz: np.ndarray) -> np.ndarray:
    diff = tgt_xyz - ee_xyz
    dist = float(np.linalg.norm(diff))
    if dist < 1.0e-5:
        return np.zeros(3, dtype=np.float32)
    gain = min(1.0, dist / STEP_3D_M)
    return np.clip((diff / dist) * gain, -1.0, 1.0).astype(np.float32)


def _sample_3d_spawn(rng: np.random.Generator, idx: int) -> tuple[np.ndarray, np.ndarray]:
    # Stratified 3D quadrants + vertical heights so top-only policies cannot guess Z!
    z_bands = [0.038, 0.075, 0.125, 0.168]
    tz = float(z_bands[idx % 4] + rng.uniform(-0.010, 0.010))
    tx = float(rng.uniform(-0.105, 0.105))
    ty = float(rng.uniform(-0.025, 0.125))
    tgt = np.array([tx, ty, np.clip(tz, 0.032, 0.175)], dtype=np.float64)

    for _ in range(20):
        ee = np.array(
            [rng.uniform(-0.115, 0.115), rng.uniform(-0.035, 0.135), rng.uniform(0.032, 0.175)],
            dtype=np.float64,
        )
        if np.linalg.norm(ee - tgt) >= 0.085 and abs(float(ee[2] - tgt[2])) >= 0.045:
            return ee, tgt
    return np.array([-tx, 0.04, 0.175 - (tgt[2] - 0.032)], dtype=np.float64), tgt


def _pretrain_mj3d_view_stem(
    imgs_pre: torch.Tensor,
    sp_ch: int,
    device: torch.device,
    seed: int,
    *,
    local_contrast_norm: bool,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Unsupervised red-EE + green-target + arm-structure salience warm-start strictly on Clean Lab frames."""
    torch.manual_seed(seed)
    g = torch.Generator(device=device).manual_seed(seed + 17)
    backbone = _SpotlightConvTokenBackbone(
        in_channels=3, token_dim=96, local_contrast_norm=local_contrast_norm
    ).to(device)
    tok_filter = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, sp_ch)).to(device)
    sp_pool = SpatialSoftmaxPool2d(temperature=0.05).to(device)

    ys = torch.linspace(-1.0, 1.0, HW, device=device)
    yy, xx = torch.meshgrid(ys, ys, indexing="ij")
    grid64 = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)
    gx = grid64[:, 0].unsqueeze(0)
    gy = grid64[:, 1].unsqueeze(0)
    xx_i = xx.view(1, 1, HW, HW)
    yy_i = yy.view(1, 1, HW, HW)

    opt = torch.optim.AdamW([*backbone.parameters(), *tok_filter.parameters()], lr=4.5e-3, weight_decay=1.0e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=260)
    n_tot = imgs_pre.shape[0]
    bsz = 96
    for _ in range(260):
        ix = torch.randint(0, n_tot, (bsz,), generator=g, device=device)
        imgs = imgs_pre[ix]
        if local_contrast_norm:
            wb = 0.65 + 0.70 * torch.rand((bsz, 3, 1, 1), generator=g, device=device)
            cx = (torch.rand((bsz, 1, 1, 1), generator=g, device=device) * 1.6) - 0.8
            cy = (torch.rand((bsz, 1, 1, 1), generator=g, device=device) * 1.6) - 0.8
            dome = torch.exp(-((xx_i - cx) ** 2 + (yy_i - cy) ** 2) / (2.0 * 0.24 * 0.24))
            dcol = 0.45 * torch.rand((bsz, 3, 1, 1), generator=g, device=device)
            imgs_aug = torch.clamp(imgs * wb + dcol * dome, 0.0, 1.0)
        else:
            wb = 0.80 + 0.40 * torch.rand((bsz, 3, 1, 1), generator=g, device=device)
            imgs_aug = torch.clamp(imgs * wb, 0.0, 1.0)

        p64 = imgs.flatten(2).transpose(1, 2)
        pr, pg, pb = p64.unbind(dim=-1)
        lum = (pr + pg + pb) / 3.0
        modes = [
            F.relu(pr - 0.60 * pg - 0.60 * pb - 0.18) * 115.0,  # red end-effector sphere
            F.relu(pg - 0.60 * pr - 0.60 * pb - 0.18) * 115.0,  # green 3D target orb
            F.relu(pb - 0.55 * pr - 0.55 * pg - 0.14) * 105.0,  # blue pose-coupled 3D specular glare distractor
            F.relu(lum - 0.42) * (1.0 - (pr - pg).abs() * 3.0).clamp_min(0.0) * 90.0,  # bright gray 3D clutter_1 box
            F.relu(0.18 - lum) * (1.0 - (pr - pb).abs() * 3.0).clamp_min(0.0) * 85.0,  # dark 3D clutter_2 cylinder
            F.relu(pr - pg - 0.14) * (1.0 + gy) * 80.0,
            F.relu(pg - pr - 0.14) * (1.0 + gy) * 80.0,
            F.relu(lum - 0.28) * (1.0 - gx.abs()) * 65.0,
        ][:sp_ch]
        pts = torch.stack([F.softmax(m_i, dim=-1) @ grid64 for m_i in modes], dim=1)
        tgt_xy = torch.cat([pts[:, :, 0], pts[:, :, 1]], dim=-1)
        m_64 = torch.stack([F.softmax(m_i, dim=-1) for m_i in modes], dim=1).view(bsz, sp_ch, HW, HW)
        tgt_prob_32 = F.avg_pool2d(m_64, kernel_size=2, stride=2).flatten(2) * 4.0

        toks = backbone(imgs_aug)
        kp_logits = tok_filter(toks)
        log_q_32 = F.log_softmax(kp_logits.transpose(1, 2) / 0.08, dim=-1)
        loss_kl = -(tgt_prob_32.detach() * log_q_32).sum(dim=-1).mean()
        pooled, _ = sp_pool.forward_with_attention(kp_logits, grid_hw=backbone.grid_hw)
        loss = F.mse_loss(pooled[:, : 2 * sp_ch], tgt_xy.detach()) + 0.16 * loss_kl
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    return (
        {k: v.detach().clone() for k, v in backbone.state_dict().items()},
        {k: v.detach().clone() for k, v in tok_filter.state_dict().items()},
    )


def _measure_mj3d_nuisance_pct(
    method: str,
    policy: nn.Module,
    top_cl: torch.Tensor,
    side_cl: torch.Tensor,
    top_oc: torch.Tensor,
    side_oc: torch.Tensor,
) -> float:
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
                    policy.model.backbone(top_oc)["feature_map"].mean(dim=(-2, -1)),
                    policy.model.backbone(side_oc)["feature_map"].mean(dim=(-2, -1)),
                ],
                dim=-1,
            )
        elif method == "diffusion_official":
            assert hasattr(policy, "diffusion")
            enc = policy.diffusion.rgb_encoder
            if isinstance(enc, nn.ModuleList):
                f_c = torch.cat([enc[0](top_cl), enc[1](side_cl)], dim=-1)
                f_w = torch.cat([enc[0](top_oc), enc[1](side_oc)], dim=-1)
            else:
                f_c = torch.cat([enc(top_cl), enc(side_cl)], dim=-1)
                f_w = torch.cat([enc(top_oc), enc(side_oc)], dim=-1)
        else:
            assert isinstance(policy, JEPAGramRegPolicy)
            zt = torch.zeros((top_cl.shape[0], 1), device=top_cl.device, dtype=top_cl.dtype)
            bc = {"observation.images.top": top_cl, "observation.images.side": side_cl, "observation.state": zt}
            bw = {"observation.images.top": top_oc, "observation.images.side": side_oc, "observation.state": zt}
            if policy.belief_filter is not None:
                _, _, cl_c, cg_c = policy.encoder.encode_with_cameras(bc)
                _, _, cl_w, cg_w = policy.encoder.encode_with_cameras(bw)
                assert cl_c is not None and cg_c is not None and cl_w is not None and cg_w is not None
                uw = policy._active_world_basis_or_none(top_cl.device, top_cl.dtype)
                f_c, _, _ = policy.belief_filter.fuse_single_step(cl_c, cg_c, world_basis=uw)
                f_w, _, _ = policy.belief_filter.fuse_single_step(cl_w, cg_w, world_basis=uw)
            else:
                zc, _ = policy.encoder(bc)
                zw, _ = policy.encoder(bw)
                f_c = policy.project_to_world_subspace(zc)
                f_w = policy.project_to_world_subspace(zw)
        var_clean = (f_c - f_c.mean(dim=0, keepdim=True)).square().sum(dim=-1).mean()
        diff_sq = (f_w - f_c).square().sum(dim=-1).mean()
        return min(100.0, float((diff_sq / (var_clean + 1.0e-8)).item() * 100.0))


def _save_mj3d_v04_publication_chart(results: dict[str, Any], out_pngs: list[Path]) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.4), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    labels = [
        "Official ACT\n(ResNet18)",
        "Official Diffusion\n(DDPM UNet)",
        "JEPAGramReg\nv0.2 (Concat)",
        "JEPAGramReg\nv0.3 (Cam0 Belief)",
        "JEPAGramReg\nv0.4 (3D Stereo)",
    ]
    keys = METHODS_MJ_V04
    colors = ["#64748b", "#f59e0b", "#94a3b8", "#0284c7", "#059669"]
    x = np.arange(len(keys))
    w = 0.36

    # Panel A: Clean 3D Stereo vs Full 3D RoboWild Docking Success (%)
    ax = axes[0, 0]
    m_cl = [results["regimes"]["clean_3d_stereo"]["dock_3d_success_pct"][k]["mean"] for k in keys]
    s_cl = [results["regimes"]["clean_3d_stereo"]["dock_3d_success_pct"][k]["std"] for k in keys]
    m_rw = [results["regimes"]["robowild_3d_shift"]["dock_3d_success_pct"][k]["mean"] for k in keys]
    s_rw = [results["regimes"]["robowild_3d_shift"]["dock_3d_success_pct"][k]["std"] for k in keys]
    b1 = ax.bar(x - w / 2, m_cl, w, yerr=s_cl, capsize=3, color="#cbd5e1", edgecolor="#475569", label="Clean 3D Stereo (Top XY + Side YZ)")
    b2 = ax.bar(x + w / 2, m_rw, w, yerr=s_rw, capsize=3, color=colors, edgecolor="#0f172a", label="Full 3D RoboWild (180d Light + Glare + Clutter)")
    for bar, val, sd in zip(b1, m_cl, s_cl):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 1.6, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.6)
    for bar, val, sd in zip(b2, m_rw, s_rw):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 1.6, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("3D Spherical Docking Success (< 4.0 cm, %)", fontsize=9.2)
    ax.set_ylim(0, 128)
    ax.set_title("A. 3D MuJoCo 6-DoF Spatial Reach: Clean Stereo vs Full 3D RoboWild (n=5 seeds)", fontsize=10.4, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.1, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Overhead Blackout vs Side Blackout under 3D RoboWild
    ax = axes[0, 1]
    m_tb = [results["regimes"]["robowild_top_blackout"]["dock_3d_success_pct"][k]["mean"] for k in keys]
    s_tb = [results["regimes"]["robowild_top_blackout"]["dock_3d_success_pct"][k]["std"] for k in keys]
    m_sb = [results["regimes"]["robowild_side_blackout"]["dock_3d_success_pct"][k]["mean"] for k in keys]
    s_sb = [results["regimes"]["robowild_side_blackout"]["dock_3d_success_pct"][k]["std"] for k in keys]
    bt = ax.bar(x - w / 2, m_tb, w, yerr=s_tb, capsize=3, color=colors, edgecolor="#0f172a", label="Overhead Cam Blackout (t>=3)")
    bs = ax.bar(x + w / 2, m_sb, w, yerr=s_sb, capsize=3, color="#38bdf8", alpha=0.82, edgecolor="#0369a1", label="Side Cam Blackout (t>=3)")
    for bar, val, sd in zip(bt, m_tb, s_tb):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    for bar, val, sd in zip(bs, m_sb, s_sb):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("3D Spherical Docking Success (< 4.0 cm, %)", fontsize=9.2)
    ax.set_ylim(0, max(86.0, max(v + s for v, s in zip(m_tb + m_sb, s_tb + s_sb)) + 15.0))
    ax.set_title("B. 3D MuJoCo Single-Camera Hardware Blackouts + RoboWild (Theorem 16.4)", fontsize=10.4, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.1, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Simultaneous Dual-Camera Blackout + Terminal 3D Distance (cm)
    ax = axes[1, 0]
    m_db = [results["regimes"]["robowild_dual_blackout"]["dock_3d_success_pct"][k]["mean"] for k in keys]
    s_db = [results["regimes"]["robowild_dual_blackout"]["dock_3d_success_pct"][k]["std"] for k in keys]
    bd = ax.bar(x, m_db, 0.54, yerr=s_db, capsize=4, color=colors, edgecolor="#0f172a")
    for bar, val, sd in zip(bd, m_db, s_db):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 1.2, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("3D Spherical Docking Success (< 4.0 cm, %)", fontsize=9.2)
    ax.set_ylim(0, max(92.0, max(v + s for v, s in zip(m_db, s_db)) + 15.0))
    ax.set_title("C. 3D MuJoCo Simultaneous Dual-Camera Blackout Object Permanence", fontsize=10.4, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Mean Terminal 3D Distance Error (cm, Lower = Better) under Overhead Blackout + RoboWild
    ax = axes[1, 1]
    m_er = [results["regimes"]["robowild_top_blackout"]["terminal_3d_error_cm"][k]["mean"] for k in keys]
    s_er = [results["regimes"]["robowild_top_blackout"]["terminal_3d_error_cm"][k]["std"] for k in keys]
    be = ax.bar(x, m_er, 0.54, yerr=s_er, capsize=4, color=colors, edgecolor="#0f172a")
    for bar, val, sd in zip(be, m_er, s_er):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 0.3, f"{val:.2f} cm", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("Terminal 3D Euclidean Error (cm, Lower = Better)", fontsize=9.2)
    ax.set_ylim(0, max(16.0, max(m_er) + 4.0))
    ax.set_title("D. 3D MuJoCo Terminal 3D Position Error under Overhead Blackout", fontsize=10.4, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "3D MuJoCo 4.2.0 6-DoF Complementary Stereo Spatial Manipulation (Theorem 16, 5 Seeds: 11, 23, 37, 53, 71)",
        fontsize=12.2,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    for p_out in out_pngs:
        p_out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p_out, dpi=160)
    plt.close(fig)


def _save_mj3d_comparison_gif(
    gif_strips: dict[str, list[tuple[np.ndarray, np.ndarray, float]]],
    out_gifs: list[Path],
) -> None:
    cols = [
        ("diffusion_official", "Official Diffusion"),
        ("jepa_gramreg_v03_belief", "v0.3 (Cam0-Only Belief)"),
        ("jepa_gramreg_v04_stereo", "v0.4 (3D Stereo Belief)"),
    ]
    if not all(gif_strips.get(k) for k, _ in cols):
        return
    n_fr = min(len(gif_strips[k]) for k, _ in cols)
    scale = 2
    tile = HW * scale  # 128
    col_w = tile * 2 + 12
    W = 16 + len(cols) * col_w
    H = 54 + tile + 32
    frames: list[Image.Image] = []
    for f_i in range(n_fr):
        im = Image.new("RGB", (W, H), (15, 20, 27))
        dr = ImageDraw.Draw(im)
        tag = "TOP CAM BLACKED OUT (t>=3)" if f_i >= 3 else "Both 3D OpenGL Cameras Active"
        dr.text((12, 8), f"3D MuJoCo 4.2.0 6-DoF Spatial Reach (Z in [3..17 cm]) | Step {f_i:02d} | {tag}", fill=(241, 245, 249))
        for c_idx, (m_key, m_title) in enumerate(cols):
            top_rgb, side_rgb, err_cm = gif_strips[m_key][f_i]
            x0 = 12 + c_idx * col_w
            y0 = 46
            col_c = (52, 211, 153) if err_cm < 4.0 else ((56, 189, 248) if m_key == "jepa_gramreg_v04_stereo" else (203, 213, 225))
            dr.text((x0, 28), f"{m_title} | 3D err={err_cm:4.1f} cm", fill=col_c)
            t_pil = Image.fromarray(top_rgb).resize((tile, tile), Image.Resampling.NEAREST)
            s_pil = Image.fromarray(side_rgb).resize((tile, tile), Image.Resampling.NEAREST)
            im.paste(t_pil, (x0, y0))
            im.paste(s_pil, (x0 + tile + 4, y0))
            dr.text((x0 + 4, y0 + tile + 6), "Top (XY)", fill=(148, 163, 184))
            dr.text((x0 + tile + 8, y0 + tile + 6), "Side (YZ)", fill=(148, 163, 184))
        frames.append(im)

    for g_out in out_gifs:
        g_out.parent.mkdir(parents=True, exist_ok=True)
        frames[0].save(g_out, save_all=True, append_images=frames[1:], duration=150, loop=0)


def run_mujoco_3d_stereo_v04_benchmarks(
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
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(1,)),
    }
    out_ft = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(3,))}

    regimes = [
        "clean_3d_stereo",
        "robowild_3d_shift",
        "robowild_top_blackout",
        "robowild_side_blackout",
        "robowild_dual_blackout",
    ]
    succ_by_reg: dict[str, dict[str, list[float]]] = {r: {m: [] for m in METHODS_MJ_V04} for r in regimes}
    err_by_reg: dict[str, dict[str, list[float]]] = {r: {m: [] for m in METHODS_MJ_V04} for r in regimes}
    nuis_top_occ: dict[str, list[float]] = {m: [] for m in METHODS_MJ_V04}
    v03_ranks: list[str] = []
    v04_ranks: list[str] = []

    gif_strips: dict[str, list[tuple[np.ndarray, np.ndarray, float]]] = {
        "diffusion_official": [],
        "jepa_gramreg_v03_belief": [],
        "jepa_gramreg_v04_stereo": [],
    }

    arena = _MuJoCo3DStereo6DoFArena()
    try:
        for idx_s, seed in enumerate(seeds):
            t0_s = time.perf_counter()
            rng = np.random.default_rng(seed + 1600)

            # Collect 96 16-step Clean Lab 3D demonstrations (1,536 transitions) shared identically across ALL 5 policies!
            n_ep_demo = 96
            ep_len_demo = 16
            prev_top_l, prev_side_l, prev_act_l, prev_pad_l = [], [], [], []
            cur_top_l, cur_side_l, nxt_top_l, nxt_side_l, chunk_d_l = [], [], [], [], []

            for ep_d in range(n_ep_demo):
                ee0, tgt0 = _sample_3d_spawn(rng, ep_d)
                ph0 = float(rng.uniform(0.0, 12.0))
                arena.reset_state(ee0, tgt0)
                tops_ep, sides_ep, acts_exec_ep = [], [], []
                tremor = np.zeros(3, dtype=np.float32)
                for t_k in range(ep_len_demo + CHUNK_3D):
                    rt, rs = arena.render_dual(ph0 + t_k * 0.18, mode="clean_3d_stereo", step_k=t_k)
                    ak_clean = _expert_3d_action(arena.get_ee_xyz(), tgt0)
                    tremor = (0.45 * tremor + rng.normal(0.0, 0.13, size=3)).astype(np.float32)
                    ak_exec = np.clip(ak_clean + tremor, -1.0, 1.0).astype(np.float32)
                    tops_ep.append(rt)
                    sides_ep.append(rs)
                    acts_exec_ep.append(ak_exec)
                    arena.step_action_3d(ak_exec)

                for t_k in range(ep_len_demo):
                    p_ix = max(0, t_k - 1)
                    prev_top_l.append(tops_ep[p_ix])
                    prev_side_l.append(sides_ep[p_ix])
                    prev_act_l.append(np.zeros(3, dtype=np.float32) if t_k == 0 else acts_exec_ep[t_k - 1])
                    prev_pad_l.append(t_k == 0)
                    cur_top_l.append(tops_ep[t_k])
                    cur_side_l.append(sides_ep[t_k])
                    nxt_top_l.append(tops_ep[t_k + 1])
                    nxt_side_l.append(sides_ep[t_k + 1])
                    chunk_d_l.append(np.stack(acts_exec_ep[t_k : t_k + CHUNK_3D], axis=0))

            n_demo = len(cur_top_l)

            te_top_cl_l, te_side_cl_l, te_top_oc_l, te_side_oc_l = [], [], [], []
            eval_spawns: list[tuple[np.ndarray, np.ndarray, float]] = []
            for k_t in range(24):
                ek, tk = _sample_3d_spawn(rng, k_t)
                ph_t = float(rng.uniform(0.0, 10.0))
                eval_spawns.append((ek, tk, ph_t))
                arena.reset_state(ek, tk)
                rtc, rsc = arena.render_dual(ph_t, mode="clean_3d_stereo")
                rto, rso = arena.render_dual(ph_t + 2.1, mode="robowild_top_blackout", step_k=6)
                te_top_cl_l.append(rtc)
                te_side_cl_l.append(rsc)
                te_top_oc_l.append(rto)
                te_side_oc_l.append(rso)

            def _to_img(lst: list[np.ndarray]) -> torch.Tensor:
                arr = np.stack(lst, axis=0)
                return torch.from_numpy(arr).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0

            prev_top = _to_img(prev_top_l)
            prev_side = _to_img(prev_side_l)
            prev_act = torch.from_numpy(np.stack(prev_act_l, axis=0)).to(device=device, dtype=torch.float32)
            prev_pad = torch.tensor(prev_pad_l, device=device, dtype=torch.bool)
            cur_top = _to_img(cur_top_l)
            cur_side = _to_img(cur_side_l)
            nxt_top = _to_img(nxt_top_l)
            nxt_side = _to_img(nxt_side_l)
            exp_chunks = torch.from_numpy(np.stack(chunk_d_l, axis=0)).to(device=device, dtype=torch.float32)

            te_top_cl = _to_img(te_top_cl_l)
            te_side_cl = _to_img(te_side_cl_l)
            te_top_oc = _to_img(te_top_oc_l)
            te_side_oc = _to_img(te_side_oc_l)

            top_stem_v03, top_filt_v03 = _pretrain_mj3d_view_stem(
                cur_top[:1024], 8, device, seed + 11, local_contrast_norm=False
            )
            side_stem_v03, side_filt_v03 = _pretrain_mj3d_view_stem(
                cur_side[:1024], 8, device, seed + 29, local_contrast_norm=False
            )
            top_stem_v04, top_filt_v04 = _pretrain_mj3d_view_stem(
                cur_top[:1024], 8, device, seed + 11, local_contrast_norm=True
            )
            side_stem_v04, side_filt_v04 = _pretrain_mj3d_view_stem(
                cur_side[:1024], 8, device, seed + 29, local_contrast_norm=True
            )

            for m in METHODS_MJ_V04:
                g = torch.Generator(device=device).manual_seed(seed + 811)
                torch.manual_seed(seed + 977)
                n_steps = 520
                bsz_d = 128
                bsz_p = 128

                if m == "act_official":
                    policy: Any = _build_act_mj3d(in_ft, out_ft, device)
                    opt = torch.optim.AdamW(policy.parameters(), lr=3.0e-4, weight_decay=1.0e-4)
                elif m == "diffusion_official":
                    policy = _build_diffusion_mj3d(in_ft, out_ft, device)
                    opt = torch.optim.AdamW(policy.parameters(), lr=9.0e-4, weight_decay=1.0e-4)
                else:
                    is_v03 = m == "jepa_gramreg_v03_belief"
                    is_v04 = m == "jepa_gramreg_v04_stereo"
                    cfg_j: JEPAGramRegConfig = make_policy_config(  # type: ignore[assignment]
                        "jepa_gramreg",
                        input_features=in_ft,
                        output_features=out_ft,
                        vision_backbone="spotlight_conv",
                        spotlight_temperature=0.05,
                        local_contrast_norm=is_v04,
                        latent_dim=15 if is_v04 else 10,
                        hidden_dim=256,
                        spatial_channels=8,
                        attended_value_dim=0,
                        dropout=0.04,
                        chunk_size=CHUNK_3D,
                        n_action_steps=ACT_STEPS_3D,
                        gramreg_mode="contact_transitive",
                        min_contact_event_fraction=0.0,
                        chunk_head_type="flow_matching",
                        flow_num_steps=10,
                        flow_num_branches=4,
                        flow_inference_noise_scale=0.30,
                        use_belief_filter=(is_v03 or is_v04),
                        belief_include_velocity=False,
                        belief_anisotropic_precision=is_v04,
                        stereo_complementary_dims=5 if is_v04 else 0,
                        primary_clean_keypoint_filter=is_v04,
                        belief_camera_dropout_prob=0.32,
                        belief_loss_coeff=1.20,
                        fisher_wachter_safety=1.55,
                        impulse_cca_safety=1.45,
                        ctc_window_size=1024,
                        gramreg_warmup_steps=0,
                        subspace_lock_steps=108,
                        action_chunk_coeff=3.8,
                        jepa_pred_coeff=0.45,
                        idm_coeff=0.50,
                        gramreg_coeff=2.60,
                        use_contact_switch_mpc=False,
                        device=str(device),
                    )
                    policy = PolicyCls(cfg_j).to(device)
                    if is_v04:
                        assert policy.encoder.cam_conv_backbones is not None and policy.encoder.cam_token_filters is not None
                        policy.encoder.cam_conv_backbones[0].load_state_dict(top_stem_v04)
                        policy.encoder.cam_token_filters[0].load_state_dict(top_filt_v04)
                        policy.encoder.cam_conv_backbones[1].load_state_dict(side_stem_v04)
                        policy.encoder.cam_token_filters[1].load_state_dict(side_filt_v04)
                        for mod_f in [*policy.encoder.cam_conv_backbones, *policy.encoder.cam_token_filters]:
                            for p_f in mod_f.parameters():
                                p_f.requires_grad_(False)
                    elif is_v03:
                        assert policy.encoder.cam_conv_backbones is not None and policy.encoder.cam_token_filters is not None
                        policy.encoder.cam_conv_backbones[0].load_state_dict(top_stem_v03)
                        policy.encoder.cam_token_filters[0].load_state_dict(top_filt_v03)
                        policy.encoder.cam_conv_backbones[1].load_state_dict(side_stem_v03)
                        policy.encoder.cam_token_filters[1].load_state_dict(side_filt_v03)
                        for mod_f in [*policy.encoder.cam_conv_backbones, *policy.encoder.cam_token_filters]:
                            for p_f in mod_f.parameters():
                                p_f.requires_grad_(False)
                    else:
                        assert policy.encoder.conv_backbone is not None and policy.encoder.token_filter is not None
                        policy.encoder.conv_backbone.load_state_dict(top_stem_v03)
                        policy.encoder.token_filter.load_state_dict(top_filt_v03)
                        for p_f in [*policy.encoder.conv_backbone.parameters(), *policy.encoder.token_filter.parameters()]:
                            p_f.requires_grad_(False)
                    with torch.no_grad():
                        nn.init.orthogonal_(policy.encoder.projector.weight)
                        nn.init.zeros_(policy.encoder.projector.bias)
                    proj_params = list(policy.encoder.projector.parameters())
                    proj_ids = {id(p_i) for p_i in proj_params}
                    rest_params = [p_t for p_t in policy.parameters() if p_t.requires_grad and id(p_t) not in proj_ids]
                    opt = torch.optim.AdamW(
                        [{"params": proj_params, "lr": 2.0e-2}, {"params": rest_params, "lr": 3.6e-3}],
                        weight_decay=1.2e-3,
                    )

                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps)
                policy.train()
                zero_d = torch.zeros((bsz_d, 1), device=device, dtype=torch.float32)
                pad_d = torch.zeros((bsz_d, CHUNK_3D), device=device, dtype=torch.bool)

                for step_i in range(n_steps):
                    ix_d = torch.randint(0, n_demo, (bsz_d,), generator=g, device=device)
                    wb_d = 0.88 + 0.24 * torch.rand((bsz_d, 3, 1, 1), generator=g, device=device)
                    td = torch.clamp(cur_top[ix_d] * wb_d, 0.0, 1.0)
                    sd = torch.clamp(cur_side[ix_d] * wb_d, 0.0, 1.0)
                    ch_d = exp_chunks[ix_d]
                    opt.zero_grad()

                    if m == "act_official":
                        loss, _ = policy(
                            {
                                "observation.images.top": td,
                                "observation.images.side": sd,
                                "observation.state": zero_d,
                                "action": ch_d,
                                "action_is_pad": pad_d,
                                "pad.time.action": pad_d,
                            }
                        )
                    elif m == "diffusion_official":
                        loss, _ = policy(
                            {
                                "observation.images.top": td.unsqueeze(1),
                                "observation.images.side": sd.unsqueeze(1),
                                "observation.state": zero_d.unsqueeze(1),
                                "action": ch_d,
                                "action_is_pad": pad_d,
                                "pad.time.action": pad_d,
                            }
                        )
                    else:
                        td1 = torch.clamp(nxt_top[ix_d] * wb_d, 0.0, 1.0)
                        sd1 = torch.clamp(nxt_side[ix_d] * wb_d, 0.0, 1.0)
                        batch: dict[str, torch.Tensor] = {
                            "observation.images.top": td,
                            "observation.images.side": sd,
                            "observation.state": zero_d,
                            "next.observation.images.top": td1,
                            "next.observation.images.side": sd1,
                            "next.observation.state": zero_d,
                            "action": ch_d,
                            "pad.time.action": pad_d,
                        }
                        if m in ("jepa_gramreg_v03_belief", "jepa_gramreg_v04_stereo"):
                            tprev = torch.clamp(prev_top[ix_d] * wb_d, 0.0, 1.0)
                            sprev = torch.clamp(prev_side[ix_d] * wb_d, 0.0, 1.0)
                            batch["prev.observation.images.top"] = tprev
                            batch["prev.observation.images.side"] = sprev
                            batch["prev.observation.state"] = zero_d
                            batch["prev.action"] = prev_act[ix_d]
                            batch["prev_is_pad"] = prev_pad[ix_d]
                        loss, _ = policy(batch)

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), 2.0)
                    opt.step()
                    sched.step()

                policy.eval()
                if m == "jepa_gramreg_v03_belief":
                    v03_ranks.append(
                        f"{int(policy.active_ctrl_dim.item())}+{policy._last_ctc_rank}={int(policy.active_world_dim.item())}"
                    )
                elif m == "jepa_gramreg_v04_stereo":
                    d_cp, _ = policy._current_primary_dims()
                    d_st = policy._active_stereo_comp_rank()
                    v04_ranks.append(
                        f"({d_cp}top+{d_st}side)+{policy._last_ctc_rank}ctc={int(policy.active_world_dim.item())}"
                    )
                nuis_top_occ[m].append(
                    _measure_mj3d_nuisance_pct(m, policy, te_top_cl, te_side_cl, te_top_oc, te_side_oc)
                )

                zero_1 = torch.zeros((1, 1), device=device, dtype=torch.float32)
                dummy_cam = torch.zeros((1, 3, HW, HW), device=device, dtype=torch.float32)
                for reg_name in regimes:
                    hits = 0
                    term_errs_cm: list[float] = []
                    for ep_i, (ek, tk, ph_e) in enumerate(eval_spawns):
                        arena.reset_state(ek, tk)
                        policy.reset()
                        rec_gif = idx_s == 0 and save_assets and reg_name == "robowild_top_blackout" and ep_i == 0 and m in gif_strips
                        for step_k in range(24):
                            q_obj = getattr(policy, "_action_queue", None) or getattr(policy, "_queues", {}).get("action", None)
                            has_queued = (
                                q_obj is not None
                                and len(q_obj) > 0
                                and m not in ("jepa_gramreg_v03_belief", "jepa_gramreg_v04_stereo")
                            )
                            if has_queued and not rec_gif:
                                t_in = dummy_cam
                                s_in = dummy_cam
                            else:
                                rt, rs = arena.render_dual(ph_e + step_k * 0.21, mode=reg_name, step_k=step_k)
                                if rec_gif:
                                    cur_err_cm = float(np.linalg.norm(arena.get_ee_xyz() - tk) * 100.0)
                                    gif_strips[m].append((rt, rs, cur_err_cm))
                                t_in = torch.from_numpy(rt).to(device=device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
                                s_in = torch.from_numpy(rs).to(device=device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
                            obs_d = {
                                "observation.images.top": t_in,
                                "observation.images.side": s_in,
                                "observation.state": zero_1,
                            }
                            with torch.no_grad():
                                act_t = policy.select_action(obs_d)
                            arena.step_action_3d(act_t[0].detach().cpu().numpy())

                        final_d = float(np.linalg.norm(arena.get_ee_xyz() - tk))
                        if final_d < DOCK_3D_THRESH_M:
                            hits += 1
                        term_errs_cm.append(final_d * 100.0)

                    succ_by_reg[reg_name][m].append(round(100.0 * hits / float(len(eval_spawns)), 2))
                    err_by_reg[reg_name][m].append(round(float(np.mean(term_errs_cm)), 2))

            dt_s = time.perf_counter() - t0_s
            print(
                f"[3D MuJoCo Stereo v0.4 seed={seed} ({dt_s:.1f}s)] 3D Docking <{DOCK_3D_THRESH_M*100:.1f}cm % (Terminal Error cm):\n"
                + "\n".join(
                    f"  {m:24s}: Clean={succ_by_reg['clean_3d_stereo'][m][-1]:5.1f}% ({err_by_reg['clean_3d_stereo'][m][-1]:.2f}cm) | "
                    f"RoboWild={succ_by_reg['robowild_3d_shift'][m][-1]:5.1f}% | "
                    f"TopBO={succ_by_reg['robowild_top_blackout'][m][-1]:5.1f}% ({err_by_reg['robowild_top_blackout'][m][-1]:.2f}cm) | "
                    f"SideBO={succ_by_reg['robowild_side_blackout'][m][-1]:5.1f}% | "
                    f"DualBO={succ_by_reg['robowild_dual_blackout'][m][-1]:5.1f}% | "
                    f"nuis={nuis_top_occ[m][-1]:4.1f}%"
                    for m in METHODS_MJ_V04
                )
                + f"\n  ranks -> v0.3={v03_ranks[-1] if v03_ranks else 'n/a'} | v0.4={v04_ranks[-1] if v04_ranks else 'n/a'}",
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
        "arena": "3D MuJoCo 4.2.0 6-DoF Articulated Arm Complementary Stereo Spatial Reach (Top XY + Side YZ)",
        "version": "v0.4.0_complementary_3d_stereo",
        "theorem": "Theorem 16 (Complementary 3D Stereo Observability & Anisotropic Precision-Gated Multi-View Fusion)",
        "dock_3d_threshold_cm": round(DOCK_3D_THRESH_M * 100.0, 2),
        "episodes_per_regime_per_seed": 24,
        "seeds": seeds,
        "v03_discovered_world_ranks": v03_ranks,
        "v04_discovered_stereo_ranks": v04_ranks,
        "regimes": {
            r: {
                "dock_3d_success_pct": _agg(succ_by_reg[r]),
                "terminal_3d_error_cm": _agg(err_by_reg[r]),
            }
            for r in regimes
        },
        "top_blackout_latent_nuisance_pct": _agg(nuis_top_occ),
    }

    if save_assets:
        for out_j in [
            PLUGIN_ROOT / "results" / "lerobot_v04_mujoco_3d_stereo_results.json",
            ROOT / "jepa-gramreg" / "results" / "v14_mujoco_3d_stereo_results.json",
        ]:
            out_j.parent.mkdir(parents=True, exist_ok=True)
            out_j.write_text(json.dumps(results, indent=2), encoding="utf-8")

        _save_mj3d_v04_publication_chart(
            results,
            [
                PLUGIN_ROOT / "docs" / "assets" / "lerobot_v04_mujoco_3d_stereo.png",
                ROOT / "jepa-gramreg" / "docs" / "assets" / "card19_v14_mujoco_3d_stereo.png",
            ],
        )
        _save_mj3d_comparison_gif(
            gif_strips,
            [
                PLUGIN_ROOT / "docs" / "assets" / "mujoco_v04_3d_stereo_blackout_comparison.gif",
                ROOT / "jepa-gramreg" / "docs" / "assets" / "card19_mujoco_v04_3d_stereo_blackout.gif",
            ],
        )

    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-save-assets", action="store_true")
    args = parser.parse_args()

    res = run_mujoco_3d_stereo_v04_benchmarks(
        torch.device(args.device),
        list(args.seeds),
        save_assets=not args.no_save_assets,
    )
    print(json.dumps(res["regimes"]["clean_3d_stereo"]["dock_3d_success_pct"], indent=2))
    print(json.dumps(res["regimes"]["robowild_top_blackout"]["dock_3d_success_pct"], indent=2))


if __name__ == "__main__":
    main()
