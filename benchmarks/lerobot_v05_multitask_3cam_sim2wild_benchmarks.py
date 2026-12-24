"""5-Seed RTX 3090 3-Camera (`Head + Left Wrist + Right Wrist`) Multi-Task Continuous `Sim-to-Wild` Benchmark (`v0.5.0`, Theorem 17).

Directly tests the 3-camera, single-policy 3-task sequential manipulation setting of `INTACT-zero`
(`Head + Left Wrist + Right Wrist` pure RGB visuomotor control trained 100% on a Clean White Digital-Twin Table,
executing 3 distinct 3D manipulation tasks back-to-back in a single uncut continuous episode):
  - **Task 0 (`Block Pick-and-Place`):** 3D reach & grasp onto the Emerald Block `(x_0, y_0, z_0)`.
  - **Task 1 (`Upright Marker/Peg Slot Insertion`):** Vertical 3D descent into the elevated Gold Marker Holder `(x_1, y_1, z_1)`.
  - **Task 2 (`Target Block Arrangement`):** 3D lateral placement onto the Cyan Arrangement Slot `(x_2, y_2, z_2)`.
  (All 3 objects + pose-coupled specular table glare + wrist-backdrop wall sweep + moving clutter coexist simultaneously!)

Compares 5 methods head-to-head across 5 seeds (`11, 23, 37, 53, 71`):
  1. `act_cotrained`: 1 Unified Co-Trained Official `LeRobot` `ACTPolicy` (`ResNet18` + 3D task one-hot),
  2. `diffusion_cotrained`: 1 Unified Co-Trained Official `LeRobot` `DiffusionPolicy` (`clip_sample=False` + 3D task one-hot),
  3. `sadl_cotrained`: 1 Unified Co-Trained `SADL` (`arXiv:2611.21596`) + `INTACT`-style `FlowMatching` chunk policy
     (identical `LocalRetinaContrastNorm` 3-camera stems, flow head, and task conditioning, without Gramian nullspace/holonomy quenching),
  4. `jepa_gramreg_v04_singletask_3x`: 3 Separate Single-Task `JEPAGramRegPolicy v0.4.0` models (`3x` parameter count,
     `1x` per-task transition pool, testing single-task vs multi-task shared-actuator co-training!),
  5. `jepa_gramreg_v05_cotrained`: 1 Unified Co-Trained `JEPAGramRegPolicy v0.5.0` (`1x` parameter count, `MultiTaskSharedActuatorGramReg`
     pooling `3x` shared-actuator transitions + undiluted per-task `O_H^(m)` object union + `set_task_index(0 -> 1 -> 2)` continuous belief).

Evaluates closed-loop 3D `(X, Y, Z)` MuJoCo 4.2.0 execution across 5 regimes:
  1. `clean_white_digital_twin`: Matched white table + clean digital-twin lighting (reproducing `INTACT-zero`'s clean-table demo),
  2. `table_and_backdrop_color_swap`: White digital-twin table swapped to dark wood/charcoal desk + shifted wrist-camera wall backdrop,
  3. `full_sim_to_wild`: Table/backdrop swap + 180-deg flipped 3D spotlight + inverted pose-coupled table glare + shifted moving clutter,
  4. `head_cam_blackout_sim2wild`: `Full Sim-to-Wild` + `Head` camera self-occlusion blackout (`step >= 2`), relying on live Dual-Wrist + `U_world` belief,
  5. `uncut_3task_chain_sim2wild`: **All 3 tasks completed sequentially in ONE continuous uncut episode** under `Full Sim-to-Wild`.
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
from lerobot.policies.factory import get_policy_class, make_policy_config
from lerobot.utils.import_utils import register_third_party_plugins

from jepa_gramreg.integrations import SpatialSoftmaxPool2d
from lerobot_policy_jepa_gramreg import JEPAGramRegConfig, JEPAGramRegPolicy
from lerobot_policy_jepa_gramreg.modeling_jepa_gramreg import _SpotlightConvTokenBackbone
from lerobot_v02_act_diffusion_mujoco_benchmarks import DEFAULT_SEEDS, HW
from lerobot_v04_mujoco_3d_stereo_benchmarks import (
    ACT_STEPS_3D,
    CHUNK_3D,
    DOCK_3D_THRESH_M,
    STEP_3D_M,
    _build_act_mj3d,
    _build_diffusion_mj3d,
    _expert_3d_action,
)
from lerobot_v05_sim2real_so101_benchmarks import SADLActionChunkPolicy

METHODS_3CAM_MT_V05 = [
    "act_cotrained",
    "diffusion_cotrained",
    "sadl_cotrained",
    "jepa_gramreg_v04_singletask_3x",
    "jepa_gramreg_v05_cotrained",
]

MJ_3CAM_3TASK_SIM2WILD_XML = """
<mujoco model="piper_style_3cam_3task_sim2wild">
  <compiler angle="radian"/>
  <option timestep="0.005" integrator="implicitfast" cone="pyramidal"/>
  <visual>
    <global offwidth="128" offheight="128"/>
    <quality shadowsize="64"/>
    <headlight ambient="0.32 0.32 0.34" diffuse="0.22 0.22 0.22" specular="0.08 0.08 0.08"/>
  </visual>
  <asset>
    <material name="sim_white_table" rgba="0.82 0.83 0.85 1" specular="0.35" shininess="0.20"/>
    <material name="sim_gray_wall" rgba="0.74 0.75 0.78 1" specular="0.05" shininess="0.05"/>
    <material name="mat_ee" rgba="0.96 0.08 0.07 1" emission="0.48" specular="0.25"/>
    <material name="mat_task0_block" rgba="0.05 0.94 0.12 1" emission="0.45" specular="0.25"/>
    <material name="mat_task1_holder" rgba="0.96 0.88 0.04 1" emission="0.45" specular="0.25"/>
    <material name="mat_task2_slot" rgba="0.04 0.88 0.96 1" emission="0.45" specular="0.25"/>
    <material name="mat_glare" rgba="0.15 0.18 0.96 0.88" emission="0.52"/>
    <material name="mat_clutter" rgba="0.92 0.06 0.90 0.88" emission="0.42"/>
  </asset>
  <default>
    <joint damping="2.2" armature="0.02"/>
    <geom condim="3" contype="0" conaffinity="0"/>
  </default>
  <worldbody>
    <light name="lamp_main" directional="false" castshadow="false" pos="-0.40 0.38 0.85" dir="0.38 -0.35 -0.85"
           diffuse="0.82 0.80 0.76" specular="0.65 0.65 0.72" cutoff="80"/>
    <!-- 3-Camera RGB Setup: Head (XY overhead) + Left Wrist (YZ oblique) + Right Wrist (XZ/XYZ oblique) -->
    <camera name="head" pos="0.0 0.05 0.50" xyaxes="1 0 0 0 1 0" fovy="43"/>
    <camera name="left_wrist" pos="-0.44 0.05 0.105" xyaxes="0 -1 0 0 0 1" fovy="41"/>
    <camera name="right_wrist" pos="0.44 0.05 0.105" xyaxes="0 1 0 0 0 1" fovy="41"/>

    <geom name="table" type="box" pos="0 0 -0.02" size="0.80 0.80 0.02" material="sim_white_table"/>
    <geom name="wall_left" type="box" pos="-0.62 0.05 0.18" size="0.02 0.70 0.28" material="sim_gray_wall"/>
    <geom name="wall_right" type="box" pos="0.62 0.05 0.18" size="0.02 0.70 0.28" material="sim_gray_wall"/>

    <!-- 3 Simultaneous Task Objects (Task 0: Emerald Block, Task 1: Gold Upright Holder, Task 2: Cyan Slot) -->
    <body name="task0_obj" mocap="true" pos="-0.08 0.08 0.05">
      <geom name="g_t0" type="box" size="0.019 0.019 0.019" material="mat_task0_block"/>
    </body>
    <body name="task1_obj" mocap="true" pos="0.02 0.10 0.13">
      <geom name="g_t1" type="cylinder" size="0.018 0.021" material="mat_task1_holder"/>
    </body>
    <body name="task2_obj" mocap="true" pos="0.09 0.03 0.06">
      <geom name="g_t2" type="sphere" size="0.020" material="mat_task2_slot"/>
    </body>

    <!-- Pose-coupled 3D specular glare / wrist-backdrop ego-sweep distractor (Theorem 17.3 & 17.4a) -->
    <body name="pose_glare" mocap="true" pos="-0.06 0.06 0.08">
      <geom name="glare_orb" type="sphere" size="0.025" material="mat_glare"/>
    </body>

    <!-- Uncontrolled moving room clutter -->
    <body name="room_clutter" mocap="true" pos="0.14 -0.09 0.14">
      <geom name="clutter_box" type="box" size="0.026 0.022 0.022" material="mat_clutter"/>
    </body>

    <body name="arm_base" pos="0.0 -0.34 0.00">
      <geom type="cylinder" size="0.030 0.018" rgba="0.24 0.25 0.28 1"/>
      <body name="link1_waist" pos="0 0 0.022">
        <joint name="j1_waist_yaw" type="hinge" axis="0 0 1" range="-2.8 2.8"/>
        <geom type="cylinder" size="0.022 0.015" rgba="0.26 0.27 0.30 1"/>
        <body name="link2_shoulder" pos="0 0 0.022">
          <joint name="j2_shoulder_pitch" type="hinge" axis="1 0 0" range="-1.9 1.9"/>
          <geom type="capsule" fromto="0 0 0 0 0.27 0.15" size="0.010" rgba="0.28 0.29 0.32 1"/>
          <body name="link3_elbow" pos="0 0.27 0.15">
            <joint name="j3_elbow_pitch" type="hinge" axis="1 0 0" range="-2.5 2.5"/>
            <geom type="capsule" fromto="0 0 0 0 0.27 -0.08" size="0.0085" rgba="0.27 0.28 0.31 1"/>
            <body name="link4_wrist_p" pos="0 0.27 -0.08">
              <joint name="j4_wrist_pitch" type="hinge" axis="1 0 0" range="-2.2 2.2"/>
              <geom type="sphere" size="0.009" rgba="0.26 0.27 0.30 1"/>
              <body name="link5_wrist_r" pos="0 0 0">
                <joint name="j5_wrist_roll" type="hinge" axis="0 1 0" range="-2.4 2.4"/>
                <geom type="sphere" size="0.008" rgba="0.26 0.27 0.30 1"/>
                <body name="link6_ee" pos="0 0 0">
                  <joint name="j6_wrist_yaw" type="hinge" axis="0 0 1" range="-2.8 2.8"/>
                  <geom name="ee_sphere" type="sphere" pos="0 0 -0.042" size="0.022" material="mat_ee"/>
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


class _MuJoCo3Cam3TaskArena:
    """3-Camera (`head`, `left_wrist`, `right_wrist`) 3-Task Continuous `Sim-to-Wild` Arena."""

    def __init__(self) -> None:
        self.model = mujoco.MjModel.from_xml_string(MJ_3CAM_3TASK_SIM2WILD_XML)
        self.data = mujoco.MjData(self.model)
        self.rend = mujoco.Renderer(self.model, HW, HW)
        self.site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_tip")
        self.lamp_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_LIGHT, "lamp_main")
        self.table_mat_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, "sim_white_table")
        self.wall_mat_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, "sim_gray_wall")
        self.cam_ids = {
            c: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, c)
            for c in ("head", "left_wrist", "right_wrist")
        }
        self.base_cam_pos = {c: self.model.cam_pos[cid].copy() for c, cid in self.cam_ids.items()}
        self._yy, self._xx = np.meshgrid(np.linspace(-1.0, 1.0, HW), np.linspace(-1.0, 1.0, HW), indexing="ij")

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

    def reset_multi_task(self, ee_xyz: np.ndarray, targets_3x3: np.ndarray) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:6] = [0.0, 0.35, -0.95, 0.55, 0.0, 0.0]
        q_init = self.solve_ik_3d(ee_xyz, iters=24)
        self.data.qpos[:6] = q_init
        self.data.ctrl[:6] = q_init
        for m_i in range(3):
            self.data.mocap_pos[m_i] = targets_3x3[m_i].astype(np.float64)
        mujoco.mj_forward(self.model, self.data)

    def get_ee_xyz(self) -> np.ndarray:
        return self.data.site_xpos[self.site_id].copy()

    def get_task_target_xyz(self, task_id: int) -> np.ndarray:
        return self.data.mocap_pos[int(task_id)].copy()

    def step_action_3d(self, act_3d: np.ndarray) -> np.ndarray:
        a = np.clip(np.asarray(act_3d, dtype=np.float64), -1.0, 1.0)
        cur_xyz = self.get_ee_xyz()
        des_xyz = np.clip(cur_xyz + STEP_3D_M * a, [-0.13, -0.05, 0.028], [0.13, 0.15, 0.180])
        q_cmd = self.solve_ik_3d(des_xyz, iters=10)
        self.data.ctrl[:6] = q_cmd
        for _ in range(16):
            mujoco.mj_step(self.model, self.data)
        return self.get_ee_xyz()

    def render_three_cams(
        self,
        phase: float,
        *,
        mode: str,
        step_k: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ee = self.get_ee_xyz()
        gx_q = 7.2 * (float(ee[0]) ** 2 - 0.005)
        gz_q = 7.2 * (float(ee[2] - 0.10) ** 2 - 0.003)

        is_clean = mode == "clean_white_digital_twin"
        is_color_swap = mode in ("table_and_backdrop_color_swap", "full_sim_to_wild", "head_cam_blackout_sim2wild")
        is_full_wild = mode in ("full_sim_to_wild", "head_cam_blackout_sim2wild")

        if not is_color_swap:
            # Clean Digital-Twin White Table & Gray Wall (matching INTACT-zero lab tabletop!)
            self.model.mat_rgba[self.table_mat_id] = [0.82, 0.83, 0.85, 1.0]
            self.model.mat_rgba[self.wall_mat_id] = [0.74, 0.75, 0.78, 1.0]
        else:
            # @HarryDu578130 Test: Swap white table to Dark Charcoal-Wood desk + Warm Slate room wall!
            self.model.mat_rgba[self.table_mat_id] = [0.20, 0.16, 0.14, 1.0]
            self.model.mat_rgba[self.wall_mat_id] = [0.24, 0.28, 0.36, 1.0]

        if is_clean:
            self.model.light_pos[self.lamp_id] = [-0.40, 0.38, 0.85]
            self.model.light_dir[self.lamp_id] = [0.38, -0.35, -0.85]
            self.model.light_diffuse[self.lamp_id] = [0.82, 0.80, 0.76]
            self.data.mocap_pos[3] = [
                0.45 * float(ee[0]) + gx_q + 0.028,
                0.05 + 0.35 * float(ee[1] - 0.05),
                0.10 + 0.45 * float(ee[2] - 0.10) + gz_q,
            ]
            self.data.mocap_pos[4] = [
                0.145 + 0.020 * math.cos(phase * 1.2),
                -0.095 + 0.020 * math.sin(phase * 1.0),
                0.145 + 0.018 * math.cos(phase),
            ]
            for c, cid in self.cam_ids.items():
                self.model.cam_pos[cid] = self.base_cam_pos[c]
        else:
            # Invert pose-coupled glare / wrist-backdrop sweep & shift room clutter!
            self.data.mocap_pos[3] = [
                -0.45 * float(ee[0]) - gx_q - 0.028,
                0.05 - 0.35 * float(ee[1] - 0.05),
                0.10 - 0.45 * float(ee[2] - 0.10) - gz_q,
            ]
            self.data.mocap_pos[4] = [
                -0.140 + 0.025 * math.sin(phase * 1.7 + 0.6),
                0.145 + 0.022 * math.cos(phase * 1.5),
                0.055 + 0.022 * math.sin(phase),
            ]
            if is_full_wild:
                self.model.light_pos[self.lamp_id] = [0.42, -0.34, 0.76]
                self.model.light_dir[self.lamp_id] = [-0.40, 0.32, -0.85]
                self.model.light_diffuse[self.lamp_id] = [0.68, 0.84, 1.04]
                for c, cid in self.cam_ids.items():
                    self.model.cam_pos[cid] = self.base_cam_pos[c] + np.array(
                        [0.003 * math.sin(phase), -0.003 * math.cos(phase), 0.0]
                    )

        mujoco.mj_forward(self.model, self.data)
        self.rend.update_scene(self.data, camera="head")
        head_rgb = self.rend.render().copy()
        self.rend.update_scene(self.data, camera="left_wrist")
        lw_rgb = self.rend.render().copy()
        self.rend.update_scene(self.data, camera="right_wrist")
        rw_rgb = self.rend.render().copy()

        if is_full_wild:
            dome = np.exp(
                -((self._xx + 0.28 * math.sin(phase)) ** 2 + (self._yy - 0.22 * math.cos(phase)) ** 2)
                / (2.0 * 0.34 * 0.34)
            )
            wb = np.array([0.78, 0.93, 1.20], dtype=np.float32).reshape(1, 1, 3)
            gl = (dome[:, :, None] * np.array([34.0, 48.0, 74.0], dtype=np.float32)).astype(np.float32)
            head_rgb = np.clip(head_rgb.astype(np.float32) * wb + gl, 0, 255).astype(np.uint8)
            lw_rgb = np.clip(lw_rgb.astype(np.float32) * wb + gl, 0, 255).astype(np.uint8)
            rw_rgb = np.clip(rw_rgb.astype(np.float32) * wb + gl, 0, 255).astype(np.uint8)

        if mode == "head_cam_blackout_sim2wild" and step_k >= 3:
            head_rgb = np.zeros_like(head_rgb)

        return head_rgb, lw_rgb, rw_rgb


def _sample_3task_layout(rng: np.random.Generator, idx: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample well-separated 3D positions for EE + Task 0 (Block), Task 1 (Upright Holder Z), Task 2 (Slot)."""
    z_bands = [0.038, 0.080, 0.128, 0.168]
    pts: list[np.ndarray] = []
    for m_i in range(3):
        zm = float(z_bands[(idx + m_i) % 4] + rng.uniform(-0.009, 0.009))
        for _ in range(30):
            cand = np.array(
                [rng.uniform(-0.105, 0.105), rng.uniform(-0.025, 0.125), np.clip(zm, 0.034, 0.174)],
                dtype=np.float64,
            )
            if all(np.linalg.norm(cand - prev) >= 0.072 for prev in pts):
                pts.append(cand)
                break
        else:
            fallback = [
                np.array([-0.085, 0.02, 0.045]),
                np.array([0.015, 0.11, 0.145]),
                np.array([0.090, 0.01, 0.085]),
            ][m_i]
            pts.append(fallback)
    targets = np.stack(pts, axis=0)
    for _ in range(25):
        ee = np.array(
            [rng.uniform(-0.110, 0.110), rng.uniform(-0.030, 0.130), rng.uniform(0.035, 0.172)],
            dtype=np.float64,
        )
        if all(np.linalg.norm(ee - targets[m]) >= 0.065 for m in range(3)):
            return ee, targets
    return np.array([0.0, -0.02, 0.165], dtype=np.float64), targets


def _pretrain_3cam_multitask_stem(
    imgs_pre: torch.Tensor,
    sp_ch: int,
    device: torch.device,
    seed: int,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Unsupervised 6-mode orthogonal opponent-color salience warm-start strictly on Clean White-Table frames (~1.0s).

    Modes: [Red EE, Emerald Task-0, Gold Task-1, Cyan Task-2, Blue Pose-Glare, Magenta Clutter] + 2 spatial Context modes.
    Shared identically across `sadl_cotrained`, `jepa_gramreg_v04_singletask_3x`, and `jepa_gramreg_v05_cotrained`!
    """
    torch.manual_seed(seed)
    g = torch.Generator(device=device).manual_seed(seed + 29)
    backbone = _SpotlightConvTokenBackbone(in_channels=3, token_dim=96, local_contrast_norm=True).to(device)
    tok_filter = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, sp_ch)).to(device)
    sp_pool = SpatialSoftmaxPool2d(temperature=0.05).to(device)

    ys = torch.linspace(-1.0, 1.0, HW, device=device)
    yy, xx = torch.meshgrid(ys, ys, indexing="ij")
    grid64 = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)
    xx_i = xx.view(1, 1, HW, HW)
    yy_i = yy.view(1, 1, HW, HW)

    opt = torch.optim.AdamW([*backbone.parameters(), *tok_filter.parameters()], lr=4.5e-3, weight_decay=1.0e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=280)
    n_tot = imgs_pre.shape[0]
    bsz = 96
    for _ in range(280):
        ix = torch.randint(0, n_tot, (bsz,), generator=g, device=device)
        imgs = imgs_pre[ix]

        # Generic smooth exposure/white-balance & radial dome randomization (zero access to wild table or action labels!)
        wb = 0.55 + 0.80 * torch.rand((bsz, 3, 1, 1), generator=g, device=device)
        # Random uniform exposure scale including darker ambient illumination so LocalRetinaContrastNorm stays contrast-sharp
        exp_scale = 0.35 + 0.85 * torch.rand((bsz, 1, 1, 1), generator=g, device=device)
        cx = (torch.rand((bsz, 1, 1, 1), generator=g, device=device) * 1.6) - 0.8
        cy = (torch.rand((bsz, 1, 1, 1), generator=g, device=device) * 1.6) - 0.8
        dome = torch.exp(-((xx_i - cx) ** 2 + (yy_i - cy) ** 2) / (2.0 * 0.25 * 0.25))
        dcol = 0.38 * torch.rand((bsz, 3, 1, 1), generator=g, device=device)
        imgs_aug = torch.clamp(imgs * wb * exp_scale + dcol * dome, 0.0, 1.0)

        p64 = imgs.flatten(2).transpose(1, 2)
        pr, pg, pb = p64.unbind(dim=-1)
        modes = [
            F.relu(pr - 0.95 * pg - 0.95 * pb - 0.22) * 120.0,              # Red End-Effector (0 cross-talk!)
            F.relu(pg - 0.95 * pr - 0.95 * pb - 0.22) * 120.0,              # Emerald Task-0 Block (0 cross-talk!)
            F.relu(torch.minimum(pr, pg) - 1.10 * pb - 0.28) * 120.0,       # Gold Task-1 Upright Holder (0 cross-talk!)
            F.relu(torch.minimum(pg, pb) - 1.10 * pr - 0.28) * 120.0,       # Cyan Task-2 Slot (0 cross-talk!)
            F.relu(pb - 0.95 * pr - 0.95 * pg - 0.22) * 110.0,              # Blue Pose-Coupled Table Glare
            F.relu(torch.minimum(pr, pb) - 1.10 * pg - 0.28) * 110.0,       # Magenta Room Clutter
            F.relu(pr - 0.80 * pg - 0.80 * pb - 0.16) * 95.0,
            F.relu(pg - 0.80 * pr - 0.80 * pb - 0.16) * 95.0,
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


def _save_3cam_multitask_publication_chart(results: dict[str, Any], out_pngs: list[Path]) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.6), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    labels = [
        "Official ACT\n(1-Policy 3-Task)",
        "Official Diffusion\n(1-Policy 3-Task)",
        "SADL-JEPA\n(1-Policy Action-Blind)",
        "JEPAGramReg v0.4\n(3x Separate Models)",
        "JEPAGramReg v0.5\n(1-Policy Co-Trained)",
    ]
    keys = METHODS_3CAM_MT_V05
    colors = ["#64748b", "#f59e0b", "#ef4444", "#0284c7", "#059669"]
    x = np.arange(len(keys))
    w = 0.36

    # Panel A: Clean White Digital Twin vs Table/Backdrop Color Swap (@HarryDu578130 Test!)
    ax = axes[0, 0]
    m_cl = [results["regimes"]["clean_white_digital_twin"]["per_task_dock_success_pct"][k]["mean"] for k in keys]
    s_cl = [results["regimes"]["clean_white_digital_twin"]["per_task_dock_success_pct"][k]["std"] for k in keys]
    m_sw = [results["regimes"]["table_and_backdrop_color_swap"]["per_task_dock_success_pct"][k]["mean"] for k in keys]
    s_sw = [results["regimes"]["table_and_backdrop_color_swap"]["per_task_dock_success_pct"][k]["std"] for k in keys]
    b1 = ax.bar(x - w / 2, m_cl, w, yerr=s_cl, capsize=3, color="#cbd5e1", edgecolor="#475569", label="Clean Digital Twin (White Table)")
    b2 = ax.bar(x + w / 2, m_sw, w, yerr=s_sw, capsize=3, color=colors, edgecolor="#0f172a", label="Table & Wall Color Swap (Dark Wood)")
    for bar, val, sd in zip(b1, m_cl, s_cl):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5)
    for bar, val, sd in zip(b2, m_sw, s_sw):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.7, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.1)
    ax.set_ylabel("3-Task Mean 3D Success (< 4.0 cm, %)", fontsize=9.2)
    ax.set_ylim(0, 124)
    ax.set_title("A. Clean Digital Twin vs Table/Wall Color Swap (Theorem 17.3)", fontsize=10.4, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.0, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Full Sim-to-Wild vs Head-Camera Self-Occlusion Blackout (Live Dual-Wrist Belief!)
    ax = axes[0, 1]
    m_fw = [results["regimes"]["full_sim_to_wild"]["per_task_dock_success_pct"][k]["mean"] for k in keys]
    s_fw = [results["regimes"]["full_sim_to_wild"]["per_task_dock_success_pct"][k]["std"] for k in keys]
    m_hb = [results["regimes"]["head_cam_blackout_sim2wild"]["per_task_dock_success_pct"][k]["mean"] for k in keys]
    s_hb = [results["regimes"]["head_cam_blackout_sim2wild"]["per_task_dock_success_pct"][k]["std"] for k in keys]
    bf1 = ax.bar(x - w / 2, m_fw, w, yerr=s_fw, capsize=3, color=colors, edgecolor="#0f172a", label="Full Sim-to-Wild (Swap + 180d Light + Glare)")
    bf2 = ax.bar(x + w / 2, m_hb, w, yerr=s_hb, capsize=3, color="#38bdf8", alpha=0.84, edgecolor="#0369a1", label="Head-Cam Blackout + Sim-to-Wild (Wrists Live)")
    for bar, val, sd in zip(bf1, m_fw, s_fw):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.7, fontweight="bold")
    for bar, val, sd in zip(bf2, m_hb, s_hb):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.1)
    ax.set_ylabel("3-Task Mean 3D Success (< 4.0 cm, %)", fontsize=9.2)
    ax.set_ylim(0, 124)
    ax.set_title("B. Full Sim-to-Wild & Head-Camera Blackout via Dual-Wrist Belief (Theorem 17.4)", fontsize=10.4, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.0, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Continuous Uncut 3-Task Sequence Completion % (All 3 Tasks Back-to-Back in One Take!)
    ax = axes[1, 0]
    m_ch_cl = [results["regimes"]["clean_white_digital_twin"]["uncut_3task_chain_success_pct"][k]["mean"] for k in keys]
    s_ch_cl = [results["regimes"]["clean_white_digital_twin"]["uncut_3task_chain_success_pct"][k]["std"] for k in keys]
    m_ch_w = [results["regimes"]["full_sim_to_wild"]["uncut_3task_chain_success_pct"][k]["mean"] for k in keys]
    s_ch_w = [results["regimes"]["full_sim_to_wild"]["uncut_3task_chain_success_pct"][k]["std"] for k in keys]
    bc1 = ax.bar(x - w / 2, m_ch_cl, w, yerr=s_ch_cl, capsize=3, color="#cbd5e1", edgecolor="#475569", label="Uncut 3-Task Chain (Clean White Table)")
    bc2 = ax.bar(x + w / 2, m_ch_w, w, yerr=s_ch_w, capsize=3, color=colors, edgecolor="#0f172a", label="Uncut 3-Task Chain (Full Sim-to-Wild)")
    for bar, val, sd in zip(bc1, m_ch_cl, s_ch_cl):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5)
    for bar, val, sd in zip(bc2, m_ch_w, s_ch_w):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.7, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.1)
    ax.set_ylabel("Uncut 3-Task Chain Completion (%)", fontsize=9.2)
    ax.set_ylim(0, 124)
    ax.set_title("C. Continuous Uncut 3-Task Sequence Completion (Task 0 -> Task 1 -> Task 2)", fontsize=10.4, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.0, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Terminal 3D Position Error (cm, Lower = Better) under Full Sim-to-Wild & Head Blackout
    ax = axes[1, 1]
    e_fw = [results["regimes"]["full_sim_to_wild"]["terminal_3d_error_cm"][k]["mean"] for k in keys]
    es_fw = [results["regimes"]["full_sim_to_wild"]["terminal_3d_error_cm"][k]["std"] for k in keys]
    e_hb = [results["regimes"]["head_cam_blackout_sim2wild"]["terminal_3d_error_cm"][k]["mean"] for k in keys]
    es_hb = [results["regimes"]["head_cam_blackout_sim2wild"]["terminal_3d_error_cm"][k]["std"] for k in keys]
    be1 = ax.bar(x - w / 2, e_fw, w, yerr=es_fw, capsize=3, color=colors, edgecolor="#0f172a", label="Full Sim-to-Wild 3D Error (cm)")
    be2 = ax.bar(x + w / 2, e_hb, w, yerr=es_hb, capsize=3, color="#38bdf8", alpha=0.84, edgecolor="#0369a1", label="Head-Blackout Sim-to-Wild 3D Error (cm)")
    for bar, val, sd in zip(be1, e_fw, es_fw):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 0.3, f"{val:.1f}cm", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    for bar, val, sd in zip(be2, e_hb, es_hb):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 0.3, f"{val:.1f}cm", ha="center", va="bottom", fontsize=7.4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.1)
    ax.set_ylabel("Terminal 3D Euclidean Error (cm, Lower = Better)", fontsize=9.1)
    ax.set_ylim(0, max(18.0, max(v + s for v, s in zip(e_fw + e_hb, es_fw + es_hb)) + 3.5))
    ax.set_title("D. 3-Task Mean Terminal 3D Euclidean Error (cm, Lower = Better)", fontsize=10.4, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.0, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "3-Camera (Head + Dual-Wrist) Single-Policy 3-Task Continuous Sim-to-Wild Manipulation (MuJoCo 4.2.0, n=5 Seeds)",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    for p_out in out_pngs:
        p_out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p_out, dpi=160)
    plt.close(fig)


def _save_3cam_uncut_chain_gif(
    gif_strips: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, int, float]]],
    out_gifs: list[Path],
) -> None:
    cols = [
        ("diffusion_cotrained", "Official Diffusion (1-Policy)"),
        ("sadl_cotrained", "SADL-JEPA (Action-Blind)"),
        ("jepa_gramreg_v05_cotrained", "JEPAGramReg v0.5 (1-Policy Sim2Wild)"),
    ]
    if not all(gif_strips.get(k) for k, _ in cols):
        return
    n_fr = min(len(gif_strips[k]) for k, _ in cols)
    tile = 84
    col_w = tile * 3 + 14
    W = 16 + len(cols) * col_w
    H = 58 + tile + 32
    task_names = ["Task 0: Emerald Block", "Task 1: Gold Holder (3D Z)", "Task 2: Cyan Slot"]
    frames: list[Image.Image] = []
    for f_i in range(n_fr):
        im = Image.new("RGB", (W, H), (15, 20, 28))
        dr = ImageDraw.Draw(im)
        t_id = gif_strips["jepa_gramreg_v05_cotrained"][f_i][3]
        dr.text(
            (12, 8),
            f"Uncut 3-Task Continuous Take (Sim-to-Wild Dark Table + Flipped Light) | Step {f_i:02d} | Active -> {task_names[t_id]}",
            fill=(241, 245, 249),
        )
        for c_idx, (m_key, m_title) in enumerate(cols):
            h_rgb, lw_rgb, rw_rgb, _, err_cm = gif_strips[m_key][f_i]
            x0 = 12 + c_idx * col_w
            y0 = 46
            col_c = (52, 211, 153) if err_cm < 4.0 else ((56, 189, 248) if m_key == "jepa_gramreg_v05_cotrained" else (203, 213, 225))
            dr.text((x0, 28), f"{m_title} | err={err_cm:4.1f} cm", fill=col_c)
            for v_j, (v_img, v_lbl) in enumerate([(h_rgb, "Head"), (lw_rgb, "L-Wrist"), (rw_rgb, "R-Wrist")]):
                vx = x0 + v_j * (tile + 3)
                im.paste(Image.fromarray(v_img).resize((tile, tile), Image.Resampling.NEAREST), (vx, y0))
                dr.text((vx + 4, y0 + tile + 5), v_lbl, fill=(148, 163, 184))
        frames.append(im)

    for g_out in out_gifs:
        g_out.parent.mkdir(parents=True, exist_ok=True)
        frames[0].save(g_out, save_all=True, append_images=frames[1:], duration=155, loop=0)


def run_multitask_3cam_sim2wild_v05_benchmarks(
    device: torch.device,
    seeds: list[int],
    *,
    save_assets: bool = True,
) -> dict[str, Any]:
    register_third_party_plugins()
    PolicyCls = get_policy_class("jepa_gramreg")

    # 3D task-intent one-hot in observation.state gives ACT & Diffusion 100% fair task routing with zero pose cheat!
    in_ft_mt = {
        "observation.images.head": PolicyFeature(type=FeatureType.VISUAL, shape=(3, HW, HW)),
        "observation.images.left_wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, HW, HW)),
        "observation.images.right_wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, HW, HW)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(3,)),
    }
    in_ft_1t = {
        "observation.images.head": PolicyFeature(type=FeatureType.VISUAL, shape=(3, HW, HW)),
        "observation.images.left_wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, HW, HW)),
        "observation.images.right_wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, HW, HW)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(1,)),
    }
    out_ft = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(3,))}

    regimes = [
        "clean_white_digital_twin",
        "table_and_backdrop_color_swap",
        "full_sim_to_wild",
        "head_cam_blackout_sim2wild",
    ]
    per_task_succ: dict[str, dict[str, list[float]]] = {r: {m: [] for m in METHODS_3CAM_MT_V05} for r in regimes}
    chain_succ: dict[str, dict[str, list[float]]] = {r: {m: [] for m in METHODS_3CAM_MT_V05} for r in regimes}
    err_cm_by_reg: dict[str, dict[str, list[float]]] = {r: {m: [] for m in METHODS_3CAM_MT_V05} for r in regimes}
    v04_single_ranks: list[str] = []
    v05_mt_ranks: list[str] = []
    gif_strips: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, int, float]]] = {}

    arena = _MuJoCo3Cam3TaskArena()
    try:
        for idx_s, seed in enumerate(seeds):
            t0_s = time.perf_counter()
            rng = np.random.default_rng(seed + 8100)

            # Generate Clean White Digital-Twin 3-Task Training Dataset: 80 demos/task = 240 episodes * 10 steps = 2,400 transitions
            n_eps_per_task = 80
            ep_steps = 10
            total_eps = 3 * n_eps_per_task
            n_rows = total_eps * ep_steps

            head_tr = np.empty((n_rows, HW, HW, 3), dtype=np.uint8)
            lw_tr = np.empty((n_rows, HW, HW, 3), dtype=np.uint8)
            rw_tr = np.empty((n_rows, HW, HW, 3), dtype=np.uint8)
            head_nx = np.empty((n_rows, HW, HW, 3), dtype=np.uint8)
            lw_nx = np.empty((n_rows, HW, HW, 3), dtype=np.uint8)
            rw_nx = np.empty((n_rows, HW, HW, 3), dtype=np.uint8)
            head_pv = np.empty((n_rows, HW, HW, 3), dtype=np.uint8)
            lw_pv = np.empty((n_rows, HW, HW, 3), dtype=np.uint8)
            rw_pv = np.empty((n_rows, HW, HW, 3), dtype=np.uint8)
            prev_act_arr = np.empty((n_rows, 3), dtype=np.float32)
            prev_pad_arr = np.zeros((n_rows,), dtype=bool)
            chunks_arr = np.empty((n_rows, CHUNK_3D, 3), dtype=np.float32)
            task_id_arr = np.empty((n_rows,), dtype=np.int64)

            cur = 0
            for m_task in range(3):
                for e_k in range(n_eps_per_task):
                    ee0, tgts = _sample_3task_layout(rng, e_k)
                    arena.reset_multi_task(ee0, tgts)
                    ph0 = float(rng.uniform(0.0, 2.0 * math.pi))
                    tgt_m = tgts[m_task]
                    h_last, lw_last, rw_last = arena.render_three_cams(ph0, mode="clean_white_digital_twin", step_k=0)
                    a_last = np.zeros(3, dtype=np.float32)

                    for s_t in range(ep_steps):
                        ph = ph0 + 0.30 * s_t
                        if s_t == 0:
                            h_c, lw_c, rw_c = h_last, lw_last, rw_last
                            prev_pad_arr[cur] = True
                            prev_act_arr[cur] = 0.0
                            h_p, lw_p, rw_p = h_c, lw_c, rw_c
                        else:
                            h_p, lw_p, rw_p = h_prev_saved, lw_prev_saved, rw_prev_saved  # noqa: F821
                            h_c, lw_c, rw_c = h_last, lw_last, rw_last
                            prev_pad_arr[cur] = False
                            prev_act_arr[cur] = a_last

                        ee_now = arena.get_ee_xyz()
                        # Synthesize CHUNK_3D expert lookahead steps + stochastic exploratory excitation on step 0
                        sim_ee = ee_now.copy()
                        ch_k = np.zeros((CHUNK_3D, 3), dtype=np.float32)
                        for k_c in range(CHUNK_3D):
                            ak = _expert_3d_action(sim_ee, tgt_m)
                            if k_c == 0 and s_t < 4:
                                ak = np.clip(ak + rng.normal(0.0, 0.22, size=3), -1.0, 1.0).astype(np.float32)
                            ch_k[k_c] = ak
                            sim_ee = np.clip(sim_ee + STEP_3D_M * ak, [-0.13, -0.05, 0.028], [0.13, 0.15, 0.180])

                        arena.step_action_3d(ch_k[0])
                        h_n, lw_n, rw_n = arena.render_three_cams(
                            ph + 0.30, mode="clean_white_digital_twin", step_k=s_t + 1
                        )

                        head_tr[cur], lw_tr[cur], rw_tr[cur] = h_c, lw_c, rw_c
                        head_nx[cur], lw_nx[cur], rw_nx[cur] = h_n, lw_n, rw_n
                        head_pv[cur], lw_pv[cur], rw_pv[cur] = h_p, lw_p, rw_p
                        chunks_arr[cur] = ch_k
                        task_id_arr[cur] = m_task

                        h_prev_saved, lw_prev_saved, rw_prev_saved = h_c, lw_c, rw_c
                        h_last, lw_last, rw_last = h_n, lw_n, rw_n
                        a_last = ch_k[0]
                        cur += 1

            head_c_g = torch.from_numpy(head_tr).to(device)
            lw_c_g = torch.from_numpy(lw_tr).to(device)
            rw_c_g = torch.from_numpy(rw_tr).to(device)
            head_n_g = torch.from_numpy(head_nx).to(device)
            lw_n_g = torch.from_numpy(lw_nx).to(device)
            rw_n_g = torch.from_numpy(rw_nx).to(device)
            head_p_g = torch.from_numpy(head_pv).to(device)
            lw_p_g = torch.from_numpy(lw_pv).to(device)
            rw_p_g = torch.from_numpy(rw_pv).to(device)
            pact_g = torch.from_numpy(prev_act_arr).to(device=device, dtype=torch.float32)
            ppad_g = torch.from_numpy(prev_pad_arr).to(device=device, dtype=torch.bool)
            chunks_g = torch.from_numpy(chunks_arr).to(device=device, dtype=torch.float32)
            tids_g = torch.from_numpy(task_id_arr).to(device=device, dtype=torch.long)
            onehot_g = F.one_hot(tids_g, num_classes=3).to(dtype=torch.float32)

            def _u8_to_f(t_u8: torch.Tensor) -> torch.Tensor:
                return t_u8.permute(0, 3, 1, 2).to(dtype=torch.float32) / 255.0

            # Unsupervised 3-camera salience stem warm-start strictly on Clean White-Table frames, shared across all JEPA models!
            sub_ix = torch.arange(0, n_rows, max(1, n_rows // 768), device=device)[:768]
            h_stem, h_filt = _pretrain_3cam_multitask_stem(_u8_to_f(head_c_g[sub_ix]), 8, device, seed + 11)
            lw_stem, lw_filt = _pretrain_3cam_multitask_stem(_u8_to_f(lw_c_g[sub_ix]), 8, device, seed + 23)
            rw_stem, rw_filt = _pretrain_3cam_multitask_stem(_u8_to_f(rw_c_g[sub_ix]), 8, device, seed + 37)
            stems_3 = [(h_stem, h_filt), (lw_stem, lw_filt), (rw_stem, rw_filt)]

            trained: dict[str, Any] = {}

            for m in METHODS_3CAM_MT_V05:
                g = torch.Generator(device=device).manual_seed(seed + 6100)
                torch.manual_seed(seed + 6200)

                if m == "jepa_gramreg_v04_singletask_3x":
                    # Train 3 separate single-task JEPAGramRegPolicy v0.4.0 models on their respective 1/3 task subsets!
                    sub_models: list[JEPAGramRegPolicy] = []
                    rk_parts: list[str] = []
                    for m_sub in range(3):
                        task_rows = torch.nonzero(tids_g == m_sub, as_tuple=False).reshape(-1)
                        cfg_s: JEPAGramRegConfig = make_policy_config(  # type: ignore[assignment]
                            "jepa_gramreg",
                            input_features=in_ft_1t,
                            output_features=out_ft,
                            vision_backbone="spotlight_conv",
                            spotlight_temperature=0.05,
                            local_contrast_norm=True,
                            latent_dim=16,
                            hidden_dim=192,
                            spatial_channels=8,
                            attended_value_dim=0,
                            dropout=0.05,
                            chunk_size=CHUNK_3D,
                            n_action_steps=ACT_STEPS_3D,
                            num_tasks=1,
                            gramreg_mode="auto",
                            min_contact_event_fraction=0.0,
                            chunk_head_type="flow_matching",
                            flow_num_steps=8,
                            flow_num_branches=4,
                            flow_inference_noise_scale=0.20,
                            use_belief_filter=True,
                            belief_include_velocity=False,
                            belief_anisotropic_precision=True,
                            stereo_complementary_dims=4,
                            primary_clean_keypoint_filter=True,
                            belief_camera_dropout_prob=0.30,
                            belief_loss_coeff=1.10,
                            ctc_window_size=512,
                            subspace_lock_steps=70,
                            action_chunk_coeff=3.8,
                            jepa_pred_coeff=0.45,
                            idm_coeff=0.50,
                            gramreg_coeff=2.40,
                            use_contact_switch_mpc=False,
                            device=str(device),
                        )
                        pol_s = PolicyCls(cfg_s).to(device)
                        assert pol_s.encoder.cam_conv_backbones is not None and pol_s.encoder.cam_token_filters is not None
                        for ci in range(3):
                            pol_s.encoder.cam_conv_backbones[ci].load_state_dict(stems_3[ci][0])
                            pol_s.encoder.cam_token_filters[ci].load_state_dict(stems_3[ci][1])
                        for mod_s in [*pol_s.encoder.cam_conv_backbones, *pol_s.encoder.cam_token_filters]:
                            for p_s in mod_s.parameters():
                                p_s.requires_grad_(False)
                        with torch.no_grad():
                            nn.init.orthogonal_(pol_s.encoder.projector.weight)
                            nn.init.zeros_(pol_s.encoder.projector.bias)
                        proj_p = list(pol_s.encoder.projector.parameters())
                        proj_ids = {id(x) for x in proj_p}
                        rest_p = [p_r for p_r in pol_s.parameters() if p_r.requires_grad and id(p_r) not in proj_ids]
                        opt_s = torch.optim.AdamW(
                            [{"params": proj_p, "lr": 1.6e-2}, {"params": rest_p, "lr": 4.0e-3}],
                            weight_decay=1.0e-3,
                        )
                        n_st_sub = 320
                        bsz_sub = 96
                        sched_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=n_st_sub)
                        pol_s.train()
                        zt_s = torch.zeros((bsz_sub, 1), device=device, dtype=torch.float32)
                        for _ in range(n_st_sub):
                            loc_ix = task_rows[torch.randint(0, task_rows.shape[0], (bsz_sub,), generator=g, device=device)]
                            wb = 0.85 + 0.30 * torch.rand((bsz_sub, 3, 1, 1), generator=g, device=device)
                            opt_s.zero_grad()
                            loss_s, _ = pol_s(
                                {
                                    "prev.observation.images.head": (_u8_to_f(head_p_g[loc_ix]) * wb).clamp(0.0, 1.0),
                                    "prev.observation.images.left_wrist": (_u8_to_f(lw_p_g[loc_ix]) * wb).clamp(0.0, 1.0),
                                    "prev.observation.images.right_wrist": (_u8_to_f(rw_p_g[loc_ix]) * wb).clamp(0.0, 1.0),
                                    "prev.observation.state": zt_s,
                                    "prev.action": pact_g[loc_ix],
                                    "prev_is_pad": ppad_g[loc_ix],
                                    "observation.images.head": (_u8_to_f(head_c_g[loc_ix]) * wb).clamp(0.0, 1.0),
                                    "observation.images.left_wrist": (_u8_to_f(lw_c_g[loc_ix]) * wb).clamp(0.0, 1.0),
                                    "observation.images.right_wrist": (_u8_to_f(rw_c_g[loc_ix]) * wb).clamp(0.0, 1.0),
                                    "observation.state": zt_s,
                                    "next.observation.images.head": (_u8_to_f(head_n_g[loc_ix]) * wb).clamp(0.0, 1.0),
                                    "next.observation.images.left_wrist": (_u8_to_f(lw_n_g[loc_ix]) * wb).clamp(0.0, 1.0),
                                    "next.observation.images.right_wrist": (_u8_to_f(rw_n_g[loc_ix]) * wb).clamp(0.0, 1.0),
                                    "next.observation.state": zt_s,
                                    "action": chunks_g[loc_ix],
                                }
                            )
                            loss_s.backward()
                            torch.nn.utils.clip_grad_norm_(pol_s.parameters(), 2.0)
                            opt_s.step()
                            sched_s.step()
                        pol_s.eval()
                        sub_models.append(pol_s)
                        rk_parts.append(str(int(pol_s.active_world_dim.item())))
                    v04_single_ranks.append("/".join(rk_parts))
                    trained[m] = sub_models
                    continue

                n_steps = 720
                bsz = 128
                if m == "act_cotrained":
                    policy: Any = _build_act_mj3d(in_ft_mt, out_ft, device)
                    opt = torch.optim.AdamW(policy.parameters(), lr=3.0e-4, weight_decay=1.0e-4)
                elif m == "diffusion_cotrained":
                    policy = _build_diffusion_mj3d(in_ft_mt, out_ft, device)
                    opt = torch.optim.AdamW(policy.parameters(), lr=8.0e-4, weight_decay=1.0e-4)
                elif m == "sadl_cotrained":
                    cfg_sadl = JEPAGramRegConfig(
                        input_features=in_ft_1t,
                        output_features=out_ft,
                        vision_backbone="spotlight_conv",
                        spotlight_temperature=0.05,
                        local_contrast_norm=True,
                        latent_dim=22,
                        hidden_dim=224,
                        spatial_channels=8,
                        attended_value_dim=0,
                        dropout=0.05,
                        chunk_size=CHUNK_3D,
                        n_action_steps=ACT_STEPS_3D,
                        num_tasks=3,
                        task_embedding_dim=16,
                        flow_num_steps=8,
                        flow_num_branches=4,
                        flow_inference_noise_scale=0.20,
                        device=str(device),
                    )
                    policy = SADLActionChunkPolicy(cfg_sadl).to(device)
                    for ci in range(3):
                        policy.cam_conv_backbones[ci].load_state_dict(stems_3[ci][0])
                        policy.cam_token_filters[ci].load_state_dict(stems_3[ci][1])
                    for mod_s in [*policy.cam_conv_backbones, *policy.cam_token_filters]:
                        for p_s in mod_s.parameters():
                            p_s.requires_grad_(False)
                    opt = torch.optim.AdamW(
                        [p_r for p_r in policy.parameters() if p_r.requires_grad],
                        lr=4.0e-3,
                        weight_decay=1.0e-3,
                    )
                else:
                    cfg_v05: JEPAGramRegConfig = make_policy_config(  # type: ignore[assignment]
                        "jepa_gramreg",
                        input_features=in_ft_1t,
                        output_features=out_ft,
                        vision_backbone="spotlight_conv",
                        spotlight_temperature=0.05,
                        local_contrast_norm=True,
                        latent_dim=22,
                        hidden_dim=224,
                        spatial_channels=8,
                        attended_value_dim=0,
                        dropout=0.05,
                        chunk_size=CHUNK_3D,
                        n_action_steps=ACT_STEPS_3D,
                        num_tasks=3,
                        task_embedding_dim=16,
                        gramreg_mode="multitask_sim2wild",
                        min_contact_event_fraction=0.0,
                        chunk_head_type="flow_matching",
                        flow_num_steps=8,
                        flow_num_branches=4,
                        flow_inference_noise_scale=0.20,
                        use_belief_filter=True,
                        belief_include_velocity=False,
                        belief_anisotropic_precision=True,
                        stereo_complementary_dims=8,
                        primary_clean_keypoint_filter=True,
                        belief_camera_dropout_prob=0.30,
                        belief_loss_coeff=1.20,
                        ctc_window_size=768,
                        subspace_lock_steps=110,
                        action_chunk_coeff=3.8,
                        jepa_pred_coeff=0.45,
                        idm_coeff=0.50,
                        gramreg_coeff=2.40,
                        use_contact_switch_mpc=False,
                        device=str(device),
                    )
                    policy = PolicyCls(cfg_v05).to(device)
                    assert policy.encoder.cam_conv_backbones is not None and policy.encoder.cam_token_filters is not None
                    for ci in range(3):
                        policy.encoder.cam_conv_backbones[ci].load_state_dict(stems_3[ci][0])
                        policy.encoder.cam_token_filters[ci].load_state_dict(stems_3[ci][1])
                    for mod_s in [*policy.encoder.cam_conv_backbones, *policy.encoder.cam_token_filters]:
                        for p_s in mod_s.parameters():
                            p_s.requires_grad_(False)
                    with torch.no_grad():
                        nn.init.orthogonal_(policy.encoder.projector.weight)
                        nn.init.zeros_(policy.encoder.projector.bias)
                    proj_p = list(policy.encoder.projector.parameters())
                    proj_ids = {id(x) for x in proj_p}
                    rest_p = [p_r for p_r in policy.parameters() if p_r.requires_grad and id(p_r) not in proj_ids]
                    opt = torch.optim.AdamW(
                        [{"params": proj_p, "lr": 1.6e-2}, {"params": rest_p, "lr": 4.0e-3}],
                        weight_decay=1.0e-3,
                    )

                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps)
                policy.train()
                zt_b = torch.zeros((bsz, 1), device=device, dtype=torch.float32)

                for _ in range(n_steps):
                    ix_b = torch.randint(0, n_rows, (bsz,), generator=g, device=device)
                    wb = 0.85 + 0.30 * torch.rand((bsz, 3, 1, 1), generator=g, device=device)
                    hc = (_u8_to_f(head_c_g[ix_b]) * wb).clamp(0.0, 1.0)
                    lwc = (_u8_to_f(lw_c_g[ix_b]) * wb).clamp(0.0, 1.0)
                    rwc = (_u8_to_f(rw_c_g[ix_b]) * wb).clamp(0.0, 1.0)
                    ch_b = chunks_g[ix_b]
                    oh_b = onehot_g[ix_b]
                    tid_b = tids_g[ix_b]

                    opt.zero_grad()
                    if m == "act_cotrained":
                        pm_z = torch.zeros((bsz, CHUNK_3D), device=device, dtype=torch.bool)
                        loss, _ = policy(
                            {
                                "observation.images.head": hc,
                                "observation.images.left_wrist": lwc,
                                "observation.images.right_wrist": rwc,
                                "observation.state": oh_b,
                                "action": ch_b,
                                "action_is_pad": pm_z,
                                "pad.time.action": pm_z,
                            }
                        )
                    elif m == "diffusion_cotrained":
                        pm_z = torch.zeros((bsz, CHUNK_3D), device=device, dtype=torch.bool)
                        loss, _ = policy(
                            {
                                "observation.images.head": hc.unsqueeze(1),
                                "observation.images.left_wrist": lwc.unsqueeze(1),
                                "observation.images.right_wrist": rwc.unsqueeze(1),
                                "observation.state": oh_b.unsqueeze(1),
                                "action": ch_b,
                                "action_is_pad": pm_z,
                                "pad.time.action": pm_z,
                            }
                        )
                    elif m == "sadl_cotrained":
                        hn = (_u8_to_f(head_n_g[ix_b]) * wb).clamp(0.0, 1.0)
                        lwn = (_u8_to_f(lw_n_g[ix_b]) * wb).clamp(0.0, 1.0)
                        rwn = (_u8_to_f(rw_n_g[ix_b]) * wb).clamp(0.0, 1.0)
                        loss, _ = policy(
                            {
                                "observation.images.head": hc,
                                "observation.images.left_wrist": lwc,
                                "observation.images.right_wrist": rwc,
                                "observation.state": zt_b,
                                "next.observation.images.head": hn,
                                "next.observation.images.left_wrist": lwn,
                                "next.observation.images.right_wrist": rwn,
                                "next.observation.state": zt_b,
                                "task_index": tid_b,
                                "action": ch_b,
                            }
                        )
                    else:
                        hn = (_u8_to_f(head_n_g[ix_b]) * wb).clamp(0.0, 1.0)
                        lwn = (_u8_to_f(lw_n_g[ix_b]) * wb).clamp(0.0, 1.0)
                        rwn = (_u8_to_f(rw_n_g[ix_b]) * wb).clamp(0.0, 1.0)
                        hp = (_u8_to_f(head_p_g[ix_b]) * wb).clamp(0.0, 1.0)
                        lwp = (_u8_to_f(lw_p_g[ix_b]) * wb).clamp(0.0, 1.0)
                        rwp = (_u8_to_f(rw_p_g[ix_b]) * wb).clamp(0.0, 1.0)
                        loss, _ = policy(
                            {
                                "prev.observation.images.head": hp,
                                "prev.observation.images.left_wrist": lwp,
                                "prev.observation.images.right_wrist": rwp,
                                "prev.observation.state": zt_b,
                                "prev.action": pact_g[ix_b],
                                "prev_is_pad": ppad_g[ix_b],
                                "observation.images.head": hc,
                                "observation.images.left_wrist": lwc,
                                "observation.images.right_wrist": rwc,
                                "observation.state": zt_b,
                                "next.observation.images.head": hn,
                                "next.observation.images.left_wrist": lwn,
                                "next.observation.images.right_wrist": rwn,
                                "next.observation.state": zt_b,
                                "task_index": tid_b,
                                "action": ch_b,
                            }
                        )

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), 2.0)
                    opt.step()
                    sched.step()

                policy.eval()
                trained[m] = policy
                if m == "jepa_gramreg_v05_cotrained":
                    d_cp, _ = policy._current_primary_dims()
                    d_st = policy._active_stereo_comp_rank()
                    v05_mt_ranks.append(
                        f"({d_cp}head+{d_st}wrist)+{policy._last_ctc_rank}mt_obj={int(policy.active_world_dim.item())}"
                    )

            # CLOSED-LOOP CONTINUOUS UNCUT 3-TASK EVALUATION (Task 0 -> Task 1 -> Task 2 in ONE episode!)
            n_eval_chains = 8  # 8 continuous 3-task episodes = 24 3D task trials per regime per seed (120 across 5 seeds)
            eval_spawns = [
                _sample_3task_layout(np.random.default_rng(seed + 9200 + e_i), e_i) for e_i in range(n_eval_chains)
            ]
            dummy_cam_1 = torch.zeros((1, 3, HW, HW), device=device, dtype=torch.float32)

            for reg_name in regimes:
                for m in METHODS_3CAM_MT_V05:
                    pol_obj = trained[m]
                    task_hits: list[float] = []
                    chain_hits: list[float] = []
                    term_errs_cm: list[float] = []

                    for e_i, (ee_init, tgts_3) in enumerate(eval_spawns):
                        arena.reset_multi_task(ee_init, tgts_3)
                        ph_e = float(e_i) * 0.75
                        if m == "jepa_gramreg_v04_singletask_3x":
                            for sub_p in pol_obj:
                                sub_p.reset()
                        else:
                            pol_obj.reset()

                        all_3_ok = True
                        rec_gif = (
                            idx_s == 0
                            and save_assets
                            and reg_name == "full_sim_to_wild"
                            and e_i == 0
                            and m in ("diffusion_cotrained", "sadl_cotrained", "jepa_gramreg_v05_cotrained")
                        )
                        if rec_gif:
                            gif_strips[m] = []

                        global_step = 0
                        for m_task in range(3):
                            if m == "jepa_gramreg_v05_cotrained":
                                pol_obj.set_task_index(m_task)
                            elif m == "sadl_cotrained":
                                pol_obj.set_task_index(m_task)
                            elif m == "jepa_gramreg_v04_singletask_3x":
                                pol_obj[m_task].reset()
                            else:
                                pol_obj.reset()

                            oh_1 = F.one_hot(torch.tensor([m_task], device=device), num_classes=3).to(dtype=torch.float32)
                            zt_1 = torch.zeros((1, 1), device=device, dtype=torch.float32)
                            tgt_xyz = arena.get_task_target_xyz(m_task)

                            # 15 closed-loop control steps per task stage (45 continuous uncut steps across all 3 tasks!)
                            for st_k in range(15):
                                active_pol = pol_obj[m_task] if m == "jepa_gramreg_v04_singletask_3x" else pol_obj
                                q_obj = getattr(active_pol, "_action_queue", None) or getattr(active_pol, "_queues", {}).get("action", None)
                                skip_render = (
                                    not rec_gif
                                    and q_obj is not None
                                    and len(q_obj) > 0
                                    and m in ("act_cotrained", "diffusion_cotrained", "sadl_cotrained")
                                )
                                if skip_render:
                                    h_t = dummy_cam_1
                                    lw_t = dummy_cam_1
                                    rw_t = dummy_cam_1
                                else:
                                    h_rgb, lw_rgb, rw_rgb = arena.render_three_cams(
                                        ph_e + 0.25 * global_step, mode=reg_name, step_k=global_step
                                    )
                                    if rec_gif:
                                        cur_err_cm = float(np.linalg.norm(arena.get_ee_xyz() - tgt_xyz) * 100.0)
                                        gif_strips[m].append((h_rgb, lw_rgb, rw_rgb, m_task, cur_err_cm))

                                    h_t = torch.from_numpy(h_rgb).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                                    lw_t = torch.from_numpy(lw_rgb).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                                    rw_t = torch.from_numpy(rw_rgb).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0

                                with torch.no_grad():
                                    if m == "act_cotrained":
                                        act_out = pol_obj.select_action(
                                            {
                                                "observation.images.head": h_t,
                                                "observation.images.left_wrist": lw_t,
                                                "observation.images.right_wrist": rw_t,
                                                "observation.state": oh_1,
                                            }
                                        )[0]
                                    elif m == "diffusion_cotrained":
                                        act_out = pol_obj.select_action(
                                            {
                                                "observation.images.head": h_t,
                                                "observation.images.left_wrist": lw_t,
                                                "observation.images.right_wrist": rw_t,
                                                "observation.state": oh_1,
                                            }
                                        )[0]
                                    elif m == "sadl_cotrained":
                                        act_out = pol_obj.select_action(
                                            {
                                                "observation.images.head": h_t,
                                                "observation.images.left_wrist": lw_t,
                                                "observation.images.right_wrist": rw_t,
                                                "observation.state": zt_1,
                                            }
                                        )[0]
                                    elif m == "jepa_gramreg_v04_singletask_3x":
                                        act_out = pol_obj[m_task].select_action(
                                            {
                                                "observation.images.head": h_t,
                                                "observation.images.left_wrist": lw_t,
                                                "observation.images.right_wrist": rw_t,
                                                "observation.state": zt_1,
                                            }
                                        )[0]
                                    else:
                                        act_out = pol_obj.select_action(
                                            {
                                                "observation.images.head": h_t,
                                                "observation.images.left_wrist": lw_t,
                                                "observation.images.right_wrist": rw_t,
                                                "observation.state": zt_1,
                                            }
                                        )[0]

                                arena.step_action_3d(act_out.detach().cpu().numpy())
                                global_step += 1

                            dist_m = float(np.linalg.norm(arena.get_ee_xyz() - tgt_xyz))
                            ok_m = dist_m < DOCK_3D_THRESH_M
                            task_hits.append(100.0 if ok_m else 0.0)
                            term_errs_cm.append(dist_m * 100.0)
                            if not ok_m:
                                all_3_ok = False

                        chain_hits.append(100.0 if all_3_ok else 0.0)

                    per_task_succ[reg_name][m].append(float(np.mean(task_hits)))
                    chain_succ[reg_name][m].append(float(np.mean(chain_hits)))
                    err_cm_by_reg[reg_name][m].append(float(np.mean(term_errs_cm)))

            print(
                f"[3Cam 3-Task Sim2Wild Seed {seed}] ({time.perf_counter() - t0_s:.1f}s) ranks(1T={v04_single_ranks[-1]}, 3T_v05={v05_mt_ranks[-1]}) | "
                + f"Clean(Task/Chain): ACT={per_task_succ['clean_white_digital_twin']['act_cotrained'][-1]:.1f}%/{chain_succ['clean_white_digital_twin']['act_cotrained'][-1]:.1f}% "
                + f"Diff={per_task_succ['clean_white_digital_twin']['diffusion_cotrained'][-1]:.1f}%/{chain_succ['clean_white_digital_twin']['diffusion_cotrained'][-1]:.1f}% "
                + f"SADL={per_task_succ['clean_white_digital_twin']['sadl_cotrained'][-1]:.1f}%/{chain_succ['clean_white_digital_twin']['sadl_cotrained'][-1]:.1f}% "
                + f"v04(3x)={per_task_succ['clean_white_digital_twin']['jepa_gramreg_v04_singletask_3x'][-1]:.1f}%/{chain_succ['clean_white_digital_twin']['jepa_gramreg_v04_singletask_3x'][-1]:.1f}% "
                + f"v05(1x)={per_task_succ['clean_white_digital_twin']['jepa_gramreg_v05_cotrained'][-1]:.1f}%/{chain_succ['clean_white_digital_twin']['jepa_gramreg_v05_cotrained'][-1]:.1f}% | "
                + f"TableSwap: Diff={per_task_succ['table_and_backdrop_color_swap']['diffusion_cotrained'][-1]:.1f}% "
                + f"SADL={per_task_succ['table_and_backdrop_color_swap']['sadl_cotrained'][-1]:.1f}% "
                + f"v04(3x)={per_task_succ['table_and_backdrop_color_swap']['jepa_gramreg_v04_singletask_3x'][-1]:.1f}% "
                + f"v05(1x)={per_task_succ['table_and_backdrop_color_swap']['jepa_gramreg_v05_cotrained'][-1]:.1f}% | "
                + f"FullWild(Task/Chain): Diff={per_task_succ['full_sim_to_wild']['diffusion_cotrained'][-1]:.1f}%/{chain_succ['full_sim_to_wild']['diffusion_cotrained'][-1]:.1f}% "
                + f"SADL={per_task_succ['full_sim_to_wild']['sadl_cotrained'][-1]:.1f}%/{chain_succ['full_sim_to_wild']['sadl_cotrained'][-1]:.1f}% "
                + f"v04(3x)={per_task_succ['full_sim_to_wild']['jepa_gramreg_v04_singletask_3x'][-1]:.1f}%/{chain_succ['full_sim_to_wild']['jepa_gramreg_v04_singletask_3x'][-1]:.1f}% "
                + f"v05(1x)={per_task_succ['full_sim_to_wild']['jepa_gramreg_v05_cotrained'][-1]:.1f}%/{chain_succ['full_sim_to_wild']['jepa_gramreg_v05_cotrained'][-1]:.1f}% | "
                + f"HeadBO: SADL={per_task_succ['head_cam_blackout_sim2wild']['sadl_cotrained'][-1]:.1f}% "
                + f"v05(1x)={per_task_succ['head_cam_blackout_sim2wild']['jepa_gramreg_v05_cotrained'][-1]:.1f}%",
                flush=True,
            )
    finally:
        arena.close()

    def _agg(vals: list[float]) -> dict[str, Any]:
        arr = np.array(vals, dtype=np.float64)
        return {
            "mean": round(float(arr.mean()), 2),
            "std": round(float(arr.std(ddof=0)), 2),
            "per_seed": [round(float(x), 2) for x in vals],
        }

    summary: dict[str, Any] = {
        "benchmark": "v0.5.0_3cam_head_dual_wrist_multitask_continuous_sim2wild",
        "simulator": f"MuJoCo {mujoco.__version__}",
        "cameras": ["head (XY overhead)", "left_wrist (YZ oblique)", "right_wrist (YZ/XZ oblique)"],
        "tasks": [
            "Task 0: Emerald Block Pick-and-Place",
            "Task 1: Gold Upright Marker Holder 3D Z Insertion",
            "Task 2: Cyan Target Slot Arrangement",
        ],
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "seeds": seeds,
        "dock_threshold_cm": DOCK_3D_THRESH_M * 100.0,
        "inferred_ranks_v04_singletask_3x": v04_single_ranks,
        "inferred_ranks_v05_cotrained": v05_mt_ranks,
        "regimes": {},
    }
    for r in regimes:
        summary["regimes"][r] = {
            "per_task_dock_success_pct": {m: _agg(per_task_succ[r][m]) for m in METHODS_3CAM_MT_V05},
            "uncut_3task_chain_success_pct": {m: _agg(chain_succ[r][m]) for m in METHODS_3CAM_MT_V05},
            "terminal_3d_error_cm": {m: _agg(err_cm_by_reg[r][m]) for m in METHODS_3CAM_MT_V05},
        }

    if save_assets:
        for rp in [
            PLUGIN_ROOT / "results" / "v05_multitask_3cam_sim2wild_results.json",
            ROOT / "jepa-gramreg" / "results" / "v15_multitask_3cam_sim2wild_results.json",
        ]:
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        _save_3cam_multitask_publication_chart(
            summary,
            [
                PLUGIN_ROOT / "docs" / "assets" / "lerobot_v05_multitask_3cam_sim2wild.png",
                ROOT / "jepa-gramreg" / "docs" / "assets" / "card21_v15_multitask_3cam_sim2wild.png",
            ],
        )
        if gif_strips:
            _save_3cam_uncut_chain_gif(
                gif_strips,
                [
                    PLUGIN_ROOT / "docs" / "assets" / "lerobot_v05_multitask_3cam_sim2wild.gif",
                    ROOT / "jepa-gramreg" / "docs" / "assets" / "lerobot_v15_multitask_3cam_sim2wild.gif",
                ],
            )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()
    res = run_multitask_3cam_sim2wild_v05_benchmarks(
        torch.device(args.device),
        list(args.seeds),
        save_assets=not args.no_save,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
