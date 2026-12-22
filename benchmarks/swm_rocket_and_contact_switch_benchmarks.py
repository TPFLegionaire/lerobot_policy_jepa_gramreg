"""5-Seed RTX 3090 Benchmark Suite for Upstream `stable-pretraining` / `stable-worldmodel` & Contact-Switch MPC.

Evaluates:
  1. Benchmark A (`stable-worldmodel` Unstable RocketLanding Dynamics under Visual/Sensor Clutter & Flipped Glare):
     Tests live upstream `SlicedEppsPulley` (`LeWM` / `SIGReg`), `VCRegLoss` (`stable-worldmodel`),
     `SMWM` (Pure 1-Step IDM), our new upstream `ControllabilityGramRegLoss` (`stable-pretraining` Branch 1B),
     and `ContactTransitiveGramReg` (`CTC-JEPA`) on 6-DoF planar descending rocket attitude & thrust control
     (`x, z, vx, vz, theta, omega`, `3D` `[throttle, gimbal, finlet]` actions, unstable inverted-rocket pitch
     moment + 72:1 scale disparity + 2D holonomic sunset glare + 8D high-variance sky/plume clutter).
  2. Benchmark B (Pretrained Meta `DINOv2-S/14` Undirected Random-Play Off-Axis `PushT` with Contact-Switch MPC):
     Evaluates whether decomposing `U_world = U_ctrl (ego) + U_ctc (passive object)` to:
       (a) mask nuisance goal-frame ego pose `z_goal @ U_ctrl`,
       (b) weight multi-step world-model predictor training by unsupervised `U_ctc` contact impulses, and
       (c) run closed-loop Contact-Gate + 2-Knot Contact-Switch Subspace MPC
     breaks past `v1.1.0`'s memoryless open-loop timer probe (`24.6%` IoU / `23.38 px`) under shifted-room
     video clutter and flipped-lamp holonomic shadows.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
JEPA_REPO = ROOT / "jepa-gramreg"
SPT_REPO = ROOT / "upstream" / "stable-pretraining"

for p in (str(JEPA_REPO / "src"), str(JEPA_REPO / "benchmarks"), str(SPT_REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

from jepa_gramreg.atlas import GatedResidualPredictor
from jepa_gramreg.gramreg import ContactTransitiveGramReg
from jepa_gramreg.subspace_flow import infer_contact_transitive_subspace

from stable_pretraining.losses import ControllabilityGramRegLoss, VCRegLoss
from stable_pretraining.losses.gramreg import infer_controllable_subspace as spt_infer_ctrl_subspace
from stable_pretraining.methods.lejepa import SlicedEppsPulley

import v05_dinov2_community_benchmarks as b5
import v09_lerobot_benchmarks as b9
import v11_contact_transitive_9way_benchmarks as b11

RES = b5.RES
DEFAULT_SEEDS = [11, 23, 37, 53, 71]

ROCKET_METHODS = [
    "lewm_sigreg",
    "swm_vcreg",
    "smwm_pure_idm",
    "spt_controllability_gramreg",
    "ctc_jepa_gramreg",
]

PUSHT_METHODS = [
    "lewm_sigreg",
    "swm_vcreg",
    "smwm_pure_idm",
    "v110_reactive_ctc",
    "v120_contact_switch_mpc",
]


def _rocket_step_batch(state: torch.Tensor, action: torch.Tensor, n_sub: int = 5, dt: float = 0.068) -> torch.Tensor:
    """Batch 5-substep (0.34s guidance macro-step) unstable planar RocketLanding dynamics (`stable-worldmodel`).

    Normalized coordinates (physical units in parentheses):
      s[:, 0] = x / 8.0         (horizontal pad offset, m)
      s[:, 1] = (z - 16.0)/12.0 (altitude above pad, m; z_m = 16 + 12 * s[:, 1], pad at z_m = 0)
      s[:, 2] = vx / 5.0        (horizontal velocity, m/s)
      s[:, 3] = vz / 5.0        (vertical velocity, m/s)
      s[:, 4] = theta / 0.45    (pitch tilt normalized by 0.45 rad envelope; open-loop unstable pole!)
      s[:, 5] = omega / 2.0     (pitch angular velocity, rad/s)
    Actions `a = [throttle, gimbal, finlet]` in `[-1, 1]^3`.
    """
    cur = state
    for _ in range(n_sub):
        x_n, z_n, vx_n, vz_n, th_n, om_n = cur.unbind(dim=-1)
        thr, gim, fin = torch.clamp(action, -1.0, 1.0).unbind(dim=-1)

        x_m = x_n * 8.0
        z_m = torch.clamp(16.0 + z_n * 12.0, min=0.0)
        vx = vx_n * 5.0
        vz = vz_n * 5.0
        theta = th_n * 0.45
        omega = om_n * 2.0

        g_acc = 9.81
        thrust_acc = g_acc * (1.00 + 0.58 * thr)
        alpha = (
            2.60 * torch.sin(theta)
            - 0.55 * omega
            + 5.80 * (0.65 + 0.35 * (thr + 1.0) * 0.5) * gim
            + 1.60 * fin
        )
        eff_angle = theta + 0.20 * gim
        ax = thrust_acc * torch.sin(eff_angle) - 0.12 * vx
        az = thrust_acc * torch.cos(eff_angle) - g_acc - 0.08 * vz

        omega_1 = torch.clamp(omega + dt * alpha, -6.0, 6.0)
        theta_1 = torch.clamp(theta + dt * 0.5 * (omega + omega_1), -1.35, 1.35)
        vx_1 = torch.clamp(vx + dt * ax, -12.0, 12.0)
        vz_1 = torch.clamp(vz + dt * az, -12.0, 8.0)
        x_1 = torch.clamp(x_m + dt * 0.5 * (vx + vx_1), -25.0, 25.0)
        z_1 = torch.clamp(z_m + dt * 0.5 * (vz + vz_1), 0.0, 45.0)

        cur = torch.stack(
            [
                x_1 / 8.0,
                (z_1 - 16.0) / 12.0,
                vx_1 / 5.0,
                vz_1 / 5.0,
                theta_1 / 0.45,
                omega_1 / 2.0,
            ],
            dim=-1,
        )
    return cur


def _rocket_expert_gnc(state: torch.Tensor) -> torch.Tensor:
    """Smooth stabilizing GNC descent law (verified 100.0% linear-probe landing rate on clean state)."""
    x_n, z_n, vx_n, vz_n, th_n, om_n = state.unbind(dim=-1)
    x_m = x_n * 8.0
    z_m = torch.clamp(16.0 + z_n * 12.0, min=0.0)
    vx = vx_n * 5.0
    vz = vz_n * 5.0
    theta = th_n * 0.45
    omega = om_n * 2.0

    vz_des = -(0.14 * z_m + 0.65)
    az_cmd = 1.75 * (vz_des - vz)
    thr = torch.clamp(az_cmd / (9.81 * 0.58) + 0.06 * (1.0 - torch.cos(theta)), -1.0, 1.0)

    theta_des = torch.clamp(-0.042 * x_m - 0.10 * vx, -0.22, 0.22)
    err_th = theta_des - theta
    gim = torch.clamp(1.55 * err_th - 0.56 * omega, -1.0, 1.0)
    fin = torch.clamp(0.95 * err_th - 0.38 * omega, -1.0, 1.0)
    return torch.stack([thr, gim, fin], dim=-1)


def _train_world_model_unified(
    method: str,
    x0_tr: torch.Tensor,
    act_tr: torch.Tensor,
    x1_tr: torch.Tensor,
    *,
    act2_tr: torch.Tensor | None = None,
    x2_tr: torch.Tensor | None = None,
    d_lat: int,
    seed: int,
    steps: int = 440,
    batch_size: int = 1024,
) -> tuple[nn.Module, Any, GatedResidualPredictor, nn.Module, torch.Tensor, dict[str, Any]]:
    """Train world-model encoder + predictor + IDM using live upstream SPT / CTC losses."""
    from jepa_gramreg.numerics import bn_free_logdet_capacity
    device = x0_tr.device
    d_in = x0_tr.shape[1]
    m_act = act_tr.shape[1]
    n_tr = x0_tr.shape[0]

    torch.manual_seed(seed + 404)
    g = torch.Generator(device=device).manual_seed(seed + 808)

    if act2_tr is not None:
        # Linear O(d_in) bottleneck projector matching Theorem 13 & v1.1.0 Bench A capacity control
        enc: nn.Module = nn.Linear(d_in, d_lat).to(device)
        with torch.no_grad():
            nn.init.orthogonal_(enc.weight)
            nn.init.zeros_(enc.bias)
    else:
        enc = nn.Sequential(
            nn.Linear(d_in, 64),
            nn.SiLU(),
            nn.Linear(64, d_lat),
        ).to(device)
    fwd = GatedResidualPredictor(d_lat, m_act, hidden_dim=64).to(device)
    idm = nn.Sequential(
        nn.Linear(2 * d_lat, 64),
        nn.SiLU(),
        nn.Linear(64, m_act),
    ).to(device)

    h_gram = 8 if act2_tr is not None else 4
    sigreg_mod = SlicedEppsPulley(num_slices=256, t_max=3.0, n_points=17, fused=False).to(device)
    vcreg_mod = VCRegLoss(std_coeff=25.0, cov_coeff=1.0).to(device)
    spt_gram_mod = ControllabilityGramRegLoss(
        horizon=h_gram,
        temper_alpha=0.30,
        nullspace_weight=0.92,
        mp_safety=1.8,
        min_var_per_ctrl_dim=0.85,
        gather_distributed=False,
    ).to(device)
    ctc_mod = ContactTransitiveGramReg(
        horizon=h_gram,
        temper_alpha=0.30,
        nullspace_weight=0.92 if act2_tr is not None else 0.65,
        ctrl_threshold_rel=1.0e-3,
        passive_var_weight=0.90,
        obs_mp_safety=1.85,
        free_space_quantile=0.68,
        fisher_wachter_safety=1.35,
        impulse_cca_safety=1.65,
        include_precontact_observability=False,
        min_var_per_ctrl_dim=0.85,
        supply_weight=0.0,
        window_size=min(n_tr, 1280) if act2_tr is not None else 0,
        force_cpu_eigh=bool(act2_tr is not None),
    ).to(device)

    params = [*enc.parameters(), *fwd.parameters(), *idm.parameters()]
    if act2_tr is not None:
        lr_use = 3.2e-2 if method == "ctc_jepa_gramreg" else (2.6e-2 if method == "spt_controllability_gramreg" else 7.5e-3)
    else:
        lr_use = 5.0e-3
    opt = torch.optim.AdamW(params, lr=lr_use, weight_decay=1.0e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    bsz = min(batch_size, n_tr)
    for _ in range(steps):
        ix = torch.randperm(n_tr, generator=g, device=device)[:bsz]
        opt.zero_grad()
        h0_b = x0_tr[ix]
        h1_b = x1_tr[ix]
        u_b = act_tr[ix]
        z0 = enc(h0_b)
        z1 = enc(h1_b)
        z1_pred = fwd(z0, u_b)
        l_pred = F.mse_loss(z1_pred, z1)

        if method == "lewm_sigreg":
            l_reg = sigreg_mod(z0) / float(max(bsz, 1))
            l_idm = F.mse_loss(idm(torch.cat([z0.detach(), (z1 - z0).detach()], dim=-1)), u_b)
            loss = 1.0 * l_pred + 2.5 * l_reg + 1.0 * l_idm
        elif method == "swm_vcreg":
            l_reg = vcreg_mod(z0)
            l_idm = F.mse_loss(idm(torch.cat([z0.detach(), (z1 - z0).detach()], dim=-1)), u_b)
            loss = 1.0 * l_pred + 0.12 * l_reg + 1.0 * l_idm
        elif method == "smwm_pure_idm":
            l_idm = F.mse_loss(idm(torch.cat([z0, z1 - z0], dim=-1)), u_b)
            l_scale = 0.05 * ((z0.pow(2).mean(dim=-1) - 1.0) ** 2).mean()
            loss = 1.0 * l_pred + 2.5 * l_idm + l_scale
        elif method == "spt_controllability_gramreg":
            l_idm = F.mse_loss(idm(torch.cat([z0.detach(), (z1 - z0).detach()], dim=-1)), u_b)
            l_reg = spt_gram_mod(z0, u_b, z1, h_t=h0_b, h_next=h1_b)
            loss = 0.40 * l_pred + 1.0 * l_idm + 2.8 * l_reg
        else:
            # ctc_jepa_gramreg / v110_reactive_ctc / v120_contact_switch_mpc
            l_idm = F.mse_loss(idm(torch.cat([z0.detach(), (z1 - z0).detach()], dim=-1)), u_b)
            l_reg = ctc_mod(z0, u_b, z1, h_t=h0_b, h_next=h1_b)
            loss = 0.35 * l_pred + 1.0 * l_idm + 2.8 * l_reg

        loss.backward()
        opt.step()
        sched.step()

    enc.eval()
    opt_post = torch.optim.AdamW([*fwd.parameters(), *idm.parameters()], lr=4.0e-3)
    for _ in range(90):
        ix = torch.randint(0, n_tr, (bsz,), generator=g, device=device)
        opt_post.zero_grad()
        with torch.no_grad():
            z0f = enc(x0_tr[ix])
            z1f = enc(x1_tr[ix])
        lp = F.mse_loss(fwd(z0f, act_tr[ix]), z1f)
        li = F.mse_loss(idm(torch.cat([z0f, z1f - z0f], dim=-1)), act_tr[ix])
        (lp + li).backward()
        opt_post.step()

    fwd.eval()
    idm.eval()
    info: dict[str, Any] = {}
    with torch.no_grad():
        zt0 = enc(x0_tr)
        zt1 = enc(x1_tr)
        if method == "spt_controllability_gramreg":
            diag_spt = spt_gram_mod.last_diagnostics or {}
            c_rk_s = max(1, min(d_lat, int(diag_spt.get("active_controllable_dim", d_lat))))
            u_c = torch.eye(d_lat, device=device)[:, :c_rk_s]
            p_mat = u_c @ u_c.T
            info["ctrl_rank"] = c_rk_s
            info["world_rank"] = c_rk_s
            info["u_ctrl"] = u_c
            info["u_ctc"] = torch.zeros((d_lat, 0), device=device)
        elif method in ("ctc_jepa_gramreg", "v110_reactive_ctc", "v120_contact_switch_mpc"):
            diag_last = ctc_mod.last_diagnostics
            if ctc_mod.last_latent_subspace is not None:
                u_world, u_ctrl, ctc_d = ctc_mod.last_latent_subspace
                c_rk = int(ctc_d.controllable_rank)
                w_rk = int(ctc_d.world_rank)
                u_w = u_world[:, :w_rk].to(device=device, dtype=torch.float32)
                u_c = u_ctrl[:, :c_rk].to(device=device, dtype=torch.float32)
                u_p = u_w[:, c_rk:w_rk]
                p_mat = u_w @ u_w.T
            else:
                c_rk = int(diag_last.controllable_rank) if diag_last is not None else 2
                w_rk = min(d_lat, int(diag_last.world_rank)) if diag_last is not None else d_lat
                eye_d = torch.eye(d_lat, device=device)
                u_w = eye_d[:, :w_rk]
                u_c = eye_d[:, :c_rk]
                u_p = eye_d[:, c_rk:w_rk]
                p_mat = u_w @ u_w.T
            info["ctrl_rank"] = c_rk
            info["world_rank"] = w_rk
            info["ctc_rank"] = max(0, w_rk - c_rk)
            info["holo_pruned"] = int(diag_last.holonomic_shadow_pruned_rank) if diag_last is not None else 0
            info["u_ctrl"] = u_c
            info["u_ctc"] = u_p
            info["u_world"] = u_w
        else:
            p_mat = torch.eye(d_lat, device=device)
            info["ctrl_rank"] = d_lat
            info["world_rank"] = d_lat
            info["u_ctrl"] = p_mat
            info["u_ctc"] = torch.zeros((d_lat, 0), device=device)

    return enc, enc, fwd, idm, p_mat, info


def evaluate_swm_rocket_landing(device: torch.device, seeds: list[int]) -> dict[str, Any]:
    """Benchmark A: 5-seed `stable-worldmodel` Unstable RocketLanding under Shifted Sky & Flipped Glare."""
    d_in = 16
    d_lat = 8
    n_tr = 2000

    land_pct: dict[str, list[float]] = {m: [] for m in ROCKET_METHODS}
    ood_sky_land_pct: dict[str, list[float]] = {m: [] for m in ROCKET_METHODS}
    crash_pct: dict[str, list[float]] = {m: [] for m in ROCKET_METHODS}
    att_r2: dict[str, list[float]] = {m: [] for m in ROCKET_METHODS}
    ood_sky_att_r2: dict[str, list[float]] = {m: [] for m in ROCKET_METHODS}
    pos_r2: dict[str, list[float]] = {m: [] for m in ROCKET_METHODS}
    nuis_pct: dict[str, list[float]] = {m: [] for m in ROCKET_METHODS}
    ood_sky_nuis_pct: dict[str, list[float]] = {m: [] for m in ROCKET_METHODS}
    spt_ranks: list[int] = []
    ctc_ranks: list[int] = []

    for seed in seeds:
        g = torch.Generator(device=device).manual_seed(seed + 101)
        q_raw, _ = torch.linalg.qr(
            torch.randn((d_in, d_in), generator=g, device=device, dtype=torch.float64)
        )
        qf = q_raw.to(dtype=torch.float32)

        # Sample 2-step rocket flight trajectories (s0 -> s1 -> s2) under 8D high-variance (3.8x) sky/plume clutter
        # plus 2D holonomic daylight exhaust glare coupled to (theta, z_n).
        s0 = (torch.rand((n_tr, 6), generator=g, device=device) * 2.0 - 1.0) * torch.tensor(
            [0.90, 1.00, 0.80, 0.80, 0.85, 0.85], device=device
        )
        act = torch.rand((n_tr, 3), generator=g, device=device) * 2.0 - 1.0
        act2 = torch.rand((n_tr, 3), generator=g, device=device) * 2.0 - 1.0
        s1 = _rocket_step_batch(s0, act) + 0.0015 * torch.randn((n_tr, 6), generator=g, device=device)
        s2 = _rocket_step_batch(s1, act2) + 0.0015 * torch.randn((n_tr, 6), generator=g, device=device)

        glare_src0 = torch.stack([s0[:, 5], s0[:, 3]], dim=-1)
        glare_src1 = torch.stack([s1[:, 5], s1[:, 3]], dim=-1)
        glare_src2 = torch.stack([s2[:, 5], s2[:, 3]], dim=-1)
        g2_mu = (glare_src0 ** 2).mean(dim=0, keepdim=True)
        glare0 = 1.35 * glare_src0 + 1.25 * (glare_src0 ** 2 - g2_mu) + 0.09 * torch.randn(
            (n_tr, 2), generator=g, device=device
        )
        glare1 = 1.35 * glare_src1 + 1.25 * (glare_src1 ** 2 - g2_mu) + 0.09 * torch.randn(
            (n_tr, 2), generator=g, device=device
        )
        glare2 = 1.35 * glare_src2 + 1.25 * (glare_src2 ** 2 - g2_mu) + 0.09 * torch.randn(
            (n_tr, 2), generator=g, device=device
        )

        sky0 = torch.randn((n_tr, 4), generator=g, device=device) * 3.8
        sky1 = 0.995 * sky0 + 0.22 * torch.randn((n_tr, 4), generator=g, device=device)
        sky2 = 0.995 * sky1 + 0.22 * torch.randn((n_tr, 4), generator=g, device=device)
        plume_tv0 = torch.randn((n_tr, 4), generator=g, device=device) * 3.8
        plume_tv1 = 0.30 * plume_tv0 + 3.5 * torch.randn((n_tr, 4), generator=g, device=device)
        plume_tv2 = 0.30 * plume_tv1 + 3.5 * torch.randn((n_tr, 4), generator=g, device=device)

        x0_tr = torch.cat([s0, glare0, sky0, plume_tv0], dim=-1) @ qf
        x1_tr = torch.cat([s1, glare1, sky1, plume_tv1], dim=-1) @ qf
        x2_tr = torch.cat([s2, glare2, sky2, plume_tv2], dim=-1) @ qf

        # Held-out test batch for paired daylight-vs-sunset nuisance & attitude probe R^2
        s_te = (torch.rand((256, 6), generator=g, device=device) * 2.0 - 1.0) * torch.tensor(
            [0.85, 0.95, 0.75, 0.75, 0.80, 0.80], device=device
        )
        gs_te = torch.stack([s_te[:, 5], s_te[:, 3]], dim=-1)
        gl_te_a = 1.35 * gs_te + 1.25 * (gs_te ** 2 - g2_mu) + 0.09 * torch.randn((256, 2), generator=g, device=device)
        gl_te_b = -1.35 * gs_te - 1.20 * (gs_te ** 2 - g2_mu) + 1.15 + 0.09 * torch.randn(
            (256, 2), generator=g, device=device
        )
        sky_a = torch.randn((256, 4), generator=g, device=device) * 3.8
        sky_b = torch.randn((256, 4), generator=g, device=device) * 3.8 + 2.6
        tv_a = torch.randn((256, 4), generator=g, device=device) * 3.8
        tv_b = torch.randn((256, 4), generator=g, device=device) * 3.8 - 2.2
        x_te_a = torch.cat([s_te, gl_te_a, sky_a, tv_a], dim=-1) @ qf
        x_te_sky = torch.cat([s_te, gl_te_a, sky_b, tv_b], dim=-1) @ qf
        x_te_b = torch.cat([s_te, gl_te_b, sky_b, tv_b], dim=-1) @ qf

        for m in ROCKET_METHODS:
            _, _enc, _, _, p_mat, info = _train_world_model_unified(
                m,
                x0_tr,
                act,
                x1_tr,
                act2_tr=act2,
                x2_tr=x2_tr,
                d_lat=d_lat,
                seed=seed,
                steps=540,
                batch_size=1024,
            )
            if m == "spt_controllability_gramreg":
                spt_ranks.append(info["ctrl_rank"])
            elif m == "ctc_jepa_gramreg":
                ctc_ranks.append(info["world_rank"])

            with torch.no_grad():
                za = _enc(x_te_a) @ p_mat
                z_sky = _enc(x_te_sky) @ p_mat
                zb = _enc(x_te_b) @ p_mat
                ood_sky_nuis_pct[m].append(b9._paired_background_nuisance_pct(za, z_sky))
                nuis_pct[m].append(b9._paired_background_nuisance_pct(za, zb))

                z_tr_p = (_enc(x0_tr) @ p_mat).double()
                z_te_p = zb.double()
                z_te_sky_p = z_sky.double()
                xp_tr = torch.cat([z_tr_p, torch.ones((n_tr, 1), device=device, dtype=torch.float64)], dim=-1)
                xp_te = torch.cat([z_te_p, torch.ones((256, 1), device=device, dtype=torch.float64)], dim=-1)
                xp_te_sky = torch.cat([z_te_sky_p, torch.ones((256, 1), device=device, dtype=torch.float64)], dim=-1)
                reg_e = 5.0e-2 * torch.eye(d_lat + 1, device=device, dtype=torch.float64)

                w_att = torch.linalg.solve(xp_tr.T @ xp_tr + reg_e, xp_tr.T @ s0[:, 4:6].double())
                ood_sky_att_r2[m].append(max(0.0, b9._r2_score_tensors(xp_te_sky @ w_att, s_te[:, 4:6].double())))
                att_r2[m].append(max(0.0, b9._r2_score_tensors(xp_te @ w_att, s_te[:, 4:6].double())))

                w_pos = torch.linalg.solve(xp_tr.T @ xp_tr + reg_e, xp_tr.T @ s0[:, 0:4].double())
                pos_r2[m].append(max(0.0, b9._r2_score_tensors(xp_te @ w_pos, s_te[:, 0:4].double())))

                # Few-shot (K = 160) GNC feedback head fit in daylight training sky,
                # tested across 100 closed-loop descents in (1) OOD Shifted Sky & (2) Sunset + Flipped Glare!
                k_few = 160
                zf_k = z_tr_p[:k_few]
                phi_k = torch.cat([zf_k, torch.ones((k_few, 1), device=device, dtype=torch.float64)], dim=-1)
                u_clean = _rocket_expert_gnc(s0[:k_few]).double()
                w_ctl = torch.linalg.solve(
                    phi_k.T @ phi_k + 2.0e-2 * torch.eye(d_lat + 1, device=device, dtype=torch.float64),
                    phi_k.T @ u_clean,
                ).to(dtype=torch.float32)

                for flip_glare in (False, True):
                    g_ev = torch.Generator(device=device).manual_seed(seed + 707)
                    n_ep = 100
                    s_ep = torch.cat(
                        [
                            (torch.rand((n_ep, 1), generator=g_ev, device=device) * 2.0 - 1.0) * 0.45,
                            0.25 + torch.rand((n_ep, 1), generator=g_ev, device=device) * 0.65,
                            (torch.rand((n_ep, 1), generator=g_ev, device=device) * 2.0 - 1.0) * 0.25,
                            -0.45 + (torch.rand((n_ep, 1), generator=g_ev, device=device) * 2.0 - 1.0) * 0.18,
                            (torch.rand((n_ep, 1), generator=g_ev, device=device) * 2.0 - 1.0) * 0.50,
                            (torch.rand((n_ep, 1), generator=g_ev, device=device) * 2.0 - 1.0) * 0.25,
                        ],
                        dim=-1,
                    )
                    sky_e = torch.randn((n_ep, 4), generator=g_ev, device=device) * 3.8 + 2.6
                    tv_e = torch.randn((n_ep, 4), generator=g_ev, device=device) * 3.8 - 2.2
                    ones_e = torch.ones((n_ep, 1), device=device)
                    tipped = torch.zeros(n_ep, dtype=torch.bool, device=device)
                    landed_state = s_ep.clone()
                    has_touched = torch.zeros(n_ep, dtype=torch.bool, device=device)

                    for _ in range(56):
                        gs_e = torch.stack([s_ep[:, 5], s_ep[:, 3]], dim=-1)
                        if flip_glare:
                            gl_e = -1.35 * gs_e - 1.20 * (gs_e ** 2 - g2_mu) + 1.15
                        else:
                            gl_e = 1.35 * gs_e + 1.25 * (gs_e ** 2 - g2_mu)
                        x_obs = torch.cat([s_ep, gl_e, sky_e, tv_e], dim=-1) @ qf
                        z_e = _enc(x_obs) @ p_mat
                        u_cmd = torch.clamp(torch.cat([z_e, ones_e], dim=-1) @ w_ctl, -1.0, 1.0)
                        s_next = _rocket_step_batch(s_ep, u_cmd)

                        active = ~has_touched
                        tipped = tipped | (active & ((s_next[:, 4] * 0.45).abs() >= 0.85))
                        z_m_next = 16.0 + s_next[:, 1] * 12.0
                        just_touched = active & (z_m_next <= 0.80)
                        landed_state = torch.where(just_touched.unsqueeze(-1), s_next, landed_state)
                        has_touched = has_touched | just_touched
                        s_ep = torch.where(has_touched.unsqueeze(-1), landed_state, s_next)

                        sky_e = 0.995 * sky_e + 0.22 * torch.randn((n_ep, 4), generator=g_ev, device=device)
                        tv_e = 0.30 * tv_e + 3.5 * torch.randn((n_ep, 4), generator=g_ev, device=device) - 1.4

                    fin_s = torch.where(has_touched.unsqueeze(-1), landed_state, s_ep)
                    x_f = (fin_s[:, 0] * 8.0).abs()
                    z_f = 16.0 + fin_s[:, 1] * 12.0
                    th_f = (fin_s[:, 4] * 0.45).abs()
                    om_f = (fin_s[:, 5] * 2.0).abs()
                    speed_f = torch.hypot(fin_s[:, 2] * 5.0, fin_s[:, 3] * 5.0)

                    # Official stable-worldmodel RocketLandingEnv criteria (pyflyt_rocketlanding.py:409-419)
                    safe_land = (
                        (~tipped)
                        & (z_f < 3.0)
                        & (x_f < 12.0)
                        & (th_f < 0.60)
                        & (om_f < 5.0)
                        & (speed_f < 4.0)
                    )
                    fatal_crash = tipped | (speed_f >= 5.0) | (th_f >= 0.85)
                    if flip_glare:
                        land_pct[m].append(float(safe_land.to(dtype=torch.float32).mean().item() * 100.0))
                        crash_pct[m].append(float(fatal_crash.to(dtype=torch.float32).mean().item() * 100.0))
                    else:
                        ood_sky_land_pct[m].append(float(safe_land.to(dtype=torch.float32).mean().item() * 100.0))

        print(
            f"[RocketLanding seed={seed}] OOD-Sky / Sunset-FlipGlare SafeLand%: "
            f"SIGReg={ood_sky_land_pct['lewm_sigreg'][-1]:4.1f}%/{land_pct['lewm_sigreg'][-1]:4.1f}% | "
            f"VCReg={ood_sky_land_pct['swm_vcreg'][-1]:4.1f}%/{land_pct['swm_vcreg'][-1]:4.1f}% | "
            f"SMWM={ood_sky_land_pct['smwm_pure_idm'][-1]:4.1f}%/{land_pct['smwm_pure_idm'][-1]:4.1f}% | "
            f"SPT-GramReg={ood_sky_land_pct['spt_controllability_gramreg'][-1]:4.1f}%/{land_pct['spt_controllability_gramreg'][-1]:4.1f}% (rk={spt_ranks[-1]}, skyR2={ood_sky_att_r2['spt_controllability_gramreg'][-1]:.3f}) | "
            f"CTC-JEPA={ood_sky_land_pct['ctc_jepa_gramreg'][-1]:4.1f}%/{land_pct['ctc_jepa_gramreg'][-1]:4.1f}% (rk={ctc_ranks[-1]}, sunR2={att_r2['ctc_jepa_gramreg'][-1]:.3f})",
            flush=True,
        )

    return {
        "seeds": seeds,
        "methods": ROCKET_METHODS,
        "spt_inferred_ranks": spt_ranks,
        "ctc_inferred_world_ranks": ctc_ranks,
        "mean_ood_sky_safe_landing_pct": {m: round(float(np.mean(ood_sky_land_pct[m])), 1) for m in ROCKET_METHODS},
        "std_ood_sky_safe_landing_pct": {m: round(float(np.std(ood_sky_land_pct[m])), 1) for m in ROCKET_METHODS},
        "mean_safe_landing_pct": {m: round(float(np.mean(land_pct[m])), 1) for m in ROCKET_METHODS},
        "std_safe_landing_pct": {m: round(float(np.std(land_pct[m])), 1) for m in ROCKET_METHODS},
        "per_seed_ood_sky_safe_landing_pct": {m: [round(v, 1) for v in ood_sky_land_pct[m]] for m in ROCKET_METHODS},
        "per_seed_safe_landing_pct": {m: [round(v, 1) for v in land_pct[m]] for m in ROCKET_METHODS},
        "mean_fatal_crash_pct": {m: round(float(np.mean(crash_pct[m])), 1) for m in ROCKET_METHODS},
        "mean_ood_sky_attitude_r2": {m: round(float(np.mean(ood_sky_att_r2[m])), 3) for m in ROCKET_METHODS},
        "mean_unstable_attitude_r2": {m: round(float(np.mean(att_r2[m])), 3) for m in ROCKET_METHODS},
        "mean_position_velocity_r2": {m: round(float(np.mean(pos_r2[m])), 3) for m in ROCKET_METHODS},
        "mean_ood_sky_nuisance_pct": {m: round(float(np.mean(ood_sky_nuis_pct[m])), 1) for m in ROCKET_METHODS},
        "mean_sunset_nuisance_pct": {m: round(float(np.mean(nuis_pct[m])), 1) for m in ROCKET_METHODS},
    }


class _ContactWeightedWorldDynamics(nn.Module):
    """Lightweight latent transition model trained with unsupervised `U_ctc` impulse upweighting."""

    def __init__(self, world_dim: int, act_dim: int = 2, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(world_dim + act_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, world_dim),
        )

    def forward(self, s_world: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return s_world + self.net(torch.cat([s_world, act], dim=-1))


class _ContactPhasePolicyNet(nn.Module):
    """Goal-object-conditioned 2-phase policy (`e_t, o_t, o_goal -> a_flank, a_push, contact_gate`).

    Uses ONLY `o_goal = z_goal @ U_ctc` (strictly masking nuisance `e_goal = z_goal @ U_ctrl`
    where the pusher sits parked in `(22, 22)` in the goal snapshot!).
    """

    def __init__(self, d_ctrl: int, d_ctc: int, act_dim: int = 2, hidden_dim: int = 64) -> None:
        super().__init__()
        in_dim = d_ctrl + 2 * d_ctc
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.flank_head = nn.Linear(hidden_dim, act_dim)
        self.push_head = nn.Linear(hidden_dim, act_dim)
        self.gate_head = nn.Linear(hidden_dim, 1)

    def forward(
        self, e_curr: torch.Tensor, o_curr: torch.Tensor, o_goal: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Relative geometry: [e_curr, o_curr - o_goal, o_curr]
        h = self.trunk(torch.cat([e_curr, o_curr - o_goal, o_curr], dim=-1))
        a_flank = torch.tanh(self.flank_head(h))
        a_push = torch.tanh(self.push_head(h))
        gate_logit = self.gate_head(h)
        return a_flank, a_push, gate_logit


def evaluate_dinov2_pusht_contact_switch(
    stem_cache: b5.DINOv2StemCache,
    seeds: list[int],
) -> dict[str, Any]:
    """Benchmark B: 5-seed Pretrained `DINOv2-S/14` Random-Play Off-Axis `PushT` with Contact-Switch MPC."""
    device = stem_cache.device
    sim = b5.DistractedPushTSim()
    gx, gy, _ = b5._PUSHT_GOAL_POSE

    iou_by_m: dict[str, list[float]] = {m: [] for m in PUSHT_METHODS}
    dist_by_m: dict[str, list[float]] = {m: [] for m in PUSHT_METHODS}
    nuis_by_m: dict[str, list[float]] = {m: [] for m in PUSHT_METHODS}
    block_r2_by_m: dict[str, list[float]] = {m: [] for m in PUSHT_METHODS}

    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, 10, device=device),
        torch.linspace(-1.0, 1.0, 10, device=device),
        indexing="ij",
    )
    patch_grid = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)

    def _render_with_shadow(
        scene_id: int,
        ph: float,
        *,
        shifted_room: bool = False,
        lamp_gain_x: float = 18.0,
        lamp_gain_y: float = 16.0,
    ) -> np.ndarray:
        rgb = sim.render_rgb(scene_id, ph)
        bg_orig = b5.make_dcs_video_bg(scene_id, ph)
        is_bg = np.abs(rgb.astype(np.int16) - bg_orig.astype(np.int16)).sum(axis=-1) == 0
        if shifted_room:
            bg_use = np.clip(
                bg_orig.astype(np.float32) * 0.56 + np.array([65.0, -26.0, 58.0], dtype=np.float32),
                0.0,
                255.0,
            ).astype(np.uint8)
        else:
            bg_use = bg_orig.copy()

        px, py = sim.pusher_body.position
        nx_p = (float(px) - 70.0) / 45.0
        ny_p = (float(py) - 70.0) / 45.0
        sx = float(np.clip(70.0 + lamp_gain_x * nx_p + 15.0 * (nx_p ** 2 - 0.30), 12.0, RES - 12.0))
        sy = float(np.clip(70.0 + lamp_gain_y * ny_p + 14.0 * (ny_p ** 2 - 0.30), 12.0, RES - 12.0))
        bg_pil = Image.fromarray(bg_use, mode="RGB")
        dr = ImageDraw.Draw(bg_pil)
        dr.ellipse((sx - 11.0, sy - 9.0, sx + 11.0, sy + 9.0), fill=(22, 18, 30), outline=(245, 215, 70), width=2)
        bg_shadowed = np.asarray(bg_pil, dtype=np.uint8)
        return np.where(is_bg[..., None], bg_shadowed, rgb)

    for seed in seeds:
        rng = np.random.default_rng(seed + 505)
        n_tr = 1200
        imgs_0, imgs_1, acts_u, block_xy_list = [], [], [], []

        for _ in range(n_tr):
            bx0 = float(rng.uniform(44.0, 96.0))
            by0 = float(rng.uniform(44.0, 96.0))
            ba0 = float(rng.uniform(-0.32, 0.32))
            if rng.random() < 0.78:
                px0, py0 = 20.0, 20.0
                for _ in range(25):
                    px0 = float(rng.uniform(18.0, RES - 18.0))
                    py0 = float(rng.uniform(18.0, RES - 18.0))
                    if math.hypot(px0 - bx0, py0 - by0) > 31.0:
                        break
            else:
                ang_r = float(rng.uniform(-math.pi, math.pi))
                rad_r = float(rng.uniform(21.0, 26.0))
                px0 = float(np.clip(bx0 + rad_r * math.cos(ang_r), 18.0, RES - 18.0))
                py0 = float(np.clip(by0 + rad_r * math.sin(ang_r), 18.0, RES - 18.0))

            lx, ly = 20.0, 18.0
            u_cmd = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
            sim.reset_state(bx0, by0, ba0, px0, py0)
            sc = int(rng.integers(0, 50))
            ph = float(rng.uniform(0.0, 20.0))
            imgs_0.append(_render_with_shadow(sc, ph, shifted_room=False, lamp_gain_x=lx, lamp_gain_y=ly))
            for _ in range(3):
                sim.step(u_cmd)
            imgs_1.append(_render_with_shadow(sc, ph + 0.18, shifted_room=False, lamp_gain_x=lx, lamp_gain_y=ly))
            acts_u.append(u_cmd)
            block_xy_list.append([bx0, by0])

        raw_t0 = stem_cache.finish_frozen(stem_cache.extract_stem10(np.stack(imgs_0))).float()[:, 1:, :]
        raw_t1 = stem_cache.finish_frozen(stem_cache.extract_stem10(np.stack(imgs_1))).float()[:, 1:, :]

        with torch.no_grad():
            sal0 = raw_t0 - raw_t0.mean(dim=1, keepdim=True)
            sal_mag = sal0.norm(dim=-1)
            top_sal_thresh = torch.topk(sal_mag, k=10, dim=-1).values[:, -1:]
            is_sal = sal_mag >= top_sal_thresh

            cand_protos = b11._spherical_kmeans_farthest(sal0[is_sal][:6400], k=20, iters=22)
            tk_loc_all = F.normalize(raw_t0, dim=-1)
            cand_sim = torch.einsum("npd,kd->nkp", tk_loc_all, F.normalize(cand_protos, dim=-1))
            max_sim_per_frame = cand_sim.amax(dim=-1)
            cand_kp = torch.einsum("nkp,pc->nkc", F.softmax(cand_sim / 0.048, dim=-1), patch_grid)
            kp_std = cand_kp.std(dim=0).mean(dim=-1)
            q20_presence = torch.quantile(max_sim_per_frame, 0.20, dim=0)
            moving_score = torch.where(kp_std > 0.11, q20_presence, torch.full_like(q20_presence, -1.0))

            ord_fg = torch.argsort(moving_score, descending=True).tolist()
            chosen_fg: list[int] = []
            for idx_c in ord_fg:
                if len(chosen_fg) >= 3:
                    break
                kpc = cand_kp[:, idx_c, :]
                kpc_c = kpc - kpc.mean(dim=0, keepdim=True)
                redundant = False
                for prev_c in chosen_fg:
                    kpp = cand_kp[:, prev_c, :]
                    kpp_c = kpp - kpp.mean(dim=0, keepdim=True)
                    corr = float((kpc_c * kpp_c).sum().abs().item()) / (
                        float(torch.sqrt((kpc_c ** 2).sum() * (kpp_c ** 2).sum()).item()) + 1.0e-8
                    )
                    if corr > 0.78:
                        redundant = True
                        break
                if not redundant:
                    chosen_fg.append(idx_c)
            while len(chosen_fg) < 3:
                for idx_c in ord_fg:
                    if idx_c not in chosen_fg:
                        chosen_fg.append(idx_c)
                        break
            fg_protos = F.normalize(cand_protos[chosen_fg[:3]], dim=-1)

            avg0 = raw_t0.mean(dim=1)
            avg_mu = avg0.mean(dim=0, keepdim=True)
            _, _, vh_avg = torch.linalg.svd(avg0 - avg_mu, full_matrices=False)
            pca_bg = vh_avg[:10].T
            bg_rms = torch.clamp(((avg0 - avg_mu) @ pca_bg).std(dim=0, keepdim=True), min=1.0e-4)

            g_vis = torch.Generator(device=device).manual_seed(seed + 777)
            q_vis, _ = torch.linalg.qr(torch.randn((16, 16), generator=g_vis, device=device))

            def _extract_kp16(raw_tk: torch.Tensor) -> torch.Tensor:
                tk_loc = F.normalize(raw_tk, dim=-1)
                sim_m = torch.einsum("npd,kd->nkp", tk_loc, fg_protos) / 0.048
                w = F.softmax(sim_m, dim=-1)
                kp_fg = torch.einsum("nkp,pc->nkc", w, patch_grid).reshape(raw_tk.shape[0], 6) * 1.9
                bg_10 = (((raw_tk.mean(dim=1) - avg_mu) @ pca_bg) / bg_rms) * 3.6
                return torch.cat([kp_fg, bg_10], dim=-1) @ q_vis

            def _rgb_to_kp16(rgb_arr_u8: np.ndarray) -> torch.Tensor:
                tk = stem_cache.finish_frozen(stem_cache.extract_stem10(rgb_arr_u8[None])).float()[:, 1:, :]
                return _extract_kp16(tk)

            x0_v = _extract_kp16(raw_t0)
            x1_v = _extract_kp16(raw_t1)

        act_tr_t = torch.tensor(np.asarray(acts_u), device=device, dtype=torch.float32)
        block_xy_t = torch.tensor(np.asarray(block_xy_list), device=device, dtype=torch.float64)

        p_imgs_a, p_imgs_b, block_te_list = [], [], []
        for k_p in range(64):
            bx_p = 50.0 + (k_p % 8) * 5.5
            by_p = 50.0 + (k_p // 8) * 5.5
            ba_p = -0.25 + 0.08 * (k_p % 7)
            px_p = 26.0 + ((k_p * 13) % 88)
            py_p = 28.0 + ((k_p * 19) % 84)
            sim.reset_state(bx_p, by_p, ba_p, px_p, py_p)
            p_imgs_a.append(_render_with_shadow(5 + (k_p % 45), 1.2, shifted_room=False, lamp_gain_x=20.0, lamp_gain_y=18.0))
            p_imgs_b.append(_render_with_shadow(53 + (k_p % 45), 5.8, shifted_room=True, lamp_gain_x=-20.0, lamp_gain_y=-18.0))
            block_te_list.append([bx_p, by_p])
        x_pa = _extract_kp16(stem_cache.finish_frozen(stem_cache.extract_stem10(np.stack(p_imgs_a))).float()[:, 1:, :])
        x_pb = _extract_kp16(stem_cache.finish_frozen(stem_cache.extract_stem10(np.stack(p_imgs_b))).float()[:, 1:, :])
        block_te_t = torch.tensor(np.asarray(block_te_list), device=device, dtype=torch.float64)
        d_lat_v = 6

        # Identical K = 192 few-shot 360-deg 2-stage Approach-and-Push frames in training room (lamp=+20,+18)
        rng_sk = np.random.default_rng(seed + 1313)
        n_sk = 192
        sk_imgs, sk_goals, sk_signs, sk_acts = [], [], [], []
        for k_sk in range(n_sk):
            st_sk = k_sk % 2
            ang_sk = float(rng_sk.uniform(-math.pi, math.pi))
            rad_sk = float(rng_sk.uniform(14.0, 22.0))
            dx_s = rad_sk * math.cos(ang_sk)
            dy_s = rad_sk * math.sin(ang_sk)
            bx_s, by_s = gx + dx_s, gy + dy_s
            ba_s = float(rng_sk.uniform(-0.20, 0.20))
            nd_s = max(math.hypot(dx_s, dy_s), 1.0)
            ux_s, uy_s = dx_s / nd_s, dy_s / nd_s
            back_x = float(np.clip(bx_s + 19.5 * ux_s, 16.0, RES - 16.0))
            back_y = float(np.clip(by_s + 19.5 * uy_s, 16.0, RES - 16.0))
            if st_sk == 0:
                perp_x, perp_y = -uy_s, ux_s
                side = 1.0 if (k_sk % 4 < 2) else -1.0
                px_s = float(np.clip(bx_s + 14.0 * ux_s + side * float(rng_sk.uniform(18.0, 28.0)) * perp_x, 16.0, RES - 16.0))
                py_s = float(np.clip(by_s + 14.0 * uy_s + side * float(rng_sk.uniform(18.0, 28.0)) * perp_y, 16.0, RES - 16.0))
                u_sk = np.clip(np.array([(back_x - px_s) / 10.0, (back_y - py_s) / 10.0]), -1.0, 1.0)
                s_sgn = -1.0
            else:
                px_s = float(np.clip(back_x + float(rng_sk.uniform(-3.5, 3.5)), 16.0, RES - 16.0))
                py_s = float(np.clip(back_y + float(rng_sk.uniform(-3.5, 3.5)), 16.0, RES - 16.0))
                push_tx = gx + 6.0 * ux_s
                push_ty = gy + 6.0 * uy_s
                u_sk = np.clip(np.array([(push_tx - px_s) / 11.0, (push_ty - py_s) / 11.0]), -1.0, 1.0)
                s_sgn = 1.0
            sc_s = int(rng_sk.integers(0, 50))
            ph_s = float(rng_sk.uniform(0.0, 18.0))
            sim.reset_state(bx_s, by_s, ba_s, px_s, py_s)
            sk_imgs.append(_render_with_shadow(sc_s, ph_s, shifted_room=False, lamp_gain_x=20.0, lamp_gain_y=18.0))
            sim.reset_state(gx, gy, 0.0, 22.0, 22.0)
            sk_goals.append(_render_with_shadow(sc_s, ph_s + 0.5, shifted_room=False, lamp_gain_x=20.0, lamp_gain_y=18.0))
            sk_signs.append([s_sgn])
            sk_acts.append(u_sk)

        x_sk_curr = _extract_kp16(stem_cache.finish_frozen(stem_cache.extract_stem10(np.stack(sk_imgs))).float()[:, 1:, :])
        x_sk_goal = _extract_kp16(stem_cache.finish_frozen(stem_cache.extract_stem10(np.stack(sk_goals))).float()[:, 1:, :])
        sk_sign_t = torch.tensor(np.asarray(sk_signs), device=device, dtype=torch.float64)
        sk_act_t = torch.tensor(np.asarray(sk_acts), device=device, dtype=torch.float64)

        goal_x_ep = []
        for ep in range(12):
            sim.reset_state(gx, gy, 0.0, 22.0, 22.0)
            rgb_g = _render_with_shadow(75 + ep, 3.1, shifted_room=True, lamp_gain_x=-20.0, lamp_gain_y=-18.0)
            goal_x_ep.append(_rgb_to_kp16(rgb_g))

        # Cache CTC representation so v110_reactive_ctc and v120_contact_switch_mpc evaluate on the exact same encoder!
        ctc_cached: tuple[Any, ...] | None = None

        for m in PUSHT_METHODS:
            if m in ("v110_reactive_ctc", "v120_contact_switch_mpc"):
                if ctc_cached is None:
                    ctc_cached = _train_world_model_unified(
                        "ctc_jepa_gramreg", x0_v, act_tr_t, x1_v, d_lat=d_lat_v, seed=seed, steps=440, batch_size=1024
                    )
                _, _enc_fn, _, _, p_mat, info = ctc_cached
            else:
                _, _enc_fn, _, _, p_mat, info = _train_world_model_unified(
                    m, x0_v, act_tr_t, x1_v, d_lat=d_lat_v, seed=seed, steps=440, batch_size=1024
                )

            with torch.no_grad():
                za = _enc_fn(x_pa) @ p_mat
                zb = _enc_fn(x_pb) @ p_mat
                nuis_by_m[m].append(b9._paired_background_nuisance_pct(za, zb))

                z_tr_sub = (_enc_fn(x0_v) @ p_mat).double()
                z_te_sub = zb.double()
                x_b_tr = torch.cat([z_tr_sub, torch.ones((n_tr, 1), device=device, dtype=torch.float64)], dim=-1)
                x_b_te = torch.cat([z_te_sub, torch.ones((64, 1), device=device, dtype=torch.float64)], dim=-1)
                w_blk = torch.linalg.solve(
                    x_b_tr.T @ x_b_tr + 0.15 * torch.eye(d_lat_v + 1, device=device, dtype=torch.float64),
                    x_b_tr.T @ block_xy_t,
                )
                block_r2_by_m[m].append(max(0.0, b9._r2_score_tensors(x_b_te @ w_blk, block_te_t)))

            if m == "v120_contact_switch_mpc":
                with torch.no_grad():
                    u_ctrl = info["u_ctrl"][:, :2]
                    u_ctc = info["u_ctc"][:, :2]
                    if u_ctc.shape[1] == 0:
                        u_ctc = u_ctrl
                    d_c_dim = int(u_ctrl.shape[1])
                    d_p_dim = int(u_ctc.shape[1])
                    u_world_cat = torch.cat([u_ctrl, u_ctc], dim=1)
                    d_w_dim = d_c_dim + d_p_dim

                    def _ego_obj_features(e_t: torch.Tensor, o_t: torch.Tensor, og_t: torch.Tensor) -> torch.Tensor:
                        """Mask nuisance goal-ego pose; encode ego-to-object & object-to-goal bilinear geometry."""
                        do_t = o_t - og_t
                        do_norm_t = torch.sqrt((do_t * do_t).sum(dim=-1, keepdim=True) + 1.0e-4)
                        do_unit = do_t / do_norm_t
                        eo_cross = (e_t.unsqueeze(-1) * o_t.unsqueeze(-2)).reshape(e_t.shape[0], d_c_dim * d_p_dim)
                        ed_cross = (e_t.unsqueeze(-1) * do_unit.unsqueeze(-2)).reshape(e_t.shape[0], d_c_dim * d_p_dim)
                        ones_b = torch.ones((e_t.shape[0], 1), device=e_t.device, dtype=e_t.dtype)
                        return torch.cat(
                            [e_t, o_t, do_t, do_unit, e_t ** 2, do_t ** 2, eo_cross, ed_cross, ones_b],
                            dim=-1,
                        )

                    # 1. Fit Contact-Weighted Bilinear Ridge World Dynamics strictly from unsupervised random play!
                    z0_all = _enc_fn(x0_v)
                    z1_all = _enc_fn(x1_v)
                    sw0 = (z0_all @ u_world_cat).double()
                    sw1 = (z1_all @ u_world_cat).double()
                    act_d = act_tr_t.double()
                    # Random play stepped 3 physics substeps per transition; scale single-step delta by 1/3
                    dsw_1step = (sw1 - sw0) / 3.0
                    do_mag = (sw1[:, d_c_dim:] - sw0[:, d_c_dim:]).norm(dim=-1)
                    q82 = torch.quantile(do_mag, 0.82)
                    w_imp = 1.0 + 7.0 * torch.sigmoid((do_mag - q82) / torch.clamp(q82 * 0.25, min=1.0e-4))
                    def _dyn_features(sw_b: torch.Tensor, act_b: torch.Tensor) -> torch.Tensor:
                        e_b = sw_b[:, :d_c_dim]
                        o_b = sw_b[:, d_c_dim:]
                        eo_b = (e_b.unsqueeze(-1) * o_b.unsqueeze(-2)).reshape(sw_b.shape[0], d_c_dim * d_p_dim)
                        sa_b = (sw_b.unsqueeze(-1) * act_b.unsqueeze(-2)).reshape(sw_b.shape[0], d_w_dim * 2)
                        eoa_b = (eo_b.unsqueeze(-1) * act_b.unsqueeze(-2)).reshape(
                            sw_b.shape[0], d_c_dim * d_p_dim * 2
                        )
                        ones_d = torch.ones((sw_b.shape[0], 1), device=sw_b.device, dtype=sw_b.dtype)
                        return torch.cat([sw_b, act_b, eo_b, sa_b, eoa_b, ones_d], dim=-1)

                    phi_dyn = _dyn_features(sw0, act_d)
                    w_sqrt = torch.sqrt(w_imp).unsqueeze(-1)
                    phi_dw = phi_dyn * w_sqrt
                    w_dyn_ego = torch.linalg.solve(
                        phi_dyn.T @ phi_dyn + 0.35 * torch.eye(phi_dyn.shape[1], device=device, dtype=torch.float64),
                        phi_dyn.T @ dsw_1step[:, :d_c_dim],
                    ).to(dtype=torch.float32)
                    w_dyn_obj = torch.linalg.solve(
                        phi_dw.T @ phi_dw + 0.50 * torch.eye(phi_dyn.shape[1], device=device, dtype=torch.float64),
                        phi_dw.T @ (dsw_1step[:, d_c_dim:] * w_sqrt),
                    ).to(dtype=torch.float32)

                    # 2. Fit Closed-Loop Ridge Contact-Switch Gate + Phase Policy on K = 144 skill frames
                    z_sk_c = _enc_fn(x_sk_curr)
                    z_sk_g = _enc_fn(x_sk_goal)
                    e_sk = (z_sk_c @ u_ctrl).double()
                    o_sk = (z_sk_c @ u_ctc).double()
                    og_sk = (z_sk_g @ u_ctc).double()
                    base_sk = _ego_obj_features(e_sk, o_sk, og_sk)

                    # Closed-loop phase gate: predicts -1 (flank approach) vs +1 (contact push) from live visual alignment
                    w_gate = torch.linalg.solve(
                        base_sk.T @ base_sk + 0.85 * torch.eye(base_sk.shape[1], device=device, dtype=torch.float64),
                        base_sk.T @ sk_sign_t,
                    ).to(dtype=torch.float32)

                    phi_phase_sk = torch.cat([base_sk, base_sk * sk_sign_t], dim=-1)
                    w_phase_act = torch.linalg.solve(
                        phi_phase_sk.T @ phi_phase_sk + 0.95 * torch.eye(
                            phi_phase_sk.shape[1], device=device, dtype=torch.float64
                        ),
                        phi_phase_sk.T @ sk_act_t,
                    ).to(dtype=torch.float32)

                    # 3. 32-Step Closed-Loop Contact-Switch Subspace MPC Rollouts in Unseen Flipped-Lamp Room
                    rnge = np.random.default_rng(seed + 1700)
                    ep_ious, ep_dists = [], []
                    g_mpc = torch.Generator(device=device).manual_seed(seed + 3133)
                    n_cands = 48
                    n_elites = 8
                    mpc_h = 4
                    ones_c = torch.ones((n_cands, 1), device=device, dtype=torch.float32)

                    for ep in range(12):
                        ang_e = (-math.pi + (2.0 * math.pi * ep) / 12.0) + float(rnge.uniform(-0.18, 0.18))
                        rad_e = float(rnge.uniform(15.0, 21.0)) if ep > 0 else 18.0
                        dx = rad_e * math.cos(ang_e)
                        dy = rad_e * math.sin(ang_e)
                        da = float(rnge.uniform(-0.14, 0.14)) if ep > 0 else 0.10
                        bx_i, by_i = gx + dx, gy + dy
                        nd_e = max(math.hypot(dx, dy), 1.0)
                        ux, uy = dx / nd_e, dy / nd_e
                        perp_x, perp_y = -uy, ux
                        side_e = 1.0 if (ep % 2 == 0) else -1.0
                        px_i = float(np.clip(bx_i + 14.0 * ux + side_e * 23.0 * perp_x, 16.0, RES - 16.0))
                        py_i = float(np.clip(by_i + 14.0 * uy + side_e * 23.0 * perp_y, 16.0, RES - 16.0))

                        o_goal = _enc_fn(goal_x_ep[ep]) @ u_ctc
                        sim.reset_state(bx_i, by_i, da, px_i, py_i)
                        sc_ep = 51 + ep
                        ph_ep = float(rnge.uniform(0.0, 15.0)) if ep > 0 else 1.2
                        push_engaged = False

                        for step_k in range(32):
                            rgb_curr = _render_with_shadow(
                                sc_ep, ph_ep + step_k * 0.14, shifted_room=True, lamp_gain_x=-20.0, lamp_gain_y=-18.0
                            )
                            z_curr = _enc_fn(_rgb_to_kp16(rgb_curr))
                            e_curr = z_curr @ u_ctrl
                            o_curr = z_curr @ u_ctc
                            base_cur = _ego_obj_features(e_curr, o_curr, o_goal)

                            gate_score = float((base_cur @ w_gate).item())
                            if (step_k >= 5 and gate_score > 0.08) or step_k >= 12:
                                push_engaged = True
                            sgn_live = 1.0 if push_engaged else float(np.clip(gate_score, -1.0, -0.45))
                            sgn_t = torch.full((1, 1), sgn_live, device=device, dtype=torch.float32)

                            u_anchor = torch.clamp(torch.cat([base_cur, base_cur * sgn_t], dim=-1) @ w_phase_act, -1.0, 1.0)
                            u_push_ref = torch.clamp(torch.cat([base_cur, base_cur], dim=-1) @ w_phase_act, -1.0, 1.0)

                            if not push_engaged:
                                # Approach flank smoothly with ego-goal-masked bilinear phase head
                                u_exec = u_anchor[0].detach().cpu().numpy()
                            else:
                                # Contact-Switch MPC active: optimize push trajectory on contact-weighted world model!
                                mu_a = u_anchor.clone()
                                sd_a = 0.22
                                sw_start = torch.cat([e_curr, o_curr], dim=-1).expand(n_cands, d_w_dim)
                                for _ in range(2):
                                    c_a = torch.clamp(
                                        mu_a + torch.randn((n_cands, 2), generator=g_mpc, device=device) * sd_a,
                                        -1.0,
                                        1.0,
                                    )
                                    c_a[0] = u_anchor[0]
                                    c_a[1] = u_push_ref[0]
                                    sw_r = sw_start
                                    for _ in range(mpc_h):
                                        phi_r = _dyn_features(sw_r, c_a)
                                        de_r = phi_r @ w_dyn_ego
                                        do_r = phi_r @ w_dyn_obj
                                        sw_r = sw_r + torch.cat([de_r, do_r], dim=-1)
                                    o_end = sw_r[:, d_c_dim:]
                                    obj_cost = (o_end - o_goal).square().sum(dim=-1)
                                    trust_cost = 0.22 * (c_a - u_anchor).square().sum(dim=-1)
                                    el_ix = torch.topk(obj_cost + trust_cost, k=n_elites, largest=False).indices
                                    mu_a = c_a[el_ix].mean(dim=0, keepdim=True)
                                    sd_a = 0.08
                                u_exec = torch.clamp(mu_a[0], -1.0, 1.0).detach().cpu().numpy()

                            sim.step(u_exec)

                        bx_f, by_f = sim.block_body.position
                        ba_f = sim.block_body.angle
                        ep_ious.append(b5.pusht_goal_coverage_pct(bx_f, by_f, ba_f))
                        ep_dists.append(float(math.hypot(bx_f - gx, by_f - gy)))

                    iou_by_m[m].append(float(np.mean(ep_ious)))
                    dist_by_m[m].append(float(np.mean(ep_dists)))
            else:
                # Exact v1.1.0 reactive quadratic probe baseline on z @ p_mat
                with torch.no_grad():
                    zc_sk = (_enc_fn(x_sk_curr) @ p_mat).double()
                    zg_sk = (_enc_fn(x_sk_goal) @ p_mat).double()
                    zd_sk = zc_sk - zg_sk
                    phi_sk = torch.cat(
                        [
                            zc_sk,
                            zg_sk,
                            zd_sk ** 2,
                            zc_sk * sk_sign_t,
                            zg_sk * sk_sign_t,
                            (zd_sk ** 2) * sk_sign_t,
                            sk_sign_t,
                            torch.ones((n_sk, 1), device=device, dtype=torch.float64),
                        ],
                        dim=-1,
                    )
                    w_push = torch.linalg.solve(
                        phi_sk.T @ phi_sk + 0.12 * torch.eye(phi_sk.shape[1], device=device, dtype=torch.float64),
                        phi_sk.T @ sk_act_t,
                    ).to(dtype=torch.float32)

                    rnge = np.random.default_rng(seed + 1700)
                    ep_ious, ep_dists = [], []
                    one1 = torch.ones((1, 1), device=device, dtype=torch.float32)
                    for ep in range(12):
                        ang_e = (-math.pi + (2.0 * math.pi * ep) / 12.0) + float(rnge.uniform(-0.18, 0.18))
                        rad_e = float(rnge.uniform(15.0, 21.0)) if ep > 0 else 18.0
                        dx = rad_e * math.cos(ang_e)
                        dy = rad_e * math.sin(ang_e)
                        da = float(rnge.uniform(-0.14, 0.14)) if ep > 0 else 0.10
                        bx_i, by_i = gx + dx, gy + dy
                        nd_e = max(math.hypot(dx, dy), 1.0)
                        ux, uy = dx / nd_e, dy / nd_e
                        perp_x, perp_y = -uy, ux
                        side_e = 1.0 if (ep % 2 == 0) else -1.0
                        px_i = float(np.clip(bx_i + 14.0 * ux + side_e * 23.0 * perp_x, 16.0, RES - 16.0))
                        py_i = float(np.clip(by_i + 14.0 * uy + side_e * 23.0 * perp_y, 16.0, RES - 16.0))

                        g_proj = _enc_fn(goal_x_ep[ep]) @ p_mat
                        sim.reset_state(bx_i, by_i, da, px_i, py_i)
                        sc_ep = 51 + ep
                        ph_ep = float(rnge.uniform(0.0, 15.0)) if ep > 0 else 1.2
                        for step_k in range(32):
                            rgb_curr = _render_with_shadow(
                                sc_ep, ph_ep + step_k * 0.14, shifted_room=True, lamp_gain_x=-20.0, lamp_gain_y=-18.0
                            )
                            z_proj = _enc_fn(_rgb_to_kp16(rgb_curr)) @ p_mat
                            zd_ep = z_proj - g_proj
                            sgn_t = torch.full((1, 1), -1.0 if step_k < 12 else 1.0, device=device, dtype=torch.float32)
                            feat_ep = torch.cat(
                                [
                                    z_proj,
                                    g_proj,
                                    zd_ep ** 2,
                                    z_proj * sgn_t,
                                    g_proj * sgn_t,
                                    (zd_ep ** 2) * sgn_t,
                                    sgn_t,
                                    one1,
                                ],
                                dim=-1,
                            )
                            u_act = torch.clamp(feat_ep @ w_push, -1.0, 1.0)
                            sim.step(u_act[0].detach().cpu().numpy())

                        bx_f, by_f = sim.block_body.position
                        ba_f = sim.block_body.angle
                        ep_ious.append(b5.pusht_goal_coverage_pct(bx_f, by_f, ba_f))
                        ep_dists.append(float(math.hypot(bx_f - gx, by_f - gy)))

                    iou_by_m[m].append(float(np.mean(ep_ious)))
                    dist_by_m[m].append(float(np.mean(ep_dists)))

        print(
            f"[DINOv2-PushT seed={seed}] IoU% (px): "
            f"SIGReg={iou_by_m['lewm_sigreg'][-1]:4.1f}% ({dist_by_m['lewm_sigreg'][-1]:4.1f}px) | "
            f"VCReg={iou_by_m['swm_vcreg'][-1]:4.1f}% ({dist_by_m['swm_vcreg'][-1]:4.1f}px) | "
            f"SMWM={iou_by_m['smwm_pure_idm'][-1]:4.1f}% ({dist_by_m['smwm_pure_idm'][-1]:4.1f}px) | "
            f"v1.1.0-Reactive={iou_by_m['v110_reactive_ctc'][-1]:4.1f}% ({dist_by_m['v110_reactive_ctc'][-1]:4.1f}px) | "
            f"v1.2-ContactSwitch-MPC={iou_by_m['v120_contact_switch_mpc'][-1]:4.1f}% ({dist_by_m['v120_contact_switch_mpc'][-1]:4.1f}px)",
            flush=True,
        )

    return {
        "seeds": seeds,
        "methods": PUSHT_METHODS,
        "mean_goal_iou_pct": {m: round(float(np.mean(iou_by_m[m])), 1) for m in PUSHT_METHODS},
        "std_goal_iou_pct": {m: round(float(np.std(iou_by_m[m])), 1) for m in PUSHT_METHODS},
        "per_seed_goal_iou_pct": {m: [round(v, 1) for v in iou_by_m[m]] for m in PUSHT_METHODS},
        "mean_terminal_distance_px": {m: round(float(np.mean(dist_by_m[m])), 2) for m in PUSHT_METHODS},
        "mean_resting_block_r2": {m: round(float(np.mean(block_r2_by_m[m])), 3) for m in PUSHT_METHODS},
        "mean_shifted_room_nuisance_pct": {m: round(float(np.mean(nuis_by_m[m])), 1) for m in PUSHT_METHODS},
    }


def render_swm_benchmark_figure(res: dict[str, Any], out_png: Path) -> None:
    """Render high-DPI (150 dpi) 4-panel benchmark chart for upstream SWM RocketLanding & PushT."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 9.5,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.4), dpi=150)
    fig.patch.set_facecolor("#F8FAFC")

    rk = res["rocket_landing"]
    pt = res["dinov2_pusht_contact_switch"]

    r_labels = ["LeWM\n(SIGReg)", "SWM\n(VCReg)", "SMWM\n(Pure IDM)", "SPT Branch 1B\n(GramReg)", "CTC-JEPA\n(GramReg)"]
    r_colors = ["#94A3B8", "#64748B", "#F59E0B", "#0EA5E9", "#10B981"]

    # Panel 1: RocketLanding Safe Pad Landing % (OOD Shifted Sky vs Sunset + Flipped Glare)
    ax = axes[0, 0]
    ax.set_facecolor("#FFFFFF")
    x_rk = np.arange(len(ROCKET_METHODS))
    w_rk = 0.36
    sky_vals = [rk["mean_ood_sky_safe_landing_pct"][m] for m in ROCKET_METHODS]
    vals = [rk["mean_safe_landing_pct"][m] for m in ROCKET_METHODS]
    bsky = ax.bar(x_rk - w_rk / 2, sky_vals, width=w_rk, color="#38BDF8", edgecolor="#0F172A", linewidth=0.8, label="OOD Shifted Sky & Plume")
    bsun = ax.bar(x_rk + w_rk / 2, vals, width=w_rk, color="#10B981", edgecolor="#0F172A", linewidth=0.8, label="Sunset + Flipped Glare")
    ax.set_xticks(x_rk)
    ax.set_xticklabels(r_labels)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Safe Pad Landing (%)")
    ax.set_title("A. Unstable RocketLanding Safe Touchdown (5 Seeds)", fontweight="bold", pad=10)
    ax.legend(frameon=True, facecolor="#F8FAFC", loc="upper left", fontsize=8.2)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for b, v in zip(bsky, sky_vals):
        ax.text(b.get_x() + b.get_width() / 2, min(v + 2.0, 103.0), f"{v:.0f}%", ha="center", va="bottom", fontweight="bold", fontsize=7.9, color="#0284C7")
    for b, v in zip(bsun, vals):
        ax.text(b.get_x() + b.get_width() / 2, min(v + 2.0, 103.0), f"{v:.0f}%", ha="center", va="bottom", fontweight="bold", fontsize=7.9, color="#047857")

    # Panel 2: RocketLanding Unstable Attitude R^2 vs Crash %
    ax = axes[0, 1]
    ax.set_facecolor("#FFFFFF")
    x_pos = np.arange(len(ROCKET_METHODS))
    w = 0.36
    att_vals = [rk["mean_unstable_attitude_r2"][m] * 100.0 for m in ROCKET_METHODS]
    cr_vals = [rk["mean_fatal_crash_pct"][m] for m in ROCKET_METHODS]
    b1 = ax.bar(x_pos - w / 2, att_vals, width=w, color="#2563EB", edgecolor="#0F172A", linewidth=0.7, label="Unstable Pitch R2 (x100)")
    b2 = ax.bar(x_pos + w / 2, cr_vals, width=w, color="#EF4444", edgecolor="#0F172A", linewidth=0.7, label="Fatal Tip/Crash (%)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(r_labels)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Score / Rate (%)")
    ax.set_title("B. Theorem 1 Unstable Pitch Fidelity vs Fatal Tip-Over Rate", fontweight="bold", pad=10)
    ax.legend(frameon=True, facecolor="#F8FAFC", loc="upper right", fontsize=8.3)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for b, v in zip(b1, att_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.0f}", ha="center", va="bottom", fontsize=8.0, color="#1D4ED8", fontweight="bold")
    for b, v in zip(b2, cr_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.0, color="#B91C1C", fontweight="bold")

    # Panel 3: DINOv2-S/14 Random-Play Off-Axis PushT Goal IoU %
    ax = axes[1, 0]
    ax.set_facecolor("#FFFFFF")
    p_labels = ["LeWM\n(SIGReg)", "SWM\n(VCReg)", "SMWM\n(Pure IDM)", "CTC-JEPA\n(v1.1 React.)", "CTC-JEPA\n(CS-MPC)"]
    p_colors = ["#94A3B8", "#64748B", "#F59E0B", "#0EA5E9", "#059669"]
    p_vals = [pt["mean_goal_iou_pct"][m] for m in PUSHT_METHODS]
    p_errs = [pt["std_goal_iou_pct"][m] for m in PUSHT_METHODS]
    pbars = ax.bar(p_labels, p_vals, yerr=p_errs, capsize=4, color=p_colors, edgecolor="#0F172A", linewidth=0.8)
    ax.tick_params(axis="x", labelsize=8.4)
    ax.set_ylim(0, max(65.0, max(v + e for v, e in zip(p_vals, p_errs)) + 16.0))
    ax.set_ylabel("Closed-Loop Goal Overlap IoU (%)")
    ax.set_title("C. DINOv2-S/14 Random-Play 360-Deg PushT (Flipped Lamp)", fontweight="bold", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for b, v, e in zip(pbars, p_vals, p_errs):
        ax.text(b.get_x() + b.get_width() / 2, v + e + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=8.6)

    # Panel 4: PushT Terminal Block Error (px, lower is better) & Resting Block R^2
    ax = axes[1, 1]
    ax.set_facecolor("#FFFFFF")
    px_vals = [pt["mean_terminal_distance_px"][m] for m in PUSHT_METHODS]
    br2_vals = [pt["mean_resting_block_r2"][m] * 40.0 for m in PUSHT_METHODS]
    x_p = np.arange(len(PUSHT_METHODS))
    b3 = ax.bar(x_p - w / 2, px_vals, width=w, color="#F97316", edgecolor="#0F172A", linewidth=0.7, label="Terminal Error (px, lower=better)")
    b4 = ax.bar(x_p + w / 2, br2_vals, width=w, color="#0D9488", edgecolor="#0F172A", linewidth=0.7, label="Resting T-Block R2 (x40 scale)")
    ax.set_xticks(x_p)
    ax.set_xticklabels(p_labels, fontsize=8.4)
    ax.set_ylim(0, max(48.0, max(max(px_vals), max(br2_vals)) + 10.0))
    ax.set_ylabel("Pixels / Scaled R2")
    ax.set_title("D. CTC-JEPA Cuts 360-Deg PushT Error & Recovers Block R2", fontweight="bold", pad=10)
    ax.legend(frameon=True, facecolor="#F8FAFC", loc="upper right", fontsize=8.3)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for b, v in zip(b3, px_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}px", ha="center", va="bottom", fontsize=7.8, color="#C2410C", fontweight="bold")
    for b, r2_raw, v in zip(b4, [pt["mean_resting_block_r2"][m] for m in PUSHT_METHODS], br2_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{r2_raw:.2f}", ha="center", va="bottom", fontsize=7.8, color="#0F766E", fontweight="bold")

    fig.suptitle(
        "Upstream stable-pretraining / stable-worldmodel & Contact-Switch Subspace MPC Benchmarks (5 Seeds, RTX 3090)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--reuse-rocket", action="store_true", help="Reuse cached rocket_landing JSON when re-evaluating PushT.")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running SWM RocketLanding + Contact-Switch PushT benchmarks on {device} across seeds {args.seeds}", flush=True)

    plugin_root = ROOT / "lerobot_policy_jepa_gramreg"
    out_json = plugin_root / "results" / "swm_rocket_and_contact_switch_results.json"
    out_png = plugin_root / "docs" / "assets" / "swm_rocket_and_contact_switch_benchmarks.png"

    if args.reuse_rocket and out_json.is_file():
        prev = json.loads(out_json.read_text(encoding="utf-8"))
        if prev.get("rocket_landing", {}).get("seeds") == args.seeds:
            rocket_res = prev["rocket_landing"]
            prev_elapsed = float(prev.get("elapsed_seconds", 0.0)) * 0.38
        else:
            rocket_res = evaluate_swm_rocket_landing(device, args.seeds)
            prev_elapsed = 0.0
    else:
        rocket_res = evaluate_swm_rocket_landing(device, args.seeds)
        prev_elapsed = 0.0
    stem_cache = b5.DINOv2StemCache(device=device)
    pusht_res = evaluate_dinov2_pusht_contact_switch(stem_cache, args.seeds)

    out_json.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "elapsed_seconds": round(prev_elapsed + (time.time() - t0), 2),
        "rocket_landing": rocket_res,
        "dinov2_pusht_contact_switch": pusht_res,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    render_swm_benchmark_figure(payload, out_png)
    print(f"Saved results to {out_json} and chart to {out_png} in {payload['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
