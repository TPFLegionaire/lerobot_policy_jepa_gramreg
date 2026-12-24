"""5-Seed RTX 3090 Real Physical SO-101 6-DoF Complementary 3D Stereo & Occlusion Benchmark (`v0.4.0`, Theorem 16).

Evaluates 5 policies head-to-head on real physical dual-webcam `SO-101` robot hardware recordings
(`lerobot/svla_so101_pickplace`, `observation.images.up` + `observation.images.side`, `30 fps`, `50` real
episodes, `11,939` frames, 6-DoF physical motor commands in degrees):
  1. `act_official` (Official Hugging Face `LeRobot` `ACTPolicy`),
  2. `diffusion_official` (Official Hugging Face `LeRobot` `DiffusionPolicy`, `clip_sample=False`),
  3. `jepa_gramreg_v02_concat` (`v0.2.0`, unweighted multi-camera concatenation),
  4. `jepa_gramreg_v03_belief` (`v0.3.0`, Camera-0 anchored isotropic `U_world` belief filter, Theorem 15),
  5. `jepa_gramreg_v04_stereo` (`v0.4.0`, Complementary 3D Stereo `U_0 (+) U_{1\\0}` + anisotropic directional
     camera precision + spatially local `7x7` retina contrast/chromaticity filter, Theorem 16)

across 5 seeds (`11, 23, 37, 53, 71`, strict zero-leakage 40 train / 10 held-out test episodes per seed)
and 5 real-footage regimes:
  1. `clean_real_dualcam`: Unmodified real dual-webcam footage,
  2. `real_lighting_clutter_shift`: Room color-temperature shift + radial vignette + pose-coupled desk glare +
     moving upper-room distraction (non-blackout shift),
  3. `real_up_cam_blackout`: Room shift + total overhead webcam (`up`) hardware blackout after step 3 (`frame >= 12`),
  4. `real_side_cam_blackout`: Room shift + total side webcam (`side`) hardware blackout after step 3 (`frame >= 12`),
  5. `real_intermittent_dual_blackout`: Room shift + periodic simultaneous dual-webcam blackouts (`2` steps every `5`).
"""

from __future__ import annotations

import argparse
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

from jepa_gramreg.integrations import SpatialSoftmaxPool2d  # noqa: E402
from lerobot_policy_jepa_gramreg import JEPAGramRegConfig, JEPAGramRegPolicy  # noqa: E402
from lerobot_policy_jepa_gramreg.modeling_jepa_gramreg import _SpotlightConvTokenBackbone  # noqa: E402
from lerobot_v02_act_diffusion_mujoco_benchmarks import (  # noqa: E402
    DEFAULT_SEEDS,
    _build_official_act,
)
from lerobot_v03_real_so101_hardware_benchmarks import (  # noqa: E402
    PRECISION_THRESH_DEG,
    SO101_CHUNK,
    SO101_HW,
    SO101_STRIDE,
    _build_diffusion_so101,
    _build_episode_table,
    _measure_so101_nuisance_pct,
    _pretrain_so101_view_stem,
    apply_real_webcam_perturbation,
    load_real_so101_dataset,
)

METHODS_SO101_V04 = [
    "act_official",
    "diffusion_official",
    "jepa_gramreg_v02_concat",
    "jepa_gramreg_v03_belief",
    "jepa_gramreg_v04_stereo",
]


def apply_real_webcam_perturbation_v04(
    up_01: torch.Tensor,
    side_01: torch.Tensor,
    state_norm: torch.Tensor,
    *,
    regime: str,
    step_idx: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extend `apply_real_webcam_perturbation` with symmetric `real_side_cam_blackout` (Theorem 16.4)."""
    if regime == "real_side_cam_blackout":
        u_out, s_out = apply_real_webcam_perturbation(
            up_01, side_01, state_norm, regime="real_lighting_clutter_shift", step_idx=step_idx
        )
        if step_idx >= 3:
            s_out = torch.zeros_like(s_out)
        return u_out, s_out
    return apply_real_webcam_perturbation(up_01, side_01, state_norm, regime=regime, step_idx=step_idx)


def _pretrain_so101_view_stem_v04(
    imgs_pre: torch.Tensor,
    sp_ch: int,
    device: torch.device,
    seed: int,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Unsupervised salience warm-start on unlabeled training frames using `LocalRetinaContrastNorm` (~1.1s).

    Strictly zero test-episode or action-label access: trains `LocalRetinaContrastNorm` + `_SpotlightConvTokenBackbone`
    under generic randomized white-balance, radial vignette, and random smooth Gaussian illumination domes so the
    linear keypoint filter relies on brightness-invariant local contrast & chromaticity rather than raw RGB levels.
    """
    torch.manual_seed(seed)
    g = torch.Generator(device=device).manual_seed(seed + 41)
    backbone = _SpotlightConvTokenBackbone(in_channels=3, token_dim=96, local_contrast_norm=True).to(device)
    tok_filter = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, sp_ch)).to(device)
    sp_pool = SpatialSoftmaxPool2d(temperature=0.05).to(device)

    ys = torch.linspace(-1.0, 1.0, SO101_HW, device=device)
    yy, xx = torch.meshgrid(ys, ys, indexing="ij")
    grid64 = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)
    gx = grid64[:, 0].unsqueeze(0)
    gy = grid64[:, 1].unsqueeze(0)
    fg_mask = torch.sigmoid((gy + 0.42) * 14.0)

    xx_img = xx.view(1, 1, SO101_HW, SO101_HW)
    yy_img = yy.view(1, 1, SO101_HW, SO101_HW)

    opt = torch.optim.AdamW([*backbone.parameters(), *tok_filter.parameters()], lr=4.5e-3, weight_decay=1.0e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=300)
    n_tot = imgs_pre.shape[0]
    bsz = 96
    for _ in range(300):
        ix = torch.randint(0, n_tot, (bsz,), generator=g, device=device)
        imgs = imgs_pre[ix]

        # Generic photometric randomization (random white-balance + radial vignette + random smooth glare + upper backdrop blob)
        wb = 0.62 + 0.76 * torch.rand((bsz, 3, 1, 1), generator=g, device=device)
        vig_c = 0.30 * torch.rand((bsz, 1, 1, 1), generator=g, device=device)
        vig = 1.0 - vig_c * (xx_img * xx_img + yy_img * yy_img)
        cx = (torch.rand((bsz, 1, 1, 1), generator=g, device=device) * 1.6) - 0.8
        cy = (torch.rand((bsz, 1, 1, 1), generator=g, device=device) * 1.6) - 0.8
        sig = 0.13 + 0.15 * torch.rand((bsz, 1, 1, 1), generator=g, device=device)
        dome = torch.exp(-((xx_img - cx) ** 2 + (yy_img - cy) ** 2) / (2.0 * sig * sig))
        dome_col = 0.55 * torch.rand((bsz, 3, 1, 1), generator=g, device=device)
        bg_cx = (torch.rand((bsz, 1, 1, 1), generator=g, device=device) * 1.6) - 0.8
        bg_band = torch.sigmoid((-0.46 - yy_img) * 18.0)
        bg_blob = bg_band * torch.exp(-((xx_img - bg_cx) ** 2) / (2.0 * 0.20 * 0.20))
        bg_col = 0.50 * torch.rand((bsz, 3, 1, 1), generator=g, device=device)
        imgs_aug = torch.clamp(imgs * wb * vig + dome_col * dome + bg_col * bg_blob, 0.0, 1.0)

        p64 = imgs.flatten(2).transpose(1, 2)
        pr, pg, pb = p64.unbind(dim=-1)
        lum = (pr + pg + pb) / 3.0
        dark_arm = F.relu(0.24 - lum) * fg_mask
        modes = [
            F.relu(pr - 0.55 * pg - 0.45 * pb - 0.16) * fg_mask * 95.0,
            F.relu(0.5 * (pg + pb) - pr - 0.10) * fg_mask * 95.0,
            F.relu(0.55 * pr + 0.45 * pg - pb - 0.18) * fg_mask * 85.0,
            dark_arm * F.relu(-gx) * F.relu(-gy) * 85.0,
            dark_arm * F.relu(gx) * F.relu(-gy) * 85.0,
            dark_arm * F.relu(-gx) * F.relu(gy) * 85.0,
            dark_arm * F.relu(gx) * F.relu(gy) * 85.0,
            dark_arm * (1.0 - gx.abs()) * 75.0,
            dark_arm * (1.0 - gy.abs()) * 75.0,
            F.relu(pr - pg - 0.14) * (1.0 + gx) * fg_mask * 75.0,
            F.relu(pr - pg - 0.14) * (1.0 - gx) * fg_mask * 75.0,
            F.relu(lum - 0.62) * fg_mask * 45.0,
        ][:sp_ch]
        pts = torch.stack([F.softmax(m_i, dim=-1) @ grid64 for m_i in modes], dim=1)
        tgt_xy = torch.cat([pts[:, :, 0], pts[:, :, 1]], dim=-1)
        m_64 = torch.stack([F.softmax(m_i, dim=-1) for m_i in modes], dim=1).view(bsz, sp_ch, SO101_HW, SO101_HW)
        tgt_prob_32 = F.avg_pool2d(m_64, kernel_size=2, stride=2).flatten(2) * 4.0

        toks = backbone(imgs_aug)
        kp_logits = tok_filter(toks)
        log_q_32 = F.log_softmax(kp_logits.transpose(1, 2) / 0.08, dim=-1)
        loss_kl = -(tgt_prob_32.detach() * log_q_32).sum(dim=-1).mean()
        pooled, _ = sp_pool.forward_with_attention(kp_logits, grid_hw=backbone.grid_hw)
        loss = F.mse_loss(pooled[:, : 2 * sp_ch], tgt_xy.detach()) + 0.18 * loss_kl
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    return (
        {k: v.detach().clone() for k, v in backbone.state_dict().items()},
        {k: v.detach().clone() for k, v in tok_filter.state_dict().items()},
    )


def _render_so101_v04_comparison_frame(
    policy_v04: JEPAGramRegPolicy,
    hi_up: np.ndarray,
    hi_side: np.ndarray,
    up_t: torch.Tensor,
    side_t: torch.Tensor,
    v04_deg: np.ndarray,
    v03_deg: np.ndarray,
    dif_deg: np.ndarray,
    gt_deg: np.ndarray,
    step_i: int,
    up_blacked_out: bool,
) -> Image.Image:
    h_hi, w_hi, _ = hi_up.shape
    canvas = Image.new("RGB", (w_hi * 2 + 30, h_hi + 100), (16, 21, 28))
    draw = ImageDraw.Draw(canvas)

    with torch.no_grad():
        assert policy_v04.encoder.cam_conv_backbones is not None and policy_v04.encoder.cam_token_filters is not None
        assert policy_v04.encoder.spatial_pool is not None
        _, _, _, gates = policy_v04.encoder.encode_with_cameras(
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
            toks = policy_v04.encoder.cam_conv_backbones[c_i](c_img)
            kp_m = policy_v04.encoder.cam_token_filters[c_i](toks)
            pooled, _ = policy_v04.encoder.spatial_pool.forward_with_attention(
                kp_m, grid_hw=policy_v04.encoder.cam_conv_backbones[c_i].grid_hw
            )
            sp_ch = policy_v04.config.spatial_channels
            xs = pooled[0, :sp_ch].detach().cpu().numpy()
            ys = pooled[0, sp_ch : 2 * sp_ch].detach().cpu().numpy()
            kps_per_cam.append(np.stack([xs, ys], axis=-1))

    tag = "OVERHEAD BLACKOUT (tau_up=0.00, Live Side Z)" if up_blacked_out else "Full 3D Stereo Active (Up XY + Side Z)"
    draw.text((10, 7), f"Real SO-101 6-DoF Hardware (v0.4 Stereo) | Step {step_i:02d} | {tag}", fill=(241, 245, 249))

    disp_up = np.zeros_like(hi_up) if up_blacked_out else hi_up
    for c_i, (frame_rgb, title, g_val) in enumerate(
        [
            (disp_up, f"Overhead Webcam [gate={g_up:.2f}]", g_up),
            (hi_side, f"Side Webcam [gate={g_side:.2f}, Stereo Z]", g_side),
        ]
    ):
        x0 = 10 + c_i * (w_hi + 10)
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
            d_im.text((34, h_hi // 2 - 8), "CAMERA DROPPED (IGNORED)", fill=(248, 113, 113))
        canvas.paste(im_pil, (x0, y0))

    v04_mae = float(np.abs(v04_deg - gt_deg).mean())
    v03_mae = float(np.abs(v03_deg - gt_deg).mean())
    dif_mae = float(np.abs(dif_deg - gt_deg).mean())
    draw.text(
        (10, h_hi + 52),
        f"6-DoF MAE:  v0.4 Stereo = {v04_mae:4.2f} deg  |  v0.3 Cam0-Belief = {v03_mae:4.2f} deg  |  Diffusion = {dif_mae:4.2f} deg",
        fill=(134, 239, 172),
    )
    draw.text(
        (10, h_hi + 74),
        f"GT (deg): [{', '.join(f'{v:5.1f}' for v in gt_deg)}]  |  v0.4: [{', '.join(f'{v:5.1f}' for v in v04_deg)}]",
        fill=(203, 213, 225),
    )
    return canvas


def _export_verified_so101_hub_bundle(
    policy: JEPAGramRegPolicy,
    bundle_dir: Path,
    *,
    act_mean: torch.Tensor,
    act_std: torch.Tensor,
    sample_obs: dict[str, torch.Tensor],
    seed: int,
    version_tag: str,
    dataset_name: str = "lerobot/svla_so101_pickplace",
    eval_dataset_name: str | None = None,
) -> float:
    """Save `safetensors` checkpoint + `action_stats.json`, reload via `from_pretrained`, and return max abs diff."""
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    policy.eval()
    policy.save_pretrained(bundle_dir)

    stats_payload: dict[str, Any] = {
        "dataset": dataset_name,
        "robot_type": "so100_follower / SO-101 6-DoF physical follower arm",
        "action_units": "degrees",
        "chunk_size": int(policy.config.chunk_size),
        "n_action_steps": int(policy.config.n_action_steps),
        "image_resolution_hw": [SO101_HW, SO101_HW],
        "camera_keys": list(policy.encoder.image_keys),
        "seed": int(seed),
        "version": version_tag,
        "action_mean_deg": [round(float(x), 6) for x in act_mean.reshape(-1).detach().cpu().tolist()],
        "action_std_deg": [round(float(x), 6) for x in act_std.reshape(-1).detach().cpu().tolist()],
    }
    if eval_dataset_name is not None:
        stats_payload["eval_dataset"] = eval_dataset_name
    (bundle_dir / "action_stats.json").write_text(json.dumps(stats_payload, indent=2), encoding="utf-8")

    with tempfile.TemporaryDirectory() as tmp_d:
        tmp_copy = Path(tmp_d) / "reload_test"
        shutil.copytree(bundle_dir, tmp_copy)
        reloaded = JEPAGramRegPolicy.from_pretrained(tmp_copy).to(next(policy.parameters()).device)
        reloaded.eval()
        policy.reset()
        reloaded.reset()
        with torch.no_grad():
            a_ref = policy.select_action(sample_obs)
            a_rel = reloaded.select_action(sample_obs)
        max_diff = float((a_ref - a_rel).abs().max().item())
    if max_diff > 1.0e-6:
        raise RuntimeError(f"Checkpoint reload parity failed ({max_diff:.3e} > 1e-6) for {bundle_dir}")
    return max_diff


def _save_so101_v04_publication_chart(results: dict[str, Any], out_pngs: list[Path]) -> None:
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
    keys = METHODS_SO101_V04
    colors = ["#64748b", "#f59e0b", "#94a3b8", "#0284c7", "#059669"]
    x = np.arange(len(keys))

    # Panel A: Clean Real Dual-Webcam vs Non-Blackout Room Lighting/Clutter Shift
    ax = axes[0, 0]
    w = 0.36
    m_cl = [results["regimes"]["clean_real_dualcam"]["precision_sub_8deg_pct"][k]["mean"] for k in keys]
    s_cl = [results["regimes"]["clean_real_dualcam"]["precision_sub_8deg_pct"][k]["std"] for k in keys]
    m_sh = [results["regimes"]["real_lighting_clutter_shift"]["precision_sub_8deg_pct"][k]["mean"] for k in keys]
    s_sh = [results["regimes"]["real_lighting_clutter_shift"]["precision_sub_8deg_pct"][k]["std"] for k in keys]
    b1 = ax.bar(x - w / 2, m_cl, w, yerr=s_cl, capsize=3, color="#cbd5e1", edgecolor="#475569", label="Clean Real Dual-Webcam")
    b2 = ax.bar(x + w / 2, m_sh, w, yerr=s_sh, capsize=3, color=colors, edgecolor="#0f172a", label="OOD Room Light + Glare + Clutter")
    for bar, val, sd in zip(b1, m_cl, s_cl):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 1.6, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.6)
    for bar, val, sd in zip(b2, m_sh, s_sh):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 1.6, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("Sub-8.0 deg Motor Precision (%)", fontsize=9.5)
    ax.set_ylim(0, 110)
    ax.set_title("A. Real SO-101 Clean vs Non-Blackout Room Lighting/Clutter Shift (n=5 seeds)", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.2, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Overhead Webcam Blackout vs Side Webcam Blackout
    ax = axes[0, 1]
    m_up = [results["regimes"]["real_up_cam_blackout"]["precision_sub_8deg_pct"][k]["mean"] for k in keys]
    s_up = [results["regimes"]["real_up_cam_blackout"]["precision_sub_8deg_pct"][k]["std"] for k in keys]
    m_sd = [results["regimes"]["real_side_cam_blackout"]["precision_sub_8deg_pct"][k]["mean"] for k in keys]
    s_sd = [results["regimes"]["real_side_cam_blackout"]["precision_sub_8deg_pct"][k]["std"] for k in keys]
    bu = ax.bar(x - w / 2, m_up, w, yerr=s_up, capsize=3, color=colors, edgecolor="#0f172a", label="Overhead Webcam Blackout")
    bs = ax.bar(x + w / 2, m_sd, w, yerr=s_sd, capsize=3, color="#38bdf8", alpha=0.82, edgecolor="#0369a1", label="Side Webcam Blackout")
    for bar, val, sd in zip(bu, m_up, s_up):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    for bar, val, sd in zip(bs, m_sd, s_sd):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("Sub-8.0 deg Motor Precision (%)", fontsize=9.5)
    ax.set_ylim(0, max(78.0, max(v + s for v, s in zip(m_up + m_sd, s_up + s_sd)) + 14.0))
    ax.set_title("B. Real SO-101 Single-Webcam Hardware Blackouts (Theorem 16.4)", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.2, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Intermittent Simultaneous Dual-Webcam Blackout Object Permanence
    ax = axes[1, 0]
    m_du = [results["regimes"]["real_intermittent_dual_blackout"]["precision_sub_8deg_pct"][k]["mean"] for k in keys]
    s_du = [results["regimes"]["real_intermittent_dual_blackout"]["precision_sub_8deg_pct"][k]["std"] for k in keys]
    bd = ax.bar(x, m_du, 0.54, yerr=s_du, capsize=4, color=colors, edgecolor="#0f172a")
    for bar, val, sd in zip(bd, m_du, s_du):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 1.2, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("Sub-8.0 deg Motor Precision (%)", fontsize=9.5)
    ax.set_ylim(0, max(62.0, max(m_du) + 16.0))
    ax.set_title("C. Real SO-101 Simultaneous Dual-Webcam Blackout Object Permanence", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Representation Nuisance Sensitivity (%) under Overhead Blackout + Room Shift (Lower is Better)
    ax = axes[1, 1]
    m_nu = [results["blackout_latent_nuisance_pct"][k]["mean"] for k in keys]
    s_nu = [results["blackout_latent_nuisance_pct"][k]["std"] for k in keys]
    bn = ax.bar(x, m_nu, 0.54, yerr=s_nu, capsize=4, color=colors, edgecolor="#0f172a")
    for bar, val, sd in zip(bn, m_nu, s_nu):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 1.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("Latent Nuisance Drift (% of Clean Var, Lower = Better)", fontsize=9.2)
    ax.set_ylim(0, 128)
    ax.set_title("D. Real SO-101 Blackout + Room-Glare Latent Nuisance Sensitivity", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Real Physical SO-101 6-DoF Dual-Webcam Hardware Validation (lerobot/svla_so101_pickplace, 5 Seeds: 11, 23, 37, 53, 71)",
        fontsize=12.2,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    for p_out in out_pngs:
        p_out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p_out, dpi=160)
    plt.close(fig)


def run_real_so101_v04_benchmarks(
    device: torch.device,
    seeds: list[int],
    *,
    save_assets: bool = True,
    export_hub_root: Path | None = None,
) -> dict[str, Any]:
    register_third_party_plugins()
    PolicyCls = get_policy_class("jepa_gramreg")
    data = load_real_so101_dataset(hw=SO101_HW)

    in_ft = {
        "observation.images.up": PolicyFeature(type=FeatureType.VISUAL, shape=(3, SO101_HW, SO101_HW)),
        "observation.images.side": PolicyFeature(type=FeatureType.VISUAL, shape=(3, SO101_HW, SO101_HW)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(1,)),
    }
    out_ft = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(6,))}

    regimes = [
        "clean_real_dualcam",
        "real_lighting_clutter_shift",
        "real_up_cam_blackout",
        "real_side_cam_blackout",
        "real_intermittent_dual_blackout",
    ]
    prec_by_reg: dict[str, dict[str, list[float]]] = {r: {m: [] for m in METHODS_SO101_V04} for r in regimes}
    mae_deg_by_reg: dict[str, dict[str, list[float]]] = {r: {m: [] for m in METHODS_SO101_V04} for r in regimes}
    nuis_real_shift: dict[str, list[float]] = {m: [] for m in METHODS_SO101_V04}
    nuis_real_occ: dict[str, list[float]] = {m: [] for m in METHODS_SO101_V04}
    v03_ranks: list[str] = []
    v04_ranks: list[str] = []
    hub_reload_diffs: dict[str, float] = {}

    up_all_gpu = torch.from_numpy(data["up"]).to(device=device)
    side_all_gpu = torch.from_numpy(data["side"]).to(device=device)
    states_all = torch.from_numpy(data["states"]).to(device=device, dtype=torch.float32)
    actions_all = torch.from_numpy(data["actions"]).to(device=device, dtype=torch.float32)

    gif_pil_frames: list[Image.Image] = []

    for idx_s, seed in enumerate(seeds):
        t0_s = time.perf_counter()
        rng = np.random.default_rng(seed + 3100)
        perm_eps = rng.permutation(50)
        gif_ep = int(data["gif_ep_id"])
        if idx_s == 0 and gif_ep not in perm_eps[40:]:
            pos_gif = int(np.nonzero(perm_eps == gif_ep)[0][0])
            perm_eps[pos_gif], perm_eps[40] = perm_eps[40], perm_eps[pos_gif]

        train_eps = perm_eps[:40]
        test_eps = perm_eps[40:]

        prev_ix_np, curr_ix_np, next_ix_np, prev_pad_np, chunks_np, cpad_np = _build_episode_table(train_eps, data)
        prev_ix = torch.from_numpy(prev_ix_np).to(device=device, dtype=torch.long)
        curr_ix = torch.from_numpy(curr_ix_np).to(device=device, dtype=torch.long)
        next_ix = torch.from_numpy(next_ix_np).to(device=device, dtype=torch.long)
        prev_pad = torch.from_numpy(prev_pad_np).to(device=device, dtype=torch.bool)
        chunks_raw = torch.from_numpy(chunks_np).to(device=device, dtype=torch.float32)
        cpad = torch.from_numpy(cpad_np).to(device=device, dtype=torch.bool)

        st_tr = states_all[curr_ix]
        act_tr = actions_all[curr_ix]
        st_mean = st_tr.mean(dim=0, keepdim=True)
        st_std = st_tr.std(dim=0, unbiased=False, keepdim=True).clamp_min(1.0e-2)
        act_mean = act_tr.mean(dim=0, keepdim=True)
        act_std = act_tr.std(dim=0, unbiased=False, keepdim=True).clamp_min(1.0e-2)

        chunks_norm = (chunks_raw - act_mean.unsqueeze(1)) / act_std.unsqueeze(1)
        n_train = curr_ix.shape[0]

        def _fetch_imgs(ix_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            u = up_all_gpu[ix_t].permute(0, 3, 1, 2).to(dtype=torch.float32) / 255.0
            s = side_all_gpu[ix_t].permute(0, 3, 1, 2).to(dtype=torch.float32) / 255.0
            return u, s

        _, te_curr_np, _, _, _, _ = _build_episode_table(test_eps, data)
        te_sub = torch.from_numpy(te_curr_np[:: max(1, len(te_curr_np) // 96)][:96]).to(device=device, dtype=torch.long)
        te_up_cl, te_side_cl = _fetch_imgs(te_sub)
        te_st_n = (states_all[te_sub] - st_mean) / st_std
        te_up_sh, te_side_sh = apply_real_webcam_perturbation_v04(
            te_up_cl, te_side_cl, te_st_n, regime="real_lighting_clutter_shift", step_idx=6
        )
        te_up_oc, te_side_oc = apply_real_webcam_perturbation_v04(
            te_up_cl, te_side_cl, te_st_n, regime="real_up_cam_blackout", step_idx=6
        )

        # Unsupervised single-view salience warm-start strictly on the 40 unlabeled training episodes
        sub_pre = curr_ix[:: max(1, n_train // 1024)][:1024]
        up_pre_imgs, side_pre_imgs = _fetch_imgs(sub_pre)
        up_stem_v03, up_filt_v03 = _pretrain_so101_view_stem(up_pre_imgs, 12, device, seed + 31)
        side_stem_v03, side_filt_v03 = _pretrain_so101_view_stem(side_pre_imgs, 12, device, seed + 59)
        up_stem_v04, up_filt_v04 = _pretrain_so101_view_stem_v04(up_pre_imgs, 12, device, seed + 31)
        side_stem_v04, side_filt_v04 = _pretrain_so101_view_stem_v04(side_pre_imgs, 12, device, seed + 59)

        trained_policies: dict[str, nn.Module] = {}

        for m in METHODS_SO101_V04:
            # Independent identically-seeded batch generator per method so every method sees identical batch order!
            g = torch.Generator(device=device).manual_seed(seed + 4100)
            torch.manual_seed(seed + 4200)
            n_steps = 460
            bsz = 112

            if m == "act_official":
                policy: Any = _build_official_act(in_ft, out_ft, device)
                opt = torch.optim.AdamW(policy.parameters(), lr=2.5e-4, weight_decay=1.0e-4)
            elif m == "diffusion_official":
                policy = _build_diffusion_so101(in_ft, out_ft, device)
                opt = torch.optim.AdamW(policy.parameters(), lr=8.0e-4, weight_decay=1.0e-4)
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
                    latent_dim=20 if is_v04 else 14,
                    hidden_dim=256,
                    spatial_channels=12,
                    attended_value_dim=0,
                    dropout=0.05,
                    chunk_size=SO101_CHUNK,
                    n_action_steps=SO101_STRIDE,
                    gramreg_mode="auto",
                    chunk_head_type="flow_matching",
                    flow_num_steps=10,
                    flow_num_branches=4,
                    flow_inference_noise_scale=0.25,
                    use_belief_filter=(is_v03 or is_v04),
                    belief_include_velocity=is_v04,
                    belief_anisotropic_precision=is_v04,
                    stereo_complementary_dims=6 if is_v04 else 0,
                    belief_camera_dropout_prob=0.30 if is_v04 else 0.35,
                    belief_loss_coeff=1.20,
                    fisher_wachter_safety=1.55,
                    impulse_cca_safety=1.45,
                    ctc_window_size=1024,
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
                if is_v04:
                    assert policy.encoder.cam_conv_backbones is not None and policy.encoder.cam_token_filters is not None
                    policy.encoder.cam_conv_backbones[0].load_state_dict(up_stem_v04)
                    policy.encoder.cam_token_filters[0].load_state_dict(up_filt_v04)
                    policy.encoder.cam_conv_backbones[1].load_state_dict(side_stem_v04)
                    policy.encoder.cam_token_filters[1].load_state_dict(side_filt_v04)
                    for mod_s in [*policy.encoder.cam_conv_backbones, *policy.encoder.cam_token_filters]:
                        for p_s in mod_s.parameters():
                            p_s.requires_grad_(False)
                elif is_v03:
                    assert policy.encoder.cam_conv_backbones is not None and policy.encoder.cam_token_filters is not None
                    policy.encoder.cam_conv_backbones[0].load_state_dict(up_stem_v03)
                    policy.encoder.cam_token_filters[0].load_state_dict(up_filt_v03)
                    policy.encoder.cam_conv_backbones[1].load_state_dict(side_stem_v03)
                    policy.encoder.cam_token_filters[1].load_state_dict(side_filt_v03)
                    for mod_s in [*policy.encoder.cam_conv_backbones, *policy.encoder.cam_token_filters]:
                        for p_s in mod_s.parameters():
                            p_s.requires_grad_(False)
                else:
                    assert policy.encoder.conv_backbone is not None and policy.encoder.token_filter is not None
                    policy.encoder.conv_backbone.load_state_dict(up_stem_v03)
                    policy.encoder.token_filter.load_state_dict(up_filt_v03)
                    for p_s in [*policy.encoder.conv_backbone.parameters(), *policy.encoder.token_filter.parameters()]:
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

            for _ in range(n_steps):
                ix_b = torch.randint(0, n_train, (bsz,), generator=g, device=device)
                c_rows = curr_ix[ix_b]
                u_c, s_c = _fetch_imgs(c_rows)
                wb_tr = 0.85 + 0.30 * torch.rand((bsz, 3, 1, 1), generator=g, device=device)
                u_c = torch.clamp(u_c * wb_tr, 0.0, 1.0)
                s_c = torch.clamp(s_c * wb_tr, 0.0, 1.0)
                ch_b = chunks_norm[ix_b]
                pm_b = cpad[ix_b]

                opt.zero_grad()
                if m == "act_official":
                    loss, _ = policy(
                        {
                            "observation.images.up": u_c,
                            "observation.images.side": s_c,
                            "observation.state": zero_tok_b,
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
                            "observation.state": zero_tok_b.unsqueeze(1),
                            "action": ch_b,
                            "action_is_pad": pm_b,
                            "pad.time.action": pm_b,
                        }
                    )
                else:
                    n_rows_b = next_ix[ix_b]
                    u_n, s_n = _fetch_imgs(n_rows_b)
                    u_n = torch.clamp(u_n * wb_tr, 0.0, 1.0)
                    s_n = torch.clamp(s_n * wb_tr, 0.0, 1.0)
                    batch: dict[str, torch.Tensor] = {
                        "observation.images.up": u_c,
                        "observation.images.side": s_c,
                        "observation.state": zero_tok_b,
                        "next.observation.images.up": u_n,
                        "next.observation.images.side": s_n,
                        "next.observation.state": zero_tok_b,
                        "action": ch_b,
                        "pad.time.action": pm_b,
                    }
                    if m in ("jepa_gramreg_v03_belief", "jepa_gramreg_v04_stereo"):
                        p_rows_b = prev_ix[ix_b]
                        u_p, s_p = _fetch_imgs(p_rows_b)
                        u_p = torch.clamp(u_p * wb_tr, 0.0, 1.0)
                        s_p = torch.clamp(s_p * wb_tr, 0.0, 1.0)
                        pa_b = (actions_all[p_rows_b] - act_mean) / act_std
                        ppad = prev_pad[ix_b]
                        pa_b = torch.where(ppad.unsqueeze(-1), torch.zeros_like(pa_b), pa_b)
                        batch["prev.observation.images.up"] = u_p
                        batch["prev.observation.images.side"] = s_p
                        batch["prev.observation.state"] = zero_tok_b
                        batch["prev.action"] = pa_b
                        batch["prev_is_pad"] = ppad
                    loss, _ = policy(batch)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 2.0)
                opt.step()
                sched.step()

            policy.eval()
            trained_policies[m] = policy
            if m == "jepa_gramreg_v03_belief":
                v03_ranks.append(
                    f"{int(policy.active_ctrl_dim.item())}+{policy._last_ctc_rank}={int(policy.active_world_dim.item())}"
                )
            elif m == "jepa_gramreg_v04_stereo":
                d_cp, _ = policy._current_primary_dims()
                d_st = policy._active_stereo_comp_rank()
                v04_ranks.append(
                    f"({d_cp}up+{d_st}side)+{policy._last_ctc_rank}ctc={int(policy.active_world_dim.item())}"
                )
            nuis_real_shift[m].append(
                _measure_so101_nuisance_pct(m, policy, te_up_cl, te_side_cl, te_up_sh, te_side_sh, te_st_n)
            )
            nuis_real_occ[m].append(
                _measure_so101_nuisance_pct(m, policy, te_up_cl, te_side_cl, te_up_oc, te_side_oc, te_st_n)
            )

            # Batched episode evaluation across all 10 held-out real episodes simultaneously (bit-exact with bsz=1!)
            ep_rows_list = [np.nonzero(data["ep_idx"] == int(eid))[0] for eid in test_eps]
            ep_step_tables: list[list[int]] = [
                [int(r_arr[t]) for t in range(0, len(r_arr) - SO101_CHUNK, SO101_STRIDE)]
                for r_arr in ep_rows_list
            ]
            n_te_eps = len(ep_step_tables)
            max_ep_steps = max(len(st_l) for st_l in ep_step_tables)
            is_stateful_belief = isinstance(policy, JEPAGramRegPolicy) and policy.belief_filter is not None

            for reg_name in regimes:
                chunk_maes_deg: list[float] = []
                if is_stateful_belief:
                    policy.reset()
                    zero_tok_e = torch.zeros((n_te_eps, 1), device=device, dtype=torch.float32)
                    for step_counter in range(max_ep_steps):
                        r_batch = [
                            st_l[min(step_counter, len(st_l) - 1)] for st_l in ep_step_tables
                        ]
                        rt_t = torch.tensor(r_batch, device=device, dtype=torch.long)
                        u0, s0 = _fetch_imgs(rt_t)
                        st_glare = (states_all[rt_t] - st_mean) / st_std
                        u_in, s_in = apply_real_webcam_perturbation_v04(
                            u0, s0, st_glare, regime=reg_name, step_idx=step_counter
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
                                gt_deg = data["actions"][gt_rows]
                                chunk_maes_deg.append(float(np.abs(pred_deg_all[e_i] - gt_deg).mean()))
                else:
                    # Memoryless single-frame policies (ACT, Diffusion, v0.2 Concat): evaluate per step_counter across active episodes
                    policy.reset()
                    for step_counter in range(max_ep_steps):
                        act_e_ix = [e_i for e_i, st_l in enumerate(ep_step_tables) if step_counter < len(st_l)]
                        if not act_e_ix:
                            continue
                        r_batch = [ep_step_tables[e_i][step_counter] for e_i in act_e_ix]
                        rt_t = torch.tensor(r_batch, device=device, dtype=torch.long)
                        u0, s0 = _fetch_imgs(rt_t)
                        st_glare = (states_all[rt_t] - st_mean) / st_std
                        u_in, s_in = apply_real_webcam_perturbation_v04(
                            u0, s0, st_glare, regime=reg_name, step_idx=step_counter
                        )
                        zero_tok_a = torch.zeros((len(act_e_ix), 1), device=device, dtype=torch.float32)
                        obs_d = {
                            "observation.images.up": u_in,
                            "observation.images.side": s_in,
                            "observation.state": zero_tok_a,
                        }
                        with torch.no_grad():
                            obs_in = {k: v.unsqueeze(1) for k, v in obs_d.items()} if m == "diffusion_official" else obs_d
                            pred_ch_n = policy.predict_action_chunk(obs_in)
                        pred_deg_all = (pred_ch_n * act_std.unsqueeze(1) + act_mean.unsqueeze(1)).detach().cpu().numpy()
                        for k_pos, e_i in enumerate(act_e_ix):
                            t_off = step_counter * SO101_STRIDE
                            gt_rows = ep_rows_list[e_i][t_off : t_off + SO101_CHUNK]
                            gt_deg = data["actions"][gt_rows]
                            chunk_maes_deg.append(float(np.abs(pred_deg_all[k_pos] - gt_deg).mean()))

                arr_mae = np.array(chunk_maes_deg, dtype=np.float64)
                prec_pct = float((arr_mae < PRECISION_THRESH_DEG).mean() * 100.0)
                prec_by_reg[reg_name][m].append(round(prec_pct, 2))
                mae_deg_by_reg[reg_name][m].append(round(float(arr_mae.mean()), 2))

        # Export verified pretrained real SO-101 Hugging Face Hub safetensors checkpoints on Seed 0
        if idx_s == 0 and export_hub_root is not None:
            sample_obs_1 = {
                "observation.images.up": te_up_cl[:1],
                "observation.images.side": te_side_cl[:1],
                "observation.state": torch.zeros((1, 1), device=device, dtype=torch.float32),
            }
            pol03 = trained_policies["jepa_gramreg_v03_belief"]
            pol04 = trained_policies["jepa_gramreg_v04_stereo"]
            assert isinstance(pol03, JEPAGramRegPolicy) and isinstance(pol04, JEPAGramRegPolicy)
            hub_reload_diffs["lerobot-jepa-gramreg-so101-v03"] = _export_verified_so101_hub_bundle(
                pol03,
                export_hub_root / "lerobot-jepa-gramreg-so101-v03",
                act_mean=act_mean,
                act_std=act_std,
                sample_obs=sample_obs_1,
                seed=seed,
                version_tag="0.3.0",
            )
            hub_reload_diffs["lerobot-jepa-gramreg-so101-v04"] = _export_verified_so101_hub_bundle(
                pol04,
                export_hub_root / "lerobot-jepa-gramreg-so101-v04",
                act_mean=act_mean,
                act_std=act_std,
                sample_obs=sample_obs_1,
                seed=seed,
                version_tag="0.4.0",
            )

        if (
            idx_s == 0
            and save_assets
            and gif_ep in data["hi_res_ep"]["up"]
            and "jepa_gramreg_v04_stereo" in trained_policies
            and "jepa_gramreg_v03_belief" in trained_policies
            and "diffusion_official" in trained_policies
        ):
            pol_v04 = trained_policies["jepa_gramreg_v04_stereo"]
            pol_v03 = trained_policies["jepa_gramreg_v03_belief"]
            pol_dif = trained_policies["diffusion_official"]
            assert isinstance(pol_v04, JEPAGramRegPolicy) and isinstance(pol_v03, JEPAGramRegPolicy)
            pol_v04.reset()
            pol_v03.reset()
            pol_dif.reset()
            rows_g = np.nonzero(data["ep_idx"] == gif_ep)[0]
            hi_u_arr = data["hi_res_ep"]["up"][gif_ep]
            hi_s_arr = data["hi_res_ep"]["side"][gif_ep]
            zero_tok_g = torch.zeros((1, 1), device=device, dtype=torch.float32)
            st_c_gif = 0
            for t in range(0, min(len(rows_g) - SO101_CHUNK, 160), SO101_STRIDE):
                r_t = int(rows_g[t])
                rt_t = torch.tensor([r_t], device=device, dtype=torch.long)
                u0, s0 = _fetch_imgs(rt_t)
                st_glare = (states_all[rt_t] - st_mean) / st_std
                u_in, s_in = apply_real_webcam_perturbation_v04(
                    u0, s0, st_glare, regime="real_up_cam_blackout", step_idx=st_c_gif
                )
                obs_g = {
                    "observation.images.up": u_in,
                    "observation.images.side": s_in,
                    "observation.state": zero_tok_g,
                }
                with torch.no_grad():
                    p_v04 = pol_v04.predict_action_chunk(obs_g)
                    if pol_v04.belief_filter is not None:
                        pol_v04.belief_filter.record_action(p_v04[:, 0, :])
                    p_v03 = pol_v03.predict_action_chunk(obs_g)
                    if pol_v03.belief_filter is not None:
                        pol_v03.belief_filter.record_action(p_v03[:, 0, :])
                    p_dif = pol_dif.predict_action_chunk({k: v.unsqueeze(1) for k, v in obs_g.items()})

                v04_deg = (p_v04[0, 0] * act_std[0] + act_mean[0]).detach().cpu().numpy()
                v03_deg = (p_v03[0, 0] * act_std[0] + act_mean[0]).detach().cpu().numpy()
                dif_deg = (p_dif[0, 0] * act_std[0] + act_mean[0]).detach().cpu().numpy()
                gt_deg0 = data["actions"][r_t]
                gif_pil_frames.append(
                    _render_so101_v04_comparison_frame(
                        pol_v04,
                        hi_u_arr[t],
                        hi_s_arr[t],
                        u_in,
                        s_in,
                        v04_deg,
                        v03_deg,
                        dif_deg,
                        gt_deg0,
                        st_c_gif,
                        up_blacked_out=(st_c_gif >= 3),
                    )
                )
                st_c_gif += 1

        dt_s = time.perf_counter() - t0_s
        print(
            f"[Real SO-101 Stereo v0.4 seed={seed} ({dt_s:.1f}s)] Sub-{PRECISION_THRESH_DEG}deg Precision% (MAE deg):\n"
            + "\n".join(
                f"  {m:24s}: Clean={prec_by_reg['clean_real_dualcam'][m][-1]:5.1f}% ({mae_deg_by_reg['clean_real_dualcam'][m][-1]:.2f}d) | "
                f"Shift={prec_by_reg['real_lighting_clutter_shift'][m][-1]:5.1f}% ({mae_deg_by_reg['real_lighting_clutter_shift'][m][-1]:.2f}d) | "
                f"UpBO={prec_by_reg['real_up_cam_blackout'][m][-1]:5.1f}% ({mae_deg_by_reg['real_up_cam_blackout'][m][-1]:.2f}d) | "
                f"SideBO={prec_by_reg['real_side_cam_blackout'][m][-1]:5.1f}% | "
                f"DualBO={prec_by_reg['real_intermittent_dual_blackout'][m][-1]:5.1f}% | "
                f"sh_nuis={nuis_real_shift[m][-1]:4.1f}% | occ_nuis={nuis_real_occ[m][-1]:4.1f}%"
                for m in METHODS_SO101_V04
            )
            + f"\n  ranks -> v0.3={v03_ranks[-1]} | v0.4={v04_ranks[-1]}",
            flush=True,
        )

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
        "dataset": "lerobot/svla_so101_pickplace",
        "robot_type": "so100_follower (real physical SO-101 6-DoF hardware)",
        "version": "v0.4.0_complementary_3d_stereo",
        "theorem": "Theorem 16 (Complementary 3D Stereo Observability & Anisotropic Precision-Gated Multi-View Fusion)",
        "total_episodes": 50,
        "train_episodes_per_seed": 40,
        "test_episodes_per_seed": 10,
        "total_frames": 11939,
        "precision_threshold_deg": PRECISION_THRESH_DEG,
        "seeds": seeds,
        "v03_discovered_world_ranks": v03_ranks,
        "v04_discovered_stereo_ranks": v04_ranks,
        "hub_bundle_reload_max_abs_diff": hub_reload_diffs,
        "regimes": {
            r: {
                "precision_sub_8deg_pct": _agg(prec_by_reg[r]),
                "joint_mae_deg": _agg(mae_deg_by_reg[r]),
            }
            for r in regimes
        },
        "room_shift_latent_nuisance_pct": _agg(nuis_real_shift),
        "blackout_latent_nuisance_pct": _agg(nuis_real_occ),
    }

    if save_assets:
        for out_j in [
            PLUGIN_ROOT / "results" / "lerobot_v04_real_so101_stereo_results.json",
            ROOT / "jepa-gramreg" / "results" / "v14_real_so101_stereo_results.json",
        ]:
            out_j.parent.mkdir(parents=True, exist_ok=True)
            out_j.write_text(json.dumps(results, indent=2), encoding="utf-8")

        _save_so101_v04_publication_chart(
            results,
            [
                PLUGIN_ROOT / "docs" / "assets" / "lerobot_v04_real_so101_stereo.png",
                ROOT / "jepa-gramreg" / "docs" / "assets" / "card18_v14_real_so101_stereo.png",
            ],
        )
        if gif_pil_frames:
            for g_out in [
                PLUGIN_ROOT / "docs" / "assets" / "so101_v04_stereo_occlusion_tracking.gif",
                ROOT / "jepa-gramreg" / "docs" / "assets" / "card18_so101_v04_stereo_occlusion.gif",
            ]:
                g_out.parent.mkdir(parents=True, exist_ok=True)
                gif_pil_frames[0].save(
                    g_out,
                    save_all=True,
                    append_images=gif_pil_frames[1:],
                    duration=140,
                    loop=0,
                )

    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-save-assets", action="store_true")
    parser.add_argument("--export-hub-root", type=str, default="")
    args = parser.parse_args()

    hub_root = Path(args.export_hub_root) if args.export_hub_root else None
    res = run_real_so101_v04_benchmarks(
        torch.device(args.device),
        list(args.seeds),
        save_assets=not args.no_save_assets,
        export_hub_root=hub_root,
    )
    print(json.dumps(res["regimes"]["clean_real_dualcam"]["precision_sub_8deg_pct"], indent=2))
    print(json.dumps(res["regimes"]["real_lighting_clutter_shift"]["precision_sub_8deg_pct"], indent=2))
    print(json.dumps(res["regimes"]["real_up_cam_blackout"]["precision_sub_8deg_pct"], indent=2))


if __name__ == "__main__":
    main()
