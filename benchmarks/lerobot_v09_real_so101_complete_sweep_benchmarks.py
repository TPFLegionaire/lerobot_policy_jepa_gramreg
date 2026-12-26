"""Official 5-Seed Real Physical SO-101 6-DoF Dual-Webcam Complete Column Sweep (`v0.9.0`, Theorem 21).

Evaluates `JEPAGramRegPolicy v0.9.0` (`vision_backbone="spotlight_resnet"`, `include_second_moments=True`,
`affine_contrast_norm=True`, `chunk_head_type="cross_attention"`, `belief_live_passthrough_gate=0.85`,
`selective_bilinear_nullspace_quench=True`, closed-form float64 SPD ridge `calibrate_auxiliary_surrogate_heads`)
head-to-head against official Hugging Face `ACTPolicy` (`resnet18`) alongside `DiffusionPolicy`,
`JEPAGramReg v0.2.0`, `v0.3.0`, and `v0.4.0` across all 5 seeds (`11, 23, 37, 53, 71`) on real physical
`lerobot/svla_so101_pickplace` recordings (`11,939` frames, `50` episodes: `40` train / `10` held-out test per seed).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ["HF_HUB_DISABLE_XET"] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
ROOT = PLUGIN_ROOT.parent
SCRATCH_CACHE = Path(r"C:\Users\manue\.gemini\antigravity\brain\bef6de81-b19e-42e8-a3ee-4ed344b8e919\scratch")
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
from lerobot_policy_jepa_gramreg.modeling_jepa_gramreg import _SpotlightResNetTokenBackbone
from lerobot_v02_act_diffusion_mujoco_benchmarks import DEFAULT_SEEDS, _build_official_act
from lerobot_v03_real_so101_hardware_benchmarks import (
    PRECISION_THRESH_DEG,
    SO101_CHUNK,
    SO101_HW,
    SO101_STRIDE,
    _build_episode_table,
    _measure_so101_nuisance_pct,
    load_real_so101_dataset,
)
from lerobot_v04_real_so101_stereo_benchmarks import (
    _export_verified_so101_hub_bundle,
    apply_real_webcam_perturbation_v04,
)


def _load_so101_fast() -> dict[str, Any]:
    cache_pt = SCRATCH_CACHE / "real_so101_64x64_cache.pt"
    if cache_pt.exists():
        raw = torch.load(cache_pt, weights_only=True)
        return {k: (v.numpy() if isinstance(v, torch.Tensor) else v) for k, v in raw.items()}
    return load_real_so101_dataset(hw=SO101_HW)


def _pretrain_so101_resnet_stem_v09(
    imgs_pre: torch.Tensor,
    device: torch.device,
    seed: int,
    *,
    affine_norm: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Unsupervised salience warm-start for `_SpotlightResNetTokenBackbone` (`16x16` grid) on unlabeled training frames."""
    torch.manual_seed(seed)
    g = torch.Generator(device=device).manual_seed(seed + 41)
    backbone = _SpotlightResNetTokenBackbone(
        in_channels=3,
        token_dim=128,
        local_contrast_norm=True,
        affine_contrast_norm=affine_norm,
    ).to(device)
    tok_filter = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 12)).to(device)
    sp_pool = SpatialSoftmaxPool2d(temperature=0.05).to(device)

    ys = torch.linspace(-1.0, 1.0, SO101_HW, device=device)
    yy, xx = torch.meshgrid(ys, ys, indexing="ij")
    grid64 = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)
    gx = grid64[:, 0].unsqueeze(0)
    gy = grid64[:, 1].unsqueeze(0)
    fg_mask = torch.sigmoid((gy + 0.42) * 14.0)
    xx_img = xx.view(1, 1, SO101_HW, SO101_HW)
    yy_img = yy.view(1, 1, SO101_HW, SO101_HW)

    opt = torch.optim.AdamW([*backbone.parameters(), *tok_filter.parameters()], lr=3.0e-3, weight_decay=1.0e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=220)
    n_tot = imgs_pre.shape[0]
    bsz = 96
    for _ in range(220):
        ix = torch.randint(0, n_tot, (bsz,), generator=g, device=device)
        imgs = imgs_pre[ix]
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
        ]
        pts = torch.stack([F.softmax(m_i, dim=-1) @ grid64 for m_i in modes], dim=1)
        tgt_xy = torch.cat([pts[:, :, 0], pts[:, :, 1]], dim=-1)
        m_64 = torch.stack([F.softmax(m_i, dim=-1) for m_i in modes], dim=1).view(bsz, 12, SO101_HW, SO101_HW)
        tgt_prob_16 = F.avg_pool2d(m_64, kernel_size=4, stride=4).flatten(2) * 16.0

        toks = backbone(imgs_aug)
        kp_logits = tok_filter(toks)
        log_q_16 = F.log_softmax(kp_logits.transpose(1, 2) / 0.08, dim=-1)
        loss_kl = -(tgt_prob_16.detach() * log_q_16).sum(dim=-1).mean()
        pooled, _ = sp_pool.forward_with_attention(kp_logits, grid_hw=backbone.grid_hw)
        loss = F.mse_loss(pooled[:, :24], tgt_xy.detach()) + 0.18 * loss_kl
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    return (
        {k: v.detach().clone() for k, v in backbone.state_dict().items()},
        {k: v.detach().clone() for k, v in tok_filter.state_dict().items()},
    )


def _warm_start_24ch_filter(dst_seq: nn.Module, src_sd: dict[str, torch.Tensor]) -> None:
    assert isinstance(dst_seq, nn.Sequential)
    with torch.no_grad():
        dst_seq[0].weight.copy_(src_sd["0.weight"])
        dst_seq[0].bias.copy_(src_sd["0.bias"])
        dst_seq[1].weight[:12].copy_(src_sd["1.weight"])
        dst_seq[1].bias[:12].copy_(src_sd["1.bias"])


def _save_so101_v09_publication_chart(results: dict[str, Any], out_pngs: list[Path]) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.4), dpi=165)
    fig.patch.set_facecolor("#ffffff")

    keys = [
        "act_official",
        "diffusion_official",
        "jepa_gramreg_v02_concat",
        "jepa_gramreg_v03_belief",
        "jepa_gramreg_v04_stereo",
        "jepa_gramreg_v09_spotlight_resnet",
    ]
    labels = [
        "Official ACT\n(ResNet18)",
        "Official Diffusion\n(DDPM UNet)",
        "JEPAGramReg\nv0.2 (Concat)",
        "JEPAGramReg\nv0.3 (Cam0)",
        "JEPAGramReg\nv0.4 (Stereo)",
        "JEPAGramReg\nv0.9 (ResNet+CA)",
    ]
    colors = ["#64748b", "#f59e0b", "#94a3b8", "#0284c7", "#14b8a6", "#059669"]
    x = np.arange(len(keys))
    w = 0.36

    ax = axes[0, 0]
    m_cl = [results["regimes"]["clean_real_dualcam"]["precision_sub_8deg_pct"][k]["mean"] for k in keys]
    s_cl = [results["regimes"]["clean_real_dualcam"]["precision_sub_8deg_pct"][k]["std"] for k in keys]
    m_sh = [results["regimes"]["real_lighting_clutter_shift"]["precision_sub_8deg_pct"][k]["mean"] for k in keys]
    s_sh = [results["regimes"]["real_lighting_clutter_shift"]["precision_sub_8deg_pct"][k]["std"] for k in keys]
    b1 = ax.bar(x - w / 2, m_cl, w, yerr=s_cl, capsize=3, color="#cbd5e1", edgecolor="#475569", label="Clean Real Studio")
    b2 = ax.bar(x + w / 2, m_sh, w, yerr=s_sh, capsize=3, color=colors, edgecolor="#0f172a", label="OOD Room Light + Glare + Clutter")
    for bar, val, sd in zip(b1, m_cl, s_cl):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 1.4, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.2)
    for bar, val, sd in zip(b2, m_sh, s_sh):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 1.4, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("Sub-8.0 deg Motor Precision (%)", fontsize=9.2)
    ax.set_ylim(0, 112)
    ax.set_title("A. Real SO-101 Clean Studio vs OOD Lighting/Clutter Shift (n=5 seeds)", fontsize=10.2, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.0, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[0, 1]
    m_up = [results["regimes"]["real_up_cam_blackout"]["precision_sub_8deg_pct"][k]["mean"] for k in keys]
    s_up = [results["regimes"]["real_up_cam_blackout"]["precision_sub_8deg_pct"][k]["std"] for k in keys]
    m_si = [results["regimes"]["real_side_cam_blackout"]["precision_sub_8deg_pct"][k]["mean"] for k in keys]
    s_si = [results["regimes"]["real_side_cam_blackout"]["precision_sub_8deg_pct"][k]["std"] for k in keys]
    ax.bar(x - w / 2, m_up, w, yerr=s_up, capsize=3, color="#38bdf8", edgecolor="#0369a1", label="Overhead Webcam Blackout")
    b_si = ax.bar(x + w / 2, m_si, w, yerr=s_si, capsize=3, color=colors, edgecolor="#0f172a", label="Side Webcam Blackout")
    for bar, val, sd in zip(b_si, m_si, s_si):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 1.4, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("Sub-8.0 deg Motor Precision (%)", fontsize=9.2)
    ax.set_ylim(0, 112)
    ax.set_title("B. Single-Webcam USB Drop Survival (Overhead vs Side Blackout)", fontsize=10.2, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.0, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1, 0]
    m_du = [results["regimes"]["real_intermittent_dual_blackout"]["precision_sub_8deg_pct"][k]["mean"] for k in keys]
    s_du = [results["regimes"]["real_intermittent_dual_blackout"]["precision_sub_8deg_pct"][k]["std"] for k in keys]
    b_du = ax.bar(x, m_du, 0.52, yerr=s_du, capsize=3, color=colors, edgecolor="#0f172a")
    for bar, val, sd in zip(b_du, m_du, s_du):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 1.4, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("Sub-8.0 deg Motor Precision (%)", fontsize=9.2)
    ax.set_ylim(0, 112)
    ax.set_title("C. Intermittent Dual-Webcam Total Blackout Survival", fontsize=10.2, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1, 1]
    reg_list = [
        "clean_real_dualcam",
        "real_lighting_clutter_shift",
        "real_up_cam_blackout",
        "real_side_cam_blackout",
        "real_intermittent_dual_blackout",
    ]
    grand = [
        float(np.mean([results["regimes"][rg]["precision_sub_8deg_pct"][k]["mean"] for rg in reg_list]))
        for k in keys
    ]
    b_gr = ax.bar(x, grand, 0.52, color=colors, edgecolor="#0f172a")
    for bar, val in zip(b_gr, grand):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.4, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("5-Regime Grand Average (%)", fontsize=9.2)
    ax.set_ylim(0, 108)
    ax.set_title("D. 5-Regime Grand Average Sub-8.0 deg Precision (Real SO-101)", fontsize=10.2, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Real Physical SO-101 6-DoF Hardware (lerobot/svla_so101_pickplace): LeRobot v0.9.0 Complete Column Sweep",
        fontsize=12.2,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    for p_out in out_pngs:
        p_out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p_out, dpi=165)
    plt.close(fig)


def run_real_so101_v09_sweep(
    device: torch.device,
    seeds: list[int],
    *,
    save_assets: bool = True,
) -> dict[str, Any]:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    register_third_party_plugins()
    PolicyCls = get_policy_class("jepa_gramreg")
    data = _load_so101_fast()

    base_v04_path = PLUGIN_ROOT / "results" / "lerobot_v04_real_so101_stereo_results.json"
    base_v04 = json.loads(base_v04_path.read_text(encoding="utf-8")) if base_v04_path.exists() else {}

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
    live_methods = ["act_official_live", "jepa_gramreg_v09_spotlight_resnet"]
    prec_live: dict[str, dict[str, list[float]]] = {r: {m: [] for m in live_methods} for r in regimes}
    mae_live: dict[str, dict[str, list[float]]] = {r: {m: [] for m in live_methods} for r in regimes}
    nuis_shift_live: dict[str, list[float]] = {m: [] for m in live_methods}
    nuis_occ_live: dict[str, list[float]] = {m: [] for m in live_methods}
    lat_ms_live: dict[str, list[float]] = {m: [] for m in live_methods}
    v09_ranks: list[str] = []
    reload_max_diff = 0.0
    error_count = 0
    total_chunks_evaluated = 0

    up_all_gpu = torch.from_numpy(data["up"]).to(device=device)
    side_all_gpu = torch.from_numpy(data["side"]).to(device=device)
    states_all = torch.from_numpy(data["states"]).to(device=device, dtype=torch.float32)
    actions_all = torch.from_numpy(data["actions"]).to(device=device, dtype=torch.float32)
    t_all0 = time.perf_counter()

    for idx_s, seed in enumerate(seeds):
        t_sd0 = time.perf_counter()
        rng = np.random.default_rng(seed + 3100)
        perm_eps = rng.permutation(50)
        gif_ep = int(data["gif_ep_id"])
        if seed == 11 and gif_ep not in perm_eps[40:]:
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

        sub_pre = curr_ix[:: max(1, n_train // 1024)][:1024]
        up_pre_imgs, side_pre_imgs = _fetch_imgs(sub_pre)

        _, te_curr_np, _, _, _, _ = _build_episode_table(test_eps, data)
        te_sub = torch.from_numpy(te_curr_np[:: max(1, len(te_curr_np) // 256)][:256]).to(device=device, dtype=torch.long)
        te_up_cl, te_side_cl = _fetch_imgs(te_sub)
        te_st_n = (states_all[te_sub] - st_mean) / st_std
        te_up_sh, te_side_sh = apply_real_webcam_perturbation_v04(
            te_up_cl, te_side_cl, te_st_n, regime="real_lighting_clutter_shift", step_idx=5
        )
        te_up_oc, te_side_oc = apply_real_webcam_perturbation_v04(
            te_up_cl, te_side_cl, te_st_n, regime="real_up_cam_blackout", step_idx=5
        )

        trained: dict[str, Any] = {}
        xx_lin = torch.linspace(-1.0, 1.0, SO101_HW, device=device)
        yy_g, xx_g = torch.meshgrid(xx_lin, xx_lin, indexing="ij")
        xx_img = xx_g.view(1, 1, SO101_HW, SO101_HW)
        yy_img = yy_g.view(1, 1, SO101_HW, SO101_HW)

        for m in live_methods:
            g = torch.Generator(device=device).manual_seed(seed + 4100)
            torch.manual_seed(seed + 4200)
            is_act = m == "act_official_live"
            n_steps = 460 if is_act else 620
            bsz = 112

            if is_act:
                policy: Any = _build_official_act(in_ft, out_ft, device)
                opt = torch.optim.AdamW(policy.parameters(), lr=2.5e-4, weight_decay=1.0e-4)
                sched: Any = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps)
                ema_params: dict[str, torch.Tensor] | None = None
            else:
                up_stem_r, up_filt_r = _pretrain_so101_resnet_stem_v09(up_pre_imgs, device, seed + 31, affine_norm=True)
                side_stem_r, side_filt_r = _pretrain_so101_resnet_stem_v09(side_pre_imgs, device, seed + 59, affine_norm=True)
                cfg_j: JEPAGramRegConfig = make_policy_config(  # type: ignore[assignment]
                    "jepa_gramreg",
                    input_features=in_ft,
                    output_features=out_ft,
                    vision_backbone="spotlight_resnet",
                    spotlight_temperature=0.05,
                    include_second_moments=True,
                    local_contrast_norm=True,
                    affine_contrast_norm=True,
                    latent_dim=128,
                    hidden_dim=384,
                    spatial_channels=24,
                    attended_value_dim=12,
                    dropout=0.02,
                    chunk_size=SO101_CHUNK,
                    n_action_steps=SO101_STRIDE,
                    gramreg_mode="auto",
                    nullspace_weight=0.05,
                    chunk_head_type="cross_attention",
                    cross_attn_heads=6,
                    cross_attn_layers=2,
                    use_belief_filter=True,
                    belief_include_velocity=False,
                    belief_anisotropic_precision=True,
                    belief_live_passthrough_gate=0.85,
                    chunk_encoder_grad_scale=1.0,
                    selective_bilinear_nullspace_quench=True,
                    stereo_complementary_dims=42,
                    belief_camera_dropout_prob=0.22,
                    belief_loss_coeff=1.40,
                    fisher_wachter_safety=1.45,
                    impulse_cca_safety=1.35,
                    ctc_window_size=0,
                    gramreg_warmup_steps=48,
                    subspace_lock_steps=0,
                    action_chunk_coeff=10.0,
                    jepa_pred_coeff=0.30,
                    idm_coeff=0.35,
                    gramreg_coeff=0.10,
                    use_contact_switch_mpc=False,
                    device=str(device),
                )
                policy = PolicyCls(cfg_j).to(device)
                assert policy.encoder.cam_conv_backbones is not None and policy.encoder.cam_token_filters is not None
                policy.encoder.cam_conv_backbones[0].load_state_dict(up_stem_r)
                policy.encoder.cam_conv_backbones[1].load_state_dict(side_stem_r)
                _warm_start_24ch_filter(policy.encoder.cam_token_filters[0], up_filt_r)
                _warm_start_24ch_filter(policy.encoder.cam_token_filters[1], side_filt_r)

                stem_params = [
                    *policy.encoder.cam_conv_backbones.parameters(),
                    *policy.encoder.cam_token_filters.parameters(),
                ]
                stem_ids = {id(p_i) for p_i in stem_params}
                rest_params = [p_h for p_h in policy.parameters() if p_h.requires_grad and id(p_h) not in stem_ids]
                opt = torch.optim.AdamW(
                    [{"params": stem_params, "lr": 4.5e-4}, {"params": rest_params, "lr": 7.5e-4}],
                    weight_decay=1.5e-4,
                )
                warmup_s = 45

                def _lr_lambda(step_cur: int) -> float:
                    if step_cur < warmup_s:
                        return 0.12 + 0.88 * (float(step_cur) / float(warmup_s))
                    prog = float(step_cur - warmup_s) / float(max(1, n_steps - warmup_s))
                    return 0.05 + 0.95 * 0.5 * (1.0 + float(np.cos(np.pi * prog)))

                sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
                ema_params = {k: v.detach().clone() for k, v in policy.named_parameters() if v.requires_grad}

            policy.train()
            zero_tok_b = torch.zeros((bsz, 1), device=device, dtype=torch.float32)

            for st_i in range(n_steps):
                ix_b = torch.randint(0, n_train, (bsz,), generator=g, device=device)
                c_rows = curr_ix[ix_b]
                u_c, s_c = _fetch_imgs(c_rows)
                wb_tr = 0.85 + 0.30 * torch.rand((bsz, 3, 1, 1), generator=g, device=device)

                if is_act:
                    u_in = torch.clamp(u_c * wb_tr, 0.0, 1.0)
                    s_in = torch.clamp(s_c * wb_tr, 0.0, 1.0)
                    loss, _ = policy(
                        {
                            "observation.images.up": u_in,
                            "observation.images.side": s_in,
                            "observation.state": zero_tok_b,
                            "action": chunks_norm[ix_b],
                            "action_is_pad": cpad[ix_b],
                            "pad.time.action": cpad[ix_b],
                        }
                    )
                else:
                    u_n, s_n = _fetch_imgs(next_ix[ix_b])
                    u_p, s_p = _fetch_imgs(prev_ix[ix_b])
                    if (st_i % 6) == 5:
                        wb_j = 0.65 + 0.70 * torch.rand((bsz, 3, 1, 1), generator=g, device=device)
                        vig = 1.0 - (0.25 * torch.rand((bsz, 1, 1, 1), generator=g, device=device)) * (xx_img**2 + yy_img**2)
                        cx = (torch.rand((bsz, 1, 1, 1), generator=g, device=device) * 1.5) - 0.75
                        cy = (torch.rand((bsz, 1, 1, 1), generator=g, device=device) * 1.5) - 0.75
                        dome = torch.exp(-((xx_img - cx) ** 2 + (yy_img - cy) ** 2) / (2.0 * 0.18 * 0.18))
                        dcol = 0.45 * torch.rand((bsz, 3, 1, 1), generator=g, device=device)
                        bg_band = torch.sigmoid((-0.46 - yy_img) * 18.0)
                        bg_cx = (torch.rand((bsz, 1, 1, 1), generator=g, device=device) * 1.6) - 0.8
                        bg_blob = bg_band * torch.exp(-((xx_img - bg_cx) ** 2) / (2.0 * 0.20 * 0.20))
                        bg_col = 0.48 * torch.rand((bsz, 3, 1, 1), generator=g, device=device)

                        def _sh(im: torch.Tensor) -> torch.Tensor:
                            return torch.clamp(im * wb_j * vig + dcol * dome + bg_col * bg_blob, 0.0, 1.0)

                        u_in, s_in = _sh(u_c), _sh(s_c)
                        u_n_in, s_n_in = _sh(u_n), _sh(s_n)
                        u_p_in, s_p_in = _sh(u_p), _sh(s_p)
                    else:
                        u_in = torch.clamp(u_c * wb_tr, 0.0, 1.0)
                        s_in = torch.clamp(s_c * wb_tr, 0.0, 1.0)
                        u_n_in = torch.clamp(u_n * wb_tr, 0.0, 1.0)
                        s_n_in = torch.clamp(s_n * wb_tr, 0.0, 1.0)
                        u_p_in = torch.clamp(u_p * wb_tr, 0.0, 1.0)
                        s_p_in = torch.clamp(s_p * wb_tr, 0.0, 1.0)
                    pa_b = (actions_all[prev_ix[ix_b]] - act_mean) / act_std
                    pa_b = torch.where(prev_pad[ix_b].unsqueeze(-1), torch.zeros_like(pa_b), pa_b)
                    loss, _ = policy(
                        {
                            "observation.images.up": u_in,
                            "observation.images.side": s_in,
                            "observation.state": zero_tok_b,
                            "next.observation.images.up": u_n_in,
                            "next.observation.images.side": s_n_in,
                            "next.observation.state": zero_tok_b,
                            "prev.observation.images.up": u_p_in,
                            "prev.observation.images.side": s_p_in,
                            "prev.observation.state": zero_tok_b,
                            "prev.action": pa_b,
                            "prev_is_pad": prev_pad[ix_b],
                            "action": chunks_norm[ix_b],
                            "pad.time.action": cpad[ix_b],
                        }
                    )

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 2.0)
                opt.step()
                sched.step()
                if ema_params is not None and st_i >= 160:
                    with torch.no_grad():
                        for k_p, v_p in policy.named_parameters():
                            if k_p in ema_params:
                                ema_params[k_p].mul_(0.985).add_(v_p.detach(), alpha=0.015)

            if ema_params is not None:
                with torch.no_grad():
                    for k_p, v_p in policy.named_parameters():
                        if k_p in ema_params:
                            v_p.copy_(ema_params[k_p])
                if isinstance(policy, JEPAGramRegPolicy):
                    ix_lk = torch.randint(0, n_train, (512,), generator=g, device=device)
                    ul0, sl0 = _fetch_imgs(curr_ix[ix_lk])
                    ul1, sl1 = _fetch_imgs(next_ix[ix_lk])
                    dc_l, dw_l = policy.lock_world_subspace(
                        {
                            "observation.images.up": ul0,
                            "observation.images.side": sl0,
                            "observation.state": torch.zeros((512, 1), device=device, dtype=torch.float32),
                            "next.observation.images.up": ul1,
                            "next.observation.images.side": sl1,
                            "next.observation.state": torch.zeros((512, 1), device=device, dtype=torch.float32),
                            "action": chunks_norm[ix_lk],
                        }
                    )
                    v09_ranks.append(f"dc={dc_l},dw={dw_l}/128")

            policy.eval()
            if isinstance(policy, JEPAGramRegPolicy):
                cal_batches: list[dict[str, torch.Tensor]] = []
                for s_off in range(0, n_train, 256):
                    ix_c = torch.arange(s_off, min(n_train, s_off + 256), device=device, dtype=torch.long)
                    uc_cal, sc_cal = _fetch_imgs(curr_ix[ix_c])
                    cal_batches.append(
                        {
                            "observation.images.up": uc_cal,
                            "observation.images.side": sc_cal,
                            "observation.state": torch.zeros((ix_c.shape[0], 1), device=device, dtype=torch.float32),
                        }
                    )
                g_cal = torch.Generator(device=device).manual_seed(seed + 7700)
                for _ in range(12):
                    ix_c = torch.randint(0, n_train, (256,), generator=g_cal, device=device)
                    uc_cal, sc_cal = _fetch_imgs(curr_ix[ix_c])
                    wb_c = 0.65 + 0.70 * torch.rand((256, 3, 1, 1), generator=g_cal, device=device)
                    vig_c = 1.0 - (0.25 * torch.rand((256, 1, 1, 1), generator=g_cal, device=device)) * (xx_img**2 + yy_img**2)
                    cx_c = (torch.rand((256, 1, 1, 1), generator=g_cal, device=device) * 1.5) - 0.75
                    cy_c = (torch.rand((256, 1, 1, 1), generator=g_cal, device=device) * 1.5) - 0.75
                    dome_c = torch.exp(-((xx_img - cx_c) ** 2 + (yy_img - cy_c) ** 2) / (2.0 * 0.18 * 0.18))
                    dcol_c = 0.45 * torch.rand((256, 3, 1, 1), generator=g_cal, device=device)
                    bg_b = torch.sigmoid((-0.46 - yy_img) * 18.0)
                    bg_c = 0.45 * torch.rand((256, 3, 1, 1), generator=g_cal, device=device)
                    uc_cal = torch.clamp(uc_cal * wb_c * vig_c + dcol_c * dome_c + bg_c * bg_b, 0.0, 1.0)
                    sc_cal = torch.clamp(sc_cal * wb_c * vig_c + dcol_c * dome_c + bg_c * bg_b, 0.0, 1.0)
                    cal_batches.append(
                        {
                            "observation.images.up": uc_cal,
                            "observation.images.side": sc_cal,
                            "observation.state": torch.zeros((256, 1), device=device, dtype=torch.float32),
                        }
                    )
                policy.calibrate_auxiliary_surrogate_heads(cal_batches, kp_ridge=4.0, grid_ridge=250.0)

            trained[m] = policy
            m_nuis_tag = "act_official" if is_act else m
            nuis_shift_live[m].append(
                round(_measure_so101_nuisance_pct(m_nuis_tag, policy, te_up_cl, te_side_cl, te_up_sh, te_side_sh, te_st_n), 2)
            )
            nuis_occ_live[m].append(
                round(_measure_so101_nuisance_pct(m_nuis_tag, policy, te_up_cl, te_side_cl, te_up_oc, te_side_oc, te_st_n), 2)
            )

        # Interleaved single-step inference latency benchmark (A, B, A, B x 7 rounds, benchmark-checklist Q5)
        obs_1 = {
            "observation.images.up": te_up_cl[:1],
            "observation.images.side": te_side_cl[:1],
            "observation.state": torch.zeros((1, 1), device=device, dtype=torch.float32),
        }
        for m in live_methods:
            trained[m].reset()
            for _ in range(4):
                with torch.no_grad():
                    _ = trained[m].predict_action_chunk(obs_1)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        round_lats: dict[str, list[float]] = {m: [] for m in live_methods}
        for _ in range(7):
            for m in live_methods:
                trained[m].reset()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t_l0 = time.perf_counter()
                with torch.no_grad():
                    for _ in range(5):
                        _ = trained[m].predict_action_chunk(obs_1)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                round_lats[m].append(1000.0 * (time.perf_counter() - t_l0) / 5.0)
        for m in live_methods:
            lat_ms_live[m].append(round(float(np.median(round_lats[m])), 3))

        if idx_s == 0:
            pol_v09 = trained["jepa_gramreg_v09_spotlight_resnet"]
            assert isinstance(pol_v09, JEPAGramRegPolicy)
            bundle_tmp = ROOT / "lerobot_policy_jepa_gramreg" / "results" / "_verified_v09_so101_bundle"
            reload_max_diff = _export_verified_so101_hub_bundle(
                pol_v09,
                bundle_tmp,
                act_mean=act_mean,
                act_std=act_std,
                sample_obs=obs_1,
                seed=seed,
                version_tag="0.9.0",
            )

        ep_rows_list = [np.nonzero(data["ep_idx"] == int(eid))[0] for eid in test_eps]
        ep_step_tables = [
            [int(r_arr[t]) for t in range(0, len(r_arr) - SO101_CHUNK, SO101_STRIDE)]
            for r_arr in ep_rows_list
        ]
        n_te_eps = len(ep_step_tables)
        max_ep_steps = max(len(st_l) for st_l in ep_step_tables)

        for m, policy in trained.items():
            is_stateful = isinstance(policy, JEPAGramRegPolicy) and policy.belief_filter is not None
            for reg_name in regimes:
                chunk_maes_deg: list[float] = []
                if is_stateful:
                    policy.reset()
                    zero_tok_e = torch.zeros((n_te_eps, 1), device=device, dtype=torch.float32)
                    for step_counter in range(max_ep_steps):
                        r_batch = [st_l[min(step_counter, len(st_l) - 1)] for st_l in ep_step_tables]
                        rt_t = torch.tensor(r_batch, device=device, dtype=torch.long)
                        u0, s0 = _fetch_imgs(rt_t)
                        st_glare = (states_all[rt_t] - st_mean) / st_std
                        u_ev, s_ev = apply_real_webcam_perturbation_v04(
                            u0, s0, st_glare, regime=reg_name, step_idx=step_counter
                        )
                        obs_d = {
                            "observation.images.up": u_ev,
                            "observation.images.side": s_ev,
                            "observation.state": zero_tok_e,
                        }
                        with torch.no_grad():
                            pred_ch_n = policy.predict_action_chunk(obs_d)
                            if not bool(torch.isfinite(pred_ch_n).all().item()):
                                error_count += 1
                            assert isinstance(policy, JEPAGramRegPolicy) and policy.belief_filter is not None
                            policy.belief_filter.record_action(pred_ch_n[:, 0, :])
                        pred_deg_all = (pred_ch_n * act_std.unsqueeze(1) + act_mean.unsqueeze(1)).detach().cpu().numpy()
                        for e_i, st_l in enumerate(ep_step_tables):
                            if step_counter < len(st_l):
                                t_off = step_counter * SO101_STRIDE
                                gt_rows = ep_rows_list[e_i][t_off : t_off + SO101_CHUNK]
                                chunk_maes_deg.append(float(np.abs(pred_deg_all[e_i] - data["actions"][gt_rows]).mean()))
                else:
                    policy.reset()
                    for step_counter in range(max_ep_steps):
                        act_e_ix = [e_i for e_i, st_l in enumerate(ep_step_tables) if step_counter < len(st_l)]
                        if not act_e_ix:
                            continue
                        rt_t = torch.tensor([ep_step_tables[e_i][step_counter] for e_i in act_e_ix], device=device, dtype=torch.long)
                        u0, s0 = _fetch_imgs(rt_t)
                        st_glare = (states_all[rt_t] - st_mean) / st_std
                        u_ev, s_ev = apply_real_webcam_perturbation_v04(
                            u0, s0, st_glare, regime=reg_name, step_idx=step_counter
                        )
                        obs_d = {
                            "observation.images.up": u_ev,
                            "observation.images.side": s_ev,
                            "observation.state": torch.zeros((len(act_e_ix), 1), device=device, dtype=torch.float32),
                        }
                        with torch.no_grad():
                            pred_ch_n = policy.predict_action_chunk(obs_d)
                            if not bool(torch.isfinite(pred_ch_n).all().item()):
                                error_count += 1
                        pred_deg_all = (pred_ch_n * act_std.unsqueeze(1) + act_mean.unsqueeze(1)).detach().cpu().numpy()
                        for b_pos, e_i in enumerate(act_e_ix):
                            t_off = step_counter * SO101_STRIDE
                            gt_rows = ep_rows_list[e_i][t_off : t_off + SO101_CHUNK]
                            chunk_maes_deg.append(float(np.abs(pred_deg_all[b_pos] - data["actions"][gt_rows]).mean()))

                arr_m = np.array(chunk_maes_deg, dtype=np.float64)
                total_chunks_evaluated += int(arr_m.size)
                prec_live[reg_name][m].append(round(float((arr_m < PRECISION_THRESH_DEG).mean() * 100.0), 2))
                mae_live[reg_name][m].append(round(float(arr_m.mean()), 2))

        print(
            f"[Real SO-101 v0.9 seed={seed} ({time.perf_counter()-t_sd0:.1f}s)]\n"
            + "\n".join(
                f"  {m:34s} ({lat_ms_live[m][-1]:.2f}ms): "
                f"Clean={prec_live['clean_real_dualcam'][m][-1]:5.2f}% ({mae_live['clean_real_dualcam'][m][-1]:.2f}d) | "
                f"Shift={prec_live['real_lighting_clutter_shift'][m][-1]:5.1f}% ({mae_live['real_lighting_clutter_shift'][m][-1]:.2f}d) | "
                f"UpBlk={prec_live['real_up_cam_blackout'][m][-1]:5.1f}% | "
                f"SideBlk={prec_live['real_side_cam_blackout'][m][-1]:5.1f}% | "
                f"DualBlk={prec_live['real_intermittent_dual_blackout'][m][-1]:5.1f}%"
                for m in live_methods
            ),
            flush=True,
        )

    def _agg_vec(v: list[float]) -> dict[str, Any]:
        arr = np.asarray(v, dtype=np.float64)
        return {
            "mean": round(float(arr.mean()), 2),
            "std": round(float(arr.std(ddof=0)), 2),
            "median": round(float(np.median(arr)), 2),
            "min": round(float(arr.min()), 2),
            "max": round(float(arr.max()), 2),
            "per_seed": [round(float(x), 2) for x in v],
        }

    merged_regimes: dict[str, Any] = {}
    for r in regimes:
        p_dict = dict(base_v04.get("regimes", {}).get(r, {}).get("precision_sub_8deg_pct", {}))
        m_dict = dict(base_v04.get("regimes", {}).get(r, {}).get("joint_mae_deg", {}))
        p_dict["act_official"] = _agg_vec(prec_live[r]["act_official_live"])
        m_dict["act_official"] = _agg_vec(mae_live[r]["act_official_live"])
        if "act_official" in base_v04.get("regimes", {}).get(r, {}).get("precision_sub_8deg_pct", {}):
            p_dict["act_official_v04_cached"] = base_v04["regimes"][r]["precision_sub_8deg_pct"]["act_official"]
            m_dict["act_official_v04_cached"] = base_v04["regimes"][r]["joint_mae_deg"]["act_official"]
        p_dict["jepa_gramreg_v09_spotlight_resnet"] = _agg_vec(prec_live[r]["jepa_gramreg_v09_spotlight_resnet"])
        m_dict["jepa_gramreg_v09_spotlight_resnet"] = _agg_vec(mae_live[r]["jepa_gramreg_v09_spotlight_resnet"])
        merged_regimes[r] = {
            "precision_sub_8deg_pct": p_dict,
            "joint_mae_deg": m_dict,
        }

    nuis_sh = dict(base_v04.get("room_shift_latent_nuisance_pct", {}))
    nuis_sh["act_official"] = _agg_vec(nuis_shift_live["act_official_live"])
    nuis_sh["jepa_gramreg_v09_spotlight_resnet"] = _agg_vec(nuis_shift_live["jepa_gramreg_v09_spotlight_resnet"])

    nuis_oc = dict(base_v04.get("blackout_latent_nuisance_pct", {}))
    nuis_oc["act_official"] = _agg_vec(nuis_occ_live["act_official_live"])
    nuis_oc["jepa_gramreg_v09_spotlight_resnet"] = _agg_vec(nuis_occ_live["jepa_gramreg_v09_spotlight_resnet"])

    results = {
        "dataset": "lerobot/svla_so101_pickplace",
        "robot_type": "so100_follower (real physical SO-101 6-DoF hardware)",
        "version": "v0.9.0_spotlight_resnet_cross_attention_complete_sweep",
        "theorem": "Theorem 21 (Second-Order Spatial Orientation Moments, Cross-Attention Chunking & Live-Passthrough Stereo Belief)",
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "elapsed_sec": round(time.perf_counter() - t_all0, 1),
        "total_episodes": 50,
        "train_episodes_per_seed": 40,
        "test_episodes_per_seed": 10,
        "total_frames": 11939,
        "precision_threshold_deg": PRECISION_THRESH_DEG,
        "seeds": seeds,
        "v09_locked_world_ranks": v09_ranks,
        "interleaved_step_latency_ms": {
            "act_official": _agg_vec(lat_ms_live["act_official_live"]),
            "jepa_gramreg_v09_spotlight_resnet": _agg_vec(lat_ms_live["jepa_gramreg_v09_spotlight_resnet"]),
        },
        "hub_bundle_reload_max_abs_diff": {
            "lerobot-jepa-gramreg-so101-v09": reload_max_diff,
        },
        "total_chunks_evaluated": total_chunks_evaluated,
        "error_count": error_count,
        "regimes": merged_regimes,
        "room_shift_latent_nuisance_pct": nuis_sh,
        "blackout_latent_nuisance_pct": nuis_oc,
    }

    if save_assets:
        for out_j in (
            PLUGIN_ROOT / "results" / "lerobot_v09_real_so101_complete_sweep_results.json",
            ROOT / "jepa-gramreg" / "results" / "v19_real_so101_complete_sweep_results.json",
        ):
            out_j.parent.mkdir(parents=True, exist_ok=True)
            out_j.write_text(json.dumps(results, indent=2), encoding="utf-8")

        _save_so101_v09_publication_chart(
            results,
            [
                PLUGIN_ROOT / "docs" / "assets" / "lerobot_v09_real_so101_complete_sweep.png",
                ROOT / "jepa-gramreg" / "docs" / "assets" / "card25b_v19_real_so101_complete_sweep.png",
            ],
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-save-assets", action="store_true")
    args = parser.parse_args()

    res = run_real_so101_v09_sweep(
        torch.device(args.device),
        list(args.seeds),
        save_assets=not args.no_save_assets,
    )
    print("\n=== REAL SO-101 v0.9.0 5-SEED SUMMARY ===", flush=True)
    for rg in res["regimes"]:
        p_d = res["regimes"][rg]["precision_sub_8deg_pct"]
        m_d = res["regimes"][rg]["joint_mae_deg"]
        print(
            f"  {rg:32s}: v0.9.0 = {p_d['jepa_gramreg_v09_spotlight_resnet']['mean']:5.2f}% +/- {p_d['jepa_gramreg_v09_spotlight_resnet']['std']:4.2f}% "
            f"({m_d['jepa_gramreg_v09_spotlight_resnet']['mean']:.2f} deg) | "
            f"ACT = {p_d['act_official']['mean']:5.2f}% ({m_d['act_official']['mean']:.2f} deg)",
            flush=True,
        )


if __name__ == "__main__":
    main()
