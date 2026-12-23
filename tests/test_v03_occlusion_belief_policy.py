"""Intent-verifying tests for lerobot_policy_jepa_gramreg v0.3.0 Multi-Camera Occlusion Belief Filtering."""

from __future__ import annotations

import json
from pathlib import Path

from lerobot.configs.types import FeatureType, PolicyFeature
import torch

from lerobot_policy_jepa_gramreg import JEPAGramRegConfig, JEPAGramRegPolicy


def _dual_cam_features(img_hw: int = 32) -> tuple[dict[str, PolicyFeature], dict[str, PolicyFeature]]:
    in_ft = {
        "observation.images.up": PolicyFeature(type=FeatureType.VISUAL, shape=(3, img_hw, img_hw)),
        "observation.images.side": PolicyFeature(type=FeatureType.VISUAL, shape=(3, img_hw, img_hw)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(4,)),
    }
    out_ft = {
        "action": PolicyFeature(type=FeatureType.ACTION, shape=(3,)),
    }
    return in_ft, out_ft


def _render_spot(pos_xy: torch.Tensor, hw: int = 32) -> torch.Tensor:
    """Render crisp `[B, 3, H, W]` Gaussian spot centered at `pos_xy in [-0.7, 0.7]^2`."""
    bsz = pos_xy.shape[0]
    ys = torch.linspace(-1.0, 1.0, hw, device=pos_xy.device)
    xs = torch.linspace(-1.0, 1.0, hw, device=pos_xy.device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    dx = gx.unsqueeze(0) - pos_xy[:, 0].view(bsz, 1, 1)
    dy = gy.unsqueeze(0) - pos_xy[:, 1].view(bsz, 1, 1)
    spot = torch.exp(-(dx * dx + dy * dy) / (2.0 * 0.12 * 0.12))
    img = torch.stack([spot, 0.6 * spot, 0.2 * spot], dim=1)
    return img.clamp(0.0, 1.0)


def test_dual_camera_belief_policy_zero_unused_params_and_single_camera_blackout_immunity() -> None:
    """v0.3.0 dual-camera policy must have zero unused DDP params and survive complete overhead blackout or NaN."""
    torch.manual_seed(1301)
    in_ft, out_ft = _dual_cam_features(img_hw=32)

    cfg_v03 = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        latent_dim=8,
        hidden_dim=64,
        spatial_channels=6,
        attended_value_dim=0,
        chunk_size=4,
        n_action_steps=2,
        use_belief_filter=True,
        belief_camera_dropout_prob=0.35,
        use_contact_switch_mpc=False,
        device="cpu",
    )
    pol = JEPAGramRegPolicy(cfg_v03)
    pol.train()

    # Train on a synthetic 2-view spot -> target action task with prev.observation.* history
    opt = torch.optim.AdamW(pol.parameters(), lr=3.0e-3)
    bsz = 24
    for step_i in range(45):
        p_prev = (torch.rand(bsz, 2) * 1.2) - 0.6
        a_prev = (torch.rand(bsz, 3) * 0.4) - 0.2
        p_curr = (p_prev + 0.5 * a_prev[:, :2]).clamp(-0.7, 0.7)
        target_a = torch.cat([-1.2 * p_curr, torch.full((bsz, 1), 0.25)], dim=-1).clamp(-1.0, 1.0)
        act_chunk = target_a.unsqueeze(1).expand(bsz, 4, 3).clone()
        p_next = (p_curr + 0.5 * target_a[:, :2]).clamp(-0.7, 0.7)

        batch = {
            "prev.observation.images.up": _render_spot(p_prev),
            "prev.observation.images.side": _render_spot(p_prev.flip(-1)),
            "prev.observation.state": torch.zeros(bsz, 4),
            "prev.action": a_prev,
            "observation.images.up": _render_spot(p_curr),
            "observation.images.side": _render_spot(p_curr.flip(-1)),
            "observation.state": torch.zeros(bsz, 4),
            "next.observation.images.up": _render_spot(p_next),
            "next.observation.images.side": _render_spot(p_next.flip(-1)),
            "next.observation.state": torch.zeros(bsz, 4),
            "action": act_chunk,
        }
        opt.zero_grad()
        loss, info = pol(batch)
        assert torch.isfinite(loss)
        loss.backward()
        if step_i == 0:
            unused = [n for n, p in pol.named_parameters() if p.requires_grad and p.grad is None]
            assert unused == [], f"Unused trainable parameters in dual-camera v0.3.0: {unused}"
        opt.step()

    assert "belief_loss" in info

    # Test single-camera blackout & NaN dropout invariance at inference:
    # When overhead camera ('up') is blacked out (-1.75 constant MEAN_STD) vs NaN, action must match exactly!
    pol.eval()
    p_test = torch.tensor([[0.45, -0.35]])
    side_clean = _render_spot(p_test.flip(-1))
    up_black = torch.full_like(side_clean, -1.75)
    up_nan = torch.full_like(side_clean, float("nan"))

    pol.reset()
    a_black = pol.select_action(
        {"observation.images.up": up_black, "observation.images.side": side_clean, "observation.state": torch.zeros(1, 4)}
    )
    pol.reset()
    a_nan = pol.select_action(
        {"observation.images.up": up_nan, "observation.images.side": side_clean, "observation.state": torch.zeros(1, 4)}
    )
    assert torch.isfinite(a_black).all()
    assert torch.allclose(a_black, a_nan, atol=1.0e-6)

    # Multi-step total-blackout coasting across n_action_steps=2 chunk queue:
    # Step 0 sees both cameras -> queues 2 actions & pops step 0; Step 1 & Step 2 see total blackout on BOTH cameras!
    pol.reset()
    obs_clean = {
        "observation.images.up": _render_spot(p_test),
        "observation.images.side": side_clean,
        "observation.state": torch.zeros(1, 4),
    }
    _ = pol.select_action(obs_clean)  # Step 0 (populates belief + action queue [a0, a1])
    obs_total_blackout = {
        "observation.images.up": up_black,
        "observation.images.side": up_black.clone(),
        "observation.state": torch.zeros(1, 4),
    }
    a_step1 = pol.select_action(obs_total_blackout)  # Step 1 (intermediate queued step propagates 1-step belief!)
    a_step2 = pol.select_action(obs_total_blackout)  # Step 2 (re-plans chunk from propagated causal U_world belief!)
    assert torch.isfinite(a_step1).all() and torch.isfinite(a_step2).all()
    assert pol.belief_filter is not None
    assert pol.belief_filter._belief_state is not None
    assert float(pol.belief_filter._belief_state.norm().item()) > 1.0e-3


def test_v020_legacy_checkpoint_without_use_belief_filter_loads_cleanly(tmp_path: Path) -> None:
    """Published v0.2.0 checkpoints without `use_belief_filter` in config.json must auto-migrate with 0.0 diff."""
    torch.manual_seed(1302)
    in_ft, out_ft = _dual_cam_features(img_hw=32)
    cfg_v02 = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        latent_dim=8,
        hidden_dim=48,
        spatial_channels=4,
        attended_value_dim=0,
        chunk_size=4,
        n_action_steps=2,
        use_belief_filter=False,
        use_contact_switch_mpc=False,
        device="cpu",
    )
    pol_v02 = JEPAGramRegPolicy(cfg_v02)
    ckpt = tmp_path / "legacy_v020_dual_cam"
    pol_v02.save_pretrained(ckpt)

    cfg_p = ckpt / "config.json"
    raw = json.loads(cfg_p.read_text(encoding="utf-8"))
    for v03_key in (
        "use_belief_filter",
        "belief_include_velocity",
        "belief_init_prior_precision",
        "belief_init_camera_precision",
        "belief_velocity_ema_beta",
        "belief_camera_dropout_prob",
        "belief_loss_coeff",
    ):
        raw.pop(v03_key, None)
    cfg_p.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    reloaded = JEPAGramRegPolicy.from_pretrained(ckpt)
    assert reloaded.config.use_belief_filter is False
    assert reloaded.belief_filter is None

    obs = {
        "observation.images.up": torch.rand(1, 3, 32, 32),
        "observation.images.side": torch.rand(1, 3, 32, 32),
        "observation.state": torch.randn(1, 4),
    }
    pol_v02.reset()
    reloaded.reset()
    assert torch.allclose(pol_v02.select_action(obs), reloaded.select_action(obs), atol=1.0e-6)


def test_v030_warmup_belief_stopgrad_and_frozen_stem_aux_proj_roundtrip(tmp_path: Path) -> None:
    """Belief calibration during warmup must never cause concave Camera-0 blow-up, and aux_cam_proj must persist."""
    torch.manual_seed(1309)
    in_ft, out_ft = _dual_cam_features(img_hw=32)
    cfg = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        latent_dim=8,
        hidden_dim=64,
        spatial_channels=6,
        attended_value_dim=0,
        chunk_size=4,
        n_action_steps=2,
        use_belief_filter=True,
        belief_include_velocity=False,
        belief_camera_dropout_prob=0.35,
        gramreg_warmup_steps=20,
        subspace_lock_steps=24,
        use_contact_switch_mpc=False,
        device="cpu",
    )
    pol = JEPAGramRegPolicy(cfg)
    assert pol.encoder.cam_conv_backbones is not None and pol.encoder.cam_token_filters is not None
    # Freeze camera stems to exercise frozen-stem 2D-keypoint group CTC selection & persistence
    for mod in [*pol.encoder.cam_conv_backbones, *pol.encoder.cam_token_filters]:
        for p in mod.parameters():
            p.requires_grad_(False)

    pol.train()
    opt = torch.optim.AdamW([p for p in pol.parameters() if p.requires_grad], lr=5.0e-3)
    bsz = 32
    max_belief_loss = 0.0
    for _ in range(30):
        p0 = (torch.rand(bsz, 2) * 1.2) - 0.6
        a0 = (torch.rand(bsz, 3) * 0.4) - 0.2
        p1 = (p0 + 0.5 * a0[:, :2]).clamp(-0.7, 0.7)
        a1 = torch.cat([-1.1 * p1, torch.zeros((bsz, 1))], dim=-1).clamp(-1.0, 1.0)
        p2 = (p1 + 0.5 * a1[:, :2]).clamp(-0.7, 0.7)
        batch = {
            "prev.observation.images.up": _render_spot(p0),
            "prev.observation.images.side": _render_spot(p0.flip(-1)),
            "prev.observation.state": torch.zeros(bsz, 4),
            "prev.action": a0,
            "prev_is_pad": torch.zeros(bsz, dtype=torch.bool),
            "observation.images.up": _render_spot(p1),
            "observation.images.side": _render_spot(p1.flip(-1)),
            "observation.state": torch.zeros(bsz, 4),
            "next.observation.images.up": _render_spot(p2),
            "next.observation.images.side": _render_spot(p2.flip(-1)),
            "next.observation.state": torch.zeros(bsz, 4),
            "action": a1.unsqueeze(1).expand(bsz, 4, 3).clone(),
        }
        opt.zero_grad()
        loss, info = pol(batch)
        assert torch.isfinite(loss)
        max_belief_loss = max(max_belief_loss, float(info["belief_loss"]))
        loss.backward()
        opt.step()

    # Without Camera-0 stop-gradient in belief calibration, warmup belief_loss explodes > 1,000; must stay O(1)
    assert max_belief_loss < 25.0, f"Warmup belief_loss blew up to {max_belief_loss}"
    assert bool(pol.proj_locked.item()) is True

    ckpt = tmp_path / "v030_frozen_aux_roundtrip"
    pol.save_pretrained(ckpt)
    reloaded = JEPAGramRegPolicy.from_pretrained(ckpt)
    assert torch.allclose(pol.encoder.aux_cam_proj, reloaded.encoder.aux_cam_proj, atol=1.0e-6)
    assert torch.allclose(pol.encoder.aux_cam_mean, reloaded.encoder.aux_cam_mean, atol=1.0e-6)

    obs = {
        "observation.images.up": _render_spot(torch.tensor([[0.25, -0.30]])),
        "observation.images.side": _render_spot(torch.tensor([[-0.30, 0.25]])),
        "observation.state": torch.zeros(1, 4),
    }
    pol.eval()
    reloaded.eval()
    pol.reset()
    reloaded.reset()
    assert torch.allclose(pol.select_action(obs), reloaded.select_action(obs), atol=1.0e-6)


def test_rank_deficient_keypoint_selector_and_shared_backbone_multicam_belief_invariance() -> None:
    """Rank-deficient keypoint design matrices (CPU + CUDA) must never yield NaN, and shared-backbone multi-cam must isolate views."""
    torch.manual_seed(1317)
    in_ft, out_ft = _dual_cam_features(img_hw=32)
    cfg = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        latent_dim=8,
        hidden_dim=64,
        spatial_channels=6,
        attended_value_dim=0,
        chunk_size=4,
        n_action_steps=2,
        use_belief_filter=True,
        use_contact_switch_mpc=False,
        device="cpu",
    )
    pol = JEPAGramRegPolicy(cfg)
    pol._last_ctc_rank = 2

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    for dev in devices:
        pol_d = pol.to(dev)
        # Degenerate constant/clamped border keypoints + collinear actions (rank-deficient on CUDA gels!)
        w0_deg = torch.ones((48, 12), device=dev, dtype=torch.float32) * 0.95
        w0_deg[:, 0] = torch.linspace(-0.5, 0.5, 48, device=dev)
        wa_deg = torch.zeros((48, 3), device=dev, dtype=torch.float32)
        wa_deg[:, 0] = w0_deg[:, 0]
        wa_deg[:, 1] = w0_deg[:, 0]  # exact collinear column!
        w1_deg = w0_deg.clone()
        w1_deg[:, 0] = (w0_deg[:, 0] + 0.2 * wa_deg[:, 0]).clamp(-0.95, 0.95)

        proj_m = pol_d._select_clean_spatial_keypoint_projector(w0_deg, wa_deg, w1_deg, sp_ch=6)
        assert torch.isfinite(proj_m).all(), f"Non-finite keypoint projector on {dev}: {proj_m}"
        assert proj_m.shape == (12, 12)

    # Simulate shared-backbone (e.g. DINOv2) multi-camera mode (`multi_cam_belief=True, multi_cam_stems=False`):
    # Blacking out Camera 0 vs active Camera 0 MUST NOT alter `cam_latents[:, 1]` (`0.0` cross-camera leakage)!
    pol_cpu = pol.to("cpu")
    pol_cpu.eval()
    pol_cpu.encoder.conv_backbone = pol_cpu.encoder.cam_conv_backbones[0]  # type: ignore[index]
    pol_cpu.encoder.token_filter = pol_cpu.encoder.cam_token_filters[0]  # type: ignore[index]
    pol_cpu.encoder.multi_cam_stems = False
    assert pol_cpu.encoder.multi_cam_belief is True

    side_img = _render_spot(torch.tensor([[0.30, -0.25]]))
    up_active = _render_spot(torch.tensor([[-0.40, 0.35]]))
    up_black = torch.zeros_like(side_img)

    _, _, cl_act, cg_act = pol_cpu.encoder.encode_with_cameras(
        {"observation.images.up": up_active, "observation.images.side": side_img, "observation.state": torch.zeros(1, 4)}
    )
    _, _, cl_blk, cg_blk = pol_cpu.encoder.encode_with_cameras(
        {"observation.images.up": up_black, "observation.images.side": side_img, "observation.state": torch.zeros(1, 4)}
    )
    assert cl_act is not None and cl_blk is not None and cg_blk is not None
    assert float(cg_blk[0, 0].item()) == 0.0
    assert torch.allclose(cl_act[:, 1], cl_blk[:, 1], atol=1.0e-7)
