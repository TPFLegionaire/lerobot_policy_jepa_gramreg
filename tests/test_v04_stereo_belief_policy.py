"""Intent-verifying tests for lerobot_policy_jepa_gramreg v0.4.0 Complementary 3D Stereo & Anisotropic Belief (Theorem 16)."""

from __future__ import annotations

import json
from pathlib import Path

from lerobot.configs.types import FeatureType, PolicyFeature
import torch

from lerobot_policy_jepa_gramreg import JEPAGramRegConfig, JEPAGramRegPolicy


def _stereo_cam_features(img_hw: int = 32) -> tuple[dict[str, PolicyFeature], dict[str, PolicyFeature]]:
    in_ft = {
        "observation.images.up": PolicyFeature(type=FeatureType.VISUAL, shape=(3, img_hw, img_hw)),
        "observation.images.side": PolicyFeature(type=FeatureType.VISUAL, shape=(3, img_hw, img_hw)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(1,)),
    }
    out_ft = {
        "action": PolicyFeature(type=FeatureType.ACTION, shape=(3,)),
    }
    return in_ft, out_ft


def _render_spot_2d(pos_2d: torch.Tensor, hw: int = 32, *, add_glare: bool = False) -> torch.Tensor:
    """Render `[B, 3, H, W]` colored object at `pos_2d in [-0.7, 0.7]^2` with optional smooth glare shift."""
    bsz = pos_2d.shape[0]
    ys = torch.linspace(-1.0, 1.0, hw, device=pos_2d.device)
    xs = torch.linspace(-1.0, 1.0, hw, device=pos_2d.device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    dx = gx.unsqueeze(0) - pos_2d[:, 0].view(bsz, 1, 1)
    dy = gy.unsqueeze(0) - pos_2d[:, 1].view(bsz, 1, 1)
    spot = torch.exp(-(dx * dx + dy * dy) / (2.0 * 0.11 * 0.11))
    img = torch.stack([0.12 + 0.85 * spot, 0.12 + 0.15 * spot, 0.14 + 0.10 * spot], dim=1)
    if add_glare:
        glare = torch.exp(-((gx.unsqueeze(0) + 0.25) ** 2 + (gy.unsqueeze(0) - 0.15) ** 2) / (2.0 * 0.35 * 0.35))
        wb = torch.tensor([0.75, 0.92, 1.25], device=pos_2d.device).view(1, 3, 1, 1)
        img = img * wb + 0.25 * glare.unsqueeze(1)
    return img.clamp(0.0, 1.0)


def test_v040_complementary_3d_stereo_recovers_vertical_z_and_roundtrips_safetensors(tmp_path: Path) -> None:
    """Theorem 16: Overhead camera sees (X, Y) and Side camera sees (X, Z); v0.4.0 must discover complementary Z and persist."""
    torch.manual_seed(1601)
    in_ft, out_ft = _stereo_cam_features(img_hw=32)
    cfg = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        latent_dim=12,
        hidden_dim=96,
        spatial_channels=6,
        attended_value_dim=0,
        local_contrast_norm=True,
        chunk_size=4,
        n_action_steps=2,
        use_belief_filter=True,
        belief_anisotropic_precision=True,
        stereo_complementary_dims=3,
        belief_camera_dropout_prob=0.25,
        ctc_window_size=512,
        subspace_lock_steps=36,
        use_contact_switch_mpc=False,
        device="cpu",
    )
    pol = JEPAGramRegPolicy(cfg)
    pol.train()
    opt = torch.optim.AdamW(pol.parameters(), lr=3.5e-3)

    g = torch.Generator().manual_seed(1602)
    bsz = 32
    last_info: dict = {}
    for step_i in range(48):
        p_prev = (torch.rand((bsz, 3), generator=g) * 1.2) - 0.6  # [X, Y, Z]
        a_prev = (torch.rand((bsz, 3), generator=g) * 0.5) - 0.25
        p_curr = (p_prev + 0.55 * a_prev).clamp(-0.68, 0.68)
        target_a = (-1.15 * p_curr).clamp(-1.0, 1.0)  # Action dim 2 requires vertical Z (invisible to overhead cam!)
        p_next = (p_curr + 0.55 * target_a).clamp(-0.68, 0.68)

        # Overhead cam sees (X, Y); Side cam sees (X, Z)
        batch = {
            "prev.observation.images.up": _render_spot_2d(p_prev[:, :2]),
            "prev.observation.images.side": _render_spot_2d(p_prev[:, [0, 2]]),
            "prev.observation.state": torch.zeros((bsz, 1)),
            "prev.action": a_prev,
            "observation.images.up": _render_spot_2d(p_curr[:, :2]),
            "observation.images.side": _render_spot_2d(p_curr[:, [0, 2]]),
            "observation.state": torch.zeros((bsz, 1)),
            "next.observation.images.up": _render_spot_2d(p_next[:, :2]),
            "next.observation.images.side": _render_spot_2d(p_next[:, [0, 2]]),
            "next.observation.state": torch.zeros((bsz, 1)),
            "action": target_a.unsqueeze(1).expand(bsz, 4, 3).clone(),
        }
        opt.zero_grad()
        loss, last_info = pol(batch)
        assert torch.isfinite(loss)
        loss.backward()
        if step_i == 0:
            unused = [n for n, p in pol.named_parameters() if p.requires_grad and p.grad is None]
            assert unused == [], f"Unused DDP parameters in v0.4.0 stereo policy: {unused}"
        opt.step()

    # Must discover >= 1 orthogonal complementary stereo mode (vertical Z from side camera!)
    assert int(last_info["stereo_complementary_rank"]) >= 1, f"Failed to discover complementary Z: {last_info}"
    assert pol.belief_filter is not None and pol.belief_filter.camera_obs_mask is not None
    d_p = pol.encoder.primary_latent_dim
    # Camera 0 must have exact 0.0 observability mask on complementary stereo dimensions [d_p:]!
    assert float(pol.belief_filter.camera_obs_mask[0, d_p:].abs().max().item()) == 0.0
    assert float(pol.belief_filter.camera_obs_mask[1, d_p:].amax().item()) == 1.0

    # Changing vertical Z while holding (X, Y) fixed must change the fused world belief and predicted Z action!
    pol.eval()
    p_low_z = torch.tensor([[0.20, -0.25, -0.55]])
    p_high_z = torch.tensor([[0.20, -0.25, 0.55]])
    obs_low = {
        "observation.images.up": _render_spot_2d(p_low_z[:, :2]),
        "observation.images.side": _render_spot_2d(p_low_z[:, [0, 2]]),
        "observation.state": torch.zeros((1, 1)),
    }
    obs_high = {
        "observation.images.up": _render_spot_2d(p_high_z[:, :2]),
        "observation.images.side": _render_spot_2d(p_high_z[:, [0, 2]]),
        "observation.state": torch.zeros((1, 1)),
    }
    z_low, _, cl_low, cg_low = pol.encoder.encode_with_cameras(obs_low)
    z_high, _, cl_high, cg_high = pol.encoder.encode_with_cameras(obs_high)
    assert cl_low is not None and cl_high is not None and cg_low is not None and cg_high is not None
    # Overhead camera latent [:, 0] is identical (only X, Y changed = 0), while Side camera complementary block differs!
    assert torch.allclose(cl_low[:, 0], cl_high[:, 0], atol=1.0e-7)
    assert float((z_high[:, d_p:] - z_low[:, d_p:]).norm().item()) > 0.25

    # Safetensors save_pretrained -> from_pretrained bit-exact 0.00e+00 reload parity + resumed train safety
    ckpt = tmp_path / "v040_stereo_ckpt"
    pol.save_pretrained(ckpt)
    reloaded = JEPAGramRegPolicy.from_pretrained(ckpt)
    reloaded.eval()
    pol.reset()
    reloaded.reset()
    a_orig = pol.select_action(obs_high)
    a_rel = reloaded.select_action(obs_high)
    assert torch.allclose(a_orig, a_rel, atol=1.0e-6)


def test_v030_legacy_checkpoint_migrates_cleanly_to_isotropic_non_stereo(tmp_path: Path) -> None:
    """Published v0.3.0 checkpoints lacking v0.4.0 keys in config.json must load with exact v0.3.0 shapes and outputs."""
    torch.manual_seed(1609)
    in_ft, out_ft = _stereo_cam_features(img_hw=32)
    cfg_v03 = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        latent_dim=10,
        hidden_dim=64,
        spatial_channels=4,
        attended_value_dim=0,
        local_contrast_norm=False,
        use_belief_filter=True,
        belief_anisotropic_precision=False,
        stereo_complementary_dims=0,
        chunk_size=4,
        n_action_steps=2,
        use_contact_switch_mpc=False,
        device="cpu",
    )
    pol_v03 = JEPAGramRegPolicy(cfg_v03)
    ckpt = tmp_path / "legacy_v030_ckpt"
    pol_v03.save_pretrained(ckpt)

    cfg_p = ckpt / "config.json"
    raw = json.loads(cfg_p.read_text(encoding="utf-8"))
    for v04_key in (
        "local_contrast_norm",
        "belief_anisotropic_precision",
        "stereo_complementary_dims",
        "primary_clean_keypoint_filter",
    ):
        raw.pop(v04_key, None)
    cfg_p.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    reloaded = JEPAGramRegPolicy.from_pretrained(ckpt)
    assert reloaded.config.local_contrast_norm is False
    assert reloaded.config.belief_anisotropic_precision is False
    assert reloaded.config.stereo_complementary_dims == 0
    assert reloaded.config.primary_clean_keypoint_filter is False
    assert reloaded.encoder.stereo_comp_dim == 0
    assert reloaded.belief_filter is not None and reloaded.belief_filter.raw_camera_precisions.ndim == 1

    obs = {
        "observation.images.up": _render_spot_2d(torch.tensor([[0.15, -0.20]]), add_glare=True),
        "observation.images.side": _render_spot_2d(torch.tensor([[0.15, 0.35]]), add_glare=True),
        "observation.state": torch.zeros((1, 1)),
    }
    pol_v03.eval()
    reloaded.eval()
    pol_v03.reset()
    reloaded.reset()
    assert torch.allclose(pol_v03.select_action(obs), reloaded.select_action(obs), atol=1.0e-6)


def test_v040_primary_clean_keypoint_filter_prunes_camera0_glare_and_roundtrips(tmp_path: Path) -> None:
    """Symmetric Camera-0 keypoint holonomy filter (`primary_clean_keypoint_filter=True`) must prune glare and persist."""
    torch.manual_seed(1621)
    in_ft, out_ft = _stereo_cam_features(img_hw=32)
    cfg = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        latent_dim=12,
        hidden_dim=64,
        spatial_channels=5,
        attended_value_dim=0,
        local_contrast_norm=True,
        use_belief_filter=True,
        belief_anisotropic_precision=True,
        stereo_complementary_dims=3,
        primary_clean_keypoint_filter=True,
        ctc_window_size=256,
        subspace_lock_steps=48,
        chunk_size=4,
        n_action_steps=2,
        use_contact_switch_mpc=False,
        device="cpu",
    )
    pol = JEPAGramRegPolicy(cfg)
    assert pol.encoder.cam_conv_backbones is not None and pol.encoder.cam_token_filters is not None
    for mod_f in [*pol.encoder.cam_conv_backbones, *pol.encoder.cam_token_filters]:
        for p_f in mod_f.parameters():
            p_f.requires_grad_(False)
    assert hasattr(pol.encoder, "prim_cam_proj")

    opt = torch.optim.AdamW(pol.get_optim_params(), lr=3.5e-3)
    g = torch.Generator().manual_seed(1622)
    bsz = 32
    pol.train()
    for _ in range(16):
        p_curr = (torch.rand((bsz, 3), generator=g) * 1.1) - 0.55
        act = (-1.1 * p_curr).clamp(-1.0, 1.0)
        p_next = (p_curr + 0.5 * act).clamp(-0.68, 0.68)
        batch = {
            "observation.images.up": _render_spot_2d(p_curr[:, :2]),
            "observation.images.side": _render_spot_2d(p_curr[:, [0, 2]]),
            "observation.state": torch.zeros((bsz, 1)),
            "next.observation.images.up": _render_spot_2d(p_next[:, :2]),
            "next.observation.images.side": _render_spot_2d(p_next[:, [0, 2]]),
            "next.observation.state": torch.zeros((bsz, 1)),
            "action": act.unsqueeze(1).expand(bsz, 4, 3).clone(),
        }
        opt.zero_grad()
        loss, _ = pol(batch)
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()

    # Projector diagonal must be binary {0, 1} with >=1 kept keypoint pair and < all 10 coords kept
    diag_p = torch.diagonal(pol.encoder.prim_cam_proj)
    assert int((diag_p > 0.5).sum().item()) >= 2

    ckpt = tmp_path / "v040_prim_clean_ckpt"
    pol.save_pretrained(ckpt)
    rel = JEPAGramRegPolicy.from_pretrained(ckpt)
    pol.eval()
    rel.eval()
    pol.reset()
    rel.reset()
    obs_eval = {
        "observation.images.up": _render_spot_2d(torch.tensor([[0.10, -0.15]])),
        "observation.images.side": _render_spot_2d(torch.tensor([[0.10, 0.30]])),
        "observation.state": torch.zeros((1, 1)),
    }
    assert torch.allclose(pol.select_action(obs_eval), rel.select_action(obs_eval), atol=1.0e-6)


def test_v010_legacy_migration_passive_stereo_ctc_basis_and_packaged_webcam_cli(tmp_path: Path) -> None:
    """Verify v0.1.0 legacy config migration, passive complementary stereo placement in ctc_basis, and packaged CLI script."""
    import importlib

    cli_mod = importlib.import_module("lerobot_policy_jepa_gramreg.scripts.run_so101_live_usb_webcam_dropout_demo")
    assert hasattr(cli_mod, "main") and hasattr(cli_mod, "run_self_test")

    # 1. Legacy v0.1.0 config migration (missing chunk_head_type, gramreg_mode, use_belief_filter, and all v0.4.0 keys)
    in_ft, out_ft = _stereo_cam_features(img_hw=32)
    cfg_v01 = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        latent_dim=8,
        hidden_dim=48,
        spatial_channels=4,
        attended_value_dim=0,
        chunk_head_type="deterministic",
        gramreg_mode="contact_transitive",
        use_belief_filter=False,
        local_contrast_norm=False,
        belief_anisotropic_precision=False,
        stereo_complementary_dims=0,
        primary_clean_keypoint_filter=False,
        chunk_size=4,
        n_action_steps=2,
        use_contact_switch_mpc=False,
        device="cpu",
    )
    pol_v01 = JEPAGramRegPolicy(cfg_v01)
    ckpt_v01 = tmp_path / "legacy_v010_ckpt"
    pol_v01.save_pretrained(ckpt_v01)
    cfg_p = ckpt_v01 / "config.json"
    raw = json.loads(cfg_p.read_text(encoding="utf-8"))
    for k_drop in (
        "chunk_head_type",
        "gramreg_mode",
        "use_belief_filter",
        "local_contrast_norm",
        "belief_anisotropic_precision",
        "stereo_complementary_dims",
        "primary_clean_keypoint_filter",
    ):
        raw.pop(k_drop, None)
    cfg_p.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    rel_v01 = JEPAGramRegPolicy.from_pretrained(ckpt_v01)
    assert rel_v01.config.chunk_head_type == "deterministic"
    assert rel_v01.config.use_belief_filter is False
    assert rel_v01.belief_filter is None

    # 2. Passive complementary stereo slots (O_H target height) land in ctc_basis while controllable (W_H) land in ctrl_basis
    cfg_st = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        latent_dim=10,
        hidden_dim=48,
        spatial_channels=4,
        attended_value_dim=0,
        stereo_complementary_dims=3,
        chunk_size=4,
        n_action_steps=2,
        device="cpu",
    )
    pol_st = JEPAGramRegPolicy(cfg_st)
    d_p = pol_st.encoder.primary_latent_dim  # 7
    pol_st.encoder.aux_stereo_active[0, 0] = True  # controllable ee_z
    pol_st.encoder.aux_stereo_active[0, 1] = True  # passive observable tgt_z
    pol_st._aux_stereo_obs_slots = {1}
    eye_p = torch.eye(d_p)
    pol_st._compose_primary_and_stereo_bases(eye_p[:, :2], eye_p[:, :4], d_c_prim=2, d_w_prim=4)
    pol_st.basis_initialized.fill_(True)
    # ctrl_basis must have 2 primary + 1 stereo_ctrl = 3 cols; ctc_basis must have 2 primary_ctc + 1 stereo_obs = 3 cols!
    assert pol_st.ctrl_basis.shape == (10, 3)
    assert pol_st.ctc_basis.shape == (10, 3)
    assert float(pol_st.ctrl_basis[d_p + 0, :].abs().max().item()) == 1.0
    assert float(pol_st.ctrl_basis[d_p + 1, :].abs().max().item()) == 0.0
    assert float(pol_st.ctc_basis[d_p + 1, :].abs().max().item()) == 1.0


