"""Intent-verifying tests for LeRobot plugin v0.9.0 Cross-Attention chunking, 2nd moments, and live-passthrough belief."""

from __future__ import annotations

from pathlib import Path
import torch
from lerobot.configs.types import FeatureType, PolicyFeature

from lerobot_policy_jepa_gramreg import JEPAGramRegConfig, JEPAGramRegPolicy, __version__


def _dual_cam_features() -> tuple[dict[str, PolicyFeature], dict[str, PolicyFeature]]:
    in_ft = {
        "observation.images.up": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 32, 32)),
        "observation.images.side": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 32, 32)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(4,)),
    }
    out_ft = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(6,))}
    return in_ft, out_ft


def test_plugin_version_is_0_9_0() -> None:
    assert __version__ == "0.9.0"


def test_cross_attention_chunk_head_second_moments_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    in_ft, out_ft = _dual_cam_features()
    cfg = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        chunk_size=8,
        n_action_steps=4,
        spatial_channels=8,
        attended_value_dim=0,
        include_second_moments=True,
        latent_dim=16,
        hidden_dim=100,  # intentionally non-divisible by 8 to test automatic d_model rounding
        chunk_head_type="cross_attention",
        cross_attn_heads=8,
        cross_attn_layers=2,
        belief_live_passthrough_gate=0.85,
        temporal_ensemble_coeff=0.02,
        use_contact_switch_mpc=False,
        device="cpu",
    )
    policy = JEPAGramRegPolicy(cfg)
    # 5 * 8 = 40 pure geometric 1st + 2nd spatial moments per camera
    assert policy.encoder.cam_feat_dim == 40

    batch = {
        "observation.images.up": torch.rand((6, 3, 32, 32)),
        "observation.images.side": torch.rand((6, 3, 32, 32)),
        "observation.state": torch.randn((6, 4)),
        "next.observation.images.up": torch.rand((6, 3, 32, 32)),
        "next.observation.images.side": torch.rand((6, 3, 32, 32)),
        "next.observation.state": torch.randn((6, 4)),
        "action": torch.randn((6, 8, 6)),
    }
    loss, info = policy(batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert "action_l1_loss" in info

    # Save and reload round-trip parity
    save_dir = tmp_path / "v09_cross_attn"
    policy.save_pretrained(save_dir)
    reloaded = JEPAGramRegPolicy.from_pretrained(save_dir)

    obs = {
        "observation.images.up": torch.rand((2, 3, 32, 32)),
        "observation.images.side": torch.rand((2, 3, 32, 32)),
        "observation.state": torch.randn((2, 4)),
    }
    policy.reset()
    reloaded.reset()
    c1 = policy.predict_action_chunk(obs)
    c2 = reloaded.predict_action_chunk(obs)
    assert c1.shape == (2, 8, 6)
    assert torch.allclose(c1, c2, atol=1.0e-6)

    # Temporal ensemble across 3 consecutive steps + single-camera blackout resilience
    policy.reset()
    a_step0 = policy.select_action(obs)
    obs_blackout = dict(obs)
    obs_blackout["observation.images.up"] = torch.zeros_like(obs["observation.images.up"])
    a_step1 = policy.select_action(obs_blackout)
    assert a_step0.shape == (2, 6) and torch.isfinite(a_step0).all()
    assert a_step1.shape == (2, 6) and torch.isfinite(a_step1).all()
    assert len(policy._te_chunk_history) == 2

    # Empty B=0 batch safety
    obs_empty = {
        "observation.images.up": torch.zeros((0, 3, 32, 32)),
        "observation.images.side": torch.zeros((0, 3, 32, 32)),
        "observation.state": torch.zeros((0, 4)),
    }
    assert policy.predict_action_chunk(obs_empty).shape == (0, 8, 6)
    assert policy.select_action(obs_empty).shape == (0, 6)


def test_spotlight_resnet_stereo_heads_ridge_surrogate_invariance_and_reload(tmp_path: Path) -> None:
    """spotlight_resnet preserves 0.00e+00 live-camera predictions across calibrate_auxiliary_surrogate_heads and reload."""
    in_ft = {
        "observation.images.up": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)),
        "observation.images.side": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(2,)),
    }
    out_ft = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(6,))}
    cfg = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        vision_backbone="spotlight_resnet",
        include_second_moments=True,
        local_contrast_norm=True,
        affine_contrast_norm=True,
        latent_dim=24,
        hidden_dim=64,
        spatial_channels=6,
        attended_value_dim=4,
        chunk_size=6,
        n_action_steps=3,
        chunk_head_type="cross_attention",
        cross_attn_heads=4,
        cross_attn_layers=2,
        use_belief_filter=True,
        belief_include_velocity=False,
        belief_anisotropic_precision=True,
        belief_live_passthrough_gate=0.85,
        chunk_encoder_grad_scale=1.0,
        selective_bilinear_nullspace_quench=True,
        stereo_complementary_dims=8,
        gramreg_warmup_steps=0,
        ctc_window_size=0,
        use_contact_switch_mpc=False,
        device="cpu",
    )
    torch.manual_seed(909)
    policy = JEPAGramRegPolicy(cfg)
    assert policy.encoder.aux_stereo_heads is not None

    g = torch.Generator().manual_seed(123)
    tr_batch = {
        "observation.images.up": torch.rand((20, 3, 64, 64), generator=g),
        "observation.images.side": torch.rand((20, 3, 64, 64), generator=g),
        "observation.state": torch.randn((20, 2), generator=g),
        "next.observation.images.up": torch.rand((20, 3, 64, 64), generator=g),
        "next.observation.images.side": torch.rand((20, 3, 64, 64), generator=g),
        "next.observation.state": torch.randn((20, 2), generator=g),
        "prev.observation.images.up": torch.rand((20, 3, 64, 64), generator=g),
        "prev.observation.images.side": torch.rand((20, 3, 64, 64), generator=g),
        "prev.observation.state": torch.randn((20, 2), generator=g),
        "prev.action": torch.randn((20, 6), generator=g),
        "action": torch.randn((20, 6, 6), generator=g),
    }
    policy.train()
    loss, _ = policy(tr_batch)
    assert torch.isfinite(loss)
    loss.backward()

    dc_l, dw_l = policy.lock_world_subspace(tr_batch)
    assert 1 <= dc_l <= dw_l <= 24
    assert bool(policy.world_basis_locked.item())

    obs_live = {
        "observation.images.up": torch.rand((3, 3, 64, 64), generator=g),
        "observation.images.side": torch.rand((3, 3, 64, 64), generator=g),
        "observation.state": torch.randn((3, 2), generator=g),
    }
    obs_side_blk = dict(obs_live)
    obs_side_blk["observation.images.side"] = torch.zeros_like(obs_live["observation.images.side"])
    obs_up_blk = dict(obs_live)
    obs_up_blk["observation.images.up"] = torch.zeros_like(obs_live["observation.images.up"])

    policy.eval()
    policy.reset()
    pre_live = policy.predict_action_chunk(obs_live)
    policy.reset()
    pre_side_blk = policy.predict_action_chunk(obs_side_blk)
    policy.reset()
    pre_up_blk = policy.predict_action_chunk(obs_up_blk)

    ridge_mse = policy.calibrate_auxiliary_surrogate_heads([tr_batch], kp_ridge=2.0, grid_ridge=50.0)
    assert ridge_mse >= 0.0 and bool(policy.encoder.aux_blackout_active.item())

    policy.reset()
    post_live = policy.predict_action_chunk(obs_live)
    policy.reset()
    post_side_blk = policy.predict_action_chunk(obs_side_blk)
    policy.reset()
    post_up_blk = policy.predict_action_chunk(obs_up_blk)

    # Exact 0.00e+00 live-camera and SideBlk invariance after calibrate_auxiliary_surrogate_heads!
    assert float((pre_live - post_live).abs().max().item()) == 0.0
    assert float((pre_side_blk - post_side_blk).abs().max().item()) == 0.0
    # UpBlk uses the newly calibrated closed-form ridge surrogate when Camera 0 is dead
    assert float((pre_up_blk - post_up_blk).abs().max().item()) > 1.0e-5

    # Safetensors save_pretrained / from_pretrained preserves exact 0.00e+00 parity on BOTH live and UpBlk!
    ckpt_dir = tmp_path / "v09_spotlight_resnet_ridge"
    policy.save_pretrained(ckpt_dir)
    reloaded = JEPAGramRegPolicy.from_pretrained(ckpt_dir)
    reloaded.eval()
    reloaded.reset()
    assert torch.allclose(post_up_blk, reloaded.predict_action_chunk(obs_up_blk), atol=1.0e-6)
    reloaded.reset()
    assert torch.allclose(post_live, reloaded.predict_action_chunk(obs_live), atol=1.0e-6)

    # Empty B=0 batch safety on spotlight_resnet + active ridge surrogate
    obs_b0 = {
        "observation.images.up": torch.zeros((0, 3, 64, 64)),
        "observation.images.side": torch.zeros((0, 3, 64, 64)),
        "observation.state": torch.zeros((0, 2)),
    }
    assert reloaded.predict_action_chunk(obs_b0).shape == (0, 6, 6)


def test_ddp_unused_aux_stereo_slot_and_locked_world_basis_guards() -> None:
    """Reviewer regressions #3 & #4: n_aux > stereo_comp_dim leaves 0 None grads, and lock_world_subspace guards missing next.*."""
    import pytest

    in_ft = {
        "observation.images.head": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 32, 32)),
        "observation.images.left_wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 32, 32)),
        "observation.images.right_wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 32, 32)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(3,)),
    }
    out_ft = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(4,))}
    cfg = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        vision_backbone="spotlight_resnet",
        stereo_complementary_dims=1,  # n_aux=2 > stereo_comp_dim=1 -> slot 0 has s1 == s0 == 0!
        use_belief_filter=True,
        latent_dim=12,
        hidden_dim=48,
        spatial_channels=4,
        attended_value_dim=0,
        include_second_moments=True,
        chunk_size=4,
        n_action_steps=2,
        chunk_head_type="cross_attention",
        cross_attn_heads=4,
        gramreg_warmup_steps=0,
        use_contact_switch_mpc=False,
        device="cpu",
    )
    policy = JEPAGramRegPolicy(cfg)
    batch_no_next = {
        "observation.images.head": torch.rand((20, 3, 32, 32)),
        "observation.images.left_wrist": torch.rand((20, 3, 32, 32)),
        "observation.images.right_wrist": torch.rand((20, 3, 32, 32)),
        "observation.state": torch.randn((20, 3)),
        "action": torch.randn((20, 4, 4)),
    }
    with pytest.raises(ValueError, match="lock_world_subspace requires"):
        policy.lock_world_subspace(batch_no_next)

    batch_tr = dict(batch_no_next)
    batch_tr["next.observation.images.head"] = torch.rand((20, 3, 32, 32))
    batch_tr["next.observation.images.left_wrist"] = torch.rand((20, 3, 32, 32))
    batch_tr["next.observation.images.right_wrist"] = torch.rand((20, 3, 32, 32))
    batch_tr["next.observation.state"] = torch.randn((20, 3))

    policy.train()
    policy.zero_grad(set_to_none=True)
    loss, _ = policy(batch_tr)
    loss.backward()
    none_grad_names = [n for n, p in policy.named_parameters() if p.requires_grad and p.grad is None]
    assert none_grad_names == [], f"DDP-unsafe parameters with grad=None: {none_grad_names}"

    # Verify world_basis_locked branch keeps active U_world projector gradients non-zero
    policy.lock_world_subspace(batch_tr)
    with torch.no_grad():
        policy.encoder.projector.weight.mul_(0.05)
    policy.zero_grad(set_to_none=True)
    loss_locked, _ = policy(batch_tr)
    loss_locked.backward()
    assert policy.encoder.projector.weight.grad is not None
    assert float(policy.encoder.projector.weight.grad.norm().item()) > 0.0

    # Verify calibrate_auxiliary_surrogate_heads with attended_value_dim=0, include_second_moments=True, and dead frames
    dead_batch = dict(batch_tr)
    dead_batch["observation.images.head"] = dead_batch["observation.images.head"].clone()
    dead_batch["observation.images.head"][:5] = 0.0  # blacked-out primary camera rows
    mse_cal = policy.calibrate_auxiliary_surrogate_heads([dead_batch])
    assert mse_cal >= 0.0 and bool(policy.encoder.aux_blackout_active.item())


def test_live_passthrough_select_action_parity_te_queue_flush_and_legacy_strict_reload(tmp_path: Path) -> None:
    """Reviewer regressions #6, #7, #8: spotlight_conv select_action parity, B=0/TE queue flushes, & make_policy/strict=True reload."""
    import json
    from lerobot.configs.policies import PreTrainedConfig
    from safetensors.torch import load_file, save_file

    in_ft, out_ft = _dual_cam_features()
    cfg = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        vision_backbone="spotlight_conv",
        use_belief_filter=True,
        belief_include_velocity=True,
        belief_live_passthrough_gate=0.50,
        num_tasks=2,
        chunk_size=4,
        n_action_steps=2,
        chunk_head_type="deterministic",
        use_contact_switch_mpc=False,
        device="cpu",
    )
    policy = JEPAGramRegPolicy(cfg)
    policy.eval()
    obs = {
        "observation.images.up": 0.2 + 0.6 * torch.rand((2, 3, 32, 32)),
        "observation.images.side": 0.2 + 0.6 * torch.rand((2, 3, 32, 32)),
        "observation.state": torch.randn((2, 4)),
    }
    policy.reset()
    c_pred = policy.predict_action_chunk(obs)
    policy.reset()
    a_sel = policy.select_action(obs)
    assert torch.allclose(c_pred[:, 0, :], a_sel, atol=1.0e-6)

    # B=0 select_action with temporal_ensemble_coeff=None must NOT poison _action_queue for subsequent B=2 call
    policy.reset()
    obs_b0 = {
        "observation.images.up": torch.zeros((0, 3, 32, 32)),
        "observation.images.side": torch.zeros((0, 3, 32, 32)),
        "observation.state": torch.zeros((0, 4)),
    }
    assert policy.select_action(obs_b0).shape == (0, 6)
    assert len(policy._action_queue) == 0
    assert policy.select_action(obs).shape == (2, 6)

    # Temporal ensemble queue flush on drop_queued_actions() and set_task_index()
    policy.config.temporal_ensemble_coeff = 0.05
    policy.reset()
    _ = policy.select_action(obs)
    assert len(policy._te_chunk_history) == 1
    policy.drop_queued_actions()
    assert len(policy._te_chunk_history) == 0
    _ = policy.select_action(obs)
    assert len(policy._te_chunk_history) == 1
    policy.set_task_index(1)
    assert len(policy._te_chunk_history) == 0
    policy.config.temporal_ensemble_coeff = None
    policy.set_task_index(0)

    # Simulate pre-v0.9.0 checkpoint: strip v0.8/v0.9 fields from config.json and v0.9 buffers from model.safetensors
    legacy_dir = tmp_path / "legacy_pre_v09_ckpt"
    policy.save_pretrained(legacy_dir)
    raw_cfg = json.loads((legacy_dir / "config.json").read_text(encoding="utf-8"))
    for k_new in (
        "include_second_moments",
        "belief_live_passthrough_gate",
        "chunk_encoder_grad_scale",
        "selective_bilinear_nullspace_quench",
        "temporal_ensemble_coeff",
    ):
        raw_cfg.pop(k_new, None)
    (legacy_dir / "config.json").write_text(json.dumps(raw_cfg, indent=2), encoding="utf-8")

    sd = load_file(str(legacy_dir / "model.safetensors"))
    for b_new in ("world_basis_locked", "encoder.aux_blackout_ridge_w", "encoder.aux_blackout_active"):
        sd.pop(b_new, None)
    save_file(sd, str(legacy_dir / "model.safetensors"))

    # Note: legacy checkpoint had belief_live_passthrough_gate=0.0 default before v0.9.0
    policy.config.belief_live_passthrough_gate = 0.0
    policy.reset()
    expected_legacy = policy.predict_action_chunk(obs)

    # 1. Reload with strict=True
    rel_strict = JEPAGramRegPolicy.from_pretrained(legacy_dir, strict=True)
    rel_strict.reset()
    assert torch.allclose(expected_legacy, rel_strict.predict_action_chunk(obs), atol=1.0e-6)

    # 2. Reload via make_policy-style PreTrainedConfig.from_pretrained(legacy_dir) passed as config=pre_cfg
    pre_cfg = PreTrainedConfig.from_pretrained(legacy_dir)
    rel_factory = JEPAGramRegPolicy.from_pretrained(legacy_dir, config=pre_cfg, strict=True)
    rel_factory.reset()
    assert torch.allclose(expected_legacy, rel_factory.predict_action_chunk(obs), atol=1.0e-6)
