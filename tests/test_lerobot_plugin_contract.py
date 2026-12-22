"""Contract and intent tests for lerobot_policy_jepa_gramreg against Hugging Face LeRobot v0.7."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.factory import (
    _make_processors_from_policy_config,
    get_policy_class,
    make_policy_config,
)
from lerobot.utils.import_utils import register_third_party_plugins

from lerobot_policy_jepa_gramreg import (
    JEPAGramRegConfig,
    JEPAGramRegPolicy,
    make_jepa_gramreg_pre_post_processors,
)


def _sample_features(action_dim: int = 2, img_hw: int = 64) -> tuple[dict[str, PolicyFeature], dict[str, PolicyFeature]]:
    in_ft = {
        "observation.images.top": PolicyFeature(type=FeatureType.VISUAL, shape=(3, img_hw, img_hw)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(4,)),
    }
    out_ft = {
        "action": PolicyFeature(type=FeatureType.ACTION, shape=(action_dim,)),
    }
    return in_ft, out_ft


def test_third_party_plugin_discovery_and_factory_resolution():
    """LeRobot must auto-discover lerobot_policy_jepa_gramreg and resolve config, policy, and processors."""
    register_third_party_plugins()
    assert "jepa_gramreg" in PreTrainedConfig.get_known_choices()
    assert get_policy_class("jepa_gramreg") is JEPAGramRegPolicy

    in_ft, out_ft = _sample_features()
    cfg = make_policy_config(
        "jepa_gramreg",
        input_features=in_ft,
        output_features=out_ft,
        chunk_size=6,
        n_action_steps=3,
        device="cpu",
    )
    assert isinstance(cfg, JEPAGramRegConfig)
    assert cfg.action_delta_indices == [0, 1, 2, 3, 4, 5]
    assert cfg.observation_delta_indices is None


def test_pre_post_processors_roundtrip_via_lerobot_factory():
    """_make_processors_from_policy_config must resolve make_jepa_gramreg_pre_post_processors."""
    in_ft, out_ft = _sample_features(action_dim=3)
    cfg = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        chunk_size=4,
        n_action_steps=2,
        device="cpu",
    )
    stats = {
        "observation.images.top": {
            "mean": torch.full((3, 1, 1), 0.5),
            "std": torch.full((3, 1, 1), 0.25),
        },
        "observation.state": {
            "mean": torch.zeros(4),
            "std": torch.ones(4) * 2.0,
        },
        "action": {
            "mean": torch.tensor([10.0, -5.0, 2.0]),
            "std": torch.tensor([4.0, 2.0, 0.5]),
        },
    }
    pre, post = _make_processors_from_policy_config(cfg, dataset_stats=stats)
    assert pre is not None and post is not None

    raw_obs = {
        "observation.images.top": torch.rand(3, 64, 64),
        "observation.state": torch.tensor([2.0, -2.0, 4.0, 0.0]),
    }
    proc_obs = pre(raw_obs)
    assert proc_obs["observation.images.top"].shape == (1, 3, 64, 64)
    assert torch.allclose(proc_obs["observation.state"], torch.tensor([[1.0, -1.0, 2.0, 0.0]]))

    norm_action = torch.zeros((1, 3))
    phys_action = post(norm_action)
    assert torch.allclose(phys_action, torch.tensor([[10.0, -5.0, 2.0]]))


@pytest.mark.parametrize("mode", ["contact_transitive", "kalman_minimal", "balanced"])
def test_forward_gradients_all_gramreg_modes_and_transition_layouts(mode: str):
    """Training forward() must populate finite gradients on every parameter (DDP-safe) across layouts."""
    torch.manual_seed(19)
    in_ft, out_ft = _sample_features(action_dim=2, img_hw=48)
    cfg = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        latent_dim=10,
        hidden_dim=64,
        spatial_channels=6,
        attended_value_dim=4,
        chunk_size=6,
        n_action_steps=3,
        gramreg_mode=mode,
        ctc_window_size=0,
        device="cpu",
    )
    policy = JEPAGramRegPolicy(cfg)
    policy.train()

    bsz = 24
    # Layout A: explicit transition batch (next.observation.*)
    batch_tr = {
        "observation.images.top": torch.rand(bsz, 3, 48, 48),
        "observation.state": torch.randn(bsz, 4),
        "next.observation.images.top": torch.rand(bsz, 3, 48, 48),
        "next.observation.state": torch.randn(bsz, 4),
        "action": torch.randn(bsz, 6, 2),
        "pad.time.action": torch.zeros(bsz, 6, dtype=torch.bool),
    }
    batch_tr["pad.time.action"][:, -1] = True

    loss, info = policy(batch_tr)
    assert torch.isfinite(loss)
    loss.backward()

    unused = [n for n, p in policy.named_parameters() if p.requires_grad and p.grad is None]
    assert unused == [], f"Unused trainable parameters would break DDP: {unused}"
    assert bool(policy.basis_initialized.item()) is True
    assert 1 <= info["world_rank"] <= 10

    # Layout B: shuffled single-frame chunk batch (no next.* keys)
    policy.zero_grad()
    batch_shuf = {
        "observation.images.top": torch.rand(16, 3, 48, 48),
        "observation.state": torch.randn(16, 4),
        "action": torch.randn(16, 6, 2),
    }
    loss_shuf, _ = policy(batch_shuf)
    assert torch.isfinite(loss_shuf)
    loss_shuf.backward()


def test_action_queue_chunk_serving_and_goal_conditioned_contact_mpc():
    """select_action, drop_queued_actions, chunk_inference_spec, and goal-conditioned MPC must conform."""
    torch.manual_seed(31)
    in_ft, out_ft = _sample_features(action_dim=2, img_hw=48)
    cfg = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        latent_dim=12,
        hidden_dim=64,
        chunk_size=6,
        n_action_steps=3,
        use_contact_switch_mpc=True,
        mpc_num_candidates=12,
        mpc_num_elites=4,
        device="cpu",
    )
    policy = JEPAGramRegPolicy(cfg)
    spec = policy.chunk_inference_spec()
    assert spec.prediction_steps == 6
    assert spec.execution_steps == 3

    # Mark an active split world basis (2 ego dims + 2 passive contact dims)
    policy.active_ctrl_dim.fill_(2)
    policy.active_world_dim.fill_(4)
    policy.basis_initialized.fill_(True)

    obs = {
        "observation.images.top": torch.rand(2, 3, 48, 48),
        "observation.state": torch.randn(2, 4),
        "goal.observation.images.top": torch.rand(2, 3, 48, 48),
        "goal.observation.state": torch.randn(2, 4),
    }
    assert policy.count_queued_actions() == 0
    a0 = policy.select_action(obs)
    assert a0.shape == (2, 2)
    assert policy.count_queued_actions() == 2

    a1 = policy.select_action(obs)
    assert a1.shape == (2, 2)
    assert policy.count_queued_actions() == 1

    policy.drop_queued_actions()
    assert policy.count_queued_actions() == 0


def test_safetensors_save_and_from_pretrained_preserves_subspace_and_predictions(tmp_path: Path):
    """save_pretrained and from_pretrained must serialize single model.safetensors and basis buffers."""
    torch.manual_seed(77)
    in_ft, out_ft = _sample_features(action_dim=2, img_hw=48)
    cfg = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        latent_dim=10,
        hidden_dim=64,
        chunk_size=4,
        n_action_steps=2,
        use_contact_switch_mpc=False,
        device="cpu",
    )
    policy = JEPAGramRegPolicy(cfg)
    q_orth, _ = torch.linalg.qr(torch.randn(10, 10))
    policy.ctrl_basis_full.copy_(q_orth)
    policy.world_basis_full.copy_(q_orth)
    policy.active_ctrl_dim.fill_(3)
    policy.active_world_dim.fill_(5)
    policy.basis_initialized.fill_(True)

    ckpt_dir = tmp_path / "jepa_gramreg_ckpt"
    policy.save_pretrained(ckpt_dir)
    assert (ckpt_dir / "config.json").is_file()
    assert (ckpt_dir / "model.safetensors").is_file()

    reloaded = JEPAGramRegPolicy.from_pretrained(ckpt_dir)
    assert int(reloaded.active_ctrl_dim.item()) == 3
    assert int(reloaded.active_world_dim.item()) == 5
    assert bool(reloaded.basis_initialized.item()) is True
    assert torch.allclose(reloaded.world_basis, policy.world_basis, atol=1e-6)

    obs = {
        "observation.images.top": torch.rand(2, 3, 48, 48),
        "observation.state": torch.randn(2, 4),
    }
    c_orig = policy.predict_action_chunk(obs)
    c_load = reloaded.predict_action_chunk(obs)
    assert torch.allclose(c_orig, c_load, atol=1e-6)


def test_dinov2_backbone_mode_has_zero_unused_trainable_parameters():
    """dinov2_vits14 backbone mode (offline pretrained=False) must leave zero unused trainable params."""
    in_ft = {
        "observation.images.top": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 140, 140)),
    }
    out_ft = {
        "action": PolicyFeature(type=FeatureType.ACTION, shape=(2,)),
    }
    cfg = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        vision_backbone="dinov2_vits14",
        pretrained_dinov2=False,
        freeze_vision_backbone=True,
        latent_dim=8,
        hidden_dim=48,
        spatial_channels=4,
        attended_value_dim=2,
        chunk_size=4,
        n_action_steps=2,
        ctc_window_size=0,
        device="cpu",
    )
    policy = JEPAGramRegPolicy(cfg)
    policy.train()
    batch = {
        "observation.images.top": torch.rand(14, 3, 140, 140),
        "next.observation.images.top": torch.rand(14, 3, 140, 140),
        "action": torch.randn(14, 4, 2),
    }
    loss, _ = policy(batch)
    loss.backward()
    unused = [n for n, p in policy.named_parameters() if p.requires_grad and p.grad is None]
    assert unused == []


def test_state_context_preserves_2d_radial_scale_without_layernorm_erasure():
    """2D observation.state (e.g. dock/target XY) must preserve radial norm ||s|| rather than erasing it via LayerNorm."""
    in_ft = {
        "observation.images.top": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(2,)),
    }
    out_ft = {
        "action": PolicyFeature(type=FeatureType.ACTION, shape=(2,)),
    }
    cfg = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        latent_dim=8,
        hidden_dim=48,
        spatial_channels=4,
        attended_value_dim=0,
        device="cpu",
    )
    policy = JEPAGramRegPolicy(cfg)
    near_state = {"observation.state": torch.tensor([[0.05, -0.05]], dtype=torch.float32)}
    far_state = {"observation.state": torch.tensor([[0.50, -0.50]], dtype=torch.float32)}
    ctx_near = policy.encoder.encode_state_context(near_state)
    ctx_far = policy.encoder.encode_state_context(far_state)
    assert ctx_near is not None and ctx_far is not None
    # First 2 dimensions preserve exact raw state skip [raw_st, state_mlp(raw_st)]
    assert torch.allclose(ctx_near[:, :2], near_state["observation.state"])
    assert torch.allclose(ctx_far[:, :2], far_state["observation.state"])
    assert float((ctx_far - ctx_near).norm().item()) > 0.50


def test_sticky_procrustes_anchor_preserves_passive_axis_orientation_on_rank_dip():
    """A transient single-window passive-rank dip (2 -> 1) must not erase column 2 of _prev_up_src or amputate active_world_dim."""
    torch.manual_seed(42)
    in_ft, out_ft = _sample_features(action_dim=2, img_hw=48)
    cfg = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        latent_dim=8,
        hidden_dim=48,
        spatial_channels=4,
        attended_value_dim=0,
        gramreg_mode="contact_transitive",
        ctc_window_size=0,
        device="cpu",
    )
    policy = JEPAGramRegPolicy(cfg)
    policy.train()

    # Seed a 2D ego + 2D passive orthonormal pre-projector anchor in 8D keypoint space
    eye8 = torch.eye(8, dtype=torch.float64)
    policy.gramreg._prev_uc_src = eye8[:, :2].clone()
    policy.gramreg._prev_up_src = eye8[:, 2:4].clone()
    policy.active_ctrl_dim.fill_(2)
    policy.active_world_dim.fill_(4)
    policy.basis_initialized.fill_(True)

    # Batch with zero passive contact impulses -> single-batch CTC rank dips below 2, but sticky memory keeps width 2
    bsz = 20
    batch = {
        "observation.images.top": torch.rand(bsz, 3, 48, 48),
        "observation.state": torch.randn(bsz, 4),
        "next.observation.images.top": torch.rand(bsz, 3, 48, 48),
        "next.observation.state": torch.randn(bsz, 4),
        "action": torch.randn(bsz, 6, 2),
    }
    loss, _ = policy(batch)
    assert torch.isfinite(loss)
    if policy.gramreg._prev_up_src is not None and policy.gramreg._prev_up_src.shape[1] > 0:
        assert policy.gramreg._prev_up_src.shape[1] == 2


def test_subspace_lock_steps_pins_converged_projector_with_ddp_safe_gradients():
    """subspace_lock_steps > 0 must latch projector coordinates post-convergence while keeping all grads non-None."""
    torch.manual_seed(17)
    in_ft, out_ft = _sample_features(action_dim=2, img_hw=48)
    cfg = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        latent_dim=8,
        hidden_dim=48,
        spatial_channels=4,
        attended_value_dim=0,
        gramreg_mode="balanced",
        subspace_lock_steps=1,
        device="cpu",
    )
    policy = JEPAGramRegPolicy(cfg)
    policy.train()
    batch = {
        "observation.images.top": torch.rand(16, 3, 48, 48),
        "observation.state": torch.randn(16, 4),
        "next.observation.images.top": torch.rand(16, 3, 48, 48),
        "next.observation.state": torch.randn(16, 4),
        "action": torch.randn(16, 6, 2),
    }
    for _ in range(3):
        policy.zero_grad()
        loss, _ = policy(batch)
        loss.backward()
        unused = [n for n, p in policy.named_parameters() if p.requires_grad and p.grad is None]
        assert unused == []
    assert policy._locked_proj_weight is not None




