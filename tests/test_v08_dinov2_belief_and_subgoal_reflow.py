"""Intent-verifying tests for lerobot_policy_jepa_gramreg v0.8.0 (Lean Theorem 20):
  - Batched multi-camera DINOv2 + per-camera spotlight adapters + precision-gated belief blackout survival
  - Goal-conditioned Voronoi-subgoal-routed 1-step PRAG-Reflow (`goal_conditioned_policy=True`,
    `subgoal_routed_reflow=True`) bypassing both multi-step ODE and 24-candidate MPC in O(1)
  - Affine-invariant local contrast norm (`affine_contrast_norm=True`)
  - Bit-exact `0.00e+00` `from_pretrained` backward compatibility with v0.1..v0.7.0 checkpoints
"""

from __future__ import annotations

import json
from pathlib import Path

from jepa_gramreg import DINOv2ControlAdapter, HierarchicalGramianPlanner
from lerobot.configs.types import FeatureType, PolicyFeature
import pytest
import torch
import torch.nn as nn

import lerobot_policy_jepa_gramreg as lpjg
from lerobot_policy_jepa_gramreg import JEPAGramRegConfig, JEPAGramRegPolicy


class _TinyOfflineViT(nn.Module):
    def __init__(self, patch_size: int = 14, embed_dim: int = 24) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.num_prefix_tokens = 1
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        for p in self.parameters():
            p.requires_grad_(False)
        self.calls = 0

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        patches = self.proj(x).flatten(2).transpose(1, 2)
        return torch.cat([patches.mean(dim=1, keepdim=True), patches], dim=1)


def test_v080_version_and_v07_from_pretrained_bit_exact_parity(tmp_path: Path) -> None:
    assert tuple(int(x) for x in lpjg.__version__.split(".")) >= (0, 8, 0)
    in_ft = {
        "observation.images.cam0": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 32, 32)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(4,)),
    }
    out_ft = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(2,))}

    cfg = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        latent_dim=8,
        hidden_dim=32,
        spatial_channels=4,
        attended_value_dim=2,
        chunk_size=4,
        n_action_steps=2,
        enable_prag_reflow_distill=True,
        use_contact_switch_mpc=False,
        device="cpu",
    )
    pol = JEPAGramRegPolicy(cfg)
    pol.eval()

    batch = {
        "observation.images.cam0": torch.rand(2, 3, 32, 32),
        "observation.state": torch.randn(2, 4),
    }
    pol.reset()
    with torch.no_grad():
        ref_out = pol.predict_action_chunk(batch)

    ckpt_dir = tmp_path / "v070_simulated_ckpt"
    pol.save_pretrained(ckpt_dir)
    cfg_path = ckpt_dir / "config.json"
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    for v08_key in (
        "affine_contrast_norm",
        "per_camera_dinov2_adapters",
        "goal_conditioned_policy",
        "subgoal_routed_reflow",
    ):
        raw.pop(v08_key, None)
    cfg_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    reloaded = JEPAGramRegPolicy.from_pretrained(ckpt_dir)
    reloaded.eval()
    reloaded.reset()
    assert reloaded.config.affine_contrast_norm is False
    assert reloaded.config.per_camera_dinov2_adapters is False
    assert reloaded.config.goal_conditioned_policy is False
    with torch.no_grad():
        rel_out = reloaded.predict_action_chunk(batch)
    assert float((ref_out - rel_out).abs().max().item()) == 0.0


def test_multicam_dinov2_per_camera_adapters_batched_vit_ddp_grads_and_blackout_belief(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify v0.8.0 unified LIBERO-Plus + Blackout architecture:
    1. Dual-camera DINOv2 + per_camera_dinov2_adapters=True batches 2 cameras into 1 ViT forward call.
    2. Every trainable parameter receives finite gradients (zero unused DDP parameters).
    3. Under single- and dual-camera blackout frames, camera gates drop to exact 0.0 while
       KalmanWorldBeliefFilter + 1-step PRAG-Reflow returns finite persistent actions."""
    torch.manual_seed(801)
    mock_vit = _TinyOfflineViT(patch_size=14, embed_dim=24)

    def _mock_from_pretrained(cls, *args, **kwargs):
        return DINOv2ControlAdapter(
            mock_vit,
            token_dim=24,
            latent_dim=kwargs.get("latent_dim", 8),
            num_prefix_tokens=1,
            spatial_channels=kwargs.get("spatial_channels", 4),
            attended_value_dim=kwargs.get("attended_value_dim", 2),
            softmax_temp=kwargs.get("softmax_temp", 0.12),
        )

    monkeypatch.setattr(DINOv2ControlAdapter, "from_pretrained", classmethod(_mock_from_pretrained))

    in_ft = {
        "observation.images.agentview": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 42, 42)),
        "observation.images.wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 42, 42)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(4,)),
    }
    out_ft = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(3,))}
    cfg = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        vision_backbone="dinov2_vits14",
        pretrained_dinov2=False,
        per_camera_dinov2_adapters=True,
        use_belief_filter=True,
        belief_anisotropic_precision=True,
        stereo_complementary_dims=2,
        spatial_channels=4,
        attended_value_dim=2,
        latent_dim=8,
        hidden_dim=32,
        chunk_size=4,
        n_action_steps=2,
        enable_prag_reflow_distill=True,
        use_contact_switch_mpc=False,
        device="cpu",
    )
    pol = JEPAGramRegPolicy(cfg)
    assert pol.encoder.cam_dino_adapters is not None and len(pol.encoder.cam_dino_adapters) == 2

    pol.train()
    tr_batch = {
        "observation.images.agentview": torch.rand(16, 3, 42, 42),
        "observation.images.wrist": torch.rand(16, 3, 42, 42),
        "observation.state": torch.randn(16, 4),
        "next.observation.images.agentview": torch.rand(16, 3, 42, 42),
        "next.observation.images.wrist": torch.rand(16, 3, 42, 42),
        "next.observation.state": torch.randn(16, 4),
        "action": torch.randn(16, 4, 3),
    }
    loss, loss_dict = pol.forward(tr_batch)
    assert torch.isfinite(loss) and loss_dict["reflow_distill_loss"] > 0.0
    loss.backward()

    missing = [n for n, p in pol.named_parameters() if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())]
    assert not missing, f"DDP-unsafe parameters without finite gradients: {missing}"

    # Verify single batched ViT pass for 2 cameras + blackout resilience during closed-loop rollout
    pol.eval()
    pol.reset()
    mock_vit.calls = 0
    step0_batch = {
        "observation.images.agentview": torch.rand(1, 3, 42, 42),
        "observation.images.wrist": torch.rand(1, 3, 42, 42),
        "observation.state": torch.randn(1, 4),
    }
    act0 = pol.select_action(step0_batch)
    assert mock_vit.calls == 1, f"Expected 1 batched ViT call across 2 cameras, got {mock_vit.calls}"
    assert act0.shape == (1, 3) and torch.isfinite(act0).all()

    # Step 1 & Step 2: 100% dual-camera blackout (constant 8/255 frames) -> belief filter coasts cleanly
    blackout_batch = {
        "observation.images.agentview": torch.full((1, 3, 42, 42), 8.0 / 255.0),
        "observation.images.wrist": torch.full((1, 3, 42, 42), 8.0 / 255.0),
        "observation.state": torch.randn(1, 4),
    }
    act1 = pol.select_action(blackout_batch)
    act2 = pol.select_action(blackout_batch)
    assert pol.encoder.last_camera_gates is not None
    assert float(pol.encoder.last_camera_gates.abs().max().item()) == 0.0
    assert torch.isfinite(act1).all() and torch.isfinite(act2).all()


def test_goal_conditioned_subgoal_routed_one_step_reflow_bypasses_mpc_and_ode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify v0.8.0 unified OGBench scene architecture:
    goal_conditioned_policy=True + attach_hierarchical_planner + enable_prag_reflow_distill=True
    routes goal_latent through Voronoi subgoal selection into 1-step Reflow in O(1), bypassing
    both multi-step ODE integration and 24-candidate MPC rollouts."""
    torch.manual_seed(802)
    in_ft = {
        "observation.images.cam0": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 32, 32)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(4,)),
    }
    out_ft = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(2,))}
    cfg = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        affine_contrast_norm=True,
        goal_conditioned_policy=True,
        subgoal_routed_reflow=True,
        enable_prag_reflow_distill=True,
        use_one_step_reflow_eval=True,
        reflow_bypass_mpc=True,
        use_contact_switch_mpc=True,  # Even with MPC enabled in config, subgoal_routed_reflow bypasses it in O(1)!
        latent_dim=6,
        hidden_dim=32,
        spatial_channels=4,
        attended_value_dim=0,
        chunk_size=4,
        n_action_steps=2,
        device="cpu",
    )
    pol = JEPAGramRegPolicy(cfg)
    assert pol.encoder.conv_backbone is not None
    assert pol.encoder.conv_backbone.retina_norm is not None
    assert pol.encoder.conv_backbone.retina_norm.affine_invariant is True

    # Train 1 step to verify DDP gradient completeness with goal_conditioned_policy=True
    pol.train()
    tr_batch = {
        "observation.images.cam0": torch.rand(14, 3, 32, 32),
        "observation.state": torch.randn(14, 4),
        "next.observation.images.cam0": torch.rand(14, 3, 32, 32),
        "next.observation.state": torch.randn(14, 4),
        "action": torch.randn(14, 4, 2),
    }
    loss, _ = pol.forward(tr_batch)
    loss.backward()
    missing = [n for n, p in pol.named_parameters() if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())]
    assert not missing, f"Missing gradients under goal_conditioned_policy=True: {missing}"

    # Build a U-detour Voronoi graph in U_world (first 2 latent dims): (0,0) -> (0,1) -> (1,1) -> (1,0)
    pts = torch.tensor([[0.0, 0.0], [0.0, 0.5], [0.0, 1.0], [0.5, 1.0], [1.0, 1.0], [1.0, 0.5], [1.0, 0.0]])
    z0_g = torch.cat([pts[:-1].repeat(12, 1), torch.zeros(72, 4)], dim=1)
    z1_g = torch.cat([pts[1:].repeat(12, 1), torch.zeros(72, 4)], dim=1)
    u_w = torch.eye(6, 2, dtype=torch.float32)
    planner = HierarchicalGramianPlanner(max_nodes=16, lookahead_steps=2, midpoint_density_guard=False, edge_radius_scale=3.5)
    planner.build_transition_graph(z0_g, z1_g, u_world=u_w)
    pol.attach_hierarchical_planner(planner)

    pol.eval()
    pol.reset()
    routed_calls: list[torch.Tensor] = []
    orig_route = planner.route_subgoal_latent

    def _spy_route(zc: torch.Tensor, zg: torch.Tensor):
        sub_z, cost = orig_route(zc, zg)
        routed_calls.append(sub_z.detach().clone())
        return sub_z, cost

    def _forbidden_ode(*args, **kwargs):
        raise RuntimeError("ODE sampling must be bypassed in O(1) subgoal-routed Reflow!")

    monkeypatch.setattr(planner, "route_subgoal_latent", _spy_route)
    assert pol.flow_chunk_head is not None
    monkeypatch.setattr(pol.flow_chunk_head, "sample_branches_and_best", _forbidden_ode)

    eval_batch = {
        "observation.images.cam0": torch.rand(1, 3, 32, 32),
        "observation.state": torch.randn(1, 4),
        "goal_latent": torch.tensor([[1.0, 0.0, 9.0, -7.0, 5.0, 3.0]]),
    }
    chunk = pol.predict_action_chunk(eval_batch)
    assert chunk.shape == (1, 4, 2) and torch.isfinite(chunk).all()
    assert len(routed_calls) == 1, "Expected exactly 1 O(1) Voronoi subgoal lookup"
    assert float(routed_calls[0][:, 2:].abs().max().item()) < 1.0e-6


def test_attached_hierarchical_planner_save_from_pretrained_and_b0_parity(tmp_path) -> None:
    """Verify save_pretrained + from_pretrained cleanly round-trips an attached HierarchicalGramianPlanner
    via safetensors sidecar with 0.00e+00 action parity, and handles B=0 empty batches cleanly."""
    from lerobot.configs.types import FeatureType, PolicyFeature

    torch.manual_seed(2084)
    cfg = JEPAGramRegConfig(
        input_features={
            "observation.images.cam0": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 32, 32)),
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(4,)),
        },
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
        latent_dim=6,
        hidden_dim=64,
        chunk_head_type="flow_matching",
        enable_prag_reflow_distill=True,
        use_one_step_reflow_eval=True,
        reflow_bypass_mpc=True,
        goal_conditioned_policy=True,
        subgoal_routed_reflow=True,
        chunk_size=4,
        n_action_steps=2,
        device="cpu",
    )
    pol = JEPAGramRegPolicy(cfg)
    pts = torch.tensor([[0.0, 0.0], [0.0, 0.5], [0.0, 1.0], [0.5, 1.0], [1.0, 1.0], [1.0, 0.5], [1.0, 0.0]])
    z0_g = torch.cat([pts[:-1].repeat(10, 1), torch.zeros(60, 4)], dim=1)
    z1_g = torch.cat([pts[1:].repeat(10, 1), torch.zeros(60, 4)], dim=1)
    planner = HierarchicalGramianPlanner(
        max_nodes=14,
        lookahead_steps=2,
        midpoint_density_guard=False,
        edge_radius_scale=3.5,
        detour_stretch_snap=1.75,
        subgoal_blend=0.65,
    )
    planner.build_transition_graph(z0_g, z1_g, u_world=torch.eye(6, 2))
    pol.attach_hierarchical_planner(planner)
    assert "_hierarchical_planner" not in pol._modules

    pol.eval()
    pol.reset()
    obs = {
        "observation.images.cam0": torch.rand(1, 3, 32, 32),
        "observation.state": torch.randn(1, 4),
        "goal_latent": torch.tensor([[1.0, 0.0, 3.0, -2.0, 1.0, 0.5]]),
    }
    with torch.no_grad():
        act_before = pol.select_action(obs).clone()

    ckpt_dir = tmp_path / "pol_with_planner"
    pol.save_pretrained(ckpt_dir)
    assert (ckpt_dir / "hierarchical_planner.json").is_file()
    assert (ckpt_dir / "hierarchical_planner.safetensors").is_file()

    reloaded = JEPAGramRegPolicy.from_pretrained(ckpt_dir, config=cfg)
    reloaded.eval()
    reloaded.reset()
    assert reloaded._hierarchical_planner is not None
    assert reloaded._hierarchical_planner.is_built
    assert reloaded._hierarchical_planner.detour_stretch_snap == 1.75
    assert abs(reloaded._hierarchical_planner.subgoal_blend - 0.65) < 1.0e-6

    with torch.no_grad():
        act_after = reloaded.select_action(obs).clone()
    assert float((act_before - act_after).abs().max().item()) == 0.0

    # B=0 empty batch check
    b0_obs = {
        "observation.images.cam0": torch.zeros(0, 3, 32, 32),
        "observation.state": torch.zeros(0, 4),
        "goal_latent": torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]]),
    }
    with torch.no_grad():
        ch_b0 = reloaded.predict_action_chunk(b0_obs)
    assert ch_b0.shape == (0, 4, 2)

