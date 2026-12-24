"""Intent-verifying tests for lerobot_policy_jepa_gramreg v0.6.0:
  - ORAG + PRAG Dual-Residual Action Grounding (`prag_weight`)
  - Zero-Gradient Online Voronoi Edge Surgery (`enable_online_edge_surgery`)
  - Bit-exact `from_pretrained` backward migration from v0.1..v0.5 checkpoints
"""

from __future__ import annotations

import json
from pathlib import Path

from jepa_gramreg import HierarchicalGramianPlanner
from lerobot.configs.types import FeatureType, PolicyFeature
import pytest
import torch

import lerobot_policy_jepa_gramreg as lpjg
from lerobot_policy_jepa_gramreg import JEPAGramRegConfig, JEPAGramRegPolicy


def _state_only_features(dim: int = 4, act_dim: int = 2) -> tuple[dict[str, PolicyFeature], dict[str, PolicyFeature]]:
    in_ft = {
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(dim,)),
    }
    out_ft = {
        "action": PolicyFeature(type=FeatureType.ACTION, shape=(act_dim,)),
    }
    return in_ft, out_ft


def test_v060_version_validation_and_v05_from_pretrained_parity(tmp_path: Path) -> None:
    assert tuple(int(x) for x in lpjg.__version__.split(".")) >= (0, 6, 0)
    in_ft, out_ft = _state_only_features()

    with pytest.raises(ValueError, match="prag_weight"):
        JEPAGramRegConfig(input_features=in_ft, output_features=out_ft, prag_weight=1.5)
    with pytest.raises(ValueError, match="edge_surgery_surprise_threshold"):
        JEPAGramRegConfig(
            input_features=in_ft,
            output_features=out_ft,
            edge_surgery_surprise_threshold=-0.1,
        )

    cfg = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        latent_dim=8,
        hidden_dim=32,
        chunk_size=4,
        n_action_steps=2,
        use_contact_switch_mpc=False,
        device="cpu",
    )
    pol = JEPAGramRegPolicy(cfg)
    pol.eval()

    batch = {"observation.state": torch.randn(2, 4)}
    with torch.no_grad():
        ref_chunk = pol.predict_action_chunk(batch)

    save_dir = tmp_path / "v05_simulated_ckpt"
    pol.save_pretrained(save_dir)
    cfg_path = save_dir / "config.json"
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    for v06_key in ("prag_weight", "enable_online_edge_surgery", "edge_surgery_surprise_threshold"):
        raw.pop(v06_key, None)
    cfg_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    reloaded = JEPAGramRegPolicy.from_pretrained(save_dir)
    reloaded.eval()
    assert reloaded.config.prag_weight == 0.0
    assert reloaded.config.enable_online_edge_surgery is False
    with torch.no_grad():
        rel_chunk = reloaded.predict_action_chunk(batch)
    assert float((ref_chunk - rel_chunk).abs().max().item()) == 0.0


def test_prag_weight_delivers_action_grounding_gradients_to_forward_predictor() -> None:
    """When jepa_pred_coeff=0 and gramreg_coeff=0, prag_weight > 0 must still train predictor via idm_head."""
    torch.manual_seed(601)
    in_ft, out_ft = _state_only_features(dim=4, act_dim=2)
    cfg = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        latent_dim=8,
        hidden_dim=32,
        chunk_size=4,
        n_action_steps=2,
        jepa_pred_coeff=0.0,
        gramreg_coeff=0.0,
        action_chunk_coeff=0.0,
        belief_loss_coeff=0.0,
        idm_coeff=1.0,
        prag_weight=0.5,
        device="cpu",
    )
    pol = JEPAGramRegPolicy(cfg)
    batch = {
        "observation.state": torch.randn(16, 4),
        "next.observation.state": torch.randn(16, 4),
        "action": torch.randn(16, 4, 2),
    }
    loss, loss_dict = pol.forward(batch)
    assert "prag_loss" in loss_dict and loss_dict["prag_loss"] > 0.0
    loss.backward()
    pred_grads = [p.grad for p in pol.predictor.parameters() if p.requires_grad]
    assert pred_grads and all(g is not None and float(g.norm().item()) > 1.0e-6 for g in pred_grads)


def test_policy_select_action_triggers_online_edge_surgery_and_flushes_queue() -> None:
    """Verify select_action detects a mid-queue doorway slam via U_world surprise, severs the Voronoi edge,
    flushes remaining queued actions, and reroutes immediately in 0 gradient steps."""
    torch.manual_seed(602)
    in_ft, out_ft = _state_only_features(dim=6, act_dim=2)
    cfg = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        latent_dim=6,
        hidden_dim=32,
        chunk_size=4,
        n_action_steps=4,
        use_belief_filter=False,
        use_contact_switch_mpc=True,
        mpc_num_candidates=8,
        mpc_num_elites=2,
        enable_online_edge_surgery=True,
        edge_surgery_surprise_threshold=0.02,
        device="cpu",
    )
    pol = JEPAGramRegPolicy(cfg)
    # Lock encoder + predictor to exact 2D identity kinematics in columns 0..1 so U_world = span(e_0, e_1)
    with torch.no_grad():
        pol.world_basis_full.zero_()
        pol.world_basis_full[0, 0] = 1.0
        pol.world_basis_full[1, 1] = 1.0
        pol.active_world_dim.fill_(2)
        pol.ctrl_basis_full.copy_(pol.world_basis_full)
        pol.active_ctrl_dim.fill_(2)
        pol.basis_initialized.fill_(True)

    u_w = pol.world_basis.clone()
    pts_a = torch.stack([torch.linspace(-0.80, 0.80, 32), torch.zeros(32)], dim=-1)
    leg1 = torch.stack([torch.full((12,), -0.80), torch.linspace(0.0, 0.60, 12)], dim=-1)
    leg2 = torch.stack([torch.linspace(-0.80, 0.80, 32), torch.full((32,), 0.60)], dim=-1)
    leg3 = torch.stack([torch.full((12,), 0.80), torch.linspace(0.60, 0.0, 12)], dim=-1)
    s0 = torch.cat([pts_a[:-1], leg1[:-1], leg2[:-1], leg3[:-1]], dim=0)
    s1 = torch.cat([pts_a[1:], leg1[1:], leg2[1:], leg3[1:]], dim=0)
    z0_g = torch.cat([s0, torch.zeros(s0.shape[0], 4)], dim=-1)
    z1_g = torch.cat([s1, torch.zeros(s1.shape[0], 4)], dim=-1)

    planner = HierarchicalGramianPlanner(max_nodes=48, lookahead_steps=3, direct_snap_scale=1.15)
    planner.build_transition_graph(z0_g, z1_g, u_world=u_w)
    pol.attach_hierarchical_planner(planner)

    z_goal = torch.tensor([[0.75, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    b_step0 = {"observation.state": torch.zeros(1, 6), "goal_latent": z_goal}
    _ = pol.select_action(b_step0)
    assert len(pol._action_queue) == 3  # 4 queued - 1 popped

    # Force a deterministic predicted doorway crossing vs blocked observation in U_world
    pol._prev_eval_z_world = torch.tensor([[-0.15, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    pol._prev_eval_z_pred = torch.tensor([[0.10, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    # Construct an observation whose encoded U_world projection differs sharply from [0.10, 0.0]
    b_step1 = {"observation.state": torch.tensor([[3.5, -3.5, 0.0, 0.0, 0.0, 0.0]]), "goal_latent": z_goal}
    _ = pol.select_action(b_step1)

    assert pol.last_edge_surgery_diagnostics is not None
    assert pol.last_edge_surgery_diagnostics.triggered_surgery is True
    # Because surgery flushed the stale 3-step queue and replanned a fresh 4-step chunk, 3 steps remain!
    assert len(pol._action_queue) == 3


def test_select_action_skips_midqueue_encode_on_v05_config_and_single_steps_belief_on_surgery() -> None:
    """Regression test for HIGH #4 & MEDIUM #8:
    1) Default v0.5-compatible config (use_belief_filter=False, enable_online_edge_surgery=False) encodes
       exactly ONCE per n_action_steps chunk (no 4x vision slowdown on cached steps);
    2) With use_belief_filter=True and enable_online_edge_surgery=True, mid-queue edge surgery steps
       KalmanWorldBeliefFilter exactly ONCE on the slam frame (no double-step velocity/covariance corruption),
       and subsequent steps do not re-flush from stale diagnostics;
    3) ORAG + PRAG projects latents into U_world (zero gradient leak into ker W_H axes)."""
    torch.manual_seed(603)
    in_ft_s, out_ft_s = _state_only_features(dim=6, act_dim=2)
    cfg_v05 = JEPAGramRegConfig(
        input_features=in_ft_s,
        output_features=out_ft_s,
        latent_dim=6,
        hidden_dim=32,
        chunk_size=4,
        n_action_steps=4,
        use_belief_filter=False,
        enable_online_edge_surgery=False,
        use_contact_switch_mpc=False,
        device="cpu",
    )
    pol_v05 = JEPAGramRegPolicy(cfg_v05)
    encode_calls = 0
    orig_enc = pol_v05.encoder.encode_with_cameras

    def _counted_enc(*args, **kwargs):
        nonlocal encode_calls
        encode_calls += 1
        return orig_enc(*args, **kwargs)

    pol_v05.encoder.encode_with_cameras = _counted_enc  # type: ignore[method-assign]
    b_s = {"observation.state": torch.randn(1, 6)}
    for _ in range(4):
        _ = pol_v05.select_action(b_s)
    assert encode_calls == 1, f"Expected 1 encoder call across 4 cached steps on v0.5 config, got {encode_calls}"

    # Part 2: Visual policy with use_belief_filter=True + enable_online_edge_surgery=True
    vis_in = {
        "observation.images.top": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 32, 32)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(4,)),
    }
    cfg_bf = JEPAGramRegConfig(
        input_features=vis_in,
        output_features=out_ft_s,
        vision_backbone="spotlight_conv",
        latent_dim=6,
        hidden_dim=32,
        chunk_size=4,
        n_action_steps=4,
        use_belief_filter=True,
        use_contact_switch_mpc=True,
        mpc_num_candidates=4,
        mpc_num_elites=2,
        enable_online_edge_surgery=True,
        edge_surgery_surprise_threshold=0.01,
        device="cpu",
    )
    pol_bf = JEPAGramRegPolicy(cfg_bf)
    with torch.no_grad():
        pol_bf.world_basis_full.zero_()
        pol_bf.world_basis_full[0, 0] = 1.0
        pol_bf.world_basis_full[1, 1] = 1.0
        pol_bf.active_world_dim.fill_(2)
        pol_bf.ctrl_basis_full.copy_(pol_bf.world_basis_full)
        pol_bf.active_ctrl_dim.fill_(2)
        pol_bf.basis_initialized.fill_(True)

    u_w = pol_bf.world_basis.clone()
    pts_a = torch.stack([torch.linspace(-0.80, 0.80, 28), torch.zeros(28)], dim=-1)
    l1 = torch.stack([torch.full((10,), -0.80), torch.linspace(0.0, 0.55, 10)], dim=-1)
    l2 = torch.stack([torch.linspace(-0.80, 0.80, 28), torch.full((28,), 0.55)], dim=-1)
    l3 = torch.stack([torch.full((10,), 0.80), torch.linspace(0.55, 0.0, 10)], dim=-1)
    s0 = torch.cat([pts_a[:-1], l1[:-1], l2[:-1], l3[:-1]], dim=0)
    s1 = torch.cat([pts_a[1:], l1[1:], l2[1:], l3[1:]], dim=0)
    planner = HierarchicalGramianPlanner(max_nodes=44, lookahead_steps=3)
    planner.build_transition_graph(
        torch.cat([s0, torch.zeros(s0.shape[0], 4)], dim=-1),
        torch.cat([s1, torch.zeros(s1.shape[0], 4)], dim=-1),
        u_world=u_w,
    )
    pol_bf.attach_hierarchical_planner(planner)

    assert pol_bf.belief_filter is not None
    bf_steps = 0
    orig_bf_step = pol_bf.belief_filter.step

    def _counted_bf_step(*args, **kwargs):
        nonlocal bf_steps
        bf_steps += 1
        return orig_bf_step(*args, **kwargs)

    pol_bf.belief_filter.step = _counted_bf_step  # type: ignore[method-assign]
    z_goal = torch.tensor([[0.75, 0.0, 0.0, 0.0, 0.0, 0.0]])
    b_vis0 = {
        "observation.images.top": torch.rand(1, 3, 32, 32),
        "observation.state": torch.zeros(1, 4),
        "goal_latent": z_goal,
    }
    _ = pol_bf.select_action(b_vis0)
    assert bf_steps == 1
    assert len(pol_bf._action_queue) == 3

    # Trigger mid-queue surgery on step 1 and verify belief_filter.step runs ONCE (bf_steps: 1 -> 2, not 3!)
    pol_bf._prev_eval_z_world = torch.tensor([[-0.20, 0.0, 0.0, 0.0, 0.0, 0.0]])
    pol_bf._prev_eval_z_pred = torch.tensor([[4.00, 0.0, 0.0, 0.0, 0.0, 0.0]])
    _ = pol_bf.select_action(b_vis0)
    assert pol_bf.last_edge_surgery_diagnostics is not None
    assert pol_bf.last_edge_surgery_diagnostics.triggered_surgery is True
    assert bf_steps == 2, f"Expected single belief_filter.step on surgery replan frame, got total {bf_steps}"
    assert len(pol_bf._action_queue) == 3

    # Simulate skipped surgery check on step 2 (batch mismatch) while last_edge_surgery_diagnostics is still True:
    # must NOT re-flush the queue!
    pol_bf._prev_eval_z_world = torch.zeros(2, 6)
    pol_bf._prev_eval_z_pred = torch.zeros(2, 6)
    _ = pol_bf.select_action(b_vis0)
    assert len(pol_bf._action_queue) == 2, "Stale triggered_surgery flag erroneously re-flushed _action_queue!"

    # Part 3: Verify ORAG + PRAG projects onto U_world when basis_initialized=True (zero grad in axes 2..5)
    z_w0 = torch.randn(8, 6, requires_grad=True)
    z_w1 = torch.randn(8, 6, requires_grad=True)
    z_wp = torch.randn(8, 6, requires_grad=True)
    a_t = torch.randn(8, 2)
    z_i0 = pol_bf.project_to_world_subspace(z_w0)
    z_i1 = pol_bf.project_to_world_subspace(z_w1)
    z_ip = pol_bf.project_to_world_subspace(z_wp)
    l_sub = (
        0.5 * torch.nn.functional.mse_loss(pol_bf.idm_head(torch.cat([z_i0, z_i1 - z_i0], dim=-1)), a_t)
        + 0.5 * torch.nn.functional.mse_loss(pol_bf.idm_head(torch.cat([z_i0.detach(), z_ip - z_i0.detach()], dim=-1)), a_t)
    )
    l_sub.backward()
    assert z_wp.grad is not None
    assert float(z_wp.grad[:, :2].norm().item()) > 1.0e-5
    assert float(z_wp.grad[:, 2:].abs().max().item()) == 0.0
