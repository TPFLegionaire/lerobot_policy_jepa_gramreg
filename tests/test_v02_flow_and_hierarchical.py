"""Intent-verifying unit tests for v0.2.0 Subspace Flow-Matching Chunks, Unified Auto-Mode, and H-JEPA Subgoals."""

from __future__ import annotations

from pathlib import Path

from lerobot.configs.types import FeatureType, PolicyFeature
import torch

from jepa_gramreg import HierarchicalGramianPlanner
from lerobot_policy_jepa_gramreg import JEPAGramRegConfig, JEPAGramRegPolicy


def test_flow_matching_chunk_head_resolves_symmetric_bifurcation_and_roundtrips_safetensors(tmp_path: Path) -> None:
    """Flow-matching chunks must commit to +0.85 or -0.85 at a symmetric head-on split where L1 collapses to ~0."""
    torch.manual_seed(202)
    in_ft = {"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(4,))}
    out_ft = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(2,))}

    cfg_det = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        latent_dim=6,
        hidden_dim=64,
        chunk_size=4,
        n_action_steps=2,
        gramreg_mode="balanced",
        chunk_head_type="deterministic",
        use_contact_switch_mpc=False,
        device="cpu",
    )
    cfg_flow = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        latent_dim=6,
        hidden_dim=64,
        chunk_size=4,
        n_action_steps=2,
        gramreg_mode="balanced",
        chunk_head_type="flow_matching",
        flow_num_steps=10,
        flow_num_branches=4,
        flow_inference_noise_scale=0.55,
        use_contact_switch_mpc=False,
        device="cpu",
    )

    pol_det = JEPAGramRegPolicy(cfg_det)
    pol_flow = JEPAGramRegPolicy(cfg_flow)

    # Symmetric bimodal demonstration batch at state = 0: 50% left flank (+0.85, +0.40), 50% right flank (-0.85, +0.40)
    bsz = 64
    s0 = torch.randn(bsz, 4) * 0.02
    signs = torch.where(torch.arange(bsz) % 2 == 0, 1.0, -1.0).unsqueeze(-1)
    a_step = torch.cat([0.85 * signs, torch.full((bsz, 1), 0.40)], dim=-1)
    act_chunk = a_step.unsqueeze(1).expand(bsz, 4, 2).clone()
    s1 = s0.clone()
    s1[:, :2] = s0[:, :2] + 0.30 * a_step
    batch = {"observation.state": s0, "next.observation.state": s1, "action": act_chunk}

    opt_det = torch.optim.AdamW(pol_det.parameters(), lr=4.0e-3)
    opt_flow = torch.optim.AdamW(pol_flow.parameters(), lr=4.0e-3)
    pol_det.train()
    pol_flow.train()
    for _ in range(180):
        opt_det.zero_grad()
        ld, _ = pol_det(batch)
        ld.backward()
        opt_det.step()

        opt_flow.zero_grad()
        lf, _ = pol_flow(batch)
        lf.backward()
        opt_flow.step()

    # Check zero unused trainable parameters
    for name, p in pol_flow.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Unused flow policy parameter: {name}"

    obs_sym = {"observation.state": torch.zeros(1, 4)}
    pol_det.reset()
    pol_flow.reset()
    act_det = pol_det.select_action(obs_sym)
    act_flow = pol_flow.select_action(obs_sym)

    # Deterministic L1 collapses lateral flank action x toward the forbidden 0 midpoint,
    # while Subspace Flow-Matching commits cleanly to either +0.85 or -0.85!
    assert float(act_det[0, 0].abs().item()) < 0.25
    assert float(act_flow[0, 0].abs().item()) > 0.60
    assert abs(float(act_flow[0, 1].item()) - 0.40) < 0.20

    # Verify deterministic checkpoint reproducibility across save_pretrained / from_pretrained
    ckpt_dir = tmp_path / "flow_v02_ckpt"
    pol_flow.save_pretrained(ckpt_dir)
    pol_reloaded = JEPAGramRegPolicy.from_pretrained(ckpt_dir)
    pol_flow.reset()
    pol_reloaded.reset()
    a1 = pol_flow.select_action(obs_sym)
    a2 = pol_reloaded.select_action(obs_sym)
    assert torch.allclose(a1, a2, atol=1.0e-6)


def test_auto_gramreg_mode_zero_contact_fallback_and_hierarchical_subgoal_steering() -> None:
    """gramreg_mode='auto' drops passive rank to 0 on contact-free dynamics, and attach_hierarchical_planner steers detours."""
    torch.manual_seed(303)
    in_ft = {"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(6,))}
    out_ft = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(2,))}
    cfg = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        latent_dim=6,
        hidden_dim=48,
        chunk_size=4,
        n_action_steps=2,
        gramreg_mode="auto",
        use_contact_switch_mpc=True,
        mpc_num_candidates=24,
        mpc_num_elites=4,
        mpc_horizon=2,
        device="cpu",
    )
    policy = JEPAGramRegPolicy(cfg)
    policy.train()

    # Contact-free 2D controllable ego transition + 4D slow background noise
    n_b = 96
    s0 = torch.randn(n_b, 6) * 0.4
    act = torch.rand(n_b, 4, 2) * 2.0 - 1.0
    s1 = s0.clone()
    s1[:, :2] = 0.85 * s0[:, :2] + 0.55 * act[:, 0, :] + 0.01 * torch.randn(n_b, 2)
    s1[:, 2:] = 0.99 * s0[:, 2:] + 0.05 * torch.randn(n_b, 4)

    opt = torch.optim.AdamW(policy.parameters(), lr=5.0e-3)
    for _ in range(12):
        opt.zero_grad()
        loss, info = policy({"observation.state": s0, "next.observation.state": s1, "action": act})
        loss.backward()
        opt.step()

    assert info["controllable_rank"] == 2
    assert info["contact_transitive_rank"] == 0
    assert info["world_rank"] == 2

    # Attach an H-JEPA HierarchicalGramianPlanner over a barrier-detour workspace and verify select_action runs cleanly
    with torch.no_grad():
        z0, _ = policy.encoder({"observation.state": s0})
        z1, _ = policy.encoder({"observation.state": s1})
    planner = HierarchicalGramianPlanner(max_nodes=32, goal_mode="full_world")
    planner.build_transition_graph(z0, z1, u_world=policy.world_basis)
    policy.attach_hierarchical_planner(planner)

    policy.reset()
    obs_with_goal = {
        "observation.state": s0[:2],
        "goal.observation.state": s1[10:12],
    }
    act_out = policy.select_action(obs_with_goal)
    assert act_out.shape == (2, 2)
    assert torch.isfinite(act_out).all()


def test_flow_matching_mpc_homotopy_local_elites_never_average_across_symmetric_branches() -> None:
    """With Contact-Switch MPC enabled, homotopy-local elite averaging must not collapse +/-0.85 branches to 0."""
    torch.manual_seed(404)
    in_ft = {"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(4,))}
    out_ft = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(2,))}
    cfg_flow_mpc = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        latent_dim=6,
        hidden_dim=64,
        chunk_size=4,
        n_action_steps=2,
        gramreg_mode="balanced",
        chunk_head_type="flow_matching",
        flow_num_steps=10,
        flow_num_branches=4,
        flow_inference_noise_scale=0.55,
        use_contact_switch_mpc=True,
        mpc_num_candidates=16,
        mpc_num_elites=6,
        mpc_horizon=2,
        device="cpu",
    )
    pol = JEPAGramRegPolicy(cfg_flow_mpc)
    bsz = 64
    s0 = torch.randn(bsz, 4) * 0.02
    signs = torch.where(torch.arange(bsz) % 2 == 0, 1.0, -1.0).unsqueeze(-1)
    a_step = torch.cat([0.85 * signs, torch.full((bsz, 1), 0.40)], dim=-1)
    act_chunk = a_step.unsqueeze(1).expand(bsz, 4, 2).clone()
    s1 = s0.clone()
    s1[:, :2] = s0[:, :2] + 0.30 * a_step
    opt = torch.optim.AdamW(pol.parameters(), lr=4.0e-3)
    pol.train()
    for _ in range(180):
        opt.zero_grad()
        loss, _ = pol({"observation.state": s0, "next.observation.state": s1, "action": act_chunk})
        loss.backward()
        opt.step()

    torch.manual_seed(405)
    pol.reset()
    act_no_goal = pol.select_action({"observation.state": torch.zeros(1, 4)})
    assert float(act_no_goal[0, 0].abs().item()) > 0.55

    torch.manual_seed(406)
    pol.reset()
    act_sym_goal = pol.select_action(
        {"observation.state": torch.zeros(1, 4), "goal.observation.state": torch.tensor([[0.0, 0.50, 0.0, 0.0]])}
    )
    assert float(act_sym_goal[0, 0].abs().item()) > 0.55


def test_v010_legacy_checkpoint_migration_branch_override_masked_loss_and_hierarchical_steering(
    tmp_path: Path,
) -> None:
    """Verify v0.1.0 config migration, flow_num_branches override, valid_mask handling, and active H-JEPA steering."""
    import json

    torch.manual_seed(505)
    in_ft = {"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(4,))}
    out_ft = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(2,))}

    # 1) Save a deterministic policy, strip all v0.2.0 fields from config.json to mimic a published v0.1.0 checkpoint
    cfg_v01 = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        latent_dim=4,
        hidden_dim=32,
        chunk_size=4,
        n_action_steps=2,
        gramreg_mode="balanced",
        chunk_head_type="deterministic",
        use_contact_switch_mpc=False,
        device="cpu",
    )
    pol_v01 = JEPAGramRegPolicy(cfg_v01)
    v01_dir = tmp_path / "legacy_v010_ckpt"
    pol_v01.save_pretrained(v01_dir)
    cfg_json_path = v01_dir / "config.json"
    raw_cfg = json.loads(cfg_json_path.read_text(encoding="utf-8"))
    for v02_key in (
        "chunk_head_type",
        "flow_num_steps",
        "flow_num_branches",
        "flow_max_branches",
        "flow_inference_noise_scale",
        "min_contact_event_fraction",
    ):
        raw_cfg.pop(v02_key, None)
    cfg_json_path.write_text(json.dumps(raw_cfg, indent=2), encoding="utf-8")

    pol_migrated = JEPAGramRegPolicy.from_pretrained(v01_dir)
    assert pol_migrated.config.chunk_head_type == "deterministic"
    obs_probe = {"observation.state": torch.tensor([[0.25, -0.15, 0.4, -0.3]])}
    pol_v01.reset()
    pol_migrated.reset()
    assert torch.allclose(pol_v01.select_action(obs_probe), pol_migrated.select_action(obs_probe), atol=1.0e-6)

    # 2) Verify v0.2.0 flow checkpoint reloads cleanly when flow_num_branches is increased up to flow_max_branches
    cfg_flow = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        latent_dim=4,
        hidden_dim=32,
        chunk_size=4,
        n_action_steps=2,
        gramreg_mode="balanced",
        chunk_head_type="flow_matching",
        flow_num_branches=4,
        flow_max_branches=16,
        use_contact_switch_mpc=False,
        device="cpu",
    )
    pol_flow = JEPAGramRegPolicy(cfg_flow)
    v02_dir = tmp_path / "v020_flow_ckpt"
    pol_flow.save_pretrained(v02_dir)
    raw_v02 = json.loads((v02_dir / "config.json").read_text(encoding="utf-8"))
    raw_v02["flow_num_branches"] = 8
    (v02_dir / "config.json").write_text(json.dumps(raw_v02, indent=2), encoding="utf-8")
    pol_flow_8 = JEPAGramRegPolicy.from_pretrained(v02_dir)
    assert pol_flow_8.config.flow_num_branches == 8
    pol_flow_8.reset()
    out_8 = pol_flow_8.select_action(obs_probe)
    assert out_8.shape == (1, 2) and torch.isfinite(out_8).all()

    # 3) Verify flow_matching_loss handles all-False (padded) and partial valid_mask without NaN/Inf
    assert pol_flow.flow_chunk_head is not None
    cond_dummy = torch.randn(4, 4)
    tgt_dummy = torch.randn(4, 4, 2)
    zero_mask = torch.zeros(4, 4, 1)
    loss_zero = pol_flow.flow_chunk_head.flow_matching_loss(cond_dummy, tgt_dummy, valid_mask=zero_mask)
    assert torch.isfinite(loss_zero) and float(loss_zero.item()) == 0.0
    part_mask = torch.tensor([1.0, 1.0, 0.0, 0.0]).view(1, 4, 1).expand(4, 4, 1)
    loss_part = pol_flow.flow_chunk_head.flow_matching_loss(cond_dummy, tgt_dummy, valid_mask=part_mask)
    assert torch.isfinite(loss_part) and float(loss_part.item()) > 0.0

    # 4) Verify unbuilt planner leaves select_action unchanged, while built detour planner actively redirects steering
    cfg_steer = JEPAGramRegConfig(
        input_features={"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(4,))},
        output_features=out_ft,
        latent_dim=4,
        hidden_dim=32,
        chunk_size=2,
        n_action_steps=1,
        gramreg_mode="balanced",
        chunk_head_type="deterministic",
        use_contact_switch_mpc=True,
        mpc_num_candidates=32,
        mpc_num_elites=3,
        mpc_horizon=1,
        mpc_noise_std=0.80,
        mpc_trust_weight=0.50,
        device="cpu",
    )
    pol_steer = JEPAGramRegPolicy(cfg_steer)
    with torch.no_grad():
        # Encoder concatenates [raw_st (4), state_mlp(raw_st) (12)] -> projector(16 -> 4): map first 4 cols to identity z = s
        pol_steer.encoder.projector.weight.zero_()
        pol_steer.encoder.projector.weight[:, :4].copy_(torch.eye(4))
        pol_steer.encoder.projector.bias.zero_()
        pol_steer.world_basis_full.zero_()
        pol_steer.world_basis_full[:, :2].copy_(torch.eye(4)[:, :2])
        pol_steer.ctrl_basis_full.zero_()
        pol_steer.ctrl_basis_full[:, :2].copy_(torch.eye(4)[:, :2])
        pol_steer.active_world_dim.fill_(2)
        pol_steer.active_ctrl_dim.fill_(2)
        pol_steer.basis_initialized.fill_(True)

    # Train predictor & IDM lightly on linear step z1[:2] = z0[:2] + 0.25 * a so MPC accurately rolls out 1 step
    opt_s = torch.optim.AdamW(
        list(pol_steer.predictor.parameters()) + list(pol_steer.idm_head.parameters()), lr=1.0e-2
    )
    g_s = torch.Generator().manual_seed(506)
    for _ in range(120):
        s_b = torch.randn((64, 4), generator=g_s) * 0.5
        a_b = torch.rand((64, 2), generator=g_s) * 2.0 - 1.0
        s_n = s_b.clone()
        s_n[:, :2] = s_b[:, :2] + 0.25 * a_b
        z_b, _ = pol_steer.encoder({"observation.state": s_b})
        z_n = s_n
        pred_n = pol_steer.predictor(z_b, a_b)
        idm_a = pol_steer.idm_head(torch.cat([z_b, z_n - z_b], dim=-1))
        l_s = (pred_n - z_n).square().mean() + (idm_a - a_b).square().mean()
        opt_s.zero_grad()
        l_s.backward()
        opt_s.step()

    batch_detour = {
        "observation.state": torch.tensor([[0.0, -0.20, 0.0, 0.0]]),
        "goal.observation.state": torch.tensor([[0.0, 0.20, 0.0, 0.0]]),
    }
    torch.manual_seed(507)
    pol_steer.reset()
    a_unattached = pol_steer.select_action(batch_detour)

    # Attaching an UNBUILT planner must produce the exact same action (trust_w must NOT be slashed!)
    pol_steer.attach_hierarchical_planner(HierarchicalGramianPlanner(max_nodes=16))
    torch.manual_seed(507)
    pol_steer.reset()
    a_unbuilt = pol_steer.select_action(batch_detour)
    assert torch.allclose(a_unattached, a_unbuilt, atol=1.0e-6)

    # Build a right-side detour graph: (0, -0.2) -> (+0.6, -0.2) -> (+0.6, +0.2) -> (0, +0.2)
    pts2 = torch.tensor(
        [
            [0.0, -0.20],
            [0.20, -0.20],
            [0.40, -0.20],
            [0.60, -0.20],
            [0.60, 0.00],
            [0.60, 0.20],
            [0.40, 0.20],
            [0.20, 0.20],
            [0.0, 0.20],
        ],
        dtype=torch.float32,
    )
    pts4 = torch.cat([pts2, torch.zeros((pts2.shape[0], 2))], dim=-1)
    z0_path = pts4[:-1].repeat(4, 1)
    z1_path = pts4[1:].repeat(4, 1)
    built_planner = HierarchicalGramianPlanner(
        max_nodes=9, lookahead_steps=2, direct_snap_scale=0.5, goal_mode="full_world"
    )
    built_planner.build_transition_graph(z0_path, z1_path, u_world=torch.eye(4)[:, :2])
    pol_steer.attach_hierarchical_planner(built_planner)

    torch.manual_seed(507)
    pol_steer.reset()
    a_detour = pol_steer.select_action(batch_detour)
    # Without planner, direct goal (0, +0.20) pulls straight +y (a_x near 0); with detour planner, subgoal (+0.4, -0.2) pulls +x!
    assert float(a_detour[0, 0].item()) > float(a_unattached[0, 0].item()) + 0.25


