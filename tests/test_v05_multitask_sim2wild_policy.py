"""Intent-verifying tests for lerobot_policy_jepa_gramreg v0.5.0 Multi-Task Co-Training, 3-Camera Wrist+Head Belief, & Sim-to-Wild (Theorem 17)."""

from __future__ import annotations

import json
from pathlib import Path

from lerobot.configs.types import FeatureType, PolicyFeature
import pytest
import torch

import lerobot_policy_jepa_gramreg as lpjg
from lerobot_policy_jepa_gramreg import JEPAGramRegConfig, JEPAGramRegPolicy
from lerobot_policy_jepa_gramreg.scripts.run_so101_live_usb_webcam_dropout_demo import run_self_test


def _three_cam_features(img_hw: int = 32) -> tuple[dict[str, PolicyFeature], dict[str, PolicyFeature]]:
    in_ft = {
        "observation.images.head": PolicyFeature(type=FeatureType.VISUAL, shape=(3, img_hw, img_hw)),
        "observation.images.left_wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, img_hw, img_hw)),
        "observation.images.right_wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, img_hw, img_hw)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(3,)),
    }
    out_ft = {
        "action": PolicyFeature(type=FeatureType.ACTION, shape=(3,)),
    }
    return in_ft, out_ft


def _render_spot(pos_2d: torch.Tensor, hw: int = 32, *, bg_rgb: tuple[float, float, float] = (0.85, 0.85, 0.85)) -> torch.Tensor:
    """Render `[B, 3, H, W]` red marker on configurable table color `bg_rgb` (testing white digital twin -> dark wood/blue wild swap!)."""
    bsz = pos_2d.shape[0]
    ys = torch.linspace(-1.0, 1.0, hw, device=pos_2d.device)
    xs = torch.linspace(-1.0, 1.0, hw, device=pos_2d.device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    dx = gx.unsqueeze(0) - pos_2d[:, 0].view(bsz, 1, 1)
    dy = gy.unsqueeze(0) - pos_2d[:, 1].view(bsz, 1, 1)
    spot = torch.exp(-(dx * dx + dy * dy) / (2.0 * 0.12 * 0.12))
    r = bg_rgb[0] * (1.0 - spot) + 0.92 * spot
    gr = bg_rgb[1] * (1.0 - spot) + 0.12 * spot
    b = bg_rgb[2] * (1.0 - spot) + 0.12 * spot
    return torch.stack([r, gr, b], dim=1).clamp(0.0, 1.0)


def test_version_v050_and_backward_from_pretrained_v04_migration(tmp_path: Path) -> None:
    """Saving a single-task num_tasks=1 policy and stripping v0.5 fields from config.json must reload with 0.00e+00 delta."""
    assert tuple(int(x) for x in lpjg.__version__.split(".")) >= (0, 5, 0)
    in_ft, out_ft = _three_cam_features(img_hw=32)
    cfg = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        num_tasks=1,
        latent_dim=12,
        hidden_dim=64,
        spatial_channels=4,
        attended_value_dim=0,
        chunk_size=4,
        n_action_steps=2,
        use_contact_switch_mpc=False,
        device="cpu",
    )
    pol = JEPAGramRegPolicy(cfg)
    assert pol.task_embedding is None, "num_tasks=1 must add zero task_embedding parameters for v0.1..v0.4 Hub parity!"
    pol.eval()

    obs = {
        "observation.images.head": _render_spot(torch.zeros((2, 2))),
        "observation.images.left_wrist": _render_spot(torch.zeros((2, 2))),
        "observation.images.right_wrist": _render_spot(torch.zeros((2, 2))),
        "observation.state": torch.zeros((2, 3)),
    }
    pol.reset()
    ref_chunk = pol.predict_action_chunk(obs)

    save_dir = tmp_path / "legacy_v04_ckpt"
    pol.save_pretrained(save_dir)
    cfg_path = save_dir / "config.json"
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    raw.pop("num_tasks", None)
    raw.pop("task_embedding_dim", None)
    cfg_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    reloaded = JEPAGramRegPolicy.from_pretrained(save_dir, strict=True)
    reloaded.eval()
    reloaded.reset()
    rel_chunk = reloaded.predict_action_chunk(obs)
    max_diff = float((ref_chunk - rel_chunk).abs().max().item())
    assert max_diff == 0.0, f"Expected exact 0.00e+00 backward reload parity, got {max_diff}"


def test_v050_3task_3cam_head_plus_wrists_intent_routing_and_head_blackout_sim2wild(tmp_path: Path) -> None:
    """Theorem 17.2-17.4: Single co-trained 3-task 3-camera policy routes distinct task goals from identical arm states,
    stays invariant to white-to-blue table color swap, and survives Head camera NaN/blackout via Dual-Wrist belief!"""
    torch.manual_seed(1705)
    in_ft, out_ft = _three_cam_features(img_hw=32)
    cfg = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        num_tasks=3,
        task_embedding_dim=16,
        gramreg_mode="auto",
        chunk_head_type="deterministic",
        latent_dim=12,
        hidden_dim=96,
        spatial_channels=6,
        attended_value_dim=0,
        local_contrast_norm=True,
        chunk_size=4,
        n_action_steps=2,
        use_belief_filter=True,
        belief_anisotropic_precision=True,
        stereo_complementary_dims=4,
        ctc_window_size=384,
        use_contact_switch_mpc=False,
        device="cpu",
    )
    pol = JEPAGramRegPolicy(cfg)
    assert pol.task_embedding is not None
    pol.train()
    opt = torch.optim.AdamW(pol.parameters(), lr=4.0e-3)

    # 3 distinct task goals from the SAME robot state (Task 0 -> +X, Task 1 -> -Z insert, Task 2 -> +Y push)
    task_goals = torch.tensor(
        [
            [0.85, 0.00, 0.00],
            [0.00, 0.00, -0.85],
            [0.00, 0.85, 0.00],
        ],
        dtype=torch.float32,
    )
    g = torch.Generator().manual_seed(1706)
    bsz = 36
    for step_i in range(55):
        tids = torch.arange(bsz) % 3
        p_curr = (torch.rand((bsz, 3), generator=g) * 0.8) - 0.4
        goals = task_goals[tids]
        act_tgt = (goals - 0.5 * p_curr).clamp(-1.0, 1.0)
        p_next = (p_curr + 0.4 * act_tgt).clamp(-0.65, 0.65)

        # Trained ONLY on Clean Digital-Twin White Table (0.88, 0.88, 0.88)!
        batch = {
            "observation.images.head": _render_spot(p_curr[:, :2], bg_rgb=(0.88, 0.88, 0.88)),
            "observation.images.left_wrist": _render_spot(p_curr[:, [0, 2]], bg_rgb=(0.88, 0.88, 0.88)),
            "observation.images.right_wrist": _render_spot(p_curr[:, [1, 2]], bg_rgb=(0.88, 0.88, 0.88)),
            "observation.state": p_curr,
            "next.observation.images.head": _render_spot(p_next[:, :2], bg_rgb=(0.88, 0.88, 0.88)),
            "next.observation.images.left_wrist": _render_spot(p_next[:, [0, 2]], bg_rgb=(0.88, 0.88, 0.88)),
            "next.observation.images.right_wrist": _render_spot(p_next[:, [1, 2]], bg_rgb=(0.88, 0.88, 0.88)),
            "next.observation.state": p_next,
            "task_index": tids,
            "action": act_tgt.unsqueeze(1).expand(bsz, 4, 3).clone(),
        }
        opt.zero_grad()
        loss, _ = pol(batch)
        assert torch.isfinite(loss)
        loss.backward()
        if step_i == 0:
            unused = [n for n, p in pol.named_parameters() if p.requires_grad and p.grad is None]
            assert unused == [], f"Unused DDP parameters in v0.5.0 multi-task policy: {unused}"
        opt.step()

    pol.eval()
    p_zero = torch.zeros((1, 3))
    # Continuous 3-task uncut rollout under Sim-to-Wild Dark Blue Table Swap (0.12, 0.22, 0.58) + Head Camera Blackout/NaN!
    wild_obs_head_dead = {
        "observation.images.head": torch.full((1, 3, 32, 32), float("nan")),
        "observation.images.left_wrist": _render_spot(p_zero[:, [0, 2]], bg_rgb=(0.12, 0.22, 0.58)),
        "observation.images.right_wrist": _render_spot(p_zero[:, [1, 2]], bg_rgb=(0.12, 0.22, 0.58)),
        "observation.state": p_zero,
    }
    pol.reset()
    outs = []
    for m_task in range(3):
        pol.set_task_index(m_task)
        assert len(pol._action_queue) == 0, "set_task_index must flush stale queued actions from previous task!"
        a_m = pol.select_action(wild_obs_head_dead)
        assert torch.isfinite(a_m).all()
        outs.append(a_m[0])

    # Task 0 must drive +X (> 0.45), Task 1 must drive -Z (< -0.45), Task 2 must drive +Y (> 0.45)!
    assert float(outs[0][0].item()) > 0.45, f"Task 0 failed under Sim-to-Wild + Head blackout: {outs[0]}"
    assert float(outs[1][2].item()) < -0.45, f"Task 1 failed under Sim-to-Wild + Head blackout: {outs[1]}"
    assert float(outs[2][1].item()) > 0.45, f"Task 2 failed under Sim-to-Wild + Head blackout: {outs[2]}"

    # Roundtrip save_pretrained / from_pretrained for num_tasks=3 (replaying identical continuous Task 0 -> Task 1 sequence!)
    ckpt_dir = tmp_path / "v05_multitask_ckpt"
    pol.save_pretrained(ckpt_dir)
    pol_rt = JEPAGramRegPolicy.from_pretrained(ckpt_dir, strict=True)
    pol_rt.eval()
    pol_rt.reset()
    pol_rt.set_task_index(0)
    a_rt0 = pol_rt.select_action(wild_obs_head_dead)
    pol_rt.set_task_index(1)
    a_rt1 = pol_rt.select_action(wild_obs_head_dead)
    assert torch.allclose(a_rt0[0], outs[0], atol=1.0e-6)
    assert torch.allclose(a_rt1[0], outs[1], atol=1.0e-6)
    assert "task_z_gate.weight" in pol.state_dict()

    # Verify num_tasks=1 (v0.1..v0.4 default) keeps task_embedding and task_z_gate completely absent from state_dict!
    cfg_1t = JEPAGramRegConfig(
        input_features=pol.config.input_features,
        output_features=pol.config.output_features,
        vision_backbone="spotlight_conv",
        latent_dim=12,
        hidden_dim=64,
        spatial_channels=4,
        chunk_size=4,
        n_action_steps=2,
        num_tasks=1,
        device="cpu",
    )
    pol_1t = JEPAGramRegPolicy(cfg_1t)
    assert "task_embedding.weight" not in pol_1t.state_dict()
    assert "task_z_gate.weight" not in pol_1t.state_dict()


def test_v050_flow_matching_multitask_bounds_ddp_variable_gather_and_demo_cli() -> None:
    """Verify v0.5 flow_matching head with num_tasks=3, out-of-range task_index errors, batch task-switch queue flush,
    uneven DDP rank-count gather without double FIFO insertion, and generalized 3-cam self-test CLI."""
    torch.manual_seed(1709)
    in_ft, out_ft = _three_cam_features(img_hw=32)
    cfg = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        num_tasks=3,
        task_embedding_dim=12,
        gramreg_mode="multitask_sim2wild",
        chunk_head_type="flow_matching",
        flow_num_steps=4,
        flow_num_branches=2,
        latent_dim=12,
        hidden_dim=64,
        spatial_channels=4,
        attended_value_dim=0,
        chunk_size=4,
        n_action_steps=3,
        ctc_window_size=256,
        use_contact_switch_mpc=False,
        device="cpu",
    )
    pol = JEPAGramRegPolicy(cfg)
    pol.train()

    bsz = 16
    obs_img = _render_spot(torch.zeros((bsz, 2)))
    valid_batch = {
        "observation.images.head": obs_img,
        "observation.images.left_wrist": obs_img,
        "observation.images.right_wrist": obs_img,
        "observation.state": torch.zeros((bsz, 3)),
        "next.observation.images.head": obs_img,
        "next.observation.images.left_wrist": obs_img,
        "next.observation.images.right_wrist": obs_img,
        "next.observation.state": torch.zeros((bsz, 3)),
        "task_index": torch.arange(bsz) % 3,
        "action": torch.zeros((bsz, 4, 3)),
    }
    loss_fm, _ = pol(valid_batch)
    assert torch.isfinite(loss_fm)
    loss_fm.backward()

    # Out-of-range batch['task_index'] (< 0 or >= num_tasks) must raise ValueError instead of silently clamping
    for bad_idx in (-1, 3, 99):
        bad_batch = dict(valid_batch)
        bad_batch["task_index"] = torch.full((bsz,), bad_idx, dtype=torch.long)
        with pytest.raises(ValueError, match="out of range"):
            pol(bad_batch)

    # Uneven DDP valid-row counts (rank 0 has 11 rows, simulated rank 1 has 7 rows) must gather 18 rows once!
    pol.gramreg.reset_window()
    pre_d = int(pol.encoder.projector.in_features)
    h0_r0 = torch.randn(11, pre_d)
    a0_r0 = torch.randn(11, 3)
    h1_r0 = torch.randn(11, pre_d)
    tid_r0 = torch.ones(11, dtype=torch.long)

    def _mock_uneven_all_gather(out_list: list[torch.Tensor], local_t: torch.Tensor) -> None:
        if local_t.ndim == 1 and local_t.numel() == 1 and local_t.dtype == torch.long:
            out_list[0].copy_(local_t)
            out_list[1].fill_(7)
        else:
            out_list[0].copy_(local_t)
            out_list[1].copy_(local_t)

    synced = pol._ddp_sync_gramreg_window(
        h0_r0,
        a0_r0,
        h1_r0,
        tid_r0,
        all_gather_fn=_mock_uneven_all_gather,
        world_size=2,
    )
    assert synced is True
    assert pol.gramreg._buf_z0 is not None and int(pol.gramreg._buf_z0.shape[0]) == 18
    z_sub = torch.randn(11, 12, requires_grad=True)
    _ = pol.gramreg(z_sub, a0_r0, z_sub.detach(), task_ids=tid_r0, h_t=h0_r0, h_next=h1_r0, update_window=False)
    assert int(pol.gramreg._buf_z0.shape[0]) == 18, "DDP sync + update_window=False must insert exactly 11+7=18 rows!"

    # Switching task_index via batch['task_index'] during eval select_action must flush stale queued actions
    pol.eval()
    pol.reset()
    obs1 = {
        "observation.images.head": _render_spot(torch.zeros((1, 2))),
        "observation.images.left_wrist": _render_spot(torch.zeros((1, 2))),
        "observation.images.right_wrist": _render_spot(torch.zeros((1, 2))),
        "observation.state": torch.zeros((1, 3)),
        "task_index": torch.tensor([0]),
    }
    _ = pol.select_action(obs1)
    assert len(pol._action_queue) == 2  # n_action_steps=3 -> 2 queued actions remain
    obs1_switch = dict(obs1)
    obs1_switch["task_index"] = torch.tensor([2])
    _ = pol.select_action(obs1_switch)
    assert pol._active_task_index == 2

    # Generalized demo self-test works on 3-camera state_dim=3 policy, and num_tasks=1 rejects task_index != 0
    import numpy as np

    run_self_test(pol, np.zeros(3, dtype=np.float32), np.ones(3, dtype=np.float32), torch.device("cpu"))
    cfg_1t = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        num_tasks=1,
        latent_dim=12,
        hidden_dim=64,
        spatial_channels=4,
        attended_value_dim=0,
        chunk_size=4,
        n_action_steps=2,
        device="cpu",
    )
    pol_1t = JEPAGramRegPolicy(cfg_1t)
    pol_1t.set_task_index(0)
    with pytest.raises(ValueError, match="out of range"):
        pol_1t.set_task_index(1)
    with pytest.raises(ValueError, match="out of range"):
        pol_1t.select_action(dict(obs1, task_index=torch.tensor([1])))


