"""Intent-verifying tests for lerobot_policy_jepa_gramreg v0.7.0 (Theorem 19):
  - 1-Step Markovian PRAG-Selected Reflow Action-Chunk Distillation (`enable_prag_reflow_distill`)
  - DDP parameter-gradient completeness across `flow_chunk_head` + `reflow_distiller`
  - O(1) 1-step inference bypass (`use_one_step_reflow_eval=True`) & bimodal midpoint-collapse avoidance
  - Bit-exact `0.00e+00` `from_pretrained` backward migration from v0.1..v0.6.1 checkpoints
"""

from __future__ import annotations

import json
from pathlib import Path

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


def test_v070_version_validation_and_v06_from_pretrained_parity(tmp_path: Path) -> None:
    assert tuple(int(x) for x in lpjg.__version__.split(".")) >= (0, 7, 0)
    in_ft, out_ft = _state_only_features()

    with pytest.raises(ValueError, match="reflow_distill_coeff"):
        JEPAGramRegConfig(input_features=in_ft, output_features=out_ft, reflow_distill_coeff=-0.1)
    with pytest.raises(ValueError, match="reflow_teacher_steps"):
        JEPAGramRegConfig(input_features=in_ft, output_features=out_ft, reflow_teacher_steps=0)
    with pytest.raises(ValueError, match="reflow_teacher_mix"):
        JEPAGramRegConfig(input_features=in_ft, output_features=out_ft, reflow_teacher_mix=1.2)
    with pytest.raises(ValueError, match="chunk_head_type='flow_matching'"):
        JEPAGramRegConfig(
            input_features=in_ft,
            output_features=out_ft,
            chunk_head_type="deterministic",
            enable_prag_reflow_distill=True,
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
    assert pol.reflow_distiller is None
    pol.eval()

    batch = {"observation.state": torch.randn(3, 4)}
    with torch.no_grad():
        ref_chunk = pol.predict_action_chunk(batch)

    save_dir = tmp_path / "v061_simulated_ckpt"
    pol.save_pretrained(save_dir)
    cfg_path = save_dir / "config.json"
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    for v07_key in (
        "enable_prag_reflow_distill",
        "reflow_distill_coeff",
        "reflow_teacher_steps",
        "reflow_teacher_mix",
        "use_one_step_reflow_eval",
    ):
        raw.pop(v07_key, None)
    cfg_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    reloaded = JEPAGramRegPolicy.from_pretrained(save_dir)
    reloaded.eval()
    assert reloaded.config.enable_prag_reflow_distill is False
    assert reloaded.reflow_distiller is None
    with torch.no_grad():
        rel_chunk = reloaded.predict_action_chunk(batch)
    assert float((ref_chunk - rel_chunk).abs().max().item()) == 0.0


def test_enable_prag_reflow_distill_ddp_gradients_one_step_bypass_and_checkpoint_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify DDP gradient completeness, O(1) 1-step inference without ODE execution, and checkpoint resume."""
    torch.manual_seed(701)
    in_ft, out_ft = _state_only_features(dim=4, act_dim=2)
    cfg = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        latent_dim=8,
        hidden_dim=32,
        chunk_size=4,
        n_action_steps=2,
        enable_prag_reflow_distill=True,
        reflow_distill_coeff=0.60,
        reflow_teacher_steps=2,
        use_one_step_reflow_eval=True,
        use_contact_switch_mpc=False,
        prag_weight=0.4,
        device="cpu",
    )
    pol = JEPAGramRegPolicy(cfg)
    assert pol.reflow_distiller is not None
    pol.train()

    batch = {
        "observation.state": torch.randn(20, 4),
        "next.observation.state": torch.randn(20, 4),
        "action": torch.randn(20, 4, 2),
    }
    loss, loss_dict = pol.forward(batch)
    assert "reflow_distill_loss" in loss_dict and loss_dict["reflow_distill_loss"] > 0.0
    loss.backward()

    missing_grads = [
        name for name, p in pol.named_parameters() if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())
    ]
    assert not missing_grads, f"Parameters missing finite gradients: {missing_grads}"

    # Verify O(1) 1-step inference bypasses multi-step flow_chunk_head ODE integration completely
    pol.eval()
    eval_batch = {"observation.state": torch.randn(3, 4)}

    def _forbidden_ode(*args, **kwargs):
        raise RuntimeError("Multi-step ODE must not execute when use_one_step_reflow_eval=True!")

    assert pol.flow_chunk_head is not None
    monkeypatch.setattr(pol.flow_chunk_head, "sample_branches_and_best", _forbidden_ode)
    with torch.no_grad():
        chunk_1step = pol.predict_action_chunk(eval_batch)
    assert chunk_1step.shape == (3, 4, 2) and torch.isfinite(chunk_1step).all()

    # Save & reload v0.7.0 checkpoint with reflow_distiller enabled
    ckpt_dir = tmp_path / "v07_reflow_ckpt"
    pol.save_pretrained(ckpt_dir)
    reloaded = JEPAGramRegPolicy.from_pretrained(ckpt_dir)
    reloaded.eval()
    assert reloaded.reflow_distiller is not None
    with torch.no_grad():
        chunk_reloaded = reloaded.predict_action_chunk(eval_batch)
    assert float((chunk_1step - chunk_reloaded).abs().max().item()) == 0.0


def test_policy_prag_reflow_avoids_bimodal_midpoint_collapse(monkeypatch: pytest.MonkeyPatch) -> None:
    """When flow teacher branches bifurcate into (+a*, -a*) and dataset labels alternate 50/50,
    the policy's 1-step PRAG-Reflow distiller must commit to a valid detour branch instead of 0."""
    torch.manual_seed(702)
    in_ft, out_ft = _state_only_features(dim=4, act_dim=2)
    cfg = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        latent_dim=6,
        hidden_dim=48,
        chunk_size=4,
        n_action_steps=2,
        enable_prag_reflow_distill=True,
        reflow_distill_coeff=1.0,
        use_one_step_reflow_eval=True,
        use_contact_switch_mpc=False,
        action_chunk_coeff=0.0,
        jepa_pred_coeff=0.0,
        idm_coeff=0.0,
        gramreg_coeff=0.0,
        belief_loss_coeff=0.0,
        device="cpu",
    )
    pol = JEPAGramRegPolicy(cfg)
    assert pol.flow_chunk_head is not None and pol.reflow_distiller is not None

    bsz = 24
    s0 = torch.tensor([[0.5, -0.4, 0.2, 0.1]]).expand(bsz, 4).clone()
    a_star = torch.tensor([0.80, -0.70]).view(1, 1, 2).expand(bsz, 4, 2).clone()
    signs = torch.where(torch.arange(bsz) % 2 == 0, 1.0, -1.0).view(bsz, 1, 1)
    alt_actions = signs * a_star

    # Monkeypatch teacher to emit exact antipodal (+a*, -a*) branches so we isolate distiller behavior inside forward()
    monkeypatch.setattr(
        pol.flow_chunk_head,
        "sample_unsorted_branches",
        lambda cond, **kw: torch.stack([a_star[: cond.shape[0]], -a_star[: cond.shape[0]]], dim=1),
    )

    opt = torch.optim.AdamW(pol.reflow_distiller.parameters(), lr=8.0e-3)
    pol.train()
    batch = {
        "observation.state": s0,
        "next.observation.state": s0,
        "action": alt_actions,
    }
    for _ in range(90):
        loss, _ = pol.forward(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    pol.eval()
    with torch.no_grad():
        pred = pol.predict_action_chunk({"observation.state": s0[:2]})
    # Must commit sharply to one antipodal branch (+/- a_star), never collapsing near 0!
    err_pos = float((pred - a_star[:2]).abs().max().item())
    err_neg = float((pred + a_star[:2]).abs().max().item())
    assert min(err_pos, err_neg) < 0.10, f"Expected commitment to +/-a*, got pred={pred[0, 0].tolist()}"


def test_policy_prag_reflow_bfloat16_weights_and_zero_coeff_ddp_grad_safety() -> None:
    """Verify full bfloat16 model cast and zero-coeff DDP parameter gradient attachment."""
    torch.manual_seed(703)
    in_ft, out_ft = _state_only_features(dim=4, act_dim=2)
    cfg_bf16 = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        latent_dim=6,
        hidden_dim=32,
        chunk_size=4,
        n_action_steps=2,
        enable_prag_reflow_distill=True,
        reflow_distill_coeff=0.5,
        use_contact_switch_mpc=False,
        device="cpu",
    )
    pol_bf16 = JEPAGramRegPolicy(cfg_bf16).to(dtype=torch.bfloat16)
    pol_bf16.train()
    batch_bf16 = {
        "observation.state": torch.randn(16, 4, dtype=torch.bfloat16),
        "next.observation.state": torch.randn(16, 4, dtype=torch.bfloat16),
        "action": torch.randn(16, 4, 2, dtype=torch.bfloat16),
    }
    loss_bf, _ = pol_bf16.forward(batch_bf16)
    assert torch.isfinite(loss_bf)
    loss_bf.backward()
    pol_bf16.eval()
    with torch.no_grad():
        out_bf = pol_bf16.predict_action_chunk({"observation.state": batch_bf16["observation.state"][:2]})
    assert out_bf.shape == (2, 4, 2) and torch.isfinite(out_bf).all()

    # Zero-coeff DDP safety: every reflow_distiller parameter must still receive a finite zero gradient
    cfg_zero = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        latent_dim=6,
        hidden_dim=32,
        chunk_size=4,
        n_action_steps=2,
        enable_prag_reflow_distill=True,
        reflow_distill_coeff=0.0,
        use_contact_switch_mpc=False,
        device="cpu",
    )
    pol_zero = JEPAGramRegPolicy(cfg_zero)
    pol_zero.train()
    loss_z, _ = pol_zero.forward({k: v.float() for k, v in batch_bf16.items()})
    loss_z.backward()
    missing = [n for n, p in pol_zero.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, f"DDP unused parameters when reflow_distill_coeff=0.0: {missing}"


def test_dual_camera_visual_bfloat16_float64_and_default_o1_reflow_bypass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression test for pre-PyPI senior reviewer findings:
    1. Dual-camera FeatureType.VISUAL policy cast to bfloat16 and float64 runs forward(), backward(), and multi-step select_action().
    2. Default JEPAGramRegConfig(..., enable_prag_reflow_distill=True) bypasses 24x4 MPC rollout for true O(1) 1-step eval,
       and when reflow_bypass_mpc=False with goal_latent, populates MPC candidate slots with antipodal anchor_index=1.
    """
    from lerobot.configs.types import FeatureType, PolicyFeature

    torch.manual_seed(704)
    in_ft = {
        "observation.images.top": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)),
        "observation.images.wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(4,)),
    }
    out_ft = {
        "action": PolicyFeature(type=FeatureType.ACTION, shape=(3,)),
    }
    for dt in (torch.bfloat16, torch.float64):
        cfg = JEPAGramRegConfig(
            input_features=in_ft,
            output_features=out_ft,
            latent_dim=8,
            hidden_dim=32,
            spatial_channels=4,
            chunk_size=4,
            n_action_steps=2,
            use_belief_filter=True,
            local_contrast_norm=True,
            enable_prag_reflow_distill=True,
            reflow_distill_coeff=0.5,
            device="cpu",
        )
        pol = JEPAGramRegPolicy(cfg).to(dtype=dt)
        pol.train()
        batch = {
            "observation.images.top": torch.rand(6, 3, 64, 64, dtype=dt),
            "observation.images.wrist": torch.rand(6, 3, 64, 64, dtype=dt),
            "observation.state": torch.randn(6, 4, dtype=dt),
            "next.observation.images.top": torch.rand(6, 3, 64, 64, dtype=dt),
            "next.observation.images.wrist": torch.rand(6, 3, 64, 64, dtype=dt),
            "next.observation.state": torch.randn(6, 4, dtype=dt),
            "prev.observation.images.top": torch.rand(6, 3, 64, 64, dtype=dt),
            "prev.observation.images.wrist": torch.rand(6, 3, 64, 64, dtype=dt),
            "prev.observation.state": torch.randn(6, 4, dtype=dt),
            "prev.action": torch.randn(6, 3, dtype=dt),
            "action": torch.randn(6, 4, 3, dtype=dt),
        }
        loss, _ = pol.forward(batch)
        assert torch.isfinite(loss)
        loss.backward()

        pol.eval()
        pol.reset()
        pred_calls = {"n": 0}
        orig_pred = pol.predictor.forward

        def _counted_pred(z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
            pred_calls["n"] += 1
            return orig_pred(z, a)

        monkeypatch.setattr(pol.predictor, "forward", _counted_pred)
        obs1 = {
            "observation.images.top": batch["observation.images.top"][:1],
            "observation.images.wrist": batch["observation.images.wrist"][:1],
            "observation.state": batch["observation.state"][:1],
        }
        a1 = pol.select_action(obs1)
        assert a1.shape == (1, 3) and torch.isfinite(a1).all()
        assert pred_calls["n"] == 0, f"Expected 0 MPC predictor calls on O(1) Reflow step 0, got {pred_calls['n']}"
        a2 = pol.select_action(obs1)
        a3 = pol.select_action(obs1)
        assert torch.isfinite(a2).all() and torch.isfinite(a3).all()
        assert pred_calls["n"] <= 2, f"Expected O(1) belief prior calls only, got {pred_calls['n']}"

    cfg_mpc = JEPAGramRegConfig(
        input_features=in_ft,
        output_features=out_ft,
        latent_dim=8,
        hidden_dim=32,
        spatial_channels=4,
        chunk_size=4,
        n_action_steps=2,
        use_belief_filter=False,
        enable_prag_reflow_distill=True,
        reflow_bypass_mpc=False,
        use_contact_switch_mpc=True,
        mpc_num_candidates=6,
        mpc_horizon=2,
        device="cpu",
    )
    pol_mpc = JEPAGramRegPolicy(cfg_mpc)
    pol_mpc.eval()
    seen_anchors: list[int] = []
    assert pol_mpc.reflow_distiller is not None
    orig_p1 = pol_mpc.reflow_distiller.predict_one_step

    def _track_anchor(cond: torch.Tensor, *, anchor_index: int = 0, clamp_range=None) -> torch.Tensor:
        seen_anchors.append(int(anchor_index))
        return orig_p1(cond, anchor_index=anchor_index, clamp_range=clamp_range)

    monkeypatch.setattr(pol_mpc.reflow_distiller, "predict_one_step", _track_anchor)
    with torch.no_grad():
        c_out = pol_mpc.predict_action_chunk(
            {
                "observation.images.top": torch.rand(2, 3, 64, 64),
                "observation.images.wrist": torch.rand(2, 3, 64, 64),
                "observation.state": torch.randn(2, 4),
                "goal_latent": torch.randn(2, 8),
            }
        )
    assert c_out.shape == (2, 4, 3) and torch.isfinite(c_out).all()
    assert seen_anchors == [0, 1], f"Expected antipodal anchors [0, 1], got {seen_anchors}"

