"""Turnkey 1-Command Live USB-Webcam & Offline Dropout Tester for Physical SO-101 Arms (`v0.4.0`).

Allows physical Hugging Face `LeRobot` `SO-101` (`so100_follower`) owners to load a pretrained
`JEPAGramRegPolicy` checkpoint (`ManuelBoissiere/lerobot-jepa-gramreg-so101-v04` or a local bundle)
and verify real-time 6-DoF motor command stability when either the overhead (`up`) or side (`side`)
USB webcam is covered by hand, unplugged, or blacked out (`tau_cam = 0.00`).

Usage:
  1. Installed package CLI or `python -m` (offline self-test, zero physical webcams or OpenCV required):
     python -m lerobot_policy_jepa_gramreg.scripts.run_so101_live_usb_webcam_dropout_demo --checkpoint ManuelBoissiere/lerobot-jepa-gramreg-so101-v04 --self-test
     lerobot-jepa-so101-webcam-demo --checkpoint ManuelBoissiere/lerobot-jepa-gramreg-so101-v04 --self-test

  2. Live dual USB webcams on desk (OpenCV indices 0 and 1, dry-run motor readout in degrees):
     python -m lerobot_policy_jepa_gramreg.scripts.run_so101_live_usb_webcam_dropout_demo --checkpoint ManuelBoissiere/lerobot-jepa-gramreg-so101-v04 --usb-cams 0 1 --steps 120 --simulate-up-blackout-after 40
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any
import warnings

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from lerobot_policy_jepa_gramreg import JEPAGramRegPolicy  # noqa: E402


def _load_action_stats(checkpoint: str, action_dim: int = 6) -> tuple[np.ndarray, np.ndarray]:
    local_stats = Path(checkpoint) / "action_stats.json"
    if local_stats.is_file():
        d = json.loads(local_stats.read_text(encoding="utf-8"))
        return np.array(d["action_mean_deg"], dtype=np.float32), np.array(d["action_std_deg"], dtype=np.float32)
    if "/" in checkpoint and not Path(checkpoint).exists():
        from huggingface_hub import hf_hub_download

        try:
            dl = Path(hf_hub_download(repo_id=checkpoint, filename="action_stats.json"))
            d = json.loads(dl.read_text(encoding="utf-8"))
            return np.array(d["action_mean_deg"], dtype=np.float32), np.array(d["action_std_deg"], dtype=np.float32)
        except Exception as exc:  # noqa: BLE001
            warnings.warn(
                f"Could not load action_stats.json from {checkpoint!r} ({type(exc).__name__}: {exc}); "
                "reporting raw normalized policy outputs (mean=0, std=1).",
                stacklevel=2,
            )
            return np.zeros(action_dim, dtype=np.float32), np.ones(action_dim, dtype=np.float32)
    warnings.warn(
        f"No action_stats.json found in {checkpoint!r}; reporting raw normalized policy outputs (mean=0, std=1).",
        stacklevel=2,
    )
    return np.zeros(action_dim, dtype=np.float32), np.ones(action_dim, dtype=np.float32)


def _preprocess_bgr_to_tensor(cv2_mod: Any, bgr: np.ndarray, hw: int, device: torch.device) -> torch.Tensor:
    rgb = cv2_mod.cvtColor(cv2_mod.resize(bgr, (hw, hw), interpolation=cv2_mod.INTER_AREA), cv2_mod.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).to(device=device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0


def _build_obs_from_policy_features(
    policy: JEPAGramRegPolicy,
    cam_frames: list[torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    cam_keys = list(policy.config.image_features.keys())
    obs: dict[str, torch.Tensor] = {}
    for idx_c, ck in enumerate(cam_keys):
        obs[ck] = cam_frames[min(idx_c, len(cam_frames) - 1)]
    if policy.config.robot_state_feature is not None:
        st_shape = (1, *tuple(int(x) for x in policy.config.robot_state_feature.shape))
        obs["observation.state"] = torch.zeros(st_shape, device=device, dtype=torch.float32)
    return obs


def run_self_test(policy: JEPAGramRegPolicy, act_mean: np.ndarray, act_std: np.ndarray, device: torch.device) -> None:
    """Verify deterministic finite motor outputs across active, single-blackout, and all-camera blackout frames."""
    policy.eval()
    policy.reset()
    cam_keys = list(policy.config.image_features.keys())
    if not cam_keys:
        raise ValueError("run_self_test requires a visual JEPAGramRegPolicy checkpoint with >= 1 image feature.")
    hw = int(next(iter(policy.config.image_features.values())).shape[-1])

    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, hw, device=device),
        torch.linspace(-1.0, 1.0, hw, device=device),
        indexing="ij",
    )
    red_brick = torch.exp(-((xx - 0.15) ** 2 + (yy - 0.10) ** 2) / (2.0 * 0.12 * 0.12))
    cyan_grip = torch.exp(-((xx + 0.10) ** 2 + (yy + 0.05) ** 2) / (2.0 * 0.10 * 0.10))
    up_clean = (
        torch.stack([0.18 + 0.75 * red_brick, 0.18 + 0.65 * cyan_grip, 0.18 + 0.65 * cyan_grip], dim=0)
        .unsqueeze(0)
        .clamp(0.0, 1.0)
    )
    side_clean = (
        torch.stack([0.16 + 0.70 * red_brick, 0.16 + 0.60 * cyan_grip, 0.16 + 0.60 * cyan_grip], dim=0)
        .unsqueeze(0)
        .clamp(0.0, 1.0)
    )

    n_cams = len(cam_keys)
    clean_frames = [up_clean if i == 0 else side_clean for i in range(n_cams)]
    cam0_black = [torch.zeros_like(up_clean) if i == 0 else side_clean for i in range(n_cams)]
    cam0_nan = [torch.full_like(up_clean, float("nan")) if i == 0 else side_clean for i in range(n_cams)]
    aux_black = [up_clean if i == 0 else torch.zeros_like(side_clean) for i in range(n_cams)]
    all_black = [torch.zeros_like(up_clean) for _ in range(n_cams)]

    phases = [
        ("All Webcams Active", clean_frames),
        ("Primary Webcam Blackout (0.0)", cam0_black),
        ("Primary Webcam NaN Frame", cam0_nan),
        ("Aux Webcam Blackout (0.0)", aux_black),
        ("Simultaneous All-Cam Blackout", all_black),
    ]
    for label, frames_p in phases:
        obs = _build_obs_from_policy_features(policy, frames_p, device)
        with torch.no_grad():
            act_norm = policy.select_action(obs)[0].detach().cpu().numpy()
            gates = policy.encoder.last_camera_gates
        act_deg = act_norm * act_std + act_mean
        assert np.isfinite(act_deg).all(), f"Non-finite action under {label}: {act_deg}"
        g_list = [round(float(x), 3) for x in gates[0].detach().cpu().tolist()] if gates is not None else []
        print(
            f"[SELF-TEST] {label:30s} | gates={g_list} | cmd (deg) = [{', '.join(f'{v:6.2f}' for v in act_deg)}]",
            flush=True,
        )

    # Verify Primary Blackout (0.0) and Primary NaN Frame produce identical commands when reset from same state
    policy.reset()
    a0 = policy.select_action(_build_obs_from_policy_features(policy, cam0_black, device))
    policy.reset()
    a_nan = policy.select_action(_build_obs_from_policy_features(policy, cam0_nan, device))
    diff = float((a0 - a_nan).abs().max().item())
    assert diff < 1.0e-6, f"Expected exact zero-precision blackout==NaN invariance, got diff={diff}"
    print(f"[SELF-TEST PASSED] Zero-precision blackout/NaN invariance diff = {diff:.2e}", flush=True)


def run_live_usb_loop(
    policy: JEPAGramRegPolicy,
    act_mean: np.ndarray,
    act_std: np.ndarray,
    device: torch.device,
    *,
    up_cam_idx: int,
    side_cam_idx: int,
    steps: int,
    fps: float,
    simulate_up_blackout_after: int,
) -> None:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "Live USB webcam streaming requires opencv-python (`pip install opencv-python`). "
            "Pass `--self-test` to verify the checkpoint without OpenCV or physical webcams."
        ) from exc

    cap_up = cv2.VideoCapture(up_cam_idx)
    cap_side = cv2.VideoCapture(side_cam_idx)
    if not cap_up.isOpened() or not cap_side.isOpened():
        cap_up.release()
        cap_side.release()
        raise RuntimeError(
            f"Could not open USB webcams indices ({up_cam_idx}, {side_cam_idx}). "
            "Pass --self-test to verify the checkpoint without physical USB webcams attached."
        )

    hw = int(next(iter(policy.config.image_features.values())).shape[-1])
    n_cams = max(1, len(policy.config.image_features))
    policy.eval()
    policy.reset()
    dt_target = 1.0 / max(1.0, fps)

    try:
        for step_i in range(steps):
            t0 = time.perf_counter()
            ok_u, bgr_u = cap_up.read()
            ok_s, bgr_s = cap_side.read()
            u_t = (
                _preprocess_bgr_to_tensor(cv2, bgr_u, hw, device)
                if (ok_u and bgr_u is not None)
                else torch.zeros((1, 3, hw, hw), device=device)
            )
            s_t = (
                _preprocess_bgr_to_tensor(cv2, bgr_s, hw, device)
                if (ok_s and bgr_s is not None)
                else torch.zeros((1, 3, hw, hw), device=device)
            )
            if 0 <= simulate_up_blackout_after <= step_i:
                u_t = torch.zeros_like(u_t)

            frames_live = [u_t if i == 0 else s_t for i in range(n_cams)]
            obs = _build_obs_from_policy_features(policy, frames_live, device)
            with torch.no_grad():
                act_norm = policy.select_action(obs)[0].detach().cpu().numpy()
                gates = policy.encoder.last_camera_gates
            act_deg = act_norm * act_std + act_mean
            g_str = ", ".join(f"{float(g):.2f}" for g in gates[0]) if gates is not None else "n/a"
            print(
                f"[step {step_i:03d}] gates=[{g_str}] | SO-101 6-DoF target (deg): [{', '.join(f'{v:6.2f}' for v in act_deg)}]",
                flush=True,
            )
            elapsed = time.perf_counter() - t0
            if elapsed < dt_target:
                time.sleep(dt_target - elapsed)
    finally:
        cap_up.release()
        cap_side.release()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="ManuelBoissiere/lerobot-jepa-gramreg-so101-v04",
        help="Hugging Face Hub repo_id or local checkpoint folder.",
    )
    parser.add_argument("--usb-cams", type=int, nargs=2, default=[0, 1], metavar=("UP_IDX", "SIDE_IDX"))
    parser.add_argument("--steps", type=int, default=90)
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--simulate-up-blackout-after", type=int, default=30)
    parser.add_argument("--task-index", type=int, default=0, help="Active task index for multi-task v0.5+ checkpoints.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--self-test", action="store_true", help="Run deterministic offline dropout & NaN check.")
    args = parser.parse_args()

    dev = torch.device(args.device)
    policy = JEPAGramRegPolicy.from_pretrained(args.checkpoint).to(dev)
    policy.set_task_index(int(args.task_index))
    act_dim = int(policy.config.action_feature.shape[0]) if policy.config.action_feature is not None else 6
    act_mean, act_std = _load_action_stats(args.checkpoint, action_dim=act_dim)

    if args.self_test:
        run_self_test(policy, act_mean, act_std, dev)
    else:
        run_live_usb_loop(
            policy,
            act_mean,
            act_std,
            dev,
            up_cam_idx=int(args.usb_cams[0]),
            side_cam_idx=int(args.usb_cams[1]),
            steps=int(args.steps),
            fps=float(args.fps),
            simulate_up_blackout_after=int(args.simulate_up_blackout_after),
        )


if __name__ == "__main__":
    main()
