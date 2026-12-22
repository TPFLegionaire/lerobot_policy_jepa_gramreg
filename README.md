# lerobot_policy_jepa_gramreg

Third-party Hugging Face `LeRobot` `v0.7+` policy plugin (`v0.2.0`) implementing Contact-Transitive and Controllability-Gramian JEPA world-model control (`CTC-JEPA`, `KalmanMinimalGramReg`, `Balanced-GramReg`, and unified zero-contact `gramreg_mode="auto"`), `U_world`-conditioned Flow-Matching action-chunk generation (`chunk_head_type="flow_matching"`), and optional `H-JEPA` multi-horizon subgoal steering (`attach_hierarchical_planner`).

Once installed in your Python environment, `LeRobot` discovers `jepa_gramreg` automatically through `register_third_party_plugins()`. You can train and evaluate it with `lerobot-train` and `lerobot-eval` without modifying `LeRobot` source code.

## Plain-English overview

Standard visual world models force every latent feature dimension to carry equal variance. When a robot camera sees moving backgrounds, shifting room lights, or a specular reflection of the robot's own arm, equal-variance objectives such as `SIGReg` and `VCReg` spend most of their capacity encoding background clutter and lock onto bright reflections instead of physical state. When the room lamp moves to the opposite wall, those policies lose track of the robot and object.

`lerobot_policy_jepa_gramreg` prevents both failure modes:

1. **Spatially local `SpatialSoftmax` spotlight encoding.** Extracts localized `32x32` keypoint coordinates without global-image `GroupNorm` cross-talk or `LayerNorm` radial scale erasure on low-dimensional target state vectors. When `vision_backbone="dinov2_vits14"` is selected, `JEPAGramRegConfig` automatically switches `VISUAL` input normalization to `IDENTITY` so `DINOv2ControlAdapter` receives `[0, 1]` RGB images and applies ImageNet standardization once.
2. **Unified `gramreg_mode="auto"` Contact-Transitive and zero-contact Controllability-Gramian shaping.** Separates the latent space into directly motor-actuated robot coordinates `U_ctrl`, passive objects moved during physical collisions `U_ctc`, and uncontrollable background clutter `ker W_H`, while pruning holonomic ego-reflections under Lean 4.36.0 Theorem 13 and dropping passive rank to `0` automatically on contact-free flight (`min_contact_event_fraction=0.015`). Straight-through projector gradient isolation and `safetensors`-persisted `subspace_lock_steps` hold the converged coordinate frame stationary across late-stage policy decay, checkpoint resume, and transparent `v0.1.0` deterministic checkpoint migration.
3. **`U_world`-conditioned Flow-Matching action chunks and `H-JEPA` detour subgoals (`v0.2.0`).** Replaces symmetric left/right L1 flank averaging with `_SubspaceFlowActionChunkHead` (`chunk_head_type="flow_matching"`), integrating persisted antipodal Heun ODE branches conditioned strictly on `z @ P_world` and selecting the stationary fixed-point velocity mode (`0.00e+00` `from_pretrained` reload delta), with homotopy-local elite averaging and optional `attach_hierarchical_planner` (`jepa-gramreg v1.2.0`, Lean Theorem 14) for non-convex barrier detours.

![LeRobot v0.2.0 Subspace Flow vs Official ACTPolicy and DiffusionPolicy](https://raw.githubusercontent.com/TPFLegionaire/lerobot_policy_jepa_gramreg/main/docs/assets/lerobot_v02_act_diffusion_mujoco_benchmarks.png)

![3D MuJoCo 4.2.0 6-DoF Articulated Robot Arm Comparison](https://raw.githubusercontent.com/TPFLegionaire/lerobot_policy_jepa_gramreg/main/docs/assets/mujoco_6dof_arm_robowild_comparison.gif)

![LeRobot RoboWild 5-Seed Benchmark](https://raw.githubusercontent.com/TPFLegionaire/lerobot_policy_jepa_gramreg/main/docs/assets/lerobot_robowild_benchmarks.png)

![LeRobot RoboWild Rollout Comparison](https://raw.githubusercontent.com/TPFLegionaire/lerobot_policy_jepa_gramreg/main/docs/assets/lerobot_robowild_rollout_comparison.gif)

## 5-seed RTX 3090 benchmark results

All evaluations run across 5 seeds (`11, 23, 37, 53, 71`) on an NVIDIA GeForce RTX 3090 (`ddof=0` across `n=5` seeds).

### 1. `v0.2.0` Subspace Flow-Matching vs official `LeRobot` `ACTPolicy`, official `DiffusionPolicy`, and 3D `MuJoCo 4.2.0` 6-DoF arm across 5 seeds: `11, 23, 37, 53, 71`

**Benchmark 1A (`RoboWild` 4-shift manipulation vs official `ACTPolicy`, official `DiffusionPolicy`, and `v0.1.0` Deterministic L1):**
Official `ACTPolicy` (`ResNet18` with `GroupNorm`, `pre_norm=True`, `use_vae=False` to avoid uncalibrated `FrozenBatchNorm2d` drift and `2x2` spatial collapse at `64x64`) and official `DiffusionPolicy` (`DDIM` `10`-step inference) train on identical `N = 640` Clean Lab demonstration chunks with fresh per-batch background phases, while `JEPAGramRegPolicy` `v0.1.0` and `v0.2.0` additionally ingest `N = 3,072` unlabeled Clean Lab random-play transitions (`is_play=True`, `use_contact_switch_mpc=False` across all four policies):

| Policy (`n=5` seeds: `11, 23, 37, 53, 71`) | Discovered rank | Clean Lab success | Lighting + clutter success | Full RoboWild success | Terminal puck error | Latent nuisance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Official `LeRobot` `ACTPolicy` | N/A | `3.33% +/- 2.83%` | `2.92% +/- 3.63%` | `2.08% +/- 3.23%` | `0.38` | `2.34%` |
| Official `LeRobot` `DiffusionPolicy` | N/A | `3.75% +/- 1.56%` | `3.33% +/- 2.83%` | `1.67% +/- 1.56%` | `0.39` | `2.18%` |
| `JEPAGramRegPolicy v0.1.0` (`deterministic` L1) | `2+2=4` | **`33.33% +/- 16.08%`** | `32.08% +/- 18.75%` | `30.00% +/- 13.79%` | `0.24` | `2.06%` |
| **`JEPAGramRegPolicy v0.2.0` (`flow_matching`, `auto`)** | **`2+2=4` on `5/5` seeds** | `31.25% +/- 6.59%` | **`39.58% +/- 3.49%`** | **`40.42% +/- 7.64%`** | **`0.22`** | **`1.76%`** |

`JEPAGramRegPolicy v0.2.0` lifts zero-shot Full `RoboWild` docking success by **`+10.42` percentage points over `v0.1.0`** (`40.42%` vs `30.00%`), cuts cross-seed standard deviation nearly in half (`7.64%` vs `13.79%`, lifting Seed 53 **`4.0x`** from `8.33%` to `33.33%`), outperforms official `ACTPolicy` (`2.08%`) and `DiffusionPolicy` (`1.67%`) by **`19x` to `24x`** under few-shot (`N = 640`) visual clutter, and verifies **`0.00e+00`** max absolute action difference across `save_pretrained` / `from_pretrained` `safetensors` reload.

**Benchmark 1B (Real 3D `MuJoCo 4.2.0` 6-DoF articulated robot arm tabletop block-push under 3D spotlight flip, specular glare flip, moving 3D clutter, and 3D camera mount jitter):**

| Policy (`3D MuJoCo 4.2.0` 6-DoF arm, `n=5` seeds) | Discovered rank | 3D Clean Lab success | 3D Full RoboWild success | 3D Full RoboWild block error | Shift nuisance |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Official `LeRobot` `ACTPolicy` | N/A | `1.67% +/- 3.33%` | `3.33% +/- 4.08%` | `11.18 cm` | **`15.16%`** |
| Official `LeRobot` `DiffusionPolicy` | N/A | `1.67% +/- 2.04%` | `1.67% +/- 3.33%` | `13.11 cm` | `20.52%` |
| `LeWM-AvgPool + SIGReg` | N/A | **`6.67% +/- 3.33%`** | `5.84% +/- 3.33%` | **`7.83 cm`** | `100.00%` |
| **`JEPAGramRegPolicy v0.2.0` (`flow_matching`, `auto`)** | `[3, 4, 4, 5, 5]` | `0.83% +/- 1.67%` | **`10.00% +/- 6.24%`** | `9.52 cm` | `51.62%` |

*Transparent 6-DoF 3D MuJoCo multi-joint contact note:* On the 6-joint 3D articulated arm (`N = 640` single-step chunks, `64x64` OpenGL camera with damped least-squares Jacobian IK and cylinder-cylinder friction), `JEPAGramRegPolicy v0.2.0` ranks **`#1` in zero-shot Full `RoboWild` docking completion (`10.00% +/- 6.24%`**, up to `16.67%` on seeds 53 and 71, vs `5.84%` `LeWM`, `3.33%` `ACTPolicy`, and `1.67%` `DiffusionPolicy`), while absolute completion across all four methods remains low (`0.83%-10.00%`) due to `64x64` 3D arm-link self-occlusion, passive clutter rank spillover (`2+3=5` on 2 of 5 seeds), and mild single-frame white-balance jitter applied only to `t` on demo rows (`is_play=False`). Scaling 3D 6-DoF non-prehensile contact manipulation to higher camera resolution (`>= 128x128` or wrist + top dual-camera `LeRobot` views) and multi-step trajectory demonstrations is an active next target.

### 2. Earlier `v0.1.0` `RoboWild` world-model regularizer ablation across 5 seeds: `11, 23, 37, 53, 71`

Trained on `N = 560` few-shot Clean Lab demonstration chunks and `N = 3,072` reward-free undirected random-play transitions (mixed batches of `512` play rows tagged with `is_play=True` and masked from action-chunk L1 loss via `pad.time.action=True`, plus `128` demonstration rows). All three spotlight policies share an identical frozen 3-layer `32x32` `Conv2d` + `SpatialSoftmax` stem pretrained on single-frame opponent-color and luminance-contrast salience, while `LeWM` warm-starts from the same `Conv2d` weights and trains `avg_enc` end-to-end. All four policies use `use_contact_switch_mpc=False` (pure reactive action-chunk execution at identical inference cost) and are evaluated zero-shot across 48 closed-loop 54-step episodes per regime under simultaneous illumination shift, out-of-distribution moving clutter, 180-degree inverted overhead-lamp flare, and camera mount jitter:

| Policy | Discovered rank | Clean Lab success | Lighting + clutter success | Full RoboWild success | Terminal puck error | Latent nuisance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `LeWM` with `AvgPool + SIGReg` | N/A | `0.0%` | `0.0%` | `0.0% +/- 0.0%` | `0.286` | `100.0%` |
| `SWM` with `Spotlight + VCReg` | N/A | `27.5%` | `17.5%` | `22.1% +/- 7.6%` | `0.319` | `68.8%` |
| `SMWM` with `Spotlight + Pure IDM` | N/A | `26.3%` | `21.3%` | `24.6% +/- 10.3%` | `0.322` | `41.2%` |
| `JEPAGramRegPolicy` plugin | **`2+2=4` on `5/5` seeds** | **`35.8%`** | **`37.1%`** | **`32.1% +/- 16.0%`** | **`0.234`** | **`0.9%`** |

`JEPAGramRegPolicy` ranks first across every metric, retaining `89.7%` of its Clean Lab completion rate under all four simultaneous `RoboWild` domain shifts (per-seed Full `RoboWild` completion: `[37.5%, 41.7%, 31.2%, 2.1%, 47.9%]`) while cutting latent domain-shift nuisance by `46x` to `111x`.

### 3. Upstream `stable-pretraining` and `stable-worldmodel` suite across 5 seeds: `11, 23, 37, 53, 71`

![Upstream RocketLanding and DINOv2 PushT Benchmarks](https://raw.githubusercontent.com/TPFLegionaire/lerobot_policy_jepa_gramreg/main/docs/assets/swm_rocket_and_contact_switch_benchmarks.png)

**Planar 6D-state (3-DoF) surrogate `RocketLanding` closed-loop descent (`lr = 3.2e-2`, `0.35 * l_pred` across all 5 methods):**

| World-model loss | OOD sky safe touchdown | Sunset + flipped glare touchdown | Fatal crash rate | Unstable pitch `R^2` | Position and velocity `R^2` | OOD sky nuisance | Sunset nuisance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LeWM` `SlicedEppsPulley` (`SIGReg`) | `0.0% +/- 0.0%` | `0.0% +/- 0.0%` | `99.8%` | `0.292` | `0.265` | `68.4%` | `84.3%` |
| `SWM` `VCRegLoss` | `0.2% +/- 0.4%` | `0.0% +/- 0.0%` | `100.0%` | `0.000` | `0.068` | `67.7%` | `95.6%` |
| `SMWM` pure 1-step IDM | **`99.2% +/- 1.6%`** | **`55.0% +/- 45.4%`** | **`13.2%`** | `0.733` | `0.059` | `14.8%` | `47.5%` |
| `ControllabilityGramRegLoss` (`stable-pretraining` PR) | `94.0% +/- 7.3%` | `4.8% +/- 9.1%` | `62.0%` | **`0.797`** | **`0.715`** | **`1.7%`** | `13.4%` |
| `ContactTransitiveGramReg` (`CTC-JEPA`) | `66.4% +/- 42.4%` | `40.0% +/- 49.0%` | `44.2%` | `0.203` | `0.617` | `3.6%` | **`5.2%`** |

Key regime takeaway for choosing `gramreg_mode`:
- Equal-variance regularizers (`SIGReg`, `VCReg`) fail (`0.0%` to `0.2%` touchdown) because `72:1` sky and plume clutter monopolizes the `16 -> 8` linear bottleneck.
- Pure 1-step `SMWM` recovers fast 1-step angular and vertical rates (`99.2%` OOD-sky touchdown), yet collapses multi-step integrated position and altitude (`Position and velocity R^2 = 0.059` vs **`0.715`** for `ControllabilityGramRegLoss`).
- For contact-free unstable flight (`spt_inferred_ranks = [6, 6, 7, 6, 6]`), use `gramreg_mode="balanced"` / `ControllabilityGramRegLoss` (`94.0%` OOD-sky touchdown, `#1` pitch `R^2 = 0.797`, `#1` position/velocity `R^2 = 0.715`, `#1` OOD-sky nuisance `1.7%`). On contact-free flight, `ContactTransitiveGramReg` (`ctc_inferred_world_ranks = [6, 5, 6, 5, 6]`) achieves the lowest sunset glare nuisance (`5.2%`) with bimodal seed variance (`[0%, 0%, 100%, 0%, 100%]`) because there are no physical collisions in free flight.

**`DINOv2-S/14` random-play 360-degree `PushT` under 180-degree flipped room lamp (`lr = 5.0e-3`, `0.40 * l_pred` across all 5 methods):**

| Method | Closed-loop goal IoU | Terminal block error | Resting T-block `R^2` | Shifted-room nuisance |
| :--- | :---: | :---: | :---: | :---: |
| `LeWM` (`SIGReg`) | `19.9% +/- 3.0%` | `24.42 px` | `0.000` | `94.6%` |
| `SWM` (`VCReg`) | `22.3% +/- 1.9%` | `20.48 px` | `0.000` | `90.2%` |
| `SMWM` (Pure IDM) | `21.6% +/- 4.1%` | `21.39 px` | `0.137` | `79.4%` |
| `CTC-JEPA` (`v1.1` reactive) | **`31.6% +/- 3.2%`** | **`15.90 px`** | **`0.767`** | **`42.4%`** |
| `CTC-JEPA` (`Contact-Switch MPC`) | `24.7% +/- 4.1%` | `19.82 px` | `0.767` | `42.4%` |

Note: `CTC-JEPA (v1.1 reactive)` and `CTC-JEPA (Contact-Switch MPC)` evaluate on the same cached `ContactTransitiveGramReg` representation per seed, tying at `0.767` resting T-block `R^2` and `42.4%` shifted-room nuisance while ranking first and second in closed-loop 360-degree goal IoU.

## Installation

```bash
pip install jepa-gramreg lerobot_policy_jepa_gramreg
```

For local editable development alongside `lerobot` and `jepa-gramreg`:

```bash
pip install -e ./jepa-gramreg
pip install -e ./lerobot_policy_jepa_gramreg
```

Note on reproducing the benchmark scripts: `benchmarks/lerobot_v02_act_diffusion_mujoco_benchmarks.py`, `benchmarks/lerobot_robowild_benchmarks.py`, and `benchmarks/swm_rocket_and_contact_switch_benchmarks.py` expect a sibling workspace checkout containing `jepa-gramreg`, `upstream/stable-pretraining` (Branch 1B), and `upstream/lerobot` (plus `diffusers` and `mujoco` for `DiffusionPolicy` and 3D `MuJoCo`). The core `lerobot_policy_jepa_gramreg` package itself only requires `torch`, `jepa-gramreg>=1.2.0`, and `lerobot>=0.7.0`.

## Command-line usage with LeRobot

Train on any `LeRobotDataset` such as `lerobot/pusht_image`, `lerobot/aloha_sim_insertion_human_image`, or `RoboWild` benchmarks. Note that standard `LeRobot` `pad.time.action` / `action_is_pad` masks mark end-of-episode tail padding frames and are automatically excluded from `GramReg` transitions; when mixing unlabeled exploratory play episodes with expert demonstrations, pass a boolean `batch["is_play"]` mask to route exploratory rows to `GramReg`:

```bash
lerobot-train \
  --dataset.repo_id=lerobot/pusht_image \
  --policy.type=jepa_gramreg \
  --policy.gramreg_mode=auto \
  --policy.chunk_head_type=flow_matching \
  --policy.vision_backbone=dinov2_vits14 \
  --policy.chunk_size=8 \
  --policy.n_action_steps=4 \
  --policy.subspace_lock_steps=400
```

Evaluate in simulation:

```bash
lerobot-eval \
  --policy.path=outputs/train/jepa_gramreg_pusht/checkpoints/last/pretrained_model \
  --env.type=pusht
```

## Python usage

```python
import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.factory import get_policy_class, make_policy_config
from lerobot.utils.import_utils import register_third_party_plugins

register_third_party_plugins()

cfg = make_policy_config(
    "jepa_gramreg",
    input_features={
        "observation.images.top": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 96, 96)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(2,)),
    },
    output_features={
        "action": PolicyFeature(type=FeatureType.ACTION, shape=(2,)),
    },
    chunk_size=8,
    n_action_steps=4,
    gramreg_mode="auto",
    chunk_head_type="flow_matching",
    subspace_lock_steps=300,
)

PolicyCls = get_policy_class("jepa_gramreg")
policy = PolicyCls(cfg)

obs = {
    "observation.images.top": torch.rand(1, 3, 96, 96),
    "observation.state": torch.randn(1, 2),
}
action = policy.select_action(obs)  # [1, 2]
```

## References and citations

- Manuel Boissiere, 2026. *Kalman Minimal-Realization and Contact-Transitive World Models for Visual Control under Distractors*. Zenodo DOI: `10.5281/zenodo.25464878`.
- Manuel Boissiere, 2026. *Balanced-GramReg: Controllability-Gramian Spectral Regularization for Action-Conditioned JEPA World Models*. Zenodo DOI: `10.5281/zenodo.25316851`.
- Remi Cadene et al., 2024 to 2026. *LeRobot: State-of-the-art Machine Learning for Real-World Robotics in PyTorch*. `https://github.com/huggingface/lerobot`.
- Randall Balestriero and Yann LeCun, 2025 to 2026. *LeJEPA*, *stable-pretraining*, and *stable-worldmodel*. `https://github.com/galilai-group/stable-pretraining`.

## License

MIT License.
