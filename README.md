# lerobot_policy_jepa_gramreg

Third-party Hugging Face `LeRobot` `v0.7+` policy plugin implementing Contact-Transitive and Controllability-Gramian JEPA world-model control: `CTC-JEPA`, `KalmanMinimalGramReg`, and `Balanced-GramReg`.

Once installed in your Python environment, `LeRobot` discovers `jepa_gramreg` automatically through `register_third_party_plugins()`. You can train and evaluate it with `lerobot-train` and `lerobot-eval` without modifying `LeRobot` source code.

## Plain-English overview

Standard visual world models force every latent feature dimension to carry equal variance. When a robot camera sees moving backgrounds, shifting room lights, or a specular reflection of the robot's own arm, equal-variance objectives such as `SIGReg` and `VCReg` spend most of their capacity encoding background clutter and lock onto the bright reflection instead of the arm. When the room lamp moves to the opposite wall, those policies lose track of the robot and object.

`lerobot_policy_jepa_gramreg` prevents both failure modes:

1. **Spatially local `SpatialSoftmax` spotlight encoding.** Extracts localized `32x32` keypoint coordinates without global-image `GroupNorm` cross-talk or `LayerNorm` radial scale erasure on low-dimensional target state vectors.
2. **Contact-Transitive Controllability-Gramian shaping.** Separates the latent space into directly motor-actuated robot coordinates `U_ctrl`, passive objects moved during physical collisions `U_ctc`, and uncontrollable background clutter `ker W_H`, while pruning holonomic ego-reflections under Lean 4.36.0 Theorem 13. Straight-through projector gradient isolation and `subspace_lock_steps` hold the converged coordinate frame stationary during late-stage policy decay.
3. **Contact-Switch action-chunk control.** Masks nuisance ego pose in goal snapshots, projects visual embeddings onto `U_world = U_ctrl + U_ctc`, and predicts multi-step flank-and-push action chunks with optional online Cross-Entropy Method refinement.

![LeRobot RoboWild 5-Seed Benchmark](docs/assets/lerobot_robowild_benchmarks.png)

![LeRobot RoboWild Rollout Comparison](docs/assets/lerobot_robowild_rollout_comparison.gif)

## 5-seed RTX 3090 benchmark results

### 1. Hugging Face LeRobot `RoboWild` perturbation suite across 5 seeds: `11, 23, 37, 53, 71`

Trained on `N = 560` few-shot Clean Lab demonstration chunks and `N = 3,072` reward-free undirected random-play frames, then evaluated zero-shot across 48 closed-loop episodes per regime under simultaneous illumination shift, out-of-distribution moving clutter, 180-degree inverted overhead-lamp reflection, and camera mount jitter:

| Policy | Discovered rank | Clean Lab success | Lighting + clutter success | Full RoboWild success | Latent nuisance |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `LeWM` with `AvgPool + SIGReg` | N/A | `0.0%` | `0.0%` | `0.0% +/- 0.0%` | `100.0%` |
| `SWM` with `Spotlight + VCReg` | N/A | `32.1%` | `22.5%` | `21.3% +/- 9.9%` | `55.5%` |
| `SMWM` with `Spotlight + Pure IDM` | N/A | `31.7%` | `24.2%` | `23.8% +/- 10.1%` | `45.8%` |
| **`JEPAGramRegPolicy` plugin** | **`2+2=4` on `5/5` seeds** | `30.4%` | **`32.5%`** | **`28.8% +/- 11.7%`** | **`1.0%`** |

`JEPAGramRegPolicy` retains `94.7%` of its Clean Lab completion rate under all four simultaneous `RoboWild` domain shifts while cutting latent domain-shift nuisance by `46x` to `100x`.

### 2. Upstream `stable-pretraining` and `stable-worldmodel` suite across 5 seeds: `11, 23, 37, 53, 71`

![Upstream RocketLanding and DINOv2 PushT Benchmarks](docs/assets/swm_rocket_and_contact_switch_benchmarks.png)

**Unstable 6-DoF `RocketLanding` closed-loop LQR touchdown:**

| World-model loss | OOD sky safe touchdown | Sunset + flipped glare touchdown | Fatal crash rate | Unstable pitch `R^2` | Sunset nuisance |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `LeWM` `SlicedEppsPulley` (`SIGReg`) | `4.0% +/- 8.0%` | `0.0% +/- 0.0%` | `100.0%` | `0.021` | `100.0%` |
| `SWM` `VCRegLoss` | `2.4% +/- 4.3%` | `0.0% +/- 0.0%` | `100.0%` | `0.000` | `100.0%` |
| `SMWM` pure 1-step IDM | `18.4% +/- 31.4%` | `0.0% +/- 0.0%` | `95.4%` | `0.000` | `100.0%` |
| **`ControllabilityGramRegLoss` (`stable-pretraining` PR)** | **`98.4% +/- 3.2%`** | `20.0% +/- 40.0%` | `53.2%` | **`0.686`** | `19.2%` |
| **`ContactTransitiveGramReg` (`CTC-JEPA`)** | `93.2% +/- 12.1%` | **`65.2% +/- 32.4%`** | **`20.6%`** | `0.408` | **`4.6%`** |

**`DINOv2-S/14` random-play 360-degree `PushT` under 180-degree flipped room lamp:**

| Method | Closed-loop goal IoU | Terminal block error | Resting T-block `R^2` | Shifted-room nuisance |
| :--- | :---: | :---: | :---: | :---: |
| `LeWM` (`SIGReg`) | `22.1% +/- 2.3%` | `21.03 px` | `0.044` | `93.4%` |
| `SWM` (`VCReg`) | `17.7% +/- 3.3%` | `24.59 px` | `0.000` | `92.0%` |
| `SMWM` (Pure IDM) | `22.5% +/- 4.6%` | `21.23 px` | `0.175` | `70.1%` |
| **`CTC-JEPA` (`v1.1` reactive)** | **`28.0% +/- 4.4%`** | **`17.72 px`** | **`0.767`** | **`42.4%`** |
| **`CTC-JEPA` (`Contact-Switch MPC`)** | **`26.3% +/- 4.0%`** | **`18.60 px`** | **`0.767`** | **`42.4%`** |

## Installation

```bash
pip install jepa-gramreg lerobot_policy_jepa_gramreg
```

For local editable development alongside `lerobot` and `jepa-gramreg`:

```bash
pip install -e ./jepa-gramreg
pip install -e ./lerobot_policy_jepa_gramreg
```

## Command-line usage with LeRobot

Train on any `LeRobotDataset` such as `lerobot/pusht_image`, `lerobot/aloha_sim_insertion_human_image`, or `RoboWild` benchmarks:

```bash
lerobot-train \
  --dataset.repo_id=lerobot/pusht_image \
  --policy.type=jepa_gramreg \
  --policy.gramreg_mode=contact_transitive \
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
    gramreg_mode="contact_transitive",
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
