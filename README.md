# lerobot_policy_jepa_gramreg

Third-party Hugging Face `LeRobot` `v0.7+` policy plugin (`v0.4.0`) implementing Contact-Transitive and Controllability-Gramian JEPA world-model control (`CTC-JEPA`, `KalmanMinimalGramReg`, `Balanced-GramReg`, and unified zero-contact `gramreg_mode="auto"`), complementary 3D stereo observability and directional anisotropic multi-camera occlusion belief filtering in `U_world` (`stereo_complementary_dims`, `belief_anisotropic_precision=True`, `LocalRetinaContrastNorm`, `KalmanWorldBeliefFilter`, Lean 4.36.0 Theorems 15 and 16), `U_world`-conditioned Flow-Matching action-chunk generation (`chunk_head_type="flow_matching"`), and optional `H-JEPA` multi-horizon subgoal steering (`attach_hierarchical_planner`).

Once installed in your Python environment, `LeRobot` discovers `jepa_gramreg` automatically through `register_third_party_plugins()`. You can train and evaluate it with `lerobot-train` and `lerobot-eval` without modifying `LeRobot` source code.

## Plain-English overview

Standard visual world models force every latent feature dimension to carry equal variance. When a robot camera sees moving backgrounds, shifting room lights, or a specular reflection of the robot's own arm, equal-variance objectives such as `SIGReg` and `VCReg` spend most of their capacity encoding background clutter and lock onto bright reflections instead of physical state. When the room lamp moves to the opposite wall, those policies lose track of the robot and object.

`lerobot_policy_jepa_gramreg` prevents both failure modes:

1. **Spatially local `SpatialSoftmax` spotlight encoding.** Extracts localized `32x32` keypoint coordinates without global-image `GroupNorm` cross-talk or `LayerNorm` radial scale erasure on low-dimensional target state vectors. When `vision_backbone="dinov2_vits14"` is selected, `JEPAGramRegConfig` automatically switches `VISUAL` input normalization to `IDENTITY` so `DINOv2ControlAdapter` receives `[0, 1]` RGB images and applies ImageNet standardization once.
2. **Unified `gramreg_mode="auto"` Contact-Transitive and zero-contact Controllability-Gramian shaping.** Separates the latent space into directly motor-actuated robot coordinates `U_ctrl`, passive objects moved during physical collisions `U_ctc`, and uncontrollable background clutter `ker W_H`, while pruning holonomic ego-reflections under Lean 4.36.0 Theorem 13 and dropping passive rank to `0` automatically on contact-free flight (`min_contact_event_fraction=0.015`). Straight-through projector gradient isolation and `safetensors`-persisted `subspace_lock_steps` hold the converged coordinate frame stationary across late-stage policy decay, checkpoint resume, and transparent `v0.1.0` deterministic checkpoint migration.
3. **`U_world`-conditioned Flow-Matching action chunks and `H-JEPA` detour subgoals (`v0.2.0`).** Replaces symmetric left/right L1 flank averaging with `_SubspaceFlowActionChunkHead` (`chunk_head_type="flow_matching"`), integrating persisted antipodal Heun ODE branches conditioned strictly on `z @ P_world` and selecting the stationary fixed-point velocity mode (`0.00e+00` `from_pretrained` reload delta), with homotopy-local elite averaging and optional `attach_hierarchical_planner` (`jepa-gramreg v1.2.0`, Lean Theorem 14) for non-convex barrier detours.
4. **Multi-camera occlusion belief filtering and object permanence (`v0.3.0`, Lean Theorem 15).** Standard multi-camera policies concatenate unweighted camera features `[feat_up, feat_side]`. When an overhead webcam blacks out, drops frames, or gets occluded by the robot's forearm, half the concatenated vector jumps out-of-distribution and corrupts predicted actions; additionally, feeding `[h_up, h_side]` directly into variance-equalizing regularizers whitens small `2%` inter-camera shading differences up to unit variance. Setting `use_belief_filter=True` equips each camera with a dedicated `SpatialSoftmax` stem, anchors `GramReg` on the primary canonical view (`U_world`), filters auxiliary views through 2D-keypoint group Contact-Transitive unmixing (`aux_cam_proj`) and projective homography alignment (`cam_heads`), sets dead or blacked-out camera gates to exact `0.0` (`compute_spatial_softmax_precision`), and fuses active views with the causal 1-step `U_world` dynamics prior via `KalmanWorldBeliefFilter` so the robot coasts smoothly across single-camera and brief dual-camera blackouts.
5. **Complementary 3D stereo observability, directional `[C, D]` anisotropic precision, and `7x7` retina contrast normalization (`v0.4.0`, Lean Theorem 16).** Slaving auxiliary cameras strictly to predict Camera 0's 2D subspace (`v0.3.0`) discards vertical elevation and pitch foreshortened along Camera 0's optical axis. In `v0.4.0`, `LocalRetinaContrastNorm` (`local_contrast_norm=True`) cancels smooth `7x7` room illumination gradients before keypoint pooling, `infer_complementary_stereo_subspace` (`stereo_complementary_dims > 0`) augments Camera 0's subspace with orthogonal vertical control ($W_H$) and ego-holonomy-cleaned pre-contact target elevation ($O_H$) modes $U_{1 \setminus 0}$ from auxiliary cameras (with optional symmetric Camera-0 glare pruning `primary_clean_keypoint_filter=True`), and `KalmanWorldBeliefFilter(anisotropic_precision=True)` weights each camera directionally per latent axis so foreshortened views apply zero shrinkage bias on complementary 3D stereo coordinates.

![Real Physical LeRobot SO-101 6-DoF Complementary 3D Stereo Benchmark (v0.4.0)](https://raw.githubusercontent.com/TPFLegionaire/lerobot_policy_jepa_gramreg/main/docs/assets/lerobot_v04_real_so101_stereo.png)

![Real Physical SO-101 Complementary 3D Stereo Overhead Blackout Tracking (v0.4.0)](https://raw.githubusercontent.com/TPFLegionaire/lerobot_policy_jepa_gramreg/main/docs/assets/so101_v04_stereo_occlusion_tracking.gif)

![3D MuJoCo 4.2.0 6-DoF Complementary Stereo Spatial Manipulation Benchmark (v0.4.0)](https://raw.githubusercontent.com/TPFLegionaire/lerobot_policy_jepa_gramreg/main/docs/assets/lerobot_v04_mujoco_3d_stereo.png)

![3D MuJoCo 4.2.0 Complementary Stereo Overhead Blackout Rollout Comparison (v0.4.0)](https://raw.githubusercontent.com/TPFLegionaire/lerobot_policy_jepa_gramreg/main/docs/assets/mujoco_v04_3d_stereo_blackout_comparison.gif)

![Real Physical LeRobot SO-101 6-DoF Dual-Webcam Hardware Benchmark](https://raw.githubusercontent.com/TPFLegionaire/lerobot_policy_jepa_gramreg/main/docs/assets/lerobot_v03_real_so101_hardware.png)

![Real Physical SO-101 Dual-Webcam Spotlight and Overhead Blackout Tracking](https://raw.githubusercontent.com/TPFLegionaire/lerobot_policy_jepa_gramreg/main/docs/assets/so101_real_hardware_spotlight_occlusion.gif)

![3D MuJoCo 4.2.0 6-DoF Dual-Camera Occlusion and Object-Permanence Benchmark](https://raw.githubusercontent.com/TPFLegionaire/lerobot_policy_jepa_gramreg/main/docs/assets/lerobot_v03_mujoco_dualcam_occlusion.png)

![3D MuJoCo 4.2.0 Dual-Camera Overhead Blackout Rollout Comparison](https://raw.githubusercontent.com/TPFLegionaire/lerobot_policy_jepa_gramreg/main/docs/assets/mujoco_dualcam_occlusion_comparison.gif)

![LeRobot v0.2.0 Subspace Flow vs Official ACTPolicy and DiffusionPolicy](https://raw.githubusercontent.com/TPFLegionaire/lerobot_policy_jepa_gramreg/main/docs/assets/lerobot_v02_act_diffusion_mujoco_benchmarks.png)

![3D MuJoCo 4.2.0 6-DoF Articulated Robot Arm Comparison](https://raw.githubusercontent.com/TPFLegionaire/lerobot_policy_jepa_gramreg/main/docs/assets/mujoco_6dof_arm_robowild_comparison.gif)

![LeRobot RoboWild 5-Seed Benchmark](https://raw.githubusercontent.com/TPFLegionaire/lerobot_policy_jepa_gramreg/main/docs/assets/lerobot_robowild_benchmarks.png)

![LeRobot RoboWild Rollout Comparison](https://raw.githubusercontent.com/TPFLegionaire/lerobot_policy_jepa_gramreg/main/docs/assets/lerobot_robowild_rollout_comparison.gif)

## 5-seed RTX 3090 benchmark results

All evaluations run across 5 seeds (`11, 23, 37, 53, 71`) on an NVIDIA GeForce RTX 3090 (`ddof=0` across `n=5` seeds).

### 0. `v0.4.0` complementary 3D stereo on real physical `SO-101` 6-DoF dual-webcam hardware (`lerobot/svla_so101_pickplace`) and 3D `MuJoCo 4.2.0` 6-DoF spatial reach across 5 seeds: `11, 23, 37, 53, 71`

**Benchmark 0A (Real physical `LeRobot` `SO-101` 6-DoF dual-webcam hardware dataset `lerobot/svla_so101_pickplace`, Theorem 16):**
Evaluates pure dual-webcam visuomotor control (`40` train / `10` episode-disjoint held-out real episodes per seed across `11,939` AV1 frames, `latent_dim=20` on `v0.4.0` matching `v0.3.0`'s `14` primary dims + `6` complementary stereo slots, verified pretrained checkpoint `ManuelBoissiere/lerobot-jepa-gramreg-so101-v04` with `0.00e+00` `safetensors` reload delta):

| Real `SO-101` hardware (`n=5` seeds: `11, 23, 37, 53, 71`) | Discovered rank | Clean dual-cam (`<8 deg` / MAE) | Room light + glare shift (`<8 deg` / MAE) | Overhead blackout (`<8 deg` / MAE) | Side blackout (`<8 deg` / MAE) | Dual blackout (`<8 deg` / MAE) | Blackout nuisance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Official `LeRobot` `ACTPolicy` | N/A | **`88.07% +/- 3.33%`** (`4.41d`) | `25.14% +/- 7.66%` (`17.15d`) | `19.41% +/- 8.59%` (`16.08d`) | `11.15% +/- 4.64%` (`22.42d`) | `15.52% +/- 4.70%` (`20.48d`) | `100.00% +/- 0.00%` |
| Official `LeRobot` `DiffusionPolicy` | N/A | `46.47% +/- 4.41%` (`9.44d`) | `35.81% +/- 4.80%` (`10.91d`) | `13.78% +/- 6.39%` (`18.32d`) | `21.28% +/- 7.30%` (`16.66d`) | `24.15% +/- 3.82%` (`16.25d`) | `94.02% +/- 7.41%` |
| `JEPAGramRegPolicy v0.2.0` (`Concat`) | `6+8=14` | `75.75% +/- 3.55%` (`6.50d`) | `16.91% +/- 8.64%` (`25.70d`) | `15.55% +/- 2.52%` (`25.75d`) | `21.91% +/- 4.92%` (`24.82d`) | `15.21% +/- 7.39%` (`25.60d`) | `100.00% +/- 0.00%` |
| `JEPAGramRegPolicy v0.3.0` (`Cam0 Belief`) | `[6+6..6+8]` | `68.08% +/- 3.31%` (`8.17d`) | `29.79% +/- 3.16%` (`20.41d`) | `39.13% +/- 5.82%` (`18.95d`) | `21.94% +/- 2.93%` (`23.47d`) | `27.23% +/- 4.06%` (`21.78d`) | `58.32% +/- 30.14%` |
| **`JEPAGramRegPolicy v0.4.0` (`3D Stereo`)** | **`(6up+1..4side)+8ctc`** | `77.03% +/- 3.72%` (`6.40d`) | **`69.93% +/- 3.95%`** (`8.19d`) | **`56.48% +/- 3.52%`** (`12.50d`) | **`57.40% +/- 6.06%`** (`10.54d`) | **`65.06% +/- 2.93%`** (`9.24d`) | **`20.09% +/- 10.23%`** |

`JEPAGramRegPolicy v0.4.0` eliminates `v0.3.0`'s clean-camera foreshortening loss (`+8.95` percentage points on Clean dual-webcam, `77.03%` vs `68.08%`), wins **`#1` in `< 8.0 deg` joint precision on all `5/5` seeds** across Room Lighting/Glare/Clutter Shift (`69.93%` vs `35.81%` `DiffusionPolicy`; non-blackout room-shift nuisance `15.24% +/- 9.14%` vs `DiffusionPolicy` `14.97% +/- 3.04%`, `v0.3.0` `83.24%`, `ACT`/`v0.2.0` `100.00%`), Overhead Webcam Blackout (`56.48%`, `#1` 5-seed mean MAE `12.50 deg`, strict lowest MAE on `4/5` seeds with Seed 11 `ACT` at `12.94 deg` vs `13.07 deg`), Side Webcam Blackout (`57.40%`, `10.54 deg` vs `21.94%` `v0.3.0`), and Simultaneous Dual-Webcam Blackout (`65.06%`, `9.24 deg` vs `27.23%` `v0.3.0`), and achieves **`#1` lowest 5-seed mean blackout latent nuisance** (`20.09% +/- 10.23%`, strict lowest on `4/5` seeds with Seed 37 `v0.3.0` at `33.24%` vs `35.09%`, vs `58.32%-100.00%` baselines). Methodological note: `v0.4.0` pairs `LocalRetinaContrastNorm` with unsupervised training-split stem warm-start white-balance `[0.62, 1.38]`, radial vignette, Gaussian glare dome, and upper-backdrop jitter plus `belief_include_velocity=True` (`belief_camera_dropout_prob=0.30` vs `False` and `0.35` on `v0.3.0`), while the downstream policy training loop (`wb_tr` in `[0.85, 1.15]`) is shared across all `JEPAGramRegPolicy` variants.

**Benchmark 0B (Closed-loop 3D `MuJoCo 4.2.0` 6-DoF complementary stereo spatial reach, `Top XY` + `Side YZ`, `< 4.0 cm` 3D spherical docking):**
Trained strictly on `96` Clean Lab 16-step 3D demonstrations (`1,536` transitions shared identically across all 5 policies, targets stratified across 4 vertical height bands `[3.8, 7.5, 12.5, 16.8] cm`, `primary_clean_keypoint_filter=True` on `v0.4.0` with `LocalRetinaContrastNorm` stem warm-start under `[0.65, 1.35]` white-balance + synthetic Gaussian glare dome jitter vs `[0.80, 1.20]` on non-retina stems), evaluated across `24` closed-loop 3D physics episodes per regime per seed:

| Policy (`3D MuJoCo 4.2.0` 6-DoF stereo, `n=5` seeds) | Discovered rank | Clean 3D stereo (`<4cm` / Err) | Full 3D `RoboWild` (`<4cm` / Err) | Overhead blackout (`<4cm` / Err) | Side blackout (`<4cm` / Err) | Dual blackout (`<4cm` / Err) | Top-blackout nuisance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Official `LeRobot` `ACTPolicy` | N/A | `10.83% +/- 12.25%` (`10.47cm`) | `2.50% +/- 3.33%` (`12.05cm`) | `0.00% +/- 0.00%` (`15.43cm`) | `1.67% +/- 3.33%` (`15.38cm`) | `1.67% +/- 3.33%` (`15.43cm`) | `100.00% +/- 0.00%` |
| Official `LeRobot` `DiffusionPolicy` | N/A | `94.17% +/- 4.25%` (`1.49cm`) | `26.67% +/- 13.59%` (`7.84cm`) | `14.17% +/- 18.18%` (`10.45cm`) | `2.50% +/- 3.33%` (`10.94cm`) | `9.17% +/- 7.17%` (`9.51cm`) | `100.00% +/- 0.00%` |
| `JEPAGramRegPolicy v0.2.0` (`Concat`) | `3+3..4` | **`96.67% +/- 4.86%`** (`1.41cm`) | `12.50% +/- 5.89%` (`7.77cm`) | `0.00% +/- 0.00%` (`16.73cm`) | `1.67% +/- 3.33%` (`13.07cm`) | `5.83% +/- 4.25%` (`10.61cm`) | `100.00% +/- 0.00%` |
| `JEPAGramRegPolicy v0.3.0` (`Cam0 Belief`) | `[3+3..3+6]` | `17.50% +/- 8.50%` (`7.32cm`) | `2.50% +/- 5.00%` (`11.65cm`) | `5.00% +/- 4.86%` (`11.14cm`) | `2.50% +/- 3.33%` (`11.53cm`) | `3.33% +/- 3.12%` (`11.66cm`) | `53.75% +/- 12.66%` |
| **`JEPAGramRegPolicy v0.4.0` (`3D Stereo`)** | **`(3..4top+2side)+2..3ctc`** | `85.00% +/- 30.00%` (`2.45cm`) | **`85.00% +/- 30.00%`** (`2.48cm`) | **`64.17% +/- 26.69%`** (`4.36cm`) | **`70.00% +/- 20.98%`** (`3.45cm`) | **`75.00% +/- 27.51%`** (`3.10cm`) | **`25.52% +/- 11.22%`** |

`JEPAGramRegPolicy v0.4.0` auto-discovers `+2side` vertical stereo modes (`ee_z + tgt_z`) on all `5/5` seeds, lifts Clean 3D docking **`4.86x` over `v0.3.0`** (`85.00%`, hitting `100.00%` on `4/5` seeds `[100.0, 100.0, 25.0, 100.0, 100.0]` with Seed 37's unsupervised salience stem settling at `25.0%`), retains **`85.00%` (`100.00%` on `4/5` seeds) under Full 3D `RoboWild`** (`3.19x` `DiffusionPolicy` `26.67%`), and wins **`#1` on `5/5` seeds** across Overhead Blackout (`64.17%`, `4.36 cm`), Side Blackout (`70.00%` vs `1.67%-2.50%`), Simultaneous Dual-Camera Blackout (`75.00%` vs `1.67%-9.17%`), and Top-Blackout nuisance (`25.52%` vs `53.75%-100.00%`).

### 1. `v0.3.0` real physical `SO-101` 6-DoF robot hardware (`lerobot/svla_so101_pickplace`) and 3D `MuJoCo 4.2.0` dual-camera occlusion across 5 seeds: `11, 23, 37, 53, 71`

**Benchmark 1A (Real physical `LeRobot` `SO-101` 6-DoF dual-webcam hardware dataset `lerobot/svla_so101_pickplace`):**
Evaluates pure dual-webcam visuomotor control (`observation.images.up` + `observation.images.side` predicting 8-step 6-DoF physical motor targets in degrees across `[-99 deg .. +99 deg]`, using a constant 1D task token for `observation.state` so policies cannot bypass vision via proprioceptive `q_t -> q_t` identity copying, and `clip_sample=False` on `DiffusionPolicy` so `MEAN_STD` targets beyond `1.0` SD are never clipped). Each seed splits the 50 real physical hardware episodes (`11,939` AV1 frames) into 40 episode-disjoint training episodes and 10 held-out test episodes with unseen red Lego brick placements:

| Real `SO-101` hardware (`n=5` seeds: `11, 23, 37, 53, 71`) | Discovered rank | Clean real dual-cam (`<8 deg` / MAE) | Real room shift (`<8 deg` / MAE) | Overhead webcam blackout (`<8 deg` / MAE) | Dual-webcam blackout (`<8 deg` / MAE) | Blackout nuisance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Official `LeRobot` `ACTPolicy` | N/A | **`86.64% +/- 2.25%`** (`4.54d`) | `24.50% +/- 3.27%` (`16.65d`) | `18.97% +/- 8.43%` (`16.16d`) | `15.08% +/- 1.68%` (`21.03d`) | `100.00% +/- 0.00%` |
| Official `LeRobot` `DiffusionPolicy` | N/A | `47.87% +/- 4.11%` (`9.26d`) | **`38.46% +/- 5.35%`** (`10.85d`) | `9.02% +/- 5.24%` (`21.42d`) | `23.50% +/- 3.45%` (`16.49d`) | `94.58% +/- 10.84%` |
| `JEPAGramRegPolicy v0.2.0` (`Concat`, `use_belief_filter=False`) | `6+8=14` | `77.39% +/- 3.72%` (`6.32d`) | `8.53% +/- 3.52%` (`27.56d`) | `5.81% +/- 2.70%` (`25.54d`) | `8.41% +/- 4.46%` (`26.31d`) | `100.00% +/- 0.00%` |
| **`JEPAGramRegPolicy v0.3.0` (`Belief`, `use_belief_filter=True`)** | **`[7+7, 6+8 x4]`** | `67.78% +/- 5.01%` (`8.26d`) | `25.95% +/- 6.38%` (`22.25d`) | **`40.10% +/- 6.52%`** (`17.48d`) | **`24.47% +/- 6.33%`** (`23.04d`) | **`52.63% +/- 27.75%`** |

Key real-hardware findings and methodological scope:
- **Overhead webcam hardware blackout (Theorem 15.2):** Unweighted multi-camera concatenation collapses on real `SO-101` video when `observation.images.up` drops to zero (`ACTPolicy` falls `-67.67` percentage points from `86.64%` to `18.97%`; `DiffusionPolicy` falls from `47.87%` to `9.02%`; `v0.2.0 Concat` falls `-71.58` percentage points from `77.39%` to `5.81%`). **`JEPAGramRegPolicy v0.3.0`** gates `tau_up = 0.00` automatically and wins **`#1` on all `5/5` seeds (`40.10% +/- 6.52%`: `[48.16%, 47.29%, 31.89%, 35.25%, 37.91%]`)**, outperforming `v0.2.0 Concat` by **`6.90x`**, `DiffusionPolicy` by **`4.45x`**, and `ACTPolicy` by **`2.11x`** in `< 8.0 deg` joint precision (while `ACTPolicy`'s unimodal regression averages slightly lower mean absolute degree error across large misses: `16.16 deg` vs `17.48 deg` `v0.3.0`, `21.42 deg` `DiffusionPolicy`, and `25.54 deg` `v0.2.0`).
- **Intermittent dual-webcam blackout (Theorem 15.4) and rank discovery:** When both real USB webcams drop out simultaneously for 2 consecutive chunk windows (`8` frames = `0.27s`), `v0.3.0` coasts on its `U_world` dynamics prior to rank **`#1` in sub-`8.0 deg` precision (`24.47% +/- 6.33%`**, up to `29.95%` on Seed 23, vs `23.50%` `DiffusionPolicy`, `15.08%` `ACTPolicy`, and `8.41%` `v0.2.0`), achieves the **`#1` lowest blackout latent nuisance (`52.63% +/- 27.75%`**: `[63.69%, 18.33%, 37.61%, 100.00%, 43.50%]`, with Seed 53 hitting the `100.0%` clamp cap when `6+8=14` fills `latent_dim=14`, vs `94.58%-100.00%` baselines), and automatically discovers `6` controllable motor degrees of freedom on `4/5` seeds (`7` on Seed 11) with zero human hints. On non-blackout room color and glare shifts where both cameras remain open, `DiffusionPolicy`'s 32-keypoint `ResNet18` `SpatialSoftmax` leads (`38.46%` vs `25.95%` `#2` `v0.3.0`, `24.50%` `ACTPolicy`, and `8.53%` `v0.2.0`), while `v0.3.0` beats `DiffusionPolicy` by `+19.91` percentage points on Clean dual-webcam video (`67.78%` vs `47.87%`).
- **Transparent architectural & metric notes:** Both `v0.2.0` and `v0.3.0` warm-start frozen `SpatialSoftmax` stems via 260 steps of unsupervised opponent-color and dark-structure salience strictly on the 40 training episodes (`fg_mask` suppressing `gy < -0.42` upper wall backdrop where the synthetic test `mover` band `ys < -0.48` translates, while full-frame color shift, radial vignette, pose-coupled desk glare, and blackouts span the entire workspace); `v0.2.0`'s single-stem architecture reuses the primary `up`/`top` stem across both views whereas `v0.3.0` loads dedicated per-view stems (`ACTPolicy` and `DiffusionPolicy` train dedicated `ResNet18` backbones end-to-end from scratch). Latent nuisance `%` measures paired Clean vs Overhead-Blackout variance-normalized feature shift (clamped at `100.0%`) on post-projection/post-filter `U_world` beliefs (`v0.2.0`/`v0.3.0`) vs visual encoder outputs (`ACTPolicy`/`DiffusionPolicy`).

**Benchmark 1B (3D `MuJoCo 4.2.0` 6-DoF dual-camera `top` + `side` tabletop manipulation under 180-degree flipped 3D spotlight, inverted glare, moving 3D clutter, overhead blackout, and dual-camera pillar blackout):**
Trained on `72` Lipschitz-smooth 26-step Clean Lab wrap-and-push trajectories (`1,872` frames, expert reference completion `75.28%`) plus `2,048` unlabeled Clean Lab random-play transitions (used by `v0.2.0` and `v0.3.0` for `GramReg`), and evaluated zero-shot across 24 closed-loop 46-step 3D physics episodes per seed across all 4 regimes:

| Policy (`3D MuJoCo 4.2.0` dual-cam 6-DoF, `n=5` seeds) | Discovered rank | Clean dual-cam success | Full 3D RoboWild success | Overhead blackout (`Theorem 15.2`) | Dual-cam pillar blackout (`Theorem 15.4`) | Top-blackout block error | Top-blackout nuisance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Official `LeRobot` `ACTPolicy` | N/A | `3.33% +/- 3.12%` | `12.50% +/- 8.74%` | `11.66% +/- 8.08%` | `12.50% +/- 12.91%` | `7.57 +/- 1.16 cm` | `100.00%` |
| Official `LeRobot` `DiffusionPolicy` | N/A | `5.83% +/- 2.04%` | `2.50% +/- 3.33%` | `5.00% +/- 6.12%` | `3.33% +/- 3.12%` | `15.51 +/- 3.40 cm` | `60.86%` |
| `JEPAGramRegPolicy v0.2.0` (`Concat`, `use_belief_filter=False`) | `2+2=4` | **`40.83% +/- 11.90%`** | `8.33% +/- 7.90%` | `10.00% +/- 6.77%` | **`15.00% +/- 11.96%`** | **`6.62 +/- 0.75 cm`** | `100.00%` |
| **`JEPAGramRegPolicy v0.3.0` (`Belief`, `use_belief_filter=True`)** | **`[2+3 x3, 2+2 x2]`** | `31.67% +/- 9.35%` | **`18.33% +/- 5.65%`** | **`23.33% +/- 8.58%`** | `14.17% +/- 5.00%` | `8.35 +/- 1.34 cm` | **`2.71% +/- 1.25%`** |

`JEPAGramRegPolicy v0.3.0` cuts Overhead-Blackout + Full-RoboWild representation shift **`36.9x` below `v0.2.0` and `ACTPolicy`** (`2.71% +/- 1.25%` vs `100.00%`, and `22.5x` below `DiffusionPolicy` `60.86%`), lifting zero-shot Full 3D `RoboWild` docking **`2.20x` over `v0.2.0`** (`18.33%` vs `8.33%`, `#1` overall) and lifting Overhead Camera Blackout `< 3.6 cm` docking **`2.33x` over `v0.2.0` and `2.00x` over `ACTPolicy`** (`23.33%` vs `10.00%` and `11.66%`, up to `33.33%` on Seed 53, `#1` overall; mean terminal block distance across all 24 episodes including undocked misses is `8.35 cm` on `v0.3.0` vs `6.62 cm` `v0.2.0` and `7.57 cm` `ACTPolicy`), while eliminating `0%`-collapse seeds under Intermittent Dual-Camera Pillar Blackout (`14.17% +/- 5.00%` with `2.39x` tighter cross-seed standard deviation than `v0.2.0`'s `15.00% +/- 11.96%`, and `4.26x` `DiffusionPolicy`'s `3.33%`). Both `vision_backbone="spotlight_conv"` and `vision_backbone="dinov2_vits14"` support multi-camera precision-gated `U_world` belief fusion (`multi_cam_belief=True`).

### 2. `v0.2.0` Subspace Flow-Matching vs official `LeRobot` `ACTPolicy`, official `DiffusionPolicy`, and single-camera 3D `MuJoCo 4.2.0` 6-DoF arm across 5 seeds: `11, 23, 37, 53, 71`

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

### 3. Earlier `v0.1.0` `RoboWild` world-model regularizer ablation across 5 seeds: `11, 23, 37, 53, 71`

Trained on `N = 560` few-shot Clean Lab demonstration chunks and `N = 3,072` reward-free undirected random-play transitions (mixed batches of `512` play rows tagged with `is_play=True` and masked from action-chunk L1 loss via `pad.time.action=True`, plus `128` demonstration rows). All three spotlight policies share an identical frozen 3-layer `32x32` `Conv2d` + `SpatialSoftmax` stem pretrained on single-frame opponent-color and luminance-contrast salience, while `LeWM` warm-starts from the same `Conv2d` weights and trains `avg_enc` end-to-end. All four policies use `use_contact_switch_mpc=False` (pure reactive action-chunk execution at identical inference cost) and are evaluated zero-shot across 48 closed-loop 54-step episodes per regime under simultaneous illumination shift, out-of-distribution moving clutter, 180-degree inverted overhead-lamp flare, and camera mount jitter:

| Policy | Discovered rank | Clean Lab success | Lighting + clutter success | Full RoboWild success | Terminal puck error | Latent nuisance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `LeWM` with `AvgPool + SIGReg` | N/A | `0.0%` | `0.0%` | `0.0% +/- 0.0%` | `0.286` | `100.0%` |
| `SWM` with `Spotlight + VCReg` | N/A | `27.5%` | `17.5%` | `22.1% +/- 7.6%` | `0.319` | `68.8%` |
| `SMWM` with `Spotlight + Pure IDM` | N/A | `26.3%` | `21.3%` | `24.6% +/- 10.3%` | `0.322` | `41.2%` |
| `JEPAGramRegPolicy` plugin | **`2+2=4` on `5/5` seeds** | **`35.8%`** | **`37.1%`** | **`32.1% +/- 16.0%`** | **`0.234`** | **`0.9%`** |

`JEPAGramRegPolicy` ranks first across every metric, retaining `89.7%` of its Clean Lab completion rate under all four simultaneous `RoboWild` domain shifts (per-seed Full `RoboWild` completion: `[37.5%, 41.7%, 31.2%, 2.1%, 47.9%]`) while cutting latent domain-shift nuisance by `46x` to `111x`.

### 4. Upstream `stable-pretraining` and `stable-worldmodel` suite across 5 seeds: `11, 23, 37, 53, 71`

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

Note on reproducing the benchmark scripts: `benchmarks/lerobot_v03_real_so101_hardware_benchmarks.py`, `benchmarks/lerobot_v03_mujoco_dualcam_occlusion_benchmarks.py`, `benchmarks/lerobot_v02_act_diffusion_mujoco_benchmarks.py`, `benchmarks/lerobot_robowild_benchmarks.py`, and `benchmarks/swm_rocket_and_contact_switch_benchmarks.py` expect a sibling workspace checkout containing `jepa-gramreg`, `upstream/stable-pretraining` (Branch 1B), and `upstream/lerobot` (plus `diffusers`, `opencv-python`, and `mujoco` for `DiffusionPolicy`, AV1 hardware video decoding, and 3D `MuJoCo`). The core `lerobot_policy_jepa_gramreg` package itself only requires `torch`, `jepa-gramreg>=1.4.0`, and `lerobot>=0.7.0`.

## Pretrained physical `SO-101` checkpoint and live USB-webcam dropout tester

Physical `SO-101` (`so100_follower`) owners can test real-time 6-DoF motor readout stability under live or simulated USB webcam blackouts (`tau_cam = 0.00`) in one command via the packaged CLI (`lerobot-jepa-so101-webcam-demo` or `python -m lerobot_policy_jepa_gramreg.scripts.run_so101_live_usb_webcam_dropout_demo`):

```bash
# 1. Deterministic offline blackout and NaN-frame invariance self-test (no OpenCV or physical USB webcams required)
python -m lerobot_policy_jepa_gramreg.scripts.run_so101_live_usb_webcam_dropout_demo \
  --checkpoint ManuelBoissiere/lerobot-jepa-gramreg-so101-v04 \
  --self-test

# 2. Live dual USB webcams on desk (requires opencv-python; simulates overhead blackout after frame 40)
python -m lerobot_policy_jepa_gramreg.scripts.run_so101_live_usb_webcam_dropout_demo \
  --checkpoint ManuelBoissiere/lerobot-jepa-gramreg-so101-v04 \
  --usb-cams 0 1 \
  --steps 120 \
  --simulate-up-blackout-after 40
```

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
