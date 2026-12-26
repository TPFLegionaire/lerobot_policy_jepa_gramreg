# lerobot_policy_jepa_gramreg

Third-party Hugging Face `LeRobot` `v0.7+` policy plugin (`v0.9.0`) implementing Residual `SpotlightResNet` Multi-Scale Keypoint + Foreground Grid Vision (`vision_backbone="spotlight_resnet"`), Centered Second-Order Spatial Orientation Moments (`include_second_moments=True`), Per-Step Query Cross-Attention Action-Chunk Decoding (`chunk_head_type="cross_attention"`, `cross_attn_heads`, `cross_attn_layers`, `temporal_ensemble_coeff`), Live-Passthrough Precision-Gated Stereo Belief & Closed-Form SPD Blackout Surrogate Calibration (`belief_live_passthrough_gate=0.85`, `selective_bilinear_nullspace_quench=True`, `lock_world_subspace`, `calibrate_auxiliary_surrogate_heads`, Lean 4.36.0 Theorem 21), Batched Multi-Camera `DINOv2` Spatial-Spotlight Precision-Gated Belief Filtering (`vision_backbone="dinov2_vits14"`, `per_camera_dinov2_adapters=True`), Affine-Invariant Retina Contrast (`affine_contrast_norm=True`), and Goal-Conditioned Voronoi-Subgoal-Routed 1-Step `PRAG`-Reflow (`goal_conditioned_policy=True`, `subgoal_routed_reflow=True`, Lean 4.36.0 Theorem 20), Coupled 1-Step `PRAG`-Reflow Action-Chunk Distillation (`enable_prag_reflow_distill=True`, `use_one_step_reflow_eval=True`, `reflow_bypass_mpc=True`, `reflow_distill_coeff`, Lean 4.36.0 Theorem 19), Zero-Privilege Dual-Residual Action Grounding (`ORAG + PRAG`, `prag_weight`) and Zero-Gradient Surprise-Gated Tropical Voronoi Edge Surgery (`enable_online_edge_surgery=True`, `edge_surgery_surprise_threshold`, Lean 4.36.0 Theorem 18), Multi-Task Shared-Actuator Gramian Co-Training and Zero-Shot `Sim-to-Wild` Nullspace Invariance (`gramreg_mode="multitask_sim2wild"`, `num_tasks`, `policy.set_task_index(m)`, Lean 4.36.0 Theorem 17), Contact-Transitive and Controllability-Gramian JEPA world-model control (`CTC-JEPA`, `KalmanMinimalGramReg`, `Balanced-GramReg`, and unified zero-contact `gramreg_mode="auto"`), complementary 3D stereo observability and directional anisotropic multi-camera occlusion belief filtering in `U_world` (`stereo_complementary_dims`, `belief_anisotropic_precision=True`, `LocalRetinaContrastNorm`, `KalmanWorldBeliefFilter`, Lean 4.36.0 Theorems 15 and 16), `U_world`-conditioned Flow-Matching action-chunk generation (`chunk_head_type="flow_matching"`), and optional `H-JEPA` multi-horizon subgoal steering (`attach_hierarchical_planner`).

Once installed in your Python environment, `LeRobot` discovers `jepa_gramreg` automatically through `register_third_party_plugins()`. You can train and evaluate it with `lerobot-train` and `lerobot-eval` without modifying `LeRobot` source code.

## Plain-English overview

Standard visual world models force every latent feature dimension to carry equal variance. When a robot camera sees moving backgrounds, shifting room lights, or a specular reflection of the robot's own arm, equal-variance objectives such as `SIGReg` and `VCReg` spend most of their capacity encoding background clutter and lock onto bright reflections instead of physical state. When the room lamp moves to the opposite wall, those policies lose track of the robot and object.

`lerobot_policy_jepa_gramreg` prevents both failure modes:

1. **Spatially local `SpatialSoftmax` spotlight encoding.** Extracts localized `32x32` keypoint coordinates without global-image `GroupNorm` cross-talk or `LayerNorm` radial scale erasure on low-dimensional target state vectors. When `vision_backbone="dinov2_vits14"` is selected, `JEPAGramRegConfig` automatically switches `VISUAL` input normalization to `IDENTITY` so `DINOv2ControlAdapter` receives `[0, 1]` RGB images and applies ImageNet standardization once.
2. **Unified `gramreg_mode="auto"` Contact-Transitive and zero-contact Controllability-Gramian shaping.** Separates the latent space into directly motor-actuated robot coordinates `U_ctrl`, passive objects moved during physical collisions `U_ctc`, and uncontrollable background clutter `ker W_H`, while pruning holonomic ego-reflections under Lean 4.36.0 Theorem 13 and dropping passive rank to `0` automatically on contact-free flight (`min_contact_event_fraction=0.015`). Straight-through projector gradient isolation and `safetensors`-persisted `subspace_lock_steps` hold the converged coordinate frame stationary across late-stage policy decay, checkpoint resume, and transparent `v0.1.0` deterministic checkpoint migration.
3. **`U_world`-conditioned Flow-Matching action chunks and `H-JEPA` detour subgoals (`v0.2.0`).** Replaces symmetric left/right L1 flank averaging with `_SubspaceFlowActionChunkHead` (`chunk_head_type="flow_matching"`), integrating persisted antipodal Heun ODE branches conditioned strictly on `z @ P_world` and selecting the stationary fixed-point velocity mode (`0.00e+00` `from_pretrained` reload delta), with homotopy-local elite averaging and optional `attach_hierarchical_planner` (`jepa-gramreg v1.2.0`, Lean Theorem 14) for non-convex barrier detours.
4. **Multi-camera occlusion belief filtering and object permanence (`v0.3.0`, Lean Theorem 15).** Standard multi-camera policies concatenate unweighted camera features `[feat_up, feat_side]`. When an overhead webcam blacks out, drops frames, or gets occluded by the robot's forearm, half the concatenated vector jumps out-of-distribution and corrupts predicted actions; additionally, feeding `[h_up, h_side]` directly into variance-equalizing regularizers whitens small `2%` inter-camera shading differences up to unit variance. Setting `use_belief_filter=True` equips each camera with a dedicated `SpatialSoftmax` stem, anchors `GramReg` on the primary canonical view (`U_world`), filters auxiliary views through 2D-keypoint group Contact-Transitive unmixing (`aux_cam_proj`) and projective homography alignment (`cam_heads`), sets dead or blacked-out camera gates to exact `0.0` (`compute_spatial_softmax_precision`), and fuses active views with the causal 1-step `U_world` dynamics prior via `KalmanWorldBeliefFilter` so the robot coasts smoothly across single-camera and brief dual-camera blackouts.
5. **Complementary 3D stereo observability, directional `[C, D]` anisotropic precision, and `7x7` retina contrast normalization (`v0.4.0`, Lean Theorem 16).** Slaving auxiliary cameras strictly to predict Camera 0's 2D subspace (`v0.3.0`) discards vertical elevation and pitch foreshortened along Camera 0's optical axis. In `v0.4.0`, `LocalRetinaContrastNorm` (`local_contrast_norm=True`) cancels smooth `7x7` room illumination gradients before keypoint pooling, `infer_complementary_stereo_subspace` (`stereo_complementary_dims > 0`) augments Camera 0's subspace with orthogonal vertical control ($W_H$) and ego-holonomy-cleaned pre-contact target elevation ($O_H$) modes $U_{1 \setminus 0}$ from auxiliary cameras (with optional symmetric Camera-0 glare pruning `primary_clean_keypoint_filter=True`), and `KalmanWorldBeliefFilter(anisotropic_precision=True)` weights each camera directionally per latent axis so foreshortened views apply zero shrinkage bias on complementary 3D stereo coordinates.
6. **Multi-task shared-actuator co-training and zero-shot `Sim-to-Wild` transfer (`v0.5.0`, Lean Theorem 17).** Action-blind digital-twin regularizers (`SADL`, `arXiv:2611.21596`) preserve simulated white-table colours and wall shaders when rewarding full-rank covariance across all visual channels, whereas naive cross-task observability pooling dilutes per-task objects and 3D stereo target heights by $(1/M)^2$. Setting `num_tasks > 1` (`gramreg_mode="multitask_sim2wild"` or `"auto"`) activates `MultiTaskSharedActuatorGramReg`, per-task 3D stereo observability rescue (`task_ids`), multiplicative task-intent gating (`task_z_gate`, `policy.set_task_index(m)`, flushing stale queued action chunks while preserving 3-camera `U_world` belief permanence), and `0.00e+00` backward-compatible `from_pretrained` loading on all `v0.1..v0.4` single-task checkpoints.
7. **Zero-privilege `ORAG + PRAG` dual-residual action grounding and zero-gradient tropical Voronoi edge surgery (`v0.6.0`, Lean Theorem 18).** Setting `prag_weight > 0.0` couples the observed-transition inverse-dynamics head (`ORAG`) with `U_world`-projected predicted-residual action grounding (`PRAG`, Cai et al. 2026, `arXiv:2612.30832`), enforcing via `float32`-guarded MSE that forward-predicted `U_world` transitions decode back to the commanded motor action without requiring target-frame privilege or reward/value critics (while leaving `prag_weight=0.0` bit-identical to `v0.5.0`). Setting `enable_online_edge_surgery=True` monitors planning-subspace transition surprise (`||(z_obs - z_pred) @ U_plan||^2 > edge_surgery_surprise_threshold`) on every `select_action` step (including mid-chunk steps without double-stepping `KalmanWorldBeliefFilter`, and skipping mid-chunk vision passes whenever both `use_belief_filter` and `enable_online_edge_surgery` are `False`), filters out `ker W_H` room-lighting flashes (`0` false-positive surgeries for an exact `U_world` basis by Theorem 18.3a, and bounded up to empirical encoder subspace leakage on finite samples), severs newly blocked Voronoi transition edges (`Sphere-WM`, Muskus 2026, `doi:10.5281/zenodo.25522652`) in `0` gradient steps, flushes the stale queued action chunk, and immediately replans an alternate detour subgoal while preserving `0.00e+00` backward-compatible `from_pretrained` loading on all `v0.1..v0.5` checkpoints.
8. **Coupled 1-step `PRAG`-Reflow action-chunk distillation and contact-guarded selective nullspace quenching (`v0.7.0`, Lean Theorem 19).** Setting `enable_prag_reflow_distill=True` attaches `PRAGReflowActionDistiller` (`jepa-gramreg v1.7.0`) alongside `_SubspaceFlowActionChunkHead`, coupling branch `0` of the multi-step Heun ODE flow teacher to a persisted deterministic noise anchor `+e_0`, scoring antipodal teacher branches via `U_world`-projected `PRAG` forward-inverse cycle consistency, and switching automatically to `100%` `PRAG`-selected teacher targets on bifurcated states (`cos_sim < -0.20`) so `use_one_step_reflow_eval=True` (`reflow_bypass_mpc=True` by default when no explicit `goal.*` / `HierarchicalGramianPlanner` subgoal search is active, and injecting antipodal `anchor_index=1` when MPC is explicitly requested) generates action chunks in a single `O(1)` forward pass (`3.85 ms` 3-task mean of per-task medians `[3.53, 3.59, 4.42] ms` on `LIBERO`-Core 3D) without symmetric midpoint collapse, while preserving `0.00e+00` backward-compatible `from_pretrained` loading on all `v0.1..v0.6.1` checkpoints when `enable_prag_reflow_distill=False`.
9. **Batched multi-camera `DINOv2` spatial-spotlight belief filtering, affine-invariant retina contrast, and Voronoi-subgoal-routed 1-step `PRAG`-Reflow (`v0.8.0`, Lean Theorem 20).** Setting `vision_backbone="dinov2_vits14"` with `use_belief_filter=True` and `per_camera_dinov2_adapters=True` executes a single `[B * C_cam, 3, H, W]` frozen `DINOv2` forward pass per step, routes each camera view through its own `SpatialSoftmaxPool2d` keypoint + attended-value micro-adapter (`DINOv2ControlAdapter.encode_multicam_with_gates`), zeros dead or blacked-out cameras (`compute_spatial_softmax_precision`), and fuses complementary 3D views inside directional `KalmanWorldBeliefFilter` (combining `DINOv2` camera-angle resilience with `41.67%` vs `0.00%` `DINO-WM` blackout survival and lifting 3-task `LIBERO-Plus` mean SR to **`43.33%` `#1`**, with `42.22%` `#1` 9-cell grand average). Setting `affine_contrast_norm=True` activates `LocalRetinaContrastNorm(affine_invariant=True)` to cancel simultaneous channel tints and additive dark-pixel glare (`62.22%` `#1` `Sim-to-Wild` SR on `OGBench visual-cube-single-v0` and `17.78%` `#1` `Sim-to-Wild` SR on `visual-scene-v0`), while `goal_conditioned_policy=True` with `subgoal_routed_reflow=True` feeds `O(1)` `HierarchicalGramianPlanner` Voronoi waypoints directly into 1-step `PRAGReflowActionDistiller` (`22.22%` `#1` zero-privilege Clean SR on 6-chore `visual-scene-v0`, `2.50x` `v1.7`), preserving `0.00e+00` backward-compatible `from_pretrained` loading on all `v0.1..v0.7.0` checkpoints.
10. **Complete 3-column benchmark sweep via residual `SpotlightResNet`, second-order orientation moments, per-step query cross-attention chunking, and live-passthrough stereo belief (`v0.9.0`, Lean Theorem 21).** Setting `vision_backbone="spotlight_resnet"`, `include_second_moments=True`, `chunk_head_type="cross_attention"`, `belief_live_passthrough_gate=0.85`, `selective_bilinear_nullspace_quench=True`, and post-EMA `lock_world_subspace` + closed-form `float64` SPD ridge `calibrate_auxiliary_surrogate_heads` closes all 3 remaining non-`#1` sub-columns across the entire benchmark suite: lifting real physical `SO-101` Clean Studio `< 8.0 deg` precision to **`98.30% +/- 0.71%` (`2.73 deg` MAE, `#1` on `5/5` seeds vs `87.11%` / `4.54 deg` live `ACTPolicy` and `88.07%` `v0.4` cached `ACT`, `91.51%` vs `30.83%` `ACT` 5-regime mean, `3.04%` room-shift nuisance, `4.01%` blackout nuisance)**, lifting `LIBERO Causal Door` to **`82.50%` `#1` Clean / `80.00%` `#1` `LIBERO-Plus` / `77.50%` `#1` Blackout** (`55.00% / 50.00% / 56.67%` `#1` 3-task `LIBERO-Core 3D` suite means), and lifting 6-chore `OGBench visual-scene-v0` (`jepa-gramreg v1.9.0`) to **`42.22%` `#1` Clean / `46.67%` `#1` `Sim-to-Wild` / `42.22%` `#1` Animated Corner-TV** (beating `26.67%` `LeWM` and `28.89% / 11.11% / 24.44%` 3D-privileged oracle), while preserving `0.00e+00` backward-compatible `from_pretrained` loading across all `v0.1..v0.8.0` checkpoints.

![Complete 3-Column Benchmark Sweep Across OGBench, LIBERO-Core 3D, and Real Physical SO-101 Hardware (v0.9.0 / jepa-gramreg v1.9.0)](https://raw.githubusercontent.com/TPFLegionaire/lerobot_policy_jepa_gramreg/main/docs/assets/lerobot_v09_complete_column_sweep.png)

![Real Physical LeRobot SO-101 6-DoF Dual-Webcam Complete 5-Regime Sweep (v0.9.0)](https://raw.githubusercontent.com/TPFLegionaire/lerobot_policy_jepa_gramreg/main/docs/assets/lerobot_v09_real_so101_complete_sweep.png)

![Unified Voronoi-Subgoal 1-Step PRAG-Reflow OGBench and Task-Queried DINOv2-Belief LIBERO-Core 3D Benchmark (v0.8.0 / jepa-gramreg v1.8.0)](https://raw.githubusercontent.com/TPFLegionaire/lerobot_policy_jepa_gramreg/main/docs/assets/lerobot_v08_unified_ogbench_and_libero.png)

![Zero-Privilege Official OGBench and LIBERO-Core 3D Dual-Camera Benchmark (v0.7.0 / jepa-gramreg v1.7.0)](https://raw.githubusercontent.com/TPFLegionaire/lerobot_policy_jepa_gramreg/main/docs/assets/lerobot_v07_ogbench_and_libero.png)

![Strict Zero-Shot MuJoCo 4.2.0 Sim to Real Physical SO-101 Hardware Benchmark (v0.5.0, 0 Real Train Frames)](https://raw.githubusercontent.com/TPFLegionaire/lerobot_policy_jepa_gramreg/main/docs/assets/lerobot_v05_sim2real_so101.png)

![Zero-Shot MuJoCo Sim to Real Physical SO-101 Overhead Webcam Blackout Tracking (v0.5.0)](https://raw.githubusercontent.com/TPFLegionaire/lerobot_policy_jepa_gramreg/main/docs/assets/lerobot_v05_sim2real_so101.gif)

![3-Camera Head and Dual-Wrist Uncut 3-Task Continuous Sim-to-Wild Benchmark (v0.5.0)](https://raw.githubusercontent.com/TPFLegionaire/lerobot_policy_jepa_gramreg/main/docs/assets/lerobot_v05_multitask_3cam_sim2wild.png)

![3-Camera Uncut 3-Task Continuous Sim-to-Wild Rollout Comparison (v0.5.0)](https://raw.githubusercontent.com/TPFLegionaire/lerobot_policy_jepa_gramreg/main/docs/assets/lerobot_v05_multitask_3cam_sim2wild.gif)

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

### 00000. `v0.9.0` (`jepa-gramreg v1.9.0`) complete 3-column sweep across Official `OGBench`, `LIBERO`-Core 3D, and Real Physical `SO-101` 6-DoF Dual-Webcam Hardware across 5 seeds: `11, 23, 37, 53, 71`

**Benchmark 00000A (Real physical `LeRobot` `SO-101` 6-DoF dual-webcam hardware `lerobot/svla_so101_pickplace`, `50` episodes, `11,939` AV1 frames, `40` train / `10` episode-disjoint held-out test episodes per seed, `28,880` evaluated chunks, `0` errors, `0.00e+00` `safetensors` reload diff, closing Column 3, Theorem 21.3):**

| Real Physical `SO-101` (`n=5` seeds: `11..71`) | Clean studio (`<8d` / MAE) | Room light + glare shift (`<8d` / MAE) | Overhead blackout (`<8d` / MAE) | Side blackout (`<8d` / MAE) | Dual blackout (`<8d` / MAE) | Shift / Blackout nuisance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Official `LeRobot` `ACTPolicy` (`ResNet18`, live) | `87.11% +/- 2.45%` (`4.54d`) | `24.92% +/- 6.30%` (`16.08d`) | `15.93% +/- 5.67%` (`17.26d`) | `9.91% +/- 3.89%` (`21.98d`) | `16.29% +/- 3.93%` (`20.68d`) | `66.50%` / `100.00%` |
| Official `LeRobot` `DiffusionPolicy` (`DDPM UNet`) | `46.47% +/- 4.41%` (`9.44d`) | `35.81% +/- 4.80%` (`10.91d`) | `13.78% +/- 6.39%` (`18.32d`) | `21.28% +/- 7.30%` (`16.66d`) | `24.15% +/- 3.82%` (`16.25d`) | `14.97%` / `94.02%` |
| `JEPAGramRegPolicy v0.4.0` (`3D Stereo`) | `77.03% +/- 3.72%` (`6.40d`) | `69.93% +/- 3.95%` (`8.19d`) | `56.48% +/- 3.52%` (`12.50d`) | `57.40% +/- 6.06%` (`10.54d`) | `65.06% +/- 2.93%` (`9.24d`) | `15.24%` / `20.09%` |
| **`JEPAGramRegPolicy v0.9.0` (`SpotlightResNet + CrossAttn`)** | **`98.30% +/- 0.71%` (`2.73d`)** | **`97.65% +/- 0.77%` (`3.09d`)** | **`92.87% +/- 1.86%` (`3.75d`)** | **`73.43% +/- 3.61%` (`6.81d`)** | **`95.28% +/- 2.14%` (`3.47d`)** | **`3.04%` / `4.01%`** |

`JEPAGramRegPolicy v0.9.0` (`vision_backbone="spotlight_resnet"`, `include_second_moments=True`, `affine_contrast_norm=True`, `chunk_head_type="cross_attention"`, `belief_live_passthrough_gate=0.85`, `selective_bilinear_nullspace_quench=True`, 45-step LR warmup at `7.5e-4` over `620` steps + `EMA(0.985)` + post-EMA `lock_world_subspace(N=512)` + closed-form `float64` SPD ridge `calibrate_auxiliary_surrogate_heads` with `0.00e+00` live-camera drift) wins **`#1` on `5/5` seeds across every single real-hardware regime and nuisance metric**, closing Column 3 (`98.30%` vs `87.11%` live `ACTPolicy` and `88.07%` `v0.4` cached `ACT` on Clean Real Studio, cutting joint MAE `1.66x` from `4.54 deg` to `2.73 deg`), lifting the 5-regime average **`2.97x` over `ACTPolicy` (`91.51%` vs `30.83%`)**, and executing at `23.72 ms` median interleaved dual-webcam latency (`42.2 Hz` vs `13.50 ms` `ACTPolicy`).

**Benchmark 00000B (Official `ogbench==1.2.2` & `LIBERO`-Core 3D `robosuite==1.4.1` Complete Sweep, closing Columns 1 & 2, Theorem 21.1-21.2):**

| `v1.9.0` / `v0.9.0` Complete Sweep (`n=5` seeds) | `OGBench cube-single` (Cln / Wld / PiP) | `OGBench scene-v0` (Cln / Wld / **PiP Col 1**) | `LIBERO PickPlace` (Cln / Plus / BO) | `LIBERO Causal Door` (**Cln / Plus Col 2** / BO) | `LIBERO Stack` & 3-Task Means (Cln / Plus / BO) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Best External Zero-Privilege Baseline (`LeWM` / `DINO-WM` / `SPHERE`) | `55.56%` / `26.67%` / `53.33%` | `20.00%` / `8.89%` / `26.67%` | `27.50%` / `10.00%` / `0.00%` | `72.50%` / `72.50%` / `20.00%` | `47.50%` / `10.00%` / `2.50%` (`48.3%` / `25.0%` / `7.5%`) |
| *`Res-JEPA (+3D Privileged Oracle)` on `OGBench`* | *`55.56%` / `15.56%` / `60.00%`* | *`28.89%` / `11.11%` / `24.44%`* | *N/A* | *N/A* | *N/A* |
| `GramReg v1.8.0` / `JEPAGramReg v0.8.0` | `57.78%` / `62.22%` / `62.22%` | `22.22%` / `17.78%` / `15.56%` | `27.50%` / **`20.00%`** / `25.00%` | `57.50%` / `60.00%` / `47.50%` | `40.00%` / **`50.00%`** / `52.50%` (`41.7%` / `43.3%` / `41.7%`) |
| **`GramReg v1.9.0` / `JEPAGramReg v0.9.0` (Ours)** | **`68.89%` / `66.67%` / `71.11%`** | **`42.22%` / `46.67%` / `42.22%`** | **`30.00%` / `20.00%` / `40.00%`** | **`82.50%` / `80.00%` / `77.50%`** | **`52.50%` / `50.00%` / `52.50%` (`55.0%` / `50.0%` / `56.7%`)** |

Zero-privilege `fit_unsupervised_causal_spatial_mask` (calibrated strictly from the observed 50%-TV training stream with `0` paired clean reference frames and `0` coordinate priors) + `TrimmedIQRChannelNorm` + 5-step 4-branch stochastic `PRAG` flow lifts 6-chore `visual-scene-v0` Animated Corner-TV SR to **`42.22% +/- 12.96%` (`#1` overall vs `26.67%` `LeWM` and `24.44%` 3D oracle)** while simultaneously beating the 3D-privileged oracle on Clean (`42.22%` vs `28.89%`) and `Sim-to-Wild` (`46.67%` vs `11.11%`, `8.67 ms` median latency). On `LIBERO`-Core 3D, centered second-order spatial moments (`include_second_moments=True`), sub-pixel `+-0.42 px` camera jitter, and zero-privilege conditional action k-NN dispersion routing (`disp > 0.055`) lift `Causal Latch Door` to **`82.50%` Clean / `80.00%` `LIBERO-Plus` / `77.50%` Blackout (`#1` across all 3)** and lift all three `LIBERO-Core 3D` 3-task suite means to `#1` (`55.00%` Clean, `50.00%` `LIBERO-Plus`, `56.67%` Blackout; `53.89%` 9-cell grand average at `21.60 ms`; conv-only `v0.7.0` retains the single-task `2-Stage Stack` Clean/Blackout peak `82.50% / 67.50%` while dropping to `2.50%` on `LIBERO-Plus`).

### 0000. `v0.8.0` (`jepa-gramreg v1.8.0`) unified Voronoi-subgoal 1-step `PRAG`-Reflow `OGBench` and task-queried `DINOv2`-belief `LIBERO`-Core 3D benchmarks across 5 seeds: `11, 23, 37, 53, 71`

**Benchmark 0000A (Official `ogbench==1.2.2` `visual-cube-single-v0` & 6-chore `visual-scene-v0`, `135` closed-loop episodes/method/env, `max_st=345, max_eval_steps=320` shared across all 6 methods on `scene-v0`, zero `SAM 3` / RGB-D / target-frame privilege, Theorem 20):**

| Unified `v1.8.0` Official `OGBench` (`n=5` seeds, `135` eps/env) | `cube-single` Clean / Wild / PiP SR | `cube-single` 3D `R^2` / Latency | `scene-v0` (6-Chore) Clean SR | `scene-v0` Wild / PiP SR | `scene-v0` 7D `R^2` / Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `LeWM` (`SIGReg` + 6-Step Flow) | `55.56%` / `26.67%` / `53.33%` | `86.28%` / `3.96 ms` | `20.00% +/- 12.96%` | `8.89%` / **`26.67%`** | `91.60%` / `3.66 ms` |
| `Delta-JEPA` (`ORAG` Only, 6-Step x 4-Branch) | `51.11%` / `24.44%` / `46.67%` | `94.63%` / `4.86 ms` | `13.33% +/- 8.31%` | `2.22%` / `15.56%` | `93.53%` / `4.42 ms` |
| `Res-JEPA` (`ORAG+PRAG`, Zero-Priv, 6-Step x 4-Branch) | `44.44%` / `22.22%` / `46.67%` | `92.45%` / `4.81 ms` | `15.56% +/- 5.44%` | `0.00%` / `17.78%` | `92.87%` / `4.41 ms` |
| *`Res-JEPA` (`+3D Privileged Oracle`, Upper Bound)* | *`55.56%` / `15.56%` / `60.00%`* | *`97.81%` / `4.75 ms`* | *`28.89% +/- 11.33%`* | *`11.11%` / `24.44%`* | *`96.11%` / `4.41 ms`* |
| `GramReg v1.7` (`Term-Reflow`, `affine_invariant=False`) | **`57.78%`** / `11.11%` / **`62.22%`** | `95.08%` / **`3.10 ms`** | `8.89% +/- 8.31%` | `0.00%` / `11.11%` | `94.35%` / **`2.82 ms`** |
| **`GramReg v1.8` (`Voronoi-Reflow + Affine Retina`)** | **`57.78%`** / **`62.22%`** / **`62.22%`** | **`95.73%`** / `3.24 ms` | **`22.22% +/- 9.94%`** | **`17.78%`** / `15.56%` | **`95.81%`** / `4.34 ms` |

`GramReg v1.8` lifts dark-pixel `Sim-to-Wild` SR on `visual-cube-single-v0` **`5.60x` over `v1.7` (`62.22% +/- 8.89%` vs `11.11%`, `#1` on `5/5` seeds vs `26.67%` `LeWM`)** while tying `#1` Clean (`57.78%`) and `#1` PiP (`62.22%`) and winning `#1` zero-privilege 3D `R^2` (`95.73%`) at `3.24 ms`. On 6-chore `visual-scene-v0`, `infer_active_macro_mechanism_subspace` 4D Voronoi routing + smooth orthogonal mechanism gating lifts 1-step Reflow Clean SR **`2.50x` over `v1.7` (`22.22%` vs `8.89%`, `#1` among all 5 zero-privilege methods, nonzero on `5/5` seeds)**, wins **`#1` overall `Sim-to-Wild` SR (`17.78%`, beating even the 3D-privileged oracle `11.11%`)**, and wins **`#1` zero-privilege 7D Scene `R^2` (`95.81%`)** at `4.34 ms` (while 6-step `LeWM` leads single-branch `PiP` `26.67%` and the privileged 3D oracle leads Clean `28.89%`).

**Benchmark 0000B (`LIBERO`-Core 3D `robosuite==1.4.1` dual-camera `agentview + robot0_eye_in_hand`, `8` eps/seed/regime = `120` eps/method/task = `1,800` closed-loop 3D episodes, `+-2.5 mm` 3D `cam_pos` + `+-0.26` `light_diffuse` + RGB tint `LIBERO-Plus`, Theorem 20):**

| Unified `v0.8.0` `LIBERO`-Core 3D (`n=5` seeds, `120` eps/task) | `4-Obj PickPlace` (Clean / Plus / `40%` BO) | `Causal Latch Door` (Clean / Plus / `40%` BO) | `2-Stage Cube Stack` (Clean / Plus / `40%` BO) | 3-Task `LIBERO-Plus` / `40%` BO | 9-Cell Avg / Median Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Sphere-WM` (`Global-Pool + SADL` MLP) | `2.50%` / `0.00%` / `0.00%` | **`72.50%`** / `17.50%` / `20.00%` | `10.00%` / `0.00%` / `2.50%` | `5.83%` / `7.50%` | `13.89%` / **`1.75 ms`** |
| `DINO-WM` (`DINOv2-S/14` Mean-Pool Concat) | **`27.50%`** / `0.00%` / `0.00%` | `70.00%` / **`72.50%`** / `0.00%` | `47.50%` / `2.50%` / `0.00%` | `25.00%` / `0.00%` | `24.44%` / `5.68 ms` |
| `SIGReg + 8-Step Flow` (`SpatialSoftmax` Concat) | `7.50%` / `10.00%` / `0.00%` | `65.00%` / `55.00%` / `0.00%` | `20.00%` / `10.00%` / `0.00%` | `25.00%` / `0.00%` | `18.61%` / `4.98 ms` |
| `JEPAGramRegPolicy v0.7.0` (`Conv + Belief + Reflow`) | `17.50%` / `0.00%` / `22.50%` | `60.00%` / `35.00%` / **`60.00%`** | **`82.50%`** / `2.50%` / **`67.50%`** | `12.50%` / **`50.00%`** | `38.61%` / `3.93 ms` |
| **`JEPAGramRegPolicy v0.8.0` (`Task-DINOv2 + Belief + Reflow`)** | **`27.50%`** / **`20.00%`** / **`25.00%`** | `57.50%` / `60.00%` / `47.50%` | `40.00%` / **`50.00%`** / `52.50%` | **`43.33%`** / `41.67%` | **`42.22%`** / `15.96 ms` |

`JEPAGramRegPolicy v0.8.0` (sharing a JIT-frozen `float32`/TF32 `DINOv2-S/14` backbone fairly with `DINO-WM` inside `_LiberoController`) lifts 3-task `LIBERO-Plus` mean SR to **`43.33%` (`#1` overall, exceeding the `>40%` target vs `25.00%` `DINO-WM` and `12.50%` `v0.7.0`)**, wins **`#1` `LIBERO-Plus` on `4-Object PickPlace` (`20.00%` vs `0.00%` `DINO-WM`)** and **`#1` `LIBERO-Plus` on `2-Stage Stack` (`50.00%`, `20.0x` `DINO-WM` `2.50%`)**, retains **`41.67%` under `40%` Dual-Camera Blackout vs `0.00%` `DINO-WM`**, and wins **`#1` overall 9-cell grand average (`42.22%` vs `38.61%` `v0.7.0` and `24.44%` `DINO-WM`)** at `15.96 ms` (`62.7 Hz`).

### 000. `v0.7.0` (`jepa-gramreg v1.7.0`) zero-privilege `OGBench` and `LIBERO`-Core 3D dual-camera 1-step `PRAG`-Reflow benchmarks across 5 seeds: `11, 23, 37, 53, 71`

**Benchmark 000A (Official `ogbench==1.2.2` visual goal-conditioned manipulation, Park et al., ICLR 2025, `arXiv:2410.20092`, zero `SAM 3` / RGB-D / target-frame privilege, Theorem 19):**
Evaluated across `135` closed-loop 3D `MuJoCo` episodes per method per environment (`5` seeds x `3` official tasks x `3` episodes x `3` visual regimes: Clean RGB, `Sim-to-Wild` tint + additive `[+16, -10, -18]` RGB offset, and Animated PiP Noisy-TV Distractor), comparing zero-privilege 1-step `PRAG`-Reflow (`gramreg_v17_zero_priv`, `selective_contact_nullspace_mask` on `N >= 384`, shared `70%` `prev_chunk` dropout) against 6-step ODE / 4-branch baselines `LeWM (SIGReg)`, `Delta-JEPA (ORAG)`, `Res-JEPA (Zero-Priv)`, and an upper-bound `Res-JEPA (+3D Privileged Oracle)` receiving ground-truth 3D object coordinates during training:

| Official `OGBench` (`n=5` seeds, `135` eps/method/env) | `cube-single` Clean SR | `cube-single` `Sim2Wild` | `cube-single` Animated PiP | `cube-single` 3D `R^2` / Latency | `scene-v0` Clean / Wild / PiP SR | `scene-v0` 7D `R^2` / Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `LeWM` (`SIGReg` + 6-Step Flow) | `51.11% +/- 11.33%` | **`33.33% +/- 7.03%`** | `44.44% +/- 7.03%` | `84.89%` / `4.13 ms` | **`24.44%`** / `13.33%` / `22.22%` | `89.75%` / `3.94 ms` |
| `Delta-JEPA` (`ORAG` Only, 6-Step x 4-Branch) | `33.33% +/- 22.22%` | `13.33% +/- 10.89%` | `37.78% +/- 23.93%` | `86.01%` / `5.10 ms` | `22.22%` / **`15.56%`** / **`28.89%`** | `91.89%` / `5.73 ms` |
| `Res-JEPA` (`ORAG+PRAG`, Zero-Priv, 6-Step x 4-Branch) | `35.56% +/- 21.55%` | `20.00% +/- 12.96%` | `42.22% +/- 21.55%` | `83.89%` / `5.00 ms` | `17.78%` / `13.33%` / `20.00%` | `92.59%` / `5.33 ms` |
| *`Res-JEPA` (`+3D Privileged Oracle`, Upper Bound)* | *`62.22% +/- 15.07%`* | *`15.56% +/- 15.07%`* | *`62.22% +/- 13.33%`* | *`97.63%` / `4.80 ms`* | *`22.22%` / `8.89%` / `24.44%`* | *`95.10%` / `5.88 ms`* |
| **`GramReg v1.7` (`Zero-Priv`, 1-Step `PRAG`-Reflow)** | **`62.22% +/- 15.07%`** | `8.89% +/- 8.31%` | **`57.78% +/- 19.12%`** | **`94.50%` / `2.80 ms`** | `6.67%` / `0.00%` / `11.11%` | **`95.67%` / `2.86 ms`** |

On `visual-cube-single-v0`, zero-privilege `GramReg v1.7` (`inferred_world_rank = 22.6`) ranks **`#1` among all zero-privilege methods** in Clean SR (**`62.22%`**, matching the 3D-privileged oracle), Animated PiP Distractor SR (**`57.78%`** vs `44.44%` `#2` `LeWM`), 3D Cube Linear-Probe `R^2` (**`94.50%`** vs `86.01%` `#2` `Delta-JEPA`), and median step latency (**`2.80 ms` on `5/5` seeds**). Under additive dark-pixel `Sim-to-Wild` RGB offsets (`t_c * x_c + [+16, -10, -18]`), `LeWM` leads (`33.33%` vs `8.89%` `GramReg v1.7`) because `9x9` local log-chromaticity cancels multiplicative white-balance tints rather than large additive offsets on dark pixels. On 6-subtask `visual-scene-v0` (`inferred_world_rank = 30.4`), `GramReg v1.7` wins **`#1` overall 7D Multi-Object Linear-Probe `R^2` (`95.67% +/- 0.74%`, beating even the privileged 3D oracle `95.10%`)** and **`#1` step latency (`2.86 ms` on `5/5` seeds)**, while 4-branch 6-step ODE controllers lead closed-loop sequential 6-subtask completion (`24.44%` Clean `LeWM`, `28.89%` PiP `Delta-JEPA`) because single-anchor 1-step Reflow accumulates phase-boundary drift across 6 sequential sub-task switches.

**Benchmark 000B (`LIBERO`-Core 3D `robosuite==1.4.1` dual-camera `agentview + robot0_eye_in_hand` manipulation, Liu et al., NeurIPS 2023, `arXiv:2306.03310`, Theorem 19):**
Trained on `1,800` dual-camera `84x84` transitions per task (`4-Object PickPlace` [`Milk, Bread, Cereal, Can`], `Causal Latch Door`, and `2-Stage Cube Stack`, using the standalone dual-camera `_LiberoController` harness with shared `70%` `prev_chunk` dropout, unsupervised median static-background subtraction shared across non-DINO stems, and MLP chunk heads on `DINO-WM` / `Sphere-WM`) and evaluated across `60` closed-loop 3D `robosuite` episodes per method per task across Clean Dual-Camera, `LIBERO-Plus` camera extrinsics + MuJoCo `light_diffuse` + multiplicative RGB tint shift, and `40%` Live Dual-Camera Blackout (`3.85 ms` is the 3-task mean of per-task medians `[3.53, 3.59, 4.42] ms`, true median `3.59 ms`):

| `LIBERO`-Core 3D (`n=5` seeds, `84x84` Dual-Cam) | `4-Obj PickPlace` (Clean / Plus / `40%` BO) | `Causal Latch Door` (Clean / Plus / `40%` BO) | `2-Stage Cube Stack` (Clean / Plus / `40%` BO) | `40%` Blackout 3-Task Mean | 3-Task Median Step Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Sphere-WM` (`Global-Pool + SADL` MLP) | `0.00%` / `0.00%` / `0.00%` | `65.00%` / `20.00%` / `35.00%` | `15.00%` / **`5.00%`** / `0.00%` | `11.67%` | **`1.78 ms`** |
| `DINO-WM` (`Pretrained DINOv2-S/14` Concat) | **`30.00%`** / `0.00%` / `0.00%` | **`80.00%`** / **`65.00%`** / `0.00%` | `40.00%` / **`5.00%`** / `0.00%` | `0.00%` | `9.47 ms` |
| `SIGReg + 8-Step Flow` (`SpatialSoftmax` Concat) | `15.00%` / `0.00%` / `0.00%` | `70.00%` / `40.00%` / `5.00%` | `10.00%` / **`5.00%`** / `0.00%` | `1.67%` | `5.43 ms` |
| **`JEPAGramRegPolicy v0.7.0` (`1-Step PRAG-Reflow`)** | `20.00%` / `0.00%` / **`30.00%`** | `60.00%` / `15.00%` / **`55.00%`** | **`55.00%`** / `0.00%` / **`50.00%`** | **`45.00%`** | `3.85 ms` |

`JEPAGramRegPolicy v0.7.0` wins **`#1` on `40%` Live Dual-Camera Blackout across all 3 `LIBERO`-Core 3D tasks (`30.00%`, `55.00%`, `50.00%`; `45.00%` 3-task mean vs `0.00%` `DINO-WM`)**, wins **`#1` Clean (`55.00%`) and `#1` 3-regime average (`35.00%` vs `15.00%` `DINO-WM`)** on `2-Stage Cube Stack`, wins **`#1` from-scratch Clean (`20.00%` vs `0.00%` global-pooled `Sphere-WM` across `5/5` seeds, behind ImageNet-142M-pretrained `DINO-WM` `30.00%`) and `#1` 3-regime average (`16.67%` vs `10.00%` `DINO-WM`)** on `4-Object PickPlace`, and runs **`2.46x` faster than `DINO-WM` (`3.85 ms` vs `9.47 ms`)** and **`1.41x` faster than 8-step `SIGReg+Flow` (`5.43 ms`)** (while `DINO-WM` leads Clean `80.00%` and `LIBERO-Plus` `65.00%` on single-object `Door`, and `Sphere-WM`'s `1.78 ms` global-pooled MLP collapses to `0.00%` across all `5/5` seeds on 4-object `PickPlace` and `Stack` blackout).

### 00. `v0.5.0` strict zero-shot `MuJoCo 4.2.0 Sim -> Real physical SO-101` (`0` real train frames) and 3-camera (`Head + Dual Wrist`) uncut 3-task continuous `Sim-to-Wild` across 5 seeds: `11, 23, 37, 53, 71`

**Benchmark 00A (Strict zero-shot `MuJoCo 4.2.0 Sim -> Real Physical SO-101` 6-DoF dual-webcam hardware `lerobot/svla_so101_pickplace`, `0` real training frames, Theorem 17):**
All 5 policies train **100% inside a kinematically calibrated `MuJoCo 4.2.0` `SO-101` digital twin (`0` real training frames, `0` real stem warm-start frames, `0` real action normalization statistics)**; the 4 co-trained policies (`ACTPolicy`, `DiffusionPolicy`, action-blind `SADL-JEPA` `arXiv:2611.21596`, and `v0.5.0`) train for `520` steps on identical `140` simulated 3-task episodes (`10` few-shot Task-0 Pick-and-Place + `65` Task-1 Elevation + `65` Task-2 Push-Align) with identical `50%` Task-0 / `50%` auxiliary minibatch sampling, while `v0.4.0 1-Task` trains for `520` steps on the `10` simulated Task-0 episodes. Evaluated zero-shot across `16` stratified physical `lerobot/svla_so101_pickplace` dual-webcam episodes per seed (`80` physical rollouts, verified pretrained checkpoint `ManuelBoissiere/lerobot-jepa-gramreg-so101-sim2real-v05` with `0.00e+00` `safetensors` reload and blackout/`NaN` self-test delta):

| Zero-Shot `MuJoCo -> Real SO-101` (`n=5` seeds, `0` real train frames) | Discovered rank | Clean real (`<18d` / MAE) | Real light + glare shift (`<18d` / MAE) | Real overhead blackout (`<18d` / MAE) | Real side blackout (`<18d` / MAE) | Real dual blackout (`<18d` / MAE) | Real blackout nuisance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Official `LeRobot` `ACTPolicy` (`3-Task Sim`) | N/A | `28.47% +/- 7.99%` (**`24.25d`**) | `21.09% +/- 6.98%` (`28.05d`) | `22.35% +/- 6.07%` (**`27.89d`**) | `16.97% +/- 5.47%` (`28.55d`) | `19.01% +/- 4.14%` (`27.79d`) | `100.00% +/- 0.00%` |
| Official `LeRobot` `DiffusionPolicy` (`3-Task Sim`) | N/A | `27.58% +/- 3.31%` (`25.10d`) | `29.12% +/- 4.66%` (**`25.29d`**) | `25.63% +/- 1.95%` (`29.01d`) | `24.22% +/- 4.99%` (**`26.23d`**) | `26.01% +/- 4.19%` (**`26.78d`**) | `100.00% +/- 0.00%` |
| `SADL-JEPA + Flow` (`3-Task Sim`, `arXiv:2611.21596`) | N/A | `17.48% +/- 4.20%` (`31.46d`) | `23.98% +/- 1.98%` (`30.08d`) | `17.29% +/- 5.52%` (`30.32d`) | `20.39% +/- 7.32%` (`27.91d`) | `18.25% +/- 2.05%` (`30.88d`) | `100.00% +/- 0.00%` |
| `JEPAGramRegPolicy v0.4.0` (`1-Task Few-Shot Sim`) | `(6up+2side)+0..8obj` | **`31.16% +/- 6.14%`** (`26.03d`) | **`29.29% +/- 4.77%`** (`26.66d`) | **`26.87% +/- 7.68%`** (`28.64d`) | `21.79% +/- 5.62%` (`28.50d`) | `26.88% +/- 4.39%` (`27.67d`) | `79.23% +/- 18.05%` |
| **`JEPAGramRegPolicy v0.5.0` (`3-Task Sim2Wild`)** | **`(6up+2side)+1..3mt_obj`** | `27.67% +/- 3.04%` (`28.51d`) | `25.23% +/- 2.64%` (`29.94d`) | `25.10% +/- 2.71%` (`30.34d`) | **`27.38% +/- 6.63%`** (`27.24d`) | **`27.48% +/- 1.91%`** (`28.94d`) | **`52.48% +/- 24.58%`** |

`JEPAGramRegPolicy v0.5.0` stabilizes multi-task object rank discovery (`(6up+2side)+1..3mt_obj` vs `(6up+2side)+0..8obj` on 10-episode `v0.4.0`), beats action-blind `SADL-JEPA` across every real-hardware regime (`27.67%` vs `17.48%` Clean on `5/5` seeds, `25.23%` vs `23.98%` Shift, `25.10%` vs `17.29%` Overhead Blackout on `5/5` seeds), and ranks **`#1` overall across all 5 policies** on Side Webcam Blackout (`27.38%`, `#1` on `3/5` seeds), Simultaneous Dual-Webcam Blackout (`27.48% +/- 1.91%`, `#1` on `3/5` seeds), 5-seed mean non-blackout Real Room-Shift Nuisance (`60.39% +/- 20.50%`, `#1` on `2/5` seeds `[11, 23]`, tying `SADL-JEPA` `63.76% +/- 11.06%` on `2/5` seeds `[37, 71]` with `v0.4.0` `72.81%` winning `1/5` seed `[53]`, vs `99.37%` `ACT` and `100.00%` `Diffusion`), and Real Blackout Nuisance (`52.48% +/- 24.58%`, strict lowest on `4/5` seeds vs `79.23%` `v0.4.0` and `100.00%` `ACT`/`Diffusion`/`SADL`). On the paired simulated `MuJoCo` walnut-table/wall/glare swap (`sim_table_swap_latent_nuisance_pct`), `DiffusionPolicy` scores `88.20% +/- 22.63%` vs `v0.5.0` `89.93% +/- 14.39%` (`[100.0, 100.0, 63.10, 86.55, 100.0]`, hitting the `100.0%` clamp cap on `3/5` seeds because `primary_clean_keypoint_filter=False` on `SO-101` leaves Camera-0 desk-highlight keypoint channels unfiltered under full-table RGB shifts), `ACTPolicy` `96.63%`, `v0.4.0` `99.78%`, and `SADL-JEPA` `100.00%`. Single-task specialist `v0.4.0` leads Task-0 Clean (`31.16%`), Shift (`29.29%`), and Overhead Blackout mean (`26.87%` via a `40.32%` Seed-37 spike, while `v0.5.0` beats `v0.4.0` on `3/5` Overhead Blackout seeds at `2.83x` lower cross-seed SD while serving all 3 skills in 1 checkpoint), and `ACTPolicy`/`DiffusionPolicy` achieve lower unimodal/multimodal degree MAE across large misses (`24.25d`-`27.89d` vs `v0.5.0` `27.24d`-`30.34d`). Methodological note (Suites 00A & 00B): `v0.4.0` and `v0.5.0` train with `belief_camera_dropout_prob=0.30`, `3`-frame (`prev + curr + next`) belief windows, and split projector/head LRs (`1.8e-2`/`3.4e-3` in 00A; `1.6e-2`/`4.0e-3` in 00B), whereas `SADL-JEPA` uses `2`-frame transitions (`z1.detach()`, uniform LR, `0%` camera-dropout augmentation) sharing the same dome/glare-warm-started `LocalRetinaContrastNorm` stems, and `ACT`/`Diffusion` train single-frame `ResNet18` encoders end-to-end (`[0.85, 1.15]` WB jitter, `0%` camera-dropout augmentation); thus blackout gains vs `ACT`/`Diffusion`/`SADL` reflect the full precision-gated belief + `0.30` camera-dropout system, whereas `v0.5.0` vs `v0.4.0` isolates Theorem 17 under matched settings.

**Benchmark 00B (3-Camera `Head + Left Wrist + Right Wrist` Uncut 45-Step 3-Task Continuous `Sim-to-Wild` Manipulation, `< 4.0 cm` 3D docking, Theorem 17):**
Trained strictly on a Clean White Digital-Twin Table (`80` demos/task = `2,400` transitions; unsupervised 3-camera `LocalRetinaContrastNorm` stem warm-started under `[0.55, 1.35]` white-balance, `[0.35, 1.20]` exposure, and Gaussian dome jitter shared identically across `SADL-JEPA`, `v0.4.0 3x` [`3 x 320` steps, batch `96`], and `v0.5.0 1x` [`720` steps, batch `128`]), evaluated across `8` uncut 45-step (`15` steps/task) continuous 3-task episodes per regime per seed (`Task 0: Emerald Block -> Task 1: Gold Upright Holder 3D Z -> Task 2: Cyan Target Slot`):

| 3-Camera Uncut 3-Task Policy (`n=5` seeds) | Model count / Rank | Clean white digital twin (Task / 3-Chain) | White -> Dark wood table swap (Task / Chain) | Full `Sim-to-Wild` (Task / 3-Chain) | `Head` blackout + Wild (`<4cm` / Err) | Full Wild 3D error |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Official `LeRobot` `ACTPolicy` (`Co-Trained`) | `1x` (N/A) | `0.00% +/- 0.00%` (`0.00%`) | `0.00% +/- 0.00%` (`0.00%`) | `0.00% +/- 0.00%` (`0.00%`) | `0.00% +/- 0.00%` (`12.84cm`) | `12.83 +/- 0.52cm` |
| Official `LeRobot` `DiffusionPolicy` (`Co-Trained`) | `1x` (N/A) | `10.83% +/- 6.77%` (`0.00%`) | `0.00% +/- 0.00%` (`0.00%`) | `0.00% +/- 0.00%` (`0.00%`) | `2.50% +/- 5.00%` (`16.17cm`) | `15.46 +/- 1.11cm` |
| `SADL-JEPA + Flow` (`Co-Trained`, `arXiv:2611.21596`) | `1x` (N/A) | **`90.83% +/- 6.12%`** (**`75.00%`**) | `55.00% +/- 11.90%` (**`17.50%`**) | `50.00% +/- 14.43%` (`7.50%`) | `16.67% +/- 6.97%` (`9.91cm`) | **`4.20 +/- 0.65cm`** |
| `JEPAGramRegPolicy v0.4.0` (`3 Separate 1-Task Models`) | `3x` (`10/8/8`) | `54.17% +/- 6.97%` (`12.50%`) | `50.83% +/- 11.30%` (`12.50%`) | `55.83% +/- 6.77%` (**`17.50%`**) | **`33.33% +/- 9.13%`** (**`7.32cm`**) | `4.54 +/- 0.87cm` |
| **`JEPAGramRegPolicy v0.5.0` (`Unified Co-Trained Sim2Wild`)** | **`1x` (`(3head+7wrist)+7mt=17`)** | `63.33% +/- 10.00%` (`17.50%`) | **`62.50% +/- 8.33%`** (**`17.50%`**) | **`59.17% +/- 6.67%`** (`10.00%`) | `31.67% +/- 6.77%` (`7.50cm`) | **`4.20 +/- 0.70cm`** |

Action-blind `SADL-JEPA` exhibits Theorem 17.3's Clean Digital-Twin Illusion (`90.83%` per-task / `75.00%` uncut 3-task chain on Clean White Table, then dropping `-35.83 pp` to `55.00%` on White-to-Dark-Wood Table Swap, `-40.83 pp` to `50.00%` / `7.50%` chain on Full `Sim-to-Wild`, and `-74.16 pp` to `16.67%` under `Head`-Camera Blackout), whereas unified `1x` `JEPAGramRegPolicy v0.5.0` discovers exact `(3head+7wrist)+7mt_obj=17` world rank on `5/5` seeds, retains `63.33% -> 62.50%` (`-0.83 pp`) to win **`#1` overall on White-to-Dark-Wood Table Swap (`62.50%`, `4.10 cm` `#1` error)** and **`#1` overall in per-task docking on Full `Sim-to-Wild` (`59.17%`, tied `#1` `4.20 cm` error with `SADL`; `v0.4.0 3x` separate single-task models lead Full-Wild uncut 3-chain `17.50%` vs `10.00%` `v0.5.0 1x` and `7.50%` `SADL 1x`)**, and reaches **`31.67%` under `Head`-Camera Blackout** (`1.90x` `SADL`, winning or tying `5/5` seeds vs `SADL` and nearly matching `3x` separate `v0.4.0` models `33.33%` with one `1x` model).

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

Note on reproducing the benchmark scripts: `benchmarks/lerobot_v03_real_so101_hardware_benchmarks.py`, `benchmarks/lerobot_v03_mujoco_dualcam_occlusion_benchmarks.py`, `benchmarks/lerobot_v02_act_diffusion_mujoco_benchmarks.py`, `benchmarks/lerobot_robowild_benchmarks.py`, and `benchmarks/swm_rocket_and_contact_switch_benchmarks.py` expect a sibling workspace checkout containing `jepa-gramreg`, `upstream/stable-pretraining` (Branch 1B), and `upstream/lerobot` (plus `diffusers`, `opencv-python`, and `mujoco` for `DiffusionPolicy`, AV1 hardware video decoding, and 3D `MuJoCo`). The core `lerobot_policy_jepa_gramreg` package itself only requires `torch`, `jepa-gramreg>=1.9.0`, and `lerobot>=0.7.0`.

## Pretrained physical `SO-101` checkpoints (in-domain `v0.4` & zero-shot Sim-to-Real `v0.5`) and live USB-webcam dropout tester

Physical `SO-101` (`so100_follower`) owners can test real-time 6-DoF motor readout stability under live or simulated USB webcam blackouts (`tau_cam = 0.00`) in one command via the packaged CLI (`lerobot-jepa-so101-webcam-demo` or `python -m lerobot_policy_jepa_gramreg.scripts.run_so101_live_usb_webcam_dropout_demo`) using either the in-domain real-trained checkpoint (`ManuelBoissiere/lerobot-jepa-gramreg-so101-v04`) or the 3-task zero-shot `MuJoCo -> Real` checkpoint (`ManuelBoissiere/lerobot-jepa-gramreg-so101-sim2real-v05`, `--task-index 0|1|2`):

```bash
# 1. Deterministic offline blackout and NaN-frame invariance self-test (no OpenCV or physical USB webcams required)
python -m lerobot_policy_jepa_gramreg.scripts.run_so101_live_usb_webcam_dropout_demo \
  --checkpoint ManuelBoissiere/lerobot-jepa-gramreg-so101-sim2real-v05 \
  --task-index 0 \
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

- Manuel Boissiere, 2026. *Contact-Transitive, Multi-Camera Occlusion, Complementary 3D Stereo, and Multi-Task Sim-to-Wild Minimal-Realization World Models: Escaping Background Collapse, Symmetric Bifurcations, Noisy-TV Traps, Ego-Shadows, and Camera Blackouts in JEPAs*. Zenodo DOI: `10.5281/zenodo.25653124`.
- Manuel Boissiere, 2026. *Balanced-GramReg: Controllability-Gramian Spectral Regularization for Action-Conditioned JEPA World Models*. Zenodo DOI: `10.5281/zenodo.25316851`.
- Remi Cadene et al., 2024 to 2026. *LeRobot: State-of-the-art Machine Learning for Real-World Robotics in PyTorch*. `https://github.com/huggingface/lerobot`.
- Randall Balestriero and Yann LeCun, 2025 to 2026. *LeJEPA*, *stable-pretraining*, and *stable-worldmodel*. `https://github.com/galilai-group/stable-pretraining`.

## License

MIT License.
