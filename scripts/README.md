# 脚本索引

脚本保留原有先后顺序，统一连续编号为 `01`–`50`。Python 入口与 PowerShell 启动器一起编号。

运行命令、动态导入、测试和实验文档已同步更新。`data/`、`outputs/` 中既有实验记录保留当时的文件名和来源哈希；查看旧命令时可用下表对应到当前名称。

| 当前脚本 | 原名称 |
|---|---|
| [01_generate_dataset.py](01_generate_dataset.py) | `01_generate_dataset.py` |
| [02_generate_track_dataset.py](02_generate_track_dataset.py) | `02_generate_track_dataset.py` |
| [03_generate_snr_balanced_eval_dataset.py](03_generate_snr_balanced_eval_dataset.py) | `03_generate_snr_balanced_eval_dataset.py` |
| [04_make_pass_holdout_splits.py](04_make_pass_holdout_splits.py) | `04_make_pass_holdout_splits.py` |
| [05_audit_pass_splits.py](05_audit_pass_splits.py) | `05_audit_pass_splits.py` |
| [06_precompute_pilot_mu.py](06_precompute_pilot_mu.py) | `06_precompute_pilot_mu.py` |
| [07_precompute_external_mu_hoc.py](07_precompute_external_mu_hoc.py) | `08_precompute_external_mu_hoc.py` |
| [08_equalize_multipath_frames.py](08_equalize_multipath_frames.py) | `09_equalize_multipath_frames.py` |
| [09_precompute_symbol_constellation.py](09_precompute_symbol_constellation.py) | `10_precompute_symbol_constellation.py` |
| [10_precompute_drc_hoc.py](10_precompute_drc_hoc.py) | `11_precompute_drc_hoc.py` |
| [11_train_model.py](11_train_model.py) | `12_train_model.py` |
| [12_evaluate_model.py](12_evaluate_model.py) | `13_evaluate_model.py` |
| [13_run_exact_mixture_seeds.py](13_run_exact_mixture_seeds.py) | `14_run_exact_mixture_seeds.py` |
| [14_run_starnet_seeds.py](14_run_starnet_seeds.py) | `15_run_starnet_seeds.py` |
| [15_run_dcft_seeds.py](15_run_dcft_seeds.py) | `16_run_dcft_seeds.py` |
| [16_run_representation_ablation_seeds.py](16_run_representation_ablation_seeds.py) | `17_run_representation_ablation_seeds.py` |
| [17_run_dcft_representation_ablation.py](17_run_dcft_representation_ablation.py) | `18_run_dcft_representation_ablation.py` |
| [18_run_pass_holdout_proposed_seeds.py](18_run_pass_holdout_proposed_seeds.py) | `20_run_pass_holdout_proposed_seeds.py` |
| [19_run_channel_boundary.py](19_run_channel_boundary.py) | `21_run_channel_boundary.py` |
| [20_start_channel_boundary_full.ps1](20_start_channel_boundary_full.ps1) | `22_start_channel_boundary_full.ps1` |
| [21_run_channel_boundary_figure.py](21_run_channel_boundary_figure.py) | `23_run_channel_boundary_figure.py` |
| [22_start_channel_boundary_figure.ps1](22_start_channel_boundary_figure.ps1) | `24_start_channel_boundary_figure.ps1` |
| [23_screen_frontend_attribution.py](23_screen_frontend_attribution.py) | `26_screen_frontend_attribution.py` |
| [24_run_exhaustive_coherent_subset.py](24_run_exhaustive_coherent_subset.py) | `27_run_exhaustive_coherent_subset.py` |
| [25_summarize_frontend_attribution.py](25_summarize_frontend_attribution.py) | `28_summarize_frontend_attribution.py` |
| [26_audit_dcft_artifacts.py](26_audit_dcft_artifacts.py) | `29_audit_dcft_artifacts.py` |
| [27_validate_leo_orbit_geometry.py](27_validate_leo_orbit_geometry.py) | `30_validate_leo_orbit_geometry.py` |
| [28_validate_fresnel_margin_theory.py](28_validate_fresnel_margin_theory.py) | `31_validate_fresnel_margin_theory.py` |
| [29_validate_feature_degradation.py](29_validate_feature_degradation.py) | `32_validate_feature_degradation.py` |
| [30_check_rate_sign_and_cfo_sensitivity.py](30_check_rate_sign_and_cfo_sensitivity.py) | `33_check_rate_sign_and_cfo_sensitivity.py` |
| [31_bootstrap_gamma_amc_calibration.py](31_bootstrap_gamma_amc_calibration.py) | `34_bootstrap_gamma_amc_calibration.py` |
| [32_analyze_gamma_amc_operating_rule.py](32_analyze_gamma_amc_operating_rule.py) | `35_analyze_gamma_amc_operating_rule.py` |
| [33_calibrate_joint_eta.py](33_calibrate_joint_eta.py) | `36_calibrate_joint_eta.py` |
| [34_merge_joint_eta_shards.py](34_merge_joint_eta_shards.py) | `37_merge_joint_eta_shards.py` |
| [35_bootstrap_joint_eta_calibration.py](35_bootstrap_joint_eta_calibration.py) | `38_bootstrap_joint_eta_calibration.py` |
| [36_analyze_joint_eta_operating_rule.py](36_analyze_joint_eta_operating_rule.py) | `39_analyze_joint_eta_operating_rule.py` |
| [37_benchmark_paper_models.py](37_benchmark_paper_models.py) | `40_benchmark_paper_models.py` |
| [38_benchmark_exact_mixture_features.py](38_benchmark_exact_mixture_features.py) | `41_benchmark_exact_mixture_features.py` |
| [39_plot_physics_guided_receiver_framework.py](39_plot_physics_guided_receiver_framework.py) | `42_plot_physics_guided_receiver_framework.py` |
| [40_plot_accuracy_vs_snr_by_modulation.py](40_plot_accuracy_vs_snr_by_modulation.py) | `45_plot_accuracy_vs_snr_by_modulation.py` |
| [41_plot_paper_baseline_comparison.py](41_plot_paper_baseline_comparison.py) | `46_plot_paper_baseline_comparison.py` |
| [42_plot_protocol_b_accuracy_vs_snr.py](42_plot_protocol_b_accuracy_vs_snr.py) | `47_plot_protocol_b_accuracy_vs_snr.py` |
| [43_plot_integrated_operating_rule_preview.py](43_plot_integrated_operating_rule_preview.py) | `48_plot_integrated_operating_rule_preview.py` |
| [44_plot_channel_boundary_paper.py](44_plot_channel_boundary_paper.py) | `49_plot_channel_boundary_paper.py` |
| [45_run_frame_length_experiment.py](45_run_frame_length_experiment.py) | `50_run_frame_length_experiment.py` |
| [46_plot_frame_length_experiment.py](46_plot_frame_length_experiment.py) | `51_plot_frame_length_experiment.py` |
| [47_run_carrier_representation_ablation.py](47_run_carrier_representation_ablation.py) | `52_run_carrier_representation_ablation.py` |
| [48_run_leave_one_elevation_out.py](48_run_leave_one_elevation_out.py) | `54_run_leave_one_elevation_out.py` |
| [49_plot_same_frame_constellation.py](49_plot_same_frame_constellation.py) | `55_plot_same_frame_constellation.py` |
| [50_run_multipath_fir_equalization.py](50_run_multipath_fir_equalization.py) | `50_run_multipath_fir.py` |

多径 FIR 均衡实验使用 `configs/experiment/multipath_fir_equalization.json`。在项目根目录通过项目虚拟环境直接运行脚本 50。使用 `--stage status` 查看进度，默认从检查点续跑。原七组信道组合的均衡实验由脚本 22 的 `-PilotFir` 参数启动，绘图由脚本 44 的 `--receiver pilot_fir` 参数复现。缓存、检查点和结果按实验名保存在 `data/experiments`、`outputs/checkpoints` 和 `outputs/results`，正式图保存在 `outputs/figures/paper`。
