# Asset manifest

Generated 2026-12-08. Every number and figure in the papers traces to one of the files below. The files are frozen: a change to any of them requires regenerating this manifest.

| File | Rows | Produced by | Cited in | SHA-256 |
|---|---|---|---|---|
| `results/baseline_results.csv` | 5 | prognostics/09_*.py | Paper A Table 2 (persistence / XGBoost baselines) | `e9ead32435f275b1dffb6729c7142a5eb7d5bc4ccecb1bcc667c8d84959f66ee` |
| `results/ch42_results_table.csv` | 5 | prognostics/24_*.py | Paper A Table 2 as printed | `7c0d5ca306f5b56492a40bef04ba2591d2fddc4db2cac3394d6825d04a8c39ee` |
| `results/conformal_percell.csv` | 44 | prognostics/18_*.py | Paper A Sec. 4.5, Table S8 | `00020f02694301fd5632423e5fcf66bf44622dbee595569def7754d93187247d` |
| `results/conformal_summary.csv` | 15 | prognostics/18_*.py | Paper A Table 4 / Fig. S1 | `2a043e937c5a62b751f7121820e92eb8b36ab4ea740e3164e971b6a5e4eeb366` |
| `results/cost_summary.json` |  | maintenance_policy/decision_layer/23_cost_analysis.py | Paper B cost summary | `f3d6098d9dc6e66f60571e2c676dcfdc3fcc313065fe120706ac766bf4dc9a66` |
| `results/cost_twosided.csv` | 4 | maintenance_policy/decision_layer/23_cost_analysis.py | Paper B Table 2 | `de12c553c0d1531d0a749d71f8cb1155ace1a49b8bb14e3dadada16d77f6e5e8` |
| `results/decision_optimal_policy.csv` | 6 | maintenance_policy/decision_layer/20_decision_framework.py | Paper B recommended operating point | `0b526777fe695001b372682dcdae7e38dacba156d8e877bc3b3e6111dbee1f23` |
| `results/decision_summary.json` |  | maintenance_policy/decision_layer/22_sensitivity_and_leadtime.py | Paper B decision summary | `4e963aa514538d74bdf2b8be5d3169168f6a4052fdb8bb2bde704f65465c960f` |
| `results/decision_sweep.csv` | 54 | maintenance_policy/decision_layer/20_decision_framework.py | Paper B Table 1 / Fig. 1 | `05a8291b046a73e9070b044f5abc79939a757893c8bdda1ce22d236aff1b8f94` |
| `results/fleet_summary.csv` | 22 | prognostics/02_*.py |  | `0aa7d7b94a7f698dd80904d5f6b5bc545b51774834952dd960dfd5854d65bf9d` |
| `results/fleet_summary_clean.csv` | 22 | prognostics/04_*.py | Paper A Sec. 2.2 | `4e6f79a33a58c6b2b4326c9321433004f4b75246477de43920573f44963ffa99` |
| `results/fleet_table_ch3.csv` | 22 | prognostics/08_*.py | Paper A Table S1 | `6a8932e753c49f37e5620ad548cd13dbf10736d225a53d8a7fa93b77a094887a` |
| `results/gap_table_ch2.csv` | 5 | literature table (hand-compiled) | Paper A Table 1 | `f8467c0353914edbced2dd41665b6051b7121bbc3441f543b1004f17c7b2b9e4` |
| `results/integrity_audit.csv` | 22 | prognostics/03_*.py | Paper A Table S1.1 | `4efb4aff491988891ff551abf21fd018dd900bc7a5af1d5c40633d0fce341ff8` |
| `results/leadtime_percell.csv` | 16 | maintenance_policy/decision_layer/22_sensitivity_and_leadtime.py | Paper B Table S2 | `45275b1453e876bee32233836c623dc85260142ad32128fe914e92b51886a337` |
| `results/lopo_by_cell.csv` | 110 | prognostics/16_*.py | Paper A Table S7(b) | `ca2815d9132a425ad1012715251bd599e4e2a0b9526e7faec532ee5e3794f8b8` |
| `results/lopo_by_horizon.csv` | 5 | prognostics/16_*.py | Paper A Table S7(a) | `f2ef28b4e520bbf3bd3cd4c13c2fb0227aaa76947b3294e06dffd4766f777d75` |
| `results/lopo_by_protocol.csv` | 30 | prognostics/16_*.py | Paper A Table 3 / Fig. 5 | `9ab920afd66e7b2b71f7ff57aecac9b87d48c7006046d28dc89b6f2fa59a3fcc` |
| `results/lopo_cell_groups.csv` | 22 | prognostics/16_*.py | protocol-group membership | `20c7e78a00118d4b70e3ac3e50e55caa87788fcd70555ebd6ef6a6a91439a37b` |
| `results/m1_feat_importance.csv` | 31 | prognostics/09_*.py | Paper A Sec. 4.3 gain importance | `8dda15c48ab9212129729868f9de97587137ece76d5bf2ada1591c1de55cf650` |
| `results/m1_percell_mae.csv` | 110 | prognostics/09_*.py | Paper A per-cell baseline MAE | `33a7d0bcd80ac5e92712fbee6ec0cb9cac7490b854cc518e686be14a217e8a62` |
| `results/m1_seed_sweep_summary.csv` | 5 | prognostics/10_*.py |  | `fd3a45a26651d36126cee1eb4f7c398fb4c4867a758e80b8529c321daadabc5b` |
| `results/m1_soh_anchor_check.csv` | 22 | prognostics/09_*.py | Paper A Sec. 2.4 leakage check | `29aa9f71a27d3de962e046d0820435fd73bcf8371a641c2fa70cfcf469df6c77` |
| `results/modeling_dataset.parquet` | 20938 | prognostics/07_*.py | the per-mission modelling table (20,938 × 41) — Paper A Table S2 | `b4efb13f2dbe7071ab686ea9cfb8833ae818279a126b97fd720090b54992ffb1` |
| `results/modeling_dataset_plus.parquet` | 20938 | prognostics/07_build_dataset.py (+ anchors) | modelling table with health anchors — input of the decision layer | `7ce2def3fe1a391336507c05549e7214e3d0fb9df63cfe1a25acb72d4606470f` |
| `results/paircell_mae.csv` | 330 | prognostics/14_*.py | Paper A Fig. 3(b) per-cell MAE at k = 10 | `ba9af88f2a2ce63915373cef04cc40233beaba00ed386936fecc792a1c5d3959` |
| `results/protocol_groups.csv` | 22 | fig2_fleet_vmin_by_group.py | Paper A Fig. 2 grouping | `dd0629b53d6b92f7ea58410bd7ede33f22eeaf885d3ad2ca290d373bea57920c` |
| `results/ra_loo_threshold.csv` | 22 | maintenance_policy/decision_layer/21_threshold_loo_selection.py | Paper B out-of-sample threshold selection | `ea75154d3ba657069cef0b433aad7ebd7c9904f782dcf874c781c0af7fe8a4eb` |
| `results/residual_xgb_results.csv` | 5 | prognostics/15_*.py | Paper A Table 2 (residual vs absolute XGBoost) | `77a064b2d546aac25d05533f1a07270d904876544ab4a499b253b6033b857690` |
| `results/rnn_seed_summary.csv` | 10 | prognostics/13_*.py | Paper A Table 2 (GRU/LSTM, 3-seed mean ± sd) | `4caf06f4858d4f2bc8d2141f07aa6c0699952dc7ed3af7caa2cc2aec3b086755` |
| `results/rul_alarm_summary.csv` | 18 | prognostics/19_*.py | Paper A Fig. 6 / Sec. 4.6 | `33df55c6deb15d27cae0e3ec03cb1a0c2a8bd21c490439e0f4ce005c902e7261` |
| `results/rul_percell_k25_thr255.csv` | 44 | prognostics/19_*.py | Paper A Fig. 6 per-cell advance warning | `40bbaf452b4d78557bec281d67c274d2074238ca18a47295f86e21f8f42362ca` |
| `results/seqmodel_preds.parquet` | 286893 | prognostics/12_*.py | LOCO predictions of every model (source of forecasts/) | `945b5f610aeffb57b75106ea1e501009fe60dd6b5e24ab24994e720c01b8f0ec` |
| `results/seqmodel_results.csv` | 20 | prognostics/12_*.py | Paper A Table 2 (sequence models, seed 0, LOCO) | `2ebb65b5352b51a07484b98d407fbf6882d59ff6b4e8ebfcafb4891c60a244aa` |
| `results/shap_importance_k25.csv` | 31 | prognostics/17_*.py | Paper A Sec. 4.3 TreeSHAP attribution (k = 25) | `c342e3b834c22f8bd97c800b1d7a39c248f334f8873c2295b11cd392f3a12a66` |
| `results/threshold_sensitivity.csv` | 6 | maintenance_policy/decision_layer/22_sensitivity_and_leadtime.py | Paper B Table 3 | `ba8774be88f91f7984fa8e7add5e2a481b0226cd662ad472e000561e964b8a8e` |
| `forecasts/forecasts.csv` | 95631 | build_forecasts.py | Paper B input: LOCO forecasts of landing Vmin for every (cell, anchor, horizon) | `8260b73c29aa86a0f346fe568c57d5e43aee6239a5dbf9257dab50387115cd43` |
| `forecasts/forecasts.parquet` | 95631 | build_forecasts.py | same as forecasts.csv, columnar | `ab87c5127e3121accd664f1b260bacad5d51af271c5e0f3eb6b9d8068c316f8f` |
| `forecasts/forecasts_README.json` |  |  |  | `c6c9d335bc331600b2ae19c937aef93d4847b0c79f58a55735d15e8049dcb8b4` |
| `figures/ch42_fig1_model_comparison.pdf` |  | prognostics/24_fig_model_comparison.py | Paper A Fig. 3 | `fd257c591beb3fadcc4f3a9a0abddfdf8d3fbe4a05becc78ea5458f649ea7f35` |
| `figures/ch42_fig1_model_comparison.png` |  | prognostics/24_fig_model_comparison.py | Paper A Fig. 3 | `e915244064d80ec31d7d46fd300a122cb7de7d4dd6baf577360b4d878440af15` |
| `figures/ch42_fig2_vah07_case.pdf` |  | prognostics/24_fig_model_comparison.py | Paper A Fig. 4 | `793c23cd4695f1408d98d553ad1aad633765b5c66dd7e5ed449f648ebcc7d4d7` |
| `figures/ch42_fig2_vah07_case.png` |  | prognostics/24_fig_model_comparison.py | Paper A Fig. 4 | `db0ceb4657f28babe181ea3d5b662577fd9d524aec2b6452dd2e574040ee6a62` |
| `figures/ch43_alarm_leadtime.pdf` |  | prognostics/19_functional_rul.py | Paper A Fig. 6 | `abefe844d95974bc9b99a58fd4c205e32cef5014d464b8fbd0085222442b6f03` |
| `figures/ch43_alarm_leadtime.png` |  | prognostics/19_functional_rul.py | Paper A Fig. 6 | `fb961448e41aa47a265d79fd1ffca664fa6dc6bc582d6569231d99b28aebe6a6` |
| `figures/ch45_lopo_by_protocol.pdf` |  | prognostics/25_fig_lopo_and_conformal.py | Paper A Fig. 5 | `12b8077028517b10abf9bc8f8d0a798c0080732988d80c1d40d314cf3a4ff075` |
| `figures/ch45_lopo_by_protocol.png` |  | prognostics/25_fig_lopo_and_conformal.py | Paper A Fig. 5 | `82cffacd2d8907313bef925067b55793913a9123bb8a91f975b93789ef3b42eb` |
| `figures/paperA_fig1_vah01_mission_cycle.pdf` |  | prognostics/fig1_vah01_mission_cycle.py | Paper A Fig. 1 | `87c0930abdbc7cbf5d43d3c88ca4a0628b4cf9fc426f11122b8ecf90ab2a744b` |
| `figures/paperA_fig1_vah01_mission_cycle.png` |  | prognostics/fig1_vah01_mission_cycle.py | Paper A Fig. 1 | `4e830aedb331bcf8d0f39b7544da9568648c9b67266cb7f7e30677ab2d69bef9` |
| `figures/paperA_fig2_fleet_vmin_by_group.pdf` |  | prognostics/fig2_fleet_vmin_by_group.py | Paper A Fig. 2 | `8cf88ac4d2a31234472a0a59e8a707f04ea3cc1f9a5e062e46b0c377ec36e2b5` |
| `figures/paperA_fig2_fleet_vmin_by_group.png` |  | prognostics/fig2_fleet_vmin_by_group.py | Paper A Fig. 2 | `916d2ac3ee372379b7c9924f10e143120ce4776f1be809806f2f4ce08e0eda3c` |
| `figures/paperA_figS1_conformal_calibration.pdf` |  | prognostics/figS1_conformal_calibration.py | Paper A Fig. S1 | `2b97356b39001cfd3c03d1ef7afe1cb4fb5886a232d024b3b31aadff4f2a4139` |
| `figures/paperA_figS1_conformal_calibration.png` |  | prognostics/figS1_conformal_calibration.py | Paper A Fig. S1 | `4b3b4caa55937f44bd2f02dd64375226e46266f5f40284e6921de21adf986b1e` |

## maintenance_policy/results

| File | Rows | Produced by | Cited in | SHA-256 |
|---|---|---|---|---|
| `maintenance_policy/results/TABLE_cost_sensitivity.csv` | 32 | maintenance_policy/run_paperB.py | superseded by the 3-seed table | `ef7404b5e6144538f1042c2bcf296db5d9b50f00fa5b407d95dbb83c7c58d652` |
| `maintenance_policy/results/TABLE_policy_vs_sigma_3seed.csv` | 60 | maintenance_policy/run_paperB.py | Paper B Tables 5–6, Fig. 3 | `77308e63cabe463fa9f409eb7e4afb36a2be3b4e1211e23cfb9178b5fc8f7f8e` |
| `maintenance_policy/results/config_full_gru_cf100_cfa10_d0.json` |  | maintenance_policy/run_paperB.py |  | `74605829d283f0bb98ee908ec02af65b782622a3345f1c5100c2ec8a22eae6a3` |
| `maintenance_policy/results/config_full_gru_cf100_cfa10_d10_fqi.json` |  | maintenance_policy/run_paperB.py |  | `b2ac73c55b7f230582ab5ea6698865720b2f8f7af43d5d1725d8337c2df471c4` |
| `maintenance_policy/results/config_nolearn_gru_cf1000_cfa10_d10_fqi.json` |  | maintenance_policy/run_paperB.py |  | `cd6c476950dd6a4bf85e479cfb94b46ff84d98ebef8858e2bec816f634ed22fa` |
| `maintenance_policy/results/config_nolearn_gru_cf500_cfa10_d10_fqi.json` |  | maintenance_policy/run_paperB.py |  | `27059c18cc5efaab1ed80e44bde8a074c9a160b545deda621db913a29c468cd6` |
| `maintenance_policy/results/config_quick_gru_cf1000_cfa10_d10_fqi.json` |  | maintenance_policy/run_paperB.py |  | `ec86fbb5ec451f24903de0ba289f4a4ce266c8040208472ce10614f04af405a5` |
| `maintenance_policy/results/config_quick_gru_cf100_cfa10_d0_fqi.json` |  | maintenance_policy/run_paperB.py |  | `f920d452db197e89f7f7654071c972fad23a3f82a4d8c92373f173cb0d53557e` |
| `maintenance_policy/results/config_quick_gru_cf100_cfa10_d10_ppo.json` |  | maintenance_policy/run_paperB.py |  | `58fa8c665afcc254a59fdffba9f5fefb167be865454a45374ad57d6e0370f083` |
| `maintenance_policy/results/config_quick_gru_cf100_cfa50_d10_fqi.json` |  | maintenance_policy/run_paperB.py |  | `43ef3bae0d95aaa9186a7af91064faa2bbbbfb5380b74d2fcf738b60ce6726c0` |
| `maintenance_policy/results/config_quick_gru_cf500_cfa10_d10_fqi.json` |  | maintenance_policy/run_paperB.py |  | `aa3141d595676a1cbaf295f2196fbddea5cf7d1b54e050abaa1aeb222c7929d3` |
| `maintenance_policy/results/paperB_fig1_operating_curve.pdf` |  | maintenance_policy/fig1_operating_curve.py | Paper B Fig. 1 | `905dec37b05f338052bf5e1b3bf6e84b83a1aff63ad410a909fa71577c6d8aad` |
| `maintenance_policy/results/paperB_fig1_operating_curve.png` |  | maintenance_policy/fig1_operating_curve.py | Paper B Fig. 1 | `31c07512a5c6b2bb87b884711206bf8ada7848f0d8e920f4674bee97a0a9b458` |
| `maintenance_policy/results/paperB_fig3_cost_vs_sigma.pdf` |  | maintenance_policy/make_figs_paperB.py | Paper B Fig. 3 | `a6597a0c9c9514df707475b859bb92d356e4e980d84f356f34140a7f59db3a1c` |
| `maintenance_policy/results/paperB_fig3_cost_vs_sigma.png` |  | maintenance_policy/make_figs_paperB.py | Paper B Fig. 3 | `92ee0761c7a8cf92ac31890611435d763e737941e6eb133225c17811855c6286` |
| `maintenance_policy/results/paperB_fig4_percell_lead.pdf` |  | maintenance_policy/make_figs_paperB.py | Paper B Fig. 4 | `ebc684afe4e1a72e5ad2ce82c3b96f3935c22d68931c0503719f15276a875da6` |
| `maintenance_policy/results/paperB_fig4_percell_lead.png` |  | maintenance_policy/make_figs_paperB.py | Paper B Fig. 4 | `18a8153c7ccfab3c1d048ae51c4d94f99a6ba183a0c968a801c0da8d0fe76709` |
| `maintenance_policy/results/percell_full_gru_cf100_cfa10_d0.csv` | 114 | maintenance_policy/run_paperB.py |  | `ad0c6b8e77a9ccfa07bb245bdc6a4b5f1399d0f7f185651abe264daaf9f8f2d8` |
| `maintenance_policy/results/percell_full_gru_cf100_cfa10_d10_fqi.csv` | 616 | maintenance_policy/run_paperB.py |  | `de129824c30c9996f6b6b3072b5fb986a253f8e3be57dede90fad507b421bc1c` |
| `maintenance_policy/results/percell_nolearn_gru_cf1000_cfa10_d10_fqi.csv` | 352 | maintenance_policy/run_paperB.py |  | `d64b6ec1407bb8b1586147c681ddfbdb36c836a096654de9992b0f152ef04b31` |
| `maintenance_policy/results/percell_nolearn_gru_cf500_cfa10_d10_fqi.csv` | 352 | maintenance_policy/run_paperB.py |  | `b37863c026523ad5dbcb8558949aaa3c5f7f585bab16c23579ca80a16a7afecd` |
| `maintenance_policy/results/percell_quick_gru_cf1000_cfa10_d10_fqi.csv` | 616 | maintenance_policy/run_paperB.py |  | `c10bdf2f9f79330d08ee7d6c4b732150c7d9fe8100c1fb7a025f287a6d0054e8` |
| `maintenance_policy/results/percell_quick_gru_cf100_cfa10_d0_fqi.csv` | 220 | maintenance_policy/run_paperB.py |  | `a6a09fe42c11c8ca6e8fc1f209976b514a2a466164ae348abc4602b57ce1f3c3` |
| `maintenance_policy/results/percell_quick_gru_cf100_cfa10_d10_ppo.csv` | 220 | maintenance_policy/run_paperB.py |  | `a6a5b3b03f5d60028da30143e29579c34e81053ab3082740785a45ed3bad6f10` |
| `maintenance_policy/results/percell_quick_gru_cf100_cfa50_d10_fqi.csv` | 440 | maintenance_policy/run_paperB.py |  | `dabe925035a8f8646eddca9bca2c8150ef752841922ea1c2067df4a9c1bec013` |
| `maintenance_policy/results/percell_quick_gru_cf500_cfa10_d10_fqi.csv` | 616 | maintenance_policy/run_paperB.py |  | `ed3eb6de8500314da53b892447e29e09ee0295080d70726fa4c1e659063b6e73` |
| `maintenance_policy/results/summary_full_gru_cf100_cfa10_d10_fqi.csv` | 28 | maintenance_policy/run_paperB.py |  | `bd8338f5cf7cd708a0853d97fdd7d950c7355a55adbef6abfa677d10bd52ea8e` |
| `maintenance_policy/results/summary_nolearn_gru_cf1000_cfa10_d10_fqi.csv` | 16 | maintenance_policy/run_paperB.py |  | `216e94b1b5d252ada863b5f240559ab2efe18c242cb2d0206d1b018ea1f50e07` |
| `maintenance_policy/results/summary_nolearn_gru_cf500_cfa10_d10_fqi.csv` | 16 | maintenance_policy/run_paperB.py |  | `fa647a35ee0cf4ba84adb6ff4c4269a76fc8fdeddad4283304b95e6f621c65e8` |
| `maintenance_policy/results/summary_quick_gru_cf1000_cfa10_d10_fqi.csv` | 28 | maintenance_policy/run_paperB.py |  | `c3b09b6b3b843fe2d597b1f048337fd7a63b1fcb5623fbe47dc0b5d00e1559e5` |
| `maintenance_policy/results/summary_quick_gru_cf100_cfa10_d0_fqi.csv` | 10 | maintenance_policy/run_paperB.py |  | `3fcddee1c3ade024f3a93a9439344edede7cd61d07786ccba6b58d230ced154b` |
| `maintenance_policy/results/summary_quick_gru_cf100_cfa10_d10_ppo.csv` | 10 | maintenance_policy/run_paperB.py |  | `885b138dc8f76e44d6fe61b4172a92f887bbaa47fa0b20b465fecb2cdf8027e2` |
| `maintenance_policy/results/summary_quick_gru_cf100_cfa50_d10_fqi.csv` | 20 | maintenance_policy/run_paperB.py |  | `1a773bd80771f77932457a77d533db06b092691306634d2a26cf99793148e752` |
| `maintenance_policy/results/summary_quick_gru_cf500_cfa10_d10_fqi.csv` | 28 | maintenance_policy/run_paperB.py |  | `c0a978b1ea4ec32bc488922e726823de1384c01eb7d606c3dad4b4ced3071cc0` |
