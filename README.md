# respiratory-audio-collection-conditions

Code, aggregate results and protocol documents for the article

> Özgür Polat L, Polat O, Topaloğlu D. Evaluating data leakage and confounding by collection conditions in respiratory audio models for asthma and chronic lung disease. Health Information Science and Systems (submitted).

Authors: Leyla Özgür Polat, Olcay Polat, Duygu Topaloğlu (Pamukkale University, Denizli, Türkiye).

Repository: https://github.com/lozgurpau/respiratory-audio-collection-conditions

The analyses examine data leakage and confounding by collection conditions in two datasets. In AIRS, the dataset of DIY Healthcare Private Limited distributed through the Medical Sound Classification Challenge on Kaggle, the conditions are the collection blocks of the training and test files, placeholder values among the provided embeddings and block-specific missing questionnaire values; the models classify healthy participants, asthma and COPD from questionnaire and audio data. In Coswara, the conditions are recording period, location and the coding of smoking status; the models classify healthy controls, asthma and chronic lung disease from demographic and audio data. The repository also contains the transfer of models trained on AIRS to the Coswara cohort.

## Contents

| Location | Content |
|---|---|
| `*.py` (root) | analysis scripts, including the post hoc analyses (`ph_*.py`); see *Running the analyses* and *Scripts and result files* |
| `results/` | aggregate result tables behind the tables, figures and text of the article; the log of the evaluations on the independent AIRS test set with SHA-256 hashes (`test_set_evaluation_log.csv`); the test-set scores returned by the data provider (`test_set_scores_reported.csv`) |
| `tables/` | table panels rebuilt by `reproduce_tables.py` from `results/` (one CSV file per panel, named after its table in the article or Online Resource 1, and `tables.md`) |
| `docs/` | English translations of the protocol for the test-set evaluations, the three analysis plans (`prespecification_v1.md` to `prespecification_v3.md`) and the deviation record; the analysis rules and deviation record of the Coswara leakage-risk analyses; provenance tables for scripts, documents, file names and result files; `design_codes.csv` with the meaning of the model codes |
| `requirements/` | package versions of the three Python environments |
| `verification/` | records of the reproduction checks, reference SHA-256 values of the output files, `check_outputs.py` and a helper that splits the prespecified Coswara folds over several processes |

The repository contains code, documentation and aggregate results only. It contains no AIRS or Coswara data: no audio, questionnaire records, embeddings, model weights, fold files, out-of-fold or test-set predictions, prediction files and no file with participant identifiers. The pipeline writes such files locally (`data/`, `features/`, `models/`, `figures/` and the participant-level files listed in `.gitignore`); they are not part of version control.

## Data and permission

**AIRS.** The AIRS data are used with written permission from DIY Healthcare for the publication of results. They are not redistributed here and must be obtained from the provider under its terms. The provider distributes them to registered Kaggle users who accept the rules of the Medical Sound Classification Challenge (`kaggle competitions download -c airs-ai-in-respiratory-sounds`). Unpack the archive into `data/airs/`:

```
data/airs/train.csv
data/airs/test.csv
data/airs/sounds/sounds/<candidateID>/cough.wav, vowel.wav, emb_cough.json, emb_vowel.json, cough-opera.npy, vowel-opera.npy
```

`audit_recordings.py` optionally reads the prediction file of the baseline notebook distributed with the dataset as `results/host_starter_submission.csv`; without it, the descriptive columns on these predictions stay empty.

**Coswara.** The Coswara data of the Indian Institute of Science are available from https://github.com/iiscleap/Coswara-Data under the Creative Commons Attribution 4.0 licence (CC BY 4.0). `prepare_coswara.py download` fetches the archive parts, metadata and annotation files (about 13 GB), and `prepare_coswara.py extract` writes the six recordings and the metadata file of every participant to `extracted/<id>/`. The default folder is `data/coswara/`; the environment variable `AIRS_COSWARA_DIR` selects another one. `cos_common.py` reads `combined_data.csv` from the same folder.

**YAMNet.** TensorFlow 2 saved model, version 1 (Kaggle Models, `google/yamnet`; archive `yamnet-tensorflow2-yamnet-v1.tar.gz`), unpacked into `data/yamnet/` so that `data/yamnet/saved_model.pb` exists.

**Pretrained models.** `extract_features.py download` stores the TabPFN v2 classifier checkpoint (`Prior-Labs/TabPFN-v2-clf`) and the audio models `microsoft/wavlm-base-plus`, `MIT/ast-finetuned-audioset-10-10-0.4593`, `openai/whisper-base` and `laion/clap-htsat-unfused` from Hugging Face in `models/`.

## Environments

The analyses ran on Windows 11 (24-core CPU, no GPU) in three conda environments with Python 3.11.18. The requirement files list every installed package with its version (`pip list --format=freeze`).

| Name used below | Requirements | Main packages | Used for |
|---|---|---|---|
| base | `requirements/requirements_base.txt` | pandas 2.3.3, numpy 2.4.6, scikit-learn 1.9.1, matplotlib 3.11.2 | tables, figures, Coswara checks, benchmark, Coswara download |
| ml | `requirements/requirements_ml.txt` | TensorFlow (CPU) 2.21.0, soundfile, soxr, XGBoost 3.2.0, CatBoost 1.2.10 | recording checks, YAMNet features, Coswara cohort, single-split approximation |
| torch | `requirements/requirements_torch.txt` | PyTorch 2.15.0 (CPU), TabPFN 10.0.0, transformers 5.23.0, XGBoost 3.2.0, CatBoost 1.2.10 | foundation-model embeddings, all TabPFN-based models and leakage checks |

Example: `conda create -n airs-torch python=3.11`, then `pip install -r requirements/requirements_torch.txt --extra-index-url https://download.pytorch.org/whl/cpu`.

`requirements/requirements_base.txt` lists CatBoost 1.2.5, which was installed in that environment but is not used by any step run there; with numpy 2.4.6 it does not import ("numpy.dtype size changed"). All CatBoost models were fitted with CatBoost 1.2.10 in the environments 'ml' and 'torch'.

The column *Packages* of the table below gives the minimal set for each step. C = numpy, pandas, scipy, scikit-learn. B = C plus xgboost and catboost (imported by `sl_core.py`). T = B plus torch, tabpfn, joblib and threadpoolctl, with the TabPFN checkpoint in `models/`. The scripts that read stored fold files (`ana_*.py`, `audit_models.py`, `hidden_test_summaries.py`) import xgboost and catboost but do not fit TabPFN; `ana_pair_contrasts.py`, `ana_block_contrasts.py` and `ana_negctrl_nocold.py` reproduced their stored outputs in the environment 'ml', which has neither PyTorch nor TabPFN.

## Running the analyses

All commands run from the repository root. Many model scripts read their settings from global variables, as in the original runs inside a Python session. `run_script.py` executes such a script with the listed settings (`python run_script.py exp_sl.py MODE=cos_cv NJ=20`). Scripts write tables to `results/`, fold files and embeddings to `features/`, and `airs_exclusions_proposed.csv` and `coswara_cohort.csv` to the root. Folds and files already on disk are reused by the restartable scripts. NJ sets the number of parallel workers; every fold is seeded, so NJ does not change the results.

| Step | Environment | Packages | Command |
|---|---|---|---|
| 1. Recording checks and exclusion list | ml | numpy, pandas, soundfile | `python audit_recordings.py` |
| 2. Coswara data | base | standard library | `python prepare_coswara.py download`, then `python prepare_coswara.py extract` |
| 3. Coswara cohort | ml | numpy, pandas, soundfile | `python coswara_cohort.py` |
| 4. YAMNet features | ml | C, soundfile, soxr, tensorflow | `python extract_features.py yamnet` |
| 5. Pretrained models and embeddings | torch | numpy, pandas, soundfile, soxr, torch, transformers, huggingface_hub | `python extract_features.py download`, then `python extract_features.py foundation` (or one process per model: `python extract_features.py foundation wavlm`, and so on for `ast`, `whisper` and `clap`) |
| 6. Prespecified super learner (analysis plan, version 2) | torch | T | `python run_script.py exp_sl.py MODE=airs_cv NJ=20`; `MODE=airs_test`; `MODE=cos_cv NJ=20` (or `python verification/run_cos_primary_folds.py K/N` in N processes); `MODE=transport TAB=A`; `MODE=transport TAB=A DOMAIN_STD=True`; `MODE=transport TAB=AG` |
| 7. Coswara cross-validation tables | torch | C | `python sl_coswara_tables.py` |
| 8. Coswara follow-up runs | torch | T | `python coswara_followup_runs.py` |
| 9. Coswara checks | base | C | `python coswara_checks.py` |
| 10. Analysis plan, version 3, and first evaluated model (G01) | torch | T | `python run_script.py exp_v3.py MODE=v2ref NJ=20`; `MODE=cv NJ=22`; `MODE=test` |
| 11. Stage A (writes G02 to G07) | torch | T | `python run_script.py exp_v4.py NJ=20` |
| 12. Cross-validation tables of v3 and stage A | base | C | `python cv_tables_v3_v4.py` |
| 13. Provided embeddings and collection blocks | torch | numpy, pandas | `python audit_embeddings.py` |
| 14. Stage B | torch | T; `ana_v5.py`: B | `python run_script.py exp_v5.py NJ=22`; `python run_script.py ana_v5.py` |
| 15. Prediction files G01 and G09 to G17 | torch | T | `python write_submissions.py G01 B` |
| 16. Stage C | torch | T; `ana_v6.py`: B | `python run_script.py exp_v6.py NJ=22`; `python run_script.py ana_v6.py RUN=True NR=200 NJ=20`; `python write_submissions.py C` |
| 17. Recording checks, second run (adds the G01 predictions) | ml | numpy, pandas, soundfile | `python audit_recordings.py` |
| 18. Leakage-controlled models with coldPresent (strict line S) | torch | T; `ana_s.py`, `ana_dq.py`: B | `python run_script.py exp_s.py NJ=22`; `python run_script.py ana_s.py`; `python write_submissions.py S`; `python run_script.py exp_dq.py NJ=12`; `python run_script.py ana_dq.py` |
| 19. Leakage-controlled models without coldPresent (line S0) and post hoc analyses | torch | T; `ana_open.py`, `ana_s0_extra.py`: B | `python run_script.py exp_s0.py NJ=12 --single-thread`; `python run_script.py ana_open.py`; `python write_submissions.py S0`; `python run_script.py ana_s0_extra.py OUT=results NJ=6` |
| 20. Out-of-fold probabilities for the benchmark and Figure S3 | base | numpy | `python -c "import pickle, numpy as np; P = pickle.load(open('results/s0_ext_oof.pkl', 'rb')); np.savez_compressed('features/s0_ext_oof.npz', **P)"` |
| 21. Benchmark of single learners, experts and designs | base | C | `python run_script.py ana_benchmark.py OUT=results OOF=features/s0_ext_oof.npz` |
| 22. Paired differences within collection blocks and of matched model pairs | torch | B | `python run_script.py ana_block_contrasts.py`; `python run_script.py ana_pair_contrasts.py` |
| 23. Block identification within classes; post hoc repetition without coldPresent | torch | B | `python run_script.py ana_negctrl.py OUT=results`; `python run_script.py ana_negctrl_nocold.py` |
| 24. Non-clinical signals and placeholder information in line N | torch | B | `python audit_models.py` |
| 25. Embedding identity | base | numpy, pandas | `python embedding_identity_audit.py` |
| 26. Test-set summaries | torch | B | `python hidden_test_summaries.py` |
| 27. Single-split approximation | ml | B | `python exp_rashid.py results/rashid_replication_splits.csv xgb,cat 200 18` |
| 28. Endpoint V1 of analysis plan version 3; counts of missing inputs | torch | C; `ana_missing_inputs.py`: B | `python run_script.py ana_v3_endpoint.py`; `python run_script.py ana_missing_inputs.py` |
| 29. Table panels; Figures S1, S2, S4 and S5 | base | numpy, pandas, matplotlib | `python reproduce_tables.py`; `python make_figures.py` |
| 30. Coswara leakage-risk fold builds (after steps 3 to 9) | torch | T | `python run_cos_builds.py prim_a year_a prim_b year_b prim_c year_c bin_pre bin_nocluster bin_matched bin_matched_quarter` (add `--folds=K/N` to split the 500 builds over N processes) |
| 31. Coswara leakage-risk analyses | base; torch for the last two | C | `python run_script.py ana_cos_period_did.py`; `python run_script.py ana_cos_matched.py`; `python run_script.py ana_cos_negctrl.py`; `python run_script.py ana_cos_leak_checks.py` |
| 32. Figures 3 and 4 (Coswara) | base | C, matplotlib | `python make_figures_coswara.py` |
| 33. Post hoc checks of the AIRS folds and files | torch (first command), base | B; numpy, pandas | `python run_script.py ana_airs_fold_checks.py`; `python run_script.py ana_unusable_oof.py`; `python run_script.py ana_block_order.py` |
| 34. Fold fits of the post hoc analyses (after steps 14 and 19) | torch | T | `python ph_folds.py --configs s0blk,cold0,s0,wbB` (start the same command in several processes to share the 100 fold fits; `--worker K` labels the log lines of each process) |
| 35. Block identification within classes with bootstrap intervals (after step 23) | torch | B | `python ph_negctrl_ci.py` |
| 36. Collection-block indicator in line S0 (after steps 22 and 34) | torch | T | `python ph_block_indicator.py` |
| 37. Held-out-block test for coldPresent with identical seeds (after steps 18 and 34) | torch | T | `python ph_heldout_cold.py` |
| 38. Questionnaire model, main model and residual fusion within block B (after step 34) | torch | T | `python ph_within_blockB.py` |
| 39. Figures 1, 2 and S3 (after steps 20, 22 and 35) | base | numpy, pandas, matplotlib | `python ph_figures.py` |

Step 20: `ana_s0_extra.py` (step 19) writes `results/s0_ext_oof.pkl`, and step 20 converts it to `features/s0_ext_oof.npz`. Both files hold out-of-fold probabilities for the AIRS training participants. They are therefore not part of the repository and are created locally by steps 19 and 20; `docs/results_provenance.csv` records the SHA-256 of the npz file of the analyses.

Step 29: `reproduce_tables.py` also reads the result files of steps 31, 33 and 35 to 38, the local participant-level files listed under *Article items* and, for Table 4, `combined_data.csv` of the Coswara folder. When the whole pipeline is regenerated, run it after step 38. A panel whose inputs are missing is skipped with a message; Table S6a needs the local file `results/coswara_cohort_candidates.csv`, which `coswara_cohort.py` writes and which is not part of the repository.

Steps 34 to 39 are the post hoc analyses of the collection blocks. `ph_folds.py` writes one file per fold to `features/ph_<config>/` and claims a fold by creating its lock file; a fold that fails releases its lock, whereas a lock left by an interrupted process blocks its fold until the lock file is deleted. `ph_negctrl_ci.py` writes the out-of-fold scores to `features/ph_negctrl_oof.npz`. These files are participant-level and stay local. `ph_figures.py` skips Figures 1 and S3 when the AIRS csv files, `results/provided_embedding_audit.csv` or `features/s0_ext_oof.npz` are absent; Figure 2 needs only result files of the repository.

`exp_confirm.py` is the confirmation run of analysis plan version 1 (`docs/prespecification_v1.md`); its primary result is recorded in `docs/prespecification_v2.md`.

Runtimes measured in the verification runs are given in the docstrings of the converted scripts and in `verification/README.md`. For the post hoc steps, `results/posthoc_run_times.csv` records the runtimes of the original runs on 24 logical cores: the 100 fold fits of step 34 ran in 20 single-threaded worker processes and finished 909 s after launch (per fold 247 to 339 s for s0blk, 235 to 326 s for s0, 45 to 61 s for cold0 and 75 to 196 s for wbB); steps 35 to 39 took 29 s, 7 s, 479 s, 5 s and 2.4 s.

## Scripts and result files

| Analysis | Scripts | Files in `results/` |
|---|---|---|
| AIRS recording checks | `audit_recordings.py` | `audio_availability_by_label.csv` |
| AIRS provided embeddings, collection blocks and file order | `audit_embeddings.py`, `embedding_identity_audit.py` | `block_composition.csv`, `placeholder_vectors.csv`, `placeholder_by_label.csv`, `file_order_audit.csv`, `s6_embedding_identity_audit.csv` |
| AIRS non-clinical signals; placeholder information in line N | `audit_models.py` | `nonclinical_signal_audit.csv`, `n_line_missingness_leak.csv` |
| Analysis plan version 3 and stage A | `exp_v3.py`, `exp_v4.py`, `cv_tables_v3_v4.py`, `ana_v3_endpoint.py` | `v3_airs_cv_table.csv`, `v4_roundA_cv.csv`, `v3_primary_endpoint.csv` |
| Stages B and C | `exp_v5.py`, `ana_v5.py`, `exp_v6.py`, `ana_v6.py` | `v5_cv_table.csv`, `v5_cv_contrasts.csv`, `v6_cv_table.csv` |
| Leakage-controlled models with coldPresent (line S) | `exp_s.py`, `ana_s.py`, `exp_dq.py`, `ana_dq.py` | `s_cv_table.csv`, `s_cv_contrasts.csv`, `s_lbo_table.csv`, `s_main_model.csv`, `s_lbo_nocold_table.csv`, `s_dq_calibration.csv`, `s_dq_conformal.csv`, `s_dq_conformal_by_block.csv`, `s_dq_conformal_contrasts.csv`, `s_dq_reliability.csv`, `s_dq_selective.csv` |
| Leakage-controlled models without coldPresent (line S0) | `exp_s0.py`, `ana_open.py`, `ana_s0_extra.py`, `ana_benchmark.py` | `s0_cv_table.csv`, `s0_cv_contrasts.csv`, `s0_calibration.csv`, `open_conformal.csv`, `open_conformal_contrasts.csv`, `open_conformal_by_block.csv`, `open_newsite_conformal.csv`, `s0_cv_table_ext.csv`, `s0_cv_contrasts_ext.csv`, `s0_benchmark_table.csv` |
| Paired differences within collection blocks and of matched model pairs | `ana_block_contrasts.py`, `ana_pair_contrasts.py` | `s0_block_contrasts.csv`, `pair_cv_contrasts.csv`, `block_adjacency.csv` |
| Block identification within classes | `ana_negctrl.py`, `ana_negctrl_nocold.py` | `block_negative_control.csv`, `block_negative_control_check_fileorder.csv`, `block_negative_control_nocold.csv` |
| Evaluations on the AIRS test set | `exp_v4.py`, `write_submissions.py`, `hidden_test_summaries.py` | `test_set_evaluation_log.csv`, `test_set_scores_reported.csv`, `cv_vs_leaderboard_S.csv`, `s0_disagreement_by_block.csv`; pasted score pages in `docs/hidden_test_scores_pasted_*.txt` |
| Single-split approximation | `exp_rashid.py` | `rashid_replication_splits.csv` |
| Missing inputs (AIRS early fusion; Coswara smoking status) | `ana_missing_inputs.py` | `missing_input_counts.csv` |
| Post hoc checks of the AIRS folds and files | `ana_airs_fold_checks.py`, `ana_unusable_oof.py`, `ana_block_order.py` | `airs_fold_checks.csv`, `unusable_recordings_oof.csv`, `block_order_permutation.csv`, `availability_by_block.csv` |
| Post hoc analyses of the collection blocks | `ph_folds.py`, `ph_negctrl_ci.py`, `ph_block_indicator.py`, `ph_heldout_cold.py`, `ph_within_blockB.py`, `ph_figures.py` | `block_negative_control_ci.csv`, `block_indicator_cv_table.csv`, `block_indicator_contrasts.csv`, `block_indicator_checks.csv`, `heldout_block_coldpresent.csv`, `heldout_block_coldpresent_contrasts.csv`, `heldout_block_checks.csv`, `heldout_block_training_composition.csv`, `within_blockB_table.csv`, `within_blockB_contrasts.csv`; runtimes of the original runs in `posthoc_run_times.csv` |
| Coswara prespecified cross-validation | `coswara_cohort.py`, `exp_sl.py` (MODE cos_cv), `sl_coswara_tables.py` | `sl_coswara_cv_table.csv`, `sl_coswara_cv_contrasts.csv` |
| Coswara recording-period checks, control redraws, within-class period prediction and sensitivity cohorts | `coswara_followup_runs.py`, `coswara_checks.py` | `coswara_period_checks.csv`, `coswara_resample_cohorts.csv`, `coswara_negative_control_period.csv`, `coswara_sensitivity.csv` |
| Coswara leakage-risk analyses (rules: `docs/cos_leak_rules_v1.md`) | `cos_common.py`, `run_cos_builds.py`, `ana_cos_leak_checks.py`, `ana_cos_period_did.py`, `ana_cos_matched.py`, `ana_cos_negctrl.py`, `make_figures_coswara.py` | `cos_leak_checks.csv`, `cos_meta_pairs_similarity.csv`, `cos_runner_check.csv`, `cos_period_did.csv`, `cos_counts_state_period.csv`, `cos_counts_month.csv`, `cos_matched_balance.csv`, `cos_binary_auc.csv`, `cos_negative_control_period_ci.csv`, `cos_smoking_raw_counts.csv` |
| Transfer of models trained on AIRS to Coswara | `exp_sl.py` (MODE transport), `coswara_followup_runs.py`, `coswara_checks.py` | `sl_transport_table_10k.csv`, `transport_contrast.csv`, `sl_transport_secondary.csv` |

`docs/results_provenance.csv` lists every file in `results/` with its producing script, SHA-256 and status. `sl_transport_secondary.csv` holds the secondary transfer analyses written on 14 November 2026 from three fold folders, of which only `sl_transport_primary_A` is kept; no script in the repository rewrites it.

## Article items

The table panels in `tables/` and the figure files carry the numbers of the tables and figures in the article and in Online Resource 1. `verification/tables.csv` and `verification/figures.csv` compare each panel and figure with the article. Files marked *local* are participant-level files written by the pipeline (or source files of the data providers); they are not part of the repository.

| Article item | Content | Result files | Table panels or figure files |
|---|---|---|---|
| Table 1 | AIRS participants and collection blocks | `block_composition.csv`; local: AIRS csv files, `provided_embedding_audit.csv`, `train_audio_state.csv`, `test_audio_state.csv` | `table1a_participants.csv`, `table1b_blocks.csv` |
| Table 2 | Effect of leakage sources on performance in AIRS | `pair_cv_contrasts.csv`, `test_set_scores_reported.csv`, `s_lbo_table.csv`, `s_lbo_nocold_table.csv`, `s0_cv_table.csv` | `table2a_matched_pairs.csv`, `table2b_coldpresent_blocks.csv` |
| Table 3 | Performance of leakage-controlled models without coldPresent in AIRS | `s0_cv_table_ext.csv`, `s0_cv_contrasts_ext.csv`, `s_lbo_nocold_table.csv`, `block_indicator_contrasts.csv`, `within_blockB_table.csv`, `within_blockB_contrasts.csv` | `table3a_performance.csv`, `table3b_differences.csv`, `table3c_held_out_blocks.csv` |
| Table 4 | Coswara participants by group | local: `coswara_cohort.csv`, Coswara `combined_data.csv` | `table4_coswara_participants.csv` |
| Table 5 | Audio gains in Coswara by recording period, matching and smoking coding | `cos_period_did.csv`, `cos_binary_auc.csv` | `table5a_period.csv`, `table5b_asthma_auc.csv`, `table5c_smoking_codings.csv` |
| Table 6 | Transfer of models trained on AIRS to Coswara | `sl_transport_table_10k.csv`, `transport_contrast.csv` | `table6_transfer.csv` |
| Fig. 1 | Structure of the AIRS training and test files | `block_composition.csv`, `block_adjacency.csv`; local: AIRS csv files, `provided_embedding_audit.csv` | `figure1_data_structure` (`ph_figures.py`) |
| Fig. 2 | Identification of block C within diagnostic classes | `block_negative_control.csv`, `block_negative_control_nocold.csv`, `block_negative_control_ci.csv` | `figure2_block_identification` (`ph_figures.py`) |
| Fig. 3 | Recording period and location by group in Coswara | local: `coswara_cohort.csv`, Coswara `combined_data.csv` | `figure3_coswara_collection_structure` (`make_figures_coswara.py`) |
| Fig. 4 | Audio gains and prediction of recording period in Coswara | `cos_period_did.csv`, `cos_binary_auc.csv`, `cos_negative_control_period_ci.csv` | `figure4_coswara_differences` (`make_figures_coswara.py`) |
| Online Resource 1, Table S1 | TRIPOD+AI checklist | none | none |
| Online Resource 1, Tables S2a, S2b | Stages and all 52 evaluations on the test set | `test_set_evaluation_log.csv` | `tableS2a_stages.csv`, `tableS2b_test_set_evaluations.csv`; all columns of the log: `repository_full_evaluation_log.csv` |
| Online Resource 1, Tables S3a, S3b | Tabular learners, audio experts, fusion methods and validation settings | none (settings of the model scripts; model codes in `docs/design_codes.csv`) | none |
| Online Resource 1, Tables S3c to S3e | Strict lines with and without coldPresent; effect of removing coldPresent; all single learners, audio experts and designs | `s0_cv_table.csv`, `s0_cv_contrasts.csv`, `s0_benchmark_table.csv`; note to Table S3e: `unusable_recordings_oof.csv` | `tableS3c_coldpresent.csv`, `tableS3d_coldpresent_effect.csv`, `tableS3e_benchmark.csv` |
| Online Resource 1, Tables S3f to S3k | Prediction sets: class-conditional sets, paired differences, collection blocks, sets calibrated on two blocks, held-out blocks | `open_conformal.csv`, `open_conformal_contrasts.csv`, `open_conformal_by_block.csv`, `s0_block_contrasts.csv`, `open_newsite_conformal.csv` | `tableS3f_class_conditional.csv`, `tableS3g_differences.csv`, `tableS3h_block_differences.csv`, `tableS3i_block_coverage.csv`, `tableS3j_held_out_block_sets.csv`, `tableS3k_held_out_block_shares.csv` |
| Online Resource 1, Tables S3l to S3q | Post hoc analyses: collection-block indicator, block B, held-out block under three handlings of coldPresent | `block_indicator_cv_table.csv`, `block_indicator_contrasts.csv`, `within_blockB_table.csv`, `within_blockB_contrasts.csv`, `heldout_block_coldpresent.csv`, `heldout_block_coldpresent_contrasts.csv`, `heldout_block_training_composition.csv` | `tableS3l_block_indicator.csv`, `tableS3m_block_indicator_differences.csv`, `tableS3n_within_block_b.csv`, `tableS3o_held_out_coldpresent.csv`, `tableS3p_held_out_coldpresent_differences.csv`, `tableS3q_held_out_composition.csv` |
| Online Resource 1, Table S4 | Single stratified 80/20 hold-out splits | `rashid_replication_splits.csv` | `tableS4_single_split.csv` |
| Online Resource 1, Tables S5a to S5f | Identity of the provided embeddings, OPERA similarity, recording descriptors, block identification, non-clinical inputs, file order and availability | `s6_embedding_identity_audit.csv`, `block_negative_control.csv`, `block_negative_control_nocold.csv`, `block_negative_control_ci.csv`, `nonclinical_signal_audit.csv`, `block_order_permutation.csv`, `file_order_audit.csv`, `availability_by_block.csv`; local: AIRS csv files, `provided_embedding_audit.csv`, `recording_metadata.csv` | `tableS5a_identity.csv`, `tableS5b_opera_similarity.csv`, `tableS5c_descriptors.csv`, `tableS5d_block_identification.csv`, `tableS5e_nonclinical.csv`, `tableS5f_file_order.csv` |
| Online Resource 1, Tables S6a to S6c | Coswara participant flow; participants by state, period and month | `cos_counts_state_period.csv`, `cos_counts_month.csv`; local: `coswara_cohort.csv`, `coswara_cohort_candidates.csv` | `tableS6a_participant_flow.csv`, `tableS6b_state_period.csv`, `tableS6c_months.csv` |
| Online Resource 1, Tables S7a to S7d | Coswara model settings and the prespecified selection procedure | `sl_coswara_cv_table.csv` (Table S7d) | `tableS7d_selection_procedure.csv` |
| Online Resource 1, Tables S8a to S8c | Prespecified sensitivity cohorts, control redraws, comparisons within periods | `coswara_sensitivity.csv`, `coswara_resample_cohorts.csv`, `coswara_period_checks.csv` | `tableS8a_sensitivity.csv`, `tableS8b_redraws.csv`, `tableS8c_within_period.csv` |
| Online Resource 1, Tables S9a to S9c | Smoking answers, codings of the smoking variable and their effect | `cos_smoking_raw_counts.csv`, `cos_period_did.csv` | `tableS9a_smoking_answers.csv`, `tableS9c_smoking_codings.csv` |
| Online Resource 1, Tables S10a, S10b | Matched samples and standardised mean differences | `cos_matched_balance.csv`; local: `cos_matching_log.csv`, `cos_matching_log_quarter.csv` | `tableS10a_matched_samples.csv`, `tableS10b_balance.csv` |
| Online Resource 1, Table S11a | Checks of direct leakage (Coswara) | `cos_leak_checks.csv`, `cos_meta_pairs_similarity.csv`, `cos_runner_check.csv` | none |
| Online Resource 1, Table S12 | Prediction of recording period within diagnostic classes | `cos_negative_control_period_ci.csv`, `coswara_negative_control_period.csv` | `tableS12_period_prediction.csv` |
| Online Resource 1, Tables S13a, S13b | Transfer to Coswara: prespecified models; convex combination and secondary analyses | `sl_transport_table_10k.csv`, `sl_transport_secondary.csv` | `tableS13a_transfer.csv`, `tableS13b_secondary_transfer.csv` |
| Online Resource 1, Tables S14a, S14b | Dated analysis plans, protocol and deviation records | `docs/document_provenance.csv`, `docs/cos_leak_rules_v1.md`, `docs/cos_leak_deviations.md` | none |
| Online Resource 1, Figure S1 | Macro-F1 of the 51 models on the two parts of the test set | `test_set_evaluation_log.csv` | `figureS1_test_set_scores` (`make_figures.py`) |
| Online Resource 1, Figure S2 | Cross-validated macro-F1 and logarithmic score of all learners, experts and designs | `s0_benchmark_table.csv` | `figureS2_model_benchmark` (`make_figures.py`) |
| Online Resource 1, Figure S3 | Calibration and prediction sets of the questionnaire model and the main model | `open_conformal.csv`, `open_conformal_contrasts.csv`, `s0_cv_table_ext.csv`; local: `features/s0_ext_oof.npz` | `figureS3_calibration_prediction_sets` (`ph_figures.py`) |
| Online Resource 1, Figure S4 | Coverage of 90% class-conditional sets in the held-out block | `open_newsite_conformal.csv` | `figureS4_held_out_block_coverage` (`make_figures.py`) |
| Online Resource 1, Figure S5 | Hold-out accuracy of 200 random stratified 80/20 splits | `rashid_replication_splits.csv` | `figureS5_single_split_replication` (`make_figures.py`) |
| Article, text of Sections 2.3, 2.8 and 3.1 to 3.4 | Missing inputs (2.3); reproduction of stored predictions by the code of the Coswara leakage analyses (2.8); fold check, recording availability and placeholders by diagnosis (3.1); unusable recordings and test-set summaries (3.3); direct-leakage checks (3.4) | `missing_input_counts.csv`; `cos_runner_check.csv`; `airs_fold_checks.csv`, `audio_availability_by_label.csv`, `placeholder_by_label.csv`; `unusable_recordings_oof.csv`, `cv_vs_leaderboard_S.csv`, `s0_disagreement_by_block.csv`; `cos_leak_checks.csv` | none |
| Online Resource 1, text of Sections S2, S3 and S14 | Correlation of cross-validated and test-set scores, labels changed between G51 and G52 (S2); constant expert output in line N (S3); endpoints of the analysis plans (S14) | `cv_vs_leaderboard_S.csv`, `s0_disagreement_by_block.csv`; `n_line_missingness_leak.csv`; `v3_primary_endpoint.csv`, `sl_coswara_cv_contrasts.csv` | none |

The other files in `results/` record intermediate steps and checks: the cross-validation tables of the model lines evaluated on the test set (`v3_airs_cv_table.csv`, `v4_roundA_cv.csv`, `v5_cv_table.csv`, `v5_cv_contrasts.csv`, `v6_cv_table.csv`, `s_cv_table.csv`, `s_cv_contrasts.csv`), the choice of the main model and the calibration and prediction sets of line S (`s_main_model.csv`, `s_dq_*.csv`), the calibration summary of line S0 (`s0_calibration.csv`), the file-order definition of block C (`block_negative_control_check_fileorder.csv`), the placeholder vectors (`placeholder_vectors.csv`), the checks of the post hoc analyses (`block_indicator_checks.csv`, `heldout_block_checks.csv`) and the runtimes of the post hoc runs (`posthoc_run_times.csv`).

## Definitions and settings

- **Collection blocks (AIRS).** Block C holds the participants whose provided vowel embedding equals one of two near-identical placeholder vectors, block A those with a missing coldPresent value, block B the rest. Scripts kept as run use the term recruitment block in comments and docstrings.
- **Unusable recording (AIRS).** A recording is silent when its peak amplitude is 0 or its RMS amplitude is below 1e-4, and short when it lasts less than 2 s (`audit_recordings.py`). Unusable means missing, silent or short.
- **Block identification within classes** (`ana_negctrl.py`, `ana_negctrl_nocold.py`). The questionnaire and the recording descriptors enter XGBoost (100 trees, depth 2, learning rate 0.05, subsample 0.8, `random_state` 0, four threads); each embedding block enters a standardised logistic regression with the regularisation constant of its audio expert (`sl_data.C_EXP`: 0.001 for YAMNet, OPERA, WavLM, AST, Whisper and CLAP; 0.01 for the provided embeddings and MFCC). Five repetitions of stratified five-fold cross-validation use the repetition number as seed. Descriptors of an unusable recording are set to missing, and the embeddings of an unusable recording are treated as missing (`sl_v4.problem`).
- **Held-out-block runs.** The inner cross-fitting splits use the seed 20271001 + 500 + ord(block) with coldPresent (`exp_s.py`; calibration in `exp_s0.py`) and 20271001 + 600 + ord(block) without coldPresent (`exp_dq.py`; calibration in `exp_s0.py`), that is 20271566 to 20271568 and 20271666 to 20271668 for blocks A to C. The two variants therefore use different inner splits.
- **Decision variants of the staged test-set evaluations** (`ana_v5.py`, `ana_v6.py`). Class priors of the evaluation rows are estimated by expectation maximisation (`sl_v3.em_prior`), clipped to [0.05, 0.90] and renormalised. Block-wise prior corrections are applied only to blocks with at least 10 evaluation rows.
- **Rounding.** Result files store the values as computed, in double precision. Three files are stored with four decimals: `v3_airs_cv_table.csv`, `v3_primary_endpoint.csv` and `sl_transport_secondary.csv`. Tables, figures and the article print values with three decimals through Python string formatting (`"%.3f"`), which rounds the stored double to the nearest three-decimal value (ties to even). A non-zero estimate or interval limit that would print as 0.000 is printed with four decimals. Values of `sl_transport_secondary.csv` (Table S13b) are rounded from their four decimals with decimal arithmetic, ties to even (0.5095 prints as 0.510). The medians of the recording descriptors (Table S5c) are printed with four significant digits, or with three in the form 8.61 × 10⁻⁵ when an exponent is needed. Apart from Table S13b, every printed value is rounded once from the stored value; the Coswara result files are stored unrounded for this reason.

## Reproducibility across platforms

XGBoost gives bit-identical results only on the platform of the analyses (Windows 11 with the package versions in `requirements/`) and with the same number of threads. In the verification runs, `ana_negctrl_nocold.py` with OpenMP limited to one thread changed the mean AUC values by up to 0.0007 and the smallest and largest AUC over the repetitions by up to 0.0069. An external run on macOS found differences of up to 0.003 in AUC and 0.009 in macro-F1 in auxiliary tables, while the main tables were unchanged. The pipeline checks in `ana_negctrl_nocold.py` and `reproduce_tables.py` accept differences up to 0.002 and print a warning above 1e-12. PyTorch (TabPFN, pretrained audio models) and TensorFlow (YAMNet) can likewise change the last digits of floating-point results between runs; `verification/README.md` gives the observed sizes. The fold fits of `ph_folds.py` ran in single-threaded worker processes; the verification rerun with the same setting reproduced the post hoc result files byte for byte (`verification/README.md`).

## Working names in files and scripts

Scripts, result files and protocol documents keep the names under which they were written. The article uses the terms in the right-hand column.

| Working name | Term in the article |
|---|---|
| hidden test; `public_score`, `private_score`; leaderboard (`cv_vs_leaderboard_S.csv`, `hidden_test_summaries.py`) | independent test set scored by the data provider; part 1 and part 2 of the test set |
| submission, upload (`test_set_evaluation_log.csv`, `write_submissions.py`, `docs/test_set_protocol.md`) | evaluation on the test set; prediction file |
| Round A, B and C | Stage A, B and C of the test-set evaluations |
| recruitment block (comments and docstrings of scripts kept as run, protocol documents) | collection block |
| line F | models with availability indicators |
| line N | earlier model group that treats the placeholder vowel embedding as missing |
| strict line S | leakage-controlled models with coldPresent |
| line S0 | leakage-controlled models without coldPresent |
| organiser, host | data provider |
| starter notebook, starter cascade | baseline cascade distributed with the dataset |
| log loss (`cv_log_loss`) | logarithmic score |
| new site (`open_newsite_conformal.csv`) | collection block held out of training and calibration |
| `exp_rashid.py`, `rashid_replication_splits.csv` | approximation of the published single-split protocol |
| transport (`MODE=transport`, `sl_transport_table_10k.csv`, `transport_contrast.csv`, `sl_transport_secondary.csv`) | transfer of models trained on AIRS to the Coswara cohort |
| KAH, CLD | chronic lung disease (Coswara) |
| pre-specification, versions 1 to 3 (`docs/prespecification_v1.md` to `prespecification_v3.md`, comments and docstrings) | analysis plan, versions 1 to 3 |
| analyses A to E (docstrings of the `ph_*.py` scripts, `posthoc_run_times.csv`) | post hoc analyses: A, block identification with bootstrap intervals; B, collection-block indicator; C, block B alone; D, held-out block under three handlings of coldPresent; E, Figures 1, 2 and S3 |
| `tab12`, `fus15`, `pfnstk15` and other model codes | `docs/design_codes.csv` |

## Scripts

**As run.** The model and analysis scripts (`exp_*.py`, `ana_*.py`, `sl_*.py`, `airs_common.py`, `audio_feats.py`, `fm_extract.py`, `cos_common.py`, `run_cos_builds.py`) are the files that produced the reported results. Twenty-two are byte-identical to the originals, among them the five scripts of the Coswara leakage-risk analyses `cos_common.py`, `run_cos_builds.py`, `ana_cos_period_did.py`, `ana_cos_matched.py` and `ana_cos_negctrl.py`. In thirteen others, the English names used here replace references to Turkish document and file names; two printed Turkish strings and one output label (`N+blok` to `N+block`) were also translated. In `ana_block_contrasts.py` and `ana_pair_contrasts.py`, the docstring was extended and the code is unchanged. Two scripts were changed: `ana_cos_leak_checks.py` counts the groups of metadata-identical participants with `dropna=False` and adds the similarity step of deviation D3 (`docs/cos_leak_deviations.md`); `ana_negctrl_nocold.py` checks its values against `block_negative_control.csv` with a tolerance of 0.002 instead of exact equality. `docs/script_provenance.csv` gives the SHA-256 of each original and repository file and lists every change. The hashes of the original files match those frozen in the analysis plans, with one exception. After the primary confirmation had run, one line was added to `exp_confirm.py` so that the two linear comparators set missing questionnaire values to zero, as the sensitivity analyses required. The primary analysis has no missing values, so its result is unchanged; `docs/script_provenance.csv` gives both hashes.

**Converted.** Some analyses were run as interactive code. The following scripts are standalone conversions of that code, with logic, seeds and constants unchanged: `audit_recordings.py`, `audit_embeddings.py`, `audit_models.py`, `cv_tables_v3_v4.py`, `hidden_test_summaries.py`, `coswara_cohort.py`, `sl_coswara_tables.py`, `coswara_followup_runs.py`, `coswara_checks.py`, `embedding_identity_audit.py`, `extract_features.py`, `prepare_coswara.py` and `write_submissions.py`. `sl_coswara_tables.py` and `coswara_checks.py` write unrounded values; `coswara_checks.py` runs its six negative-control models in a `concurrent.futures` thread pool instead of a joblib thread pool, with the same results.

**New.** `reproduce_tables.py`, `make_figures.py` and `make_figures_coswara.py` rebuild the tables and figures from the result files; `run_script.py` runs a script with its original settings; `ana_v3_endpoint.py`, `ana_missing_inputs.py`, `ana_airs_fold_checks.py`, `ana_unusable_oof.py` and `ana_block_order.py` are post hoc analyses added after the others.

**Post hoc, kept as run.** The six scripts of the post hoc analyses of 28 November 2026 (`ph_folds.py`, `ph_negctrl_ci.py`, `ph_block_indicator.py`, `ph_heldout_cold.py`, `ph_within_blockB.py` and `ph_figures.py`) were run from a subfolder `posthoc/` with outputs in `results_posthoc/` and `figures_posthoc/`. In the repository they sit in the root and write to `results/` and `figures/`; only these paths were changed. `ph_figures.py` also received a docstring for the numbering of the article and skips a figure whose participant-level inputs are absent. `ph_figures.py` is the only producer of Figures 1, 2 and S3, and `make_figures.py` draws Figures S1, S2, S4 and S5. `docs/script_provenance.csv` gives both hashes of each script.

## Verification

The converted and new scripts were run again on the original inputs, and their outputs were compared with the stored outputs of the original analysis. The comparison was byte for byte where possible and numerical otherwise. Recomputed fold files and features agreed with the stored ones up to the floating-point round-off of PyTorch and TensorFlow. On 28 November 2026, the 500 fold files of the Coswara leakage-risk analyses and the 50 fold files of the prespecified Coswara cross-validation were recomputed, and all result files and table panels were rebuilt; `verification/README.md` lists every check, its result and the runtimes.

On 28 November 2026, the post hoc analyses were also run again from the repository layout. The 100 fold fits of `ph_folds.py` and steps 35 to 39 reproduced the stored result files and figures byte for byte, apart from the runtime column `seconds` of `heldout_block_coldpresent.csv`. `verification/tables.csv` and `verification/figures.csv` record the comparison of each table panel and figure with the article and Online Resource 1.

After a local run of the pipeline, `python verification/check_outputs.py` compares the regenerated files with the reference SHA-256 values in `verification/expected_sha256.csv`. Text files are compared with LF line endings, so files written on Windows, macOS and Linux with the same content compare equal.

## Analysis plans, protocol and analysis rules

`docs/` holds English translations of the three analysis plans (`prespecification_v1.md` to `prespecification_v3.md`), the protocol for the test-set evaluations with its addenda and the deviation record of the first evaluated model. The original, dated documents are authoritative; `docs/document_provenance.csv` gives their SHA-256. `results/test_set_evaluation_log.csv` records every evaluation on the test set (52 evaluations: 51 models and one archive file that duplicated G02) with its design, the question it answered and the SHA-256 of the evaluated file. The prediction files themselves are participant-level predictions for the AIRS test set and are not shipped.

The analysis rules of the Coswara leakage-risk analyses (`docs/cos_leak_rules_v1.md`, SHA-256 79aca818b9f1bbac28f5f3638e4be99c31fad8adb619185a452b35142fb28e26) were fixed before their results were computed. `docs/cos_leak_deviations.md` records one deviation made before the results (D1) and a correction and an addition made after them (D2, D3).

## Licence

Code: MIT licence (`LICENSE`). Documents, result tables and table panels: CC BY 4.0 (`LICENSE-docs.md`). The AIRS data remain subject to the terms of their provider and the Coswara data to their CC BY 4.0 licence; neither is redistributed here.

## Citation

Özgür Polat L, Polat O, Topaloğlu D. Evaluating data leakage and confounding by collection conditions in respiratory audio models for asthma and chronic lung disease. Health Information Science and Systems (submitted).
