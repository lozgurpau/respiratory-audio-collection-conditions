# respiratory-audio-collection-conditions

Code, aggregate results and protocol documents for the article

> Özgür Polat L, Topaloğlu D, Polat O. Evaluating data leakage and confounding by collection conditions in respiratory audio models for asthma and chronic lung disease. Manuscript, 2026.

Authors: Leyla Özgür Polat, Duygu Topaloğlu, Olcay Polat (Pamukkale University, Denizli, Türkiye).

The analyses use two datasets. In AIRS, the collection conditions are the collection blocks of the training and test files, placeholder values among the provided embeddings and block-specific missing questionnaire values. The models classify healthy participants, asthma and COPD from questionnaire and audio data. In Coswara, the conditions are recording period, location and the coding of smoking status. The models classify healthy controls, asthma and chronic lung disease from demographic and audio data. Models trained on AIRS are also applied to Coswara.

## Folder overview

| Location | Content |
|---|---|
| `*.py` | analysis scripts and shared modules; the model libraries `sl_*.py` set the learners, audio experts and fusion methods; `ph_*.py` are the post hoc analyses |
| `results/` | aggregate results behind the article, including the log of the test-set evaluations |
| `tables/` | table panels written by `reproduce_tables.py`, one CSV file per panel, and `tables.md` |
| `docs/` | analysis plans, protocol, deviation records, provenance tables, model codes, layout of the base datasets |
| `requirements/` | package versions of the three environments |
| `verification/` | reference SHA-256 values, `check_outputs.py` and records of the checks |

The repository holds no participant-level data (audio, questionnaires, embeddings, model weights, fold files, predictions, identifiers). The pipeline writes such files locally to `data/`, `features/`, `models/`, `figures/` and the paths in `.gitignore`.

## Data access and permission

AIRS (DIY Healthcare Private Limited) is used with written permission of the data provider for the publication of results and is not redistributed. Registered Kaggle users who accept the rules of the Medical Sound Classification Challenge obtain it with `kaggle competitions download -c airs-ai-in-respiratory-sounds`. Unpack it into `data/airs/` (`train.csv`, `test.csv`, `sounds/sounds/<candidateID>/`). `audit_recordings.py` optionally reads the predictions of the baseline notebook distributed with the data (`results/host_starter_submission.csv`).

Coswara (Indian Institute of Science, https://github.com/iiscleap/Coswara-Data) is available under CC BY 4.0. `prepare_coswara.py download` fetches the archive parts and metadata (about 13 GB), and `prepare_coswara.py extract` writes the recordings of every participant to `extracted/<id>/`. The default folder is `data/coswara/`; the environment variable `AIRS_COSWARA_DIR` selects another one.

YAMNet (Kaggle Models, `google/yamnet`, TensorFlow 2 saved model, version 1) is unpacked into `data/yamnet/`. `extract_features.py download` stores TabPFN v2 and the audio models WavLM-base+, AST, Whisper-base and CLAP from Hugging Face in `models/`.

## Environments

The analyses ran on Windows 11 (24-core CPU, no GPU) with Python 3.11.18 in three conda environments. The requirement files list every installed package with its version.

| Environment | Requirements | Main packages |
|---|---|---|
| base | `requirements/requirements_base.txt` | pandas 2.3.3, numpy 2.4.6, scikit-learn 1.9.1, matplotlib 3.11.2 |
| ml | `requirements/requirements_ml.txt` | TensorFlow 2.21.0 (CPU), XGBoost 3.2.0, CatBoost 1.2.10 |
| torch | `requirements/requirements_torch.txt` | PyTorch 2.15.0 (CPU), TabPFN 10.0.0, transformers 5.23.0, XGBoost 3.2.0, CatBoost 1.2.10 |

Example: `conda create -n airs-torch python=3.11`, then `pip install -r requirements/requirements_torch.txt --extra-index-url https://download.pytorch.org/whl/cpu`. CatBoost 1.2.5 in the base environment does not import with numpy 2.4.6 and is not used there.

## Running the analyses

Commands run from the repository root, in the order of the table. `run_script.py` runs the scripts that read their settings from global variables. NJ sets the number of parallel workers; every fold is seeded, so NJ does not change the results. Restartable scripts reuse folds and files already on disk.

| Step | Script(s) | Environment | Command |
|---|---|---|---|
| 1 | `audit_recordings.py` | ml | `python audit_recordings.py` |
| 2 | `prepare_coswara.py` | base | `python prepare_coswara.py download`, then `python prepare_coswara.py extract` |
| 3 | `coswara_cohort.py` | ml | `python coswara_cohort.py` |
| 4 | `extract_features.py` | ml | `python extract_features.py yamnet` |
| 5 | `extract_features.py` | torch | `python extract_features.py download`, then `python extract_features.py foundation` (or one process per model: `python extract_features.py foundation wavlm`, and so on for `ast`, `whisper` and `clap`) |
| 6 | `exp_sl.py`, `verification/run_cos_primary_folds.py` | torch | `python run_script.py exp_sl.py MODE=airs_cv NJ=20`; `MODE=airs_test`; `MODE=cos_cv NJ=20` (or `python verification/run_cos_primary_folds.py K/N` in N processes); `MODE=transport TAB=A`; `MODE=transport TAB=A DOMAIN_STD=True`; `MODE=transport TAB=AG` |
| 7 | `sl_coswara_tables.py` | torch | `python sl_coswara_tables.py` |
| 8 | `coswara_followup_runs.py` | torch | `python coswara_followup_runs.py` |
| 9 | `coswara_checks.py` | base | `python coswara_checks.py` |
| 10 | `exp_v3.py` | torch | `python run_script.py exp_v3.py MODE=v2ref NJ=20`; `MODE=cv NJ=22`; `MODE=test` |
| 11 | `exp_v4.py` | torch | `python run_script.py exp_v4.py NJ=20` |
| 12 | `cv_tables_v3_v4.py` | base | `python cv_tables_v3_v4.py` |
| 13 | `audit_embeddings.py` | torch | `python audit_embeddings.py` |
| 14 | `exp_v5.py`, `ana_v5.py` | torch | `python run_script.py exp_v5.py NJ=22`; `python run_script.py ana_v5.py` |
| 15 | `write_submissions.py` | torch | `python write_submissions.py G01 B` |
| 16 | `exp_v6.py`, `ana_v6.py`, `write_submissions.py` | torch | `python run_script.py exp_v6.py NJ=22`; `python run_script.py ana_v6.py RUN=True NR=200 NJ=20`; `python write_submissions.py C` |
| 17 | `audit_recordings.py` | ml | `python audit_recordings.py` |
| 18 | `exp_s.py`, `ana_s.py`, `write_submissions.py`, `exp_dq.py`, `ana_dq.py` | torch | `python run_script.py exp_s.py NJ=22`; `python run_script.py ana_s.py`; `python write_submissions.py S`; `python run_script.py exp_dq.py NJ=12`; `python run_script.py ana_dq.py` |
| 19 | `exp_s0.py`, `ana_open.py`, `write_submissions.py`, `ana_s0_extra.py` | torch | `python run_script.py exp_s0.py NJ=12 --single-thread`; `python run_script.py ana_open.py`; `python write_submissions.py S0`; `python run_script.py ana_s0_extra.py OUT=results NJ=6` |
| 20 | inline Python | base | `python -c "import pickle, numpy as np; P = pickle.load(open('results/s0_ext_oof.pkl', 'rb')); np.savez_compressed('features/s0_ext_oof.npz', **P)"` |
| 21 | `ana_benchmark.py` | base | `python run_script.py ana_benchmark.py OUT=results OOF=features/s0_ext_oof.npz` |
| 22 | `ana_block_contrasts.py`, `ana_pair_contrasts.py` | torch | `python run_script.py ana_block_contrasts.py`; `python run_script.py ana_pair_contrasts.py` |
| 23 | `ana_negctrl.py`, `ana_negctrl_nocold.py` | torch | `python run_script.py ana_negctrl.py OUT=results`; `python run_script.py ana_negctrl_nocold.py` |
| 24 | `audit_models.py` | torch | `python audit_models.py` |
| 25 | `embedding_identity_audit.py` | base | `python embedding_identity_audit.py` |
| 26 | `hidden_test_summaries.py` | torch | `python hidden_test_summaries.py` |
| 27 | `exp_rashid.py` | ml | `python exp_rashid.py results/rashid_replication_splits.csv xgb,cat 200 18` |
| 28 | `ana_v3_endpoint.py`, `ana_missing_inputs.py` | torch | `python run_script.py ana_v3_endpoint.py`; `python run_script.py ana_missing_inputs.py` |
| 29 | `reproduce_tables.py`, `make_figures.py` | base | `python reproduce_tables.py`; `python make_figures.py` |
| 30 | `run_cos_builds.py` | torch | `python run_cos_builds.py prim_a year_a prim_b year_b prim_c year_c bin_pre bin_nocluster bin_matched bin_matched_quarter` (add `--folds=K/N` to split the 500 builds over N processes) |
| 31 | `ana_cos_period_did.py`, `ana_cos_matched.py`, `ana_cos_negctrl.py`, `ana_cos_leak_checks.py` | base; torch for the last two | `python run_script.py ana_cos_period_did.py`; `python run_script.py ana_cos_matched.py`; `python run_script.py ana_cos_negctrl.py`; `python run_script.py ana_cos_leak_checks.py` |
| 32 | `make_figures_coswara.py` | base | `python make_figures_coswara.py` |
| 33 | `ana_airs_fold_checks.py`, `ana_unusable_oof.py`, `ana_block_order.py` | torch (first command), base | `python run_script.py ana_airs_fold_checks.py`; `python run_script.py ana_unusable_oof.py`; `python run_script.py ana_block_order.py` |
| 34 | `ph_folds.py` | torch | `python ph_folds.py --configs s0blk,cold0,s0,wbB` (start the same command in several processes to share the 100 fold fits; `--worker K` labels the log lines of each process) |
| 35 | `ph_negctrl_ci.py` | torch | `python ph_negctrl_ci.py` |
| 36 | `ph_block_indicator.py` | torch | `python ph_block_indicator.py` |
| 37 | `ph_heldout_cold.py` | torch | `python ph_heldout_cold.py` |
| 38 | `ph_within_blockB.py` | torch | `python ph_within_blockB.py` |
| 39 | `ph_figures.py` | base | `python ph_figures.py` |
| 40 | `ph_early_fusion_donor.py` | torch | `python ph_early_fusion_donor.py` |
| 41 | `ph_block_intervals.py` | torch | `python ph_block_intervals.py` |

In steps 6 and 10, each further entry repeats the first command with the arguments shown. Step 17 repeats step 1 once the predictions of the first evaluated model (G01) exist. Step 29 also reads the results of steps 31 to 41, so a full regeneration runs it last; panels with missing inputs are skipped. Figures 1 to 4 are written as PDF, EPS, PNG and TIFF (800 dpi, 160 mm wide), the repository figures as PNG and PDF. A lock file left by an interrupted `ph_folds.py` process blocks its fold until it is deleted. `exp_confirm.py` is the confirmatory run of analysis plan version 1 (`docs/prespecification_v1.md`); Section S2 of the supplementary material gives its result.

## Running from the base datasets

Two paper-scoped base datasets hold every participant-level input that the analysis code reads: `airs_base/` (AIRS; for the authors' use under the data provider's terms, no redistribution) and `coswara_base/` (Coswara, CC BY 4.0). Neither holds recordings. `docs/base_schema.md` describes their layout, row order and data types; each folder carries a data dictionary and a SHA-256 manifest.

Set the environment variable `BASE_DATA_DIR` to the folder that holds `airs_base/` and `coswara_base/` and run the commands of the table above from the repository root. `base_data.py` then serves each original input file from its base file, and the loaders return the same tables and arrays as with the original files. Without `BASE_DATA_DIR`, the scripts read the original files.

```
set BASE_DATA_DIR=D:\data\bases          (Windows)
export BASE_DATA_DIR=/data/bases          (Linux, macOS)
python run_script.py exp_sl.py MODE=cos_cv NJ=20
```

Steps 1 to 5 and 17 need the recordings or the Coswara download and do not run from the bases: `audit_recordings.py`, `prepare_coswara.py`, `coswara_cohort.py` and `extract_features.py` (with `audio_feats.py` and `fm_extract.py`). Their outputs used by later steps are part of the bases. The model scripts also need the TabPFN v2 checkpoint in `models/tabpfn_v2/`, which `python extract_features.py download` fetches together with the four audio models. The checkpoint alone can be fetched with `python -c "from huggingface_hub import hf_hub_download; hf_hub_download('Prior-Labs/TabPFN-v2-clf', 'tabpfn-v2-classifier.ckpt', local_dir='models/tabpfn_v2')"`.

## Article items

`reproduce_tables.py` builds the table panels from `results/`; `docs/results_provenance.csv` names the script behind each result file. Files marked local are source data or participant-level files of the pipeline and are not part of the repository; figure files are written locally by the scripts named in the table.

| Item | Content | Result files | Table panel or figure file |
|---|---|---|---|
| Table 1 | AIRS participants and collection blocks | `block_composition.csv`; local: AIRS csv files, `provided_embedding_audit.csv`, `train_audio_state.csv`, `test_audio_state.csv` | `table1a_participants.csv`, `table1b_blocks.csv` |
| Table 2 | Effect of leakage sources on performance in AIRS | `pair_cv_contrasts.csv`, `test_set_scores_reported.csv`, `block_accuracy_intervals.csv` (point values also in `s_lbo_table.csv`, `s_lbo_nocold_table.csv`, `s0_cv_table.csv`) | `table2a_matched_pairs.csv`, `table2b_coldpresent_blocks.csv` |
| Table 3 | Performance of leakage-controlled models without coldPresent in AIRS | `s0_cv_table_ext.csv`, `s0_cv_contrasts_ext.csv`, `early_fusion_donor_cv_table.csv`, `early_fusion_donor_contrasts.csv`, `block_accuracy_intervals.csv` (point values also in `s_lbo_nocold_table.csv`), `block_indicator_contrasts.csv`, `within_blockB_table.csv`, `within_blockB_contrasts.csv` | `table3a_performance.csv`, `table3b_differences.csv`, `table3c_held_out_blocks.csv` |
| Table 4 | Coswara participants by group | local: `coswara_cohort.csv`, Coswara `combined_data.csv` | `table4_coswara_participants.csv` |
| Table 5 | Audio gains in Coswara by recording period, matching and smoking coding | `cos_period_did.csv`, `cos_binary_auc.csv` | `table5a_period.csv`, `table5b_asthma_auc.csv`, `table5c_smoking_codings.csv` |
| Table 6 | Transfer of models trained on AIRS to Coswara | `sl_transport_table_10k.csv`, `transport_contrast.csv` | `table6_transfer.csv` |
| Fig. 1 | Structure of the AIRS training and test files | `block_composition.csv`, `block_adjacency.csv`; local: AIRS csv files, `provided_embedding_audit.csv` | `figure1_data_structure` (`ph_figures.py`) |
| Fig. 2 | Identification of block C within diagnostic classes | `block_negative_control.csv`, `block_negative_control_nocold.csv`, `block_negative_control_ci.csv` | `figure2_block_identification` (`ph_figures.py`) |
| Fig. 3 | Recording period and location by group in Coswara | `cos_counts_month.csv`, `cos_counts_state_period.csv`; local: `coswara_cohort.csv`, Coswara `combined_data.csv` | `figure3_coswara_collection_structure` (`make_figures_coswara.py`) |
| Fig. 4 | Audio gains and prediction of recording period in Coswara | `cos_period_did.csv`, `cos_binary_auc.csv`, `cos_negative_control_period_ci.csv` | `figure4_coswara_differences` (`make_figures_coswara.py`) |
| Supplementary material, Table S1 | Participant flow of the Coswara cohort | local: `coswara_cohort.csv`, `coswara_cohort_candidates.csv` | `tableS1_participant_flow.csv` |
| Supplementary material, Table S2 | Order of the analysis plans, protocol stages, deviation records and post hoc analyses | `docs/document_provenance.csv`, `docs/test_set_protocol.md`, `docs/cos_leak_rules_v1.md`, `docs/cos_leak_deviations.md`, `test_set_evaluation_log.csv` | none (compiled from the documents) |
| Supplementary material, Table S3 | TRIPOD+AI checklist | none | none |
| Article text, Sections 2.3 and 3.1 to 3.3 | Missing smoking entries in Coswara (2.3); fold check, recording availability and placeholders (3.1); block B held out (3.2); test-set summaries (3.3) | `missing_input_counts.csv`; `airs_fold_checks.csv`, `audio_availability_by_label.csv`, `placeholder_by_label.csv`; `heldout_block_coldpresent.csv`, `heldout_block_training_composition.csv`, `heldout_block_checks.csv`, `s_lbo_table.csv`; `s0_disagreement_by_block.csv` | none |
| Supplementary material, Sections S2, S3, S6, S7, S9, S11 and S12 | Reproduction of stored predictions and correlation of cross-validated with test-set macro-F1 (S2); direct-leakage checks (S3); missing embedding blocks, unusable recordings, donor imputation, single learners and experts (S6); single splits (S7); selection procedure, sensitivity cohorts and control redraws (S9); file order and row position (S11); comparisons within periods and matching (S12) | `cos_runner_check.csv`, `cv_vs_leaderboard_S.csv`; `cos_leak_checks.csv`; `missing_input_counts.csv`, `unusable_recordings_oof.csv`, `early_fusion_donor_unusable.csv`, `early_fusion_donor_seeds.csv`, `early_fusion_donor_contrasts.csv`, `s0_benchmark_table.csv`; `rashid_replication_splits.csv`; `sl_coswara_cv_table.csv`, `sl_coswara_cv_contrasts.csv`, `coswara_sensitivity.csv`, `coswara_resample_cohorts.csv`; `file_order_audit.csv`, `nonclinical_signal_audit.csv`; `coswara_period_checks.csv`, `cos_matched_balance.csv` | none |

Values in the other sections of the text repeat values of these items, describe the source data or come from the cited literature. The repository tables (`tables/repository_*.csv`) and the five repository figures (`repository_*`, drawn by `make_figures.py` and `ph_figures.py`) are not printed in the article or the supplementary material; `verification/tables.csv` and `verification/figures.csv` list them.


## Glossary

Files, code and the documents in `docs/` use the names on the left; the article uses the terms on the right.

| Name in files and code | Term in the article |
|---|---|
| `public_score`, `private_score` | macro-F1 on part 1 and part 2 of the test set |
| leaderboard (`cv_vs_leaderboard_S.csv`, part `leaderboard` of `hidden_test_summaries.py`) | test-set scores |
| hidden test | AIRS test set |
| submission (`write_submissions.py`, `test_set_evaluation_log.csv`) | evaluation on the test set; prediction file |
| Round A, B, C (`roundA`, `v4_roundA_cv.csv`) | stage A, B, C of the test-set evaluations |
| recruitment block | collection block |
| line F | models with availability indicators |
| line N | models that treat the placeholder vowel embedding as missing |
| line S, line S0 | leakage-controlled models with and without coldPresent |
| organiser, host | data provider |
| starter notebook, starter cascade | baseline cascade of the data provider |
| log loss (`cv_log_loss`) | logarithmic score |
| new site (`open_newsite_conformal.csv`) | held-out collection block |
| `exp_rashid.py`, `rashid_replication_splits.csv` | published single-split protocol (approximation) |
| transport (`MODE=transport`, `transport_contrast.csv`) | transfer to Coswara |
| CLD | chronic lung disease (Coswara) |
| healthy pool (`coswara_negative_control_period.csv`, `cos_negative_control_period_ci.csv`, `repository_coswara_period_prediction.csv`) | control pool (1,173 eligible healthy participants) |
| pre-specification (`docs/prespecification_v1.md` to `prespecification_v3.md`) | analysis plan, versions 1 to 3 |
| analyses A to E (`ph_*.py`, `posthoc_run_times.csv`) | post hoc analyses (block identification, block indicator, block B, held-out block, Figures 1 and 2) |
| `tab12`, `fus15`, `pfnstk15` and other model codes | `docs/design_codes.csv` |

## Verification

`python verification/check_outputs.py` compares the files of a local run with the reference SHA-256 values in `verification/expected_sha256.csv`; `verification/README.md` describes the checks. XGBoost-dependent results are bit-identical only on the platform and with the thread settings of the analyses (Windows 11, package versions in `requirements/`); on other platforms they can differ in the third decimal. The code of the Coswara leakage-risk analyses reproduces the stored predictions of the earlier recording-period analysis with no change of predicted class. The largest difference in probability was 1.8 × 10⁻⁷ in the stored output and 0 in the regenerated file `results/cos_runner_check.csv` (`verification/outputs.csv`); deviation D1 allows 2.6 × 10⁻⁵.

## Analysis plans and protocol

`docs/` holds English translations of the three analysis plans, the protocol for the test-set evaluations and the deviation record, together with the analysis rules and deviation record of the Coswara leakage-risk analyses. The original documents are authoritative and available from the authors; `docs/document_provenance.csv` gives their SHA-256 values, Table S2 of the supplementary material their order, and `docs/script_provenance.csv` the hashes of the scripts.

## Licence

Code: MIT licence (`LICENSE`). Documents, result tables and table panels: CC BY 4.0 (`LICENSE-docs.md`). The AIRS data remain subject to the terms of their provider and the Coswara data to their CC BY 4.0 licence; neither is redistributed here.

## Citation

Özgür Polat L, Topaloğlu D, Polat O. Evaluating data leakage and confounding by collection conditions in respiratory audio models for asthma and chronic lung disease. Manuscript, 2026.
