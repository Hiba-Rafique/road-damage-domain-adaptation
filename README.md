# Cross-Domain Transfer in Road Damage Classification: Adapting an International Model to Pakistani Roads

**Hiba Rafique · Zaina Zia · Muhammad Kaif Bin Abubakar**  
**CS-245 Machine Learning · Group CS-14-C**  
School of Electrical Engineering and Computer Science (SEECS), National University of Sciences and Technology (NUST), Islamabad, Pakistan

Road damage classifiers trained on international data may behave differently on Pakistani roads. We study how well classical classifiers trained on RDD2022 transfer to a locally collected dataset, how much labeled Pakistani data helps, and whether that improvement comes at a cost to source-domain performance.

[Data and methods](#data-and-methods) · [Main results](#main-results) · [Notebook guide](#notebook-guide) · [Reproduction](#reproduction)

## Data and methods

The task is patch classification into longitudinal crack (**D00**), transverse crack (**D10**), alligator crack (**D20**), pothole (**D40**), and sampled road patches without annotated damage (**none**). The classifier receives a **64 × 64** patch cropped from an annotated image or sampled as background.

| Dataset | Split | Patches | Role |
| --- | --- | ---: | --- |
| RDD2022 | Source training | 48,253 | Fit classifiers and preprocessing transforms |
| RDD2022 | Source validation | 9,785 | Tune baselines and compare adaptation settings |
| RDD2022 | Within-source test | 9,494 | Evaluate on held-out images from source countries |
| RDD2022 | India cross-country benchmark | 13,595 | Explore cross-country transfer and inform exploratory model selection |
| Pakistan | Local adaptation pool | 364 | Sample whole images for adaptation |
| Pakistan | Validation | 182 | Select adaptation settings |
| Pakistan | Rawalpindi test walk | 358 | Evaluate transfer on the held-out walk |

RDD2022 splits group patches by original image. India was excluded from source-model fitting and informed exploratory model selection. A separate [India local-data experiment](notebooks/06_learning_curves/india_local_data_learning_curves.ipynb) uses its own adaptation pool and test partition. The Pakistan dataset has 904 patches from 363 images. Collection walks are kept together when assigning its three splits. [Class counts](results/03_zero_shot_evaluation/source_and_target_class_counts.csv) · [RDD2022 preprocessing](notebooks/01_preprocessing/rdd2022_preprocessing_and_features.ipynb) · [Pakistan preprocessing](notebooks/01_preprocessing/pakistan_preprocessing_and_features.ipynb)

**Annotation agreement.** Bounding boxes were drawn manually in Roboflow using the RDD2022 taxonomy. Two annotators labeled the same 15 images from Gujrat and Lahore. At IoU ≥ 0.50, nine pairs matched, accounting for 51.4% of the combined boxes. The annotators agreed on two of the nine matched labels, with Cohen’s κ of 0.000. One annotator used D40 for every box in this sample, so the estimate has limited generalizability. The initial disagreements prompted a lead annotator to oversee a review and correction process using standardized labeling definitions. Agreement was measured only before these corrections. [Agreement notebook](notebooks/01_preprocessing/annotation_agreement.ipynb)

**Feature engineering.** The shared V2 representation has 2,188 features. It combines contrast-limited adaptive histogram equalization on grayscale patches, multiscale HOG, local binary patterns, gradient and edge statistics, Gabor responses, and HSV histograms. Selected experiments scale features and apply PCA fitted on source training data. The original source LinearSVC fits a training-only standard scaler and uses balanced class weights and C = 0.001 on the full uncapped V2 training split. [Feature implementation and original LinearSVC](notebooks/01_preprocessing/rdd2022_preprocessing_and_features.ipynb) · [Country PCA visualization](figures/01_preprocessing/pca_by_country.png)

**Baselines and ensemble.** Source models include Logistic Regression, k-nearest neighbors, Random Forest, histogram gradient boosting (HistGB), LinearSVC, and RBF SVC. The ensemble notebook searches non-negative soft-voting weights summing to one on a 0.05 grid, using validation macro-F1. The selected model gives HistGB, RBF SVC, and LinearSVC weights of 0.65, 0.15, and 0.20. It combines HistGB probabilities with softmax-transformed SVM decision scores for the test evaluations. The SVM scores are uncalibrated. [Baseline metrics](results/02_baseline_models/source_baseline_metrics.csv) · [Ensemble optimization](notebooks/02_baseline_models/weighted_ensemble_optimization.ipynb)

## Domain adaptation

| Method | Experiment | Saved evidence |
| --- | --- | --- |
| **M1** | Upweight labeled patches from whole images sampled from the Pakistan local pool. Vary the local fraction and sample weight. | [Linear classifier sweep](results/04_domain_adaptation/m1_linear_classifiers_weight_sweep.csv) · [HistGB sweep](results/04_domain_adaptation/m1_histgb_weight_sweep.csv) |
| **M2** | Estimate Pakistan class priors with expectation maximization on predictions from the unlabeled local pool, then adjust the frozen class scores. | [Class-prior validation](results/04_domain_adaptation/m2_class_prior_validation.csv) |
| **M3** | Compare country-specific feature standardization, country-balanced sample weights, and their combination. | [Country standardization and weighting](notebooks/04_domain_adaptation/m3_country_standardization_and_weighting.ipynb) · [Validation results](results/04_domain_adaptation/m3_consolidated_results.csv) |
| **M4** | Apply LAB lightness normalization (M4a), compare it with normalization plus augmentation (M4b), and test M4a combined with M1. | [LAB validation](results/04_domain_adaptation/m4_lab_validation_comparison.csv) · [Combined method notebook](notebooks/04_domain_adaptation/m4a_m1_lab_normalization_and_local_upweighting.ipynb) |
| **M5** | Compare CORAL covariance alignment at 50 and 100 components with PCA-only and full-feature controls. | [CORAL validation](results/04_domain_adaptation/m5_coral_validation_results.csv) |
| **M6** | Estimate importance weights with a source-versus-target domain classifier and reweight source training examples. | [Importance-weighting validation](results/04_domain_adaptation/m6_importance_weighting_summary.csv) |
| **M7** | Apply EasyAdapt with shared, source-specific, and target-specific feature blocks, with optional local upweighting. | [EasyAdapt validation](results/04_domain_adaptation/m7_easyadapt_summary.csv) |

## Evaluation protocol

Macro-F1 weights the classes equally and is the primary metric. Accuracy, per-class scores, and confusion matrices describe class-specific errors. The Pakistan test scores below cover all five labels. Some validation tables also retain a support-filtered macro-F1, which uses only classes with at least 30 samples. Check the metric column and split before comparing scores.

The study selects adaptation settings on source and Pakistan validation and then evaluates fixed configurations on held-out data. An adaptation configuration was eligible for final selection if it improved Pakistan validation macro-F1 while reducing RDD validation macro-F1 by at most 0.02 relative to its corresponding baseline. Eligibility allowed a configuration to be considered for final selection, which was a separate decision. All predefined learning-curve points were evaluated regardless of this criterion. The learning curves average five shared image-grouped training subsets at the intermediate 5%, 10%, 20%, and 50% fractions. The 0% and 100% endpoints are single runs. The three-subset adaptation comparisons are separate. Supplementary bootstrap intervals resample saved test predictions by image and address test-sample variation. The paper’s learning-curve standard deviations describe variation across training subsets. [Curve comparison](notebooks/07_results_analysis/learning_curve_comparison.ipynb) · [Supplementary bootstrap](notebooks/07_results_analysis/pakistan_bootstrap_confidence_intervals.ipynb)

## Main results

### Source and zero-shot transfer

| Model | RDD validation F1 | RDD within-source F1 | India exploratory F1 | Pakistan zero-shot F1 |
| --- | ---: | ---: | ---: | ---: |
| LinearSVC | 0.6059 | 0.6138 | 0.3482 | 0.4768 |
| HistGB | 0.6922 | 0.6850 | 0.2801 | 0.4424 |
| Weighted ensemble | **0.7005** | **0.6866** | 0.2936 | 0.4267 |

The weighted ensemble led these models on RDD validation and within-source testing. LinearSVC led the frozen finalists on Pakistan, illustrating the difference between within-source performance and cross-domain transfer. The reproduced balanced HistGB baseline scored 0.6780 on RDD validation, 0.6805 on the within-source test, and 0.4103 on Pakistan test. It used default HistGB settings with balanced sample weights. [Executed ensemble evaluation](notebooks/02_baseline_models/weighted_ensemble_optimization.ipynb) · [Pakistan zero-shot metrics](results/03_zero_shot_evaluation/pakistan_zero_shot_metrics.csv) · [Balanced HistGB final evaluation](results/05_final_evaluation/m1_balanced_histgb_three_seed_final_test.csv)

### Effect of labeled local data

| Model | Zero-shot Pakistan F1 | Pakistan F1 with 100% of the local pool |
| --- | ---: | ---: |
| [Logistic Regression](results/06_learning_curves/logistic_regression_learning_curve_summary.csv) | 0.4782 | **0.5140** |
| [LinearSVC](results/06_learning_curves/linearsvc_learning_curve_summary.csv) | 0.4768 | 0.4958 |
| [Balanced HistGB](results/06_learning_curves/balanced_histgb_learning_curve_summary.csv) | 0.4103 | 0.5016 |

The full-pool M1 runs used all 364 local patches with sample weight 20. Balanced HistGB gained 0.0913 over zero-shot. LinearSVC reached 0.5016 at 50% local data (SD 0.0060 across five subsets). At that fraction, balanced HistGB’s five-subset curve scored 0.4740 (SD 0.0185), while its separate three-subset evaluation scored 0.4772 (SD 0.0172). [Three-subset results](results/05_final_evaluation/m1_balanced_histgb_three_seed_final_test.csv)

![Pakistan macro-F1 across local-data fractions for Logistic Regression, LinearSVC, and balanced HistGB](figures/07_results_analysis/pakistan_test_learning_curve_comparison.png)

The original balanced HistGB notebook contains both its final evaluation and learning-curve implementation. The endpoint comparison uses the saved seed-0 confusion matrices from the same 358-patch Pakistan test walk. The plot normalizes each row by its true-class count and displays the original count in parentheses. [Balanced HistGB final evaluation and learning curve](notebooks/05_final_evaluation/m1_balanced_histgb_final_evaluation.ipynb) · [0% counts](results/06_learning_curves/balanced_histgb_zero_local_pakistan_confusion_matrix.csv) · [100% counts](results/06_learning_curves/balanced_histgb_full_local_pakistan_confusion_matrix.csv) · [Plot notebook](notebooks/07_results_analysis/balanced_histgb_pakistan_confusion_matrix_comparison.ipynb) · [Comparison figure](figures/07_results_analysis/balanced_histgb_pakistan_confusion_matrix_comparison.png)

### Adaptation outcomes and error analysis

- **Validation gains sometimes failed to transfer.** M4a raised LinearSVC’s Pakistan validation F1 from 0.3704 to 0.4189, while Pakistan test F1 fell from 0.4768 to 0.4332. M4a+M1 averaged 0.4814 on the Pakistan test across three subsets. The final-test CSVs retain the precision displayed in the notebook’s saved summary. Its single-run standard deviations are undefined. M2 reduced Pakistan validation F1 for all three tested classifiers. Both CORAL variants missed the joint validation criteria. [M4 final evaluation](notebooks/05_final_evaluation/m4_linearsvc_final_evaluation.ipynb) · [Pakistan test summary](results/05_final_evaluation/m4_linearsvc_pakistan_test_summary.csv) · [RDD within-source test summary](results/05_final_evaluation/m4_linearsvc_rdd_within_test_summary.csv) · [M2 results](results/04_domain_adaptation/m2_class_prior_validation.csv) · [M5 results](results/04_domain_adaptation/m5_coral_method_summary.csv)
- **Class-level performance varied.** For zero-shot LinearSVC, Pakistan F1 was 0.7091 on the background class and 0.3529 on D20 alligator cracks. The weighted ensemble achieved 0.2558 on D20 and recalled only 0.2174 of D10 transverse cracks. Overall macro-F1 therefore masks differences in the error profile across damage classes. [Per-class results](results/03_zero_shot_evaluation/pakistan_zero_shot_per_class_metrics.csv)
- **Reweighting was sensitive to the method and classifier.** M3 country weighting improved Pakistan validation F1 for LinearSVC (0.3704 to 0.3728) and balanced HistGB (0.3888 to 0.4041). M6 importance weighting raised Logistic Regression’s Pakistan test F1 to 0.4902. In the supplementary analysis, the paired intervals for the reported M6 and M7 comparisons included zero. [M3 validation](results/04_domain_adaptation/m3_consolidated_results.csv) · [M6 and M7 final results](results/05_final_evaluation/m6_and_m7_final_test_results.csv) · [Bootstrap paired differences](results/07_results_analysis/pakistan_bootstrap_paired_differences.csv)

![Confusion matrix for zero-shot LinearSVC on the Rawalpindi test walk, with rows for true labels and columns for predicted labels](figures/03_zero_shot_evaluation/linearsvc_pakistan_confusion_matrix.png)

**Limitations.** Pakistan test results come from one Rawalpindi walk. The annotation comparison used only 15 images, and its limited class coverage weakens conclusions about labeling reliability. India informed exploratory model selection, so its scores should be interpreted in that context. Patch-level results measure classification on preselected crops. Detecting and localizing damage in full road images is a separate deployment problem.

## Notebook guide

The same numbered phases organize the notebooks, result CSVs, and figures. Some phases have only notebooks or only some artifact types.

| Phase | Notebooks |
| --- | --- |
| 01 · Preprocessing | [Annotation agreement](notebooks/01_preprocessing/annotation_agreement.ipynb) · [RDD2022 preprocessing and features](notebooks/01_preprocessing/rdd2022_preprocessing_and_features.ipynb) · [Pakistan preprocessing and features](notebooks/01_preprocessing/pakistan_preprocessing_and_features.ipynb) · [PCA by country](notebooks/01_preprocessing/pca_by_country.ipynb) |
| 02 · Baselines | [Logistic Regression, Random Forest, and kNN](notebooks/02_baseline_models/logistic_regression_random_forest_and_knn.ipynb) · [Random Forest and HistGB](notebooks/02_baseline_models/random_forest_and_histgb.ipynb) · [RBF SVC with PCA](notebooks/02_baseline_models/rbf_svc_with_pca.ipynb) · [Weighted ensemble optimization](notebooks/02_baseline_models/weighted_ensemble_optimization.ipynb) |
| 03 · Zero-shot | [Pakistan zero-shot evaluation](notebooks/03_zero_shot_evaluation/pakistan_zero_shot_evaluation.ipynb) |
| 04 · Domain adaptation | [M1 and M2](notebooks/04_domain_adaptation/m1_local_upweighting_and_m2_class_prior_correction.ipynb) · [M1 HistGB](notebooks/04_domain_adaptation/m1_histgb_weight_sweep.ipynb) · [M3](notebooks/04_domain_adaptation/m3_country_standardization_and_weighting.ipynb) · [M4](notebooks/04_domain_adaptation/m4_lab_normalization_and_augmentation.ipynb) · [M4a + M1](notebooks/04_domain_adaptation/m4a_m1_lab_normalization_and_local_upweighting.ipynb) · [M5](notebooks/04_domain_adaptation/m5_coral_covariance_alignment.ipynb) · [M6](notebooks/04_domain_adaptation/m6_importance_weighting.ipynb) · [M7](notebooks/04_domain_adaptation/m7_easyadapt.ipynb) |
| 05 · Final evaluation | [M1 balanced HistGB](notebooks/05_final_evaluation/m1_balanced_histgb_final_evaluation.ipynb) · [M4 LinearSVC](notebooks/05_final_evaluation/m4_linearsvc_final_evaluation.ipynb) · [M6 and M7](notebooks/05_final_evaluation/m6_and_m7_final_evaluation.ipynb) |
| 06 · Learning curves | [Logistic Regression](notebooks/06_learning_curves/logistic_regression_learning_curve.ipynb) · [LinearSVC](notebooks/06_learning_curves/linearsvc_learning_curve.ipynb) · [India stand-in](notebooks/06_learning_curves/india_local_data_learning_curves.ipynb). The [balanced HistGB final notebook](notebooks/05_final_evaluation/m1_balanced_histgb_final_evaluation.ipynb) includes its learning curve. |
| 07 · Results analysis | [Learning-curve comparison](notebooks/07_results_analysis/learning_curve_comparison.ipynb) · [Balanced HistGB endpoint confusion matrices](notebooks/07_results_analysis/balanced_histgb_pakistan_confusion_matrix_comparison.ipynb) · [Pakistan bootstrap intervals](notebooks/07_results_analysis/pakistan_bootstrap_confidence_intervals.ipynb) |

## Reproduction

Open the notebooks on GitHub or in JupyterLab to inspect saved code and outputs. Dataset archives, feature arrays, and model binaries are hosted separately. Some Kaggle resources require project access.

Use the published finalist artifacts for the frozen evaluation. The available packaging notebook is an incomplete template that stopped before verifying or exporting the finalist pipelines. [Published finalists](https://www.kaggle.com/datasets/hibarafique123/rdd-finalist-models)

| Kaggle resource | Contents |
| --- | --- |
| [RDD2022 images](https://www.kaggle.com/datasets/khaledabdelgaber/rdd2022-v1) | Source road imagery and XML annotations |
| [Annotated Pakistan images](https://www.kaggle.com/datasets/hibarafique123/rdd-pak-images-annotated) | Target imagery and XML annotations |
| [RDD2022 feature files](https://www.kaggle.com/datasets/hibarafique123/team-feature-files) | Patch arrays, V2 features, split metadata, and baseline inputs |
| [Pakistan feature files](https://www.kaggle.com/datasets/hibarafique123/pak-feature-files) | Patches, features, labels, and fixed walk splits |
| [RDD2022 PCA artifacts](https://www.kaggle.com/datasets/hibarafique123/rdd-pca-features) | PCA features and fitted preprocessing artifacts |
| [Frozen finalist models](https://www.kaggle.com/datasets/hibarafique123/rdd-finalist-models) | RDD pipelines and the ensemble recipe |
| [Final models and shared subsets](https://www.kaggle.com/datasets/mkaif10/rdd-model-final) | Fitted artifacts and the image subset assignments used by the curve runners |

1. **Preprocessing and source experiments.** Attach the appropriate image dataset to reproduce preprocessing, or use the saved V2 features to inspect downstream analyses. For the weighted ensemble, attach RDD2022 feature files and the RDD2022 PCA artifacts. [RDD2022 preprocessing on Kaggle](https://www.kaggle.com/code/hibarafique123/rdd-ml-preprocessing) · [Ensemble experiment on Kaggle](https://www.kaggle.com/code/hibarafique123/rdd-ml-ensembles)
2. **Transfer and adaptation.** Attach both feature datasets and the frozen finalists where required. M2 uses the saved zero-shot predictions. M4a+M1 consumes saved LAB outputs, and the frozen M4 evaluation uses the original M4 and combination outputs. Attach the versions used by the original notebook where they remain available. Preserve row order, class order, walk assignments, and seed lists. [Zero-shot outputs](https://www.kaggle.com/code/hibarafique123/rdd-ml-finalists-pak-zeroshot/output) · [M3 outputs](https://www.kaggle.com/code/zainazia/zaina-country-norm/output) · [M4 outputs](https://www.kaggle.com/code/hibarafique123/rdd-ml-lab-features/output) · [M4a+M1 outputs](https://www.kaggle.com/code/hibarafique123/rdd-ml-lab-local-upweight/output)
3. **Learning curves and combined analysis.** Use the shared local-subset assignments and attach the saved per-model curve outputs before running the comparison or bootstrap notebook. [LinearSVC curve outputs](https://www.kaggle.com/code/hibarafique123/hiba-rdd-curve-linearsvc/output) · [Logistic Regression curve outputs](https://www.kaggle.com/code/mkaif10/kaif-logreg-curve-runner/output) · [Balanced HistGB curve outputs](https://www.kaggle.com/code/mkaif10/zaina-rdd-bal-histgb/output)
4. **Annotation agreement.** The original notebook uses Colab’s upload interface and expects the two standardized COCO ZIPs named in its first cell. They are separate from the public repository. [Annotation agreement notebook](notebooks/01_preprocessing/annotation_agreement.ipynb)

For local viewing, install [requirements.txt](requirements.txt) in a virtual environment. The pinned scikit-learn version matches the explicit checks in saved fitted-artifact evaluations. The notebooks retain their original Kaggle paths. If executing locally, configure equivalent paths in a working copy and leave Kaggle publication cells disabled for read-only evaluation. Exact reproduction still depends on the original artifact versions and runtime.

```bash
python -m venv .venv
# Activate the environment before installing.
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS or Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

## Team contributions

| Author | Contributions |
| --- | --- |
| Hiba Rafique | RDD2022 and Pakistan preprocessing, feature engineering, SVM baselines, ensemble optimization, frozen zero-shot evaluation, and LAB experiments. |
| Zaina Zia | Annotation agreement, Random Forest and HistGB baselines, country-level PCA, country standardization and weighting, CORAL, and balanced HistGB evaluation. |
| Muhammad Kaif Bin Abubakar | Logistic Regression and kNN baselines, shared adaptation subsets and learning curves, local upweighting, class-prior correction, importance weighting, and EasyAdapt. |

