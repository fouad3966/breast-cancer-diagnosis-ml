# Breast Cancer Diagnosis with Machine Learning

A full machine learning study on the Breast Cancer Wisconsin (Diagnostic) dataset: six tuned classifiers, a clustering study, a test of which preprocessing steps help, and a Streamlit app that runs the best model.

Final project for the Machine Learning and Data Mining course at ESI-SBA, 2026-2027.

> **Educational prototype, not a medical device.** Do not use it for clinical decisions.

![Streamlit app](figures/app_screenshot.png)

## Results

Scores on 114 patients held out from training and tuning. Malignant is the positive class.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | **0.991** | **1.000** | **0.976** | **0.988** | **0.998** |
| SVM (RBF) | 0.974 | 1.000 | 0.929 | 0.963 | 0.993 |
| Histogram Gradient Boosting | 0.974 | 1.000 | 0.929 | 0.963 | 0.997 |
| k-Nearest Neighbours | 0.965 | 1.000 | 0.905 | 0.950 | 0.974 |
| Random Forest | 0.956 | 1.000 | 0.881 | 0.937 | 0.994 |
| Gaussian Naive Bayes | 0.921 | 0.923 | 0.857 | 0.889 | 0.989 |
| Majority baseline | 0.632 | 0.000 | 0.000 | 0.000 | 0.500 |

The best model misses 1 of 42 malignant cases and raises no false alarm. The test set is small, so the 95% bootstrap interval for recall is wide: 0.92 to 1.00.

**Other findings**

- **Scaling matters most.** In cross-validation, standardisation adds 2.9 accuracy points to logistic regression and 4.4 to the SVM.
- **Dropping features hurts.** Keeping only 10 or 15 features lowers accuracy for both models.
- **Clusters match the diagnosis only partly.** K-means with k = 2 reaches an adjusted Rand index of 0.67.

![Preprocessing comparison](figures/ablation_comparison.png)

## Method

1. Stratified 80/20 split. The test set is not used for tuning.
2. Every step that learns from data (imputation, scaling, feature selection, PCA, resampling) sits inside a pipeline, so nothing leaks between folds.
3. Grid search over 109 configurations with stratified 5-fold cross-validation.
4. Bootstrap confidence intervals and paired tests on the results.
5. Clustering with K-means (k = 2 to 10), Ward and DBSCAN.
6. Eleven preprocessing variants compared on two models.
7. Interpretation with permutation importance and model coefficients.

Details are in the [notebook](final_project.ipynb) and the [full report](report/project_report.pdf).

## Run it

Python 3.12 or later:

```bash
pip install -r requirements.txt
streamlit run app/app.py
```

The app scores one patient or a CSV file (try `data/example_patients.csv`) and lets you change the decision threshold.

Re-run the study and the tests:

```bash
jupyter nbconvert --to notebook --execute --inplace final_project.ipynb
python -m pytest
```

The notebook takes about 90 seconds on two CPU cores. One test refits the model and checks the accuracy and recall reported above.

## Structure

```
app/         Streamlit app
data/        Dataset and 12 example patients
figures/     Plots produced by the notebook
models/      Saved pipeline, metadata and model card
report/      Full report (PDF, 31 pages)
results/     Result tables (CSV)
tests/       Tests
```

## Limitations

- 569 patients from one centre, with no external validation.
- The final model was chosen on the same test set that is reported, so its score is slightly optimistic. The gaps between the top models are within the uncertainty of a 114-patient test set.
- The saved model was refitted on all 569 patients after evaluation.

## Data

Wolberg, W., Street, W. and Mangasarian, O. *Breast Cancer Wisconsin (Diagnostic)*. UCI Machine Learning Repository, CC BY 4.0.

## Authors

Mohamed Fouad Rabahi and Mohamed Elamine Saidane, ESI-SBA
