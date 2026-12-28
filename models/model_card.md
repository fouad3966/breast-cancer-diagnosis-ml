# Model card — Breast Cancer Diagnostic Assistant

**Model:** Logistic Regression  
**Target:** 1 = malignant, 0 = benign  
**Training samples:** 569 (refit on training + test after evaluation)  
**Hold-out accuracy:** 0.9912  
**Hold-out malignant recall:** 0.9762  
**Hold-out F1:** 0.9880  
**Hold-out ROC-AUC:** 0.9977  

## Intended use
Educational decision-support prototype for the Wisconsin diagnostic dataset. It estimates the
probability that a breast mass is malignant from 30 numeric nuclear descriptors.

## Limitations
- Single-centre, small dataset (569 patients); no external validation.
- The hold-out set was used once for final model comparison, so the reported score is slightly optimistic.
- The model does not use images, patient history, age or other clinical variables.
- Not a medical device; do not use for clinical decisions.