# Profiling Student Generative AI Engagement and Predicting Exam Anxiety 

## CSC 6740 — Data Mining — Instructor: Dr. Jingyu Liu

Georgia State University | Fall 2026

### A Project by Cecilia Muniz Siqueira

### Overview

This project combines unsupervised clustering, association rule mining, and supervised classification with model explainability across the full **50,000-record** student dataset (16 features, without downsampling):

1. **Behavioral Archetype Discovery (PCA + K-Means):** Scales six core numerical and ordinal features (`Weekly_GenAI_Hours`, `Traditional_Study_Hours`, `Perceived_AI_Dependency`, `Anxiety_Level_During_Exams`, `Skill_Retention_Score`, `GPA_Delta`) and segments students into **4 distinct behavioral archetypes** (`Balanced High-Retention`, `Traditional High-Effort`, `AI-Dependent Strugglers`, and `Low-Engagement Cohort`).
2. **Association Rule Mining (Apriori):** Discretizes the same six core behavioral and academic features into interpretable category tiers and extracts frequent, directional co-occurrence patterns (`min_support=0.10`, `lift > 1.0`, `confidence > 0.5`, yielding **567 strong rules** covering 5,000+ students per rule while filtering out weak or reverse associations).
3. **Exam Anxiety Prediction & Explainability (Random Forest + 5×3 Nested CV + SHAP):** Predicts three quantile-based exam anxiety tiers (`0 = Low`, `1 = Medium`, `2 = High`) from `Anxiety_Level_During_Exams` and explains feature impacts on **High Anxiety (`Class 2`)** via a consensus `RandomForestClassifier` and `shap.TreeExplainer`.

### Pipeline Architecture & Validation Design

- **Target Construction & Leakage Prevention:** `Anxiety_Level_During_Exams` is binned into three quantile classes (`pd.qcut(..., q=3, labels=[0, 1, 2])`). Direct target and identifier columns (`Student_ID`, `Anxiety_Level_During_Exams`, `Target_Anxiety_Class`, `Target_High_Anxiety`) are excluded prior to one-hot encoding (`pd.get_dummies(..., drop_first=True)`).
- **5×3 Stratified Nested Cross-Validation (50,000 rows):**
  - **Outer Loop (`StratifiedKFold(n_splits=5)`):** Splits data into 80% outer training (~40,000 rows) and 20% held-out outer test (~10,000 rows) per fold, collecting out-of-fold predictions (`oof_true`, `oof_pred`) across all 50,000 students for unbiased generalization evaluation.
  - **Inner Loop (`StratifiedKFold(n_splits=3)`):** `GridSearchCV` tunes `n_estimators`, `max_depth`, `min_samples_split`, and `min_samples_leaf` strictly inside each outer training split (~26,667 inner train / ~13,333 inner validation rows per inner split) before refitting on the 80% outer training set.
- **SHAP Consensus Model:** Fits a standalone `RandomForestClassifier` on a dedicated 80/20 stratified split using the modal hyperparameters selected across the 5 nested CV folds, then computes SHAP values on `X_test_shap.iloc[:1500]`.

### Key Results

- **Behavioral Segmentation (PCA + K-Means):** The first 4 principal components capture **84.4%** of variance (`PC1` AI Reliance & Stress at 32.9%, `PC2` Academic Momentum at 23.2%, `PC3` Skill Retention at 14.7%, `PC4` Exam Anxiety at 13.6%), separating high-effort traditional learners (`Cluster 1`, `+0.32` mean `GPA_Delta`) from heavy AI-dependent strugglers (`Cluster 2`, `24.86` weekly GenAI hours, `68.25` retention score).
- **Association Rule Mining (567 Filtered Rules):**
  - **Top Lift Rule (`lift = 1.403`, `confidence = 85.1%`, `support = 0.106`):** `NonPositive_GPA_Delta -> Low_Study`, linking non-positive GPA shifts to low traditional study hours.
  - **Protective Behavioral Bundle (`support = 0.199–0.208`, `lift` up to `1.307`, `confidence` up to `89.8%`):** Low AI dependency (`Low_Dep`), low GenAI usage (`Low_AI`), moderate study time (`Med_Study`), high retention (`High_Retention`), low exam anxiety (`Low_Anxiety`), and positive GPA gains (`Positive_GPA_Delta`) co-occur across ~20% of the student cohort.
- **Nested CV Classification Performance:**
  - **Overall Accuracy:** **45.07% (±0.56%)** across 5 outer folds—outperforming the **33.33%** three-class baseline by **+11.74 percentage points**, with `n_estimators=250` winning every fold and regularized tree depths (`max_depth` in `6–10`).
  - **Out-of-Fold Class Breakdown (50,000 records):** `Low (0)` achieves **0.451** precision / **0.785** recall (`F1 = 0.573`), `Medium (1)` achieves **0.368** precision / **0.201** recall (`F1 = 0.260`), and `High (2)` achieves the highest precision at **0.556** with **0.292** recall (`F1 = 0.383`).
- **Top Predictive Features & High-Anxiety Drivers (`SHAP` Class 2):**
  - `Weekly_GenAI_Hours`, `Perceived_AI_Dependency`, and `Institutional_Policy_Strict_Ban` rank highest in mean Gini importance across folds and push SHAP values toward **High Anxiety (`Class 2`)**.
  - `Institutional_Policy_Allowed_With_Citation`, `Burnout_Risk_Level_Low`, and lower `Perceived_AI_Dependency` shift SHAP predictions away from high exam anxiety.