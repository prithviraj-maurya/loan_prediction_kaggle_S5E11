# 🎯 **Loan Default Prediction — Kaggle Playground S5E11**

Competition Link: https://www.kaggle.com/competitions/playground-series-s5e11/overview

### **Final Leaderboard AUC: 0.9237 (Rank: 1677)**

```
──────────────────────────────────────────────────────────────
  Loan Default Prediction (Kaggle) — Final AUC: 0.9237
  Feature Engineering • Target Encoding • Blending • XGB Residual Boost
──────────────────────────────────────────────────────────────
```

A complete end-to-end machine learning pipeline built for the Kaggle Playground Series S5E11.
This solution focuses heavily on:

* **Strong Feature Engineering**
* **Categorical Encodings (Target Encoding + Frequency + OHE)**
* **Model Blending**
* **Two-Stage Residual Boosting**
* **GPU-accelerated training (CatBoost + LightGBM + XGBoost)**

The project reflects several iterations, including reproducing the **2nd place** solution’s feature engineering strategy.

---

# 🏆 **Results Overview**

| Stage   | Model(s)                  | Technique                                | CV AUC | LB AUC     |
| ------- | ------------------------- | ---------------------------------------- | ------ | ---------- |
| Stage 1 | CatBoost / LightGBM       | TE, freq, FE, balanced classes           | ~0.86  | –          |
| Stage 2 | XGBoost                   | residual boosting (`base_margin=logits`) | ~0.92  | **0.9237** |
| Final   | Blending + FE refinements | averaging + tuned FE                     | –      | **0.9237** |

Your final Kaggle rank: **1677 / 5000+ competitors**

---

# 🧠 **Key Techniques & Contributions**

## ✔ 1. **Advanced Feature Engineering**

This was the biggest driver of score improvement.
Techniques implemented:

### **Numerical Engineering**

* `monthly_income = annual_income / 12`
* `installment_to_income`
* `credit_utilization`
* `balance_to_income`
* `stability_score` (credit_score–DTI composite)

### **Rounding Buckets**

Created 1s, 10s, 100s rounding for:
`annual_income`, `loan_amount`, `credit_score`, `interest_rate`

### **Frequency Encoding**

For **every categorical** + some numeric fields:

```
{feature}_freq
```

### **Interaction Features**

Top-30 pairwise interactions among:

* credit_score
* loan_amount
* DTI
* interest_rate
* grade, subgrade
* employment_status, education_level, etc.

This FE set mirrors the approach of top-ranked solutions.

---

## ✔ 2. **Target Encoding (OOF-safe + smoothed)**

Custom built:

* Out-of-fold safe
* Empirical Bayes smoothing
* Supports mean + count encodings
* Prevents data leakage between folds
* Used for **Stage 1 encoding** applied globally for Stage 2 consistency

---

## ✔ 3. **Stage-1 → Stage-2 Residual Boosting**

A key idea inspired by high-rank solutions.

### **Stage 1**

Train a strong base classifier (CatBoost/LightGBM) on external 20k dataset:

* Predict **probabilities** → convert to **logits**
* Generate logits for both Kaggle train & test

### **Stage 2**

Train XGBoost on Kaggle data with:

```
base_margin = stage1_logits
```

The model learns the **residual** mistakes from Stage 1
→ often a **+0.005–0.010 LB gain** on Kaggle Prob competitions.

---

## ✔ 4. **Blending (CatBoost + LGB + XGB)**

Blended predictions over:

* Stage1 CatBoost
* Stage1 LightGBM
* Stage2 XGBoost
* Optionally CatBoost-L2, small trees, and tuned depths

Weighted average:

```
final = 0.4*xgb + 0.3*cat + 0.3*lgb
```

(You can tune weights; simple averaging worked well.)

---

# 🏗️ **Pipeline Architecture**

```mermaid
flowchart TD

A[Raw Kaggle Data] --> B[Feature Engineering]
B --> C[Encoding Layer<br/>TE + Frequency + Rounding + Interactions]

C --> D1[Stage 1 Model<br/>CatBoost/LightGBM<br/>Trained on External 20k]
D1 --> E[Compute Stage1 Logits]

E --> F[XGBoost Stage 2<br/>base_margin = logits]
F --> G[Final Predictions]

style A fill:#d4f1ff,stroke:#036
style B fill:#f3ffe0,stroke:#060
style C fill:#fff8dc,stroke:#a67c00
style D1 fill:#ffe0f0,stroke:#a40050
style E fill:#e0e0ff,stroke:#333
style F fill:#ffe8c2,stroke:#cc6600
style G fill:#d2ffd2,stroke:#006600
```

---

# 📁 **Repository Structure**

```
loan-default-kaggle/
│
├── src/
│   ├── feature_engineering.py
│   ├── encoders.py
│   ├── stage1.py
│   ├── stage2.py
│   ├── blend.py
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_stage1_training.ipynb
│   ├── 04_stage2_boosting.ipynb
│   ├── 05_blending.ipynb
│
├── submissions/
│   ├── submission_final.csv
│   ├── submission_stage1.csv
│   ├── submission_stage2.csv
│
├── figures/
│   ├── architecture.png
│   ├── metrics.png
│
└── README.md
```

---

# 🚀 **How to Run**

### **Environment**

```
Python 3.10+
XGBoost >= 2.0 (GPU)
LightGBM GPU
CatBoost GPU
```

### **Training Pipeline**

```
python src/stage1.py
python src/stage2.py
python src/blend.py
```

---

# 🎓 **What I Learned**

This project helped me master:

* Handling **high-cardinality categoricals** in tabular ML
* Designing **robust CV-safe target encoders**
* Building **stacked 2-stage architectures**
* Why **logits + residual boosting** often outperform single models
* Engineering **competition-level features** inspired by top solutions
* Running **GPU-accelerated ML workflows** on Kaggle T4 GPUs
* When to blend vs. when to stack models in tabular problems

---

# 🌟 **Future Improvements**

* Add Optuna hyperparameter sweeps
* Try monotonic constraints
* Explore TabPFN as Stage 1
* Attempt neural tabular models like SAINT / FT-Transformer
* Add SHAP interpretability

---