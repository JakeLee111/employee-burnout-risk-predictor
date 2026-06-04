# 🔥 Burnout Predictor

A machine learning project that analyzes employee work habits to predict burnout scores and classify burnout risk levels using Linear Regression and Decision Tree models.

---

## 📁 Dataset

**File:** `Work burnout.csv`

| Feature | Type | Description |
|---|---|---|
| `user_id` | Numerical | Employee identifier |
| `day_type` | Categorical | Weekday or Weekend |
| `work_hours` | Numerical | Daily hours worked |
| `screen_time_hours` | Numerical | Daily screen time |
| `meetings_count` | Numerical | Number of meetings per day |
| `breaks_taken` | Numerical | Number of breaks taken |
| `after_hours_work` | Numerical | Hours worked after office hours |
| `sleep_hours` | Numerical | Hours of sleep |
| `task_completion_rate` | Numerical | Rate of tasks completed |
| `burnout_score` | Numerical | Continuous burnout severity score |
| `burnout_risk` | Categorical | Risk label — Low / Medium / High |

---

## 🔬 Project Phases

### Phase 1 — Exploratory Data Analysis
- Encoded `day_type` as binary (Weekend = 1, Weekday = 0)
- Checked for null values (none found)
- Visualized distributions via histograms
- Explored relationships between `work_hours`, `screen_time_hours`, and `burnout_score` using regression plots

### Phase 2 — Linear Regression (Burnout Score Prediction)
- **Target:** `burnout_score` (continuous)
- **Task:** Regression
- **Split:** 80/20 train-test, `random_state=42`

**Results:**

| Metric | Value | Interpretation |
|---|---|---|
| MAE | 4.80 | Predictions off by ~4.8 points on average |
| RMSE | 6.13 | Larger errors penalized; still within ~6 points |
| R² | 0.933 | Model explains 93.3% of variance in burnout score |

**Key finding:** `screen_time_hours` has the largest positive impact on burnout score.

### Phase 3 — Decision Tree Classifier (Burnout Risk Classification)
- **Target:** `burnout_risk` (Low / Medium / High)
- **Task:** Classification
- **Split:** 80/20 train-test, `random_state=42`

**Results:**

| Metric | Value |
|---|---|
| Accuracy | 95.83% |

> ⚠️ **Note:** High accuracy without pruning or depth limits may indicate overfitting. Validate with cross-validation before deploying.

### Phase 4 — Model Comparison & Conclusion

The two models are not directly comparable as they solve different problems:

| | Linear Regression | Decision Tree |
|---|---|---|
| **Predicts** | Exact burnout score | Risk category |
| **Best for** | Tracking gradual changes over time | HR decision-making (act/no-act) |
| **Strength** | Strong R² on this dataset | Captures nonlinear thresholds |
| **Weakness** | Extrapolates linearly on extreme values | Prone to overfitting if unpruned |

---

## ⚙️ Setup & Requirements

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

Run the notebook:
```bash
jupyter notebook burnoutPredictor.ipynb
```

---

## 📊 Recommended Validation (Next Steps)

```python
# Cross-validate the Decision Tree to check for overfitting
from sklearn.model_selection import cross_val_score
scores = cross_val_score(model, X, y, cv=5)
print(f"CV Accuracy: {scores.mean():.4f} ± {scores.std():.4f}")
```

```python
# Use correct regression metrics for Linear Regression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

print('MAE: ', mean_absolute_error(y_test, y_pred))
print('RMSE:', np.sqrt(mean_squared_error(y_test, y_pred)))
print('R²:  ', r2_score(y_test, y_pred))
```
# employee-burnout-risk-predictor
