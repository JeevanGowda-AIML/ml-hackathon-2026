# SmartFactory: Machine Failure Prediction (Predictive Maintenance)

> **Machine Learning Hackathon (`B24CI53` — Dept. of CSE (AI & ML), DBIT)**  
> **Dataset:** AI4I 2020 Predictive Maintenance Dataset (`ai4i2020.csv` | 10,000 records × 14 columns)  
> **Best Model:** Balanced Random Forest (`200` trees, `max_depth=10`) with Cost-Optimal Threshold `t = 0.35` (`PR-AUC = 0.8777` | `ROC-AUC = 0.9848` | `Recall = 85.29%`)

---

## 1. Problem Statement

Unexpected machine breakdowns in manufacturing lines cause costly downtime, equipment damage, and safety hazards. Using historical industrial sensor telemetry—**air temperature**, **process temperature**, **rotational speed**, **torque**, **tool wear**, and **product quality tier (`Type`)**—this project builds a leak-free Predictive Maintenance pipeline to detect abnormal operating states and predict **`Machine failure` (`1` vs. `0`)** before breakdowns occur.

---

## 2. Dataset Audit & Anti-Leakage Guardrails

Direct inspection of `ai4i2020.csv` revealed:
- **10,000 rows × 14 columns**, **0 missing values**, **0 duplicate rows**.
- **Extreme Class Imbalance:** `9,661` Normal (`96.61%`) vs. `339` Failures (`3.39%`) — making Accuracy a misleading metric ("The 96.61% Accuracy Trap").
- **Strict Target Leakage Removed:** Dropped `UDI`, `Product ID`, and all 5 post-failure diagnostic flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`). In this dataset, `TWF | HDF | PWF | OSF` matches `Machine failure` on **`99.91%` of rows**; keeping them would turn prediction into a trivial lookup.
- **Outliers Retained Intentionally:** Extreme high `Torque [Nm]` and low/high `Rotational speed [rpm]` readings correspond to genuine machine failures (`Machine failure == 1`), so no sensor rows were deleted.
- **Zero Preprocessing Leakage:** Performed a stratified `80/20` split (`8,000` train / `2,000` test, preserving the `3.39%` failure rate) **before** fitting `StandardScaler` or applying training-only `SMOTE`.

---

## 3. Exploratory Data Analysis (EDA)

| Class Imbalance (`96.61%` vs `3.39%`) | Sensor Distributions (Normal vs. Failed) |
| :---: | :---: |
| ![Class Distribution](SmartFactory_Notebook/eda_class_balance.png) | ![Sensor Boxplots](SmartFactory_Notebook/eda_sensor_boxplots.png) |

| Torque vs. Rotational Speed Boundaries | Sensor & Target Correlation Heatmap |
| :---: | :---: |
| ![Torque vs RPM](SmartFactory_Notebook/eda_torque_vs_rpm.png) | ![Correlation Heatmap](SmartFactory_Notebook/eda_correlation_heatmap.png) |

**Key EDA Insights:**
- `Air temperature [K]` and `Process temperature [K]` are strongly correlated (`r = 0.8761`).
- `Rotational speed [rpm]` and `Torque [Nm]` are strongly inversely correlated (`r = -0.8750`), forming non-linear hyperbolic power failure boundaries.

---

## 4. Physics-Informed Feature Engineering

To help models—especially linear classifiers—capture underlying physical failure boundaries, we engineered 3 domain-specific features:

1. **Temperature Differential (`Temp_Diff`):** `Process temperature [K] - Air temperature [K]` *(captures heat dissipation efficiency)*
2. **Mechanical Power (`Power_W`):** `Torque [Nm] × (Rotational speed [rpm] × 2π / 60)` *(captures mechanical power in Watts)*
3. **Overstrain Index (`Overstrain`):** `Tool wear [min] × Torque [Nm]` *(captures cumulative mechanical stress on worn tools)*

**Baseline Impact (Untuned Logistic Regression, Default `t = 0.50`):**
- **Raw Sensors Only (6 features):** Recall `0.1029` | F1 `0.1772` | PR-AUC `0.4238`
- **Raw + Physics Features (9 features):** Recall **`0.1765`** (+71.5% relative) | F1 **`0.2697`** (+52.2% relative) | PR-AUC **`0.4686`**

---

## 5. Model Comparison & Feature Importance

We compared core syllabus models (**Logistic Regression**, **Decision Tree**, **KNN with training-only SMOTE**) alongside **Random Forest** and an unsupervised **Isolation Forest** anomaly detection check:

| Model | Recall (Class 1) | Precision (Class 1) | F1 (Class 1) | PR-AUC | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (`class_weight='balanced'`)** | **0.8824** | 0.1780 | 0.2963 | 0.4336 | 0.9393 |
| **Decision Tree (`max_depth=6, balanced`)** | 0.8235 | 0.3889 | 0.5283 | 0.7731 | 0.8568 |
| **KNN (`k=5, Train-Only SMOTE`)** | 0.7353 | 0.3333 | 0.4587 | 0.3904 | 0.9003 |
| **Random Forest (`200 trees, balanced`) [BEST]** | 0.7941 | **0.9643** | **0.8710** | **0.8777** | **0.9848** |
| *Isolation Forest (Unsupervised Bonus)* | 0.1765 | 0.2143 | 0.1935 | — | — |

| Precision-Recall Curves (Test Set) | Random Forest Feature Importance |
| :---: | :---: |
| ![PR Curves](SmartFactory_Notebook/r2_pr_curves.png) | ![Feature Importance](SmartFactory_Notebook/r2_feature_importance.png) |

---

## 6. Cost-Optimal Threshold Tuning & Error Analysis

In a real factory, a **missed breakdown (False Negative)** causes unplanned downtime, equipment damage, and safety risks—making it far more costly than a **false inspection alarm (False Positive)**.

Using **5-fold `StratifiedKFold` out-of-fold probabilities** on the training set to minimize `Factory Cost = 10 × FN + 1 × FP`:
- **Default Threshold (`t = 0.50`):** Recall `0.7941` (`54/68` caught), Precision `0.9643`, F1 `0.8710`, Test Cost = `142`.
- **Cost-Optimal Threshold (`t = 0.35`):** **Recall `0.8529` (`58/68` caught)**, Precision `0.6905`, F1 `0.7632`, **F2 `0.8146`**, Test Cost drops to **`126`** (`TN=1906, FP=26, FN=10, TP=58`).

| Confusion Matrix (Test Set) | FN vs. FP Factory Cost & Recall Trade-Off |
| :---: | :---: |
| ![Confusion Matrix](SmartFactory_Notebook/r2_confusion_matrix.png) | ![Cost Threshold Analysis](SmartFactory_Notebook/r3_cost_threshold_analysis.png) |

### Error Analysis & Maintenance Recommendations
- **100% of Power (`PWF`) and Overstrain (`OSF`) failures were caught.** Of the `10` missed failures (`FN`), `7` were late-stage Tool Wear failures (`198–246 min`), `1` was `HDF`, and `2` had no specific sub-failure flag.
- **Factory Recommendations:**
  1. Monitor **`Power_W`** for electrical/mechanical power boundary violations.
  2. Schedule preventive tool inspection when **`Overstrain`** rises or **`Tool wear > 200 min`**.
  3. Trigger cooling checks when **`Temp_Diff`** drops abnormally low.

---

## 7. Final Test Predictions (`test_predictions.csv`)

Exported `2,000` test predictions (`Record ID`, `Predicted failure`) at the cost-optimal threshold `t = 0.35`: **`1,916` Normal (`95.80%`)** and **`84` Predicted Failures (`4.20%`)**.

![Test Predictions Visualization](SmartFactory_Notebook/r3_test_predictions_summary.png)

---

## 8. Repository Structure

```text
├── ai4i2020.csv                                  # UCI AI4I 2020 dataset (10,000 x 14)
├── SmartFactory_Notebook/
│   ├── SmartFactory_Round1.ipynb                 # Complete reproducible notebook (Rounds 1–3)
│   ├── test_predictions.csv                      # Final test predictions (Record ID, Predicted failure)
│   ├── eda_class_balance.png                     # Class imbalance chart
│   ├── eda_sensor_boxplots.png                   # Sensor boxplots (Normal vs Failed)
│   ├── eda_torque_vs_rpm.png                     # Torque vs RPM scatter plot
│   ├── eda_correlation_heatmap.png               # Correlation matrix
│   ├── r2_pr_curves.png                          # Precision-Recall curve comparison
│   ├── r2_feature_importance.png                 # Random Forest feature importance
│   ├── r2_confusion_matrix.png                   # Confusion matrix
│   ├── r3_cost_threshold_analysis.png            # Factory cost & recall threshold sweep
│   └── r3_test_predictions_summary.png           # Test predictions summary & operating space map
├── .gitignore
└── README.md                                     # Project documentation & results
```

---

## How to Run

1. Open `SmartFactory_Notebook/SmartFactory_Round1.ipynb` in **VS Code (Jupyter)** or **Google Colab**.
2. Ensure `ai4i2020.csv` is in the parent directory (or same directory as the notebook).
3. Click **Restart & Run All** — all 11 code cells execute top-to-bottom, regenerating all plots and `test_predictions.csv`.
