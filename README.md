# 🎓 Student Performance Predictor

A data science project that predicts students' final marks from academic and personal factors using machine learning regression models.

## Overview

This project covers a full ML pipeline: loading a synthetic student dataset, preprocessing it (missing values, encoding, scaling), exploring relationships between features and final marks, training three regression models, evaluating and comparing them, and identifying which factors matter most.

## Dataset

**File:** `student_performance.csv`

Synthetic dataset of **608 students**.

| Column | Description |
|---|---|
| `Study Hours` | Average study hours per day |
| `Attendance` | Attendance percentage |
| `Previous Score` | Score from a previous exam/term |
| `Assignments Score` | Average assignment score |
| `Gender` | Male / Female |
| `Parent Education` | High School / Bachelors / Masters / PhD |
| `Extracurricular` | Whether the student participates (Yes/No) |
| `Sleep Hours` | Average sleep hours per day |
| `Final Marks` | **Target** — final exam marks |

## Pipeline

1. **Data Collection** — load `student_performance.csv` into a pandas DataFrame.
2. **Data Preprocessing**
   - Impute missing numeric values with the median, categorical values with the mode
   - Remove duplicate rows
   - Encode categorical columns: `Gender` (binary), `Extracurricular` (binary), `Parent Education` (ordinal: High School → PhD)
   - Scale numeric features with `StandardScaler` (for Linear Regression)
   - Train/test split (80/20)
3. **Exploratory Data Analysis (EDA)**
   - Correlation heatmap of all features vs. `Final Marks`
   - Scatter plots: Study Hours vs. Marks, Attendance vs. Marks
   - Distribution of Final Marks
   - Boxplots of Final Marks by Parent Education and Extracurricular participation
4. **Model Building** — train three regressors:
   - **Linear Regression** (baseline, uses scaled features)
   - **Decision Tree Regressor**
   - **Random Forest Regressor** (typically the most accurate & robust)
5. **Training & Testing** — compare predicted vs. actual marks for all three models side by side.
6. **Evaluation** — score each model with **MAE**, **MSE**, and **R²**, plus a feature-importance chart from the Random Forest model.
7. **Conclusion** — summary of findings and best-performing model.

## Files

```
.
├── Student_Performance_Predictor.ipynb   # Main notebook (full pipeline)
├── student_performance.csv               # Raw input data
└── README.md
```

Running the notebook also saves several plots to the working directory: `correlation_heatmap.png`, `scatter_study_attendance.png`, `marks_distribution.png`, `marks_by_category.png`, `model_comparison_r2.png`, and `feature_importance.png`.

## Requirements

- Python 3.8+
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn

Install with:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## Usage

1. Place `student_performance.csv` in the same directory as the notebook.
2. Launch Jupyter and open `Student_Performance_Predictor.ipynb`:
   ```bash
   jupyter notebook Student_Performance_Predictor.ipynb
   ```
3. Run all cells in order — later cells depend on DataFrames/models created earlier (`df`, `df_encoded`, `X_train`/`X_test`, `lr_model`, `dt_model`, `rf_model`, etc.).

## Key Findings

- **Previous Score**, **Study Hours**, and **Attendance** are the features most strongly (positively) correlated with Final Marks.
- Among the three models, **Random Forest Regressor** achieves the best R² and lowest error, capturing non-linear relationships better than the linear and single-tree baselines.
- Preprocessing (imputation, encoding, scaling) and feature selection were key to getting clean, comparable model inputs.

## License

For educational/demo purposes.
