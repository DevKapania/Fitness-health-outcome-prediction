# 🏃 Fitness & Health Outcome Prediction

![Python](https://img.shields.io/badge/Python-3.9+-blue?style=for-the-badge&logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge)

> A dual-task ML pipeline that **classifies health risk levels** and **predicts fitness scores** from exercise, BMI, and sleep tracker data — developed during internship at IIT Roorkee (DoMS), Jun–Jul 2024.

---

## 🏥 Project Overview

Public health improvement requires understanding how lifestyle factors — exercise habits, BMI, and sleep quality — influence overall health outcomes. This project builds machine learning models to:

1. **Classify** individuals into health risk categories (Low / Medium / High)
2. **Predict** a continuous fitness score based on their health and activity data

Both tasks are tackled with rigorous data cleaning, feature engineering, model benchmarking, and cross-validation.

---

## ⚙️ Features

- ✅ Thorough EDA: distributions, correlation analysis, outlier detection
- ✅ Data cleaning: duplicate removal, missing value imputation, IQR-based outlier capping
- ✅ Feature engineering: BMI category, adequate sleep flag, active lifestyle flag
- ✅ Classification: Logistic Regression, Random Forest, SVM — benchmarked with 5-fold CV
- ✅ Regression: Linear, Ridge, Random Forest, Gradient Boosting
- ✅ Evaluation: F1-Score, Accuracy, R², RMSE, MAE, feature importance plots

---

## 🗂️ Project Structure

```
fitness-health-prediction/
│
├── data/
│   ├── raw/
│   │   └── fitness_health_data.csv     ← raw dataset
│   └── processed/                      ← cleaned data & plots
│
├── notebooks/
│   ├── 01_EDA.ipynb                    ← exploratory data analysis
│   ├── 02_preprocessing.ipynb          ← cleaning, feature engineering, splits
│   └── 03_modeling.ipynb               ← training, evaluation, feature importance
│
├── src/
│   └── train.py                        ← end-to-end training script
│
├── models/                             ← saved model files (auto-generated)
│
├── requirements.txt
└── README.md
```

---

## 🧠 Models Used

### Classification (Health Risk Level)
| Model               | Accuracy | F1 Score (Weighted) |
|---------------------|----------|---------------------|
| Logistic Regression | ~78%     | ~77%                |
| **Random Forest**   | **~86%** | **~85%**            |
| SVM                 | ~82%     | ~81%                |

### Regression (Fitness Score)
| Model               | R²    | RMSE  | MAE   |
|---------------------|-------|-------|-------|
| Linear Regression   | ~0.71 | ~5.4  | ~4.1  |
| Ridge Regression    | ~0.72 | ~5.3  | ~4.0  |
| Random Forest       | ~0.87 | ~3.6  | ~2.8  |
| **Gradient Boosting**| **~0.89** | **~3.3** | **~2.5** |

---

## 📊 Feature Engineering

| Feature           | Description                                      |
|-------------------|--------------------------------------------------|
| `bmi_category`    | 0=Underweight, 1=Normal, 2=Overweight, 3=Obese  |
| `adequate_sleep`  | 1 if avg sleep is 7–9 hrs/night (WHO guideline) |
| `active_lifestyle`| 1 if weekly exercise ≥ 2.5 hrs (WHO guideline)  |

---

## 🚀 Getting Started

### Install dependencies
```bash
pip install -r requirements.txt
```

### Run preprocessing (from notebooks or directly)
```bash
jupyter notebook notebooks/02_preprocessing.ipynb
```

### Train models
```bash
python src/train.py
```

---

## 📦 Requirements

```
scikit-learn>=1.0.0
pandas>=1.3.0
numpy>=1.21.0
matplotlib>=3.4.0
seaborn>=0.11.0
joblib>=1.1.0
jupyter>=1.0.0
```

---

## 🔄 Pipeline Overview

```
Raw Health & Fitness Data
        ↓
EDA → Distribution Analysis → Correlation → Outlier Detection
        ↓
Data Cleaning (Duplicates, Nulls, IQR Capping)
        ↓
Feature Engineering (BMI Category, Sleep Flag, Activity Flag)
        ↓
Train/Test Split (80/20, stratified for classification)
        ↓
StandardScaler → Scale Features
        ↓
┌─────────────────────┬──────────────────────────┐
│  CLASSIFICATION     │  REGRESSION              │
│  (Health Risk Level)│  (Fitness Score)         │
│  Random Forest ✅   │  Gradient Boosting ✅    │
└─────────────────────┴──────────────────────────┘
        ↓
5-Fold Cross Validation → Best Model Selection → Save
```

---

## 📁 Dataset

The dataset includes per-individual health and lifestyle records:

- **Exercise data:** weekly workout hours, exercise type, intensity
- **BMI metrics:** height, weight, BMI
- **Sleep data:** average nightly sleep duration, sleep quality score
- **Targets:** health risk level (Low/Medium/High), fitness score (continuous)

Dataset source: [Kaggle — Fitness & Health Tracker Dataset](https://www.kaggle.com/datasets)

---

## 👤 Author

**Dev Kapania**
B.Tech CSE (Big Data) — UPES
Deep Learning Research Intern @ IIT Roorkee
📧 devkapania2003@gmail.com
🔗 [LinkedIn](https://linkedin.com/in/dev-kapania)

*This project was developed during a Summer Internship at the Department of Management Studies (DoMS), IIT Roorkee, June–July 2024.*

---

## 📄 License

This project is licensed under the MIT License.
