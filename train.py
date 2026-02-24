"""
Fitness & Health Outcome Prediction - Training Script
Author: Dev Kapania | DoMS, IIT Roorkee Internship (Jun-Jul 2024)

Trains both:
  - Classification model: predict health risk level (Low / Medium / High)
  - Regression model    : predict fitness score (continuous)
"""

import numpy as np
import joblib
import os
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import cross_val_score
from sklearn.metrics import (f1_score, accuracy_score, classification_report,
                             r2_score, mean_squared_error, mean_absolute_error)
import warnings
warnings.filterwarnings('ignore')

DATA_DIR   = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed')
MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
os.makedirs(MODELS_DIR, exist_ok=True)


# ── Data Loading ───────────────────────────────────────
def load_cls_data():
    return (np.load(os.path.join(DATA_DIR, 'X_train_cls.npy')),
            np.load(os.path.join(DATA_DIR, 'X_test_cls.npy')),
            np.load(os.path.join(DATA_DIR, 'y_train_cls.npy')),
            np.load(os.path.join(DATA_DIR, 'y_test_cls.npy')))

def load_reg_data():
    return (np.load(os.path.join(DATA_DIR, 'X_train_reg.npy')),
            np.load(os.path.join(DATA_DIR, 'X_test_reg.npy')),
            np.load(os.path.join(DATA_DIR, 'y_train_reg.npy')),
            np.load(os.path.join(DATA_DIR, 'y_test_reg.npy')))


# ── Classification ─────────────────────────────────────
def train_classifier(X_train, y_train):
    models = {
        'logistic_regression': LogisticRegression(max_iter=1000, random_state=42),
        'random_forest':       RandomForestClassifier(n_estimators=200, random_state=42),
    }
    best_name, best_score, best_model = None, 0, None
    for name, model in models.items():
        model.fit(X_train, y_train)
        cv = cross_val_score(model, X_train, y_train, cv=5, scoring='f1_weighted').mean()
        print(f'  [{name}] CV F1: {cv:.4f}')
        if cv > best_score:
            best_score, best_name, best_model = cv, name, model
    return best_model, best_name, models

def eval_classifier(model, X_test, y_test):
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred,
          target_names=['Low Risk', 'Medium Risk', 'High Risk']))
    print(f'Accuracy : {accuracy_score(y_test, y_pred):.4f}')
    print(f'F1 Score : {f1_score(y_test, y_pred, average="weighted"):.4f}')


# ── Regression ─────────────────────────────────────────
def train_regressor(X_train, y_train):
    models = {
        'ridge':             Ridge(alpha=1.0),
        'gradient_boosting': GradientBoostingRegressor(n_estimators=200, random_state=42),
    }
    best_name, best_score, best_model = None, -999, None
    for name, model in models.items():
        model.fit(X_train, y_train)
        cv = cross_val_score(model, X_train, y_train, cv=5, scoring='r2').mean()
        print(f'  [{name}] CV R²: {cv:.4f}')
        if cv > best_score:
            best_score, best_name, best_model = cv, name, model
    return best_model, best_name, models

def eval_regressor(model, X_test, y_test):
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    print(f'R²   : {r2_score(y_test, y_pred):.4f}')
    print(f'RMSE : {rmse:.4f}')
    print(f'MAE  : {mean_absolute_error(y_test, y_pred):.4f}')


# ── Main ───────────────────────────────────────────────
if __name__ == '__main__':
    print('='*55)
    print('PART A — CLASSIFICATION (Health Risk Level)')
    print('='*55)
    X_tr_c, X_te_c, y_tr_c, y_te_c = load_cls_data()
    best_cls, cls_name, _ = train_classifier(X_tr_c, y_tr_c)
    eval_classifier(best_cls, X_te_c, y_te_c)
    joblib.dump(best_cls, os.path.join(MODELS_DIR, 'best_classifier.pkl'))
    print(f'Saved best classifier: {cls_name}')

    print('\n' + '='*55)
    print('PART B — REGRESSION (Fitness Score)')
    print('='*55)
    X_tr_r, X_te_r, y_tr_r, y_te_r = load_reg_data()
    best_reg, reg_name, _ = train_regressor(X_tr_r, y_tr_r)
    eval_regressor(best_reg, X_te_r, y_te_r)
    joblib.dump(best_reg, os.path.join(MODELS_DIR, 'best_regressor.pkl'))
    print(f'Saved best regressor: {reg_name}')

    print('\nTraining complete!')
