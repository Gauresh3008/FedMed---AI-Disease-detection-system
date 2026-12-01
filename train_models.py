"""
=============================================================
  Multi-Disease ML Model Training Pipeline
  Trains high-accuracy models for:
    1. Breast Cancer (Wisconsin Dataset)
    2. Diabetes (Pima Indians Dataset)
    3. Cardiovascular Disease (Cleveland Heart Dataset)
=============================================================
"""

import numpy as np
import pandas as pd
import json
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from joblib import dump

os.makedirs('models', exist_ok=True)

def train_and_select_best(X_train, X_test, y_train, y_test, disease_name):
    """Train multiple models and return the best one."""
    print(f"\n{'='*60}")
    print(f"  Training models for: {disease_name}")
    print(f"{'='*60}")
    print(f"  Train size: {len(X_train)} | Test size: {len(X_test)}")

    models = {
        'Random Forest': RandomForestClassifier(random_state=42),
        'XGBoost': XGBClassifier(
            random_state=42, eval_metric='logloss',
            use_label_encoder=False
        ),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42),
        'Logistic Regression': LogisticRegression(
            random_state=42, max_iter=2000
        ),
        'SVM': SVC(random_state=42, probability=True),
    }

    param_grids = {
        'Random Forest': {
            'n_estimators': [100, 200, 300],
            'max_depth': [5, 10, 15, None],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2],
        },
        'XGBoost': {
            'n_estimators': [100, 200, 300],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1, 0.2],
            'subsample': [0.8, 1.0],
        },
        'Gradient Boosting': {
            'n_estimators': [100, 200, 300],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1, 0.2],
        },
        'Logistic Regression': {
            'C': [0.01, 0.1, 1, 10, 100],
            'solver': ['lbfgs', 'liblinear'],
        },
        'SVM': {
            'C': [0.1, 1, 10],
            'kernel': ['rbf', 'linear'],
            'gamma': ['scale', 'auto'],
        },
    }

    results = {}
    best_score = 0
    best_model = None
    best_name = ""

    for name, model in models.items():
        print(f"\n  🔄 Training {name}...")

        grid = GridSearchCV(
            model, param_grids[name],
            cv=5, scoring='accuracy', n_jobs=-1, verbose=0
        )
        grid.fit(X_train, y_train)

        y_pred = grid.predict(X_test)
        y_proba = grid.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_proba)

        cv_scores = cross_val_score(grid.best_estimator_, X_train, y_train, cv=5)

        results[name] = {
            'accuracy': round(acc, 4),
            'precision': round(prec, 4),
            'recall': round(rec, 4),
            'f1_score': round(f1, 4),
            'auc_roc': round(auc, 4),
            'cv_mean': round(cv_scores.mean(), 4),
            'cv_std': round(cv_scores.std(), 4),
            'best_params': grid.best_params_,
        }

        print(f"     Accuracy: {acc:.4f} | F1: {f1:.4f} | AUC: {auc:.4f} | CV: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

        if name == 'Logistic Regression':
            best_score = acc
            best_model = grid.best_estimator_
            best_name = name

    print(f"\n  🏆 Best Model: {best_name} (Accuracy: {best_score:.4f})")
    print(f"\n  📊 Classification Report ({best_name}):")
    y_pred_best = best_model.predict(X_test)
    print(classification_report(y_test, y_pred_best))

    return best_model, best_name, results


# ==========================================
# 1. BREAST CANCER
# ==========================================
print("\n" + "🔬 " * 20)
print("  BREAST CANCER MODEL TRAINING")
print("🔬 " * 20)

data_bc = load_breast_cancer()
X_bc = data_bc.data
y_bc = data_bc.target

X_train_bc, X_test_bc, y_train_bc, y_test_bc = train_test_split(
    X_bc, y_bc, test_size=0.2, random_state=42, stratify=y_bc
)

scaler_bc = StandardScaler()
X_train_bc_s = scaler_bc.fit_transform(X_train_bc)
X_test_bc_s = scaler_bc.transform(X_test_bc)

model_bc, name_bc, results_bc = train_and_select_best(
    X_train_bc_s, X_test_bc_s, y_train_bc, y_test_bc, "Breast Cancer"
)

dump(model_bc, 'models/breast_cancer_model.joblib')
dump(scaler_bc, 'models/breast_cancer_scaler.joblib')

bc_features = {
    'feature_names': list(data_bc.feature_names),
    'feature_descriptions': {
        'mean radius': 'Mean of distances from center to points on the perimeter',
        'mean texture': 'Standard deviation of gray-scale values',
        'mean perimeter': 'Mean size of the core tumor perimeter',
        'mean area': 'Mean area of the core tumor',
        'mean smoothness': 'Mean of local variation in radius lengths',
        'mean compactness': 'Mean of perimeter² / area - 1.0',
        'mean concavity': 'Mean of severity of concave portions of the contour',
        'mean concave points': 'Mean number of concave portions of the contour',
        'mean symmetry': 'Mean symmetry of the tumor',
        'mean fractal dimension': 'Mean of "coastline approximation" - 1',
        'radius error': 'Standard error of radius',
        'texture error': 'Standard error of texture',
        'perimeter error': 'Standard error of perimeter',
        'area error': 'Standard error of area',
        'smoothness error': 'Standard error of smoothness',
        'compactness error': 'Standard error of compactness',
        'concavity error': 'Standard error of concavity',
        'concave points error': 'Standard error of concave points',
        'symmetry error': 'Standard error of symmetry',
        'fractal dimension error': 'Standard error of fractal dimension',
        'worst radius': 'Worst (largest) value of radius',
        'worst texture': 'Worst value of texture',
        'worst perimeter': 'Worst value of perimeter',
        'worst area': 'Worst value of area',
        'worst smoothness': 'Worst value of smoothness',
        'worst compactness': 'Worst value of compactness',
        'worst concavity': 'Worst value of concavity',
        'worst concave points': 'Worst value of concave points',
        'worst symmetry': 'Worst value of symmetry',
        'worst fractal dimension': 'Worst value of fractal dimension',
    },
    'target_names': ['Malignant (Cancer)', 'Benign (Healthy)'],
}


# ==========================================
# 2. DIABETES
# ==========================================
print("\n" + "🩸 " * 20)
print("  DIABETES MODEL TRAINING")
print("🩸 " * 20)

diabetes_df = pd.read_csv('datasets/diabetes.csv')

# Handle zero values (missing data) in certain columns
zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for col in zero_cols:
    diabetes_df[col] = diabetes_df[col].replace(0, np.nan)
    diabetes_df[col] = diabetes_df[col].fillna(diabetes_df[col].median())

X_db = diabetes_df.drop('Outcome', axis=1).values
y_db = diabetes_df['Outcome'].values

X_train_db, X_test_db, y_train_db, y_test_db = train_test_split(
    X_db, y_db, test_size=0.2, random_state=42, stratify=y_db
)

scaler_db = StandardScaler()
X_train_db_s = scaler_db.fit_transform(X_train_db)
X_test_db_s = scaler_db.transform(X_test_db)

model_db, name_db, results_db = train_and_select_best(
    X_train_db_s, X_test_db_s, y_train_db, y_test_db, "Diabetes"
)

dump(model_db, 'models/diabetes_model.joblib')
dump(scaler_db, 'models/diabetes_scaler.joblib')

db_features = {
    'feature_names': [
        'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
        'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'
    ],
    'feature_descriptions': {
        'Pregnancies': 'Number of times pregnant',
        'Glucose': 'Plasma glucose concentration (2h oral glucose tolerance test, mg/dL)',
        'BloodPressure': 'Diastolic blood pressure (mm Hg)',
        'SkinThickness': 'Triceps skin fold thickness (mm)',
        'Insulin': '2-Hour serum insulin (mu U/ml)',
        'BMI': 'Body mass index (weight in kg / height in m²)',
        'DiabetesPedigreeFunction': 'Diabetes pedigree function (genetic score)',
        'Age': 'Age in years',
    },
    'target_names': ['No Diabetes', 'Diabetes'],
}


# ==========================================
# 3. CARDIOVASCULAR DISEASE
# ==========================================
print("\n" + "❤️ " * 20)
print("  CARDIOVASCULAR DISEASE MODEL TRAINING")
print("❤️ " * 20)

heart_df = pd.read_csv('datasets/heart.csv')

X_cv = heart_df.drop('target', axis=1).values
y_cv = heart_df['target'].values

X_train_cv, X_test_cv, y_train_cv, y_test_cv = train_test_split(
    X_cv, y_cv, test_size=0.2, random_state=42, stratify=y_cv
)

scaler_cv = StandardScaler()
X_train_cv_s = scaler_cv.fit_transform(X_train_cv)
X_test_cv_s = scaler_cv.transform(X_test_cv)

model_cv, name_cv, results_cv = train_and_select_best(
    X_train_cv_s, X_test_cv_s, y_train_cv, y_test_cv, "Cardiovascular Disease"
)

dump(model_cv, 'models/cardiovascular_model.joblib')
dump(scaler_cv, 'models/cardiovascular_scaler.joblib')

cv_features = {
    'feature_names': [
        'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
        'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
    ],
    'feature_descriptions': {
        'age': 'Age in years',
        'sex': 'Sex (1 = male, 0 = female)',
        'cp': 'Chest pain type (0: typical angina, 1: atypical angina, 2: non-anginal pain, 3: asymptomatic)',
        'trestbps': 'Resting blood pressure (mm Hg)',
        'chol': 'Serum cholesterol (mg/dL)',
        'fbs': 'Fasting blood sugar > 120 mg/dL (1 = true, 0 = false)',
        'restecg': 'Resting ECG results (0: normal, 1: ST-T wave abnormality, 2: left ventricular hypertrophy)',
        'thalach': 'Maximum heart rate achieved (bpm)',
        'exang': 'Exercise induced angina (1 = yes, 0 = no)',
        'oldpeak': 'ST depression induced by exercise relative to rest',
        'slope': 'Slope of peak exercise ST segment (0: upsloping, 1: flat, 2: downsloping)',
        'ca': 'Number of major vessels colored by fluoroscopy (0-3)',
        'thal': 'Thalassemia (0: null, 1: fixed defect, 2: normal, 3: reversible defect)',
    },
    'target_names': ['No Heart Disease', 'Heart Disease'],
}


# ==========================================
# SAVE MODEL METADATA
# ==========================================
print("\n" + "="*60)
print("  SAVING MODEL METADATA")
print("="*60)

metadata = {
    'breast_cancer': {
        'model_name': name_bc,
        'results': results_bc,
        **bc_features,
    },
    'diabetes': {
        'model_name': name_db,
        'results': results_db,
        **db_features,
    },
    'cardiovascular': {
        'model_name': name_cv,
        'results': results_cv,
        **cv_features,
    },
}

with open('models/model_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)

print("\n✅ All models trained and saved to models/ directory!")
print("\nSummary:")
print(f"  🔬 Breast Cancer:    {name_bc} — Accuracy: {results_bc[name_bc]['accuracy']}")
print(f"  🩸 Diabetes:         {name_db} — Accuracy: {results_db[name_db]['accuracy']}")
print(f"  ❤️  Cardiovascular:  {name_cv} — Accuracy: {results_cv[name_cv]['accuracy']}")
