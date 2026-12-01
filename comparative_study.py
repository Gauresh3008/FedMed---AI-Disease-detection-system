"""
=============================================================
  COMPARATIVE STUDY: Multi-Disease Health Prediction Models
  
  Compares 3 approaches across Breast Cancer, Diabetes, and
  Cardiovascular Disease datasets:
  
    1. Baseline:  Gaussian Naive Bayes (simple probabilistic)
    2. Proposed:  Logistic Regression (linear model)
    3. Superior:  Random Forest (ensemble ML)
  
  Generates comparison charts and a summary report.
=============================================================
"""

import numpy as np
import pandas as pd
import json
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve, confusion_matrix
)
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns
import time

# ==========================================
# SETUP
# ==========================================
os.makedirs('comparison_results', exist_ok=True)

# Set visual style
plt.rcParams.update({
    'figure.facecolor': '#0f172a',
    'axes.facecolor': '#1e293b',
    'axes.edgecolor': '#334155',
    'axes.labelcolor': '#e2e8f0',
    'text.color': '#e2e8f0',
    'xtick.color': '#94a3b8',
    'ytick.color': '#94a3b8',
    'grid.color': '#334155',
    'font.family': 'sans-serif',
    'font.size': 11,
    'axes.titlesize': 14,
    'axes.titleweight': 'bold',
})

COLORS = {
    'baseline': '#f97316',   # Orange
    'proposed': '#6366f1',   # Indigo
    'superior': '#10b981',   # Emerald
}

MODEL_NAMES = {
    'baseline': 'Gaussian Naive Bayes\n(Baseline)',
    'proposed': 'Our Model\n(Proposed)',
    'superior': 'Random Forest\n(Superior Model)',
}

SHORT_NAMES = {
    'baseline': 'Naive Bayes',
    'proposed': 'Our Model',
    'superior': 'Random Forest',
}


# ==========================================
# LOAD ALL DATASETS
# ==========================================
def load_datasets():
    datasets = {}
    
    # 1. Breast Cancer
    data_bc = load_breast_cancer()
    X_bc, y_bc = data_bc.data, data_bc.target
    datasets['Breast Cancer'] = (X_bc, y_bc)
    
    # 2. Diabetes
    df_dia = pd.read_csv('datasets/diabetes.csv')
    zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    for col in zero_cols:
        if col in df_dia.columns:
            df_dia[col] = df_dia[col].replace(0, np.nan)
            df_dia[col] = df_dia[col].fillna(df_dia[col].median())
    X_dia = df_dia.drop('Outcome', axis=1).values
    y_dia = df_dia['Outcome'].values
    datasets['Diabetes'] = (X_dia, y_dia)
    
    # 3. Cardiovascular
    df_cv = pd.read_csv('datasets/heart.csv')
    X_cv = df_cv.drop('target', axis=1).values
    y_cv = df_cv['target'].values
    datasets['Cardiovascular'] = (X_cv, y_cv)
    
    return datasets


# ==========================================
# DEFINE THE 3 MODELS
# ==========================================
def get_models():
    models = {
        'baseline': GaussianNB(),
        'proposed': LogisticRegression(random_state=42, max_iter=1000),
        'superior': RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=42,
            n_jobs=-1
        ),
    }
    return models


# ==========================================
# TRAIN & EVALUATE ALL MODELS ON ONE DATASET
# ==========================================
def evaluate_models(X, y, dataset_name):
    print(f"\n{'='*60}")
    print(f"  COMPARATIVE STUDY: {dataset_name}")
    print(f"{'='*60}")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    results = {}
    models = get_models()
    
    for key, model in models.items():
        name = SHORT_NAMES[key]
        print(f"\n  Training {name}...")
        
        # Time the training
        start_time = time.time()
        model.fit(X_train_s, y_train)
        train_time = time.time() - start_time
        
        # Predictions
        y_pred = model.predict(X_test_s)
        y_proba = model.predict_proba(X_test_s)[:, 1]
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_train_s, y_train, cv=5, scoring='accuracy')
        
        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_proba)
        cm = confusion_matrix(y_test, y_pred)
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        
        results[key] = {
            'model': model,
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1_score': f1,
            'auc_roc': auc,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'train_time': train_time,
            'confusion_matrix': cm,
            'fpr': fpr,
            'tpr': tpr,
            'y_test': y_test,
            'y_pred': y_pred,
        }
        
        print(f"    Accuracy:  {acc:.4f}")
        print(f"    Precision: {prec:.4f}")
        print(f"    Recall:    {rec:.4f}")
        print(f"    F1-Score:  {f1:.4f}")
        print(f"    AUC-ROC:   {auc:.4f}")
        print(f"    CV Score:  {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")
        print(f"    Train Time: {train_time:.3f}s")
    
    return results


# ==========================================
# CHART 1: ACCURACY BAR COMPARISON
# ==========================================
def plot_accuracy_comparison(all_results):
    diseases = list(all_results.keys())
    model_keys = ['baseline', 'proposed', 'superior']
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(diseases))
    width = 0.25
    
    for i, key in enumerate(model_keys):
        accuracies = [all_results[d][key]['accuracy'] * 100 for d in diseases]
        bars = ax.bar(
            x + i * width, accuracies, width,
            label=SHORT_NAMES[key],
            color=COLORS[key],
            edgecolor='white',
            linewidth=0.5,
            alpha=0.9
        )
        # Add value labels on bars
        for bar, acc in zip(bars, accuracies):
            ax.text(
                bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.3,
                f'{acc:.1f}%',
                ha='center', va='bottom',
                fontsize=9, fontweight='bold', color=COLORS[key]
            )
    
    ax.set_ylabel('Accuracy (%)', fontweight='bold')
    ax.set_title('Model Accuracy Comparison Across Diseases', fontsize=16, pad=15)
    ax.set_xticks(x + width)
    ax.set_xticklabels(diseases, fontsize=12)
    ax.legend(loc='lower right', facecolor='#1e293b', edgecolor='#334155')
    ax.set_ylim(80, 102)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('comparison_results/accuracy_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n  Saved: comparison_results/accuracy_comparison.png")


# ==========================================
# CHART 2: MULTI-METRIC RADAR/BAR CHART
# ==========================================
def plot_metrics_comparison(all_results):
    metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'auc_roc']
    metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']
    diseases = list(all_results.keys())
    model_keys = ['baseline', 'proposed', 'superior']
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    for idx, disease in enumerate(diseases):
        ax = axes[idx]
        x = np.arange(len(metrics))
        width = 0.25
        
        for i, key in enumerate(model_keys):
            values = [all_results[disease][key][m] * 100 for m in metrics]
            ax.bar(
                x + i * width, values, width,
                label=SHORT_NAMES[key],
                color=COLORS[key],
                alpha=0.85,
                edgecolor='white',
                linewidth=0.3
            )
        
        ax.set_title(disease, fontsize=13, pad=10)
        ax.set_xticks(x + width)
        ax.set_xticklabels(metric_labels, rotation=30, ha='right', fontsize=9)
        ax.set_ylim(75, 102)
        ax.grid(axis='y', alpha=0.3)
        
        if idx == 0:
            ax.set_ylabel('Score (%)', fontweight='bold')
        if idx == 2:
            ax.legend(loc='lower right', facecolor='#1e293b', edgecolor='#334155', fontsize=8)
    
    fig.suptitle('Comprehensive Metrics Comparison', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('comparison_results/metrics_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: comparison_results/metrics_comparison.png")


# ==========================================
# CHART 3: ROC CURVES
# ==========================================
def plot_roc_curves(all_results):
    diseases = list(all_results.keys())
    model_keys = ['baseline', 'proposed', 'superior']
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    
    for idx, disease in enumerate(diseases):
        ax = axes[idx]
        
        for key in model_keys:
            r = all_results[disease][key]
            ax.plot(
                r['fpr'], r['tpr'],
                color=COLORS[key],
                linewidth=2.5,
                label=f"{SHORT_NAMES[key]} (AUC={r['auc_roc']:.3f})"
            )
        
        ax.plot([0, 1], [0, 1], 'w--', alpha=0.3, linewidth=1)
        ax.set_title(disease, fontsize=13, pad=10)
        ax.set_xlabel('False Positive Rate')
        if idx == 0:
            ax.set_ylabel('True Positive Rate', fontweight='bold')
        ax.legend(loc='lower right', facecolor='#1e293b', edgecolor='#334155', fontsize=8)
        ax.grid(alpha=0.2)
    
    fig.suptitle('ROC Curves — Receiver Operating Characteristic', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('comparison_results/roc_curves.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: comparison_results/roc_curves.png")


# ==========================================
# CHART 4: CONFUSION MATRICES
# ==========================================
def plot_confusion_matrices(all_results):
    diseases = list(all_results.keys())
    model_keys = ['baseline', 'proposed', 'superior']
    
    fig, axes = plt.subplots(3, 3, figsize=(15, 14))
    
    for row, disease in enumerate(diseases):
        for col, key in enumerate(model_keys):
            ax = axes[row][col]
            cm = all_results[disease][key]['confusion_matrix']
            
            sns.heatmap(
                cm, annot=True, fmt='d',
                cmap='Blues' if key == 'proposed' else ('Oranges' if key == 'baseline' else 'Greens'),
                ax=ax,
                cbar=False,
                annot_kws={'size': 14, 'weight': 'bold'},
                linewidths=1,
                linecolor='#334155'
            )
            
            if row == 0:
                ax.set_title(SHORT_NAMES[key], fontsize=12, pad=10, color=COLORS[key])
            if col == 0:
                ax.set_ylabel(f'{disease}\nActual', fontsize=10, fontweight='bold')
            else:
                ax.set_ylabel('')
            
            if row == 2:
                ax.set_xlabel('Predicted', fontsize=10)
            else:
                ax.set_xlabel('')
    
    fig.suptitle('Confusion Matrices — All Models x All Diseases', fontsize=16, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig('comparison_results/confusion_matrices.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: comparison_results/confusion_matrices.png")


# ==========================================
# CHART 5: TRAINING TIME COMPARISON
# ==========================================
def plot_training_time(all_results):
    diseases = list(all_results.keys())
    model_keys = ['baseline', 'proposed', 'superior']
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    x = np.arange(len(diseases))
    width = 0.25
    
    for i, key in enumerate(model_keys):
        times = [all_results[d][key]['train_time'] * 1000 for d in diseases]  # ms
        bars = ax.bar(
            x + i * width, times, width,
            label=SHORT_NAMES[key],
            color=COLORS[key],
            alpha=0.85,
            edgecolor='white',
            linewidth=0.5
        )
        for bar, t in zip(bars, times):
            ax.text(
                bar.get_x() + bar.get_width() / 2., bar.get_height() + 5,
                f'{t:.0f}ms',
                ha='center', va='bottom', fontsize=8, color=COLORS[key]
            )
    
    ax.set_ylabel('Training Time (ms)', fontweight='bold')
    ax.set_title('Training Time Comparison', fontsize=16, pad=15)
    ax.set_xticks(x + width)
    ax.set_xticklabels(diseases, fontsize=12)
    ax.legend(facecolor='#1e293b', edgecolor='#334155')
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('comparison_results/training_time.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: comparison_results/training_time.png")


# ==========================================
# GENERATE SUMMARY TABLE (CSV + JSON)
# ==========================================
def save_summary(all_results):
    rows = []
    for disease in all_results:
        for key in ['baseline', 'proposed', 'superior']:
            r = all_results[disease][key]
            rows.append({
                'Disease': disease,
                'Model': SHORT_NAMES[key],
                'Role': key.capitalize(),
                'Accuracy (%)': round(r['accuracy'] * 100, 2),
                'Precision (%)': round(r['precision'] * 100, 2),
                'Recall (%)': round(r['recall'] * 100, 2),
                'F1-Score (%)': round(r['f1_score'] * 100, 2),
                'AUC-ROC (%)': round(r['auc_roc'] * 100, 2),
                'CV Mean (%)': round(r['cv_mean'] * 100, 2),
                'CV Std (%)': round(r['cv_std'] * 100, 2),
                'Training Time (ms)': round(r['train_time'] * 1000, 1),
            })
    
    df = pd.DataFrame(rows)
    df.to_csv('comparison_results/comparison_summary.csv', index=False)
    print("\n  Saved: comparison_results/comparison_summary.csv")
    
    # Print the summary table
    print("\n" + "="*80)
    print("  FINAL COMPARISON SUMMARY TABLE")
    print("="*80)
    print(df.to_string(index=False))
    
    return df


# ==========================================
# MAIN
# ==========================================
if __name__ == '__main__':
    print("="*60)
    print("  MULTI-DISEASE COMPARATIVE STUDY")
    print("  Naive Bayes  vs  Our Model  vs  Random Forest")
    print("="*60)
    
    datasets = load_datasets()
    all_results = {}
    
    for disease_name, (X, y) in datasets.items():
        all_results[disease_name] = evaluate_models(X, y, disease_name)
    
    print("\n\nGenerating comparison charts...")
    plot_accuracy_comparison(all_results)
    plot_metrics_comparison(all_results)
    plot_roc_curves(all_results)
    plot_confusion_matrices(all_results)
    plot_training_time(all_results)
    summary_df = save_summary(all_results)
    
    print("\n" + "="*60)
    print("  COMPARATIVE STUDY COMPLETE!")
    print("  All charts saved to: comparison_results/")
    print("="*60)
