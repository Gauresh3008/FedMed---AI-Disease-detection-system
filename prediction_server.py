"""
=============================================================
  Multi-Disease Health Prediction API
  Flask server that loads trained ML models and serves
  predictions for Breast Cancer, Diabetes, and Cardiovascular Disease.
=============================================================
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
from joblib import load
import numpy as np
import json
import os

app = Flask(__name__)
CORS(app)

# ==========================================
# LOAD MODELS ON STARTUP
# ==========================================
print("Loading trained models...")

models = {}
scalers = {}

model_files = {
    'breast_cancer': {
        'model': 'models/breast_cancer_model.joblib',
        'scaler': 'models/breast_cancer_scaler.joblib',
    },
    'diabetes': {
        'model': 'models/diabetes_model.joblib',
        'scaler': 'models/diabetes_scaler.joblib',
    },
    'cardiovascular': {
        'model': 'models/cardiovascular_model.joblib',
        'scaler': 'models/cardiovascular_scaler.joblib',
    },
}

for disease, files in model_files.items():
    if os.path.exists(files['model']) and os.path.exists(files['scaler']):
        models[disease] = load(files['model'])
        scalers[disease] = load(files['scaler'])
        print(f"  Loaded {disease} model")
    else:
        print(f"  WARNING: {disease} model files not found!")

# Load metadata
with open('models/model_metadata.json', 'r') as f:
    metadata = json.load(f)

print("All models loaded successfully!\n")


# ==========================================
# HELPER FUNCTIONS
# ==========================================
def get_risk_level(probability):
    """Categorize risk based on prediction probability."""
    if probability >= 0.75:
        return "High"
    elif probability >= 0.45:
        return "Moderate"
    else:
        return "Low"


def get_feature_importance(model, feature_names):
    """Extract feature importance from the model."""
    try:
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importances = np.abs(model.coef_[0])
        else:
            return []

        # Normalize to percentages
        importances = importances / importances.sum() * 100
        importance_list = [
            {"feature": name, "importance": round(float(imp), 2)}
            for name, imp in zip(feature_names, importances)
        ]
        importance_list.sort(key=lambda x: x['importance'], reverse=True)
        return importance_list[:10]  # Top 10
    except Exception:
        return []


# ==========================================
# API ROUTES
# ==========================================

@app.route('/api/model-info', methods=['GET'])
def model_info():
    """Return metadata about all trained models."""
    info = {}
    for disease in ['breast_cancer', 'diabetes', 'cardiovascular']:
        if disease in metadata:
            m = metadata[disease]
            best = m['model_name']
            info[disease] = {
                'model_name': best,
                'accuracy': m['results'][best]['accuracy'],
                'precision': m['results'][best]['precision'],
                'recall': m['results'][best]['recall'],
                'f1_score': m['results'][best]['f1_score'],
                'auc_roc': m['results'][best]['auc_roc'],
                'feature_names': m['feature_names'],
                'feature_descriptions': m['feature_descriptions'],
                'target_names': m['target_names'],
            }
    return jsonify(info)


@app.route('/api/predict/<disease>', methods=['POST'])
def predict(disease):
    """Run prediction for a specific disease."""
    valid_diseases = ['breast_cancer', 'diabetes', 'cardiovascular']

    if disease not in valid_diseases:
        return jsonify({
            'error': f'Invalid disease. Choose from: {valid_diseases}'
        }), 400

    if disease not in models:
        return jsonify({'error': f'Model for {disease} not loaded'}), 500

    try:
        data = request.get_json()

        if not data or 'features' not in data:
            return jsonify({
                'error': 'Missing "features" in request body'
            }), 400

        features = data['features']
        feature_names = metadata[disease]['feature_names']

        if len(features) != len(feature_names):
            return jsonify({
                'error': f'Expected {len(feature_names)} features, got {len(features)}. '
                         f'Required: {feature_names}'
            }), 400

        # Convert to numpy array and scale
        X = np.array(features).reshape(1, -1)
        X_scaled = scalers[disease].transform(X)

        # Predict
        prediction = int(models[disease].predict(X_scaled)[0])
        probabilities = models[disease].predict_proba(X_scaled)[0]

        # For breast cancer: 0=Malignant, 1=Benign
        # For diabetes: 0=No, 1=Yes
        # For cardiovascular: 0=No, 1=Yes
        target_names = metadata[disease]['target_names']

        # Probability of the positive class (disease present)
        if disease == 'breast_cancer':
            # For breast cancer, class 0 = malignant (disease)
            disease_probability = float(probabilities[0])
            is_positive = prediction == 0
        else:
            # For diabetes/cardiovascular, class 1 = disease
            disease_probability = float(probabilities[1])
            is_positive = prediction == 1

        risk_level = get_risk_level(disease_probability)
        importance = get_feature_importance(
            models[disease], feature_names
        )

        # Model accuracy from metadata
        best_model_name = metadata[disease]['model_name']
        model_accuracy = metadata[disease]['results'][best_model_name]['accuracy']

        result = {
            'prediction': prediction,
            'prediction_label': target_names[prediction],
            'is_positive': is_positive,
            'disease_probability': round(disease_probability, 4),
            'confidence': round(float(max(probabilities)), 4),
            'risk_level': risk_level,
            'model_used': best_model_name,
            'model_accuracy': model_accuracy,
            'feature_importance': importance,
            'probabilities': {
                target_names[0]: round(float(probabilities[0]), 4),
                target_names[1]: round(float(probabilities[1]), 4),
            },
            'input_features': {
                name: float(val)
                for name, val in zip(feature_names, features)
            },
        }

        return jsonify(result)

    except ValueError as e:
        return jsonify({'error': f'Invalid input data: {str(e)}'}), 400
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500


# ==========================================
# HEALTH CHECK
# ==========================================
@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok',
        'models_loaded': list(models.keys()),
    })


if __name__ == '__main__':
    print("Starting Health Prediction API on http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=True)
