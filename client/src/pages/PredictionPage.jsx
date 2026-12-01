import { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';

const API_URL = 'http://localhost:5000';

const DISEASE_CONFIG = {
  breast_cancer: {
    icon: '🔬',
    title: 'Breast Cancer',
    description: 'Predicts malignant or benign tumors using cell nuclei measurements from fine needle aspirate (FNA) of a breast mass.',
    color: '#ef4444',
    accuracy: 98.2,
  },
  diabetes: {
    icon: '🩸',
    title: 'Diabetes',
    description: 'Predicts diabetes risk based on diagnostic measurements including glucose, BMI, and insulin levels.',
    color: '#f59e0b',
    accuracy: 96.7,
  },
  cardiovascular: {
    icon: '❤️',
    title: 'Heart Disease',
    description: 'Predicts cardiovascular disease risk based on clinical parameters like blood pressure, cholesterol, and ECG results.',
    color: '#06b6d4',
    accuracy: 99.3,
  },
};

export default function PredictionPage() {
  const navigate = useNavigate();
  const [selectedDisease, setSelectedDisease] = useState(null);
  const [modelInfo, setModelInfo] = useState(null);
  const [formValues, setFormValues] = useState({});
  const [loading, setLoading] = useState(false);
  const [infoLoading, setInfoLoading] = useState(true);

  // Fetch model info on mount
  useEffect(() => {
    fetch(`${API_URL}/api/model-info`)
      .then(res => res.json())
      .then(data => {
        setModelInfo(data);
        setInfoLoading(false);
      })
      .catch(err => {
        console.error('Failed to load model info:', err);
        setInfoLoading(false);
      });
  }, []);

  // Reset form when disease changes
  useEffect(() => {
    if (selectedDisease && modelInfo && modelInfo[selectedDisease]) {
      const initial = {};
      modelInfo[selectedDisease].feature_names.forEach(name => {
        initial[name] = '';
      });
      setFormValues(initial);
    }
  }, [selectedDisease, modelInfo]);

  const handleInputChange = (featureName, value) => {
    setFormValues(prev => ({ ...prev, [featureName]: value }));
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!selectedDisease || !modelInfo) return;

    const featureNames = modelInfo[selectedDisease].feature_names;
    const features = featureNames.map(name => parseFloat(formValues[name]) || 0);

    setLoading(true);
    try {
      const response = await fetch(`${API_URL}/api/predict/${selectedDisease}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ features }),
      });
      const result = await response.json();

      if (response.ok) {
        navigate('/result', {
          state: {
            result,
            disease: selectedDisease,
            diseaseConfig: DISEASE_CONFIG[selectedDisease],
          },
        });
      } else {
        alert(result.error || 'Prediction failed');
      }
    } catch (err) {
      alert('Failed to connect to prediction server. Is it running?');
    } finally {
      setLoading(false);
    }
  };

  const fillSampleData = () => {
    if (!selectedDisease || !modelInfo) return;

    const samples = {
      breast_cancer: [17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871, 1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373, 0.01587, 0.03003, 0.006193, 25.38, 17.33, 184.6, 2019.0, 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189],
      diabetes: [6, 148, 72, 35, 0, 33.6, 0.627, 50],
      cardiovascular: [63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1],
    };

    const featureNames = modelInfo[selectedDisease].feature_names;
    const sampleValues = samples[selectedDisease];
    const newValues = {};
    featureNames.forEach((name, i) => {
      newValues[name] = sampleValues[i] !== undefined ? sampleValues[i].toString() : '0';
    });
    setFormValues(newValues);
  };

  if (infoLoading) {
    return (
      <div className="page-container">
        <div className="loading-container">
          <div className="loading-spinner"></div>
          <div className="loading-text">Loading model information...</div>
        </div>
      </div>
    );
  }

  return (
    <div className="page-container">
      <div className="page-header">
        <h1>Health Prediction</h1>
        <p>
          Select a disease type, enter patient data, and our AI models will analyze the risk with high accuracy.
        </p>
      </div>

      {/* Disease Selection Cards */}
      <div className="disease-grid">
        {Object.entries(DISEASE_CONFIG).map(([key, config]) => (
          <div
            key={key}
            className={`disease-card ${selectedDisease === key ? 'selected' : ''}`}
            data-disease={key}
            onClick={() => setSelectedDisease(key)}
          >
            <div className="disease-card-icon">{config.icon}</div>
            <div className="disease-card-title">{config.title}</div>
            <div className="disease-card-desc">{config.description}</div>
            {modelInfo && modelInfo[key] && (
              <div className="disease-card-accuracy">
                <span>●</span>
                {config.accuracy}% Accuracy
              </div>
            )}
          </div>
        ))}
      </div>

      {/* Input Form */}
      {selectedDisease && modelInfo && modelInfo[selectedDisease] && (
        <form className="form-container" onSubmit={handleSubmit}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: '12px' }}>
            <div>
              <div className="form-title">
                {DISEASE_CONFIG[selectedDisease].icon} Enter Patient Data — {DISEASE_CONFIG[selectedDisease].title}
              </div>
              <div className="form-subtitle">
                Fill in the clinical measurements below. All fields are required for accurate prediction.
              </div>
            </div>
            <button
              type="button"
              className="btn-back"
              onClick={fillSampleData}
              style={{ fontSize: '0.8rem', padding: '8px 16px' }}
            >
              📋 Fill Sample Data
            </button>
          </div>

          <div className="form-grid">
            {modelInfo[selectedDisease].feature_names.map((featureName) => (
              <div className="form-group" key={featureName}>
                <label className="form-label">
                  {featureName}
                  {modelInfo[selectedDisease].feature_descriptions[featureName] && (
                    <span
                      className="tooltip-icon"
                      data-tooltip={modelInfo[selectedDisease].feature_descriptions[featureName]}
                      title={modelInfo[selectedDisease].feature_descriptions[featureName]}
                    >
                      ?
                    </span>
                  )}
                </label>
                <input
                  type="number"
                  step="any"
                  className="form-input"
                  placeholder={`Enter ${featureName}`}
                  value={formValues[featureName] || ''}
                  onChange={(e) => handleInputChange(featureName, e.target.value)}
                  required
                />
              </div>
            ))}
          </div>

          <button
            type="submit"
            className="btn-predict"
            disabled={loading}
          >
            {loading ? (
              <>
                <div className="spinner"></div>
                Analyzing...
              </>
            ) : (
              <>
                🧠 Run AI Prediction
              </>
            )}
          </button>
        </form>
      )}
    </div>
  );
}
