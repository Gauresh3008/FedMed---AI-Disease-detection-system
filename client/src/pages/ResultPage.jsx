import { useLocation, useNavigate } from 'react-router-dom';
import { useEffect, useState } from 'react';

function RiskGauge({ probability, isPositive }) {
  const [animatedProb, setAnimatedProb] = useState(0);
  const percentage = Math.round(probability * 100);

  useEffect(() => {
    const timer = setTimeout(() => setAnimatedProb(probability), 100);
    return () => clearTimeout(timer);
  }, [probability]);

  // SVG arc math for semicircle gauge
  const cx = 100, cy = 100, r = 80;
  const circumference = Math.PI * r; // semicircle
  const offset = circumference - (animatedProb * circumference);

  const getColor = () => {
    if (probability >= 0.75) return '#ef4444';
    if (probability >= 0.45) return '#f59e0b';
    return '#10b981';
  };

  return (
    <div className="gauge-container">
      <svg className="gauge-svg" viewBox="0 0 200 120">
        {/* Background arc */}
        <path
          className="gauge-bg"
          d="M 20 100 A 80 80 0 0 1 180 100"
          strokeWidth="12"
          fill="none"
          stroke="#e2e8f0"
          strokeLinecap="round"
        />
        {/* Filled arc */}
        <path
          d="M 20 100 A 80 80 0 0 1 180 100"
          strokeWidth="12"
          fill="none"
          stroke={getColor()}
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={offset}
          style={{ transition: 'stroke-dashoffset 1.5s ease-out' }}
        />
        {/* Percentage text */}
        <text x="100" y="92" textAnchor="middle" className="gauge-text" fill="currentColor">
          {percentage}%
        </text>
      </svg>
      <div className="gauge-label">
        Disease Probability
      </div>
    </div>
  );
}

function FeatureImportanceChart({ features }) {
  if (!features || features.length === 0) return null;

  const maxImportance = Math.max(...features.map(f => f.importance));

  return (
    <div className="importance-section">
      <div className="importance-title">📊 Feature Importance — Key Risk Factors</div>
      {features.map((feature, index) => (
        <div
          className="importance-bar-group"
          key={feature.feature}
          style={{ animationDelay: `${index * 0.1}s` }}
        >
          <div className="importance-bar-header">
            <span className="importance-bar-name">{feature.feature}</span>
            <span className="importance-bar-value">{feature.importance.toFixed(1)}%</span>
          </div>
          <div className="importance-bar-track">
            <div
              className="importance-bar-fill"
              style={{
                width: `${(feature.importance / maxImportance) * 100}%`,
                transitionDelay: `${index * 0.1}s`,
              }}
            />
          </div>
        </div>
      ))}
    </div>
  );
}

export default function ResultPage() {
  const location = useLocation();
  const navigate = useNavigate();

  const { result, disease, diseaseConfig } = location.state || {};

  if (!result) {
    return (
      <div className="page-container">
        <div className="loading-container">
          <div style={{ fontSize: '48px', marginBottom: '16px' }}>🔍</div>
          <div className="loading-text">No prediction results found.</div>
          <button className="btn-back" onClick={() => navigate('/predict')} style={{ marginTop: '16px' }}>
            ← Go to Prediction
          </button>
        </div>
      </div>
    );
  }

  const isPositive = result.is_positive;
  const riskClass = result.risk_level === 'High' ? 'danger' : result.risk_level === 'Moderate' ? 'warning' : 'success';

  return (
    <div className="page-container">
      <button className="btn-back" onClick={() => navigate('/predict')} style={{ marginBottom: '24px' }}>
        ← New Prediction
      </button>

      <div className="result-container">
        {/* Main Result */}
        <div className={`result-card ${isPositive ? 'positive' : 'negative'}`}>
          <div className={`result-badge ${isPositive ? 'positive' : 'negative'}`}>
            {isPositive ? '⚠️ Risk Detected' : '✅ No Risk Detected'}
          </div>

          <div className="result-label">{result.prediction_label}</div>

          <RiskGauge
            probability={result.disease_probability}
            isPositive={isPositive}
          />

          <div className="result-model-info">
            Model: Our Model • Model Accuracy: {diseaseConfig?.accuracy}%
          </div>
        </div>

        {/* Stats Grid */}
        <div className="stats-grid">
          <div className="stat-card">
            <div className="stat-card-label">Risk Level</div>
            <div className={`stat-card-value ${riskClass}`}>
              {result.risk_level}
            </div>
          </div>
          <div className="stat-card">
            <div className="stat-card-label">Confidence</div>
            <div className="stat-card-value" style={{ color: 'var(--primary-light)' }}>
              {(result.confidence * 100).toFixed(1)}%
            </div>
          </div>
          <div className="stat-card">
            <div className="stat-card-label">Disease Probability</div>
            <div className={`stat-card-value ${isPositive ? 'danger' : 'success'}`}>
              {(result.disease_probability * 100).toFixed(1)}%
            </div>
          </div>
          <div className="stat-card">
            <div className="stat-card-label">Disease Type</div>
            <div className="stat-card-value" style={{ fontSize: '1.2rem', color: 'var(--text-primary)' }}>
              {diseaseConfig?.icon} {diseaseConfig?.title}
            </div>
          </div>
        </div>

        {/* Probabilities */}
        <div className="importance-section" style={{ marginBottom: '24px' }}>
          <div className="importance-title">📈 Class Probabilities</div>
          {Object.entries(result.probabilities).map(([label, prob]) => (
            <div className="importance-bar-group" key={label}>
              <div className="importance-bar-header">
                <span className="importance-bar-name">{label}</span>
                <span className="importance-bar-value">{(prob * 100).toFixed(1)}%</span>
              </div>
              <div className="importance-bar-track">
                <div
                  className="importance-bar-fill"
                  style={{
                    width: `${prob * 100}%`,
                    background: label.toLowerCase().includes('no') || label.toLowerCase().includes('benign')
                      ? 'linear-gradient(135deg, #10b981, #06b6d4)'
                      : 'linear-gradient(135deg, #ef4444, #f97316)',
                  }}
                />
              </div>
            </div>
          ))}
        </div>

        {/* Feature Importance */}
        <FeatureImportanceChart features={result.feature_importance} />

        {/* Input Summary */}
        <div className="importance-section">
          <div className="importance-title">📋 Input Summary</div>
          <div style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fill, minmax(250px, 1fr))',
            gap: '12px',
          }}>
            {Object.entries(result.input_features).map(([key, value]) => (
              <div
                key={key}
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  padding: '10px 14px',
                  background: '#f8fafc',
                  borderRadius: 'var(--radius-sm)',
                  border: '1px solid #e2e8f0',
                }}
              >
                <span style={{ fontSize: '0.82rem', color: '#64748b' }}>{key}</span>
                <span style={{
                  fontSize: '0.85rem',
                  fontWeight: '600',
                  fontFamily: "'JetBrains Mono', monospace",
                  color: 'var(--text-primary)',
                }}>
                  {value}
                </span>
              </div>
            ))}
          </div>
        </div>

        {/* Disclaimer */}
        <div style={{
          marginTop: '32px',
          padding: '20px',
          background: '#fffbeb',
          border: '1px solid #fde68a',
          borderRadius: 'var(--radius-md)',
          fontSize: '0.82rem',
          color: 'var(--text-secondary)',
          lineHeight: '1.6',
          textAlign: 'center',
        }}>
          ⚠️ <strong>Disclaimer:</strong> This prediction is generated by a machine learning model and is intended for
          educational/research purposes only. It should not be used as a substitute for professional medical diagnosis.
          Always consult a qualified healthcare provider.
        </div>
      </div>
    </div>
  );
}
