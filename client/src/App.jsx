import { BrowserRouter as Router, Routes, Route, NavLink, Navigate } from 'react-router-dom';
import PredictionPage from './pages/PredictionPage';
import ResultPage from './pages/ResultPage';
import LedgerPage from './pages/LedgerPage';
import './index.css';

function App() {
  return (
    <Router>
      {/* Navigation */}
      <nav className="navbar">
        <NavLink to="/predict" className="navbar-brand">
          <div className="navbar-logo">🏥</div>
          <div>
            <div className="navbar-title">HealthPredict AI</div>
            <div className="navbar-subtitle">Multi-Disease Prediction System</div>
          </div>
        </NavLink>

        <div className="navbar-links">
          <NavLink
            to="/predict"
            className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}
          >
            🧠 Predict
          </NavLink>
          <NavLink
            to="/ledger"
            className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}
          >
            ⛓️ Ledger
          </NavLink>
        </div>
      </nav>

      {/* Routes */}
      <Routes>
        <Route path="/" element={<Navigate to="/predict" replace />} />
        <Route path="/predict" element={<PredictionPage />} />
        <Route path="/result" element={<ResultPage />} />
        <Route path="/ledger" element={<LedgerPage />} />
      </Routes>
    </Router>
  );
}

export default App;