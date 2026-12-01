import { useState, useEffect } from 'react';

export default function LedgerPage() {
  const [ledger, setLedger] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const fetchLedger = () => {
      fetch('http://localhost:3001/api/ledger')
        .then(response => response.json())
        .then(data => {
          setLedger(data);
          setLoading(false);
        })
        .catch(error => {
          console.error("Error fetching ledger:", error);
          setLoading(false);
        });
    };

    fetchLedger();
    const intervalId = setInterval(fetchLedger, 2000);
    return () => clearInterval(intervalId);
  }, []);

  return (
    <div className="page-container">
      <div className="page-header">
        <h1>Blockchain Ledger</h1>
        <p>
          Immutable record of all federated learning training rounds, secured by cryptographic hashing.
        </p>
      </div>

      {loading ? (
        <div className="loading-container">
          <div className="loading-spinner"></div>
          <div className="loading-text">Loading Secure Transactions...</div>
        </div>
      ) : ledger.length === 0 ? (
        <div className="loading-container">
          <div style={{ fontSize: '48px', marginBottom: '16px' }}>📜</div>
          <div className="loading-text">No blocks yet. Run a federated training round to populate the ledger!</div>
        </div>
      ) : (
        <div className="ledger-table-container">
          <table className="ledger-table">
            <thead>
              <tr>
                <th>Block #</th>
                <th>Timestamp</th>
                <th>Event</th>
                <th>Participants</th>
                <th>Cryptographic Hash (SHA-256)</th>
              </tr>
            </thead>
            <tbody>
              {ledger.map((block) => (
                <tr key={block.index}>
                  <td style={{ fontWeight: '700', color: 'var(--primary-light)' }}>{block.index}</td>
                  <td>{new Date(block.timestamp).toLocaleString()}</td>
                  <td>
                    {block.data === "Genesis Block: Network Initialized"
                      ? "🏁 Genesis Block"
                      : block.data.event}
                  </td>
                  <td>
                    {block.data.participants
                      ? block.data.participants.join(', ')
                      : "System"}
                  </td>
                  <td className="ledger-hash">
                    {block.hash.substring(0, 24)}...
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
