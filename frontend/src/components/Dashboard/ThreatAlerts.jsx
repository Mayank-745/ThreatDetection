import React, { useState } from 'react';
import { ShieldAlert, Info, AlertTriangle, PlayCircle, EyeOff, Search } from 'lucide-react';
import './Dashboard.css';

export function ThreatAlerts() {
    const [searchTerm, setSearchTerm] = useState('');
    const [filter, setFilter] = useState('All');
    const [alerts, setAlerts] = useState([]);

    React.useEffect(() => {
        fetch('http://localhost:8000/threat/alerts?limit=100')
            .then(res => res.json())
            .then(data => {
                if (data.alerts) setAlerts(data.alerts);
            })
            .catch(err => console.error("Failed to fetch alerts:", err));
    }, []);

    const filteredAlerts = alerts.filter(alert => {
        const matchesSearch = alert.threat_label.toLowerCase().includes(searchTerm.toLowerCase()) ||
            alert.log_source.toLowerCase().includes(searchTerm.toLowerCase()) ||
            alert.alert_id.toLowerCase().includes(searchTerm.toLowerCase());
        const matchesFilter = filter === 'All' || alert.severity === filter.toUpperCase();
        return matchesSearch && matchesFilter;
    });

    const getSeverityIcon = (severity) => {
        switch (severity?.toUpperCase()) {
            case 'CRITICAL': return <ShieldAlert className="text-danger" size={20} />;
            case 'HIGH': return <AlertTriangle className="text-warning" size={20} />;
            case 'MEDIUM': return <Info className="text-primary" size={20} />;
            default: return <EyeOff className="text-muted" size={20} />;
        }
    };

    return (
        <div className="threats-container animate-fade-in">
            <div className="controls-bar glass-panel">
                <div className="search-box">
                    <Search size={18} className="search-icon" />
                    <input
                        type="text"
                        placeholder="Search alerts or IPs..."
                        value={searchTerm}
                        onChange={(e) => setSearchTerm(e.target.value)}
                    />
                </div>

                <div className="filter-group">
                    {['All', 'Critical', 'High', 'Medium', 'Low'].map(level => (
                        <button
                            key={level}
                            className={`filter-btn ${filter === level ? 'active' : ''}`}
                            onClick={() => setFilter(level)}
                        >
                            {level}
                        </button>
                    ))}
                </div>
            </div>

            <div className="alerts-table-container glass-panel">
                <table className="alerts-table">
                    <thead>
                        <tr>
                            <th>Alert ID</th>
                            <th>Severity</th>
                            <th>Threat Type</th>
                            <th>Source IP</th>
                            <th>Target</th>
                            <th>Time</th>
                            <th>Status</th>
                            <th>Actions</th>
                        </tr>
                    </thead>
                    <tbody>
                        {filteredAlerts.length > 0 ? filteredAlerts.map(alert => (
                            <tr key={alert.alert_id} className="table-row">
                                <td className="font-mono">{alert.alert_id.substring(0, 8)}</td>
                                <td>
                                    <div className={`severity-badge sev-${alert.severity.toLowerCase()}`}>
                                        {getSeverityIcon(alert.severity)}
                                        <span>{alert.severity}</span>
                                    </div>
                                </td>
                                <td className="font-medium">{alert.threat_label}</td>
                                <td className="font-mono text-muted">{alert.log_source}</td>
                                <td>
                                    {alert.is_dl_anomaly && alert.is_anomaly ? 'DL & IF Anomaly' : 
                                     alert.is_dl_anomaly ? 'DL Anomaly' :
                                     alert.is_anomaly ? 'IF Anomaly' : 'Pattern'}
                                </td>
                                <td className="text-muted">{new Date(alert.detected_at).toLocaleTimeString()}</td>
                                <td>
                                    <span className={`status-pill status-active`}>
                                        Active
                                    </span>
                                </td>
                                <td>
                                    <button className="action-btn" title="Investigate">
                                        <PlayCircle size={18} />
                                    </button>
                                </td>
                            </tr>
                        )) : (
                            <tr>
                                <td colSpan="8" className="empty-state">No matching threats found.</td>
                            </tr>
                        )}
                    </tbody>
                </table>
            </div>
        </div>
    );
}
