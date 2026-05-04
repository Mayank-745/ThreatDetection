import React from 'react';
import { GitCommit, Activity, ShieldAlert, Cpu, TerminalSquare } from 'lucide-react';
import './Dashboard.css';

export function TimelineView() {
    const [timeline, setTimeline] = React.useState([]);

    React.useEffect(() => {
        fetch('http://localhost:8000/threat/alerts?limit=50')
            .then(res => res.json())
            .then(data => {
                if (data.alerts) {
                    const sorted = [...data.alerts].sort((a, b) => new Date(a.detected_at) - new Date(b.detected_at));
                    setTimeline(sorted);
                }
            })
            .catch(err => console.error(err));
    }, []);
    return (
        <div className="timeline-container animate-fade-in">
            <div className="glass-panel p-6">
                <h2 className="section-title">Attack Reconstruction Timeline</h2>
                <p className="text-muted mb-6">Chronological sequence of identified threat events based on log correlation.</p>

                <div className="timeline-wrapper">
                    {timeline.length > 0 ? timeline.map((item, index) => {
                        const Icon = ShieldAlert;
                        return (
                            <div key={index} className="timeline-item">
                                <div className="timeline-marker">
                                    <div className={`marker-dot type-${item.severity.toLowerCase()}`}>
                                        <Icon size={14} />
                                    </div>
                                    {index < timeline.length - 1 && <div className="marker-line"></div>}
                                </div>

                                <div className="timeline-content glass-panel">
                                    <div className="timeline-header">
                                        <span className="font-mono text-accent">{new Date(item.detected_at).toLocaleTimeString()}</span>
                                        <span className={`badge severity-${item.severity.toLowerCase()}`}>{item.severity}</span>
                                    </div>
                                    <p className="timeline-event">Detected threat: {item.threat_label} {item.is_dl_anomaly && item.is_anomaly ? '(DL & IF Anomaly)' : item.is_dl_anomaly ? '(DL Anomaly)' : item.is_anomaly ? '(IF Anomaly)' : ''}</p>
                                    <div className="timeline-footer">
                                        <span className="text-muted text-sm">Source:</span>
                                        <span className="font-mono text-sm ml-2">{item.log_source}</span>
                                        <span className="text-muted text-sm ml-4">Confidence:</span>
                                        <span className="font-mono text-sm ml-2">{(item.confidence * 100).toFixed(1)}%</span>
                                    </div>
                                </div>
                            </div>
                        );
                    }) : <p className="text-muted">No timeline events available.</p>}
                </div>
            </div>
        </div>
    );
}
